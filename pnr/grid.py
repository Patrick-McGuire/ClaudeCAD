"""grid.py - generic routing-grid model of a board (from extract.py board.json + setup.py setup.json).

Coordinates: board mm, y down.  Cell (i, j) has its centre at (x0 + (j + 0.5) * step, y0 + (i + 0.5) * step); the
lattice is shifted by setup["grid_off"] so the most pad centres sit on cell centres.

Layers: the routing layers of the setup, in stack order (index 0 = top).  Planes are not routing layers; plane nets
reach them through vias (through vias span every copper layer).

Everything geometric is exact (shapely distances from cell centres to the real pad / outline / hole shapes).
"""
import math
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon, Point, LineString
from shapely.ops import unary_union


def mkpoly(ps):
    polys = []
    for o in ps:
        if len(o["outer"]) >= 3:
            polys.append(Polygon(o["outer"], [h for h in o["holes"] if len(h) >= 3]))
    if not polys:
        return None
    g = unary_union([p.buffer(0) for p in polys])
    return g


def nc_multi(bd):
    """names of the 'unconnected-*' nets with >= 2 copper pads (I101).  KiCad names every no-connect pin's net
    'unconnected-(REF-PIN-PadN)'; a net with one pad is a true no-connect (no-net to the router), but a net with
    several pads (test board AC: duplicate module NC pads the human board joins with a track) is a real net that KiCad
    reports unconnected until it is routed: it keeps its name, so every stage routes and checks it like any net."""
    import collections
    c = collections.Counter(p["net"] for f in bd["fps"].values() for p in f["pads"]
                            if p.get("net") and p["net"].startswith("unconnected-") and p["kind"] != "npth")
    return {n for n, k in c.items() if k >= 2}


def graphic_net(gc):
    """(net, skip) of a graphic copper entry (extract "graphic_copper", I133): its own KiCad net, else the single net
    of the footprint pads it touches (copper joined to that pad: own-net copper may pass, others keep clearance).
    skip = True for a no-net shape touching pads of two or more nets (a net tie: it sits between those pads, which
    already carry their own keep-outs; a no-net keep-out there would wall both pads in)."""
    net = gc.get("net") or None
    if net:
        return net, False
    pn = gc.get("pad_nets") or []
    if len(pn) == 1:
        return pn[0], False
    return None, len(pn) > 1


def npth_slot(p):
    """True for an NPTH pad with an oval drill (a slot; grid pad: drill_xy, extract pad: drill).  KiCad 9 treats such
    a slot as board edge: copper keeps max(hole clearance, board edge clearance) from it (a round NPTH hole and a
    plated slot only the hole clearance; I136, tested with kicad-cli DRC)."""
    if p.get("kind") != "npth":
        return False
    dr = p.get("drill_xy") if "drill_xy" in p else p.get("drill")
    if not isinstance(dr, (list, tuple)) or len(dr) < 2:
        return False
    a, b = float(dr[0]), float(dr[1])
    return min(a, b) > 0 and abs(a - b) > 1e-6


def _long_axis(poly, rot, x_long):
    """unit vector of a slot's long axis: the long side of the hole pad's minimum rotated rectangle, or (when the pad
    is about round) the pad's own x (x_long) or y axis rotated by rot (KiCad: counter-clockwise on screen, y down)."""
    try:
        mr = poly.minimum_rotated_rectangle
        c = list(mr.exterior.coords)
        e = [(c[k + 1][0] - c[k][0], c[k + 1][1] - c[k][1]) for k in range(2)]
        L = [math.hypot(*v) for v in e]
        if max(L) > 1.05 * min(L) > 0:
            v = e[0] if L[0] >= L[1] else e[1]
            n = max(L)
            return v[0] / n, v[1] / n
    except Exception:
        pass
    a = math.radians(float(rot or 0.0)) + (0.0 if x_long else math.pi / 2)
    return math.cos(a), -math.sin(a)


class Grid:
    def __init__(self, bd, su, pos=None):
        """bd: board.json dict, su: setup.json dict, pos: optional {ref: (x, y, rot)} placement override
        (placement benchmark; routing-only uses the board's own positions)."""
        self.bd, self.su = bd, su
        self.step = s = float(su["step"])
        self.layers = list(su["route_layers"])
        self.NL = len(self.layers)
        self.lidx = {l: k for k, l in enumerate(self.layers)}
        self.outline = mkpoly(bd["outline"])
        if self.outline is None:
            x0, y0, x1, y1 = bd["bbox"]
            self.outline = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        bx0, by0, bx1, by1 = self.outline.bounds
        ox, oy = su.get("grid_off", [0.0, 0.0])
        # lattice: cell centres at ox + (k + 0.5) s ... choose x0 so that x0 + 0.5 s == ox (mod s)
        self.x0 = math.floor((bx0 - 1.0 - ox) / s) * s + ox - 0.5 * s
        self.y0 = math.floor((by0 - 1.0 - oy) / s) * s + oy - 0.5 * s
        self.nj = int(math.ceil((bx1 + 1.0 - self.x0) / s))
        self.ni = int(math.ceil((by1 + 1.0 - self.y0) / s))
        xs = self.x0 + (np.arange(self.nj) + 0.5) * s
        ys = self.y0 + (np.arange(self.ni) + 0.5) * s
        self.xs, self.ys = xs, ys
        self.X, self.Y = np.meshgrid(xs, ys)
        # signed edge distance (positive inside the board)
        bnd = self.outline.boundary
        shapely.prepare(bnd); shapely.prepare(self.outline)
        pts = shapely.points(self.X.ravel(), self.Y.ravel())
        dist = shapely.distance(bnd, pts).reshape(self.ni, self.nj)
        ins = shapely.contains_xy(self.outline, self.X, self.Y)
        self.edge = np.where(ins, dist, -dist).astype(np.float32)
        # pads
        self.pads = []
        self.fps = {}
        ncm = nc_multi(bd)
        for ref, f in bd["fps"].items():
            if pos is not None and ref in pos:
                raise NotImplementedError("placement override: use place.apply_pos() to move pad geometry first")
            for p in f["pads"]:
                poly = mkpoly(p["poly"]) if p.get("poly") else None
                if poly is None:
                    poly = Point(p["x"], p["y"]).buffer(max(p["w"], p["h"]) / 2)
                ls = {self.lidx[l] for l in p["layers"] if l in self.lidx}
                if p["kind"] in ("pth",):
                    ls = set(range(self.NL))
                net = p["net"]
                ncn = None
                if net and net.startswith("unconnected-") and net not in ncm:
                    ncn, net = net, None
                # axis-aligned extent of the pad in board orientation (for exit stubs / mid-row tests)
                x0_, y0_, x1_, y1_ = poly.bounds
                q = dict(ref=ref, num=p["num"], net=net, X=p["x"], Y=p["y"], W=x1_ - x0_, H=y1_ - y0_, rot=p["rot"],
                         kind=p["kind"], layers=ls, drill=max(p["drill"]), drill_xy=list(p["drill"]), poly=poly,
                         zone_conn=p.get("zone_conn", -1),
                         side=f["side"], cu=list(p["layers"]), spoke_angle=p.get("spoke_angle", 90.0),
                         th_gap=p.get("th_gap"), th_spoke=p.get("th_spoke"), frot=f["rot"],
                         mask_exp=p.get("mask_exp") or 0.0, local_clr=p.get("local_clr"))
                if ncn:
                    q["nc_net"] = ncn       # a one-pad no-connect: its KiCad net (class clearance, router.py)
                self.pads.append(q)
        # netted graphic copper (I133): a copper shape with its own net (a board-level PCB_SHAPE strap / polygon of
        # 3V3 on test board W) is copper KiCad counts as an item of that net, so it must be connected like a
        # pad.  One that does not already touch a pad of its net on its layer becomes a pseudo pad (ref "~GC<k>",
        # kind smd, its exact outline; "graphic": True) - a terminal of its net for every stage built on g.pads.
        # Boards without netted graphic copper are unchanged.
        realnets = {p["net"] for p in self.pads if p["net"] and p["kind"] != "npth"}
        for k, gc in enumerate(bd.get("graphic_copper", [])):
            net = gc.get("net") or None
            if not net or net not in realnets or gc.get("layer") not in self.lidx or not gc.get("poly"):
                continue
            poly = mkpoly(gc["poly"])
            if poly is None or poly.is_empty:
                continue
            l = self.lidx[gc["layer"]]
            if any(p["net"] == net and l in p["layers"] and p["poly"].intersects(poly) for p in self.pads):
                continue                       # already joined to a pad of its net
            c = poly.representative_point()
            x0_, y0_, x1_, y1_ = poly.bounds
            self.pads.append(dict(ref="~GC%d" % k, num="1", net=net, X=c.x, Y=c.y, W=x1_ - x0_, H=y1_ - y0_, rot=0.0,
                                  kind="smd", layers={l}, drill=0.0, drill_xy=[0.0, 0.0], poly=poly, zone_conn=-1,
                                  side="B" if gc["layer"] == bd["layers"][-1]["name"] else "F", cu=[gc["layer"]],
                                  spoke_angle=90.0, th_gap=None, th_spoke=None, frot=0.0, mask_exp=0.0,
                                  local_clr=None, graphic=True))
        self.nets = {}
        for k, p in enumerate(self.pads):
            if p["net"] and p["kind"] != "npth":
                self.nets.setdefault(p["net"], []).append(k)
        # holes: NPTH pads (and their drills) - tracks keep hole_clearance from the hole edge.  Each hole is
        # (x, y, r, pad): a disk of radius r around (x, y), or with setup "slot_holes" an oval drill (slot) is a capsule:
        # pad["hole_seg"] = (ax, ay, bx, by) is its centreline and r its half width (hole_geom / hole_dist).  Without
        # the key an oval drill is a disk of the long axis (test board U H1, a 4 x 1.5 slot: a 4 mm disk walled C14.1)
        # (setup "true_rules" implies it unless "slot_holes" is set explicitly: the slot is the board's real hole)
        self.slot_holes = bool(su.get("slot_holes", su.get("true_rules", False)))
        if self.slot_holes:
            import fillmodel
            fillmodel.SLOT_NPTH = True
        self.holes = []
        for p in self.pads:
            if p["kind"] != "npth":
                continue
            dr = [float(v) for v in (p["drill_xy"] or [0.0, 0.0])]
            r = max(dr) / 2 if max(dr) > 0 else max(p["W"], p["H"]) / 2
            if self.slot_holes and min(dr) > 0 and max(dr) - min(dr) > 1e-6:
                r = min(dr) / 2
                ux, uy = _long_axis(p["poly"], p["rot"], dr[0] >= dr[1])
                h = (max(dr) - min(dr)) / 2
                p["hole_seg"] = (p["X"] - ux * h, p["Y"] - uy * h, p["X"] + ux * h, p["Y"] + uy * h)
            self.holes.append((p["X"], p["Y"], r, p))
        # PTH drills for via hole-to-hole spacing
        self.drills = [(p["X"], p["Y"], p["drill"] / 2) for p in self.pads if p["kind"] == "pth" and p["drill"] > 0]

    # ------------------------------------------------------------- helpers
    @staticmethod
    def hole_geom(h):
        """centre geometry of a hole (x, y, r, pad) from self.holes: its distance minus r is the distance to the hole
        edge (a Point, or the slot centreline as a LineString)."""
        x, y, r, p = h
        sg = p.get("hole_seg") if isinstance(p, dict) else None
        if sg:
            return LineString([(sg[0], sg[1]), (sg[2], sg[3])])
        return Point(x, y)

    @staticmethod
    def hole_ends(h):
        """((ax, ay), (bx, by)) of a hole's centre segment (both the centre for a round hole)."""
        x, y, r, p = h
        sg = p.get("hole_seg") if isinstance(p, dict) else None
        return ((sg[0], sg[1]), (sg[2], sg[3])) if sg else ((x, y), (x, y))

    def hole_dist(self, h, X, Y):
        """distance from points (arrays X, Y) to the edge of hole h (negative inside)."""
        (ax, ay), (bx, by) = self.hole_ends(h)
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 <= 0:
            return np.hypot(X - ax, Y - ay) - h[2]
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0.0, 1.0)
        return np.hypot(X - (ax + t * dx), Y - (ay + t * dy)) - h[2]

    def ij(self, x, y):
        return int((y - self.y0) / self.step), int((x - self.x0) / self.step)

    def xy(self, i, j):
        return self.x0 + (j + 0.5) * self.step, self.y0 + (i + 0.5) * self.step

    def sub(self, geom, d):
        """(i0, j0, mask) of cells whose centre is within distance d (< d + tiny) of geom (d may be negative:
        inside by at least -d)."""
        s = self.step
        x0, y0, x1, y1 = geom.bounds
        g = max(d, 0) + s
        i0, j0 = self.ij(x0 - g, y0 - g); i1, j1 = self.ij(x1 + g, y1 + g)
        i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(i1 + 1, self.ni - 1), min(j1 + 1, self.nj - 1)
        if i1 < i0 or j1 < j0:
            return i0, j0, np.zeros((0, 0), bool)
        X = self.X[i0:i1 + 1, j0:j1 + 1]; Y = self.Y[i0:i1 + 1, j0:j1 + 1]
        if d >= 0:
            m = shapely.dwithin(geom, shapely.points(X.ravel(), Y.ravel()), d).reshape(X.shape)
            if d > 0:
                # dwithin is <=; strict < d for clearance (exactly-at-limit is legal)
                dd = shapely.distance(geom, shapely.points(X[m], Y[m]))
                mm = np.zeros_like(m); mm[m] = dd < d - 1e-6
                m = mm | shapely.contains_xy(geom, X, Y)
        else:
            inner = geom.buffer(d)
            m = shapely.contains_xy(inner, X, Y) if not inner.is_empty else np.zeros(X.shape, bool)
        return i0, j0, m

    def stamp(self, arr, sub, val=True):
        i0, j0, m = sub
        if m.size:
            v = arr[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
            v[m] = val
