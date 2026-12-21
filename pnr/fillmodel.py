"""fillmodel.py - raster model of KiCad 9's zone fill and of pour / plane connectivity.

Predicts, without KiCad, what the zone filler will make of a routed board and how many "unconnected items" KiCad's
DRC will then report for every net that owns a copper zone.  Port of the 2026-11-19 prototype
(research notes, not included), with arcs, island removal modes / minimum island area,
thermal-spoke resolution (spoke tip test, starved-thermal count) and two entry points:

  predict_route(bd, route, su=None, res=0.1)   exported copper (route.json) on the board extract (runs/extract)
  predict_board(bd, res=0.1)                    a board extract that carries its own copper (tracks / arcs / vias)
  predict_router(R)                              the router's grid state (pnr.router.Router), on its own lattice

All return a FillResult:
  .nets[net]      NetResult: groups (connected components over fill + same-net copper, joined through vias and
                  PTH pads, main group first), .unconnected (= groups - 1, KiCad's count of ratsnest edges),
                  .stranded (groups other than the main one), .stranded_pads
  .fill(net, layer)   predicted fill of the net on that layer (bool raster, full size)
  .starved        thermal pads predicted to get fewer spokes than KiCad asks for (DRC starved_thermal)
  .raster         the lattice (x0, y0, step, ni, nj); cell (i, j) has its centre at
                  (x0 + (j + 0.5) step, y0 + (i + 0.5) step), the convention of pnr.grid.Grid

Model, per zone and copper layer, zones in decreasing priority (KiCad's ZONE_FILLER; ties broken by zone UUID):
  1. slack field s(x) = min over constraints of (distance to the constraint - its clearance), exact from the
     geometry at every cell centre (numba kernels, no raster erosion):
       zone outline (inside positive), board edge - edge clearance, no-pour rule areas, other-net copper
       (pads, tracks, arcs, vias) - pair clearance, other-net drills and NPTH holes - hole clearance, same-net
       thermal pads - thermal gap, same-net no-connection pads - zone clearance, higher-priority other-net fills.
     pair clearance = the pad's (or its footprint's) clearance override when it has one, else
     max(zone clearance, both nets' netclass clearance); never below the board minimum.
  2. min-width opening: eroded = s > min_w / 2 (exact, less erode_tol cells of slack for necks the raster cannot
     resolve), fill = dilate(eroded, min_w / 2) & (s > 0).
  3. thermal spokes: 4 per thermal pad (spoke angle + pad rotation + k * 90 deg), laid out on the pad's bounding
     box in the spoke frame.  A spoke is made when its end point, just outside the relief, lies in the opened fill
     (KiCad hit-tests it against the fill deflated and re-inflated by min_w / 2): evaluated exactly on a fine local
     lattice (fine, tip_tol).  Second chance as in KiCad: two failed spokes whose ends lie in each other are both
     made (unless they cross a third same-net pad's relief).  Spoke copper is clipped by the foreign clearances (KiCad
     subtracts the clearance holes after adding the spokes) and must still run from the pad to the fill.  A pad with
     fewer spokes than min_resolved_spokes (2, or the board's .kicad_dru rule) is reported starved.
  4. island removal: a fill component that touches no same-net copper on its layer (pads through spokes or solid
     connection, tracks, arcs, vias) is removed (island mode 0), kept (mode 1), or removed below min_island mm^2
     (mode 2).  A zone layer whose whole fill touches no copper keeps it all (KiCad only removes islands beside a
     connected piece).
  5. connectivity per net: 8-connected components of (same-net copper | fills | spokes) per layer, joined across
     layers by vias (top..bot span) and PTH pads.  Every group holding a copper item is one KiCad cluster;
     unconnected = clusters - 1.  Fill-only islands (kept by island mode 1 / 2) are listed apart: KiCad's ratsnest
     does not count them.
     KiCad's item rules (2026-11-20, research notes; option track_anchors): pads and vias join a
     fill piece by their shape; tracks and arcs only by an end point inside the fill (CN_VISITOR::
     checkZoneItemConnection), also for island removal; track to pad / via / track by overlap, except custom-shape
     pads (an end point inside the pad polygon, or the pad centre inside the track).  At 0.05 mm the fill pieces
     are 4-connected (a diagonal-only cell contact is a neck below min_w).

Agreement with KiCad (offline test and report, not included): 91 / 93
zone nets exact at 0.1 mm (93 / 93 at 0.05 mm) on the E1 set, 19 / 23 on held-out runs, fill IoU median 0.99;
under 1 s per evaluation at 0.1 mm on the largest board.

Limits: custom .kicad_dru clearance rules other than min_resolved_spokes are ignored; hatched fills are filled
solid; KiCad 9 jumper pad groups are not modelled; footprint clearance overrides and zone UUIDs are read from the
.kicad_pcb named in bd["src"] (without it: no overrides, equal priorities do not knock each other out); the raster
decides connectivity at the cell size, so a neck within a few hundredths of a mm of min_w can go either way.
"""
import math
import time
import collections

import numpy as np
import shapely
from numba import njit
from scipy import ndimage

BIG = 1.0e9
SUB = "\t"              # sub-net separator of pnr.router (net + SUB + suffix)
EIGHT = np.ones((3, 3), bool)

# KiCad ZONE_CONNECTION
ZC_INHERIT, ZC_NONE, ZC_THERMAL, ZC_FULL, ZC_THT_THERMAL = -1, 0, 1, 2, 3


# ======================================================================== numba kernels
@njit(cache=True)
def _seg_d2(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    L2 = dx * dx + dy * dy
    t = 0.0
    if L2 > 0.0:
        t = ((px - ax) * dx + (py - ay) * dy) / L2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
    qx = ax + t * dx - px
    qy = ay + t * dy - py
    return qx * qx + qy * qy


@njit(cache=True)
def _crange(lo, hi, o, s, g0, n):
    """cell index range [a, b] (window indices) whose centres o + (k + g0 + 0.5) s lie in [lo, hi]."""
    a = int(math.floor((lo - o) / s - 0.5)) - g0
    b = int(math.ceil((hi - o) / s - 0.5)) - g0
    if a < 0:
        a = 0
    if b > n - 1:
        b = n - 1
    return a, b


@njit(cache=True)
def _stamp_caps(F, gi0, gj0, x0, y0, s, caps, sel, clr, reach):
    """F = min(F, dist(cell, capsule) - clr) for the selected capsules (x1, y1, x2, y2, radius); only cells where the
    value can be < reach are visited."""
    ni, nj = F.shape
    for q in range(sel.shape[0]):
        k = sel[q]
        ax = caps[k, 0]; ay = caps[k, 1]; bx = caps[k, 2]; by = caps[k, 3]; r = caps[k, 4]
        c = clr[q]
        R = r + c + reach
        ja, jb = _crange(min(ax, bx) - R, max(ax, bx) + R, x0, s, gj0, nj)
        ia, ib = _crange(min(ay, by) - R, max(ay, by) + R, y0, s, gi0, ni)
        for i in range(ia, ib + 1):
            py = y0 + (i + gi0 + 0.5) * s
            for j in range(ja, jb + 1):
                px = x0 + (j + gj0 + 0.5) * s
                d = math.sqrt(_seg_d2(px, py, ax, ay, bx, by)) - r - c
                if d < F[i, j]:
                    F[i, j] = d


@njit(cache=True)
def _stamp_polys(F, gi0, gj0, x0, y0, s, V, rptr, pptr, pbb, sel, clr, reach):
    """F = min(F, signed dist(cell, polygon) - clr) for the selected polygons (negative inside; rings even-odd)."""
    ni, nj = F.shape
    for q in range(sel.shape[0]):
        k = sel[q]
        c = clr[q]
        R = c + reach
        ja, jb = _crange(pbb[k, 0] - R, pbb[k, 2] + R, x0, s, gj0, nj)
        ia, ib = _crange(pbb[k, 1] - R, pbb[k, 3] + R, y0, s, gi0, ni)
        for i in range(ia, ib + 1):
            py = y0 + (i + gi0 + 0.5) * s
            for j in range(ja, jb + 1):
                px = x0 + (j + gj0 + 0.5) * s
                inside = False
                dm = BIG
                for rg in range(pptr[k], pptr[k + 1]):
                    a = rptr[rg]
                    b = rptr[rg + 1]
                    for e in range(a, b):
                        e2 = e + 1 if e + 1 < b else a
                        x1 = V[e, 0]; y1 = V[e, 1]; x2 = V[e2, 0]; y2 = V[e2, 1]
                        if (y1 > py) != (y2 > py):
                            if px < (x2 - x1) * (py - y1) / (y2 - y1) + x1:
                                inside = not inside
                        d2 = _seg_d2(px, py, x1, y1, x2, y2)
                        if d2 < dm:
                            dm = d2
                d = math.sqrt(dm)
                if inside:
                    d = -d
                d -= c
                if d < F[i, j]:
                    F[i, j] = d


@njit(cache=True)
def _region(F, gi0, gj0, x0, y0, s, V, rptr, band):
    """signed distance to the boundary of a region given as rings (even-odd), positive inside, exact within band
    of the boundary and +-band elsewhere."""
    ni, nj = F.shape
    nr = rptr.shape[0] - 1
    xs = np.empty(rptr[nr] + 1)
    ins = np.zeros((ni, nj), np.bool_)
    for i in range(ni):
        py = y0 + (i + gi0 + 0.5) * s
        cnt = 0
        for rg in range(nr):
            a = rptr[rg]
            b = rptr[rg + 1]
            for e in range(a, b):
                e2 = e + 1 if e + 1 < b else a
                y1 = V[e, 1]; y2 = V[e2, 1]
                if (y1 > py) != (y2 > py):
                    x1 = V[e, 0]; x2 = V[e2, 0]
                    xs[cnt] = (x2 - x1) * (py - y1) / (y2 - y1) + x1
                    cnt += 1
        xx = np.sort(xs[:cnt])
        p = 0
        for j in range(nj):
            px = x0 + (j + gj0 + 0.5) * s
            while p < cnt and xx[p] <= px:
                p += 1
            if p % 2 == 1:
                ins[i, j] = True
    for i in range(ni):
        for j in range(nj):
            F[i, j] = band if ins[i, j] else -band
    for rg in range(nr):
        a = rptr[rg]
        b = rptr[rg + 1]
        for e in range(a, b):
            e2 = e + 1 if e + 1 < b else a
            x1 = V[e, 0]; y1 = V[e, 1]; x2 = V[e2, 0]; y2 = V[e2, 1]
            ja, jb = _crange(min(x1, x2) - band, max(x1, x2) + band, x0, s, gj0, nj)
            ia, ib = _crange(min(y1, y2) - band, max(y1, y2) + band, y0, s, gi0, ni)
            for i in range(ia, ib + 1):
                py = y0 + (i + gi0 + 0.5) * s
                for j in range(ja, jb + 1):
                    px = x0 + (j + gj0 + 0.5) * s
                    d = math.sqrt(_seg_d2(px, py, x1, y1, x2, y2))
                    if ins[i, j]:
                        if d < F[i, j]:
                            F[i, j] = d
                    else:
                        if -d > F[i, j]:
                            F[i, j] = -d


@njit(cache=True)
def _dilate(E, offs):
    """binary dilation of E by the cell offsets (only boundary cells are expanded)."""
    ni, nj = E.shape
    out = E.copy()
    for i in range(ni):
        for j in range(nj):
            if not E[i, j]:
                continue
            if 0 < i < ni - 1 and 0 < j < nj - 1 and E[i - 1, j] and E[i + 1, j] and E[i, j - 1] and E[i, j + 1]:
                continue
            for q in range(offs.shape[0]):
                a = i + offs[q, 0]
                b = j + offs[q, 1]
                if 0 <= a < ni and 0 <= b < nj:
                    out[a, b] = True
    return out


def _in_rings(x, y, rings):
    """even-odd point-in-polygon of arrays x, y against a pad's rings (outer rings and holes)."""
    inside = np.zeros(len(x), bool)
    for r in rings:
        xa, ya = r[:, 0], r[:, 1]
        xb, yb = np.roll(xa, -1), np.roll(ya, -1)
        for k in range(len(xa)):
            c = (ya[k] > y) != (yb[k] > y)
            if c.any():
                xi = xa[k] + (y - ya[k]) * (xb[k] - xa[k]) / np.where(yb[k] != ya[k], yb[k] - ya[k], 1.0)
                inside ^= c & (x < xi)
    return inside


def _ring_like(p):
    """a custom pad whose copper is a ring (fill area well below its convex hull): KiCad 9 connects tracks to such a
    pad (an unfilled circle primitive) only through its anchor shape, as measured on test board G MK2.3."""
    if p.get("shape") != 6:
        return False
    if "_ring" not in p:
        try:
            import shapely
            P = shapely.Polygon(p["rings"][0], p["rings"][1:]) if len(p["rings"]) > 1 else shapely.Polygon(p["rings"][0])
            p["_ring"] = bool(P.area < 0.8 * P.convex_hull.area)
        except Exception:
            p["_ring"] = False
    return p["_ring"]


def _in_spoke_any(X, Y, cx, cy, ca, sa, length, hw):
    u = (X - cx) * ca + (Y - cy) * sa
    v = -(X - cx) * sa + (Y - cy) * ca
    return bool(((u >= 0) & (u <= length) & (np.abs(v) <= hw)).any())


def _in_spoke(x, y, cx, cy, ca, sa, length, hw):
    """point (x, y) inside the spoke rectangle from (cx, cy) along (ca, sa), length, half width hw."""
    u = (x - cx) * ca + (y - cy) * sa
    v = -(x - cx) * sa + (y - cy) * ca
    return -1e-6 <= u <= length + 1e-6 and abs(v) <= hw + 1e-6


# ======================================================================== geometry containers
class Raster:
    def __init__(self, x0, y0, step, ni, nj):
        self.x0, self.y0, self.step, self.ni, self.nj = float(x0), float(y0), float(step), int(ni), int(nj)

    @classmethod
    def around(cls, bounds, step, margin=1.0):
        x0, y0, x1, y1 = bounds
        x0 -= margin; y0 -= margin
        return cls(x0, y0, step, int(math.ceil((y1 + margin - y0) / step)), int(math.ceil((x1 + margin - x0) / step)))

    def ij(self, x, y):
        return int(math.floor((y - self.y0) / self.step)), int(math.floor((x - self.x0) / self.step))

    def xy(self, i, j):
        return self.x0 + (j + 0.5) * self.step, self.y0 + (i + 0.5) * self.step

    def window(self, bb, pad):
        """(i0, i1, j0, j1) cell window (end exclusive) covering bounds bb grown by pad, clipped to the raster."""
        s = self.step
        j0 = max(int(math.floor((bb[0] - pad - self.x0) / s)), 0)
        i0 = max(int(math.floor((bb[1] - pad - self.y0) / s)), 0)
        j1 = min(int(math.ceil((bb[2] + pad - self.x0) / s)) + 1, self.nj)
        i1 = min(int(math.ceil((bb[3] + pad - self.y0) / s)) + 1, self.ni)
        return i0, max(i1, i0), j0, max(j1, j0)


def _rings(polys):
    """board-JSON polygons [{"outer", "holes"}] -> list of (k, 2) rings (closing vertex dropped)."""
    out = []
    for o in polys or []:
        for r in [o["outer"]] + list(o.get("holes") or []):
            if len(r) >= 3:
                a = np.asarray(r, np.float64)
                if np.allclose(a[0], a[-1]):
                    a = a[:-1]
                if len(a) >= 3:
                    out.append(a)
    return out


def _ring_arrays(rings):
    if not rings:
        return np.zeros((1, 2)), np.zeros(1, np.int64)
    V = np.concatenate(rings)
    rptr = np.zeros(len(rings) + 1, np.int64)
    rptr[1:] = np.cumsum([len(r) for r in rings])
    return V, rptr


class PolySet:
    """polygons (each a list of rings) packed for the numba kernels."""

    def __init__(self):
        self.rings, self.pr, self.bb = [], [0], []

    def add(self, rings):
        self.rings += rings
        self.pr.append(len(self.rings))
        allv = np.concatenate(rings)
        self.bb.append([allv[:, 0].min(), allv[:, 1].min(), allv[:, 0].max(), allv[:, 1].max()])
        return len(self.bb) - 1

    def pack(self):
        self.V, self.rptr = _ring_arrays(self.rings)
        self.pptr = np.asarray(self.pr, np.int64)
        self.pbb = np.asarray(self.bb, np.float64).reshape(-1, 4)
        return self


def _arc_points(a, m, b, maxerr=0.005):
    """points of the circular arc a -> m -> b (chord error <= maxerr)."""
    (ax, ay), (mx, my), (bx, by) = a, m, b
    d = 2 * (ax * (my - by) + mx * (by - ay) + bx * (ay - my))
    if abs(d) < 1e-12:
        return [a, b]
    ux = ((ax * ax + ay * ay) * (my - by) + (mx * mx + my * my) * (by - ay) + (bx * bx + by * by) * (ay - my)) / d
    uy = ((ax * ax + ay * ay) * (bx - mx) + (mx * mx + my * my) * (ax - bx) + (bx * bx + by * by) * (mx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    t0 = math.atan2(ay - uy, ax - ux); tm = math.atan2(my - uy, mx - ux); t1 = math.atan2(by - uy, bx - ux)

    def norm(t):
        return (t - t0) % (2 * math.pi)
    sweep = norm(t1)
    if norm(tm) > sweep:                        # the arc runs the other way
        sweep = sweep - 2 * math.pi
    dt = 2 * math.acos(max(-1.0, min(1.0, 1 - maxerr / max(r, 1e-9))))
    n = max(2, int(math.ceil(abs(sweep) / max(dt, 1e-3))) + 1)
    return [(ux + r * math.cos(t0 + sweep * k / (n - 1)), uy + r * math.sin(t0 + sweep * k / (n - 1))) for k in range(n)]


# ======================================================================== board model
_PCB_INFO = {}


def _pcb_info(path):
    """what the zone fill needs from a .kicad_pcb (KiCad 7-9 formats) that extract.py does not carry:
    zones  [(uuid, layers, net name)] of the board-level zones in file order (equal-priority tie-break)
    fp_clr {footprint reference: footprint-level clearance override}"""
    import os
    import re
    if not path or not os.path.exists(path):
        return dict(zones=[], fp_clr={})
    if path in _PCB_INFO:
        return _PCB_INFO[path]
    text = open(path, encoding="utf-8", errors="replace").read()
    tok = re.compile(r'\(|\)|"(?:[^"\\]|\\.)*"')
    zones, fp_clr = [], {}
    depth, start = 0, None
    blocks = []
    for m in tok.finditer(text):
        t = m.group()
        if t == "(":
            depth += 1
            if depth == 2:
                start = m.start()
        elif t == ")":
            if depth == 2 and start is not None:
                blocks.append((start, m.end()))
                start = None
            depth -= 1
    for s0, s1 in blocks:
        head = text[s0 + 1:s0 + 12]
        if head.startswith("zone"):
            blk = text[s0:s1]
            mu = re.search(r'\((?:uuid|tstamp) "?([0-9a-fA-F-]+)"?\)', blk)
            ml = re.search(r'\(layers? ((?:"[^"]*"\s*)+)\)', blk)
            mn = re.search(r'\(net_name "([^"]*)"\)', blk)
            zones.append((mu.group(1).lower() if mu else "", re.findall(r'"([^"]+)"', ml.group(1)) if ml else [],
                          mn.group(1) if mn else None, "(teardrop" in blk))
        elif head.startswith("footprint"):
            blk = text[s0:s1]
            mr = re.search(r'\(property "Reference" "([^"]*)"', blk) or re.search(r'\(fp_text reference "([^"]*)"', blk)
            # footprint-level "(clearance x)": a direct child of the footprint block
            dep = 0
            for m in tok.finditer(blk):
                t = m.group()
                if t == "(":
                    dep += 1
                    if dep == 2 and blk.startswith("(clearance ", m.start()):
                        mc = re.match(r"\(clearance ([\d.]+)\)", blk[m.start():m.start() + 40])
                        if mc and mr:
                            fp_clr[mr.group(1)] = float(mc.group(1))
                elif t == ")":
                    dep -= 1
    _PCB_INFO[path] = dict(zones=zones, fp_clr=fp_clr)
    return _PCB_INFO[path]


def _zone_uuids(path):
    return _pcb_info(path)["zones"]


def _fp_clearances(path):
    return _pcb_info(path)["fp_clr"]


# setup "slot_holes" (pnr/grid.py sets it when a Grid is built with the key): oval NPTH drills are capsules, not disks
# of the long axis.  Module level because the fill model is built from the board extract alone (no setup).
SLOT_NPTH = False


class Board:
    """everything of a board the fill depends on, except the routed copper: layers, outline, zones, rule areas,
    pads, holes, net classes.  Built once per board; copper is added per evaluation (Copper)."""

    def __init__(self, bd, pcb=None):
        """bd: board JSON (pnr/kicad/extract.py).  pcb: the .kicad_pcb it came from (default bd["src"] when that file
        exists); only read for footprint-level clearance overrides, which the extract does not carry."""
        self.bd = bd
        self.layers = [l["name"] for l in bd["layers"]]
        self.lidx = {l: k for k, l in enumerate(self.layers)}
        r = bd.get("rules") or {}
        self.min_clr = float(r.get("min_clearance") or 0.0)
        self.hole_clr = float(r.get("hole_clearance") or 0.0)
        self.edge_clr = float(r.get("edge_clearance") or 0.0)
        ncs = r.get("netclasses") or {}
        dflt = float((ncs.get("Default") or {}).get("clearance") or 0.0)
        self.net_clr = {}
        for n, v in (bd.get("nets") or {}).items():
            # a KiCad 9 composite class ("Power,Default": the net is in several classes) clears by the largest of
            # its classes, as the router (pnr/setup.py cls_clr) and pnr/viasites.py resolve it (I136: the whole
            # string was looked up, missed, and the fill kept only the Default 0.15 from Power 0.2 copper)
            cs = [(ncs.get(q) or {}).get("clearance") for q in (v.get("cls") or v.get("class") or "Default").split(",")]
            cs = [float(c) for c in cs if c is not None]
            self.net_clr[n] = max(cs) if cs else float(dflt)
        self.dflt_clr = dflt
        self.min_spokes = 2
        dru = bd.get("dru") or ""
        import re
        m = re.search(r"min_resolved_spokes\s+(\d+)", dru)
        if m:
            self.min_spokes = int(m.group(1))
        # nets: name -> id (None / unconnected -> -1)
        names = sorted({p["net"] for f in bd["fps"].values() for p in f["pads"] if p.get("net")} |
                       {z["net"] for z in bd["zones"] if not z.get("rule_area") and z.get("net")})
        self.netid = {n: k for k, n in enumerate(names)}
        self.netname = names
        # outline
        orings = _rings(bd.get("outline"))
        if not orings:
            x0, y0, x1, y1 = bd["bbox"]
            orings = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)]
        self.outline_V, self.outline_rptr = _ring_arrays(orings)
        allv = self.outline_V
        self.bounds = (allv[:, 0].min(), allv[:, 1].min(), allv[:, 0].max(), allv[:, 1].max())
        # zones and rule areas
        self.zones = []
        self.keepouts = collections.defaultdict(list)          # layer -> [rings]
        for k, z in enumerate(bd["zones"]):
            if z.get("rule_area"):
                if z.get("no_pour"):
                    for l in z["layers"]:
                        rr = _rings(z["outline"])
                        if rr:
                            self.keepouts[l].append(rr)
                continue
            if not z.get("net") or z["net"] not in self.netid:
                continue
            rr = _rings(z["outline"])
            if not rr:
                continue
            V, rptr = _ring_arrays(rr)
            self.zones.append(dict(k=k, z=z, net=z["net"], nid=self.netid[z["net"]],
                                   layers=[l for l in z["layers"] if l in self.lidx], prio=int(z.get("priority") or 0),
                                   V=V, rptr=rptr, bb=(V[:, 0].min(), V[:, 1].min(), V[:, 0].max(), V[:, 1].max()),
                                   clr=float(z.get("clearance") or 0.0), min_w=float(z.get("min_w") or 0.25),
                                   conn=int(z.get("connection", 1) if z.get("connection") is not None else 1),
                                   gap=float(z.get("th_gap") or 0.5), spoke=float(z.get("th_spoke") or 0.5),
                                   island=int(z.get("island_mode") or 0), min_island=float(z.get("min_island") or 0.0)))
        self.zone_nets = sorted({z["net"] for z in self.zones})
        # equal priorities: KiCad breaks the tie by zone UUID (ZONE::HigherPriority), which the extract does not
        # carry; read from the .kicad_pcb when it is there (test board C: +3.3V and GND share In2 at priority 0)
        uu = _zone_uuids(pcb if pcb is not None else bd.get("src"))
        top = [k for k, z in enumerate(bd["zones"]) if not z.get("fp")]
        if len(uu) != len(top):
            # a board model without its teardrop zones (flow.py drops them with the stripped tracks)
            uu = [u for u in uu if not u[3]]
        if len(uu) == len(top) and all(u[2] == bd["zones"][k].get("net") or bd["zones"][k].get("rule_area")
                                       for u, k in zip(uu, top)):
            byk = {k: u[0] for u, k in zip(uu, top)}
            for Z in self.zones:
                Z["uuid"] = byk.get(Z["k"], "")
        for Z in self.zones:
            Z["rank"] = (Z["prio"], Z.get("uuid", ""))
        # pads (polygons, one per pad, shared by its copper layers) and holes
        self.pads = []
        self.pad_polys = PolySet()
        holes = []
        hovr = []               # per fixed hole: an NPTH pad's local clearance override (KiCad keeps max(override,
        fpc = _fp_clearances(pcb if pcb is not None else bd.get("src"))   # hole clearance) from it), else 0
        from grid import nc_multi
        ncm = nc_multi(bd)
        for ref, f in bd["fps"].items():
            for p in f["pads"]:
                net = p.get("net") or None
                if net and net.startswith("unconnected-") and net not in ncm and                         abs(self.net_clr.get(net, self.dflt_clr) - self.dflt_clr) < 1e-9:
                    net = None      # a one-pad no-connect: no net (a several-pad one is a real net, grid.nc_multi;
                    #                 a one-pad one of another class keeps its net for its class clearance)
                nid = self.netid.get(net, -1) if net else -1
                kind = p["kind"]
                if kind == "pth":
                    ls = [l for l in self.layers if l in p["layers"]] or list(self.layers)
                elif kind == "npth":
                    ls = []
                else:
                    ls = [l for l in p["layers"] if l in self.lidx]
                rr = _rings(p.get("poly"))
                if not rr:
                    rad = max(p["w"], p["h"]) / 2
                    t = np.linspace(0, 2 * np.pi, 33)[:-1]
                    rr = [np.stack([p["x"] + rad * np.cos(t), p["y"] + rad * np.sin(t)], 1)]
                pi = self.pad_polys.add(rr) if ls else -1
                dr0 = p.get("drill") or [0, 0]
                dr = max(dr0) if isinstance(dr0, (list, tuple)) else float(dr0)
                if dr and dr > 0:
                    seg = None
                    if SLOT_NPTH and kind == "npth" and isinstance(dr0, (list, tuple)) and min(dr0) > 0 and \
                            max(dr0) - min(dr0) > 1e-6:
                        # an oval NPTH drill (slot) as a capsule (setup "slot_holes"; pnr/grid.py)
                        import shapely
                        from grid import _long_axis
                        ux, uy = _long_axis(shapely.Polygon(rr[0]), p.get("rot"), dr0[0] >= dr0[1])
                        hl = (max(dr0) - min(dr0)) / 2
                        seg = (p["x"] - ux * hl, p["y"] - uy * hl, p["x"] + ux * hl, p["y"] + uy * hl)
                        dr = min(dr0)
                    holes.append((p["x"], p["y"], dr / 2, nid if kind == "pth" else -1, kind == "npth") +
                                 ((seg,) if seg else ()))
                    o = (p.get("local_clr") or f.get("local_clr") or fpc.get(ref)) if kind == "npth" else None
                    hovr.append(float(o) if o else 0.0)
                self.pads.append(dict(ref=ref, num=p["num"], net=net, nid=nid, x=p["x"], y=p["y"], w=p["w"], h=p["h"],
                                      rot=float(p.get("rot") or 0.0), kind=kind, layers=ls, poly=pi,
                                      zone_conn=p.get("zone_conn", -1), th_gap=p.get("th_gap"),
                                      th_spoke=p.get("th_spoke"), spoke_angle=p.get("spoke_angle"),
                                      local_clr=p.get("local_clr"), rings=rr, shape=p.get("shape")))
        self.pad_polys.pack()
        self.pad_layer_sel = {l: np.array([k for k, p in enumerate(self.pads) if l in p["layers"]], np.int64)
                              for l in self.layers}
        self.pad_nid = np.array([p["nid"] for p in self.pads], np.int64)
        self.pad_poly = np.array([p["poly"] for p in self.pads], np.int64)
        # clearance override of each pad (its own, else its footprint's): it replaces the zone / netclass clearance
        # (test board D: A1 has a footprint clearance of 0.2, its pads get 0.2 from a 0.5 mm zone)
        self.pad_ovr = np.array([float(p["local_clr"]) if p["local_clr"] else fpc.get(p["ref"], 0.0) for p in self.pads])
        self.fixed_holes = holes
        self.fixed_hovr = hovr
        # keep-out poly sets per layer
        self.keep_ps = {}
        for l, lst in self.keepouts.items():
            ps = PolySet()
            for rr in lst:
                ps.add(rr)
            self.keep_ps[l] = ps.pack()
        self._edge_cache = {}

    @property
    def nclr_arr(self):
        """netclass clearance per net id, index -1 (no net) = the default class."""
        if getattr(self, "_nclr_arr", None) is None:
            a = [self.nclr(k) for k in range(len(self.netname))] + [self.dflt_clr]
            self._nclr_arr = np.asarray(a, np.float64)
        return self._nclr_arr

    def nclr(self, nid):
        return self.net_clr.get(self.netname[nid], self.dflt_clr) if nid >= 0 else self.dflt_clr

    def edge_field(self, ras, band=3.0):
        key = (ras.x0, ras.y0, ras.step, ras.ni, ras.nj)
        if key not in self._edge_cache:
            F = np.empty((ras.ni, ras.nj), np.float64)
            _region(F, 0, 0, ras.x0, ras.y0, ras.step, self.outline_V, self.outline_rptr, band)
            self._edge_cache = {key: F}
        return self._edge_cache[key]


class Copper:
    """routed copper: tracks (and arcs as chords) and vias, as capsules per layer, plus via holes."""

    def __init__(self, board, tracks=(), arcs=(), vias=()):
        B = board
        caps = collections.defaultdict(list)
        cnet = collections.defaultdict(list)
        kind = collections.defaultdict(list)    # 0 track, 1 via, 2 arc chord (inner end points are not anchors)
        self.anchors = collections.defaultdict(list)   # layer -> [(x, y, net id, cap index)] track / arc end points
        for t in tracks:
            l = t["layer"]
            if l not in B.lidx:
                continue
            n = B.netid.get(t["net"], -1) if t.get("net") else -1
            self.anchors[l].append((t["a"][0], t["a"][1], n, len(caps[l])))
            self.anchors[l].append((t["b"][0], t["b"][1], n, len(caps[l])))
            caps[l].append((t["a"][0], t["a"][1], t["b"][0], t["b"][1], t["w"] / 2))
            cnet[l].append(n)
            kind[l].append(0)
        for t in arcs:
            l = t["layer"]
            if l not in B.lidx:
                continue
            pts = _arc_points(t["a"], t["m"], t["b"])
            n = B.netid.get(t["net"], -1) if t.get("net") else -1
            self.anchors[l].append((pts[0][0], pts[0][1], n, len(caps[l])))
            for a, b in zip(pts, pts[1:]):
                caps[l].append((a[0], a[1], b[0], b[1], t["w"] / 2))
                cnet[l].append(n)
                kind[l].append(2)
            self.anchors[l].append((pts[-1][0], pts[-1][1], n, len(caps[l]) - 1))
        self.vias = []
        self.via_r = []         # radius of each via in self.vias
        holes = list(B.fixed_holes)
        for v in vias:
            n = B.netid.get(v["net"], -1) if v.get("net") else -1
            top, bot = v.get("top"), v.get("bot")
            if top in B.lidx and bot in B.lidx:
                a, b = sorted((B.lidx[top], B.lidx[bot]))
                ls = B.layers[a:b + 1]
            else:
                ls = list(B.layers)
            for l in ls:
                caps[l].append((v["x"], v["y"], v["x"], v["y"], v["d"] / 2))
                cnet[l].append(n)
                kind[l].append(1)
            self.vias.append((v["x"], v["y"], n, ls))
            self.via_r.append(v["d"] / 2)
            holes.append((v["x"], v["y"], v["drill"] / 2, n, False))
        self.caps = {l: np.asarray(caps[l], np.float64).reshape(-1, 5) for l in B.layers}
        self.cnet = {l: np.asarray(cnet[l], np.int64) for l in B.layers}
        self.kind = {l: np.asarray(kind[l], np.int64) for l in B.layers}
        h = np.asarray([(t[5] + (t[2],)) if len(t) > 5 else (t[0], t[1], t[0], t[1], t[2]) for t in holes],
                       np.float64).reshape(-1, 5)
        self.holes = h
        self.hnet = np.asarray([t[3] for t in holes], np.int64)
        self.hnpth = np.asarray([t[4] for t in holes], bool)
        self.hovr = np.asarray(list(B.fixed_hovr) + [0.0] * (len(holes) - len(B.fixed_hovr)), np.float64)


# ======================================================================== results
class Group:
    def __init__(self):
        self.layers = set()
        self.area = 0.0            # mm^2 of fill
        self.pads = []             # "ref.num"
        self.vias = 0
        self.cells = {}            # layer -> (component label) list
        self.pt = None             # a point of the group (x, y, layer)
        self.copper = False        # holds a copper item of the net (pad, track, arc, via), not only fill

    def __repr__(self):
        return "Group(%.1f mm2, layers %s, %d pads %s, %d vias, at %s)" % (
            self.area, sorted(self.layers), len(self.pads), self.pads[:6], self.vias,
            None if self.pt is None else "(%.2f, %.2f) %s" % self.pt)


class NetResult:
    def __init__(self, net, groups, islands=()):
        self.net = net
        self.groups = groups              # main group first; every group holds copper (a KiCad cluster)
        self.islands = list(islands)      # fill-only islands (kept by island mode 1 / 2; not KiCad clusters)
        self.unconnected = max(len(groups) - 1, 0)

    @property
    def main(self):
        return self.groups[0] if self.groups else None

    @property
    def stranded(self):
        return self.groups[1:]

    @property
    def stranded_pads(self):
        return [p for g in self.groups[1:] for p in g.pads]

    def __repr__(self):
        return "NetResult(%s: %d groups, unconnected %d)" % (self.net, len(self.groups), self.unconnected)


class FillResult:
    def __init__(self, raster, layers):
        self.raster = raster
        self.layers = layers
        self.zone_fill = {}               # (zone index in bd["zones"], layer) -> (i0, j0, bool window)
        self.zone_net = {}
        self.nets = {}
        self.labels = {}                  # (net, layer) -> (i0, j0, labels): components of copper | fill (crop)
        self.starved = []                 # (ref, num, layer, spokes, needed): KiCad's starved_thermal items
        self.spokes = {}                  # (ref, num, layer) -> fill spokes made
        self.spokes_strict = {}           # (ref, num, layer) -> fill spokes whose end test passes at tip_tol_strict
        self.at_risk = []                 # starved under the strict spoke-end test only (necks at min_w)
        self.spokes_second = {}           # (ref, num, layer) -> spokes made by the second-chance rule (pad pairs)
        self.pad_fill_area = {}           # (ref, num, layer) -> mm2 of the largest fill piece around the pad
        self.pad_group = {}               # (ref, num, layer) -> (group index, 0 = main; pads in the group; fill mm2)
        self.track_spokes = {}            # (ref, num, layer) -> own-net tracks KiCad counts as spokes
        self.spoke_tips = {}              # (ref, num, layer) -> [(x, y, strict ok)] end of each fill spoke made
        self.spokes_isolated = {}         # (ref, num, layer) -> spokes into an island whose only connection is the pad
        self.pair_frags = {}              # (ref, num, layer) -> [(x, y, cos, sin, length, half width)] cut spoke pairs
        self.track_spokes_k = {}          # (ref, num, layer) -> KiCad track spokes (pair_len 'kicad' only)
        self.therm = {}                   # (ref, num, layer) -> (pad index, zone net)
        self.timing = {}
        self.slack = {}

    def fill(self, net, layer):
        m = np.zeros((self.raster.ni, self.raster.nj), bool)
        for (k, l), (i0, j0, w) in self.zone_fill.items():
            if l == layer and self.zone_net[k] == net:
                m[i0:i0 + w.shape[0], j0:j0 + w.shape[1]] |= w
        return m

    @property
    def unconnected(self):
        return {n: r.unconnected for n, r in self.nets.items()}

    def summary(self):
        return "; ".join("%s %d" % (n, r.unconnected) for n, r in sorted(self.nets.items()))


# ======================================================================== the model
class FillModel:
    """options (defaults are the KiCad 9 behaviour measured in the E1 report):
      hp_knockout   'fill': higher-priority other-net zones knock out their final fill (islands removed);
                    'raw': their fill before island removal; 'outline': their outline.
      edge_zone_clr board edge keeps max(edge clearance, zone clearance) (True) or the edge clearance only (KiCad).
      spoke_tip     'gap': KiCad's spoke-end hit test (just outside the relief, in the opened fill);
                    'fill': any fill along the spoke beyond the relief (the prototype's looser test).
      blob_factor   fill pieces smaller than blob_factor * min_w^2 are dropped; 0 = off (KiCad 9 keeps them).
      npth_zone_clr NPTH holes keep max(hole clearance, zone clearance) (True) or the hole clearance only (KiCad).
      tip_eps       how far beyond the relief the spoke end is tested (mm).
      fine          lattice step of the spoke-end test (mm).
      erode_tol     erosion tolerance in cells: eroded = slack > min_w / 2 - erode_tol * step (raster necks).
      tip_tol       slack tolerance of the spoke-end test (mm; KiCad's polygon approximation is ~0.005 mm per side).
      starved_min_piece  a thermal pad whose spokes reach no fill piece of at least this many mm2 (only a spoke bridge
                    to a neighbour pad) is not reported starved (an offline test script, not included: removes 76 false positives,
                    no true one).
      tip_tol_strict  the same test without that leniency, for FillResult.at_risk (pads that are starved if a spoke
                    end in a channel of about min_w does not fill).
      isolated_spokes  spokes ending in a fill island whose only connection is the pad itself are not counted
                    (KiCad: "N spokes connected to isolated island"; FillResult.spokes_isolated).
      conn8         fill pieces join through diagonal cell contacts (True) or only through edges (False); None: 8 at
                    0.1 mm, 4 at 0.05 mm (a diagonal-only contact at 0.05 mm is a sub-min-width neck KiCad does not
                    fill: test board G +3.3V; at 0.1 mm 4-connectivity splits test board U GND)
      spoke_from_pad  a fill spoke has to run from the pad copper (True) or from the pad centre (False, measured
                    better on the starved items) to its end, after the clearance clipping
      iso_one_spoke_area  one spoke into a fill piece of at least this many mm2 whose only connection is the pad is
                    not counted (None: only pieces holding >= 2 of the pad's spokes); the thermal pads are cut out of
                    the fill for this piece analysis, as KiCad's fill does not cover them
      pair_len      length of a failed spoke in the second-chance (spoke pair) test: 'tip' (default, the end-test
                    point: pad extent + gap + tip_eps) or 'kicad' (KiCad 9 ZONE_FILLER::buildThermalSpokes: the spoke
                    runs to the pad box inflated by gap + epsilon + min_w / 2, epsilon = 0.005 mm max error; the end
                    centre is the test point).  test board K J1.B12 / J1.A1 (USB-C GND pins 1.35 mm apart, 45 deg
                    spokes): the two spoke ends meet at 0.9546 mm, inside KiCad's 0.955 mm spokes, so KiCad makes
                    the pair (two 0.19 mm2 single-connection fragments once S3's clearance cuts it), the 'tip' length
                    (0.835 mm) misses it.  (research notes, not included).
      track_anchors KiCad's connectivity rule for tracks and arcs (True): they join a fill piece, a pad or a via only
                    through an end point inside it (or the pad / via centre inside the track); pads and vias join a
                    fill by their whole shape.  False: any raster overlap joins (the E1 model).
      same_net_zones  None (default): zones of one net on a layer are OR'ed (their fills overlap and join by raster
                    contact).  'kicad': KiCad 9's same-net rules (research notes, not included): a higher-
                    priority zone of the SAME net knocks its OUTLINE out of a lower-priority zone's fill (no
                    clearance), and two zones' fills join only through copper items or a real overlap, not by
                    abutting along that outline (CN_VISITOR::checkZoneZoneConnection tests the outline vertices of
                    one fill inside the other; abutting fills have none for sure): for connectivity the lower
                    zone's cells within one cell of a higher same-net zone's fill are dropped.
                    test board B s1: J6.G1's priority-1 F.Cu piece only abuts the priority-0 GND fill
                    (overlap 2e-7 mm2); KiCad reports G1 unconnected, the default model joins it.
    """

    def __init__(self, board, hp_knockout="fill", edge_zone_clr=False, spoke_tip="gap", blob_factor=0.0,
                 npth_zone_clr=False, tip_eps=0.01, fine=0.02, erode_tol=0.2, tip_tol=0.02,
                 tip_tol_strict=0.0, starved_min_piece=0.5, isolated_spokes=True, track_anchors=True,
                 conn8=None, spoke_from_pad=False, iso_one_spoke_area=2.0, track_fill_anchor=True,
                 spoke_pairs=True, pair_conn=True, pair_len="tip", same_net_zones=None, iso_track_any_area=True):
        self.B = board if isinstance(board, Board) else Board(board)
        self.hp_knockout = hp_knockout
        self.edge_zone_clr = edge_zone_clr
        self.spoke_tip = spoke_tip
        self.blob_factor = blob_factor
        self.npth_zone_clr = npth_zone_clr
        self.tip_eps = tip_eps
        self.erode_tol = erode_tol
        self.tip_tol = tip_tol
        self.tip_tol_strict = tip_tol_strict
        self.starved_min_piece = starved_min_piece
        self.isolated_spokes = isolated_spokes
        self.track_anchors = track_anchors
        self.track_fill_anchor = track_fill_anchor
        self.spoke_pairs = spoke_pairs
        self.pair_conn = pair_conn
        self.pair_len = pair_len
        self.same_net_zones = same_net_zones
        self.conn8 = conn8
        self.spoke_from_pad = spoke_from_pad
        self.iso_one_spoke_area = iso_one_spoke_area
        self.iso_track_any_area = iso_track_any_area
        self.keep_slack = False         # debugging: keep each zone layer's slack field in FillResult.slack
        self.fine = fine

    # ---------------------------------------------------------------- pad helpers
    def _pad_conn(self, p, z):
        c = p["zone_conn"]
        if c is None or c < 0:
            c = z["conn"]
        if c == ZC_THT_THERMAL:
            c = ZC_THERMAL if p["kind"] == "pth" else ZC_FULL
        return c

    def _pad_ext(self, p, a):
        """distance from the pad centre to the edge of its bounding box (in the spoke frame) along angle a."""
        ca, sa = math.cos(a), -math.sin(a)
        allv = np.concatenate(p["rings"])
        dx = allv[:, 0] - p["x"]; dy = allv[:, 1] - p["y"]
        # spoke frame: u along the spoke; KiCad lays spokes out on the pad's bounding box in the spoke frame
        u = dx * ca + dy * sa
        return float(u.max())

    def _net_fill_apart(self, res, net, l):
        """same_net_zones 'kicad': the net's fill on layer l for connectivity, zones in decreasing priority; a lower
        zone's cells next to (8-neighbour) a higher same-net zone's fill are dropped, so two zones' pieces that only
        abut do not join (KiCad joins them through copper items or a real overlap only)."""
        ras = res.raster
        rank = {Z["k"]: Z["rank"] for Z in self.B.zones}
        ks = sorted([k for (k, l2) in res.zone_fill if l2 == l and res.zone_net.get(k) == net],
                    key=lambda k: rank.get(k, (0, "")), reverse=True)
        m = np.zeros((ras.ni, ras.nj), bool)
        for k in ks:
            i0, j0, w = res.zone_fill[(k, l)]
            win = m[i0:i0 + w.shape[0], j0:j0 + w.shape[1]]
            if win.any():
                w = w & ~ndimage.binary_dilation(win, structure=EIGHT)
            win |= w
        return m

    # ---------------------------------------------------------------- main entry
    def run(self, cu, ras, given=None):
        """model the fill of every zone for copper cu on raster ras, then the connectivity of the zone nets.
        given: {(net, layer): bool raster} replaces the modelled fill (connectivity on a known fill, e.g. KiCad's)."""
        B = self.B
        s = ras.step
        t0 = time.time()
        res = FillResult(ras, B.layers)
        edge = B.edge_field(ras)
        t_edge = time.time() - t0
        # same-net copper per (net, layer) for the zone nets: distance <= s / 2 from the copper (an 8-connected
        # chain of cells for any track), full raster
        own = {}
        own_t = {}          # tracks and arcs only (they join a fill only through their end points)
        own_f = {}          # pads and vias (they join a fill by their whole shape)
        anc = {}            # (net, layer) -> cells holding an end point (anchor) of an own-net track or arc
        for net in B.zone_nets:
            nid = B.netid[net]
            for l in B.layers:
                om = np.zeros((ras.ni, ras.nj), bool)
                own[(net, l)] = om
                ot = np.zeros((ras.ni, ras.nj), bool)
                own_t[(net, l)] = ot
                of = np.zeros((ras.ni, ras.nj), bool)
                own_f[(net, l)] = of
                am = np.zeros((ras.ni, ras.nj), bool)
                anc[(net, l)] = am
                for (ax_, ay_, an_, _) in cu.anchors.get(l, ()):
                    if an_ == nid:
                        ai_, aj_ = ras.ij(ax_, ay_)
                        if 0 <= ai_ < ras.ni and 0 <= aj_ < ras.nj:
                            am[ai_, aj_] = True
                sel = np.nonzero(cu.cnet[l] == nid)[0]
                ps = B.pad_layer_sel[l]
                ps = ps[B.pad_nid[ps] == nid]
                if not sel.size and not ps.size:
                    continue
                bbs = []
                if sel.size:
                    cc = cu.caps[l][sel]
                    bbs.append([np.minimum(cc[:, 0], cc[:, 2]).min() - cc[:, 4].max(), np.minimum(cc[:, 1], cc[:, 3]).min() - cc[:, 4].max(),
                                np.maximum(cc[:, 0], cc[:, 2]).max() + cc[:, 4].max(), np.maximum(cc[:, 1], cc[:, 3]).max() + cc[:, 4].max()])
                if ps.size:
                    pb = B.pad_polys.pbb[B.pad_poly[ps]]
                    bbs.append([pb[:, 0].min(), pb[:, 1].min(), pb[:, 2].max(), pb[:, 3].max()])
                bbs = np.asarray(bbs)
                a0, a1, b0, b1 = ras.window((bbs[:, 0].min(), bbs[:, 1].min(), bbs[:, 2].max(), bbs[:, 3].max()), 2 * s)
                F = np.full((a1 - a0, b1 - b0), BIG)
                FT = np.full((a1 - a0, b1 - b0), BIG)
                if sel.size:
                    st_ = sel[cu.kind[l][sel] != 1]
                    sv_ = sel[cu.kind[l][sel] == 1]
                    if st_.size:
                        _stamp_caps(FT, a0, b0, ras.x0, ras.y0, s, cu.caps[l], st_, np.zeros(st_.size), s)
                    if sv_.size:
                        _stamp_caps(F, a0, b0, ras.x0, ras.y0, s, cu.caps[l], sv_, np.zeros(sv_.size), s)
                if ps.size:
                    rg = np.array([self.track_anchors and _ring_like(B.pads[k]) for k in ps], bool)
                    pq = ps[~rg]
                    if pq.size:
                        _stamp_polys(F, a0, b0, ras.x0, ras.y0, s, B.pad_polys.V, B.pad_polys.rptr, B.pad_polys.pptr,
                                     B.pad_polys.pbb, B.pad_poly[pq], np.zeros(pq.size), s)
                    for k in ps[rg]:
                        # a ring-like pad connects through its anchor shape only: its copper for connectivity (and
                        # the PGN terminal cells built from it) is that shape
                        q = B.pads[k]
                        _stamp_caps(F, a0, b0, ras.x0, ras.y0, s,
                                    np.array([[q["x"], q["y"], q["x"], q["y"], min(q["w"], q["h"]) / 2]]),
                                    np.zeros(1, np.int64), np.zeros(1), s)
                ot[a0:a1, b0:b1] = FT <= 0.5 * s + 1e-9
                of[a0:a1, b0:b1] = F <= 0.5 * s + 1e-9
                om[a0:a1, b0:b1] = of[a0:a1, b0:b1] | ot[a0:a1, b0:b1]
        t_own = time.time() - t0 - t_edge
        raw = {}
        spoke_masks = collections.defaultdict(lambda: np.zeros((ras.ni, ras.nj), bool))
        order = sorted(range(len(B.zones)), key=lambda q: B.zones[q]["rank"], reverse=True)
        if given is not None:
            order = []
            for (net, l), m in given.items():
                res.zone_fill[(("given", net), l)] = (0, 0, m)
                res.zone_net[("given", net)] = net
        for q in order:
            Z = B.zones[q]
            nid = Z["nid"]
            mw = Z["min_w"]
            half = mw / 2
            zc = max(Z["clr"], B.min_clr)
            zcn = max(zc, B.nclr(nid))
            reach = half + 2 * s
            i0, i1, j0, j1 = ras.window(Z["bb"], 2 * s)
            if i1 <= i0 or j1 <= j0:
                continue
            for l in Z["layers"]:
                eclr = max(B.edge_clr, zcn) if self.edge_zone_clr else B.edge_clr
                kp = B.keep_ps.get(l)
                ksel = np.arange(len(kp.bb), dtype=np.int64) if kp is not None else None
                # other-net copper (tracks, arcs, vias): pair clearance
                cn = cu.cnet[l]
                csel = np.nonzero(cn != nid)[0]
                cclr = np.maximum(zcn, B.nclr_arr[cn[csel]])
                # pads: other net -> pair clearance; same net -> thermal gap / zone clearance / nothing (solid)
                psel, pclr, therm, tsel, tclr = [], [], [], [], []
                for k in B.pad_layer_sel[l]:
                    p = B.pads[k]
                    if p["nid"] != nid:
                        ov = B.pad_ovr[k]
                        psel.append(p["poly"]); pclr.append(max(ov, B.min_clr) if ov > 0 else max(zcn, B.nclr(p["nid"])))
                        continue
                    c = self._pad_conn(p, Z)
                    if c == ZC_FULL:
                        continue
                    if c == ZC_THERMAL:
                        g = p["th_gap"] or Z["gap"]
                        tsel.append(p["poly"]); tclr.append(g); therm.append((k, g))
                    else:
                        psel.append(p["poly"]); pclr.append(zc)
                psel = np.asarray(psel, np.int64); pclr = np.asarray(pclr, np.float64)
                tsel = np.asarray(tsel, np.int64); tclr = np.asarray(tclr, np.float64)
                # holes of other nets and NPTH holes: hole clearance
                hsel = np.nonzero((cu.hnet != nid) | cu.hnpth)[0]
                hclr = np.where(cu.hnpth[hsel], max(B.hole_clr, zc) if self.npth_zone_clr else B.hole_clr,
                                B.hole_clr).astype(np.float64)
                hclr = np.maximum(hclr, cu.hovr[hsel])      # NPTH local clearance overrides (0 elsewhere)
                pp = B.pad_polys
                bnd = {}

                def relief(F, rx0, ry0, rs, gi0, gj0, tsub=None):
                    ts, tc = (tsel, tclr) if tsub is None else (tsel[tsub], tclr[tsub])
                    if ts.size:
                        _stamp_polys(F, gi0, gj0, rx0, ry0, rs, pp.V, pp.rptr, pp.pptr, pp.pbb, ts, tc, reach)

                def slack(rx0, ry0, rs, gi0, gj0, shape, edge_win=None, sub=None):
                    """slack field of this zone layer on any lattice (window gi0, gj0, shape); sub restricts the
                    items to (cap, pad, hole) index subsets of the selections above."""
                    F = np.empty(shape)
                    if sub is not None and sub[4]:
                        F[:] = BIG                  # far from the zone outline and the board edge
                    else:
                        _region(F, gi0, gj0, rx0, ry0, rs, Z["V"], Z["rptr"], 3.0)
                        if edge_win is None:
                            edge_win = np.empty(shape)
                            _region(edge_win, gi0, gj0, rx0, ry0, rs, B.outline_V, B.outline_rptr, 3.0)
                        np.minimum(F, edge_win - eclr, out=F)
                        if sub is None:
                            bnd["f"] = F.copy()     # outline / edge part, to skip it on fine lattices far from it
                    if ksel is not None:
                        _stamp_polys(F, gi0, gj0, rx0, ry0, rs, kp.V, kp.rptr, kp.pptr, kp.pbb, ksel,
                                     np.zeros(ksel.size), reach)
                    if sub is None:
                        cs, ps_, hs = csel, psel, hsel
                        cc_, pc_, hc_ = cclr, pclr, hclr
                    else:
                        cs, ps_, hs = csel[sub[0]], psel[sub[1]], hsel[sub[2]]
                        cc_, pc_, hc_ = cclr[sub[0]], pclr[sub[1]], hclr[sub[2]]
                    if cs.size:
                        _stamp_caps(F, gi0, gj0, rx0, ry0, rs, cu.caps[l], cs, cc_, reach)
                    if ps_.size:
                        _stamp_polys(F, gi0, gj0, rx0, ry0, rs, pp.V, pp.rptr, pp.pptr, pp.pbb, ps_, pc_, reach)
                    if hs.size:
                        _stamp_caps(F, gi0, gj0, rx0, ry0, rs, cu.holes, hs, hc_, reach)
                    if sub is not None:
                        relief(F, rx0, ry0, rs, gi0, gj0, sub[3])
                    return F

                F = slack(ras.x0, ras.y0, s, i0, j0, (i1 - i0, j1 - j0), edge_win=edge[i0:i1, j0:j1])
                HP = None
                # higher-priority fills of other nets on this layer
                for q2 in order:
                    Z2 = B.zones[q2]
                    if self.same_net_zones == "kicad" and Z2["nid"] == nid and q2 != q and l in Z2["layers"] and \
                            Z2["rank"] > Z["rank"]:
                        # a higher-priority zone of the same net: its outline is knocked out (no clearance)
                        G = np.empty_like(F)
                        _region(G, i0, j0, ras.x0, ras.y0, s, Z2["V"], Z2["rptr"], 3.0)
                        G = -G
                        HP = G if HP is None else np.minimum(HP, G)
                        continue
                    if Z2["nid"] == nid or l not in Z2["layers"] or not (
                            Z2["prio"] > Z["prio"] or Z2["prio"] == Z["prio"] and Z["uuid" if "uuid" in Z else "k"] !=
                            Z2.get("uuid", Z["k"]) and Z2.get("uuid", "") > Z.get("uuid", "~")):
                        continue
                    if self.hp_knockout == "outline":
                        G = np.empty_like(F)
                        _region(G, i0, j0, ras.x0, ras.y0, s, Z2["V"], Z2["rptr"], 3.0)
                        G = -G - max(zcn, Z2["clr"])
                        HP = G if HP is None else np.minimum(HP, G)
                        continue
                    src = raw if self.hp_knockout == "raw" else res.zone_fill
                    key = (Z2["k"], l)
                    if key not in src:
                        continue
                    a0, b0, w2 = src[key]
                    m = np.zeros(F.shape, bool)
                    # paste the other fill into this window
                    ia, ib = max(a0, i0), min(a0 + w2.shape[0], i1)
                    ja, jb = max(b0, j0), min(b0 + w2.shape[1], j1)
                    if ia >= ib or ja >= jb:
                        continue
                    m[ia - i0:ib - i0, ja - j0:jb - j0] = w2[ia - a0:ib - a0, ja - b0:jb - b0]
                    if not m.any():
                        continue
                    c2 = max(zcn, Z2["clr"], B.nclr(Z2["nid"]))
                    rows = np.nonzero(m.any(1))[0]; cols = np.nonzero(m.any(0))[0]
                    pad_ = int(math.ceil((c2 + half + 3 * s) / s)) + 2
                    ra, rb = max(rows[0] - pad_, 0), min(rows[-1] + pad_ + 1, m.shape[0])
                    ca_, cb_ = max(cols[0] - pad_, 0), min(cols[-1] + pad_ + 1, m.shape[1])
                    if HP is None:
                        HP = np.full(F.shape, BIG)
                    dd = ndimage.distance_transform_edt(~m[ra:rb, ca_:cb_]) * s - 0.5 * s - c2
                    np.minimum(HP[ra:rb, ca_:cb_], dd, out=HP[ra:rb, ca_:cb_])
                if HP is not None:
                    np.minimum(F, HP, out=F)
                # KiCad adds the spokes, then subtracts the clearance holes: a spoke survives only where it keeps
                # clearance from foreign copper (Fnr: the slack without the own thermal reliefs)
                Fnr = F.copy()
                relief(F, ras.x0, ras.y0, s, i0, j0)
                if self.keep_slack:
                    res.slack[(Z["k"], l)] = (i0, j0, F.copy())
                # min-width opening
                eroded = F > half - 1e-4 - self.erode_tol * s
                r = half / s + 0.35
                R_ = int(math.floor(r))
                offs = np.array([(a, b) for a in range(-R_, R_ + 1) for b in range(-R_, R_ + 1) if a * a + b * b <= r * r],
                                np.int64)
                fill = _dilate(eroded, offs) & (F > 0)
                # thermal spokes
                sp = np.zeros(F.shape, bool)
                made = collections.Counter()
                made_s = collections.Counter()      # spokes whose end test passes with no tolerance (tip_tol_strict)
                second = collections.Counter()      # spokes made by the second-chance rule
                tips = collections.defaultdict(list)    # pad -> [(x, y, strict ok)] end point of each spoke made
                fails, skipped = [], set()
                frags = collections.defaultdict(list)   # pad -> cut spoke pairs (pair_len 'kicad')

                def spoke_cu(px, py, ca, sa, length, sw, t_conn, own_poly, conn_polys=None):
                    """the spoke from the pad centre as copper, clipped by the foreign clearances (KiCad subtracts the
                    clearance holes after adding the spokes).  t_conn: the clipped spoke must still run from the pad
                    centre to that distance, else None.  Returns (a0, a1, b0, b1, mask) in window cells."""
                    ex, ey = px + ca * length, py + sa * length
                    rw = max(sw / 2, 0.5 * s)
                    a0, a1, b0, b1 = ras.window((min(px, ex), min(py, ey), max(px, ex), max(py, ey)), rw + 2 * s)
                    a0, a1, b0, b1 = max(a0, i0), min(a1, i1), max(b0, j0), min(b1, j1)
                    if a1 <= a0 or b1 <= b0:
                        return None
                    G = np.full((a1 - a0, b1 - b0), BIG)
                    _stamp_caps(G, a0, b0, ras.x0, ras.y0, s, np.array([[px, py, ex, ey, rw]]), np.zeros(1, np.int64),
                                np.zeros(1), s)
                    S = (G <= 0) & (Fnr[a0 - i0:a1 - i0, b0 - j0:b1 - j0] > 0)
                    if own_poly is not None:
                        # a spoke pair may not cross a third same-net pad's thermal relief (test board A
                        # MT1.1 / MT1.3 around MT1.2 stay apart in KiCad, test board I C6.2 / C12.2 join)
                        keep_ = ~np.isin(tsel, own_poly)
                        if self.spoke_pairs and keep_.any() and sw > mw + 0.01:
                            # ... unless the spoke runs through that pad's centre and is wider than the zone's minimum
                            # width (test board E Q1.3 / Q1.1 through Q1.2, 0.30 mm spokes: KiCad's spoke runs pad to
                            # pad to pad; test board A MT1.1 / MT1.3 around MT1.2, the same row with 0.25 mm = min_w
                            # spokes: apart)
                            for q_ in np.nonzero(keep_)[0]:
                                pc_ = pp.pbb[tsel[q_]]
                                cx_, cy_ = (pc_[0] + pc_[2]) / 2, (pc_[1] + pc_[3]) / 2
                                if _in_spoke(cx_, cy_, px, py, ca, sa, length, sw / 2):
                                    keep_[q_] = False
                        ot = tsel[keep_]
                        if ot.size and S.any():
                            H = np.full(S.shape, BIG)
                            _stamp_polys(H, a0, b0, ras.x0, ras.y0, s, pp.V, pp.rptr, pp.pptr, pp.pbb, ot, tclr[keep_], s)
                            S &= H > 0
                    if t_conn is not None:
                        SC = S
                        if conn_polys is not None:
                            # the spoke only has to reach the pad's copper, not its centre (test board H / test board A
                            # Q1.8: a foreign pad's clearance covers the pad centre, KiCad still makes the spoke)
                            H2 = np.full(S.shape, BIG)
                            cp_ = np.asarray(conn_polys, np.int64)
                            _stamp_polys(H2, a0, b0, ras.x0, ras.y0, s, pp.V, pp.rptr, pp.pptr, pp.pbb, cp_,
                                         np.zeros(cp_.size), s)
                            SC = S | (H2 <= 0)
                        lab_s, _ = ndimage.label(SC, structure=EIGHT)
                        pi_, pj_ = ras.ij(px, py)
                        ti_, tj_ = ras.ij(px + ca * t_conn, py + sa * t_conn)
                        if not (a0 <= pi_ < a1 and b0 <= pj_ < b1 and a0 <= ti_ < a1 and b0 <= tj_ < b1):
                            return None
                        cp, ct = lab_s[pi_ - a0, pj_ - b0], lab_s[ti_ - a0, tj_ - b0]
                        if not cp or cp != ct:
                            return None
                    return (a0 - i0, a1 - i0, b0 - j0, b1 - j0, S)

                for k, g in therm:
                    p = B.pads[k]
                    ii, jj = ras.ij(p["x"], p["y"])
                    if not (i0 <= ii < i1 and j0 <= jj < j1):
                        skipped.add((k, g))
                        continue
                    sw = p["th_spoke"] or Z["spoke"]
                    sw = min(sw, min(p["w"], p["h"]))
                    ang = p["spoke_angle"] if p["spoke_angle"] is not None else 90.0
                    # items near the pad (the spoke-end tests evaluate the slack exactly on a fine local lattice)
                    rr_ = max(p["w"], p["h"]) + g + mw + 1.0
                    bx0, by0, bx1, by1 = p["x"] - rr_, p["y"] - rr_, p["x"] + rr_, p["y"] + rr_
                    cc = cu.caps[l][csel] if csel.size else np.zeros((0, 5))
                    hh = cu.holes[hsel] if hsel.size else np.zeros((0, 5))
                    pb = pp.pbb[psel] if psel.size else np.zeros((0, 4))
                    tb = pp.pbb[tsel] if tsel.size else np.zeros((0, 4))
                    sub = (np.nonzero((np.minimum(cc[:, 0], cc[:, 2]) - cc[:, 4] < bx1) &
                                      (np.maximum(cc[:, 0], cc[:, 2]) + cc[:, 4] > bx0) &
                                      (np.minimum(cc[:, 1], cc[:, 3]) - cc[:, 4] < by1) &
                                      (np.maximum(cc[:, 1], cc[:, 3]) + cc[:, 4] > by0))[0],
                           np.nonzero((pb[:, 0] < bx1) & (pb[:, 2] > bx0) & (pb[:, 1] < by1) & (pb[:, 3] > by0))[0],
                           np.nonzero((np.minimum(hh[:, 0], hh[:, 2]) - hh[:, 4] < bx1) &
                                      (np.maximum(hh[:, 0], hh[:, 2]) + hh[:, 4] > bx0) &
                                      (np.minimum(hh[:, 1], hh[:, 3]) - hh[:, 4] < by1) &
                                      (np.maximum(hh[:, 1], hh[:, 3]) + hh[:, 4] > by0))[0],
                           np.nonzero((tb[:, 0] < bx1) & (tb[:, 2] > bx0) & (tb[:, 1] < by1) & (tb[:, 3] > by0))[0],
                           bool(bnd["f"][ii - i0, jj - j0] > rr_ + 0.5))
                    fine = None
                    for kq in range(4):
                        a = math.radians(ang + p["rot"] + 90 * kq)
                        ca, sa = math.cos(a), -math.sin(a)
                        ext = self._pad_ext(p, a)
                        tl = ext + g + self.tip_eps
                        if self.spoke_tip == "gap":
                            tx, ty = p["x"] + ca * tl, p["y"] + sa * tl
                            fine = self._pad_fine(slack, sub, tx, ty, half + 2 * self.fine, HP, ras, i0, j0)
                            ok = self._tip_open(fine, tx, ty, half)
                            ok_s = ok and self._tip_open(fine, tx, ty, half, tol=self.tip_tol_strict)
                        else:
                            ok = False
                            ok_s = True
                            for t_ in np.arange(ext + g, ext + g + mw + s, s / 2):
                                ti, tj = ras.ij(p["x"] + ca * t_, p["y"] + sa * t_)
                                if i0 <= ti < i1 and j0 <= tj < j1 and fill[ti - i0, tj - j0]:
                                    ok = True
                                    break
                        if not ok:
                            tl2 = tl
                            if self.pair_len == "kicad":
                                # a round pad's box is its true radius (its rings are an inscribed polygon)
                                e_ = min(p["w"], p["h"]) / 2 if abs(p["w"] - p["h"]) < 1e-6 and p["shape"] in (0, 2)                                     else ext
                                tl2 = e_ + g + half + 0.005
                            fails.append((k, p["x"], p["y"], ca, sa, tl2, sw / 2, g))
                            continue
                        S = spoke_cu(p["x"], p["y"], ca, sa, ext + g + half + s, sw, ext + g + half, None,
                                     [p["poly"]] if self.spoke_from_pad else None)
                        if S is not None:
                            made[k] += 1
                            made_s[k] += ok_s
                            sp[S[0]:S[1], S[2]:S[3]] |= S[4]
                            tl_ = ext + g + half
                            tips[k].append((p["x"] + ca * tl_, p["y"] + sa * tl_, bool(ok_s)))
                # KiCad's second chance: a spoke whose end lies inside another pad's failed spoke, and that spoke's
                # end inside it, is made too (two close pads bridge their reliefs; test board I C6.2 / C12.2)
                for qa in range(len(fails)):
                    ka, xa, ya, ca_, sa_, La, hwa, Ma = fails[qa]
                    for qb in range(len(fails)):
                        kb_, xb, yb, cb, sb, Lb, hwb, _ = fails[qb]
                        if kb_ == ka or abs(xa - xb) + abs(ya - yb) > La + Lb + 0.1:
                            continue
                        tax, tay = xa + ca_ * La, ya + sa_ * La
                        tbx, tby = xb + cb * Lb, yb + sb * Lb
                        if _in_spoke(tax, tay, xb, yb, cb, sb, Lb, hwb) and _in_spoke(tbx, tby, xa, ya, ca_, sa_, La, hwa):
                            S = spoke_cu(xa, ya, ca_, sa_, La, 2 * hwa, None,
                                         [B.pads[ka]["poly"], B.pads[kb_]["poly"]])
                            whole = True
                            if S is not None and self.pair_conn:
                                # a pair the clearances cut between the pads: still counted as the pad's spoke
                                # (test board D C1 / C12 / C13: KiCad reports 'actual 1'), but its stub joins nothing (its
                                # copper is left out of the fill: test board H U1.8 / U1.3, cut by U1.4's
                                # clearance, no fill in KiCad); test board E Q1.3 / Q1.1 run on through Q1.2
                                whole = spoke_cu(xa, ya, ca_, sa_, La, 2 * hwa, max(La - s, 0.0),
                                                 [B.pads[ka]["poly"], B.pads[kb_]["poly"]],
                                                 [B.pads[ka]["poly"], B.pads[kb_]["poly"]]) is not None
                            if S is not None and self.pair_len == "kicad" and not whole:
                                # KiCad's DRC counts a spoke where the fill crosses the pad outline grown by half the
                                # gap: a cut pair counts only when its piece on this pad's side still reaches that far
                                # (and is then a single-connection fragment: FillResult.pair_frags)
                                ok_ = self._frag_exact(B.pads[ka], ca_, sa_, La, hwa, Ma, l, cu, Z)
                                if not ok_:
                                    S = None
                                else:
                                    frags[ka].append((xa, ya, ca_, sa_, La, hwa))
                            if S is not None:
                                made[ka] += 1
                                made_s[ka] += 1
                                second[ka] += 1
                                if whole:
                                    sp[S[0]:S[1], S[2]:S[3]] |= S[4]
                                tips[ka].append((tax, tay, True))
                            break
                for k, g in therm:
                    p = B.pads[k]
                    if (k, g) in skipped:
                        continue
                    res.spokes[(p["ref"], p["num"], l)] = made[k]
                    res.spokes_strict[(p["ref"], p["num"], l)] = made_s[k]
                    res.spokes_second[(p["ref"], p["num"], l)] = second[k]
                    if frags[k]:
                        res.pair_frags[(p["ref"], p["num"], l)] = frags[k]
                    res.spoke_tips[(p["ref"], p["num"], l)] = tips[k]
                    res.therm[(p["ref"], p["num"], l)] = (k, Z["net"])
                # island removal
                # KiCad (CN_VISITOR::checkZoneItemConnection): pads and vias join a fill piece by their shape,
                # tracks and arcs only by an end point inside it; a piece with no such item is an island
                if self.track_anchors and self.track_fill_anchor:
                    ow = own_f[(B.netname[nid], l)][i0:i1, j0:j1]
                    an_ = anc[(B.netname[nid], l)][i0:i1, j0:j1]
                    lab, n = ndimage.label(fill | ow | sp, structure=EIGHT)
                    tm = ow | sp | (an_ & fill)
                else:
                    ow = own[(B.netname[nid], l)][i0:i1, j0:j1]
                    lab, n = ndimage.label(fill | ow | sp, structure=EIGHT)
                    tm = ow | sp
                raw[(Z["k"], l)] = (i0, j0, fill.copy())
                if n:
                    touch = np.zeros(n + 1, bool)
                    touch[np.unique(lab[tm & (lab > 0)])] = True
                    touch[0] = False
                    flab = np.where(fill, lab, 0)
                    area = np.bincount(flab.ravel(), minlength=n + 1) * s * s
                    keep = touch.copy()
                    # a zone layer whose fill touches no copper at all keeps all of it (KiCad: islands are only
                    # removed next to a connected piece; test board F's priority-7 GND guard strips)
                    if Z["island"] == 1 or not (touch & (area > 0)).any():
                        keep[:] = True
                    elif Z["island"] == 2:
                        keep |= area >= Z["min_island"]
                    if self.blob_factor > 0:
                        keep &= area >= self.blob_factor * mw * mw
                    keep[0] = False
                    fill = (fill | sp) & keep[lab]          # the spokes are part of KiCad's fill polygons
                res.zone_fill[(Z["k"], l)] = (i0, j0, fill)
                res.zone_net[Z["k"]] = Z["net"]
                spoke_masks[(Z["net"], l)][i0:i1, j0:j1] |= sp
        t_fill = time.time() - t0 - t_edge - t_own
        # connectivity per zone net
        for net in B.zone_nets:
            nid = B.netid[net]
            par = {}

            def find(a):
                while par[a] != a:
                    par[a] = par[par[a]]
                    a = par[a]
                return a

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra != rb:
                    par[rb] = ra

            # per layer: labels of the zone part (fill | spokes | pads | vias); with track_anchors the tracks and
            # arcs are labelled apart (labels n_zone + 1 ...) and joined to the rest only at their anchors
            labs, zlabs, tlabs, nzs, fills, offs, owns = {}, {}, {}, {}, {}, {}, {}
            TA = self.track_anchors
            for l in B.layers:
                f = res.fill(net, l) if self.same_net_zones != "kicad" else self._net_fill_apart(res, net, l)
                z = (own_f[(net, l)] if TA else own[(net, l)]) | f
                if (net, l) in spoke_masks:
                    z = z | spoke_masks[(net, l)]
                t = own_t[(net, l)] if TA else np.zeros_like(z)
                m = z | t
                rows = np.nonzero(m.any(1))[0]
                if not rows.size:
                    continue
                cols = np.nonzero(m.any(0))[0]
                a0, a1, b0, b1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
                c8 = self.conn8 if self.conn8 is not None else ras.step > 0.075
                lz, n1 = ndimage.label(z[a0:a1, b0:b1], structure=EIGHT if c8 else None)
                lt, n2 = ndimage.label(t[a0:a1, b0:b1], structure=EIGHT)
                lab = lz.copy()
                tonly = (lt > 0) & (lz == 0)
                lab[tonly] = lt[tonly] + n1
                labs[l] = lab; zlabs[l] = lz; tlabs[l] = lt; nzs[l] = n1
                fills[l] = f[a0:a1, b0:b1]; offs[l] = (a0, b0)
                owns[l] = (own_f[(net, l)] if TA else own[(net, l)])[a0:a1, b0:b1]
                for c in range(1, n1 + n2 + 1):
                    par[(l, c)] = (l, c)

            def cell(l, x, y):
                i, j = ras.ij(x, y)
                i -= offs[l][0]; j -= offs[l][1]
                if 0 <= i < labs[l].shape[0] and 0 <= j < labs[l].shape[1]:
                    return i, j
                return None

            def at(l, x, y):
                if l not in labs:
                    return 0
                ij = cell(l, x, y)
                return int(zlabs[l][ij]) if ij else 0

            def tat(l, x, y):
                """the track label (key) at (x, y), 0 if none."""
                if l not in labs:
                    return 0
                ij = cell(l, x, y)
                if not ij or not tlabs[l][ij]:
                    return 0
                return int(tlabs[l][ij]) + nzs[l]

            def join(pts):
                ids = [p_ for p_ in pts if p_[1]]
                for a in ids[1:]:
                    par[find(a)] = find(ids[0])
            for (x, y, n_, ls) in cu.vias:
                if n_ == nid:
                    join([(l, at(l, x, y)) for l in ls])
            padg = []
            for p in B.pads:
                if p["nid"] != nid or not p["layers"]:
                    continue
                ids = [(l, at(l, p["x"], p["y"])) for l in p["layers"]]
                if not any(c for _, c in ids):
                    # centre outside the raster copper (odd pad): any cell of its own mask
                    ids = []
                    for l in p["layers"]:
                        if l not in labs:
                            continue
                        ii, jj = ras.ij(p["x"], p["y"])
                        ii -= offs[l][0]; jj -= offs[l][1]
                        w_ = zlabs[l][max(ii - 3, 0):max(ii + 4, 0), max(jj - 3, 0):max(jj + 4, 0)]
                        nz = w_[w_ > 0]
                        if nz.size:
                            ids.append((l, int(nz[0])))
                if p["kind"] == "pth":
                    join(ids)
                elif len(ids) > 1:
                    join(ids)
                padg.append((p, ids))
            if TA:
                # tracks / arcs (KiCad: CN_VISITOR::checkZoneItemConnection tests a track's anchors only, items
                # against items test their shapes):
                #   fill: an end point in a fill or spoke cell;
                #   pads, vias: the raster overlap (as before); a custom-shape pad only through a track end point
                #   inside its polygon or its centre inside the track (test board G MK2.3, a ring of an unfilled
                #   circle primitive: a track overlapping the ring by 0.06 mm, its end 0.04 mm outside, is not
                #   connected in KiCad; test board H Q4.2, a track end inside the custom tab, is)
                cust = [p for p, ids in padg if p.get("shape") == 6]
                for l in labs:
                    lz, lt, a0_, b0_ = zlabs[l], tlabs[l], offs[l][0], offs[l][1]
                    if not lt.any():
                        continue
                    fz = fills[l]
                    if (net, l) in spoke_masks:
                        fz = fz | spoke_masks[(net, l)][a0_:a0_ + fz.shape[0], b0_:b0_ + fz.shape[1]]
                    if not self.track_fill_anchor:
                        # tracks join a fill piece wherever they overlap it (the E1 model)
                        ov = fz & (lt > 0) & (lz > 0)
                        if ov.any():
                            for zc, tc in set(zip(lz[ov].tolist(), lt[ov].tolist())):
                                union((l, zc), (l, tc + nzs[l]))
                    for (x, y, n_, q) in (cu.anchors.get(l, ()) if self.track_fill_anchor else ()):
                        if n_ != nid:
                            continue
                        ij = cell(l, x, y)
                        if not ij or not lt[ij]:
                            continue
                        # the end point in the fill: its cell, or one of the 4 cell centres around it (KiCad tests
                        # the point against the exact polygon; an end placed on the raster fill edge counts)
                        fx = (x - ras.x0) / s - 0.5 - b0_
                        fy = (y - ras.y0) / s - 0.5 - a0_
                        cands = [ij] + [(int(math.floor(fy)) + di, int(math.floor(fx)) + dj) for di in (0, 1) for dj in (0, 1)]
                        for (ci, cj) in cands:
                            if 0 <= ci < fz.shape[0] and 0 <= cj < fz.shape[1] and fz[ci, cj] and lz[ci, cj]:
                                union((l, int(lz[ci, cj])), (l, int(lt[ij]) + nzs[l]))
                    fl = own_f[(net, l)][a0_:a0_ + lz.shape[0], b0_:b0_ + lz.shape[1]].copy()
                    cps = []
                    for p in cust:
                        if l not in p["layers"]:
                            continue
                        V = np.concatenate(p["rings"])
                        w0, w1, v0, v1 = ras.window((V[:, 0].min(), V[:, 1].min(), V[:, 0].max(), V[:, 1].max()), 2 * s)
                        w0, w1, v0, v1 = max(w0 - a0_, 0), max(w1 - a0_, 0), max(v0 - b0_, 0), max(v1 - b0_, 0)
                        fl[w0:w1, v0:v1] = False
                        cps.append(p)
                    ov = fl & (lt > 0) & (lz > 0)
                    if ov.any():
                        for zc, tc in set(zip(lz[ov].tolist(), lt[ov].tolist())):
                            union((l, zc), (l, tc + nzs[l]))
                    if cps:
                        sel = np.nonzero((cu.cnet[l] == nid) & (cu.kind[l] != 1))[0]
                        caps = cu.caps[l][sel]
                        for p in cps:
                            c = at(l, p["x"], p["y"])
                            if not c or not caps.shape[0]:
                                continue
                            dx = caps[:, 2] - caps[:, 0]; dy = caps[:, 3] - caps[:, 1]
                            L2 = dx * dx + dy * dy
                            t_ = np.clip(((p["x"] - caps[:, 0]) * dx + (p["y"] - caps[:, 1]) * dy) /
                                         np.where(L2 > 0, L2, 1.0), 0, 1)
                            d = np.hypot(caps[:, 0] + t_ * dx - p["x"], caps[:, 1] + t_ * dy - p["y"])
                            ring = _ring_like(p)
                            # the anchor shape overlapping the track (ring-like pads: their anchor circle), the pad
                            # centre inside the track, or a track end inside the pad polygon by more than 0.01 mm
                            # (KiCad polygonises arcs inside by up to 0.005 mm: mems MK2.3, an end 0.0065 mm inside
                            # the extract's ring edge, is unconnected; test board J MK1.3, an end 0.06 mm inside, is
                            # connected)
                            lim = caps[:, 4] + (min(p["w"], p["h"]) / 2 if ring else 0.0)
                            for k_ in np.nonzero(d <= lim)[0]:
                                tc = tat(l, caps[k_, 0], caps[k_, 1]) or tat(l, caps[k_, 2], caps[k_, 3])
                                if tc:
                                    union((l, c), (l, tc))
                            A = [(x, y) for (x, y, n_, q) in cu.anchors.get(l, ()) if n_ == nid]
                            if A:
                                A = np.asarray(A, np.float64)
                                ins = _in_rings(A[:, 0], A[:, 1], p["rings"])
                                if ins.any():
                                    bd_ = shapely.MultiLineString([r_.tolist() + [r_[0].tolist()] for r_ in p["rings"]])
                                    ins &= shapely.distance(bd_, shapely.points(A[:, 0], A[:, 1])) > 0.01
                                for (x, y) in A[ins]:
                                    tc = tat(l, x, y)
                                    if tc:
                                        union((l, c), (l, tc))
            groups = collections.OrderedDict()
            for key in par:
                r_ = find(key)
                if r_ not in groups:
                    groups[r_] = Group()
                G = groups[r_]
                l, c = key
                G.layers.add(l)
                G.cells.setdefault(l, []).append(c)
                if c > nzs[l]:
                    G.copper = True             # a track or arc
            objs = {}
            for l, lab in labs.items():
                nl = nzs[l]
                fa = np.bincount(lab[fills[l] & (lab > 0) & (lab <= nl)].ravel(), minlength=nl + 1) * s * s
                withcu = set(np.unique(zlabs[l][owns[l]]).tolist())
                objs[l] = ndimage.find_objects(lab)
                for c in range(1, nl + 1):
                    G = groups[find((l, c))]
                    G.area += fa[c]
                    if c in withcu:
                        G.copper = True
            for p, ids in padg:
                if ids and ids[0][1]:
                    groups[find(ids[0])].pads.append("%s.%s" % (p["ref"], p["num"]))
            for (x, y, n_, ls) in cu.vias:
                if n_ == nid:
                    for l in ls:
                        c = at(l, x, y)
                        if c:
                            groups[find((l, c))].vias += 1
                            break
            gl = list(groups.values())
            for G in gl:
                cs_ = []
                for l in sorted(G.layers, key=B.lidx.get):
                    cs_ = [c for c in G.cells[l] if c - 1 < len(objs[l]) and objs[l][c - 1] is not None]
                    if cs_:
                        break
                if not cs_:
                    continue
                c = cs_[0]
                sl = objs[l][c - 1]
                ii, jj = np.nonzero(labs[l][sl] == c)
                k = len(ii) // 2
                G.pt = (ras.x0 + (jj[k] + sl[1].start + offs[l][1] + 0.5) * s,
                        ras.y0 + (ii[k] + sl[0].start + offs[l][0] + 0.5) * s, l)
            gl.sort(key=lambda G: (-len(G.pads), -G.area, -G.vias))
            # KiCad's ratsnest ignores fill islands that hold no copper item (kept by island mode 1 / 2): they are
            # reported apart, not counted
            res.nets[net] = NetResult(net, [G for G in gl if G.copper], [G for G in gl if not G.copper])
            for l in labs:
                res.labels[(net, l)] = (offs[l][0], offs[l][1], labs[l])
        self._starved(res, cu, ras, own)
        res.timing = dict(edge=t_edge, own=t_own, fill=t_fill, connect=time.time() - t0 - t_edge - t_own - t_fill,
                          total=time.time() - t0)
        return res

    def _starved(self, res, cu, ras, own=None):
        """KiCad's starved-thermal test (DRC_TEST_PROVIDER_ZONE_CONNECTIONS), per thermal pad and zone layer:
          spokes = fill spokes reaching the pad; a pad with none is skipped (that is an unconnected item, not a
          starved thermal: every starved_thermal item in the benchmark runs reads 'actual 1' or more);
          + every own-net track with one end inside the pad outline and the other end inside the zone's fill on that
          layer (a 'manual spoke': the spoke stubs of pnr.router);
          starved when the total is below min_resolved_spokes."""
        B = self.B
        tr = {}                     # nid -> (N, 4) track end points (any layer: KiCad's GetConnectedTracks)
        for l in B.layers:
            cc, cn = cu.caps[l], cu.cnet[l]
            m = (cc[:, 0] != cc[:, 2]) | (cc[:, 1] != cc[:, 3])
            for nid in np.unique(cn[m]):
                tr.setdefault(int(nid), []).append(cc[m & (cn == nid), :4])
        tr = {k: np.concatenate(v) for k, v in tr.items()}
        fills = {}
        labs = {}
        iso = {}

        def pp_bb(p):
            V = np.concatenate(p["rings"])
            return (V[:, 0].min(), V[:, 1].min(), V[:, 0].max(), V[:, 1].max())
        for key, made in res.spokes.items():
            k, net = res.therm[key]
            p = B.pads[k]
            l = key[2]
            ts = 0
            T = tr.get(p["nid"])
            if T is not None and made > 0:
                ina, inb = _in_rings(T[:, 0], T[:, 1], p["rings"]), _in_rings(T[:, 2], T[:, 3], p["rings"])
                cand = np.nonzero(ina ^ inb)[0]
                if cand.size:
                    if (net, l) not in fills:
                        fills[(net, l)] = res.fill(net, l)
                    F = fills[(net, l)]
                    for q in cand:
                        x, y = (T[q, 2], T[q, 3]) if ina[q] else (T[q, 0], T[q, 1])
                        i, j = ras.ij(x, y)
                        if 0 <= i < ras.ni and 0 <= j < ras.nj and F[i, j]:
                            ts += 1
            res.track_spokes[key] = ts
            # the largest fill piece the pad's spokes reach (a pad-to-pad spoke bridge is a piece of a fraction of
            # a mm2; the zone's real fill is far larger)
            if made > 0:
                if (net, l) not in labs:
                    if (net, l) not in fills:
                        fills[(net, l)] = res.fill(net, l)
                    fm_ = fills[(net, l)]
                    if self.iso_one_spoke_area is not None:
                        # KiCad's fill does not cover its thermal pads: two spokes of one pad are two pieces unless
                        # the fill joins them elsewhere (the model's spoke copper runs from the pad centre)
                        fm_ = fm_.copy()
                        for key2, (k2, net2) in res.therm.items():
                            if key2[2] != l or net2 != net:
                                continue
                            V = np.concatenate(B.pads[k2]["rings"])
                            a0, a1, b0, b1 = ras.window((V[:, 0].min(), V[:, 1].min(), V[:, 0].max(), V[:, 1].max()),
                                                        ras.step)
                            if a1 > a0 and b1 > b0:
                                X = ras.x0 + (np.arange(b0, b1) + 0.5) * ras.step
                                Y = ras.y0 + (np.arange(a0, a1) + 0.5) * ras.step
                                XX, YY = np.meshgrid(X, Y)
                                fm_[a0:a1, b0:b1] &= ~_in_rings(XX.ravel(), YY.ravel(), B.pads[k2]["rings"]).reshape(XX.shape)
                    lab_, n_ = ndimage.label(fm_, structure=EIGHT)
                    labs[(net, l, "cut")] = (lab_, np.bincount(lab_.ravel(), minlength=n_ + 1) * ras.step ** 2)
                    lab_, n_ = ndimage.label(fills[(net, l)], structure=EIGHT)
                    labs[(net, l)] = (lab_, np.bincount(lab_.ravel(), minlength=n_ + 1) * ras.step ** 2)
                lab_, area_ = labs[(net, l)]
                g_ = p["th_gap"] or 0.5
                pb = pp_bb(p)
                a0, a1, b0, b1 = ras.window(pb, g_ + 3 * ras.step)
                ids = np.unique(lab_[a0:a1, b0:b1])
                ids = ids[ids > 0]
                res.pad_fill_area[key] = float(area_[ids].max()) if ids.size else 0.0
            nr = res.nets.get(net)
            pg = None
            if nr is not None:
                name = "%s.%s" % (key[0], key[1])
                for gi, G in enumerate(nr.groups):
                    if name in G.pads:
                        pg = (gi, len(G.pads), round(G.area, 2))
                        break
            res.pad_group[key] = pg
            if made > 0 and res.pad_fill_area.get(key, 0.0) < self.starved_min_piece:
                continue        # its spokes only reach a pad-to-pad spoke bridge: KiCad does not report it (measured)
            # spokes into a fill island whose only connection is this pad do not count (KiCad: "N spokes connected
            # to isolated island")
            ign = ign_s = 0
            # only for a pad joined to its net's main group some other way (a pad whose island is all it has is an
            # unconnected item, not a starved thermal: test board I C18.2 / C20.2)
            ts_k = None
            if self.pair_len == "kicad" and made > 0:
                ts_k = self._track_spokes_k(p, T, fills, net, l, res, ras)
            if made > 0 and self.isolated_spokes and own is not None and pg is not None and pg[0] == 0:
                ign, ign_s = self._isolated_tips(res, key, net, l, k, own, ras, fills, labs, iso,
                                                 any_area=bool(ts or ts_k) and self.iso_track_any_area,
                                                 one_any=bool(ts_k) and self.iso_track_any_area)
                if ign:
                    res.spokes_isolated[key] = ign
            mk = made - ign
            if self.pair_len == "kicad" and made > 0:
                # KiCad's exact rule (DRC_TEST_PROVIDER_ZONE_CONNECTIONS::testZoneLayer): fill spokes into a piece
                # whose only connection is the pad are ignored; manual spokes are the pad's connected tracks on ANY
                # layer with one end inside the pad outline grown by half the thermal gap and the other end in this
                # layer's fill; only when nothing else counts do the ignored spokes count
                fr_ = sum(1 for f in res.pair_frags.get(key, ()) if not self._frag_joined(f, cu, l, p["nid"], p["rings"]))
                ts = ts_k
                res.track_spokes_k[key] = ts
                cnt = mk - fr_
                if cnt < B.min_spokes:
                    tot = cnt + ts
                    if tot <= 0:
                        tot = made
                    if tot < B.min_spokes:
                        res.starved.append((key[0], key[1], l, tot, B.min_spokes))
                continue
            if made > 0 and mk + ts < B.min_spokes:
                res.starved.append((key[0], key[1], l, mk + ts, B.min_spokes))
            else:
                ms = res.spokes_strict.get(key, made) - ign_s
                if made > 0 and ms + ts < B.min_spokes:
                    res.at_risk.append((key[0], key[1], l, ms + ts, B.min_spokes))

    def _track_spokes_k(self, p, T, fills, net, l, res, ras):
        """KiCad's manual spokes of pad p on layer l: connected tracks (any layer) with one end inside the pad
        outline grown by half the thermal gap and the other end in the zone's fill on l."""
        if T is None or not len(T):
            return 0
        g = p["th_gap"] or max([Z["gap"] for Z in self.B.zones if Z["net"] == net and l in Z["layers"]] + [0.5])
        P = self._mid_poly(p, g)
        ina = shapely.contains_xy(P, T[:, 0], T[:, 1])
        inb = shapely.contains_xy(P, T[:, 2], T[:, 3])
        if (net, l) not in fills:
            fills[(net, l)] = res.fill(net, l)
        F = fills[(net, l)]
        n = 0
        for q in np.nonzero(ina | inb)[0]:
            x, y = (T[q, 2], T[q, 3]) if ina[q] else (T[q, 0], T[q, 1])
            i, j = ras.ij(x, y)
            if 0 <= i < ras.ni and 0 <= j < ras.nj and F[i, j]:
                n += 1
            elif any(_in_spoke(x, y, *f) for k2, fs in res.pair_frags.items() if k2[2] == l
                     and res.therm[k2][1] == net for f in fs):
                # the end lies in a cut spoke-pair fragment (KiCad fill the model's fill leaves out): human volt
                # J1.B12 F.Cu, a track to J1.A1's centre
                n += 1
        return n

    def _frag_exact(self, p, ca, sa, L, hw, g, l, cu, Z):
        """KiCad keeps the pad-side piece of a cut spoke pair as fill when, after the clearance holes and the min-width
        pruning (opening by min_w / 2), it still crosses the pad outline grown by g / 2 (its DRC then counts it as a
        spoke).  Exact shapely geometry: the spoke bar from the pad centre minus every foreign item on layer l grown
        by the pair clearance (max(zone, both netclasses), the pad's override), and foreign drills by the hole
        clearance."""
        B = self.B
        x, y = p["x"], p["y"]
        bar = shapely.Polygon([(x - sa * hw, y + ca * hw), (x + ca * L - sa * hw, y + sa * L + ca * hw),
                               (x + ca * L + sa * hw, y + sa * L - ca * hw), (x + sa * hw, y - ca * hw)])
        R = L + 2.0
        nid = p["nid"]
        zc = Z["clr"]
        own = max(zc, B.nclr(nid))
        holes = []
        for k2, q in enumerate(B.pads):
            if q["nid"] == nid and nid >= 0 or l not in q["layers"]:
                continue
            if abs(q["x"] - x) > R or abs(q["y"] - y) > R:
                continue
            c = B.pad_ovr[k2] or max(own, B.nclr(q["nid"]))
            holes.append(shapely.unary_union([shapely.Polygon(r) for r in q["rings"]]).buffer(c))
        cc, cn = cu.caps[l], cu.cnet[l]
        near = (np.abs(cc[:, 0] - x) < R + 3) & (np.abs(cc[:, 1] - y) < R + 3) & (cn != nid)
        for q in np.nonzero(near)[0]:
            a0, b0, a1, b1, r = cc[q]
            G = shapely.Point(a0, b0) if (a0, b0) == (a1, b1) else shapely.LineString([(a0, b0), (a1, b1)])
            holes.append(G.buffer(r + max(own, B.nclr(int(cn[q])))))
        hc = max(B.hole_clr, 0.0)
        nf = len(B.fixed_holes)
        for q, ((hx, hy, _, _, hr), hn) in enumerate(zip(cu.holes, cu.hnet)):
            # via drills and NPTH holes (a PTH pad's drill is inside its copper, whose clearance is larger; slots are
            # not circles)
            if (q >= nf or cu.hnpth[q]) and hn != nid and abs(hx - x) < R and abs(hy - y) < R and hc > 0:
                holes.append(shapely.Point(hx, hy).buffer(hr + max(hc, cu.hovr[q])))
        piece = bar.difference(shapely.unary_union(holes)) if holes else bar
        h = Z["min_w"] / 2 - 0.005
        if h > 0:
            piece = piece.buffer(-h).buffer(h)
        if piece.is_empty:
            return False
        mid = self._mid_poly(p, g)
        pc = shapely.Point(x, y)
        for part in getattr(piece, "geoms", [piece]):
            # the piece holding the pad's side of the spoke (touching the pad copper), reaching past the outline
            if part.distance(mid) <= 1e-9 and not part.difference(mid).is_empty and part.distance(pc) < g:
                return True
        return False

    def _mid_poly(self, p, g):
        """the pad outline grown by half the thermal gap g (KiCad's spoke-count outline), cached."""
        c = p.setdefault("_mid", {})
        if g not in c:
            c[g] = shapely.unary_union([shapely.Polygon(r) for r in p["rings"]]).buffer(g / 2)
        return c[g]

    def _frag_joined(self, f, cu, l, nid, rings):
        """a cut spoke-pair fragment (its bar from the pad centre) holds an own-net track end or via on layer l
        outside the pad: then it is not a single-connection island and KiCad counts its spoke.  Track ends inside the
        pad do not join it (human volt J1.B12 B.Cu: a track from the pad centre, still '1 spokes connected to
        isolated island')."""
        x, y, ca, sa, L, hw = f
        cc, cn = cu.caps[l], cu.cnet[l]
        m = cn == nid
        if not m.any():
            return False
        for e in ((0, 1), (2, 3)):
            X, Y = cc[m, e[0]], cc[m, e[1]]
            out = ~_in_rings(X, Y, rings)
            if out.any() and _in_spoke_any(X[out], Y[out], x, y, ca, sa, L, hw):
                return True
        return False

    def _isolated_tips(self, res, key, net, l, k, own, ras, fills, labs, iso, any_area=False, one_any=False):
        """(spokes, strict spokes) of thermal pad k on layer l that end in a fill island whose only connection is
        this pad.  KiCad reports "N spokes connected to isolated island" for such a pad: e.g. test board L E3
        BT2.N, a 3.7 mm2 fill ring around the pad (2 spokes into it) while a track joins the pad itself to the main
        fill.  The connections of a fill piece: the thermal pads whose spoke ends lie in it, and any other own-net
        copper on the layer overlapping it (tracks, vias, solid pads).  Empirical limits (an offline test script, not included
        on the PGN runs; KiCad's exact rule is not known): the piece is below the zone's minimum island area and
        holds >= 2 of the pad's spokes; the caller applies it only to pads in the net's main group."""
        if (net, l) not in iso:
            lab_ = labs.get((net, l, "cut"), labs[(net, l)])[0]
            B = self.B
            tp = np.zeros(lab_.shape, bool)          # the thermal pads of the net on the layer (own copper minus these)
            owner = collections.defaultdict(set)     # piece -> thermal pads with a spoke end in it
            tipl = {}
            for key2, tps in res.spoke_tips.items():
                if key2[2] != l or res.therm[key2][1] != net:
                    continue
                k2 = res.therm[key2][0]
                p2 = B.pads[k2]
                V = np.concatenate(p2["rings"])
                a0, a1, b0, b1 = ras.window((V[:, 0].min(), V[:, 1].min(), V[:, 0].max(), V[:, 1].max()), ras.step)
                if a1 > a0 and b1 > b0:
                    X = ras.x0 + (np.arange(b0, b1) + 0.5) * ras.step
                    Y = ras.y0 + (np.arange(a0, a1) + 0.5) * ras.step
                    XX, YY = np.meshgrid(X, Y)
                    tp[a0:a1, b0:b1] |= _in_rings(XX.ravel(), YY.ravel(), p2["rings"]).reshape(XX.shape)
                ls_ = []
                for (x, y, st) in tps:
                    i, j = ras.ij(x, y)
                    c = 0
                    if 0 <= i < ras.ni and 0 <= j < ras.nj:
                        c = int(lab_[i, j])
                        if not c:
                            w_ = lab_[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
                            nz = w_[w_ > 0]
                            c = int(np.bincount(nz).argmax()) if nz.size else 0
                    ls_.append((c, st))
                    if c:
                        owner[c].add(k2)
                tipl[k2] = ls_
            om = own.get((net, l))
            # own copper is stamped half a cell wide around the items: grow the thermal pads to match
            tp = ndimage.binary_dilation(tp, structure=EIGHT, iterations=2)
            other = set(np.unique(lab_[om & ~tp]).tolist()) if om is not None else set()
            other.discard(0)
            iso[(net, l)] = (owner, other, tipl)
        owner, other, tipl = iso[(net, l)]
        area_ = labs.get((net, l, "cut"), labs[(net, l)])[1]
        # only islands below the zone's minimum island area (KiCad default 10 mm2): measured, the E3 runs have
        # single-connection pieces of 18-57 mm2 whose spokes KiCad counts, and the 3.7 mm2 one it does not
        amin = max([float(Z.get("min_island") or 0.0) for Z in self.B.zones if Z["net"] == net and l in Z["layers"]]
                   + [0.0]) or 10.0
        if any_area:
            # ... unless the pad also has a manual (track) spoke on the layer: then KiCad ignores the spokes into a
            # single-connection piece of any size (I139: test board R J14.2, a 17.5 mm2 piece, and test board D A1.16, 51 mm2,
            # both "2 spokes connected to isolated island"; the same A1.16 piece without the track is not reported)
            # (one_any, with KiCad's manual-spoke count of pair_len 'kicad' only: a single spoke into a piece below
            # iso_one_spoke_area is ignored as well: test board R U5.27, 1 spoke into a 0.6 mm2 piece next to its own GND
            # track, "1 spokes connected to isolated island"; with the 'tip' track count it adds 7 false positives on
            # the spoke_validate runs)
            amin = float("inf")
        mine = collections.Counter(c for c, _ in tipl.get(k, []))
        n = n_s = 0
        for c, st in tipl.get(k, []):
            # >= 2 of the pad's spokes in the island: a piece reached by a single spoke is that spoke's own end
            # (measured: test boards I / J 0.4-1.3 mm2 one-spoke pieces are never reported)
            # ... or a single spoke into a piece of a few mm2 (test board H J1.2: 1 spoke into a 7.9 mm2 piece,
            # reported; the 0.4-1.3 mm2 one-spoke pieces are not)
            one = self.iso_one_spoke_area is not None and area_[c] >= self.iso_one_spoke_area
            if c and c not in other and owner[c] == {k} and area_[c] < amin and (mine[c] >= 2 or one or one_any):
                n += 1
                n_s += st
        return n, n_s

    def _pad_fine(self, slack, sub, px, py, R, HP, ras, i0, j0):
        """the zone layer's slack on a small fine lattice centred on (px, py), radius R."""
        fs = self.fine
        m = int(math.ceil(R / fs))
        n = 2 * m + 1
        x0f, y0f = px - (m + 0.5) * fs, py - (m + 0.5) * fs
        Ff = slack(x0f, y0f, fs, 0, 0, (n, n), sub=sub)
        if HP is not None:
            xs = x0f + (np.arange(n) + 0.5) * fs
            ys = y0f + (np.arange(n) + 0.5) * fs
            jj = np.clip(np.floor((xs - ras.x0) / ras.step).astype(int) - j0, 0, HP.shape[1] - 1)
            ii = np.clip(np.floor((ys - ras.y0) / ras.step).astype(int) - i0, 0, HP.shape[0] - 1)
            np.minimum(Ff, HP[np.ix_(ii, jj)], out=Ff)
        return x0f, y0f, Ff

    def _tip_open(self, fine, tx, ty, half, tol=None):
        """KiCad makes a spoke when its end point, just outside the relief, lies in the zone's fill after the
        clearance knockouts and a min-width opening (deflate then re-inflate by min_w / 2): the end point is free and
        some point within min_w / 2 of it has slack > min_w / 2 (on the fine lattice, with its tolerance)."""
        x0f, y0f, Ff = fine
        fs = self.fine
        n = Ff.shape[0]
        ci, cj = int((ty - y0f) / fs), int((tx - x0f) / fs)
        if not (0 <= ci < n and 0 <= cj < n) or Ff[ci, cj] <= 0:
            return False
        r = int(math.ceil(half / fs)) + 2
        a, b = max(ci - r, 0), min(ci + r + 1, n)
        c, d = max(cj - r, 0), min(cj + r + 1, n)
        ys = y0f + (np.arange(a, b) + 0.5) * fs - ty
        xs = x0f + (np.arange(c, d) + 0.5) * fs - tx
        near = ys[:, None] ** 2 + xs[None, :] ** 2 <= (half + 0.75 * fs) ** 2
        return bool(((Ff[a:b, c:d] > half - (self.tip_tol if tol is None else tol)) & near).any())


# ======================================================================== entry points
def predict_route(bd, route, su=None, res=0.1, model=None, **opt):
    """exported copper: route = {"segments": [...], "vias": [...] (, "arcs": [...])} on the board extract bd
    (its own tracks / vias are ignored).  su (setup) is optional; only its step is used when res is None."""
    if res is None:
        res = float((su or {}).get("step", 0.1))
    m = model or FillModel(bd, **opt)
    cu = Copper(m.B, route.get("segments", []), route.get("arcs", []), route.get("vias", []))
    ras = Raster.around(m.B.bounds, res)
    return m.run(cu, ras)


def predict_board(bd, res=0.1, model=None, **opt):
    """a board extract with its own copper (extract.py output of a routed board, or a human board)."""
    m = model or FillModel(bd, **opt)
    cu = Copper(m.B, bd.get("tracks", []), bd.get("arcs", []), bd.get("vias", []))
    return m.run(cu, Raster.around(m.B.bounds, res))


def _router_tracks(R):
    """the router's grid state as copper: unit steps between 8-adjacent cells of a path on one layer, merged into
    straight runs, at the exported width; vias at cell centres spanning every copper layer."""
    g = R.g
    tracks, vias = [], []
    esc = getattr(R, "escape", None) or {}
    exact = []
    for net, cells in R.paths.items():
        real = net.split(SUB)[0]
        w = R.real_w(net) if hasattr(R, "real_w") else R.width[net]
        e = esc.get(net)
        if e is not None and e.get("site"):
            # a via_sites escape (fixed copper): its exact track and via (size from the board's via library)
            for a, b in zip(e["pts"], e["pts"][1:]):
                exact.append(dict(net=real, layer=g.layers[e["layer"]], w=w, a=[a[0], a[1]], b=[b[0], b[1]]))
            vias.append(dict(net=real, x=e["via"][0], y=e["via"][1], d=e["d"], drill=e["drill"]))
            continue
        start = prev = None
        d0 = None
        for a, b in zip(cells, cells[1:]):
            ok = a[0] == b[0] and abs(a[1] - b[1]) <= 1 and abs(a[2] - b[2]) <= 1 and (a[1], a[2]) != (b[1], b[2])
            d = (b[1] - a[1], b[2] - a[2])
            if ok and start is not None and prev == a and d == d0:
                prev = b
                continue
            if start is not None:
                tracks.append((real, start, prev, w))
            if ok:
                start, prev, d0 = a, b, d
            else:
                start = prev = d0 = None
        if start is not None:
            tracks.append((real, start, prev, w))
        for (i, j) in set(map(tuple, R.vias.get(net, []))):
            x, y = g.xy(i, j)
            vias.append(dict(net=real, x=x, y=y, d=R.VIA_D, drill=R.VIA_DRILL))
    out = []
    for real, a, b, w in tracks:
        xa, ya = g.xy(a[1], a[2]); xb, yb = g.xy(b[1], b[2])
        out.append(dict(net=real, layer=g.layers[a[0]], w=w, a=[xa, ya], b=[xb, yb]))
    return out + exact, vias


def predict_router(R, model=None, **opt):
    """the router's grid state (pnr.router.Router), on the router's own lattice (cell centres coincide)."""
    m = model or getattr(R, "_fillmodel", None)
    if m is None:
        m = FillModel(R.g.bd, **opt)
        R._fillmodel = m            # the board model is reused by later calls on the same router
    tracks, vias = _router_tracks(R)
    cu = Copper(m.B, tracks, (), vias)
    g = R.g
    return m.run(cu, Raster(g.x0, g.y0, g.step, g.ni, g.nj))


def kicad_unconnected(drc, net):
    """KiCad's unconnected items of a net in a DRC JSON report (each item = one missing ratsnest edge)."""
    tag = "[%s]" % net
    return sum(1 for u in drc.get("unconnected_items", []) if any(tag in i["description"] for i in u["items"]))
