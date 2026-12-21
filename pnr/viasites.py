"""viasites.py - INF-I: exact via sites and maximum-clearance passages from the medial axis of the fixed obstacles
(ideas100 I053; sources C15 / G10 / G11; results note not included).

Model.  A *probe* is a round object whose centre we want to place: a via (copper radius a = d / 2, drill radius
b = drill / 2, spanning a set of copper layers) or a track centreline (a = w / 2, b = 0, one layer).  Every fixed
obstacle k (pad copper incl. local clearance overrides, PTH drills, NPTH holes, board edge, keep-outs, graphic copper)
has an exact required centre distance D_k(probe, net) from KiCad's rules:

    foreign pad copper   a + clr(pad, net)  (and b + hole_clearance for a drilled probe); own-net pads: none
    PTH drill            b + hole_to_hole   (any net; drilled probes only)
    NPTH hole            a + hole_clearance, b + hole_to_hole
    board edge           a + edge_clearance (and the centre inside the outline)
    keep-out (no vias)   a                  (via probes only)

clr(pad, net) follows KiCad (= router true_rules): a pad / footprint local override replaces the net-class values
(floored at the board minimum clearance), else max(class(pad net), class(net), board minimum).

The legal region of the probe's centre is F = board - union_k (obstacle_k (+) D_k).  Its medial axis (approximated as
the Voronoi diagram of its densely sampled boundary, pruned to ridges whose two generators are not neighbours on one
boundary ring) carries at every point s the slack sigma(s) = distance(s, boundary F), which is recomputed EXACTLY
against the original obstacles for every reported point.  Then
  * via sites: medial vertices and medial-edge points (every EDGE_STEP mm) with sigma >= 0 are exact off-lattice via
    centres; the vertex is the maximum-clearance centre of its pocket (the dog-bone centre of four BGA balls, the
    centre of a staggered-pad triangle).  A site certifies the whole disk |p - s| <= sigma(s) as legal (MAT
    reconstruction: the union of these disks is the legal region).
  * passages: medial-axis ridges for a track probe (a = 0) carry the exact half width sigma available to a track
    centreline there: a track of width w passes iff sigma >= w / 2 along the ridge (bottleneck = the ridge minimum,
    exactly the midpoint of its two generators when it lies on the ridge).

API
  F = Fixed(bd, su=None)                            obstacle model of a board extract (+ setup for nothing but defaults)
  F.via_sizes()                                     [(d, drill)] the board allows: human vias meeting the rules, rule
                                                    via sizes, net-class vias (largest first)
  F.probe_via(d, drill, span=None)                  probe dict (span: copper layer names, default all)
  F.probe_track(w, layer)                           probe dict
  F.slack(xs, ys, probe, net=None)                  exact slack array (>= 0 legal)
  F.medial(probe, net=None, box=None, ...)          Medial result: vertices / edge points / ridges with slack
  F.sites(probe, net=None, box=None, ...)           (N, 3) array [x, y, slack] of legal via sites (vertices first)
  F.board_sites(probe, net=None, tile=4.0)          sites over the whole board, tiled
All coordinates board mm, y down.
"""
import collections
import math

import numpy as np
import shapely
from shapely.geometry import Point, LineString, box as sbox
import shapely.ops
from shapely.ops import unary_union
from scipy.spatial import Voronoi, cKDTree

from grid import mkpoly, _long_axis

QS = 64              # buffer quadrant segments for the inflated obstacles (chord error r (1 - cos(pi / 256)))
H = 0.02             # boundary sample spacing (mm)
EDGE_STEP = 0.05     # spacing of medial-edge site points (mm)


def _hole_geom(p, drill, slot_ok=True):
    """hole of pad p (extract dict) as a shapely polygon: a disk, or a capsule for an oval drill"""
    dr = [float(v) for v in (drill or [0.0, 0.0])]
    if max(dr) <= 0:
        return None
    if slot_ok and min(dr) > 0 and max(dr) - min(dr) > 1e-6:
        r = min(dr) / 2
        poly = mkpoly(p["poly"]) if p.get("poly") else Point(p["x"], p["y"]).buffer(max(p["w"], p["h"]) / 2)
        ux, uy = _long_axis(poly, p.get("rot"), dr[0] >= dr[1])
        h = (max(dr) - min(dr)) / 2
        return LineString([(p["x"] - ux * h, p["y"] - uy * h), (p["x"] + ux * h, p["y"] + uy * h)]).buffer(r, quad_segs=32)
    return Point(p["x"], p["y"]).buffer(max(dr) / 2, quad_segs=32)


class Medial:
    """medial-axis pieces of one probe's legal region inside a box"""

    def __init__(self):
        self.vert = np.zeros((0, 3))     # [x, y, slack] medial vertices inside F (exact slack)
        self.edge = np.zeros((0, 3))     # [x, y, slack] points along medial ridges (exact slack)
        self.ridges = np.zeros((0, 7))   # [x0, y0, x1, y1, min slack along the ridge, gx, gy] (sampled-boundary slack;
        #                                  slack at a ridge point s = |s - (gx, gy)|, one of its two generators)


class Fixed:
    def __init__(self, bd, su=None, log=None, hole_arc=0.0):
        self.bd = bd
        self.log = log or (lambda *a: None)
        R = bd.get("rules") or {}
        self.R = R
        self.layers = [l["name"] for l in bd["layers"]]
        self.min_clr = float(R.get("min_clearance") or 0.0)
        self.hole_clr = float(R.get("hole_clearance") or 0.0)
        if su is not None:
            self.hole_clr = max(self.hole_clr, float(su.get("hole_clearance", 0.0)))
        # KiCad tests hole clearance against the drill's polygon (outer arc error up to 0.005 mm; the router's
        # HOLE_CLR carries the same 0.005): hole_arc is added to every hole-clearance distance (default 0: I053)
        self.hole_clr += float(hole_arc)
        # KiCad's copper-to-edge rule as the board sets it (0 is a real value; the router's setup uses 0.3 then)
        self.edge_clr = float(R["edge_clearance"]) if R.get("edge_clearance") is not None else             float((su or {}).get("edge_clearance", 0.3))
        self.h2h = float(R.get("min_hole_to_hole") or 0.25)
        nc = R.get("netclasses") or {}
        self.nc = nc
        dflt = float((nc.get("Default") or {}).get("clearance") or 0.0)

        def cls_clr(net):
            c = (bd["nets"].get(net) or {}).get("cls", "Default") or "Default"
            v = [nc[q]["clearance"] for q in c.split(",") if q in nc and nc[q].get("clearance")]
            return float(max(v)) if v else dflt
        self.ncl = {n: max(cls_clr(n), self.min_clr) for n in bd["nets"]}
        self.dflt_clr = max(dflt, self.min_clr)
        fpc = {ref: f["local_clr"] for ref, f in bd["fps"].items() if f.get("local_clr")}
        if any("local_clr" not in f for f in bd["fps"].values()):
            try:
                import fillmodel
                fpc = dict(fillmodel._fp_clearances(bd.get("src")), **fpc)
            except Exception:
                pass
        self.outline = mkpoly(bd["outline"])
        if self.outline is None:
            x0, y0, x1, y1 = bd["bbox"]
            self.outline = sbox(x0, y0, x1, y1)
        self.obnd = self.outline.boundary
        shapely.prepare(self.outline)
        shapely.prepare(self.obnd)
        # ---- items: (geom, kind, net, layers or None (= all), local override or None, tag)
        items = []
        self.pads = []
        from grid import nc_multi, npth_slot
        ncm = nc_multi(bd)
        for ref, f in bd["fps"].items():
            for p in f["pads"]:
                net = p["net"]
                if net and net.startswith("unconnected-") and net not in ncm and                         abs(self.ncl.get(net, self.dflt_clr) - self.dflt_clr) < 1e-9:
                    net = None      # one-pad no-connect: no net, unless its class clearance differs (I101)
                poly = mkpoly(p["poly"]) if p.get("poly") else None
                if poly is None:
                    poly = Point(p["x"], p["y"]).buffer(max(p["w"], p["h"]) / 2)
                o = p.get("local_clr") or fpc.get(ref)
                o = max(float(o), self.min_clr) if o else None
                ls = set(p["layers"]) & set(self.layers)
                rec = dict(ref=ref, num=p["num"], net=net, x=p["x"], y=p["y"], poly=poly, kind=p["kind"],
                           layers=ls, ovr=o)
                self.pads.append(rec)
                if p["kind"] == "npth":
                    hg = _hole_geom(p, p.get("drill"))
                    if hg is not None:
                        # I136: an NPTH slot is board edge to KiCad (copper keeps the edge clearance from it)
                        oh = max(o or 0.0, self.edge_clr) if npth_slot(p) and self.edge_clr > self.hole_clr else o
                        items.append((hg, "hole", None, None, oh, rec))
                        # NPTH pad with a copper ring bigger than its hole: unconnected copper
                        if ls and poly.area > hg.area * 1.05:
                            items.append((poly, "pad", None, ls, o, rec))
                    continue
                if p["kind"] == "pth":
                    ls = set(self.layers)
                    rec["layers"] = ls
                    hg = _hole_geom(p, p.get("drill"))
                    if hg is not None:
                        items.append((hg, "drill", net, None, None, rec))
                if ls:
                    items.append((poly, "pad", net, ls, o, rec))
        from grid import graphic_net
        for gc in bd.get("graphic_copper", []):
            gnet, gskip = graphic_net(gc)          # I133: footprint copper (pad-touching: that pad's net; net tie: out)
            poly = mkpoly(gc["poly"]) if gc.get("poly") and not gskip else None
            if poly is not None and gc.get("layer") in self.layers:
                items.append((poly, "pad", gnet, {gc["layer"]}, None, None))
        for z in bd["zones"]:
            if not z.get("rule_area") or not z.get("no_vias"):
                continue
            poly = mkpoly(z["outline"])
            if poly is not None:
                items.append((poly, "keep", None, set(z["layers"]) & set(self.layers), None, None))
        self.items = items
        self.extra = []              # copper added later (placed escapes): items like the fixed ones
        self.geoms = [it[0] for it in items]
        for gm in self.geoms:
            shapely.prepare(gm)
        self.tree = shapely.STRtree(self.geoms)

    # ------------------------------------------------------------------ rules
    def clr(self, it, net):
        """copper clearance between item it (a pad) and copper of net"""
        if it[4] is not None:
            return it[4]
        a = self.ncl.get(it[2], self.dflt_clr) if it[2] else self.dflt_clr
        b = self.ncl.get(net, self.dflt_clr) if net else self.dflt_clr
        return max(a, b, self.min_clr)

    def via_sizes(self):
        R = self.R

        def ok(vd, vdr):
            return vd > 0 and vdr > 0 and vd >= (R.get("min_via") or 0) - 1e-6 and \
                (vd - vdr) / 2 >= (R.get("min_annular") or 0) - 1e-6 and vdr >= (R.get("min_through_hole") or 0) - 1e-6
        c = collections.Counter((float(v["d"]), float(v["drill"])) for v in self.bd["vias"])
        cand = {v for v in c if ok(*v)}
        cand |= {(float(v[0]), float(v[1])) for v in R.get("via_sizes", []) if ok(float(v[0]), float(v[1]))}
        for k in self.nc.values():
            if k.get("via_d") and k.get("via_drill") and ok(float(k["via_d"]), float(k["via_drill"])):
                cand.add((float(k["via_d"]), float(k["via_drill"])))
        return sorted(cand, key=lambda v: (-v[0], -v[1]))

    def probe_via(self, d, drill, span=None):
        return dict(a=float(d) / 2, b=float(drill) / 2, span=set(span) if span else set(self.layers), via=True)

    def probe_track(self, w, layer):
        return dict(a=float(w) / 2, b=0.0, span={layer}, via=False)

    def need(self, it, probe, net):
        """required centre distance from item it, or None (not an obstacle for this probe / net)"""
        geom, kind, inet, ils, o, _ = it
        a, b = probe["a"], probe["b"]
        if kind == "pad":
            if ils is not None and not (ils & probe["span"]):
                return None
            if net is not None and inet == net:
                return None
            c = self.clr(it, net)
            return max(a + c, b + self.hole_clr) if b > 0 else a + c
        if kind == "drill":
            if b <= 0:
                return None
            return b + self.h2h
        if kind == "hole":
            hc = max(self.hole_clr, o or 0.0)
            return max(a + hc, b + self.h2h) if b > 0 else a + hc
        if kind == "keep":
            if not probe.get("via") or not (ils & probe["span"]):
                return None
            return a
        return None

    def edge_need(self, probe):
        return probe["a"] + self.edge_clr

    def _items(self, region):
        out = [self.items[k] for k in self.tree.query(region)]
        if self.extra:
            out += [it for it in self.extra if it[0].intersects(region)]
        return out

    def add_via(self, x, y, d, drill, net, span=None):
        """a placed via of net becomes an obstacle for later queries (copper on its span, drill for hole-to-hole)"""
        self.extra.append((Point(x, y).buffer(d / 2, quad_segs=32), "pad", net, set(span or self.layers), None, None))
        self.extra.append((Point(x, y).buffer(drill / 2, quad_segs=32), "drill", net, None, None, None))

    def add_track(self, pts, w, layer, net):
        g = LineString(pts).buffer(w / 2, quad_segs=16) if len(pts) > 1 else Point(pts[0]).buffer(w / 2)
        self.extra.append((g, "pad", net, {layer}, None, None))

    # ------------------------------------------------------------------ exact slack
    def slack(self, xs, ys, probe, net=None, items=None):
        """exact slack of probe centres at (xs, ys): min over obstacles of (distance - required); -inf outside the
        outline.  items: candidate items (default: all within the points' bbox + 3 mm)."""
        xs = np.atleast_1d(np.asarray(xs, float)); ys = np.atleast_1d(np.asarray(ys, float))
        if not len(xs):
            return np.zeros(0)
        pts = shapely.points(xs, ys)
        if items is None:
            bb = sbox(xs.min() - 3, ys.min() - 3, xs.max() + 3, ys.max() + 3)
            items = self._items(bb)
        s = shapely.distance(self.obnd, pts) - self.edge_need(probe)
        s = np.where(shapely.contains_xy(self.outline, xs, ys), s, -np.inf)
        for it in items:
            d = self.need(it, probe, net)
            if d is None:
                continue
            s = np.minimum(s, shapely.distance(it[0], pts) - d)
        return s

    # ------------------------------------------------------------------ medial axis
    def free_region(self, probe, net, big, items=None):
        """legal centre region F inside box polygon big"""
        if items is None:
            items = self._items(big)
        infl = []
        for it in items:
            d = self.need(it, probe, net)
            if d is None:
                continue
            infl.append(it[0].buffer(d, quad_segs=QS) if d > 0 else it[0])
        inner = self.outline.buffer(-self.edge_need(probe), quad_segs=QS).intersection(big)
        if inner.is_empty:
            return inner, items
        if infl:
            inner = inner.difference(unary_union(infl))
        return inner, items

    def medial(self, probe, net=None, box=None, h=H, margin=None, edge_step=EDGE_STEP, exact=True):
        """medial axis of the probe's legal region, restricted to box (x0, y0, x1, y1); obstacles within box + margin
        (default 1.0 + the probe size) are used, so a reported slack below the margin is exact."""
        out = Medial()
        if box is None:
            box = self.outline.bounds
        x0, y0, x1, y1 = box
        if margin is None:
            margin = 1.0 + 2 * max(probe["a"], probe["b"])
        big = sbox(x0 - margin, y0 - margin, x1 + margin, y1 + margin)
        F, items = self.free_region(probe, net, big)
        if F.is_empty:
            return out
        polys = list(F.geoms) if hasattr(F, "geoms") else [F]
        # every component of F gets its pole of inaccessibility (exact maximum-clearance centre): a pocket smaller
        # than the sample spacing (a zero-slack site between three pads) has no Voronoi vertex of its own
        pl = []
        for pg in polys:
            if pg.geom_type != "Polygon" or pg.is_empty:
                continue
            try:
                c = shapely.ops.polylabel(pg, tolerance=min(h / 4, 0.002))
            except Exception:
                c = pg.representative_point()
            if x0 <= c.x <= x1 and y0 <= c.y <= y1:
                pl.append((c.x, c.y, -1.0 if shapely.contains_xy(F, c.x, c.y) is False else 0.0))
        out.vert = np.array(pl) if pl else np.zeros((0, 3))
        if exact and len(out.vert):
            out.vert[:, 2] = self.slack(out.vert[:, 0], out.vert[:, 1], probe, net, items=items)
        PL = out.vert
        pts = []; ring_id = []; idx = []; rlen = []
        rid = 0
        for pg in polys:
            if pg.geom_type != "Polygon" or pg.is_empty:
                continue
            for ring in [pg.exterior] + list(pg.interiors):
                c = np.asarray(shapely.segmentize(ring, h).coords)[:-1]
                if len(c) < 3:
                    continue
                pts.append(c); ring_id.append(np.full(len(c), rid)); idx.append(np.arange(len(c)))
                rlen.append(len(c)); rid += 1
        if not pts:
            return out
        P = np.concatenate(pts); RID = np.concatenate(ring_id); IDX = np.concatenate(idx)
        if len(P) < 4:
            return out
        # tiny deterministic jitter-free dedup (Voronoi needs distinct points)
        P, uk = np.unique(np.round(P, 7), axis=0, return_index=True)
        RID = RID[uk]; IDX = IDX[uk]
        try:
            vor = Voronoi(P, qhull_options="Qbb Qc Qz")
        except Exception:
            return out
        V = vor.vertices
        shapely.prepare(F)
        inF = shapely.contains_xy(F, V[:, 0], V[:, 1]) if len(V) else np.zeros(0, bool)
        inB = (V[:, 0] >= x0) & (V[:, 0] <= x1) & (V[:, 1] >= y0) & (V[:, 1] <= y1)
        kd = cKDTree(P)
        vs, _ = kd.query(V) if len(V) else (np.zeros(0), None)
        # ridges: both vertices finite and in F, generators not neighbours on one ring
        rp = vor.ridge_points
        RV = np.array([r if len(r) == 2 else [-1, -1] for r in vor.ridge_vertices], int)
        good = (RV[:, 0] >= 0) & (RV[:, 1] >= 0)
        good[good] &= inF[RV[good, 0]] & inF[RV[good, 1]]
        a = P[rp[:, 0]]; b = P[rp[:, 1]]
        same = RID[rp[:, 0]] == RID[rp[:, 1]]
        di = np.abs(IDX[rp[:, 0]] - IDX[rp[:, 1]])
        n_r = np.asarray(rlen)[RID[rp[:, 0]]]
        cyc = np.minimum(di, n_r - di)
        good &= (~same) | (cyc > 2)          # a ridge between neighbouring samples of one ring is a sampling artefact
        RVg = RV[good]; ag = a[good]; bg = b[good]
        # medial vertices: every finite Voronoi vertex inside F (a vertex of three samples of one smooth boundary piece
        # is its centre of curvature, inside the obstacle, so the ones inside F lie on the medial axis), in the box
        vkeep = inF & inB
        # ridge slack profile: distance to generator a along the bisector, min at the projection of the midpoint
        if len(RVg):
            p0 = V[RVg[:, 0]]; p1 = V[RVg[:, 1]]
            m = (ag + bg) / 2
            dv = p1 - p0
            L2 = (dv ** 2).sum(1)
            t = np.where(L2 > 0, ((m - p0) * dv).sum(1) / np.where(L2 > 0, L2, 1), 0.0)
            t = np.clip(t, 0, 1)
            q = p0 + t[:, None] * dv
            rmin = np.hypot(*(q - ag).T)
            out.ridges = np.column_stack([p0, p1, rmin, ag])
            # edge points along ridges (inside the box), every edge_step
            L = np.sqrt(L2)
            nseg = np.maximum(1, np.ceil(L / edge_step).astype(int))
            sel = np.nonzero(nseg > 1)[0]
            if len(sel):
                reps = nseg[sel] - 1
                ri = np.repeat(sel, reps)
                k = np.concatenate([np.arange(1, n) for n in nseg[sel]])
                tt = k / np.repeat(nseg[sel], reps)
                E = p0[ri] + tt[:, None] * dv[ri]
                eb = (E[:, 0] >= x0) & (E[:, 0] <= x1) & (E[:, 1] >= y0) & (E[:, 1] <= y1)
                E = E[eb]
                es = np.hypot(*(E - ag[ri][eb]).T)
                out.edge = np.column_stack([E, es])
        vk = np.nonzero(vkeep)[0]
        out.vert = np.column_stack([V[vk], vs[vk]]) if len(vk) else np.zeros((0, 3))
        if exact:
            # exact slack against the original obstacles (only points the sampled slack calls nearly legal or better)
            for nm in ("vert", "edge"):
                A = getattr(out, nm)
                if len(A):
                    sel = A[:, 2] > -0.01
                    A = A[sel]
                    if len(A):
                        A[:, 2] = self.slack(A[:, 0], A[:, 1], probe, net, items=items)
                    setattr(out, nm, A)
        if len(PL):
            out.vert = np.concatenate([PL, out.vert])
        return out

    def sites(self, probe, net=None, box=None, min_slack=0.0, edge=True, **kw):
        """legal via sites [x, y, slack] (exact slack >= min_slack): medial vertices, then medial-edge points"""
        M = self.medial(probe, net=net, box=box, **kw)
        parts = [M.vert[M.vert[:, 2] >= min_slack]]
        if edge:
            parts.append(M.edge[M.edge[:, 2] >= min_slack])
        S = np.concatenate(parts) if parts else np.zeros((0, 3))
        if len(S):
            _, uk = np.unique(np.round(S[:, :2] / 0.002).astype(np.int64), axis=0, return_index=True)
            S = S[np.sort(uk)]
        return S

    def board_sites(self, probe, net=None, tile=4.0, **kw):
        x0, y0, x1, y1 = self.outline.bounds
        out = []
        for ty in np.arange(y0, y1, tile):
            for tx in np.arange(x0, x1, tile):
                S = self.sites(probe, net=net, box=(tx, ty, min(tx + tile, x1), min(ty + tile, y1)), **kw)
                if len(S):
                    out.append(S)
        return np.concatenate(out) if out else np.zeros((0, 3))

    # ------------------------------------------------------------------ escapes
    def pad_sites(self, pad, net, d, drill, reach=0.8, margin=0.001, span=None):
        """legal via sites [x, y, slack] of size (d, drill) for net within reach of pad's centre, not over the pad
        (the escape leaves it with a track, as the human does), exact slack >= margin"""
        pr = self.probe_via(d, drill, span)
        box = (pad["x"] - reach, pad["y"] - reach, pad["x"] + reach, pad["y"] + reach)
        S = self.sites(pr, net=net, box=box)
        if len(S):
            dd = np.hypot(S[:, 0] - pad["x"], S[:, 1] - pad["y"])
            own = shapely.distance(pad["poly"], shapely.points(S[:, 0], S[:, 1]))
            S = S[(dd <= reach) & (S[:, 2] >= margin) & (own >= pr["a"] - 1e-9)]
        return S

    def escape_path(self, x, y, net, layer, w, sites, box, margin=0.0, K=16):
        """shortest exact track (width w, on layer) from (x, y) to the nearest (by path length) of sites (array of
        [x, y, ...]): Dijkstra on a roadmap of the track-probe medial vertices / edge points in box plus the sites
        (k nearest neighbours; every straight piece checked exactly, slack >= margin; lazily, when relaxed).
        Returns (length, [(x, y), ...], site index) or None."""
        r = self.escape_paths(x, y, net, layer, w, sites, box, margin, K, nmax=1)
        return r[0] if r else None

    def _roadmap(self, net, layer, w, box, margin):
        """track-probe roadmap nodes (medial vertices / edge points with slack >= margin) in box; the last one is
        cached (escape_options asks once per via size for the same pad)"""
        key = (net, layer, round(w, 6), tuple(round(v, 6) for v in box), round(margin, 6), len(self.extra))
        c = getattr(self, "_rm", None)
        if c is not None and c[0] == key:
            return c[1]
        pt = self.probe_track(w, layer)
        items = self._items(sbox(*box).buffer(1.5))
        M = self.medial(pt, net=net, box=box, edge_step=0.02)
        nodes = []
        for A, q in ((M.vert, 0.005), (M.edge, 0.01)):
            if len(A):
                V = A[A[:, 2] >= margin][:, :2]
                if len(V):
                    _, uk = np.unique(np.round(V / q).astype(np.int64), axis=0, return_index=True)
                    nodes.append(V[np.sort(uk)])
        val = (pt, items, nodes)
        self._rm = (key, val)
        return val

    def escape_paths(self, x, y, net, layer, w, sites, box, margin=0.0, K=16, nmax=1):
        """escape_path for the nmax sites nearest by exact path length: [(length, pts, site index)] in that order"""
        import heapq
        sites = np.atleast_2d(np.asarray(sites, float))
        if not len(sites):
            return []
        pt, items, rm = self._roadmap(net, layer, w, box, margin)
        nodes = [np.array([[x, y]]), sites[:, :2]] + rm
        P = np.concatenate(nodes)
        ns = len(sites)
        kd = cKDTree(P)
        K = min(K, len(P))
        cache = {}

        def ok(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                cache[k] = self.seg_slack(tuple(P[i]), tuple(P[j]), pt, net, items=items) >= margin
            return cache[k]
        dist = {0: 0.0}; prev = {}
        hq = [(0.0, 0)]
        done = set()
        out = []
        while hq and len(out) < nmax:
            dcur, i = heapq.heappop(hq)
            if dcur > dist.get(i, 1e9) or i in done:
                continue
            done.add(i)
            if 1 <= i <= ns:
                path = [i]
                while path[-1] != 0:
                    path.append(prev[path[-1]])
                ch = [(float(P[k][0]), float(P[k][1])) for k in reversed(path)]
                # shortcut: greedy farthest straight reach, exactly checked (the roadmap chain is the fallback)
                sc = [ch[0]]; k = 0
                while k < len(ch) - 1:
                    nxt = k + 1
                    for k2 in range(len(ch) - 1, k + 1, -1):
                        if self.seg_slack(ch[k], ch[k2], pt, net, items=items) >= margin:
                            nxt = k2; break
                    sc.append(ch[nxt]); k = nxt
                L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(sc, sc[1:]))
                out.append((L, sc, i - 1))
            if i == 0:
                # from the pad centre: straight to every site first (the common dog-bone case), then the roadmap
                cand = list(range(1, ns + 1)) + [int(v) for v in np.atleast_1d(kd.query(P[i], k=K)[1])]
            else:
                cand = [int(v) for v in np.atleast_1d(kd.query(P[i], k=K)[1])]
            for j in cand:
                if j == i or j in done:
                    continue
                nd = dcur + float(np.hypot(*(P[j] - P[i])))
                if nd < dist.get(j, 1e9) - 1e-12 and ok(i, j):
                    dist[j] = nd; prev[j] = i
                    heapq.heappush(hq, (nd, j))
        return out

    def escape_options(self, pad, net, layer, w, sizes, reach=0.8, margin=0.001, accept=None, nmax=6, thin=0.04):
        """all candidate exact escapes of pad (ideas100 I054): per via size, the legal sites within reach (accept
        filters them), thinned to one per `thin` mm (nearest to the pad first), and the exact shortest tracks to the
        nmax nearest of them by path length.  [dict(via, d, drill, pts, slack, length, size)]"""
        box = (pad["x"] - reach, pad["y"] - reach, pad["x"] + reach, pad["y"] + reach)
        out = []
        for si, (d, drill) in enumerate(sizes):
            S = self.pad_sites(pad, net, d, drill, reach, margin)
            if accept is not None and len(S):
                S = S[np.array([bool(accept(a, b)) for a, b in S[:, :2]], bool)]
            if not len(S):
                continue
            o = np.lexsort((-S[:, 2], np.round(np.hypot(S[:, 0] - pad["x"], S[:, 1] - pad["y"]), 6)))
            keep = []
            for k in o.tolist():
                if all((S[k, 0] - S[q, 0]) ** 2 + (S[k, 1] - S[q, 1]) ** 2 >= thin * thin for q in keep):
                    keep.append(k)
            S = S[keep]
            for L, pts, k in self.escape_paths(pad["x"], pad["y"], net, layer, w, S, box, margin, nmax=nmax):
                out.append(dict(via=(float(S[k, 0]), float(S[k, 1])), d=float(d), drill=float(drill), pts=pts,
                                slack=float(S[k, 2]), length=float(L), size=si))
        return out

    def escape(self, pad, net, layer, w, sizes, reach=0.8, margin=0.001, accept=None):
        """exact escape of pad: for each via size in order, the legal sites within reach (accept(x, y) -> bool filters
        them further, e.g. a plane region); the site nearest by exact track length wins.
        Returns dict(via=(x, y), d, drill, pts=[...], slack, length) or None."""
        box = (pad["x"] - reach, pad["y"] - reach, pad["x"] + reach, pad["y"] + reach)
        for d, drill in sizes:
            S = self.pad_sites(pad, net, d, drill, reach, margin)
            if accept is not None and len(S):
                S = S[np.array([bool(accept(a, b)) for a, b in S[:, :2]], bool)]
            if not len(S):
                continue
            e = self.escape_path(pad["x"], pad["y"], net, layer, w, S, box, margin)
            if e is not None:
                L, pts, k = e
                return dict(via=(float(S[k, 0]), float(S[k, 1])), d=float(d), drill=float(drill), pts=pts,
                            slack=float(S[k, 2]), length=float(L))
        return None

    # ------------------------------------------------------------------ helpers for escapes
    def seg_slack(self, pa, pb, probe, net=None, items=None):
        """exact slack of a straight track piece (probe a = w / 2) from pa to pb"""
        s = LineString([pa, pb]) if (pa[0], pa[1]) != (pb[0], pb[1]) else Point(pa)
        if items is None:
            items = self._items(s.buffer(3))
        v = shapely.distance(self.obnd, s) - self.edge_need(probe)
        for it in items:
            d = self.need(it, probe, net)
            if d is None:
                continue
            v = min(v, shapely.distance(it[0], s) - d)
        return v


# ---------------------------------------------------------------------------------------------- global assignment
def option_conflicts(opts, clr, h2h, hole_clr, margin=0.001):
    """exact pairwise conflicts between escape options of different jobs (ideas100 I054).  opts: dicts with job,
    net, via (x, y), d, drill, pts (track centreline from the pad), w, layer.  clr(net_a, net_b) = copper clearance.
    Different nets: via-via (copper clearance, hole clearance both ways, hole-to-hole), via-track (copper, hole
    clearance; the via spans every layer), track-track on one layer.  Same net: hole-to-hole only.  A pair
    conflicts when its smallest slack is below margin.  Returns an (M, 2) int array of option index pairs."""
    n = len(opts)
    if n < 2:
        return np.zeros((0, 2), np.int64)
    V = np.array([o["via"] for o in opts], float)
    D = np.array([o["d"] for o in opts], float); DR = np.array([o["drill"] for o in opts], float)
    W = np.array([o["w"] for o in opts], float)
    LY = np.array([o["layer"] for o in opts])
    JOB = np.array([o["job"] for o in opts])
    T = np.empty(n, dtype=object)
    for k, o in enumerate(opts):
        T[k] = LineString(o["pts"]) if len(o["pts"]) > 1 else Point(o["pts"][0])
    PV = shapely.points(V[:, 0], V[:, 1])
    env = shapely.buffer(shapely.envelope(shapely.union(T, PV)), 0.5 * (D.max() + W.max()) + 1.0, quad_segs=2)
    tree = shapely.STRtree(env)
    I, J = tree.query(env)
    sel = (I < J) & (JOB[I] != JOB[J])
    I = I[sel]; J = J[sel]
    if not len(I):
        return np.zeros((0, 2), np.int64)
    nets = [o["net"] for o in opts]
    same = np.array([nets[a] == nets[b] for a, b in zip(I.tolist(), J.tolist())], bool)
    C = np.array([clr(nets[a], nets[b]) for a, b in zip(I.tolist(), J.tolist())], float)
    dvv = np.hypot(V[I, 0] - V[J, 0], V[I, 1] - V[J, 1])
    s = dvv - (DR[I] / 2 + DR[J] / 2 + h2h)
    need_vv = np.maximum.reduce([D[I] / 2 + D[J] / 2 + C, DR[I] / 2 + hole_clr + D[J] / 2,
                                 D[I] / 2 + hole_clr + DR[J] / 2])
    dtv = shapely.distance(T[I], PV[J])
    dvt = shapely.distance(PV[I], T[J])
    stv = np.minimum(dtv - np.maximum(W[I] / 2 + D[J] / 2 + C, W[I] / 2 + DR[J] / 2 + hole_clr),
                     dvt - np.maximum(W[J] / 2 + D[I] / 2 + C, W[J] / 2 + DR[I] / 2 + hole_clr))
    sl = LY[I] == LY[J]
    stt = np.full(len(I), np.inf)
    if sl.any():
        stt[sl] = shapely.distance(T[I[sl]], T[J[sl]]) - (W[I[sl]] / 2 + W[J[sl]] / 2 + C[sl])
    s = np.where(~same, np.minimum.reduce([s, dvv - need_vv, stv, stt]), s)
    bad = s < margin
    return np.column_stack([I[bad], J[bad]]).astype(np.int64)


def assign(opts, njobs, pairs, big=100.0, time_limit=60.0, log=None):
    """min-cost assignment of at most one option per job, no two conflicting options (ideas100 I054): a weighted
    independent-set / matching MILP, solved per connected component with HiGHS (scipy.optimize.milp):
        minimise  sum_o cost_o x_o + big * sum_j u_j   s.t.  sum_{o of j} x_o + u_j = 1,  x_a + x_b <= 1 (pairs).
    (Pairwise exclusion between paths is not flow-representable in general, hence the MILP.)
    Returns a list: the chosen option index per job, or None (no option fits)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    log = log or (lambda *a: None)
    n = len(opts)
    JOB = np.array([o["job"] for o in opts], np.int64) if n else np.zeros(0, np.int64)
    if len(pairs):
        A = coo_matrix((np.ones(len(pairs)), (JOB[pairs[:, 0]], JOB[pairs[:, 1]])), shape=(njobs, njobs))
    else:
        A = coo_matrix((njobs, njobs))
    nc, lab = connected_components(A, directed=False)
    choice = [None] * njobs
    byjob = collections.defaultdict(list)
    for k, o in enumerate(opts):
        byjob[o["job"]].append(k)
    pc = lab[JOB[pairs[:, 0]]] if len(pairs) else np.zeros(0, np.int64)
    stats = dict(largest=0, opt=0, nonopt=0, nvar=0)
    for c in range(nc):
        jobs = [j for j in np.nonzero(lab == c)[0].tolist() if byjob.get(j)]
        if not jobs:
            continue
        if len(jobs) == 1:
            j = jobs[0]
            choice[j] = min(byjob[j], key=lambda k: (opts[k]["cost"], k))
            continue
        ox = [k for j in jobs for k in byjob[j]]
        stats["largest"] = max(stats["largest"], len(jobs))
        loc = {k: q for q, k in enumerate(ox)}
        jl = {j: q for q, j in enumerate(jobs)}
        nx = len(ox); nu = len(jobs)
        stats["nvar"] = max(stats["nvar"], nx)
        cost = np.concatenate([[opts[k]["cost"] for k in ox], np.full(nu, big)])
        rows, cols, vals = [], [], []
        for k in ox:
            rows.append(jl[opts[k]["job"]]); cols.append(loc[k]); vals.append(1.0)
        for j in jobs:
            rows.append(jl[j]); cols.append(nx + jl[j]); vals.append(1.0)
        r = nu
        for a, b in pairs[pc == c].tolist():
            rows += [r, r]; cols += [loc[a], loc[b]]; vals += [1.0, 1.0]; r += 1
        M = coo_matrix((vals, (rows, cols)), shape=(r, nx + nu)).tocsr()
        lb = np.concatenate([np.ones(nu), np.full(r - nu, -np.inf)])
        res = milp(cost, constraints=LinearConstraint(M, lb, np.ones(r)), integrality=np.ones(nx + nu),
                   bounds=Bounds(0, 1), options=dict(time_limit=time_limit, disp=False))
        if res.x is None:
            log("  via sites assignment: component of %d jobs: no solution (%s)" % (len(jobs), res.message))
            continue
        stats["opt" if res.status == 0 else "nonopt"] += 1
        for q, k in enumerate(ox):
            if res.x[q] > 0.5:
                choice[opts[k]["job"]] = k
    log("  via sites assignment: %d options, %d conflict pairs, %d components (largest %d jobs, %d options; MILP "
        "%d optimal, %d time-limited)" % (n, len(pairs), nc, stats["largest"], stats["nvar"], stats["opt"],
                                          stats["nonopt"]))
    return choice
