"""topo.py - INF-B: exact gap / cut-capacity model of a board's fixed obstacles (ideas100 I001; sources A30, C01, A01).

Nothing here routes.  It answers "how many tracks fit between these two obstacles at the true rules", for every pair
of fixed obstacles that face each other on a copper layer, and "how many tracks does this copper put through there".
It is the shared core of the topological family (I002-I009, I037, I038, I045, I054; research notes).

Model
-----
Feature (fixed obstacle), per copper layer:
  pad      exact KiCad pad shape = core.buffer(r) (pnr/kspace.py: circle / oval / roundrect cores; polygon + 2 um tax
           for custom shapes); net, footprint ref, local clearance override (true_rules "ovr", raising "cfl"),
           solder-mask expansion.  PTH pads are on every routing layer (as pnr/grid.py).
  hole     NPTH drill (disk, or a capsule for a slot), with KiCad's hole clearance and the hole's local override
           (pnr/router.py _local_clr_floor, reused).
  edge     one straight segment of the board outline (each outline edge is its own convex feature, so a narrow
           board neck is a cut between two edge features of the same ring).
  keepout  one straight segment of a no-tracks rule area's outline (clearance 0: copper may not enter).
  fixed    optional fixed copper (route.json-like segments / vias passed as `fixed=`), with its net.

Every feature is convex (or a single segment), so the distance between two features inflated by clearances is exactly
the distance between the raw shapes minus the clearances.

Gap / cut: for an unordered pair of features (A, B) on a layer, the shortest segment S = [p, q] between their exact
shapes, |S| = d0.  A cut is *critical* (Leiserson-Maley) when S touches no other feature; `in_cdt` marks the pairs
that are neighbours in the triangulation of the layer's free space (the "gaps" of A01 / C01; every gap's shortest
segment is a critical cut unless something sits in it).  Cuts are kept up to `reach` mm (default 2.0).

Triangulation: a Delaunay triangulation of the features' boundaries sampled every `sample` mm (0.05), triangles inside
an obstacle or outside the board removed.  With boundary samples much denser than the narrowest gap it conforms to the
obstacles (checked: `Layer.nonconform` counts triangle edges between two features that cut through a third).  Each
kept triangle edge carries the gap (feature pair) it spans, or -1 along an obstacle boundary: this is the dual graph a
topological router walks (`Layer.tri`, `Layer.nbr`, `Layer.edge_gap`).

Capacity (exact, true rules).  k tracks of nets n_1..n_k (in order from A to B) with widths w_i pass the cut iff
    c(A, n_1) + sum w_i + sum_{i<k} c(n_i, n_i+1) + c(n_k, B) <= d0
with c(A, n) the KiCad clearance between obstacle A and a track of net n (0 when the net is A's own: the track may
overlap its own pad, and then only w/2 of it lies inside the cut), c(n, m) the track-track pair clearance (true rules:
max of the two classes).  This is necessary for any copper; on one layer, with the rubber-band model, it is also
sufficient when it holds for every critical cut (Leiserson-Maley).  `Topo.capacity(cut, w, net)` gives the number of
tracks of width w (and net class) that fit and the slack; `Topo.required(cut, groups)` the exact length a given ordered
set of passes needs.

Demand of real copper (the human-copper check).  A net *passes* a cut when a track centreline of that net crosses S
(any line through a centreline point is covered for w/2 on both sides, so the crossing occupies >= w of S whatever the
angle or a bend inside a triangle); a via whose disk covers part of S occupies its chord there.  Consecutive crossings
of one net along S merge into one pass (a U-turn inside the gap is one pass, at its widest member's width).  The pass
list (in order along S) goes into the capacity inequality above.  Legal copper can never exceed it (it is a 1-D
restriction of the pairwise clearances), so any over-capacity cut on legal human copper is a model error: a wrong
clearance, shape, or rule.  Tracks whose copper only grazes S without the centreline crossing it are not passes (they
are intrusions, judged by the pairwise checks).  Pours are not included (the extract has no fill polygons).

API (all coordinates mm, board frame, y down)
---
    rules = topo.Rules(bd, su)                  # setup dict (pnr/setup.py derive / setup_det); true_rules by default
    T = topo.Topo(bd, rules, layers=None, fixed=None, reach=2.0, sample=0.05)
    T.cuts[layer] -> list[Cut]                  # Cut: id, fa, fb, p, q, d0, in_cdt, gap (CDT gap id or -1)
    T.features[fid] -> Feature                  # kind, net, ref, layers, core, r, ...
    T.layer[layer] -> Layer                     # pts, tri, nbr, edge_gap, gaps [(fa, fb)], gap_cut {gap id: cut id}
    T.capacity(cut, w, net=None) -> (k, slack_for_k_tracks, free_len)
    T.obs_clr(fid, net, exit_refs=()) / rules.pair(a, b)
    T.required(cut, passes) -> mm               # passes: [(net, occupancy_mm, kind, exit_refs)] in order p -> q
    T.passes(layer, copper) -> {cut id: passes} # copper: topo.Copper(route_like) ; route.json shape
    T.check(copper, tol=0.001) -> list of per-cut dicts (demand, required, slack, over)
    T.locate(layer, x, y) -> kept triangle or -1
    T.gap_sequence(layer, pts[, widths])        # reduced dual-graph gap crossings of a polyline (bends cancel)
    T.topo_demand(copper, layer) / T.check_topological(copper)   # the demand a dual-graph router counts
    T.pair_clr(fa, fb)                          # clearance between a fixed-copper feature and another feature
    topo.window_rank(rows, size=2.0) -> hardest windows

"""
import math
import collections

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from scipy.spatial import Delaunay

import grid as gridmod
import kspace

TOL = 0.001            # mm: a cut is over capacity when the required length exceeds d0 by more than this
SAMPLE = 0.05          # boundary sample spacing for the triangulation (mm)
REACH = 2.0            # critical cuts up to this exact distance (mm)
QS = 16                # quad segments of exact shapes used for sampling / visibility (distances use the cores)


# --------------------------------------------------------------------------------------------------- rules
class _Shim:
    """the attributes pnr/router.Router._local_clr_floor needs (rule resolution reused, no lattice)."""

    def __init__(self, g, clr_base, netclr, minclr):
        self.g = g
        self.CLR = clr_base
        self.NETCLR = netclr
        self.MINCLR = minclr
        self.CLR_MAX = max([clr_base] + list(netclr.values()))

    def xc(self, net):
        if not net or not self.NETCLR:
            return 0.0
        return max(0.0, self.NETCLR.get(net.split("\t")[0], self.CLR) - self.CLR)

    def clr(self, net):
        return self.CLR + self.xc(net)


class Rules:
    """KiCad clearance resolution, as the exact stages model it (pnr/geomcheck.py with setup true_rules):

    * track-track: max of the two nets' class clearances (rules.pair);
    * track-pad: a pad (or its footprint) local clearance override replaces the classes (floored at the board minimum);
      else max(track class, pad class, raising override, mask expansion) + the pad's arc error (0 on exact shapes);
      setup fp_exit_base_clr: a track that touches its own net's pad on the same footprint keeps only the base
      clearance to that footprint's other pads;
    * track-hole: hole clearance (+ the hole's override), from the drill edge (+ HOLE_MARGIN when margin=True:
      KiCad's drill polygon error, what the router keeps; the human check uses margin=False, KiCad's rule value);
    * track-edge: edge clearance; no-tracks rule area: 0.

    Built from a setup dict (pnr/setup.derive output or a setup_det / setup_used file).  The Grid (pnr/grid.py) gives
    the pads and holes, pnr/kspace.annotate_pads the exact pad shapes, Router._local_clr_floor the overrides."""

    HOLE_MARGIN = 0.005

    def __init__(self, bd, su, true_rules=True, exact_shapes=True, margin=False, fp_exit=None):
        import router as RT
        su = dict(su)
        su.setdefault("true_rules", true_rules)
        self.bd, self.su = bd, su
        self.g = g = gridmod.Grid(bd, su)
        self.TRUE = bool(true_rules)
        self.CLR = float(su["clearance"])
        self.NETCLR = {n: float(c) for n, c in (su.get("net_clearance") or {}).items()}
        self.MINCLR = float((bd.get("rules") or {}).get("min_clearance") or 0.0)
        if exact_shapes:
            kspace.annotate_pads(g)
        sh = _Shim(g, self.CLR, self.NETCLR, self.MINCLR)
        if self.TRUE:
            import fillmodel
            fpc = {ref: f["local_clr"] for ref, f in bd["fps"].items() if f.get("local_clr")}
            if any("local_clr" not in f for f in bd["fps"].values()):
                fpc = dict(fillmodel._fp_clearances(bd.get("src")), **fpc)
            for p in g.pads:
                o = p.get("local_clr") or fpc.get(p["ref"])
                p["ovr"] = max(float(o), self.MINCLR) if o else None
        RT.Router._local_clr_floor(sh, bd, su)
        self.HOLE_CLR = float(su["hole_clearance"]) + (self.HOLE_MARGIN if margin else 0.0)
        self.EDGE = float(su["edge_clearance"])
        self.FPX = bool(su.get("fp_exit_base_clr")) if fp_exit is None else bool(fp_exit)
        self.widths = dict(su.get("widths") or {})
        self.default_w = float(su.get("default_w") or 0.2)
        # nets with pads per footprint (fp_exit_base_clr)
        self.ref_nets = collections.defaultdict(set)
        for p in g.pads:
            if p["net"] and p["kind"] != "npth":
                self.ref_nets[p["ref"]].add(p["net"])

    def clr(self, net):
        """a net's class clearance"""
        if not net or not self.NETCLR:
            return self.CLR
        return max(self.CLR, self.NETCLR.get(net, self.CLR))

    def pair(self, a, b):
        """track-track clearance (0 for the same net)"""
        if a is not None and a == b:
            return 0.0
        return max(self.clr(a), self.clr(b))

    def width(self, net):
        return float(self.widths.get(net, self.default_w))


# ------------------------------------------------------------------------------------------------ features
class Feature:
    __slots__ = ("fid", "kind", "net", "ref", "num", "layers", "core", "r", "ae", "ovr", "cfl", "mask", "shape",
                 "ring", "pos", "seglen")

    def __init__(self, fid, kind, net, layers, core, r=0.0, ae=0.0, ref=None, num=None, ovr=None, cfl=None,
                 mask=0.0, ring=None, pos=None):
        self.fid, self.kind, self.net, self.layers = fid, kind, net, layers
        self.core, self.r, self.ae = core, float(r), float(ae)
        self.ref, self.num, self.ovr, self.cfl, self.mask = ref, num, ovr, cfl, float(mask or 0.0)
        self.ring, self.pos = ring, pos           # (ring id, ring length), position of the segment start on the ring
        self.seglen = core.length if kind in ("edge", "keepout") else 0.0
        if self.r > 0:
            self.shape = core.buffer(self.r, quad_segs=QS)
        else:
            self.shape = core

    def __repr__(self):
        return "<%s %s %s%s>" % (self.kind, self.fid, ("%s.%s " % (self.ref, self.num)) if self.ref else "",
                                 self.net or "")


class Cut:
    __slots__ = ("cid", "layer", "fa", "fb", "p", "q", "d0", "in_cdt", "gap", "approx")

    def __init__(self, cid, layer, fa, fb, p, q, d0, in_cdt, gap):
        self.cid, self.layer, self.fa, self.fb, self.p, self.q = cid, layer, fa, fb, p, q
        self.d0, self.in_cdt, self.gap = d0, in_cdt, gap
        self.approx = False        # True: a blocked gap's shortest triangle edge, not the exact shortest segment

    @property
    def mid(self):
        return ((self.p[0] + self.q[0]) / 2, (self.p[1] + self.q[1]) / 2)

    def line(self):
        return LineString([self.p, self.q])


class Layer:
    """one copper layer: its features, triangulation (dual graph) and cuts."""

    def __init__(self, name):
        self.name = name
        self.fids = []
        self.pts = None          # (n, 2) boundary samples
        self.pfeat = None        # (n,) feature id of each sample
        self.tri = None          # (m, 3) kept triangles (sample indices)
        self.nbr = None          # (m, 3) neighbour triangle across the edge opposite vertex k (-1: none / removed)
        self.edge_gap = None     # (m, 3) gap id of the edge opposite vertex k (-1: an obstacle boundary edge)
        self.gaps = []           # gap id -> (fa, fb)
        self.gap_cut = {}        # gap id -> cut id (its shortest segment)
        self.nonconform = 0      # CDT edges between two features that pass through a third (should be ~0)


# ---------------------------------------------------------------------------------------------------- copper
class Copper:
    """route.json-like copper ({"segments": [{net, layer, w, a, b}], "vias": [{net, x, y, d}]}) indexed per layer.
    Vias are on every layer of `layers` (through vias).  Arcs must be chorded first (human: common6.add_arcs)."""

    def __init__(self, route, layers, pads=None):
        self.layers = list(layers)
        self.segs = collections.defaultdict(list)      # layer -> [(net, w, (ax, ay), (bx, by))]
        for s in route.get("segments", []):
            if s.get("layer") in self.layers and s.get("net"):
                self.segs[s["layer"]].append((s["net"].split("\t")[0], float(s["w"]), tuple(s["a"]), tuple(s["b"])))
        # vias: (net, radius, (x, y), layer names or None = every layer)
        self.vias = [(v["net"].split("\t")[0], float(v["d"]) / 2, (float(v["x"]), float(v["y"])),
                      set(v["layers"]) if v.get("layers") else None)
                     for v in route.get("vias", []) if v.get("net")]
        self._tree = {}
        self._exit = {}
        self.pads = pads

    def tree(self, layer):
        if layer not in self._tree:
            S = self.segs[layer]
            geoms = [LineString([a, b]) if a != b else Point(a) for _, _, a, b in S]
            self._tree[layer] = (shapely.STRtree(geoms) if geoms else None, geoms)
        return self._tree[layer]

    def exit_refs(self, layer, k):
        """footprints whose own-net pad the track k's centreline on this layer touches (setup fp_exit_base_clr, the
        test pnr/geomcheck.py makes)"""
        key = (layer, k)
        if key not in self._exit:
            out = set()
            if self.pads is not None:
                net, w, a, b = self.segs[layer][k]
                cu = LineString([a, b]) if a != b else Point(a)
                for q in self.pads.get(net, ()):
                    if layer in q[2] and q[1].intersects(cu):
                        out.add(q[0])
            self._exit[key] = frozenset(out)
        return self._exit[key]


# ------------------------------------------------------------------------------------------------------ model
def _ring_segments(coords):
    pts = list(coords)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6:
            out.append((a, b))
    return out


def _sample_boundary(shape, step):
    """points along a shape's boundary (polygon exterior, line, point) at most `step` apart."""
    if shape.geom_type == "Point":
        return np.array([[shape.x, shape.y]])
    if shape.geom_type in ("Polygon", "MultiPolygon"):
        rings = [shape.exterior] if shape.geom_type == "Polygon" else [p.exterior for p in shape.geoms]
    else:
        rings = [shape]
    pts = []
    for rg in rings:
        rs = shapely.segmentize(rg, step)
        pts.append(np.asarray(rs.coords)[:, :2])
    return np.vstack(pts)


class Topo:
    def __init__(self, bd, rules, layers=None, fixed=None, reach=REACH, sample=SAMPLE, log=None):
        self.bd, self.R = bd, rules
        g = rules.g
        self.log = log or (lambda s: None)
        self.layers = list(layers or g.layers)
        self.reach, self.sample = reach, sample
        self.features = []
        self._build_features(g, fixed)
        self.layer = {}
        self.cuts = {}
        self.cut_list = []
        for L in self.layers:
            self._build_layer(L)

    # --------------------------------------------------------------------------------------- features
    def _add(self, *a, **k):
        f = Feature(len(self.features), *a, **k)
        self.features.append(f)
        return f

    def _build_features(self, g, fixed):
        Ls = set(self.layers)
        for p in g.pads:
            if p["kind"] == "npth":
                continue
            ls = {g.layers[l] for l in p["layers"]} & Ls
            if not ls:
                continue
            if "core" in p:
                core, r = p["core"], p["core_r"]
                ae = 0.002 if p["arc_err"] is None else p["arc_err"]
            else:
                core, r, ae = p["poly"], 0.0, 0.002
            if core.geom_type == "MultiPolygon":
                core = max(core.geoms, key=lambda x: x.area)
            self._add("pad", p["net"], ls, core, r, ae, ref=p["ref"], num=p["num"], ovr=p.get("ovr"),
                      cfl=p.get("cfl"), mask=p.get("mask_exp") or 0.0)
        for h in g.holes:
            x, y, r, p = h
            self._add("hole", None, set(Ls), g.hole_geom(h), r, 0.0, ref=p["ref"], num=p["num"])
        ring = 0
        polys = [g.outline] if g.outline.geom_type == "Polygon" else list(g.outline.geoms)
        for poly in polys:
            for rg in [poly.exterior] + list(poly.interiors):
                segs = _ring_segments(rg.coords)
                tot = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
                pos = 0.0
                for a, b in segs:
                    self._add("edge", None, set(Ls), LineString([a, b]), ring=(ring, tot), pos=pos)
                    pos += math.hypot(b[0] - a[0], b[1] - a[1])
                ring += 1
        for z in self.bd["zones"]:
            if not z.get("rule_area") or not z.get("no_tracks"):
                continue
            zl = set(z["layers"]) & Ls
            if not zl:
                continue
            poly = gridmod.mkpoly(z["outline"])
            if poly is None:
                continue
            for pp in ([poly] if poly.geom_type == "Polygon" else list(poly.geoms)):
                for rg in [pp.exterior] + list(pp.interiors):
                    segs = _ring_segments(rg.coords)
                    tot = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
                    pos = 0.0
                    for a, b in segs:
                        self._add("keepout", None, set(zl), LineString([a, b]), ring=(ring, tot), pos=pos)
                        pos += math.hypot(b[0] - a[0], b[1] - a[1])
                    ring += 1
        for s in (fixed or {}).get("segments", []):
            if s["layer"] in Ls:
                a, b = tuple(s["a"]), tuple(s["b"])
                core = LineString([a, b]) if a != b else Point(a)
                self._add("fixed", s["net"], {s["layer"]}, core, s["w"] / 2)
        for v in (fixed or {}).get("vias", []):
            self._add("fixed", v["net"], set(Ls), Point(v["x"], v["y"]), v["d"] / 2)

    # ----------------------------------------------------------------------------------------- clearance
    def obs_clr(self, fid, net, exit_refs=()):
        """clearance (mm) a track of `net` keeps from feature fid (0 for its own pad / fixed copper)"""
        f = self.features[fid]
        R = self.R
        if f.kind == "pad":
            if net is not None and net == f.net:
                return 0.0
            if R.TRUE and f.ovr is not None:
                return max(f.ovr, f.mask) + f.ae
            if R.FPX and f.ref in exit_refs:
                return max(R.CLR, f.cfl or 0.0, f.mask) + f.ae
            return max(R.clr(net), max(R.clr(f.net), f.cfl or 0.0, f.mask) + f.ae)
        if f.kind == "hole":
            return R.HOLE_CLR
        if f.kind == "edge":
            return R.EDGE
        if f.kind == "keepout":
            return 0.0
        if net is not None and net == f.net:
            return 0.0
        return R.pair(net, f.net)

    # ------------------------------------------------------------------------------------------- layer
    def _same_ring_ok(self, fa, fb, d0):
        """two segments of one ring (outline / keep-out): a cut only across a neck (path along the ring >> d0)"""
        A, B = self.features[fa], self.features[fb]
        if A.ring is None or B.ring is None or A.ring[0] != B.ring[0]:
            return True
        tot = A.ring[1]
        a0, a1 = A.pos, A.pos + A.seglen
        b0, b1 = B.pos, B.pos + B.seglen
        if a0 > b0:
            a0, a1, b0, b1 = b0, b1, a0, a1
        gap = min(max(b0 - a1, 0.0), max(tot - b1 + a0, 0.0))     # along the ring, either way round
        return d0 > 1e-6 and gap > 3 * d0 + 0.3

    def _build_layer(self, L):
        lay = Layer(L)
        F = [f for f in self.features if L in f.layers]
        lay.fids = [f.fid for f in F]
        # ---- triangulation of the free space
        P, lab = [], []
        for f in F:
            s = _sample_boundary(f.shape, self.sample)
            P.append(s)
            lab.append(np.full(len(s), f.fid))
        P = np.vstack(P)
        lab = np.concatenate(lab)
        key = np.round(P / 1e-5).astype(np.int64)
        _, ui = np.unique(key, axis=0, return_index=True)
        ui.sort()
        P, lab = P[ui], lab[ui]
        # overlapping features (a footprint's same-net sub-pads, an exposed pad made of several pads): samples of one
        # inside another are dropped, so no triangle edge runs through an obstacle
        solid_f = [f for f in F if f.shape.geom_type in ("Polygon", "MultiPolygon")]
        if solid_f:
            sst = shapely.STRtree([f.shape for f in solid_f])
            pi, fi = sst.query(shapely.points(P[:, 0], P[:, 1]), predicate="within")
            sfid = np.array([f.fid for f in solid_f])
            inside = pi[sfid[fi] != lab[pi]]
            if len(inside):
                m = np.ones(len(P), bool)
                m[inside] = False
                P, lab = P[m], lab[m]
        D = Delaunay(P)
        T = D.simplices
        C = P[T].mean(axis=1)
        solid = [f.shape for f in F if f.shape.geom_type in ("Polygon", "MultiPolygon")]
        blocked = np.zeros(len(T), bool)
        if solid:
            st = shapely.STRtree(solid)
            cp = shapely.points(C[:, 0], C[:, 1])
            ii, _ = st.query(cp, predicate="within")
            blocked[np.unique(ii)] = True
        outl = self.R.g.outline
        shapely.prepare(outl)
        blocked |= ~shapely.contains_xy(outl, C[:, 0], C[:, 1])
        # keep-out areas (no tracks) are solid too
        for z in self.bd["zones"]:
            if z.get("rule_area") and z.get("no_tracks") and L in z["layers"]:
                kp = gridmod.mkpoly(z["outline"])
                if kp is not None:
                    blocked |= shapely.contains_xy(kp, C[:, 0], C[:, 1])
        keep = np.nonzero(~blocked)[0]
        remap = -np.ones(len(T), np.int64)
        remap[keep] = np.arange(len(keep))
        lay.pts, lay.pfeat = P, lab
        lay._D, lay._remap = D, remap
        lay.tri = T[keep]
        nb = D.neighbors[keep]
        lay.nbr = np.where(nb >= 0, remap[np.maximum(nb, 0)], -1)
        # ---- gaps: kept-triangle edges between two features
        gid = {}
        eg = -np.ones((len(keep), 3), np.int64)
        tl = lab[lay.tri]
        for k in range(3):
            a, b = tl[:, (k + 1) % 3], tl[:, (k + 2) % 3]
            for t in np.nonzero(a != b)[0]:
                pr = (min(a[t], b[t]), max(a[t], b[t]))
                if pr not in gid:
                    gid[pr] = len(gid)
                eg[t, k] = gid[pr]
        lay.edge_gap = eg
        # conformity: a gap edge (between two features) must not pass through a third feature
        ti, ki = np.nonzero(eg >= 0)
        if len(ti):
            va = lay.tri[ti, (ki + 1) % 3]
            vb = lay.tri[ti, (ki + 2) % 3]
            el = shapely.linestrings(np.stack([P[va], P[vb]], axis=1))
            sst = shapely.STRtree([f.shape for f in F])
            ei, fi = sst.query(el, predicate="crosses")
            fid_arr = np.array([f.fid for f in F])
            bad = set()
            for e, f in zip(ei, fi):
                if fid_arr[f] != lab[va[e]] and fid_arr[f] != lab[vb[e]] and F[f].shape.geom_type == "Polygon":
                    bad.add(e)
            lay.nonconform = len(bad)
        lay.gaps = [None] * len(gid)
        for pr, i in gid.items():
            lay.gaps[i] = pr
        # ---- candidate pairs: CDT gaps + all features within reach
        cand = set(gid.keys())
        st = shapely.STRtree([f.shape for f in F])
        ii, jj = st.query([f.shape for f in F], predicate="dwithin", distance=self.reach)
        for i, j in zip(ii, jj):
            if i < j:
                a, b = F[i].fid, F[j].fid
                cand.add((min(a, b), max(a, b)))
        cand = sorted(cand)
        if not cand:
            self.layer[L], self.cuts[L] = lay, []
            return
        ca = [self.features[a].core for a, _ in cand]
        cb = [self.features[b].core for _, b in cand]
        sl = shapely.shortest_line(ca, cb)
        xy = shapely.get_coordinates(sl).reshape(-1, 2, 2)
        cuts = []
        for k, (a, b) in enumerate(cand):
            A, B = self.features[a], self.features[b]
            (x0, y0), (x1, y1) = xy[k]
            dc = math.hypot(x1 - x0, y1 - y0)
            d0 = dc - A.r - B.r
            if d0 > self.reach and (a, b) not in gid:
                continue
            if not self._same_ring_ok(a, b, max(d0, 0.0)):
                continue
            if dc > 1e-9:
                ux, uy = (x1 - x0) / dc, (y1 - y0) / dc
            else:
                ux, uy = 1.0, 0.0
            p = (x0 + ux * A.r, y0 + uy * A.r)
            q = (x1 - ux * B.r, y1 - uy * B.r)
            if d0 <= 0:
                p = q = ((x0 + x1) / 2, (y0 + y1) / 2)
            cuts.append([a, b, p, q, max(d0, 0.0), (a, b) in gid])
        # visibility: S may touch no other feature of the layer (shrunk by 0.1 um at both ends)
        segs = []
        for a, b, p, q, d0, _ in cuts:
            if d0 > 2e-4:
                ux, uy = (q[0] - p[0]) / d0, (q[1] - p[1]) / d0
                segs.append(LineString([(p[0] + ux * 1e-4, p[1] + uy * 1e-4), (q[0] - ux * 1e-4, q[1] - uy * 1e-4)]))
            else:
                segs.append(Point(p))
        hit = collections.defaultdict(set)
        si, fi = st.query(segs, predicate="intersects")
        for s, f in zip(si, fi):
            hit[s].add(F[f].fid)
        lay.gap_cut = {}
        out = []
        for k, (a, b, p, q, d0, incdt) in enumerate(cuts):
            others = hit.get(k, set()) - {a, b}
            if d0 > 2e-4 and others:
                continue                    # not visible (a gap of this kind: two fans around a third feature)
            if d0 <= 2e-4 and not incdt:
                continue
            c = Cut(len(self.cut_list), L, a, b, p, q, d0, incdt, gid.get((a, b), -1))
            self.cut_list.append(c)
            out.append(c)
            if incdt:
                lay.gap_cut[gid[(a, b)]] = c.cid
        lay.blocked_gaps = sum(1 for pr in gid if gid[pr] not in lay.gap_cut)
        # a gap whose global shortest segment is blocked (A and B face each other on both sides of a third feature):
        # its cut is its own shortest triangle edge (boundary sample to boundary sample; approx = True, d0 exact to
        # the sampling: a few um long at most)
        best = {}
        for t, k in zip(*np.nonzero(eg >= 0)):
            gi = int(eg[t, k])
            if gi in lay.gap_cut:
                continue
            a, b = lay.tri[t, (k + 1) % 3], lay.tri[t, (k + 2) % 3]
            d = float(np.hypot(*(P[a] - P[b])))
            if gi not in best or d < best[gi][0]:
                best[gi] = (d, a, b)
        for gi, (d, a, b) in sorted(best.items()):
            fa, fb = lay.gaps[gi]
            if lab[a] != fa:
                a, b = b, a
            c = Cut(len(self.cut_list), L, fa, fb, tuple(P[a]), tuple(P[b]), d, True, gi)
            c.approx = True
            self.cut_list.append(c)
            out.append(c)
            lay.gap_cut[gi] = c.cid
        self.layer[L], self.cuts[L] = lay, out
        self.log("topo %s: %d features, %d samples, %d triangles, %d gaps (%d without a visible shortest segment, "
                 "%d non-conforming edges), %d critical cuts" % (L, len(F), len(P), len(keep), len(gid),
                                                                 lay.blocked_gaps, lay.nonconform, len(out)))

    # ----------------------------------------------------------------------------------------- capacity
    def capacity(self, cut, w, net=None):
        """(k, slack, free): the number k of tracks of width w (class of `net`; None = the base class) that fit through
        the cut side by side, the slack (mm) left with k tracks, and the free length d0 - c(A) - c(B)."""
        ca = self.obs_clr(cut.fa, net)
        cb = self.obs_clr(cut.fb, net)
        c = self.R.clr(net)           # pair clearance of two tracks of this class
        free = cut.d0 - ca - cb
        if free < w - 1e-9:
            return 0, free, free
        k = int(math.floor((free + c + 1e-9) / (w + c)))
        return k, free - k * w - (k - 1) * c, free

    def _own(self, fid, net):
        f = self.features[fid]
        return f.kind in ("pad", "fixed") and net is not None and net == f.net

    def required(self, cut, passes):
        """exact length (mm) the ordered passes [(net, occupancy, kind, exit_refs), ...] (p -> q) need through the cut.

        A pass of the end obstacle's own net needs no clearance there and may overlap it: a track crossing S at t >= 0
        keeps >= w/2 of its copper inside S, a via chord (already clipped to S) may lie wholly over its own pad."""
        if not passes:
            return 0.0
        R = self.R
        last = len(passes) - 1
        tot = 0.0
        for i, (n, o, k, x) in enumerate(passes):
            ownA = i == 0 and self._own(cut.fa, n)
            ownB = i == last and self._own(cut.fb, n)
            allow = o / 2 if k == "track" else o
            if ownA and ownB:
                inside = 0.0
            elif ownA or ownB:
                inside = o - allow
            else:
                inside = o
            tot += inside
            if i == 0 and not ownA:
                tot += self.obs_clr(cut.fa, n, x)
            if i == last and not ownB:
                tot += self.obs_clr(cut.fb, n, x)
            if i < last:
                tot += R.pair(n, passes[i + 1][0])
        return tot

    def passes(self, L, cop, cuts=None):
        """{cut id: ordered passes} of copper `cop` (Copper) through the cuts of layer L.

        A pass is a maximal run of crossings of one net along S: a track centreline crossing S (occupancy = width; a
        segment lying along S occupies its overlap + width) or a via disk covering part of S (occupancy = chord)."""
        cuts = self.cuts[L] if cuts is None else cuts
        if not cuts:
            return {}
        tree, geoms = cop.tree(L)
        S = cop.segs[L]
        lines = [c.line() if c.d0 > 0 else Point(c.p) for c in cuts]
        items = collections.defaultdict(list)       # cut index -> [(t_centre, net, occ, kind, exit_refs)]
        if tree is not None:
            ci, ti = tree.query(lines, predicate="intersects")
            for k, t in zip(ci, ti):
                c = cuts[k]
                if c.d0 <= 0:
                    continue
                net, w, a, b = S[t]
                inter = lines[k].intersection(geoms[t])
                if inter.is_empty:
                    continue
                ts = [lines[k].project(Point(xy)) for xy in shapely.get_coordinates(inter)]
                lo, hi = min(ts), max(ts)
                items[k].append(((lo + hi) / 2, net, (hi - lo) + w, "track", cop.exit_refs(L, t) if self.R.FPX else ()))
        VS = [v for v in cop.vias if v[3] is None or L in v[3]]
        if VS:
            vt = shapely.STRtree([Point(v[2]) for v in VS])
            rmax = max(v[1] for v in VS)
            ci, vi = vt.query(lines, predicate="dwithin", distance=rmax)
            for k, v in zip(ci, vi):
                c = cuts[k]
                if c.d0 <= 0:
                    continue
                net, r, (x, y), _ = VS[v]
                ln = lines[k]
                dd = ln.distance(Point(x, y))
                if dd >= r:
                    continue
                t = ln.project(Point(x, y))
                h = math.sqrt(r * r - dd * dd)
                lo, hi = max(t - h, 0.0), min(t + h, c.d0)
                if hi > lo:
                    items[k].append(((lo + hi) / 2, net, hi - lo, "via", ()))
        out = {}
        for k, its in items.items():
            its.sort(key=lambda x: x[0])
            grp = []
            for t, net, occ, kind, xr in its:
                if grp and grp[-1][0] == net:
                    n_, o_, k_, x_ = grp[-1]
                    grp[-1] = (net, max(o_, occ), "track" if "track" in (k_, kind) else "via", frozenset(x_) | frozenset(xr))
                else:
                    grp.append((net, occ, kind, frozenset(xr)))
            out[cuts[k].cid] = grp
        return out

    def pair_clr(self, fa, fb):
        """clearance between two features themselves when one is fixed copper (a frozen via / track); None when both
        are board obstacles (their spacing is the board's, not checked here)"""
        A, B = self.features[fa], self.features[fb]
        if A.kind != "fixed" and B.kind != "fixed":
            return None
        if A.kind != "fixed":
            A, B, fa, fb = B, A, fb, fa
        if B.kind == "fixed":
            return self.R.pair(A.net, B.net)
        return self.obs_clr(fb, A.net)

    def check(self, cop, tol=TOL, layers=None):
        """the capacity check of copper `cop` on every cut: list of rows
        {cid, layer, fa, fb, d0, k (passes), nets, required, slack, over}.  A cut with no pass is listed only when one
        side is fixed copper (`fixed=`) closer to the other side than their clearance (k = 0)."""
        rows = []
        for L in (layers or self.layers):
            ps = self.passes(L, cop)
            for c in self.cuts[L]:
                pa = ps.get(c.cid)
                if not pa:
                    pc = self.pair_clr(c.fa, c.fb)
                    if pc is not None and c.d0 < pc - tol:
                        rows.append(dict(cid=c.cid, layer=L, fa=c.fa, fb=c.fb, d0=c.d0, k=0, nets=[], kinds=[],
                                         required=pc, slack=c.d0 - pc, over=True, in_cdt=c.in_cdt, mid=c.mid))
                    continue
                req = self.required(c, pa)
                rows.append(dict(cid=c.cid, layer=L, fa=c.fa, fb=c.fb, d0=c.d0, k=len(pa),
                                 nets=[x[0] for x in pa], kinds=[x[2] for x in pa], required=req,
                                 slack=c.d0 - req, over=req > c.d0 + tol, in_cdt=c.in_cdt, mid=c.mid))
        return rows

    # ------------------------------------------------------------------ topological crossings (dual graph)
    def _edge_index(self, L):
        lay = self.layer[L]
        if getattr(lay, "_eidx", None) is None:
            keys, lines, gids = {}, [], []
            ti, ki = np.nonzero(lay.edge_gap >= 0)
            for t, k in zip(ti, ki):
                a, b = lay.tri[t, (k + 1) % 3], lay.tri[t, (k + 2) % 3]
                e = (min(a, b), max(a, b))
                if e in keys:
                    continue
                keys[e] = len(lines)
                lines.append(LineString([lay.pts[a], lay.pts[b]]))
                gids.append(lay.edge_gap[t, k])
            lay._eidx = (shapely.STRtree(lines) if lines else None, lines, np.array(gids, np.int64))
        return lay._eidx

    def locate(self, L, x, y):
        """the kept triangle of layer L containing (x, y), or -1 (inside an obstacle / off the board)"""
        lay = self.layer[L]
        t = int(lay._D.find_simplex(np.array([[x, y]]))[0])
        return int(lay._remap[t]) if t >= 0 else -1

    def gap_sequence(self, L, pts, widths=None):
        """the reduced sequence of gap ids a polyline crosses on layer L ([(gap, width)] when `widths`, the width of each
        polyline segment, is given).

        Crossings of triangle edges are taken in order along the path; a crossing immediately undone through the same
        edge (a bend inside a triangle) cancels; consecutive crossings of the same gap (the edges of one fan between
        the same two features) are one.  A fan run at either end of the path that the path does not leave (its end
        point lies in a triangle of that fan: a via or track end inside the corridor between the two features) is
        not a pass and is dropped."""
        tree, lines, gids = self._edge_index(L)
        if tree is None or len(pts) < 2:
            return []
        ln = LineString(pts)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(np.asarray(pts, float), axis=0).T))])
        ev = []
        for e in tree.query(ln, predicate="intersects"):
            inter = ln.intersection(lines[e])
            for xy in shapely.get_coordinates(inter):
                ev.append((ln.project(Point(xy)), int(e)))
        ev.sort()
        st = []
        for s_, e in ev:
            if st and st[-1][1] == e:
                st.pop()
            else:
                st.append((s_, e))
        out = []
        for s_, e in st:
            g = int(gids[e])
            k = min(int(np.searchsorted(cum, s_, side="right")) - 1, len(pts) - 2)
            w = widths[k] if widths is not None else 0.0
            if not out or out[-1][0] != g:
                out.append([g, w])
            else:
                out[-1][1] = max(out[-1][1], w)
        lay = self.layer[L]

        def inside_fan(p, g):
            t = self.locate(L, p[0], p[1])
            if t < 0:
                return False
            return set(int(v) for v in lay.pfeat[lay.tri[t]]) <= set(lay.gaps[g])
        if out and inside_fan(pts[0], out[0][0]):
            out.pop(0)
        if out and inside_fan(pts[-1], out[-1][0]):
            out.pop()
        return [(g, w) for g, w in out] if widths is not None else [g for g, _ in out]

    def topo_demand(self, cop, L):
        """{gap id: {net: width}}: the nets whose reduced track paths (net_paths + gap_sequence) pass each gap of L,
        at the width of the track where it crosses.

        A net that owns one of the gap's two features is not demand there: its track leaves its own pad (the path
        starts inside the obstacle), and crossing a fan edge at the gap's mouth on the way out is not a pass between
        the two features (pin escape is the router's terminal access, not gap use)."""
        lay = self.layer[L]
        dem = collections.defaultdict(dict)
        for net, ws, pts in net_paths(cop, L):
            for g, w in self.gap_sequence(L, pts, ws):
                fa, fb = lay.gaps[g]
                if net == self.features[fa].net or net == self.features[fb].net:
                    continue
                dem[g][net] = max(w, dem[g].get(net, 0.0))
        return dem

    def check_topological(self, cop, tol=TOL, layers=None):
        """the capacity check with the topological demand (what a router on the dual graph counts): every CDT gap with a
        visible shortest segment, k = distinct nets passing it, in the order own-net of A first, own-net of B last
        (the rest in name order).  Rows as check(), plus 'gap'."""
        rows = []
        for L in (layers or self.layers):
            lay = self.layer[L]
            for g, nets in self.topo_demand(cop, L).items():
                cid = lay.gap_cut.get(g)
                if cid is None:
                    continue
                c = self.cut_list[cid]
                A, B = self.features[c.fa], self.features[c.fb]
                order = sorted(nets, key=lambda n: (0 if n == A.net else 2 if n == B.net else 1, n))
                pa = [(n, nets[n], "track", frozenset()) for n in order]
                req = self.required(c, pa)
                rows.append(dict(cid=cid, gap=g, layer=L, fa=c.fa, fb=c.fb, d0=c.d0, k=len(pa), nets=order,
                                 required=req, slack=c.d0 - req, over=req > c.d0 + tol, mid=c.mid))
        return rows

    def describe(self, fid):
        f = self.features[fid]
        if f.kind == "pad":
            return "%s.%s(%s)" % (f.ref, f.num, f.net or "-")
        return f.kind


def pad_index(rules):
    """{net: [(ref, exact pad shape, layer names)]} for Copper(pads=...) (setup fp_exit_base_clr)."""
    g = rules.g
    out = collections.defaultdict(list)
    for p in g.pads:
        if p["net"] and p["kind"] != "npth":
            out[p["net"]].append((p["ref"], p["poly"], {g.layers[l] for l in p["layers"]}))
    return out


def net_paths(cop, L):
    """[(net, [width of each segment], [points])]: the copper's tracks of layer L chained into maximal paths (ends at
    branch points, track ends, vias / pads), for gap_sequence."""
    out = []
    by = collections.defaultdict(list)
    for net, w, a, b in cop.segs[L]:
        by[net].append((w, a, b))
    for net, ss in by.items():
        key = lambda p: (round(p[0], 4), round(p[1], 4))
        adj = collections.defaultdict(list)
        for k, (w, a, b) in enumerate(ss):
            adj[key(a)].append(k)
            adj[key(b)].append(k)
        used = [False] * len(ss)
        starts = [n for n, v in adj.items() if len(v) != 2] + list(adj.keys())
        for n0 in starts:
            for k0 in adj[n0]:
                if used[k0]:
                    continue
                pts, n, k, w = [n0], n0, k0, []
                while True:
                    used[k] = True
                    _, a, b = ss[k]
                    n = key(b) if key(a) == n else key(a)
                    pts.append(n)
                    w.append(ss[k][0])
                    nxt = [j for j in adj[n] if not used[j]]
                    if len(adj[n]) != 2 or not nxt:
                        break
                    k = nxt[0]
                out.append((net, w, pts))
    return out


def window_rank(rows, size=2.0, key="score"):
    """rank square windows (size mm, aligned to a size/2 lattice, so each cut falls in 4 windows) by the summed
    `score` of the rows whose cut midpoint lies in them.  rows: dicts with 'mid' and 'score'.  Returns
    [(score, (x0, y0, x1, y1), n_rows)] best first, overlapping windows suppressed."""
    h = size / 2
    acc = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        if r.get(key, 0) <= 0:
            continue
        x, y = r["mid"]
        i, j = math.floor(x / h), math.floor(y / h)
        for di in (0, -1):
            for dj in (0, -1):
                a = acc[(i + di, j + dj)]
                a[0] += r[key]
                a[1] += 1
    ranked = sorted(acc.items(), key=lambda kv: -kv[1][0])
    out, taken = [], []
    for (i, j), (s, n) in ranked:
        box = (i * h, j * h, i * h + size, j * h + size)
        if any(abs(i - a) < 2 and abs(j - b) < 2 for a, b in taken):
            continue
        taken.append((i, j))
        out.append((round(s, 3), tuple(round(v, 2) for v in box), n))
    return out
