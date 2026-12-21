"""exactroute.py - exact, gridless reroute of conflicting nets / net pairs on the exported copper (research round 3,
idea R3-1; research notes).

The lattice router's leftover conflicts are small 2-4-net tangles, and many exact-feasible routes do not exist on
the 0.1 mm lattice.  This stage works on the exported copper (route.json: exact segments and vias) with everything
else fixed:

  1. geomcheck finds the exact violations; every signal net in one is a candidate (pour / plane nets and their stubs
     are never moved: the fill decides their connectivity).
  2. For a net N, three repairs are tried in order, the first that validates is kept:
       local  rip N's copper chains at its violation points (the chain back to the nearest pad / junction / via that
              still carries the rest of the net: dangling ends are pruned), then reconnect N's islands;
       full   rip all of N's copper and route it again pad to pad;
       pair   for each signal partner P of N's violations: rip both (local, then full), route N then P and P then N.
  3. Routing one connection is an octilinear A* (8 directions, bends of 45 / 90 degrees only, bend and via costs,
     so few bends) on a fine raster (0.02 mm, coarser only for big boxes) of N's EXACT free space: every other
     item's copper inflated by the pair clearance (Router.clr(): per-net class clearance) + N's half width, pads
     (mask expansion, pad arc error), NPTH holes and via drills (hole clearance), the board edge, no-track rule
     areas, solder mask openings of other nets and reserved thermal-spoke regions.  Vias may sit only where the via
     disk is exactly clear on every layer (+ hole-to-hole to every drill, no-via rule areas, the router's plane /
     thermal / mask via maps).  The free mask keeps a raster margin (0.72 h) so a path between two free cell centres
     is exactly legal.  One width per net: the net's existing track width.
  4. A repair is accepted only when, on the new copper, geomcheck finds no violation involving the changed nets,
     every changed net is connected (pull.net_islands: KiCad round-cap joining rules; never more islands than
     before) and the fill model does not predict more unconnected pour items or starved thermals.

Opt-in in flow.py's PGN path (setup "exact_fix": true), after export / pull / spoke stubs and before the single KiCad
round.  Work is counted (A* expansions + raster cells); in deterministic mode the budget ("exact_fix_min", default
15) reads the virtual work clock (determ.now()), and every order is sorted, so the result is repeatable.

CLI (offline, on a finished run):
  python pnr/exactroute.py <board> <route.json> <setup.json> <out_route.json> [--deterministic] [--budget-min M]
         [--tangle] [--tangle-min M]

Setup "exact_fix": "tangle" (or "tangle_fix": true) adds the tangle stage (pnr/tangle.py) after the ladder: rip sets
that include nearby OUTSIDE nets, orders and topology variants, for the clusters the ladder leaves.
"""
import math, collections, copy, heapq, json, os, sys, time
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from numba import njit

import determ
import geomcheck
import pull
from grid import mkpoly

H_MIN = 0.02            # raster step (mm) of the free-space search
MAX_CELLS = 450000      # raster cells per layer (bigger boxes get a coarser step)
BEND45 = 0.4            # mm-equivalent cost of a 45 degree bend
BEND90 = 0.9            # ... of a 90 degree bend
VIA_MM = 3.0            # ... of a via
PEN = 4.0               # extra cost per mm inside the corridor of a net routed later (pair / cluster repairs)
FULL_MAX_PADS = 8       # nets with more pads are only ripped locally
MAXEXP = 6000000        # A* expansions per search
EXP_S = 2.0e-7          # virtual seconds per A* expansion (deterministic budget; ~ wall time, numba)
CELL_S = 3.0e-6          # virtual seconds per raster cell built (python obstacle stamping)
EPS = 0.002             # extra exact margin on top of the raster margin
VERB = bool(os.environ.get("PNR_EXACT_VERBOSE"))

DIRS = np.array([(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)], np.int64)   # (di, dj)


# ---------------------------------------------------------------------------------------------- A* kernel
@njit(cache=True)
def _astar(free, vfree, src, tgt, tb, h, b45, b90, vcost, maxexp, pen):
    """octilinear A* over states (layer, i, j, incoming direction 0..7 or 8 = none).  free (NL, H, W) uint8: track
    centre allowed; vfree (H, W): via allowed; src / tgt (NL, H, W) uint8; tb = target box (i0, i1, j0, j1).
    pen (NL, H, W) float32: extra cost per mm on a cell (soft corridors of nets routed later).
    Turns of more than 90 degrees are forbidden.  Returns (path state indices, expansions)."""
    NL, H, W = free.shape
    ND = 9
    N = NL * H * W * ND
    dist = np.full(N, np.float32(1e30), np.float32)
    prev = np.full(N, -1, np.int32)
    done = np.zeros(N, np.uint8)
    di = np.array([0, 1, 1, 1, 0, -1, -1, -1])
    dj = np.array([1, 1, 0, -1, -1, -1, 0, 1])
    stp = np.array([1.0, 1.4142135, 1.0, 1.4142135, 1.0, 1.4142135, 1.0, 1.4142135]) * h
    heap = [(np.float32(0.0), np.int64(0))]
    heap.pop()

    for l in range(NL):
        for i in range(H):
            for j in range(W):
                if src[l, i, j] and free[l, i, j]:
                    s = ((l * H + i) * W + j) * ND + 8
                    dist[s] = 0.0
                    heapq.heappush(heap, (np.float32(0.0), np.int64(s)))
    nexp = 0
    goal = -1
    while len(heap) > 0 and nexp < maxexp:
        f, s = heapq.heappop(heap)
        if done[s]:
            continue
        done[s] = 1
        nexp += 1
        d = s % ND
        c = s // ND
        j = c % W
        c2 = c // W
        i = c2 % H
        l = c2 // H
        if tgt[l, i, j]:
            goal = s
            break
        g0 = dist[s]
        for d2 in range(8):
            ext = 0.0
            if d != 8:
                t = abs(d2 - d)
                if t > 4:
                    t = 8 - t
                if t >= 3:
                    continue
                if t == 1:
                    ext = b45
                elif t == 2:
                    ext = b90
            i2 = i + di[d2]
            j2 = j + dj[d2]
            if i2 < 0 or j2 < 0 or i2 >= H or j2 >= W or not free[l, i2, j2]:
                continue
            s2 = ((l * H + i2) * W + j2) * ND + d2
            g2 = g0 + stp[d2] * (1.0 + pen[l, i2, j2]) + ext
            if g2 < dist[s2] and not done[s2]:
                dist[s2] = g2
                prev[s2] = s
                # octile distance to the target box (admissible)
                a = 0
                if i2 < tb[0]:
                    a = tb[0] - i2
                elif i2 > tb[1]:
                    a = i2 - tb[1]
                b = 0
                if j2 < tb[2]:
                    b = tb[2] - j2
                elif j2 > tb[3]:
                    b = j2 - tb[3]
                hh = h * (max(a, b) + 0.41421356 * min(a, b))
                heapq.heappush(heap, (np.float32(g2 + hh), np.int64(s2)))
        if vfree[i, j]:
            for l2 in range(NL):
                if l2 == l or not free[l2, i, j]:
                    continue
                s2 = ((l2 * H + i) * W + j) * ND + 8
                g2 = g0 + vcost
                if g2 < dist[s2] and not done[s2]:
                    dist[s2] = g2
                    prev[s2] = s
                    heapq.heappush(heap, (np.float32(g2), np.int64(s2)))
    if goal < 0:
        return np.zeros(0, np.int64), nexp
    out = []
    s = goal
    while s >= 0:
        out.append(s)
        s = prev[s]
    res = np.zeros(len(out), np.int64)
    for k in range(len(out)):
        res[k] = out[len(out) - 1 - k]
    return res, nexp


@njit(cache=True)
def _seg_mask(M, i0, j0, x0, y0, h, ax, ay, bx, by, D):
    """M[i, j] |= centre within D of segment a-b (exact), only in the segment's box."""
    H, W = M.shape
    lo_j = max(int(math.floor((min(ax, bx) - D - x0) / h)), 0)
    hi_j = min(int(math.ceil((max(ax, bx) + D - x0) / h)), W - 1)
    lo_i = max(int(math.floor((min(ay, by) - D - y0) / h)), 0)
    hi_i = min(int(math.ceil((max(ay, by) + D - y0) / h)), H - 1)
    dx = bx - ax
    dy = by - ay
    L2 = dx * dx + dy * dy
    D2 = D * D
    for i in range(lo_i, hi_i + 1):
        y = y0 + i * h
        for j in range(lo_j, hi_j + 1):
            x = x0 + j * h
            if L2 > 0:
                t = ((x - ax) * dx + (y - ay) * dy) / L2
                if t < 0:
                    t = 0.0
                elif t > 1:
                    t = 1.0
            else:
                t = 0.0
            ex = ax + t * dx - x
            ey = ay + t * dy - y
            if ex * ex + ey * ey < D2:
                M[i, j] = 1


# ---------------------------------------------------------------------------------------------- copper helpers
def _key(p):
    return (round(p[0], 5), round(p[1], 5))


def _geom(s):
    a, b = tuple(s["a"]), tuple(s["b"])
    return LineString([a, b]) if a != b else Point(a)


def signal_nets(R):
    """nets this stage may move: not a pour / plane net (their copper and stubs belong to the fill)."""
    zn = set(R.su.get("pour_nets", {})) | set(R.su.get("planes", {}))
    return lambda n: bool(n) and not n.startswith("<") and n not in zn


def edge_of(R, net):
    """copper-to-edge clearance of net: the setup's, or a per-net override (R.edge_net, set only by the opt-in
    crossing resolver, pnr/crossfix.py, for the nets it moved with the board's own looser edge rule)."""
    en = getattr(R, "edge_net", None)
    return en.get(net, R.EDGE) if en else R.EDGE


def net_width(R, route, net):
    ws = [s["w"] for s in route["segments"] if s["net"] == net]
    if ws:
        return min(ws)
    if net in R.width:
        return R.real_w(net)
    return float(R.su.get("widths", {}).get(net, R.DEFAULT_W))


def net_pads(R, net):
    return [p for p in R.g.pads if p["net"] == net and p["kind"] != "npth" and p["layers"]]


class Island:
    def __init__(self):
        self.pads = []; self.segs = []; self.vias = []


def islands(R, net, segs, vias):
    """union-find of a net's copper with KiCad's joining rule (pull.net_islands): a track end joins with its round
    cap, a via / pad centre inside the other item.  Returns [Island] (with and without pads)."""
    g = R.g
    items = []
    for s in segs:
        a, b = tuple(s["a"]), tuple(s["b"])
        items.append(("t", _geom(s), s["w"] / 2, {s["layer"]}, (Point(a), Point(b)), s))
    for v in vias:
        P_ = Point(v["x"], v["y"])
        items.append(("v", P_, v["d"] / 2, set(g.layers), (P_,), v))
    for p in net_pads(R, net):
        items.append(("p", p["poly"], 0.0, {g.layers[l] for l in p["layers"]}, (Point(p["X"], p["Y"]),), p))
    par = list(range(len(items)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    if items:
        tree = shapely.STRtree([it[1] for it in items])
        rmax = max(it[2] for it in items)
        for k, (kind, G, r, ls, ends, _) in enumerate(items):
            rc = r if kind == "t" else 0.0
            for e in ends:
                for j in tree.query(e, predicate="dwithin", distance=rmax + rc + 1e-6):
                    if j == k:
                        continue
                    kind2, G2, r2, ls2, _, _ = items[j]
                    if ls & ls2 and G2.distance(e) <= r2 + rc + 1e-6:
                        par[f(j)] = f(k)
    groups = collections.OrderedDict()
    for k in range(len(items)):
        groups.setdefault(f(k), []).append(k)
    out = []
    for ks in groups.values():
        I = Island()
        for k in ks:
            kind, *_, obj = items[k]
            (I.pads if kind == "p" else I.segs if kind == "t" else I.vias).append(obj)
        out.append(I)
    return out


def prune(R, net, segs, vias):
    """drop dangling copper: track ends that join nothing (no pad, via or other track of the net) and vias joined on
    fewer than two layers without a pad, repeatedly; then islands without a pad."""
    g = R.g
    pads = net_pads(R, net)
    segs = list(segs); vias = list(vias)
    while True:
        changed = False
        # endpoint joins (same rule as islands())
        keep = []
        for k, s in enumerate(segs):
            r = s["w"] / 2
            dangling = False
            for e in (tuple(s["a"]), tuple(s["b"])):
                E = Point(e)
                ok = any(s["layer"] in {g.layers[l] for l in p["layers"]} and p["poly"].distance(E) <= r + 1e-6
                         for p in pads)
                if not ok:
                    ok = any(math.hypot(v["x"] - e[0], v["y"] - e[1]) <= v["d"] / 2 + r + 1e-6 for v in vias)
                if not ok:
                    for k2, s2 in enumerate(segs):
                        if k2 != k and s2["layer"] == s["layer"] and _geom(s2).distance(E) <= s2["w"] / 2 + r + 1e-6:
                            ok = True; break
                if not ok:
                    dangling = True; break
            if dangling and math.dist(s["a"], s["b"]) > 0:
                changed = True
            else:
                keep.append(s)
        segs = keep
        vk = []
        for v in vias:
            P_ = Point(v["x"], v["y"])
            ls = {s["layer"] for s in segs if _geom(s).distance(P_) <= v["d"] / 2 + s["w"] / 2 + 1e-6}
            onpad = any(p["poly"].distance(P_) <= v["d"] / 2 for p in pads)
            if len(ls) >= 2 or onpad:
                vk.append(v)
            else:
                changed = True
        vias = vk
        if not changed:
            break
    isl = islands(R, net, segs, vias)
    keep_s, keep_v = [], []
    for I in isl:
        if I.pads:
            keep_s += I.segs; keep_v += I.vias
    ids = {id(s) for s in keep_s}; idv = {id(v) for v in keep_v}
    return [s for s in segs if id(s) in ids], [v for v in vias if id(v) in idv]


# ---------------------------------------------------------------------------------------------- free space raster
class Raster:
    def __init__(self, box, h, NL):
        x0, y0, x1, y1 = box
        self.h = h
        self.x0, self.y0 = x0, y0
        self.W = int(math.ceil((x1 - x0) / h)) + 1
        self.H = int(math.ceil((y1 - y0) / h)) + 1
        self.NL = NL
        self.xs = x0 + np.arange(self.W) * h
        self.ys = y0 + np.arange(self.H) * h

    def xy(self, i, j):
        return (round(self.x0 + j * self.h, 5), round(self.y0 + i * self.h, 5))

    def sub(self, bounds, D):
        """index window (i0, i1, j0, j1) of a bounds box grown by D, or None."""
        h = self.h
        j0 = max(int(math.floor((bounds[0] - D - self.x0) / h)), 0)
        j1 = min(int(math.ceil((bounds[2] + D - self.x0) / h)), self.W - 1)
        i0 = max(int(math.floor((bounds[1] - D - self.y0) / h)), 0)
        i1 = min(int(math.ceil((bounds[3] + D - self.y0) / h)), self.H - 1)
        if j0 > j1 or i0 > i1:
            return None
        return i0, i1, j0, j1

    def stamp_poly(self, M, poly, D):
        """M |= cell centre within D of the polygon (buffered polygon, inscribed arcs: D carries + EPS)."""
        w = self.sub(poly.bounds, D)
        if w is None:
            return
        i0, i1, j0, j1 = w
        P = poly.buffer(D, quad_segs=16) if D > 0 else poly
        X, Y = np.meshgrid(self.xs[j0:j1 + 1], self.ys[i0:i1 + 1])
        M[i0:i1 + 1, j0:j1 + 1] |= shapely.contains_xy(P, X, Y) | shapely.intersects_xy(P.boundary, X, Y)

    def stamp_seg(self, M, a, b, D):
        _seg_mask(M, 0, 0, self.x0, self.y0, self.h, float(a[0]), float(a[1]), float(b[0]), float(b[1]), float(D))


def free_space(R, route, net, w, box, h, extra_obst=()):
    """(raster, free (NL, H, W) uint8, vfree (H, W) uint8) of net's exact free space in box: every other net's copper
    of route fixed.  The free test of a cell centre keeps a raster margin so segments between free centres are
    exactly legal."""
    g = R.g
    L = list(g.layers)
    NL = len(L)
    ras = Raster(box, h, NL)
    ks = getattr(R, "KSPACE", False)                    # setup exact_space "kicad" (pnr/kspace.py)
    if ks:
        import kspace
        m = kspace.raster_margin(h) + (EPS - 0.002)     # minimal margin (EPS shifts, e.g. lko --relax, still apply)
    else:
        m = 0.72 * h + EPS                              # raster margin
    VD, VDR = R.VIA_D, R.VIA_DRILL
    cn = R.clr(net)
    blk = np.zeros((NL, ras.H, ras.W), np.uint8)
    vblk = np.zeros((ras.H, ras.W), np.uint8)
    bx = shapely.box(*box).buffer(max(R.CLR_MAX, R.HOLE_CLR) + VD + 1.0)
    for s in route["segments"]:
        if s["net"] == net:
            continue
        a, b = s["a"], s["b"]
        if max(a[0], b[0]) < bx.bounds[0] or min(a[0], b[0]) > bx.bounds[2] or \
                max(a[1], b[1]) < bx.bounds[1] or min(a[1], b[1]) > bx.bounds[3]:
            continue
        c = max(cn, R.clr(s["net"]))
        # a segment on a non-routing (plane) layer, e.g. a spoke_exact stub into a plane fill (batch 4 test board AE:
        # inner layer "3.3v"), blocks no routing layer, only via sites
        if s["layer"] in L:
            ras.stamp_seg(blk[L.index(s["layer"])], a, b, s["w"] / 2 + c + w / 2 + m)
        # a via keeps the pair clearance from its pad AND hole clearance from its drill (geomcheck checks both)
        ras.stamp_seg(vblk, a, b, s["w"] / 2 + max(c + VD / 2, VDR / 2 + R.HOLE_CLR) + m)
    for v in route["vias"]:
        P_ = (v["x"], v["y"])
        if not bx.contains(Point(P_)):
            continue
        if v["net"] == net:
            # own vias: hole-to-hole only
            ras.stamp_seg(vblk, P_, P_, v["drill"] / 2 + R.H2H + VDR / 2 + m)
            continue
        c = max(cn, R.clr(v["net"]))
        Dt = max(v["d"] / 2 + c, v["drill"] / 2 + R.HOLE_CLR) + w / 2 + m
        for li in range(NL):
            ras.stamp_seg(blk[li], P_, P_, Dt)
        ras.stamp_seg(vblk, P_, P_, max(v["d"] / 2 + c + VD / 2, v["drill"] / 2 + R.HOLE_CLR + VD / 2,
                                        v["drill"] / 2 + R.H2H + VDR / 2, VDR / 2 + R.HOLE_CLR + v["d"] / 2) + m)
    for p in g.pads:
        if p["kind"] == "npth":
            continue
        if not bx.intersects(p["poly"]):
            continue
        if p["net"] == net:
            # own pad: no via in it (the router never does); tracks are free there.  true_rules: a via may touch /
            # overlap its own pad (KiCad), only its centre stays out of an SMD pad
            if getattr(R, "TRUE", False):
                if p["kind"] != "pth":
                    ras.stamp_poly(vblk, p["poly"], m)
            else:
                ras.stamp_poly(vblk, p["poly"], VD / 2 + m)
            continue
        if ks:
            # exact pad shape: core + radius, the arc tax only where the outline is an inscribed polygon
            pg, pr, ae = kspace.pad_geom(p)
        else:
            pg, pr, ae = p["poly"], 0.0, geomcheck.PAD_ARC_ERR
        if getattr(R, "TRUE", False) and p.get("ovr") is not None:
            c = max(p["ovr"], p.get("mask_exp") or 0.0) + ae
        else:
            c = max(cn, max(R.clr(p["net"]), p.get("cfl") or 0.0, p.get("mask_exp") or 0.0) + ae)
        for li in p["layers"]:
            if li < NL:
                ras.stamp_poly(blk[li], pg, pr + c + w / 2 + m)
        ras.stamp_poly(vblk, pg, pr + max(c + VD / 2, VDR / 2 + R.HOLE_CLR) + m)
    for h in g.holes:
        x, y, r, hp = h
        if not bx.contains(Point(x, y)) and not (hp.get("hole_e") and bx.distance(Point(x, y)) < r + R.HOLE_CLR + VD):
            continue
        ha, hb = g.hole_ends(h)
        for li in range(NL):
            ras.stamp_seg(blk[li], ha, hb, r + R.HOLE_CLR + w / 2 + m)
        ras.stamp_seg(vblk, ha, hb, max(r + R.HOLE_CLR + VD / 2, r + R.H2H + VDR / 2) + m)
    for (x, y, r) in g.drills:
        if bx.contains(Point(x, y)):
            ras.stamp_seg(vblk, (x, y), (x, y), r + R.H2H + VDR / 2 + m)
    for poly, ls in R.rule_keep:
        if bx.intersects(poly):
            for li in ls:
                ras.stamp_poly(blk[li], poly, w / 2 + m)
    for z in g.bd["zones"]:
        if z.get("rule_area") and z.get("no_vias") and set(z["layers"]) & set(g.layers):
            poly = mkpoly(z["outline"])        # (a rule area on no copper layer forbids no via: I136)
            if poly is not None and bx.intersects(poly):
                ras.stamp_poly(vblk, poly, VD / 2 + m)
    nid = R.netid.get(net)
    for poly, l, allowed in getattr(R, "mask_keep", []):
        if allowed != nid and bx.intersects(poly):
            ras.stamp_poly(blk[l], poly, w / 2 + m)
            ras.stamp_poly(vblk, poly, VD / 2 + m)
    for (poly, tnid, ls, zclr, pk) in getattr(R, "thermals", []):
        if tnid != nid and bx.intersects(poly):
            c = max(zclr, cn)
            if not (ks and pk not in R.therm_hard):
                # (kicad space: a soft reservation is a track cost in connect(), as THERM_SOFT on the lattice)
                for li in ls:
                    ras.stamp_poly(blk[li], poly, c + w / 2 + m)
            ras.stamp_poly(vblk, poly, c + VD / 2 + m)
    for (G, D, lis) in extra_obst:
        for li in lis:
            ras.stamp_poly(blk[li], G, D + m)
    # board edge
    X, Y = np.meshgrid(ras.xs, ras.ys)
    E = edge_of(R, net)
    inner_t = g.outline.buffer(-(E + w / 2 + m))
    inner_v = g.outline.buffer(-(E + VD / 2 + m))
    edge_t = ~shapely.contains_xy(inner_t, X, Y)
    edge_v = ~shapely.contains_xy(inner_v, X, Y)
    free = (blk == 0) & ~edge_t[None, :, :]
    vfree = (vblk == 0) & ~edge_v & free.all(axis=0)
    # the router's lattice via maps (no-via areas, plane via forbid, thermal / mask via reservations), sampled at the
    # nearest lattice cell (these are regions, not tight clearances)
    gi = np.clip(np.rint((Y - g.y0) / g.step - 0.5).astype(np.int64), 0, R.ni - 1)
    gj = np.clip(np.rint((X - g.x0) / g.step - 0.5).astype(np.int64), 0, R.nj - 1)
    bad = R.novia[gi, gj].copy()
    vf = R.via_forbid.get(net)
    if vf is not None:
        bad |= vf[gi, gj]
    vt = R.vtherm[gi, gj]; bad |= (vt != -1) & (vt != nid)
    vm = R.vmask[gi, gj]; bad |= (vm != -1) & (vm != nid)
    vfree &= ~bad
    if determ.ON:
        determ.charge(CELL_S * NL * ras.H * ras.W)
    return ras, free.astype(np.uint8), vfree.astype(np.uint8)


# ---------------------------------------------------------------------------------------------- joining targets
def join_mask(R, ras, I, w):
    """(NL, H, W) uint8 cells where a path may end on island I, and a snap function cell -> extra end points."""
    g = R.g
    L = list(g.layers)
    M = np.zeros((ras.NL, ras.H, ras.W), np.uint8)
    tol = 0.75 * ras.h
    for p in I.pads:
        c = (p["X"], p["Y"])
        for li in p["layers"]:
            if li < ras.NL:
                ras.stamp_seg(M[li], c, c, max(tol, 0.02))
    for s in I.segs:
        if s["layer"] not in L:         # a stub on a non-routing (plane) layer is no join target
            continue
        ras.stamp_seg(M[L.index(s["layer"])], s["a"], s["b"], tol)
    for v in I.vias:
        for li in range(ras.NL):
            ras.stamp_seg(M[li], (v["x"], v["y"]), (v["x"], v["y"]), tol)
    return M


def pad_fallback_mask(R, ras, I, free):
    """cells inside an island's pads (centre not reachable): any free cell in the pad copper, shrunk."""
    M = np.zeros((ras.NL, ras.H, ras.W), np.uint8)
    for p in I.pads:
        P = p["poly"].buffer(-0.01)
        if P.is_empty:
            continue
        w_ = ras.sub(P.bounds, 0)
        if w_ is None:
            continue
        i0, i1, j0, j1 = w_
        X, Y = np.meshgrid(ras.xs[j0:j1 + 1], ras.ys[i0:i1 + 1])
        inside = shapely.contains_xy(P, X, Y)
        for li in p["layers"]:
            if li < ras.NL:
                M[li, i0:i1 + 1, j0:j1 + 1] |= inside
    return M & free


def snap(R, I, layer, pt):
    """the exact join point of a path end at pt on island I: pad centre (inside the pad), via centre, projection on
    a track centreline.  None: pt itself is the join (it is already on the copper)."""
    best = None
    P_ = Point(pt)
    g = R.g
    for p in I.pads:
        if layer in [g.layers[l] for l in p["layers"]] and p["poly"].covers(P_):
            d = math.dist(pt, (p["X"], p["Y"]))
            if best is None or d < best[0]:
                best = (d, (round(p["X"], 5), round(p["Y"], 5)))
    for v in I.vias:
        d = math.dist(pt, (v["x"], v["y"]))
        if d <= v["d"] / 2 and (best is None or d < best[0]):
            best = (d, (v["x"], v["y"]))
    for s in I.segs:
        if s["layer"] != layer:
            continue
        G = _geom(s)
        d = G.distance(P_)
        if d <= s["w"] / 2 and (best is None or d < best[0]):
            q = G.interpolate(G.project(P_)) if isinstance(G, LineString) else G
            best = (d, (round(q.x, 5), round(q.y, 5)))
    return None if best is None or best[0] < 1e-6 else best[1]


# ---------------------------------------------------------------------------------------------- one net
class Work:
    def __init__(self):
        self.exp = 0; self.cells = 0; self.searches = 0


def path_copper(R, ras, net, w, states, src_isl, tgt_isls, O):
    """A* states -> (segments, vias, reached island index).  Ends snap to the joined item (in-pad / on-track
    pieces), when that piece is exactly legal."""
    g = R.g
    L = list(g.layers)
    ND = 9
    cells = []
    for s in states.tolist():
        c = s // ND
        j = c % ras.W; c2 = c // ras.W; i = c2 % ras.H; l = c2 // ras.H
        cells.append((l, i, j))
    pts = []        # (layer, point)
    vias = []
    for k, (l, i, j) in enumerate(cells):
        p = ras.xy(i, j)
        if k and cells[k - 1][0] != l:
            vias.append(p)
        pts.append((l, p))
    # end snapping
    l_end, p_end = pts[-1]
    reached = None
    for t, I in enumerate(tgt_isls):
        if _on_island(R, I, L[l_end], p_end, ras.h):
            reached = t; break
    ends = []
    q = snap(R, tgt_isls[reached], L[l_end], p_end) if reached is not None else None
    if q is not None and O.ok(net, L[l_end], [p_end, q], w):
        pts.append((l_end, q))
    l0, p0 = pts[0]
    q0 = snap(R, src_isl, L[l0], p0)
    if q0 is not None and O.ok(net, L[l0], [q0, p0], w):
        pts.insert(0, (l0, q0))
    # runs per layer -> segments, merged collinear
    segs = []
    run = [pts[0]]
    for lp in pts[1:]:
        if lp[0] != run[-1][0]:
            segs += _runs(run, net, L, w)
            run = [lp]
        else:
            run.append(lp)
    segs += _runs(run, net, L, w)
    vv = [dict(net=net, x=x, y=y, d=R.VIA_D, drill=R.VIA_DRILL) for (x, y) in vias]
    return segs, vv, reached


def _runs(run, net, L, w):
    ps = pull.simplify([p for _, p in run])
    return [dict(net=net, layer=L[run[0][0]], w=w, a=list(a), b=list(b)) for a, b in zip(ps, ps[1:]) if a != b]


def _on_island(R, I, layer, pt, h):
    tol = 0.75 * h + 1e-6
    P_ = Point(pt)
    g = R.g
    for p in I.pads:
        if layer in [g.layers[l] for l in p["layers"]] and (math.dist(pt, (p["X"], p["Y"])) <= max(tol, 0.02) + 1e-6
                                                            or p["poly"].buffer(-0.01).covers(P_)):
            return True
    for v in I.vias:
        if math.dist(pt, (v["x"], v["y"])) <= tol:
            return True
    for s in I.segs:
        if s["layer"] == layer and _geom(s).distance(P_) <= tol:
            return True
    return False


def _grow(b, d):
    return (b[0] - d, b[1] - d, b[2] + d, b[3] + d)


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _bbox(geoms, pad=0.0):
    b = shapely.GeometryCollection(list(geoms)).bounds
    return (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)


def reachable(free, vfree, src, tgt):
    """8-connected components of the free space per layer, joined through via cells: does any source cell share a
    component with a target cell?  (Turn limits are ignored: a necessary condition.)"""
    from scipy import ndimage
    NL = free.shape[0]
    labs = []
    off = 0
    for l in range(NL):
        lab, n = ndimage.label(free[l], structure=np.ones((3, 3), int))
        lab = np.where(lab > 0, lab + off, 0)
        labs.append(lab); off += n + 1
    par = np.arange(off + 1)

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    if NL > 1 and vfree.any():
        pairs = np.unique(np.stack([labs[l][vfree > 0] for l in range(NL)], axis=1), axis=0)
        for row in pairs:
            r0 = f(row[0])
            for x in row[1:]:
                if x and r0:
                    par[f(x)] = r0
    rs = {f(x) for l in range(NL) for x in np.unique(labs[l][src[l] > 0]) if x}
    rt = {f(x) for l in range(NL) for x in np.unique(labs[l][tgt[l] > 0]) if x}
    return bool(rs & rt)


def connect(R, cur, net, w, box_hint, work, log, soft=(), cache=None, vcost=VIA_MM, hard=()):
    if getattr(R, "XENGINE", None) in ("gridless", "gridless_raster"):
        # setup exact_engine "gridless" (R7-1): tangent-graph search in the exact free space (pnr/gridless.py);
        # "gridless_raster" falls back to the raster search below when the gridless search fails although the exact
        # free space joins the islands (search limit; the raster's free space is a subset of the exact one)
        import gridless
        res = gridless.connect(R, cur, net, w, box_hint, work, log, soft=soft, cache=cache, vcost=vcost, hard=hard)
        if res is True:
            return True
        if R.XENGINE == "gridless" or res == "unreachable":
            return False
    return _connect_raster(R, cur, net, w, box_hint, work, log, soft=soft, cache=cache, vcost=vcost, hard=hard)


def _connect_raster(R, cur, net, w, box_hint, work, log, soft=(), cache=None, vcost=VIA_MM, hard=(), penfn=None):
    """reconnect net's islands in cur (net's kept copper is in cur) with exact A* paths; cur is updated in place.
    soft: [(layer name or None = every layer, a, b, D[, pen])] soft corridors (extra cost pen, default PEN, per mm
    within D of the segment a-b).  cache: dict for free-space rasters (callers whose fixed copper does not change).
    vcost: via cost (mm-equivalent; the tangle stage lowers it to try "escape, then change layer" topologies).
    hard: extra obstacles [(geometry, D, layer indices)] (free_space extra_obst; the cache is not used with them).
    penfn: optional callable(ras) -> (NL, H, W) float32 extra cost per mm per cell (I064 return-path cost; None =
    unchanged behaviour).
    Returns True when the net is one island."""
    g = R.g
    own_s = [s for s in cur["segments"] if s["net"] == net]
    own_v = [v for v in cur["vias"] if v["net"] == net]
    isl = [I for I in islands(R, net, own_s, own_v) if I.pads]
    if len(isl) <= 1:
        return True
    O = pull.Obstacles(R, dict(segments=[s for s in cur["segments"] if s["net"] != net],
                               vias=[v for v in cur["vias"] if v["net"] != net]))
    others = dict(segments=[s for s in cur["segments"] if s["net"] != net],
                  vias=[v for v in cur["vias"] if v["net"] != net])
    gb = g.outline.bounds
    geoms = [p["poly"] for I in isl for p in I.pads] + [_geom(s) for I in isl for s in I.segs] + \
        [Point(v["x"], v["y"]) for I in isl for v in I.vias]
    ib = _bbox(geoms)
    boxes = []
    if box_hint is not None:
        boxes.append(_grow(box_hint, 2.5))
        boxes.append(_grow(_union(box_hint, ib), 5.0))
    else:
        boxes.append(_grow(ib, 5.0))
    for bx in boxes:
        bx = (max(bx[0], gb[0]), max(bx[1], gb[1]), min(bx[2], gb[2]), min(bx[3], gb[3]))
        area = (bx[2] - bx[0]) * (bx[3] - bx[1])
        h = max(H_MIN, math.sqrt(area / MAX_CELLS))
        h = math.ceil(h / 0.005) * 0.005
        ck = (net, bx, h)
        if cache is not None and ck in cache and not hard:
            ras, free, vfree = cache[ck]
        else:
            ras, free, vfree = free_space(R, others, net, w, bx, h, extra_obst=hard)
            work.cells += free.size
            if cache is not None and not hard:
                cache[ck] = (ras, free, vfree)
        pen = np.zeros(free.shape, np.float32)
        if getattr(R, "KSPACE", False):
            # soft thermal spoke reservations of other nets (kicad space): a cost, not a wall
            import kspace
            nid = R.netid.get(net)
            tmp = np.zeros(free.shape[1:], np.uint8)
            sb = shapely.box(*bx)
            for (poly, tnid, ls, zclr, pk) in getattr(R, "thermals", []):
                if tnid == nid or pk in R.therm_hard or not sb.intersects(poly.buffer(max(zclr, R.clr(net)) + w / 2)):
                    continue
                tmp[:] = 0
                ras.stamp_poly(tmp, poly, max(zclr, R.clr(net)) + w / 2)
                for li in ls:
                    pen[li][tmp > 0] += kspace.THERM_PEN
        if soft:
            L = list(g.layers)
            tmp = np.zeros(free.shape[1:], np.uint8)
            for it in soft:
                ly, a, b, D = it[:4]
                pv = it[4] if len(it) > 4 else PEN
                if max(a[0], b[0]) + D < bx[0] or min(a[0], b[0]) - D > bx[2] or \
                        max(a[1], b[1]) + D < bx[1] or min(a[1], b[1]) - D > bx[3]:
                    continue
                tmp[:] = 0
                ras.stamp_seg(tmp, a, b, D)
                for li in (range(ras.NL) if ly is None else [L.index(ly)]):
                    pen[li][tmp > 0] += pv
        if penfn is not None:
            pen += penfn(ras).astype(np.float32)
        isl_work = list(isl)
        new_s, new_v = [], []
        ok = True
        while len(isl_work) > 1:
            # source: the island with most pads (ties: first), targets: all others
            si = max(range(len(isl_work)), key=lambda k: (len(isl_work[k].pads), -k))
            S = isl_work[si]
            T = [I for k, I in enumerate(isl_work) if k != si]
            src = join_mask(R, ras, S, w) & free
            if not src.any():
                src = pad_fallback_mask(R, ras, S, free)
            tgt = np.zeros_like(src)
            for I in T:
                tm = join_mask(R, ras, I, w) & free
                if not tm.any():
                    tm = pad_fallback_mask(R, ras, I, free)
                tgt |= tm
            if not src.any() or not tgt.any():
                ok = False; break
            if not reachable(free, vfree, src, tgt):
                # the free space does not join them: skip the (exhaustive, expensive) failing search
                ok = False; break
            ii, jj = np.nonzero(tgt.any(axis=0))
            tb = np.array([ii.min(), ii.max(), jj.min(), jj.max()], np.int64)
            states, nexp = _astar(free, vfree, src, tgt, tb, ras.h, BEND45, BEND90, vcost, MAXEXP, pen)
            work.exp += nexp; work.searches += 1
            if determ.ON:
                determ.charge(EXP_S * nexp)
            if len(states) == 0:
                ok = False; break
            segs, vias, reached = path_copper(R, ras, net, w, states, S, T, O)
            if reached is None:
                ok = False; break
            new_s += segs; new_v += vias
            # merge: the reached island and the path join the source island
            M = Island()
            R_ = T[reached]
            M.pads = S.pads + R_.pads; M.segs = S.segs + R_.segs + segs; M.vias = S.vias + R_.vias + vias
            isl_work = [M] + [I for I in T if I is not R_]
        if ok:
            cur["segments"] += new_s
            cur["vias"] += new_v
            return True
    return False


def strip_net(R, cur, net, mode, viol):
    """remove net's copper from cur: all of it (mode "full") or the chains at its violation points ("local").
    Returns the bounding box of the removed copper (or of the net's pads) as a routing-box hint."""
    segs = [s for s in cur["segments"] if s["net"] == net]
    vias = [v for v in cur["vias"] if v["net"] == net]
    rest_s = [s for s in cur["segments"] if s["net"] != net]
    rest_v = [v for v in cur["vias"] if v["net"] != net]
    if mode == "full":
        keep_s, keep_v = [], []
        rm = [_geom(s) for s in segs] + [Point(v["x"], v["y"]) for v in vias] + [p["poly"] for p in net_pads(R, net)]
    else:
        pts = [Point(x, y) for (na, nb, layer, x, y, gap) in viol if net in (na, nb)]
        reach = R.CLR_MAX + 0.6
        hit_s = [s for s in segs if any(_geom(s).distance(P_) <= reach for P_ in pts)]
        hit_v = [v for v in vias if any(Point(v["x"], v["y"]).distance(P_) <= reach + v["d"] / 2 for P_ in pts)]
        ids = {id(s) for s in hit_s}; idv = {id(v) for v in hit_v}
        k_s = [s for s in segs if id(s) not in ids]
        k_v = [v for v in vias if id(v) not in idv]
        keep_s, keep_v = prune(R, net, k_s, k_v)
        ks = {id(s) for s in keep_s}; kv = {id(v) for v in keep_v}
        rm = [_geom(s) for s in segs if id(s) not in ks] + [Point(v["x"], v["y"]) for v in vias if id(v) not in kv]
        rm += pts
    cur["segments"] = rest_s + keep_s
    cur["vias"] = rest_v + keep_v
    return _bbox(rm) if rm else None


# ---------------------------------------------------------------------------------------------- validation
def local_check(R, route, nets, box):
    """geomcheck violations involving nets, on the copper near box (every pad is in R anyway)."""
    bx = shapely.box(*box).buffer(R.CLR_MAX + 2.0)
    sub = dict(segments=[s for s in route["segments"] if s["net"] in nets or bx.intersects(_geom(s))],
               vias=[v for v in route["vias"] if v["net"] in nets or bx.contains(Point(v["x"], v["y"]))])
    return [v for v in geomcheck.check(R, sub) if v[0] in nets or v[1] in nets]


def changed_box(route0, route1, nets):
    gs = [_geom(s) for r in (route0, route1) for s in r["segments"] if s["net"] in nets]
    gs += [Point(v["x"], v["y"]) for r in (route0, route1) for v in r["vias"] if v["net"] in nets]
    return _bbox(gs) if gs else None


class Pour:
    """fill-model guard: predicted pour unconnected + starved thermals must not grow."""

    def __init__(self, R, su):
        self.R = R; self.su = su
        self.on = bool(set(su.get("pour_nets", {})) | set(su.get("planes", {})))
        self.model = None

    def score(self, route):
        if not self.on:
            return 0
        import fillmodel
        if self.model is None:
            self.model = fillmodel.FillModel(self.R.g.bd)
        if determ.ON:
            determ.charge(determ.FILL_S)
        fr = fillmodel.predict_route(self.R.g.bd, route, self.su, res=0.05, model=self.model)
        zn = set(self.su.get("pour_nets", {})) | set(self.su.get("planes", {}))
        return sum(r.unconnected for n, r in fr.nets.items() if n in zn) + len(fr.starved)

    def reconnect(self, new, p0):
        """I143 combined move: a repair whose copper strands a pour group (score above p0) gets one pourfix pass
        (own-net joins and stitch vias, nothing else moves) on that copper; the pair is one move, kept when the score
        is back at p0 or lower.  Setup "island_combined" (default on), at most "island_combined_max" (default 4)
        tries per stage, pourfix budget "island_combined_min" (default 3 virtual min).  Returns (route, score) or
        (None, score)."""
        if not self.on or not self.su.get("island_combined", True):
            return None, None
        left = getattr(self, "_left", int(self.su.get("island_combined_max", 4)))
        if left <= 0:
            return None, None
        self._left = left - 1
        import pourfix
        r2, _ = pourfix.run(self.R, new, self.su, log=lambda s_: None,
                            budget_min=float(self.su.get("island_combined_min", 3.0)))
        p2 = self.score(r2)
        return (r2, p2) if p2 <= p0 else (None, p2)


# ---------------------------------------------------------------------------------------------- driver
def attempt(R, route, plan, viol, work, log):
    """plan = [(net, mode)]: strip every net first, then route them in order.  With several nets, each net is first
    routed alone in the stripped copper (its "ideal" corridor); a net then avoids, softly, the corridors of the nets
    still to come.  Returns the new route or None."""
    cur = dict(segments=list(route["segments"]), vias=list(route["vias"]))
    hints = {}
    widths = {n: net_width(R, route, n) for n, _ in plan}
    for net, mode in plan:
        hints[net] = strip_net(R, cur, net, mode, viol)
    corr = {}
    if len(plan) > 1:
        for net, mode in plan[1:]:
            tmp = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
            n0s, n0v = len(tmp["segments"]), len(tmp["vias"])
            if connect(R, tmp, net, widths[net], hints[net], work, log):
                cl = max(R.clr(net), R.CLR) + widths[net] / 2 + max(widths.values()) / 2
                corr[net] = [(s["layer"], s["a"], s["b"], cl) for s in tmp["segments"][n0s:]] + \
                   [(None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + cl) for v in tmp["vias"][n0v:]]
    for k, (net, mode) in enumerate(plan):
        soft = [c for n2, _ in plan[k + 1:] for c in corr.get(n2, [])]
        if not connect(R, cur, net, widths[net], hints[net], work, log, soft=soft):
            return None
    return cur


NEG_ITERS = 8           # negotiation rounds of a cluster repair
NEG_PRES0 = 1.0         # present-congestion cost per mm in another cluster net's corridor, round 0 ...
NEG_PRES_MUL = 1.8      # ... multiplied each round
NEG_HIST = 1.5          # history cost per mm added at each conflict point per round


def negotiate(R, route, nets, mode, viol, work, log):
    """PathFinder on exact free space for a cluster of nets: every net is stripped (mode), then each round every
    net is rerouted with the fixed copper hard and the other cluster nets' current copper soft (present cost growing
    each round, history cost at the conflict points).  Ends when the cluster nets keep clearance from each other.
    Returns the new route or None."""
    cur0 = dict(segments=list(route["segments"]), vias=list(route["vias"]))
    widths = {n: net_width(R, route, n) for n in nets}
    hints = {n: strip_net(R, cur0, n, mode, viol) for n in nets}
    wmax = max(widths.values())
    caches = {n: {} for n in nets}
    paths = {}
    hist = []
    pres = NEG_PRES0
    for it in range(NEG_ITERS):
        for n in nets:
            soft = list(hist)
            for m in nets:
                if m == n or m not in paths:
                    continue
                cl = max(R.clr(n), R.clr(m)) + widths[n] / 2 + widths[m] / 2
                soft += [(s["layer"], s["a"], s["b"], cl, pres) for s in paths[m][0]]
                soft += [(None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + cl - widths[m] / 2, pres)
                         for v in paths[m][1]]
            tmp = dict(segments=[s for s in cur0["segments"]], vias=list(cur0["vias"]))
            n0s, n0v = len(tmp["segments"]), len(tmp["vias"])
            if not connect(R, tmp, n, widths[n], hints[n], work, log, soft=soft, cache=caches[n]):
                return None
            paths[n] = (tmp["segments"][n0s:], tmp["vias"][n0v:])
        new = dict(segments=cur0["segments"] + [s for n in nets for s in paths[n][0]],
                   vias=cur0["vias"] + [v for n in nets for v in paths[n][1]])
        box = changed_box(route, new, set(nets))
        bad = [v for v in local_check(R, new, set(nets), box) if v[0] in nets and v[1] in nets]
        VERB and log("    negotiate %s round %d: %d cluster conflicts" % ("+".join(nets), it, len(bad)))
        if not bad:
            return new
        for (na, nb, layer, x, y, gap) in bad:
            hist.append((layer, (x, y), (x, y), wmax + R.CLR_MAX, NEG_HIST * (it + 1)))
        pres *= NEG_PRES_MUL
    return None


def run(R, route, su, log=print, budget_min=None):
    """the exact fix stage: returns (new route, info dict).  route is not modified."""
    t_wall = time.time()
    v0 = determ.now()
    budget = 60.0 * float(budget_min if budget_min is not None else su.get("exact_fix_min", 15.0))
    is_sig = signal_nets(R)
    route = dict(segments=[dict(s) for s in route["segments"]], vias=[dict(v) for v in route["vias"]])
    viol = geomcheck.check(R, route)
    n0 = len(viol)
    pour = Pour(R, su)
    p0 = pour.score(route)
    work = Work()
    fixed = []
    tried = set()
    log("exact fix: %d exact violations, pour score %d" % (n0, p0))
    for ps in range(3):
        progress = False
        cnt = collections.Counter()
        for (na, nb, *_r) in viol:
            for n in (na, nb):
                if is_sig(n):
                    cnt[n] += 1
        order = sorted(cnt, key=lambda n: (-cnt[n], n))
        for net in order:
            if determ.now() - v0 > budget:
                log("exact fix: budget used")
                break
            vn = [v for v in viol if net in (v[0], v[1])]
            if not vn:
                continue
            # (only a set key: sorted by repr so a pad without net (None) sorts with names)
            key = (net, tuple(sorted(((v[0], v[1], round(v[3], 2), round(v[4], 2)) for v in vn), key=repr)))
            if key in tried:
                continue
            tried.add(key)
            partners = sorted({(v[1] if v[0] == net else v[0]) for v in vn} - {net, None})
            partners = [p for p in partners if is_sig(p)]
            plans = [[(net, "local")], [(net, "full")]]
            for p in partners:
                plans += [[(net, "local"), (p, "local")], [(p, "local"), (net, "local")],
                          [(net, "full"), (p, "full")], [(p, "full"), (net, "full")]]
            for p in partners:
                plans += [("neg", "local", [net, p]), ("neg", "full", [net, p])]
            if 2 <= len(partners) <= 3:
                # the whole cluster (net + its signal partners), negotiated
                plans += [("neg", "local", [net] + partners), ("neg", "full", [net] + partners)]
            # a full rip of a many-pad net (board-wide power / enable nets) is slow and practically never routes
            big = {n for n in [net] + partners if len(net_pads(R, n)) > FULL_MAX_PADS}
            plans = [p for p in plans if not (p[0] == "neg" and p[1] == "full" and big & set(p[2])) and
                     not (p[0] != "neg" and any(m == "full" and n in big for n, m in p))]
            for plan in plans:
                if determ.now() - v0 > budget:
                    break
                VERB and log("    [%.0fs, %d exp] %s" % (time.time() - t_wall, work.exp, str(plan)[:120]))
                if plan[0] == "neg":
                    nets = sorted(plan[2])
                    tag = "negotiate(%s)/%s" % ("+".join(plan[2]), plan[1])
                    new = negotiate(R, route, plan[2], plan[1], viol, work, log)
                else:
                    nets = sorted({n for n, _ in plan})
                    tag = " + ".join("%s/%s" % pm for pm in plan)
                    new = attempt(R, route, plan, viol, work, log)
                if new is None:
                    VERB and log("    %s: no route" % tag)
                    continue
                box = changed_box(route, new, set(nets))
                vnew = local_check(R, new, set(nets), box)
                if vnew:
                    VERB and log("    %s: %d violations left, e.g. %s" % (tag, len(vnew), vnew[:3]))
                    continue
                isl_ok = True
                for n in nets:
                    b0 = pull.net_islands(R, n, [s for s in route["segments"] if s["net"] == n],
                                          [v for v in route["vias"] if v["net"] == n])
                    b1 = pull.net_islands(R, n, [s for s in new["segments"] if s["net"] == n],
                                          [v for v in new["vias"] if v["net"] == n])
                    if b1 > max(b0, 1):
                        isl_ok = False
                if not isl_ok:
                    VERB and log("    %s: islands" % tag)
                    continue
                p1 = pour.score(new)
                if p1 > p0:
                    r2, p2 = pour.reconnect(new, p0)
                    if r2 is None:
                        log("  exact fix %s: clean but pour score %d > %d, rejected%s" % (
                            tag, p1, p0, "" if p2 is None else " (pour fix after it: %d)" % p2))
                        continue
                    log("  exact fix %s: pour score %d > %d, reconnected by pour fix in the same move: %d" % (
                        tag, p1, p0, p2))
                    new, p1 = r2, p2
                vall = geomcheck.check(R, new)
                if len(vall) >= len(viol):
                    continue
                L0 = sum(math.dist(s["a"], s["b"]) for s in route["segments"] if s["net"] in nets)
                L1 = sum(math.dist(s["a"], s["b"]) for s in new["segments"] if s["net"] in nets)
                log("  exact fix %s: violations %d -> %d, length %.1f -> %.1f mm, vias %d -> %d" % (
                    tag, len(viol), len(vall), L0, L1,
                    sum(1 for v in route["vias"] if v["net"] in nets), sum(1 for v in new["vias"] if v["net"] in nets)))
                route, viol, p0 = new, vall, p1
                fixed.append(dict(plan=tag, L0=round(L0, 2), L1=round(L1, 2)))
                progress = True
                break
        if not progress or not viol:
            break
    tinfo = None
    if viol and (su.get("exact_fix") == "tangle" or su.get("tangle_fix")):
        # persistent tangles: topology enumeration with outside nets ripped too (pnr/tangle.py, own budget)
        import tangle
        route, viol, p0, tinfo = tangle.run(R, route, su, viol, pour, p0, log=log)
    info = dict(viol_before=n0, viol_after=len(viol), fixed=fixed, searches=work.searches, expansions=work.exp,
                raster_cells=work.cells, t_wall=round(time.time() - t_wall, 1), pour_score=p0,
                virtual_s=round(determ.now() - v0, 1) if determ.ON else None)
    if tinfo is not None:
        info["tangle"] = tinfo
    log("exact fix: %d -> %d exact violations, %d repairs, %d searches, %d expansions, %.0fs" % (
        n0, len(viol), len(fixed), work.searches, work.exp, time.time() - t_wall))
    return route, info


def main():
    import argparse
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from router import Router
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("route"); ap.add_argument("setup"); ap.add_argument("out")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--budget-min", type=float, default=None)
    ap.add_argument("--tangle", action="store_true", help="also run the tangle stage (setup tangle_fix)")
    ap.add_argument("--tangle-min", type=float, default=None)
    a = ap.parse_args()
    if a.deterministic:
        determ.enable()
    bd = json.load(open(_paths().extract_json(a.board)))
    su = json.load(open(a.setup))
    if a.tangle:
        su["tangle_fix"] = True
    if a.tangle_min is not None:
        su["tangle_min"] = a.tangle_min
    R = Router(bd, su, log=lambda s: None, seed=0)
    rt = json.load(open(a.route))
    new, info = run(R, rt, su, log=print, budget_min=a.budget_min)
    json.dump(new, open(a.out, "w"))
    json.dump(info, open(a.out + ".info.json", "w"), indent=1)


def _paths():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths
    return paths


if __name__ == "__main__":
    main()
