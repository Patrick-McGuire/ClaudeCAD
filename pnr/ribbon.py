"""ribbon.py - post-legal differential-pair ribbons (research notes Q3, not
included).

Runs on the final exported copper (route.json), after the cleanup stage, with every other net frozen (flow.py, setup
"pair_ribbon": true).  For each differential pair, the pair with the most uncoupled length first:

  1. Pairs: two signal nets whose names differ in one character (the metric's pairs, compute.classify, plus KiCad's
     +/- and P/N endings), same pad count, every pad of one net matched to a pad of the other within MATCH_MAX mm on a
     common layer (a "couple"); the couples are visited as a chain (least total length).
  2. Both nets are ripped.  Between consecutive couples, the pair's CENTRELINE is searched with an octilinear exact A*
     (_ribbon_astar) on the free space of the ribbon envelope: every other net's copper (and both nets' pads)
     inflated by the pair clearance + the envelope half width (the two tracks at the gap, mitred 45 degree corners
     included).  Only 45 degree bends.  Layer changes are pair vias: two vias side by side across the run
     (o = half the via-to-via rule from the centreline), the run straight through, the same side order after it;
     the A* takes one only where both via sites are exactly legal for both nets.  The ribbon starts and ends near the
     couple midpoints (start / end cost = distance from the midpoint).
  3. The centreline is split into the two tracks (shapely offset, mitre joins) at +-cc/2, cc = gap + w; at a pair via
     each track tapers out at 45 degrees to its via.  Each half keeps its own width (no necking).
  4. Fan-outs: each half's pads are joined to its ribbon ends by exactroute's exact A* (local box per couple, the
     partner's copper fixed); the ribbon ends are the only join targets on the ribbon (no stubs).  Both halves' side
     choices and both fan-out orders are tried.
  5. Acceptance (keep-best per pair): the trimmed result (cleanup.trim_net / fold_net) must be exactly legal
     (geomcheck: no violation on the pair, no more violations in total), both nets one island, the fill model no
     worse (no zone net with more unconnected items, no new starved pad), the coupled length (the metric's rule)
     up by GAIN_MIN mm or more, the pair's vias (+1 / +2 for VIA_TRADE mm of gain) and acute corners not more than
     before, and its length at most LEN_MAX x the old.  Otherwise the old copper stays.  A fill / geomcheck failure
     blocks the pair-via sites near it and the search runs again (ROUNDS).
  Swap vias (both vias on one side, along the run) let the halves change sides where the couples' P / N order needs
  it; the A* tracks the side parity.
  Shape (2026-11-23, research notes): the centreline's sub-cell steps are slid out before the
  split (straighten); after the fan-outs, _smooth folds the fan-outs' raster snap steps into their neighbours
  (_collapse_micro), chamfers 90 degree turns at 45 degrees (_chamfer90) and pulls the pair tight (pull.pull on the
  two nets); a ribbon may add jogs / 90 degree / odd corners only 1 per SHAPE_DEF_MM mm of coupling gained, and bends
  only SHAPE_BEND_ABS + SHAPE_BEND_PER_MM / mm.

The gap: the net class's diff-pair gap when the class is an explicit (non-Default) board rule, else HUMAN_GAP_MM, the
dominant human edge gap measured on the benchmark boards (median of 36 name-pairs on 25 boards, 0.2 mm; the
leave-one-out median is 0.2 mm on every board, so no board's own copper is used); never below the pair clearance.
Setup "pair_gap" overrides it.

Setup keys: "pair_ribbon": true; "pair_ribbon_min" (work budget, default 10 min, determ clock in deterministic mode);
"pair_gap" (mm); "pair_ribbon_nets": [net names] restricts the pairs.
CLI (offline): python pnr/ribbon.py <board> <route.json> <setup.json> <out_route.json> [--extract bd.json]
"""
import math, collections, copy, itertools, json, os, sys, time
import heapq
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from numba import njit

import determ
import geomcheck
import pull
import exactroute as ER

HUMAN_GAP_MM = 0.2      # dominant human P/N edge gap (benchmark census, research notes)
GAP_EPS = 0.013         # margin on the gap: > the fan-out raster margin (0.72 h + 0.002 at h = FAN_H), so a
                        # half's own ribbon end is a free cell for its fan-out next to the partner
FAN_H = 0.01            # raster step floor of the fan-out search
MATCH_MAX = 5.0         # mm: a pad and its partner pad (a couple; test board C USB4 connector pins are 4.2 mm apart)
TERM_R = 2.5            # mm: ribbon ends lie within this of the couple midpoint
MAX_CELLS = 250000      # raster cells per layer of the centreline search
H_MIN = 0.02            # raster step floor
BEND45 = 1.0            # mm-equivalent cost of a 45 degree bend of the centreline (0.4 gave staircases)
VIA_PAIR = 6.0          # mm-equivalent cost of a pair via (two vias)
MAXEXP = 8000000
LEN_MAX = 1.3           # new pair length <= LEN_MAX x old (+ LEN_ABS)
LEN_ABS = 2.0
GAIN_MIN = 1.0          # mm of coupled length a ribbon must add
VERB = bool(os.environ.get("PNR_RIBBON_VERBOSE"))
MITRE = 1.0 / math.cos(math.radians(22.5))
FAN_VIA = 8.0           # mm-equivalent via cost of a fan-out (pad to ribbon end)
TERM_R2 = 4.0           # mm: ... on a second try (pads in a crowded corner)
TERM_RUN_MIN = 1.0      # mm: an end run shorter than this is dropped (its via is the ribbon end)
ROUNDS = 3              # candidate rounds per pair (each blocks the vias near the last failures)
CAND_MAX = 4            # candidates validated per round
ZONE_PAD_R = 0.3        # mm beyond clearance around a pour pad where a fan-out pays ZONE_PAD_PEN per mm
ZONE_PAD_PEN = 3.0
LEG_MIN = 4.0           # mm: couples closer than this are joined by fan-outs only
VIA_TRADE = (10.0, 30.0)  # mm of coupled gain that buy one extra via each (pair vias are symmetric)
OFF_LAYER = 6.0         # mm-equivalent cost of a ribbon end on a layer its couple's pads are not on
CPEN_FN = None          # I064 (pnr/rpgroup.py): callable(ras) -> (NL, H, W) cost per mm on the centreline; None = off
XPEN = 8.0              # mm-equivalent cost when the halves arrive on the wrong sides (the fan-out must cross)
SHAPE_DEF_MM = 15.0     # mm of coupled gain that buy one extra jog / 90 degree / odd-angle corner on the pair
SHAPE_BEND_ABS = 8      # extra bends a ribbon may add: SHAPE_BEND_ABS + SHAPE_BEND_PER_MM x gain
SHAPE_BEND_PER_MM = 0.6
SMOOTH_CPL = 0.3        # mm of coupled length the smoothing of the pair may cost ...
SMOOTH_CPL_REL = 0.04   # ... or this share of it, whichever is larger
MICRO = 0.05            # mm: a fan-out piece shorter than this is a raster snap step (_collapse_micro)
MICRO_TILT = 0.45       # degrees a neighbour may tilt when a micro piece is folded into it (metric: 0.5 octilinear)

# I144 pair corridors (setup "pair_corridor", default off (WIP); research notes):
# a pair with no ribbon on the frozen copper is searched again with the other signal nets' copper soft (RIP_PEN per mm
# of centreline over it); the conflicting pieces of those nets ("victims") are cut and re-joined around the ribbon.
RIP_PEN = 2.0           # mm-equivalent cost per mm of centreline over another signal net's copper
RIP_MAX = 20            # victim nets per candidate
RIP_LEN_ABS = 3.0       # mm: victims may grow by RIP_LEN_ABS + RIP_LEN_PER_MM x coupled gain in total ...
RIP_LEN_PER_MM = 0.5
RIP_VIA_ABS = 2         # ... and add RIP_VIA_ABS + 1 per RIP_VIA_MM of gain vias
RIP_VIA_MM = 20.0
RIP_MARGINS = (1.0, 3.0, 8.0)   # mm around a victim's cut pieces where it is re-joined

DI = np.array([0, 1, 1, 1, 0, -1, -1, -1], np.int64)
DJ = np.array([1, 1, 0, -1, -1, -1, 0, 1], np.int64)


# ---------------------------------------------------------------------------------------------- centreline A*
@njit(cache=True)
def _ribbon_astar(env, pvia, vside, scost, tcost, tb, h, b45, vcost, kk, ks, sA, eA, Ms, Me, x0, y0, xpen, maxexp, cpen):
    """octilinear A* of the ribbon centreline over states (layer, i, j, incoming direction 0..7 / 8 = start, side
    parity p: 1 = net A on the left of the run).  env (NL, H, W): centreline allowed; pvia (4, H, W): a pair via
    (sites across direction class d % 4) allowed; vside (4, 2, H, W): a single via site on the left (0) / right (1)
    of direction class d % 4 allowed; scost / tcost (NL, H, W): start / end cost (>= 1e29: not a start / end).
    Only 45 degree turns.  Layer changes are macro moves along a straight run:
      pair via (move 1): kk[d] cells, the two vias across the run, kk[d] cells on the new layer (sides kept);
      swap via (move 2 / 3: both vias on the left / right): kk[d] cells, via 1, ks[d] cells, via 2, kk[d] cells; the
          halves change sides (p flips).
    sA / eA: (A pad - B pad) at the start / end couple, Ms / Me their midpoints: the parity p is set by the first
    move (sides seen along start couple -> start cell) and must match the end couple's (seen along end cell -> end
    couple), else + xpen (the fan-out has to cross).  x0 / y0: raster origin.  cpen (NL, H, W): extra cost per mm of
    a plain step into a cell (zeros = the original search; I064 return-path cost).  Returns (state indices, move types,
    expansions)."""
    NL, H, W = env.shape
    ND = 9
    NS = NL * H * W * ND
    N = NS * 2
    dist = np.full(N, np.float32(1e30), np.float32)
    prev = np.full(N, -1, np.int32)
    mv = np.zeros(N, np.uint8)
    done = np.zeros(N, np.uint8)
    di = np.array([0, 1, 1, 1, 0, -1, -1, -1])
    dj = np.array([1, 1, 0, -1, -1, -1, 0, 1])
    stp = np.array([1.0, 1.4142135, 1.0, 1.4142135, 1.0, 1.4142135, 1.0, 1.4142135]) * h
    heap = [(np.float32(0.0), np.int64(0))]
    heap.pop()
    for l in range(NL):
        for i in range(H):
            for j in range(W):
                if scost[l, i, j] < 1e29 and env[l, i, j]:
                    s = ((l * H + i) * W + j) * ND + 8
                    dist[s] = scost[l, i, j]
                    heapq.heappush(heap, (np.float32(scost[l, i, j]), np.int64(s)))
    ea_n = math.sqrt(eA[0] * eA[0] + eA[1] * eA[1])
    nexp = 0
    best = 1e30
    goal = -1
    while len(heap) > 0 and nexp < maxexp:
        f, s = heapq.heappop(heap)
        if f >= best:
            break
        if done[s]:
            continue
        done[s] = 1
        nexp += 1
        p = s // NS
        r = s % NS
        d = r % ND
        c = r // ND
        j = c % W
        c2 = c // W
        i = c2 % H
        l = c2 // H
        g0 = dist[s]
        if tcost[l, i, j] < 1e29 and d != 8:
            ux = Me[0] - (x0 + j * h)
            uy = Me[1] - (y0 + i * h)
            un = math.sqrt(ux * ux + uy * uy)
            if un < 0.3:
                ux = dj[d] / math.sqrt(dj[d] * dj[d] + di[d] * di[d])
                uy = di[d] / math.sqrt(dj[d] * dj[d] + di[d] * di[d])
                un = 1.0
            cr = ux * eA[1] - uy * eA[0]
            e = tcost[l, i, j]
            if abs(cr) > 0.2 * ea_n * un:
                pe = 1 if cr > 0 else 0
                if pe != p:
                    e += xpen
            if g0 + e < best:
                best = g0 + e
                goal = s
        for d2 in range(8):
            ext = 0.0
            p2 = p
            if d != 8:
                t = abs(d2 - d)
                if t > 4:
                    t = 8 - t
                if t >= 2:
                    continue
                if t == 1:
                    ext = b45
            else:
                ux = (x0 + j * h) - Ms[0]
                uy = (y0 + i * h) - Ms[1]
                if ux * ux + uy * uy < 0.09:
                    ux = dj[d2] / math.sqrt(dj[d2] * dj[d2] + di[d2] * di[d2])
                    uy = di[d2] / math.sqrt(dj[d2] * dj[d2] + di[d2] * di[d2])
                p2 = 1 if ux * sA[1] - uy * sA[0] > 0 else 0
            i2 = i + di[d2]
            j2 = j + dj[d2]
            if i2 < 0 or j2 < 0 or i2 >= H or j2 >= W or not env[l, i2, j2]:
                continue
            s2 = p2 * NS + ((l * H + i2) * W + j2) * ND + d2
            g2 = g0 + stp[d2] * (1.0 + cpen[l, i2, j2]) + ext
            if g2 < dist[s2] and not done[s2]:
                dist[s2] = g2
                prev[s2] = s
                mv[s2] = 0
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
        if d == 8 or NL < 2:
            continue
        k = kk[d]
        for kind in range(3):
            # kind 0: pair via; 1 / 2: swap vias on the left / right
            tot = 2 * k if kind == 0 else 2 * k + ks[d]
            v2m = k if kind == 0 else k + ks[d]          # last cell on the old layer
            ok = True
            for m in range(1, v2m + 1):
                i2 = i + m * di[d]
                j2 = j + m * dj[d]
                if i2 < 0 or j2 < 0 or i2 >= H or j2 >= W or not env[l, i2, j2]:
                    ok = False
                    break
            if not ok:
                continue
            xi = i + k * di[d]
            xj = j + k * dj[d]
            if kind == 0:
                if not pvia[d % 4, xi, xj]:
                    continue
            else:
                # left / right of the travel direction: d < 4 and d >= 4 share the axis but not the side
                sd = kind - 1
                if d >= 4:
                    sd = 1 - sd
                if not vside[d % 4, sd, xi, xj]:
                    continue
                yi = i + v2m * di[d]
                yj = j + v2m * dj[d]
                if not vside[d % 4, sd, yi, yj]:
                    continue
            for l2 in range(NL):
                if l2 == l:
                    continue
                ok2 = True
                for m in range(k, tot + 1):
                    i2 = i + m * di[d]
                    j2 = j + m * dj[d]
                    if i2 < 0 or j2 < 0 or i2 >= H or j2 >= W or not env[l2, i2, j2]:
                        ok2 = False
                        break
                if not ok2:
                    continue
                i2 = i + tot * di[d]
                j2 = j + tot * dj[d]
                p2 = p if kind == 0 else 1 - p
                s2 = p2 * NS + ((l2 * H + i2) * W + j2) * ND + d
                g2 = g0 + tot * stp[d] + vcost * (1.0 if kind == 0 else 1.1)
                if g2 < dist[s2] and not done[s2]:
                    dist[s2] = g2
                    prev[s2] = s
                    mv[s2] = kind + 1
                    heapq.heappush(heap, (np.float32(g2), np.int64(s2)))
    if goal < 0:
        return np.zeros(0, np.int64), np.zeros(0, np.uint8), nexp
    out = []
    s = goal
    while s >= 0:
        out.append(s)
        s = prev[s]
    res = np.zeros(len(out), np.int64)
    mvs = np.zeros(len(out), np.uint8)
    for k in range(len(out)):
        res[k] = out[len(out) - 1 - k]
        mvs[k] = mv[res[k]]
    return res, mvs, nexp


# ---------------------------------------------------------------------------------------------- pairs
def _compute():
    try:
        import compute
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import compute
    return compute


def zone_nets(su):
    return set(su.get("pour_nets", {}) or {}) | set(su.get("planes", {}) or {})


def find_pairs(R, su, log=print):
    """[dict(A, B, couples [(padA, padB)], ...)] in name order."""
    bd = R.g.bd
    _, part = _compute().classify(bd)
    nets = {p["net"] for p in R.g.pads if p["net"]}
    cand = {tuple(sorted((a, b))) for a, b in part.items()}
    for n in nets:
        for x, y in (("+", "-"), ("P", "N")):
            if len(n) > 1 and n.endswith(x) and n[:-1] + y in nets:
                cand.add(tuple(sorted((n, n[:-1] + y))))
        if n.endswith("DP") and n[:-1] + "N" in nets:
            cand.add(tuple(sorted((n, n[:-1] + "N"))))
    zn = zone_nets(su)
    want = su.get("pair_ribbon_nets")
    out = []
    for A, B in sorted(cand):
        if len(A) != len(B) or sum(1 for x, y in zip(A, B) if x != y) != 1:
            continue
        if A in zn or B in zn or (want and A not in want and B not in want):
            continue
        pa, pb = ER.net_pads(R, A), ER.net_pads(R, B)
        if len(pa) != len(pb) or len(pa) < 2:
            continue
        cc = sorted((math.hypot(a["X"] - b["X"], a["Y"] - b["Y"]), ia, ib) for ia, a in enumerate(pa)
                    for ib, b in enumerate(pb) if set(a["layers"]) & set(b["layers"]))
        ua, ub, couples = set(), set(), []
        for d, ia, ib in cc:
            if ia in ua or ib in ub or d > MATCH_MAX:
                continue
            ua.add(ia); ub.add(ib); couples.append((pa[ia], pb[ib]))
        if len(couples) != len(pa):
            log("  ribbon %s / %s: pads do not form couples within %.1f mm" % (A, B, MATCH_MAX))
            continue
        mid = [((a["X"] + b["X"]) / 2, (a["Y"] + b["Y"]) / 2) for a, b in couples]
        idx = list(range(len(couples)))
        perms = itertools.permutations(idx) if len(idx) <= 6 else [tuple(idx)]
        best = min(perms, key=lambda o: (sum(math.dist(mid[o[k]], mid[o[k + 1]]) for k in range(len(o) - 1)), o))
        if best[0] > best[-1]:
            best = tuple(reversed(best))
        out.append(dict(A=A, B=B, couples=[couples[k] for k in best]))
    return out


def pair_gap(R, A, B, su):
    """(gap, source): setup pair_gap, else an explicit net-class diff-pair gap, else the human prior; >= clearance."""
    clr = max(R.clr(A), R.clr(B))
    if su.get("pair_gap"):
        return max(float(su["pair_gap"]), clr), "setup"
    bd = R.g.bd
    nc = bd["rules"]["netclasses"]
    for n in (A, B):
        cls = (bd["nets"].get(n, {}).get("cls") or "Default").split(",")[0]
        if cls != "Default" and cls in nc and (nc[cls].get("dp_gap") or 0) > 0:
            return max(float(nc[cls]["dp_gap"]), clr), "rule"
    return max(HUMAN_GAP_MM, clr), "prior"


# ---------------------------------------------------------------------------------------------- metrics (as compute M4)
def coupled_mm(R, route, A, B):
    """the metric's coupled length (compute.py M4): A's track length whose centre lies within wA/2 + wB/2 + gap + 0.25
    of B's same-layer copper (gap: the Default class diff-pair gap, else the clearance)."""
    nc = R.g.bd.get("rules", {}).get("netclasses", {}).get("Default", {})
    gap_c = nc.get("dp_gap") or R.su.get("clearance") or R.CLR
    n, o = sorted((A, B))
    cl = 0.0
    for lay in R.g.layers:
        A_ = [t for t in route["segments"] if t["net"] == n and t["layer"] == lay]
        B_ = [t for t in route["segments"] if t["net"] == o and t["layer"] == lay]
        if not A_ or not B_:
            continue
        wB = max(t["w"] for t in B_)
        Bg = shapely.union_all([LineString([t["a"], t["b"]]) for t in B_ if t["a"] != t["b"]] or [Point(B_[0]["a"])])
        for t in A_:
            lim = t["w"] / 2 + wB / 2 + gap_c + 0.25
            L = math.dist(t["a"], t["b"]); m = max(2, int(L / 0.1))
            xs = t["a"][0] + (t["b"][0] - t["a"][0]) * (np.arange(m) + .5) / m
            ys = t["a"][1] + (t["b"][1] - t["a"][1]) * (np.arange(m) + .5) / m
            d = shapely.distance(shapely.points(xs, ys), Bg)
            cl += float((d <= lim).sum()) * L / m
    return cl


def _items(route, nets):
    return ([s for s in route["segments"] if s["net"] in nets], [v for v in route["vias"] if v["net"] in nets])


def _length(segs):
    return sum(math.dist(s["a"], s["b"]) for s in segs)


# ---------------------------------------------------------------------------------------------- one leg
def _raster_h(box):
    area = (box[2] - box[0]) * (box[3] - box[1])
    h = max(H_MIN, math.sqrt(area / MAX_CELLS))
    return math.ceil(h / 0.005) * 0.005


def _clip(R, b):
    gb = R.g.outline.bounds
    return (max(b[0], gb[0]), max(b[1], gb[1]), min(b[2], gb[2]), min(b[3], gb[3]))


def _shift(M, di, dj):
    """out[i, j] = M[i + di, j + dj] (0 outside)."""
    H, W = M.shape
    out = np.zeros_like(M)
    i0, i1 = max(0, -di), min(H, H - di)
    j0, j1 = max(0, -dj), min(W, W - dj)
    if i0 < i1 and j0 < j1:
        out[i0:i1, j0:j1] = M[i0 + di:i1 + di, j0 + dj:j1 + dj]
    return out


class Geo:
    """the pair's geometry numbers."""

    def __init__(self, R, A, B, wA, wB, gap):
        self.wA, self.wB, self.gap = wA, wB, gap
        self.cc = gap + GAP_EPS + (wA + wB) / 2            # centre to centre
        self.c = self.cc / 2                                # each track from the centreline
        self.clr = max(R.clr(A), R.clr(B))
        wm = max(wA, wB)
        self.half = self.c * MITRE + wm / 2                 # envelope half width (mitred outer corner included)
        vv = max(R.VIA_D + self.clr, R.VIA_DRILL + R.H2H, R.VIA_DRILL / 2 + R.HOLE_CLR + R.VIA_D / 2) + 0.01
        # via to the partner's straight track: o + c - VD/2 - w/2 >= clr
        vt = self.clr + R.VIA_D / 2 + wm / 2 - self.c + 0.005
        self.o = max(vv / 2, vt, self.c)                    # via site from the centreline
        self.t = self.o - self.c                            # 45 degree taper length (along the run)
        # swap vias (both on one side, s apart along the run): each half's 45 degree crossing keeps clearance from
        # the other half's via
        rq = R.VIA_D / 2 + wm / 2 + self.clr + 0.005
        self.s = max(math.sqrt(2) * rq, self.o + self.c, vv)


def search_leg(R, base, A, B, ca, cb, G, margin, work, log, block=(), term_r=TERM_R, soft_base=None):
    """centreline of the ribbon from couple ca to couple cb in base (A / B copper removed):
    (ras, cells [(layer, i, j, d)], move types, kk, ks, start parity) or None.
    block: [(x, y)] via centres not to use (an earlier exact failure).
    soft_base (I144): the full copper; cells free in base but not in soft_base cost RIP_PEN per mm (victim copper)."""
    g = R.g
    L = list(g.layers)
    NL = len(L)
    pads = [p for p in ca + cb]
    geoms = [p["poly"] for p in pads]
    b = shapely.GeometryCollection(geoms).bounds
    box = _clip(R, (b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin))
    h = _raster_h(box)
    netc = A if R.clr(A) >= R.clr(B) else B
    extra = []
    for p in ER.net_pads(R, A) + ER.net_pads(R, B):
        extra.append((p["poly"], G.clr + geomcheck.PAD_ARC_ERR + G.half, [l for l in p["layers"] if l < NL]))
    ras, env, _ = ER.free_space(R, base, netc, 2 * G.half, box, h, extra_obst=extra)
    _, fa, vfa = ER.free_space(R, base, A, G.wA, box, h)
    _, fb, vfb = ER.free_space(R, base, B, G.wB, box, h)
    work.cells += 3 * env.size
    vb = (vfa & vfb).astype(np.uint8)
    for (x, y) in block:
        w_ = ras.sub((x, y, x, y), 0.4)
        if w_ is not None:
            i0, i1, j0, j1 = w_
            vb[i0:i1 + 1, j0:j1 + 1] = 0
    vside = np.zeros((4, 2, ras.H, ras.W), np.uint8)
    pvia = np.zeros((4, ras.H, ras.W), np.uint8)
    kk = np.zeros(8, np.int64)
    ks = np.zeros(8, np.int64)
    for d in range(8):
        u = np.array([DJ[d], DI[d]], float)            # (x, y) step
        step = h * math.hypot(*u)
        u /= np.linalg.norm(u)
        kk[d] = max(2, int(math.ceil((G.t + 0.01) / step)))
        ks[d] = max(1, int(math.ceil(G.s / step)))
        if d < 4:
            n = np.array([-u[1], u[0]])
            oj, oi = int(round(G.o * n[0] / h)), int(round(G.o * n[1] / h))
            vside[d, 0] = _shift(vb, oi, oj)
            vside[d, 1] = _shift(vb, -oi, -oj)
            pvia[d] = vside[d, 0] & vside[d, 1]
    scost = np.full((NL, ras.H, ras.W), np.float32(1e30), np.float32)
    tcost = np.full((NL, ras.H, ras.W), np.float32(1e30), np.float32)
    X, Y = np.meshgrid(ras.xs, ras.ys)
    for (pa, pb), C in (((ca[0], ca[1]), scost), ((cb[0], cb[1]), tcost)):
        mx, my = (pa["X"] + pb["X"]) / 2, (pa["Y"] + pb["Y"]) / 2
        D = np.hypot(X - mx, Y - my).astype(np.float32)
        ls = sorted(set(pa["layers"]) & set(pb["layers"]))
        for l in range(NL):
            # an end on another layer than the pads costs the fan-outs a via each
            add = 0.0 if l in ls else OFF_LAYER
            C[l] = np.where((D <= term_r) & (env[l] > 0), D + np.float32(add), np.float32(1e30))
    if not (scost < 1e29).any() or not (tcost < 1e29).any():
        return None
    ii, jj = np.nonzero((tcost < 1e29).any(axis=0))
    tb = np.array([ii.min(), ii.max(), jj.min(), jj.max()], np.int64)
    sA = np.array([ca[0]["X"] - ca[1]["X"], ca[0]["Y"] - ca[1]["Y"]], np.float64)
    eA = np.array([cb[0]["X"] - cb[1]["X"], cb[0]["Y"] - cb[1]["Y"]], np.float64)
    Ms = np.array([(ca[0]["X"] + ca[1]["X"]) / 2, (ca[0]["Y"] + ca[1]["Y"]) / 2], np.float64)
    Me = np.array([(cb[0]["X"] + cb[1]["X"]) / 2, (cb[0]["Y"] + cb[1]["Y"]) / 2], np.float64)
    cpen = (CPEN_FN(ras, G) if CPEN_FN is not None else np.zeros(env.shape, np.float32)).astype(np.float32)
    if soft_base is not None:
        _, env_s, _ = ER.free_space(R, soft_base, netc, 2 * G.half, box, h, extra_obst=extra)
        work.cells += env_s.size
        cpen = cpen + np.float32(RIP_PEN) * ((env > 0) & (env_s == 0)).astype(np.float32)
    states, mvs, nexp = _ribbon_astar(env, pvia, vside, scost, tcost, tb, h, BEND45, VIA_PAIR, kk, ks, sA, eA,
                                      Ms, Me, float(ras.x0), float(ras.y0), XPEN, MAXEXP, cpen)
    work.exp += nexp; work.searches += 1
    if determ.ON:
        determ.charge(ER.EXP_S * nexp)
    if len(states) < 2:
        return None
    ND = 9
    NS = NL * ras.H * ras.W * ND
    cells = []
    for s in states.tolist():
        r = s % NS
        d = r % ND; c = r // ND
        j = c % ras.W; c2 = c // ras.W; i = c2 % ras.H; l = c2 // ras.H
        cells.append((l, i, j, d))
    p0 = int(states[1] // NS)
    return ras, cells, [int(x) for x in mvs], kk, ks, p0, env


def _unit(d):
    n = math.hypot(DJ[d], DI[d])
    return (DJ[d] / n, DI[d] / n)


def centre_runs(ras, cells, mvs, kk, ks):
    """A* path -> [run]: dict(layer, pts, e0, e1); e0 / e1: the layer change event at the run's start / end:
    dict(kind "pair" | "swap", X (via axis point; swap: the first via), X2 (swap: the second via), u, sd (swap: +1 vias
    on the left of u, -1 on the right))."""
    runs = []
    cur = None
    for k, (l, i, j, d) in enumerate(cells):
        if k and mvs[k]:
            lp, ip, jp, _ = cells[k - 1]
            K = int(kk[d]); u = _unit(d)
            S = 0 if mvs[k] == 1 else int(ks[d])
            tot = 2 * K + S
            pt = lambda m: ras.xy(ip + m * DI[d], jp + m * DJ[d])
            X = pt(K)
            if mvs[k] == 1:
                ev = dict(kind="pair", X=X, u=u)
            else:
                ev = dict(kind="swap", X=X, X2=pt(K + S), u=u, sd=1 if mvs[k] == 2 else -1)
            cur["pts"] += [pt(m) for m in range(1, K + S + 1)]
            cur["e1"] = ev
            runs.append(cur)
            cur = dict(layer=l, pts=[pt(m) for m in range(K, tot + 1)], e0=ev, e1=None)
        elif cur is None:
            cur = dict(layer=l, pts=[ras.xy(i, j)], e0=None, e1=None)
        else:
            cur["pts"].append(ras.xy(i, j))
    runs.append(cur)
    for r in runs:
        r["pts"] = pull.simplify(r["pts"])
    return runs


class _EnvOK:
    """pull.slide_chain's legality test on the centreline: every raster cell next to the polyline is in the ribbon
    envelope's free space (the A*'s own rule, made conservative by testing the 4 cells around each sample)."""

    def __init__(self, ras, env):
        self.ras, self.env = ras, env

    def ok(self, net, layer, pts, w):
        ras, E = self.ras, self.env
        H, W = E.shape
        for a, b in zip(pts, pts[1:]):
            n = max(2, int(math.ceil(math.dist(a, b) / (0.5 * ras.h))) + 1)
            for k in range(n):
                x = a[0] + (b[0] - a[0]) * k / (n - 1); y = a[1] + (b[1] - a[1]) * k / (n - 1)
                fj = (x - ras.x0) / ras.h; fi = (y - ras.y0) / ras.h
                for i in {int(math.floor(fi + 1e-6)), int(math.ceil(fi - 1e-6))}:
                    for j in {int(math.floor(fj + 1e-6)), int(math.ceil(fj - 1e-6))}:
                        if i < 0 or j < 0 or i >= H or j >= W or not E[i, j]:
                            return False
        return True


def _same_end(new, pts, first):
    """I144: the run's end piece at a via keeps its end point and direction (a swap / pair via's geometry assumes it)."""
    a, b = (new[0], new[1]) if first else (new[-1], new[-2])
    c, d = (pts[0], pts[1]) if first else (pts[-1], pts[-2])
    if math.dist(a, c) > 1e-6:
        return False
    u = (b[0] - a[0], b[1] - a[1]); v = (d[0] - c[0], d[1] - c[1])
    lu, lv = math.hypot(*u), math.hypot(*v)
    return lu > 1e-9 and lv > 1e-9 and (u[0] * v[0] + u[1] * v[1]) / (lu * lv) > 0.9999


def straighten(runs, ras, env, G, keep_dir=False):
    """remove the centreline's sub-cell steps (a run, a short 45 degree piece, the same direction again: one jog on
    each half) and staircases with pull.slide_chain on the raster free space of the envelope: an interior run slides
    sideways so a neighbouring piece vanishes.  A run's end pieces at a pair / swap via keep their direction and at
    least the taper length."""
    pull._PADS = []
    out = []
    for r in runs:
        pts = r["pts"]
        if len(pts) >= 4:
            new = pull.slide_chain(_EnvOK(ras, env[r["layer"]]), None, r["layer"], 0.0, pts)
            need = G.t + G.s + 0.05
            if (r["e0"] is not None and math.dist(new[0], new[1]) < need) or                     (r["e1"] is not None and math.dist(new[-2], new[-1]) < need):
                new = pts
            elif keep_dir and ((r["e0"] is not None and not _same_end(new, pts, True)) or
                               (r["e1"] is not None and not _same_end(new, pts, False))):
                new = pts
            if VERB:
                print("    straighten layer %d: %s -> %s" % (r["layer"], [tuple(round(v, 3) for v in q) for q in pts],
                                                         [tuple(round(v, 3) for v in q) for q in new]))
            r = dict(r, pts=new)
        out.append(r)
    return out


def _substring(O, a, b):
    import shapely.ops
    return shapely.ops.substring(O, a, b)


def _r5(p):
    return (round(p[0], 5), round(p[1], 5))


def ribbon_copper(R, runs, A, B, G, side):
    """centre runs -> (segments, vias) of both halves; side +1: A on the left of the run direction at the start.
    Pair via: each half tapers out at 45 degrees to its via across the run.  Swap vias (both on side sd, X then X2
    along the run): the half on side sd drops at X and crosses to the other side on the new layer; the other half
    crosses on the old layer to X2."""
    g = R.g
    L = list(g.layers)
    segs, vias = [], []
    for net, s0, w in ((A, side, G.wA), (B, -side, G.wB)):
        sh = s0
        for r in runs:
            pts = r["pts"]
            if len(pts) < 2:
                return None
            O = LineString(pts).offset_curve(sh * G.c, join_style="mitre", mitre_limit=5.0)
            if O.is_empty or O.geom_type != "LineString":
                return None
            Lo = O.length
            a0, a1, pre, post = 0.0, Lo, None, None
            e = r["e0"]
            if e is not None:
                n = (-e["u"][1], e["u"][0])
                if e["kind"] == "pair":
                    a0 = G.t
                    pre = (e["X"][0] + sh * G.o * n[0], e["X"][1] + sh * G.o * n[1])
                else:
                    sd = e["sd"]; sp = math.dist(e["X"], e["X2"])
                    if -sh == sd:                   # this half dropped first, at X
                        a0 = G.o + G.c
                        pre = (e["X"][0] + sd * G.o * n[0], e["X"][1] + sd * G.o * n[1])
                    else:
                        a0 = sp + G.t
                        pre = (e["X2"][0] + sd * G.o * n[0], e["X2"][1] + sd * G.o * n[1])
            e = r["e1"]
            nxt = sh
            if e is not None:
                n = (-e["u"][1], e["u"][0])
                if e["kind"] == "pair":
                    a1 = Lo - G.t
                    post = (e["X"][0] + sh * G.o * n[0], e["X"][1] + sh * G.o * n[1])
                else:
                    sd = e["sd"]; sp = math.dist(e["X"], e["X2"])
                    if sh == sd:
                        a1 = Lo - (sp + G.t)
                        post = (e["X"][0] + sd * G.o * n[0], e["X"][1] + sd * G.o * n[1])
                    else:
                        a1 = Lo - (G.o + G.c)
                        post = (e["X2"][0] + sd * G.o * n[0], e["X2"][1] + sd * G.o * n[1])
                    nxt = -sh
            if a1 - a0 < 1e-3:
                return None
            if a0 > 0 or a1 < Lo:
                O = _substring(O, a0, a1)
            ps = [_r5(q) for q in O.coords]
            if pre is not None:
                ps.insert(0, _r5(pre))
            if post is not None:
                ps.append(_r5(post))
                vias.append(dict(net=net, x=_r5(post)[0], y=_r5(post)[1], d=R.VIA_D, drill=R.VIA_DRILL))
            ps = pull.simplify(ps)
            # a short end run (start / end cell -> first via) would only be a stub in the fan-outs' way: the via is
            # the ribbon's end there
            short = (r["e0"] is None) != (r["e1"] is None) and LineString(pts).length < TERM_RUN_MIN
            if not short:
                segs += [dict(net=net, layer=L[r["layer"]], w=w, a=list(p), b=list(q)) for p, q in zip(ps, ps[1:])
                         if p != q]
            sh = nxt
    return segs, vias


# ---------------------------------------------------------------------------------------------- fan-outs
def _free_ends(R, I, net):
    """end points of an island's tracks that join nothing else of the island (the ribbon's open ends)."""
    out = []
    for s in I.segs:
        r = s["w"] / 2
        for e in (tuple(s["a"]), tuple(s["b"])):
            E = Point(e)
            hit = False
            for s2 in I.segs:
                if s2 is not s and s2["layer"] == s["layer"] and ER._geom(s2).distance(E) <= s2["w"] / 2 + r + 1e-6:
                    hit = True; break
            if not hit:
                hit = any(math.hypot(v["x"] - e[0], v["y"] - e[1]) <= v["d"] / 2 + r + 1e-6 for v in I.vias)
            if not hit:
                hit = any(p["poly"].distance(E) <= r + 1e-6 for p in I.pads
                          if s["layer"] in [R.g.layers[l] for l in p["layers"]])
            if not hit:
                out.append((s["layer"], e))
    return out


def join_local(R, cur, net, w, box, work, soft=()):
    """join the islands of net that can be reached in box (pads, open ribbon ends) by exact A* paths; cur updated in
    place.  Returns the number of islands joined (-1: a reachable pair of islands could not be joined)."""
    g = R.g
    L = list(g.layers)
    own_s = [s for s in cur["segments"] if s["net"] == net]
    own_v = [v for v in cur["vias"] if v["net"] == net]
    isl = ER.islands(R, net, own_s, own_v)
    if len(isl) <= 1:
        return 0
    others = dict(segments=[s for s in cur["segments"] if s["net"] != net],
                  vias=[v for v in cur["vias"] if v["net"] != net])
    h = max(FAN_H, math.sqrt((box[2] - box[0]) * (box[3] - box[1]) / ER.MAX_CELLS))
    h = math.ceil(h / 0.005) * 0.005
    ras, free, vfree = ER.free_space(R, others, net, w, box, h)
    work.cells += free.size
    O = pull.Obstacles(R, others)
    tol = 0.75 * h

    def mask(I):
        M = np.zeros((ras.NL, ras.H, ras.W), np.uint8)
        for p in I.pads:
            c = (p["X"], p["Y"])
            for li in p["layers"]:
                if li < ras.NL:
                    ras.stamp_seg(M[li], c, c, max(tol, 0.02))
        for (ly, e) in _free_ends(R, I, net):
            ras.stamp_seg(M[L.index(ly)], e, e, tol)        # within exactroute._on_island's reach test
        for v in I.vias:
            for li in range(ras.NL):
                ras.stamp_seg(M[li], (v["x"], v["y"]), (v["x"], v["y"]), tol)
        M &= free
        if not M.any() and I.pads:
            M = ER.pad_fallback_mask(R, ras, I, free)
        return M
    work_isl = [(I, mask(I)) for I in isl]
    if VERB:
        print("    join_local %s box %s: islands %s" % (net, [round(x, 2) for x in box], [
            (len(I.pads), len(I.segs), len(I.vias), int(M.sum())) for I, M in work_isl]))
    work_isl = [(I, M) for I, M in work_isl if M.any()]
    joined = 0
    pen = np.zeros(free.shape, np.float32)
    if soft:
        tmp = np.zeros(free.shape[1:], np.uint8)
        for (a, b, D, pv) in soft:
            tmp[:] = 0
            ras.stamp_seg(tmp, a, b, D)
            pen[:, tmp > 0] += pv
    # keep (softly) off the pour pads: a fan-out hugging a pour pad starves its thermal spokes
    zn = zone_nets(R.su)
    bxg = shapely.box(*box)
    tmp = np.zeros(free.shape[1:], np.uint8)
    for p in g.pads:
        if p["net"] in zn and p["kind"] != "npth" and bxg.intersects(p["poly"].buffer(1.0)):
            tmp[:] = 0
            ras.stamp_poly(tmp, p["poly"], R.clr(net) + w / 2 + ZONE_PAD_R)
            for li in p["layers"]:
                if li < ras.NL:
                    pen[li][tmp > 0] += ZONE_PAD_PEN
    while len(work_isl) > 1:
        si = max(range(len(work_isl)), key=lambda k: (len(work_isl[k][0].pads), -k))
        S, src = work_isl[si]
        T = [x for k, x in enumerate(work_isl) if k != si]
        tgt = np.zeros_like(src)
        for _, M in T:
            tgt |= M
        if not ER.reachable(free, vfree, src, tgt):
            VERB and print("    join_local: not reachable")
            return -1
        ii, jj = np.nonzero(tgt.any(axis=0))
        tb = np.array([ii.min(), ii.max(), jj.min(), jj.max()], np.int64)
        states, nexp = ER._astar(free, vfree, src, tgt, tb, ras.h, ER.BEND45, ER.BEND90, FAN_VIA, ER.MAXEXP, pen)
        work.exp += nexp; work.searches += 1
        if determ.ON:
            determ.charge(ER.EXP_S * nexp)
        if len(states) == 0:
            return -1
        segs, vias, reached = ER.path_copper(R, ras, net, w, states, S, [I for I, _ in T], O)
        if reached is None:
            return -1
        cur["segments"] += segs
        cur["vias"] += vias
        Rr, _ = T[reached]
        M = ER.Island()
        M.pads = S.pads + Rr.pads; M.segs = S.segs + Rr.segs + segs; M.vias = S.vias + Rr.vias + vias
        work_isl = [(M, mask(M))] + [x for x in T if x[0] is not Rr]
        joined += 1
    return joined


def _pad_exit(p, q):
    """the point a track leaves an elongated pad along its long axis (towards q), 0.5 mm past the pad end; the pad
    centre for a squarish pad."""
    c = (p["X"], p["Y"])
    rr = p["poly"].minimum_rotated_rectangle
    xy = list(rr.exterior.coords)[:4]
    e1 = (xy[1][0] - xy[0][0], xy[1][1] - xy[0][1]); e2 = (xy[2][0] - xy[1][0], xy[2][1] - xy[1][1])
    l1, l2 = math.hypot(*e1), math.hypot(*e2)
    if min(l1, l2) < 1e-6 or max(l1, l2) < 1.3 * min(l1, l2):
        return c
    ax, L = (e1, l1) if l1 > l2 else (e2, l2)
    ax = (ax[0] / L, ax[1] / L)
    if ax[0] * (q[0] - c[0]) + ax[1] * (q[1] - c[1]) < 0:
        ax = (-ax[0], -ax[1])
    return (c[0] + ax[0] * (L / 2 + 0.5), c[1] + ax[1] * (L / 2 + 0.5))


def fan_out(R, cur, pr, G, order, work):
    """join both halves' pads to their ribbon ends, couple by couple, nets in order.  True when both are one island."""
    ends = [tuple(s[k]) for s in cur["segments"] if s["net"] in (pr["A"], pr["B"]) for k in ("a", "b")]
    for kn, net in enumerate(order):
        w = G.wA if net == pr["A"] else G.wB
        other = order[1 - kn]
        for (pa, pb) in pr["couples"]:
            mx, my = (pa["X"] + pb["X"]) / 2, (pa["Y"] + pb["Y"]) / 2
            near = [e for e in ends if math.hypot(e[0] - mx, e[1] - my) <= TERM_R2 + 1.0]
            soft = []
            if kn == 0:
                # the partner's fan-out is not routed yet: keep (softly) out of its straight lane, its ribbon end /
                # via to its pad
                pp = pb if net == pr["A"] else pa
                cand = [tuple(s[k]) for s in cur["segments"] if s["net"] == other for k in ("a", "b")] +                     [(v["x"], v["y"]) for v in cur["vias"] if v["net"] == other]
                cand = [e for e in cand if math.hypot(e[0] - mx, e[1] - my) <= TERM_R2 + 1.0]
                if cand:
                    q = min(cand, key=lambda e: (math.hypot(e[0] - pp["X"], e[1] - pp["Y"]), e))
                    D = G.clr + (G.wA + G.wB) / 2
                    ex = _pad_exit(pp, q)
                    soft = [((pp["X"], pp["Y"]), ex, D, ER.PEN), (ex, q, D, ER.PEN)]
            gs = [pa["poly"], pb["poly"]] + [Point(e) for e in near]
            b = shapely.GeometryCollection(gs).bounds
            ok = False
            for m in (1.0, 2.5):
                box = _clip(R, (b[0] - m, b[1] - m, b[2] + m, b[3] + m))
                trial = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
                if join_local(R, trial, net, w, box, work, soft=soft) >= 0:
                    cur["segments"], cur["vias"] = trial["segments"], trial["vias"]
                    ok = True
                    break
            if not ok:
                return False
        s_, v_ = _items(cur, {net})
        if pull.net_islands(R, net, s_, v_) != 1:
            # legs without a ribbon: join what is left over the whole pair
            gs = [p["poly"] for c in pr["couples"] for p in c] + [ER._geom(x) for x in s_]
            b = shapely.GeometryCollection(gs).bounds
            for m in (1.5, 4.0):
                box = _clip(R, (b[0] - m, b[1] - m, b[2] + m, b[3] + m))
                trial = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
                if join_local(R, trial, net, w, box, work) >= 0 and                         pull.net_islands(R, net, *_items(trial, {net})) == 1:
                    cur["segments"], cur["vias"] = trial["segments"], trial["vias"]
                    break
            else:
                return False
    return True


# ---------------------------------------------------------------------------------------------- one pair
def _trim(C, net, segs, vias):
    import cleanup
    s1, v1 = list(segs), list(vias)
    for _ in range(30):
        s1, v1, ch = cleanup.trim_net(C, net, s1, v1)
        s1, ch2 = cleanup.fold_net(C, net, s1, v1)
        if not (ch or ch2):
            break
    return s1, v1


def do_pair(R, route, pr, su, ctx, work, log, rip=None):
    """the ribbon for one pair: (new route, info) or (None, info).  rip (I144): the set of movable (victim) nets: the
    corridor search treats their copper as soft and re-joins them around the ribbon."""
    import cleanup
    A, B = pr["A"], pr["B"]
    nets = {A, B}
    gap, gsrc = pair_gap(R, A, B, su)
    wA, wB = ER.net_width(R, route, A), ER.net_width(R, route, B)
    G = Geo(R, A, B, wA, wB, gap)
    old_s, old_v = _items(route, nets)
    base = dict(segments=[s for s in route["segments"] if s["net"] not in nets],
                vias=[v for v in route["vias"] if v["net"] not in nets])
    cpl0 = coupled_mm(R, route, A, B)
    L0 = _length(old_s)
    info = dict(pair="%s|%s" % (A, B), gap=round(gap, 4), gap_src=gsrc, coupled0=round(cpl0, 2), len0=round(L0, 2),
                vias0=len(old_v))
    rp = None
    if rip is not None:
        mv = set(rip) - nets
        rp = dict(movable=mv, hard=dict(segments=[s for s in base["segments"] if s["net"] not in mv],
                                         vias=[v for v in base["vias"] if v["net"] not in mv]))
        info["rip"] = True
    block = []
    for rnd in range(ROUNDS):
        cands, why = _candidates(R, route, pr, G, base, old_v, ctx, work, log, block, rip=rp)
        info["round%d" % rnd] = dict(cands=len(cands), why=why, block=len(block))
        if not cands:
            info["result"] = why
            return None, info
        where = []
        for k, (key, cur, cpl, L1, nv, sides, order, vict) in enumerate(cands[:CAND_MAX]):
            if os.environ.get("PNR_RIBBON_DUMP"):
                json.dump(dict(segments=cur["segments"], vias=cur["vias"]), open(os.path.join(
                    os.environ["PNR_RIBBON_DUMP"], "cand_%s_%d_%d.json" % (A.replace("/", "_"), rnd, k)), "w"))
            info.update(coupled1=round(cpl, 2), len1=round(L1, 2), vias1=nv, sides=sides, order=order)
            res, pts = "", []
            if vict:
                info["victims"] = sorted(vict)
                res = _validate_victims(R, route, cur, vict, cpl, cpl0, ctx)
                if res and cpl < cpl0 + GAIN_MIN:
                    res = "no coupling gain"
            if not res:
                res, pts = _validate(R, route, cur, nets, cpl, cpl0, L1, L0, nv, old_v, su, ctx)
            info["result"] = res
            if res == "ok":
                return cur, info
            info.setdefault("fails", []).append(res)
            if pts:
                where += [(pt, cur) for pt in pts]
        if not where:
            return None, info
        nb = []
        for pt, cur in where:
            for v in cur["vias"]:
                if v["net"] in nets and math.hypot(v["x"] - pt[0], v["y"] - pt[1]) <= 2.5:
                    nb.append((v["x"], v["y"]))
        nb = sorted(set(nb) - set(block))
        if not nb:
            return None, info
        block += nb
    return None, info


# ---------------------------------------------------------------------------------------------- I144 victims
def _cut_victims(R, cur, nets, movable, pts=None):
    """remove the pieces of movable nets that conflict with nets' copper in cur (clearance + 0.02 mm): (cur without
    them, {victim net: [removed segments / vias]})."""
    from shapely.strtree import STRtree
    L = list(R.g.layers)
    pg, pr_, pl = [], [], []
    for s in cur["segments"]:
        if s["net"] in nets:
            pg.append(ER._geom(s)); pr_.append(s["w"] / 2); pl.append({s["layer"]})
    for v in cur["vias"]:
        if v["net"] in nets:
            pg.append(Point(v["x"], v["y"])); pr_.append(v["d"] / 2); pl.append(set(L))
    if not pg:
        return cur, {}
    T = STRtree(pg)
    cm = max(R.clr(n) for n in nets)
    vict = collections.defaultdict(list)
    keep_s, keep_v = [], []
    for kind, items, keep in (("s", cur["segments"], keep_s), ("v", cur["vias"], keep_v)):
        for it in items:
            n = it["net"]
            if n not in movable:
                keep.append(it); continue
            if kind == "s":
                g_, r_, ls = ER._geom(it), it["w"] / 2, {it["layer"]}
            else:
                g_, r_, ls = Point(it["x"], it["y"]), it["d"] / 2, set(L)
            lim = r_ + max(cm, R.clr(n)) + 0.02
            hit = False
            for k in T.query(g_.buffer(lim + 0.5)):
                k = int(k)
                if (pl[k] & ls) and g_.distance(pg[k]) < lim + pr_[k]:
                    hit = True; break
            if hit:
                vict[n].append(it)
            else:
                keep.append(it)
    return dict(segments=keep_s, vias=keep_v), dict(vict)


def _lanes(R, cur, pr, G):
    """I144: straight fan-out lanes (pad -> pad exit -> nearest ribbon end of its net) as temporary segments, so the
    victims in the fan-outs' way are cut too."""
    L = list(R.g.layers)
    out = []
    for (pa, pb) in pr["couples"]:
        mx, my = (pa["X"] + pb["X"]) / 2, (pa["Y"] + pb["Y"]) / 2
        for p, w in ((pa, G.wA), (pb, G.wB)):
            n = p["net"]
            ends = [(tuple(s_[k]), s_["layer"]) for s_ in cur["segments"] if s_["net"] == n for k in ("a", "b")]
            ends += [((v["x"], v["y"]), None) for v in cur["vias"] if v["net"] == n]
            ends = [e for e in ends if math.hypot(e[0][0] - mx, e[0][1] - my) <= TERM_R2 + 1.0]
            if not ends:
                continue
            q, ly = min(ends, key=lambda e: (math.hypot(e[0][0] - p["X"], e[0][1] - p["Y"]), e[0]))
            pl = [L[l] for l in p["layers"] if l < len(L)]
            if ly is None or ly not in pl:
                ly = ly if ly is not None else pl[0]
            ex = _pad_exit(p, q)
            for a, b in (((p["X"], p["Y"]), ex), (ex, q)):
                if math.dist(a, b) > 1e-6:
                    out.append(dict(net=n, layer=ly, w=w, a=list(a), b=list(b)))
    return out


def _rejoin(R, cur, vict, route, ctx, work):
    """re-join each victim net around its cut pieces (join_local in growing boxes) and trim its stubs; False when one
    stays split."""
    for n in sorted(vict):
        w = ER.net_width(R, route, n)
        gs = [ER._geom(x) if "a" in x else Point(x["x"], x["y"]) for x in vict[n]]
        b = shapely.GeometryCollection(gs).bounds
        ok = False
        for m in RIP_MARGINS:
            box = _clip(R, (b[0] - m, b[1] - m, b[2] + m, b[3] + m))
            trial = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
            if join_local(R, trial, n, w, box, work) >= 0 and pull.net_islands(R, n, *_items(trial, {n})) == 1:
                cur["segments"], cur["vias"] = trial["segments"], trial["vias"]
                ok = True
                break
        if not ok:
            return False
        s_, v_ = _items(cur, {n})
        s1, v1 = _trim(ctx["C"], n, s_, v_)
        cur["segments"] = [s for s in cur["segments"] if s["net"] != n] + s1
        cur["vias"] = [v for v in cur["vias"] if v["net"] != n] + v1
        if pull.net_islands(R, n, s1, v1) != 1:
            return False
    return True


def _validate_victims(R, route, cur, vict, cpl, cpl0, ctx):
    """I144: the victims' budget (length, vias, acute corners) and exact legality.  "" when fine."""
    import cleanup
    vn = set(vict)
    s0, v0 = _items(route, vn)
    s1, v1 = _items(cur, vn)
    gain = cpl - cpl0
    dl = _length(s1) - _length(s0)
    if dl > RIP_LEN_ABS + RIP_LEN_PER_MM * gain:
        return "victims longer by %.1f mm" % dl
    dv = len(v1) - len(v0)
    if dv > RIP_VIA_ABS + int(gain / RIP_VIA_MM):
        return "victims +%d vias" % dv
    ac0 = sum(len(cleanup.acute_nodes(ctx["C"], route, n)) for n in sorted(vn))
    ac1 = sum(len(cleanup.acute_nodes(ctx["C"], cur, n)) for n in sorted(vn))
    if ac1 > ac0:
        return "victims acute corners %d > %d" % (ac1, ac0)
    bx = ER.changed_box(route, cur, vn)
    if bx is not None:
        vl = ER.local_check(R, cur, vn, bx)
        if vl:
            return "victims geomcheck %d" % len(vl)
    return ""


def _candidates(R, route, pr, G, base, old_v, ctx, work, log, block, rip=None):
    """ribbon + fan-out candidates for a pair, best first: [(key, route, coupled, length, vias, sides, order)]."""
    A, B = pr["A"], pr["B"]
    nets = {A, B}
    legs = []
    for k in range(len(pr["couples"]) - 1):
        ca, cb = pr["couples"][k], pr["couples"][k + 1]
        res = None
        ma = ((ca[0]["X"] + ca[1]["X"]) / 2, (ca[0]["Y"] + ca[1]["Y"]) / 2)
        mb = ((cb[0]["X"] + cb[1]["X"]) / 2, (cb[0]["Y"] + cb[1]["Y"]) / 2)
        if len(pr["couples"]) > 2 and math.dist(ma, mb) < LEG_MIN:
            legs.append(None)               # close couples: the fan-outs join them
            continue
        for margin, tr in ((3.0, TERM_R), (8.0, TERM_R), (8.0, TERM_R2)):
            if rip is not None:
                res = search_leg(R, rip["hard"], A, B, ca, cb, G, margin, work, log, block=block, term_r=tr,
                                 soft_base=base)
            else:
                res = search_leg(R, base, A, B, ca, cb, G, margin, work, log, block=block, term_r=tr)
            if res is not None:
                break
        legs.append(res)
    if not any(legs):
        return [], "no ribbon corridor"
    kd = bool(ctx.get("corridor"))
    leg_runs = [straighten(centre_runs(*lg[:5]), lg[0], lg[6], G, keep_dir=kd) if lg is not None else None
                for lg in legs]
    # side choices: the search's own first (its start parity: A's pad on its side at the leg start)
    nat = [(1 if lg[5] else -1) if lg is not None else 1 for lg in legs]
    combos = []
    for flip in itertools.product((1, -1), repeat=len(leg_runs)):
        combos.append(tuple(n * f for n, f in zip(nat, flip)))
    combos = [(c, None) for c in combos[:8]]
    if sum(1 for r in leg_runs if r is not None) > 1:
        # legs may clash at a shared couple: also each leg alone (the others by fan-outs)
        for k in sorted(range(len(leg_runs)), key=lambda k: -len(legs[k][1]) if legs[k] else 0):
            if leg_runs[k] is not None:
                combos += [(tuple(nat), k), (tuple(-x for x in nat), k)]
    out = []
    tried = 0
    nfail = collections.Counter()
    for sides, only in combos:
        segs, vias = [], []
        ok = True
        for kl, (runs, sd) in enumerate(zip(leg_runs, sides)):
            if runs is None or (only is not None and kl != only):
                continue
            rc = ribbon_copper(R, runs, A, B, G, sd)
            if rc is None:
                ok = False; break
            segs += rc[0]; vias += rc[1]
        if not ok:
            continue
        cur0 = dict(segments=base["segments"] + segs, vias=base["vias"] + vias)
        vict = {}
        if rip is not None:
            cur0, vict = _cut_victims(R, cur0, nets, rip["movable"])
            ln = _lanes(R, cur0, pr, G)
            if ln:
                tmp, v2 = _cut_victims(R, dict(segments=cur0["segments"] + ln, vias=cur0["vias"]), nets,
                                       rip["movable"])
                cur0 = dict(segments=[x for x in tmp["segments"] if not any(x is y for y in ln)], vias=tmp["vias"])
                for k_, v_ in v2.items():
                    vict.setdefault(k_, []).extend(v_)
            if len(vict) > RIP_MAX:
                nfail["victims>%d" % RIP_MAX] += 1
                continue
        bx = ER.changed_box(route, cur0, nets)
        if ER.local_check(R, cur0, nets, bx):
            nfail["ribbon check"] += 1
            continue
        for order in ((A, B), (B, A)):
            tried += 1
            cur = dict(segments=list(cur0["segments"]), vias=list(cur0["vias"]))
            if not fan_out(R, cur, pr, G, order, work):
                nfail["fan-out"] += 1
                continue
            if vict and not _rejoin(R, cur, vict, route, ctx, work):
                nfail["rejoin %d victims" % len(vict)] += 1
                continue
            # trim stubs / fold-backs of the two halves
            for n in (A, B):
                s_, v_ = _items(cur, {n})
                s1, v1 = _trim(ctx["C"], n, s_, v_)
                cur = dict(segments=[s for s in cur["segments"] if s["net"] != n] + s1,
                           vias=[v for v in cur["vias"] if v["net"] != n] + v1)
            cur = _fix_acute(R, cur, nets, ctx)
            cur = _smooth(R, cur, pr, ctx)
            new_s, new_v = _items(cur, nets)
            if any(pull.net_islands(R, n, *_items(cur, {n})) != 1 for n in (A, B)):
                continue
            cpl = coupled_mm(R, cur, A, B)
            L1 = _length(new_s)
            key = (len(new_v) > len(old_v), len(new_v), -round(cpl, 1), L1)
            out.append((key, cur, cpl, L1, len(new_v), sides, order, vict))
    out.sort(key=lambda c: c[0])
    return out, ("fan-out or ribbon check failed (%d tries%s)" % (
        tried, "".join(", %s %d" % kv for kv in sorted(nfail.items()))) if not out else "")


def _fix_acute(R, cur, nets, ctx):
    """cleanup's acute-corner shortcut (cleanup.fix_acute) on the pair's new copper; islands kept."""
    import cleanup
    C = ctx["C"]
    nodes = [x for n in sorted(nets) for x in cleanup.acute_nodes(C, cur, n)]
    if not nodes:
        return cur
    cur = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
    O = pull.Obstacles(R, cur)
    for (n, l, p) in nodes:
        if (n, l, p) not in cleanup.acute_nodes(C, cur, n):
            continue
        before = list(cur["segments"])
        na = len(cleanup.acute_nodes(C, cur, n))
        if cleanup.fix_acute(C, cur, O, n, l, p, lambda s: None):
            if pull.net_islands(R, n, *_items(cur, {n})) != 1 or len(cleanup.acute_nodes(C, cur, n)) >= na:
                cur["segments"] = before
                continue
            O.route = cur; O.rebuild_layer(l)
    return cur


def _smooth(R, cur, pr, ctx):
    """shape smoothing of the pair's two nets, everything else fixed: (1) _collapse_micro (the fan-out's raster snap
    steps onto off-grid ribbon ends: a 0.002-0.04 mm piece = a jog + two 90 degree / odd corners), (2) _chamfer90
    (45 degree chamfers on 90 degree turns), (3) pull-tight (pull.pull: jogs / bends / pad aim priced; short 45 degree
    chamfers, staircases).  Each step is kept when both nets stay one island, the coupled length drops by at most
    SMOOTH_CPL mm (or SMOOTH_CPL_REL of it), there are no more acute corners and the shape cost (jogs + 90 / odd
    corners + bends / 4) is lower."""
    A, B = pr["A"], pr["B"]
    nets = {A, B}
    c0 = coupled_mm(R, cur, A, B)
    shape_counts(R, cur, nets, ctx)             # also caches the pad copper (ctx["padU"])

    def ok(t, ref):
        for n in (A, B):
            s_, v_ = _items(t, {n})
            s1, v1 = _trim(ctx["C"], n, s_, v_)
            t = dict(segments=[x for x in t["segments"] if x["net"] != n] + s1,
                     vias=[x for x in t["vias"] if x["net"] != n] + v1)
        if any(pull.net_islands(R, n, *_items(t, {n})) != 1 for n in (A, B)):
            return None
        if coupled_mm(R, t, A, B) < c0 - max(SMOOTH_CPL, SMOOTH_CPL_REL * c0):
            return None
        s0, s1 = shape_counts(R, ref, nets, ctx), shape_counts(R, t, nets, ctx)
        if _shape_cost(s1) >= _shape_cost(s0) or s1["acute"] > s0["acute"]:
            return None
        return t
    t = dict(segments=[dict(x) for x in cur["segments"]], vias=list(cur["vias"]))
    if _collapse_micro(R, t, nets):
        cur = ok(t, cur) or cur
    t = dict(segments=[dict(x) for x in cur["segments"]], vias=list(cur["vias"]))
    if _chamfer90(R, t, nets, ctx):
        cur = ok(t, cur) or cur
    t = dict(segments=[dict(x) for x in cur["segments"]], vias=list(cur["vias"]))
    try:
        pull.pull(R, t, passes=4, log=lambda s: None, nets=nets)
    except Exception:           # a geometry corner case: keep what there is
        return cur
    return ok(t, cur) or cur


def _collapse_micro(R, cur, nets):
    """remove the micro pieces (< MICRO mm) the fan-out leaves where its raster path snaps onto an off-grid ribbon end,
    via or pad centre: the piece goes and the longer neighbour's end moves onto the far end of the piece, when that
    tilts the neighbour by less than MICRO_TILT degrees (invisible, still octilinear to the metric) and stays exactly
    legal.  In place; the number of pieces removed."""
    k5 = lambda p: (round(p[0], 5), round(p[1], 5))
    O = None
    done = 0
    for _ in range(50):
        segs = cur["segments"]
        adj = collections.defaultdict(list)
        for k, t in enumerate(segs):
            if t["net"] in nets:
                adj[(t["net"], t["layer"], k5(t["a"]))].append(k)
                adj[(t["net"], t["layer"], k5(t["b"]))].append(k)
        vset = {(v["net"], k5((v["x"], v["y"]))) for v in cur["vias"] if v["net"] in nets}
        hit = False
        for k, t in enumerate(segs):
            if t["net"] not in nets:
                continue
            Lm = math.dist(t["a"], t["b"])
            if Lm >= MICRO or Lm < 1e-9:
                continue
            a, b = k5(t["a"]), k5(t["b"])
            opts = []
            for p, q in ((a, b), (b, a)):           # move the neighbour at p onto q
                nb = [x for x in adj[(t["net"], t["layer"], p)] if x != k]
                if len(nb) != 1 or (t["net"], p) in vset:
                    continue
                s2 = segs[nb[0]]
                far = k5(s2["b"]) if k5(s2["a"]) == p else k5(s2["a"])
                L2 = math.dist(far, p)
                if L2 < 1e-6:
                    continue
                u = (p[0] - far[0], p[1] - far[1]); v = (q[0] - far[0], q[1] - far[1])
                c = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v) + 1e-12)
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, c))))
                if tilt < MICRO_TILT:
                    opts.append((-L2, nb[0], far, q))
            for _, j, far, q in sorted(opts):
                if O is None:
                    O = pull.Obstacles(R, cur)
                if not O.ok(t["net"], t["layer"], [far, q], t["w"]):
                    continue
                new = dict(segs[j], a=list(far), b=list(q))
                cur["segments"] = [x for i, x in enumerate(segs) if i not in (j, k)] + [new]
                done += 1
                hit = True
                break
            if hit:
                break
        if not hit:
            break
    return done


def _chamfer90(R, cur, nets, ctx):
    """45 degree chamfers on the pair's visible 90 degree turns: a 90 degree corner, or a 90 degree turn made of two 45
    degree bends around a piece shorter than the jog length (a raster chamfer), becomes one 45 degree chamfer of the
    largest legal size (the longest diagonal the space allows; no new piece shorter than the jog length).  The inner
    half of a ribbon turn is done first (smaller chamfers first), so the outer one can follow at the gap.  In place;
    the number of turns changed."""
    k5 = lambda p: (round(p[0], 5), round(p[1], 5))
    JL = 0.25
    done = 0
    O = pull.Obstacles(R, cur)
    tried = set()
    for _ in range(40):
        segs = cur["segments"]
        adj = collections.defaultdict(list)
        for k, t in enumerate(segs):
            if t["net"] in nets and math.dist(t["a"], t["b"]) > 1e-9:
                adj[(t["net"], t["layer"], k5(t["a"]))].append(k)
                adj[(t["net"], t["layer"], k5(t["b"]))].append(k)
        vset = {(v["net"], k5((v["x"], v["y"]))) for v in cur["vias"] if v["net"] in nets}
        padU = ctx.get("padU") or {}

        def free_node(n, l, p):
            if len(adj[(n, l, p)]) != 2 or (n, p) in vset:
                return False
            U = padU.get(l)
            return U is None or not U.contains(Point(p))

        def other(k, p):
            t = segs[k]
            return k5(t["b"]) if k5(t["a"]) == p else k5(t["a"])

        def unit(a, b):
            d = math.dist(a, b)
            return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)
        jobs = []
        for (n, l, p), ks in sorted(adj.items()):
            if not free_node(n, l, p):
                continue
            fa, fb = other(ks[0], p), other(ks[1], p)
            ua, ub = unit(p, fa), unit(p, fb)
            dot = ua[0] * ub[0] + ua[1] * ub[1]
            if abs(dot) < 0.02:                     # a 90 degree corner
                jobs.append((min(math.dist(p, fa), math.dist(p, fb)), n, l, p, [ks[0], ks[1]], fa, fb, ua, ub, p))
                continue
            # a short 45 degree piece p -> q between two 45 degree bends making a 90 degree turn
            for km in ks:
                q = other(km, p)
                if math.dist(p, q) >= JL or not free_node(n, l, q) or p > q:
                    continue
                ka = ks[0] if ks[1] == km else ks[1]
                kb = [x for x in adj[(n, l, q)] if x != km][0]
                fa, fb = other(ka, p), other(kb, q)
                ua, ub = unit(p, fa), unit(q, fb)
                if abs(ua[0] * ub[0] + ua[1] * ub[1]) > 0.02:
                    continue
                # the virtual corner: where the two outer runs meet
                X = pull._isect(fa, ua, fb, ub)
                if X is None:
                    continue
                X = k5(X)
                if (X[0] - fa[0]) * ua[0] + (X[1] - fa[1]) * ua[1] > -1e-6 or                         (X[0] - fb[0]) * ub[0] + (X[1] - fb[1]) * ub[1] > -1e-6:
                    continue                            # the runs do not reach the virtual corner
                jobs.append((min(math.dist(X, fa), math.dist(X, fb)), n, l, X, [ka, km, kb], fa, fb,
                             unit(X, fa), unit(X, fb), p))
        hit = False
        for _, n, l, X, ks, fa, fb, ua, ub, key in sorted(jobs, key=lambda j: (j[0], j[1], j[2], j[3])):
            if (n, l, key, fa, fb) in tried:
                continue
            tried.add((n, l, key, fa, fb))
            La, Lb = math.dist(X, fa), math.dist(X, fb)
            w = segs[ks[0]]["w"]
            Lmax = min(La, Lb)
            sizes = [Lmax] + [x for x in np.arange(math.floor(Lmax / 0.05) * 0.05, JL / math.sqrt(2) - 1e-9, -0.05)
                              if x < Lmax - 1e-6]
            cur_old = None
            for sz in sizes:
                qa = k5((X[0] + ua[0] * sz, X[1] + ua[1] * sz))
                qb = k5((X[0] + ub[0] * sz, X[1] + ub[1] * sz))
                ra, rb = La - sz, Lb - sz
                if (1e-6 < ra < JL) or (1e-6 < rb < JL):
                    continue
                pts = pull.simplify([fa, qa, qb, fb])
                if not O.ok(n, l, pts, w):
                    continue
                new = [dict(segs[ks[0]], a=list(a), b=list(b)) for a, b in zip(pts, pts[1:]) if a != b]
                cur["segments"] = [x for i, x in enumerate(segs) if i not in ks] + new
                O.route = cur
                O.rebuild_layer(l)
                done += 1
                hit = True
                break
            if hit:
                break
        if not hit:
            break
    return done


def _shape_cost(c):
    return c["jogs"] + c["c90"] + c["odd"] + 0.25 * c["bends"]


def shape_counts(R, route, nets, ctx):
    """the metric's visible-shape counts (compute.py aesthetics / M7) on nets: bends, jogs, c90, odd, acute.  Degree-2
    points not at a via and not in pad copper of the layer; a jog is a piece < 0.25 mm between two bends."""
    if "padU" not in ctx:
        import shapely.ops
        pu = collections.defaultdict(list)
        for p in R.g.pads:
            if p["kind"] != "npth":
                for l in p["layers"]:
                    pu[R.g.layers[l]].append(p["poly"])
        ctx["padU"] = {l: shapely.ops.unary_union(v) for l, v in pu.items()}
    padU = ctx["padU"]
    k5 = lambda p: (round(p[0], 4), round(p[1], 4))
    tr = [t for t in route["segments"] if t["net"] in nets and math.dist(t["a"], t["b"]) > 1e-6]
    nodes = collections.defaultdict(list)
    for t in tr:
        a, b = k5(t["a"]), k5(t["b"])
        nodes[(t["net"], t["layer"], a)].append(b)
        nodes[(t["net"], t["layer"], b)].append(a)
    vset = {(v["net"], k5((v["x"], v["y"]))) for v in route["vias"] if v["net"] in nets}
    c = dict(bends=0, jogs=0, c90=0, odd=0, acute=0)
    bn = set()
    for (n, l, p), nb in nodes.items():
        if len(nb) != 2 or (n, p) in vset:
            continue
        U = padU.get(l)
        if U is not None and U.contains(Point(p)):
            continue
        u = (p[0] - nb[0][0], p[1] - nb[0][1]); v = (nb[1][0] - p[0], nb[1][1] - p[1])
        lu, lv = math.hypot(*u), math.hypot(*v)
        if lu < 1e-9 or lv < 1e-9:
            continue
        t = math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (lu * lv)))))
        if t <= 1.0:
            continue
        bn.add((n, l, p)); c["bends"] += 1
        if abs(t - 45) < 1:
            pass
        elif abs(t - 90) < 1:
            c["c90"] += 1
        elif t > 90.5:
            c["acute"] += 1
        else:
            c["odd"] += 1
    for t in tr:
        a, b = k5(t["a"]), k5(t["b"])
        if math.dist(a, b) < 0.25 and (t["net"], t["layer"], a) in bn and (t["net"], t["layer"], b) in bn:
            U = padU.get(t["layer"])
            if U is None or not U.contains(LineString([a, b])):
                c["jogs"] += 1
    return c


def _validate(R, route, cur, nets, cpl, cpl0, L1, L0, nv, old_v, su, ctx):
    """(result, failure points): "ok" when the candidate is accepted."""
    import cleanup, pourfix
    if cpl < cpl0 + GAIN_MIN:
        return "no coupling gain", []
    if L1 > LEN_MAX * L0 + LEN_ABS:
        return "too long", []
    extra = sum(1 for g_ in VIA_TRADE if cpl - cpl0 >= g_)
    if nv > len(old_v) + extra:
        return "more vias", []
    ac0 = sum(len(cleanup.acute_nodes(ctx["C"], route, n)) for n in sorted(nets))
    ac1 = sum(len(cleanup.acute_nodes(ctx["C"], cur, n)) for n in sorted(nets))
    if ac1 > ac0:
        return "acute corners %d > %d" % (ac1, ac0), []
    # shape budget: a ribbon may add jogs / 90 degree / odd corners and bends only in proportion to the coupling it
    # gains (the board totals must not grow by more than ~2%)
    sh0, sh1 = shape_counts(R, route, nets, ctx), shape_counts(R, cur, nets, ctx)
    gain = cpl - cpl0
    d_def = sum(sh1[k] - sh0[k] for k in ("jogs", "c90", "odd"))
    if d_def > int(gain / SHAPE_DEF_MM):
        return "shape: jogs / 90 / odd corners +%d for %.1f mm" % (d_def, gain), []
    if sh1["bends"] - sh0["bends"] > SHAPE_BEND_ABS + SHAPE_BEND_PER_MM * gain:
        return "shape: bends +%d for %.1f mm" % (sh1["bends"] - sh0["bends"], gain), []
    box = ER.changed_box(route, cur, nets)
    vl = ER.local_check(R, cur, nets, box)
    if vl:
        return "geomcheck %d" % len(vl), [(x, y) for (_, _, _, x, y, _) in vl]
    fr1 = pourfix.predict(R, su, cur, ctx["model"])
    if not cleanup._fill_ok(ctx["fr"], fr1, ctx["zn"]):
        fr0 = ctx["fr"]
        un = {n: (fr0.nets[n].unconnected if n in fr0.nets else 0, fr1.nets[n].unconnected if n in fr1.nets else 0)
              for n in sorted(ctx["zn"])}
        s0 = {tuple(x[:3]) for x in fr0.starved}
        new = sorted(tuple(x[:3]) for x in fr1.starved if tuple(x[:3]) not in s0)
        pos = {(p["ref"], p["num"]): (p["X"], p["Y"]) for p in R.g.pads}
        pts = [pos[x[:2]] for x in new if x[:2] in pos]
        worse = {n: v for n, v in un.items() if v[1] > v[0]}
        if worse:
            pts += [(v["x"], v["y"]) for v in cur["vias"] if v["net"] in nets]
        ctx["fr_last"] = fr1
        return "fill model worse (%s; new starved %s)" % (worse, new), pts
    ctx["fr_next"] = fr1
    return "ok", []


# ---------------------------------------------------------------------------------------------- stage
def run(R, route, su, log=print, budget_min=None):
    """the pair ribbon stage on route (not modified): (new route, info)."""
    import pourfix, cleanup
    t0 = time.time()
    v0 = determ.now()
    budget = 60 * float(budget_min if budget_min is not None else su.get("pair_ribbon_min", 10.0))
    route0 = route
    route = copy.deepcopy(route)
    pairs = find_pairs(R, su, log)
    info = dict(pairs=[], accepted=0)
    if not pairs:
        log("pair ribbon: no pairs")
        return route0, info
    zn = zone_nets(su)
    model = pourfix.make_model(R, su)
    fr = pourfix.predict(R, su, route, model)
    viol0 = len(geomcheck.check(R, route))
    corr = bool(su.get("pair_corridor", False))
    ctx = dict(model=model, fr=fr, zn=zn, C=cleanup.NetCtx(R, fr), corridor=corr)
    sig = ER.signal_nets(R)
    su_all = {k: v for k, v in su.items() if k != "pair_ribbon_nets"}
    pair_nets = {n for p in (find_pairs(R, su_all, log=lambda *_: None) if su.get("pair_ribbon_nets") else pairs)
                 for n in (p["A"], p["B"])}
    movable = {p["net"] for p in R.g.pads if sig(p["net"]) and p["net"] not in pair_nets}
    rbudget = 60 * float(su.get("pair_corridor_min", 20.0))
    rv0 = None
    work = ER.Work()
    order = sorted(pairs, key=lambda p: (-(_length(_items(route, {p["A"], p["B"]})[0]) / 2 -
                                           coupled_mm(R, route, p["A"], p["B"])), p["A"]))
    for pr in order:
        tb_ = budget + (rbudget if corr else 0.0)
        if determ.now() - v0 > tb_ or (not determ.ON and time.time() - t0 > tb_):
            log("pair ribbon: budget used")
            info["budget_out"] = True
            break
        t1 = time.time()
        try:
            new, pi = do_pair(R, route, pr, su, ctx, work, log)
        except Exception as e:          # a geometry corner case: keep the old copper of this pair
            import traceback
            new, pi = None, dict(pair="%s|%s" % (pr["A"], pr["B"]), result="error %r" % e)
            log(traceback.format_exc())
        if new is None and corr and not str(pi.get("result", "")).startswith("error"):
            if rv0 is None:
                rv0 = determ.now(); rt0 = time.time()
            if determ.now() - rv0 <= rbudget and (determ.ON or time.time() - rt0 <= rbudget):
                log("  ribbon %s: %s (coupled %s, %s) -> corridor search with victims" % (
                    pi.get("pair"), pi.get("result"), pi.get("coupled0"), pi.get("len0")))
                try:
                    new, pi = do_pair(R, route, pr, su, ctx, work, log, rip=movable)
                except Exception as e:
                    import traceback
                    new, pi = None, dict(pair="%s|%s" % (pr["A"], pr["B"]), result="error %r" % e, rip=True)
                    log(traceback.format_exc())
        pi["t"] = round(time.time() - t1, 1)
        if new is not None:
            route = new
            ctx["fr"] = ctx.pop("fr_next")
            ctx["C"] = cleanup.NetCtx(R, ctx["fr"])
            info["accepted"] += 1
        info["pairs"].append(pi)
        log("  ribbon %s: %s (coupled %s -> %s mm, length %s -> %s, vias %s -> %s, gap %s %s, %.0fs)%s" % (
            pi.get("pair"), pi.get("result"), pi.get("coupled0"), pi.get("coupled1"), pi.get("len0"), pi.get("len1"),
            pi.get("vias0"), pi.get("vias1"), pi.get("gap"), pi.get("gap_src"), pi["t"],
            (" [corridor, victims %s]" % pi.get("victims", [])) if pi.get("rip") else ""))
    if info["accepted"]:
        viol1 = len(geomcheck.check(R, route))
        info.update(viol0=viol0, viol1=viol1)
        if viol1 > viol0:
            log("pair ribbon: geomcheck %d > %d: everything undone" % (viol1, viol0))
            info["undone"] = "geomcheck"
            return route0, info
    info.update(searches=work.searches, expansions=work.exp, t=round(time.time() - t0, 1))
    log("pair ribbon: %d / %d pairs re-routed as ribbons (%.0fs)" % (info["accepted"], len(pairs), info["t"]))
    return route, info


def main():
    import argparse
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from router import Router
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("route"); ap.add_argument("setup"); ap.add_argument("out")
    ap.add_argument("--extract", default=None)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--pairs", default=None, help="comma separated net names")
    a = ap.parse_args()
    if a.deterministic:
        determ.enable()
    bd = json.load(open(a.extract or _paths().extract_json(a.board)))
    su = json.load(open(a.setup))
    if a.pairs:
        su["pair_ribbon_nets"] = a.pairs.split(",")
    R = Router(bd, su, log=lambda s: None, seed=0)
    rt = json.load(open(a.route))
    new, info = run(R, rt, su, log=print)
    json.dump(new, open(a.out, "w"))
    json.dump(info, open(a.out + ".info.json", "w"), indent=1, default=str)


def _paths():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths
    return paths


if __name__ == "__main__":
    main()
