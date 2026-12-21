"""octipf.py - discrete PathFinder on a shared exact-offset window graph (ideas100 I028 follow-up = A12 proper).

Prototype, standalone, not used by the flow.  The research notes (not included) have the
measurements.

octigraph.py builds the exact-offset octilinear graph lazily per net.  Its soft-overlap PathFinder diverged: the
other nets' copper was a continuous penalty (pen x length inside the clearance zone), so "overlap a bit" was always
cheaper than the detour.  Here:

  * ONE line set per window, shared by all nets: the union of every window net's exact-offset lines (support lines
    of the fixed obstacles at each net's exact distance, foot-pruned; via nodes; edge lines), plus G02 lanes at the
    exact pair pitch next to every candidate route found so far (an "epoch" rebuilds the line set with the lanes of
    the routes found since).  Per net, the lines through its own join points are added (octigraph's EXT_PT).
    Nodes are line crossings, so an edge (two consecutive crossings) or a via node is the same resource for every
    net.
  * DISCRETE conflicts: graph edge / via node r of net n and resource r' of net m conflict iff closer than their exact
    pair clearance (the geomcheck limits: track-track, track-via incl. hole clearance, via-via incl. hole-to-hole).
    The table is filled lazily: each search evaluates its candidate edges against the resources the other nets
    occupy (numba, exact segment distance), and the iteration-end check finds every conflicting pair.
  * True PathFinder costs: edge cost = length + HIST_W * h(r) + pres * sum over conflicting occupied r' (1 + h(r')).
    A conflict costs at least pres however shallow it is; pres grows every iteration; h(r) grows for every resource
    in a conflict at the end of an iteration (both sides).
  * Optional MILP close: all complete candidate routes per net (every iteration's), pairwise exact conflicts between
    candidates of different nets, maximise the number of nets with a conflict-free route (scipy HiGHS).

The fixed copper (everything that is not a routed window net) and the other nets' pads are hard (gridless.Space), as
in octigraph.connect.
"""
import math, time

import numpy as np
import shapely
import shapely.ops
from numba import njit

import gridless as GL
import octigraph as OG

PRES0 = 1.0          # present cost (mm) per conflicting occupied resource, first iteration
PRES_MUL = 1.6       # ... x per iteration
HIST_W = 0.6         # history cost (mm) per conflict hit of the resource itself
HIST_PART = 1.0      # history weight on the conflicting partner: pres * (1 + HIST_PART * h(r'))
VCOST = 3.0          # via cost (mm)
MAXEXP_PF = 20000    # A* expansions per search
QR = 1e4             # resource keys: coordinates rounded to 0.1 um
CTOL = 1e-7          # conflict iff distance < limit - CTOL
EPOCH = 1            # rebuild the shared line set with the candidates' lanes every EPOCH iterations (0: never)
LANES = True
MAXCAND = 40         # candidates kept per net for the MILP
CMODE = "edge"       # conflict cost of a candidate edge: "edge" = binary (in conflict or not, x max(1, len / LREF));
                     # "pair" = sum over every conflicting partner resource (granularity-dependent: floods the A*)
LREF = 0.1           # mm
HARD_FALLBACK = True # a net whose costed search fails is routed with the others' copper hard (rip-up)
HW_PF = 2.0          # heuristic weight of the PathFinder searches (octigraph.HW)
FIELD_K = 10.0       # heuristic field: the other nets' occupied clearance zones cost pres * FIELD_K per mm
                     # (about one conflicting graph edge per 0.05 mm: the field then tracks the true conflict cost)


# ---------------------------------------------------------------------------------------------- geometry kernels
@njit(cache=True)
def _pt_seg(px, py, ax, ay, bx, by):
    dx = bx - ax; dy = by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / L2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


@njit(cache=True)
def _seg_seg(ax, ay, bx, by, cx, cy, dx, dy):
    # proper / touching intersection -> 0
    d1x = bx - ax; d1y = by - ay; d2x = dx - cx; d2y = dy - cy
    den = d1x * d2y - d1y * d2x
    if den != 0.0:
        t = ((cx - ax) * d2y - (cy - ay) * d2x) / den
        u = ((cx - ax) * d1y - (cy - ay) * d1x) / den
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return 0.0
    m = _pt_seg(ax, ay, cx, cy, dx, dy)
    m = min(m, _pt_seg(bx, by, cx, cy, dx, dy))
    m = min(m, _pt_seg(cx, cy, ax, ay, bx, by))
    m = min(m, _pt_seg(dx, dy, ax, ay, bx, by))
    return m


@njit(cache=True)
def _edge_cost(A, B, P0, P1, thr, wt, VP, vthr, vwt, tol):
    """per candidate edge A[k] -> B[k]: (sum of wt over occupied segments within thr, count) + same for vias."""
    n = A.shape[0]
    out = np.zeros(n); cnt = np.zeros(n, np.int64)
    for k in range(n):
        ax = A[k, 0]; ay = A[k, 1]; bx = B[k, 0]; by = B[k, 1]
        x0 = min(ax, bx); x1 = max(ax, bx); y0 = min(ay, by); y1 = max(ay, by)
        for j in range(P0.shape[0]):
            t = thr[j]
            if min(P0[j, 0], P1[j, 0]) > x1 + t or max(P0[j, 0], P1[j, 0]) < x0 - t:
                continue
            if min(P0[j, 1], P1[j, 1]) > y1 + t or max(P0[j, 1], P1[j, 1]) < y0 - t:
                continue
            if _seg_seg(ax, ay, bx, by, P0[j, 0], P0[j, 1], P1[j, 0], P1[j, 1]) < t - tol:
                out[k] += wt[j]; cnt[k] += 1
        for j in range(VP.shape[0]):
            t = vthr[j]
            if VP[j, 0] > x1 + t or VP[j, 0] < x0 - t or VP[j, 1] > y1 + t or VP[j, 1] < y0 - t:
                continue
            if _pt_seg(VP[j, 0], VP[j, 1], ax, ay, bx, by) < t - tol:
                out[k] += vwt[j]; cnt[k] += 1
    return out, cnt


@njit(cache=True)
def _via_cost(x, y, P0, P1, thr, wt, VP, vthr, vwt, tol):
    s = 0.0; c = 0
    for j in range(P0.shape[0]):
        if _pt_seg(x, y, P0[j, 0], P0[j, 1], P1[j, 0], P1[j, 1]) < thr[j] - tol:
            s += wt[j]; c += 1
    for j in range(VP.shape[0]):
        if math.hypot(x - VP[j, 0], y - VP[j, 1]) < vthr[j] - tol:
            s += vwt[j]; c += 1
    return s, c


# ---------------------------------------------------------------------------------------------- limits
class Rules:
    """exact pair limits (geomcheck / gridless.Space formulas)."""

    def __init__(self, R, widths):
        self.R = R
        self.w = dict(widths)
        self.VD, self.VDR = R.VIA_D, R.VIA_DRILL

    def c(self, n, m):
        return max(self.R.clr(n), self.R.clr(m))

    def tt(self, n, m):                       # track n - track m (centre lines)
        return self.w[n] / 2 + self.w[m] / 2 + self.c(n, m)

    def tv(self, n, m):                       # track n - via m (centre)
        R = self.R
        return max(self.VD / 2 + self.c(n, m), self.VDR / 2 + R.HOLE_CLR) + self.w[n] / 2

    def vt(self, n, m):                       # via n - track m
        return self.tv(m, n)

    def vv(self, n, m):
        R = self.R; VD, VDR = self.VD, self.VDR; c = self.c(n, m)
        return max(VD + c, VDR / 2 + R.HOLE_CLR + VD / 2, VDR + R.H2H)


# ---------------------------------------------------------------------------------------------- routes
class Route:
    """one complete route of a net: copper + its graph resources (edges per layer, via nodes)."""

    def __init__(self, net, segs, vias, E, V, length):
        self.net = net
        self.segs, self.vias = segs, vias
        self.E = np.asarray(E, float).reshape(-1, 5)        # li, x0, y0, x1, y1
        self.V = np.asarray(V, float).reshape(-1, 2)
        self.length = length
        self.ekeys = [_ekey(e) for e in self.E]
        self.vkeys = [_vkey(v) for v in self.V]
        self.sig = (tuple(sorted(self.ekeys)), tuple(sorted(self.vkeys)))


def _ekey(e):
    li, x0, y0, x1, y1 = e
    a = (round(x0 * QR), round(y0 * QR)); b = (round(x1 * QR), round(y1 * QR))
    if b < a:
        a, b = b, a
    return (int(li),) + a + b


def _vkey(v):
    return ("v", round(v[0] * QR), round(v[1] * QR))


@njit(cache=True)
def _pairs_ss(A0, A1, B0, B1, thr, tol):
    out = []
    for i in range(A0.shape[0]):
        x0 = min(A0[i, 0], A1[i, 0]) - thr; x1 = max(A0[i, 0], A1[i, 0]) + thr
        y0 = min(A0[i, 1], A1[i, 1]) - thr; y1 = max(A0[i, 1], A1[i, 1]) + thr
        for j in range(B0.shape[0]):
            if min(B0[j, 0], B1[j, 0]) > x1 or max(B0[j, 0], B1[j, 0]) < x0:
                continue
            if min(B0[j, 1], B1[j, 1]) > y1 or max(B0[j, 1], B1[j, 1]) < y0:
                continue
            if _seg_seg(A0[i, 0], A0[i, 1], A1[i, 0], A1[i, 1], B0[j, 0], B0[j, 1], B1[j, 0], B1[j, 1]) < thr - tol:
                out.append((i, j))
    return out


def route_conflicts(ru, rv, rules):
    """exact conflicting resource pairs between two routes of different nets: [(key_u, key_v)]."""
    n, m = ru.net, rv.net
    out = []
    if not routes_conflict(ru, rv, rules):
        return out
    if len(ru.E) and len(rv.E):
        thr = rules.tt(n, m)
        for li in set(ru.E[:, 0].astype(int).tolist()) & set(rv.E[:, 0].astype(int).tolist()):
            iu = np.nonzero(ru.E[:, 0] == li)[0]; iv = np.nonzero(rv.E[:, 0] == li)[0]
            for i, j in _pairs_ss(np.ascontiguousarray(ru.E[iu, 1:3]), np.ascontiguousarray(ru.E[iu, 3:5]),
                                  np.ascontiguousarray(rv.E[iv, 1:3]), np.ascontiguousarray(rv.E[iv, 3:5]), thr, CTOL):
                out.append((ru.ekeys[iu[i]], rv.ekeys[iv[j]]))
    # vias of one against tracks of the other, via-via
    for (ra, rb, flip) in ((ru, rv, False), (rv, ru, True)):
        if len(rb.V) and len(ra.E):
            t = rules.tv(ra.net, rb.net)
            for j, q in enumerate(rb.V):
                for k, e in enumerate(ra.E):
                    if _pt_seg(q[0], q[1], e[1], e[2], e[3], e[4]) < t - CTOL:
                        p = (ra.ekeys[k], rb.vkeys[j])
                        out.append(p[::-1] if flip else p)
    if len(ru.V) and len(rv.V):
        t = rules.vv(n, m)
        for i, p in enumerate(ru.V):
            for j, q in enumerate(rv.V):
                if math.hypot(p[0] - q[0], p[1] - q[1]) < t - CTOL:
                    out.append((ru.vkeys[i], rv.vkeys[j]))
    return out


def routes_conflict(ru, rv, rules):
    """fast yes / no (vectorised): do two routes of different nets conflict?"""
    n, m = ru.net, rv.net
    if len(ru.E) and len(rv.E):
        thr = rules.tt(n, m)
        for li in set(ru.E[:, 0].astype(int).tolist()) & set(rv.E[:, 0].astype(int).tolist()):
            iu = ru.E[:, 0] == li; iv = rv.E[:, 0] == li
            Bv0 = np.ascontiguousarray(rv.E[iv, 1:3]); Bv1 = np.ascontiguousarray(rv.E[iv, 3:5])
            o, c = _edge_cost(np.ascontiguousarray(ru.E[iu, 1:3]), np.ascontiguousarray(ru.E[iu, 3:5]), Bv0, Bv1,
                              np.full(len(Bv0), thr), np.ones(len(Bv0)), np.zeros((0, 2)), np.zeros(0), np.zeros(0), CTOL)
            if c.any():
                return True
    for (ra, rb) in ((ru, rv), (rv, ru)):
        if len(rb.V) and len(ra.E):
            t = rules.tv(ra.net, rb.net)
            o, c = _edge_cost(np.ascontiguousarray(ra.E[:, 1:3]), np.ascontiguousarray(ra.E[:, 3:5]), np.zeros((0, 2)),
                              np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.ascontiguousarray(rb.V),
                              np.full(len(rb.V), t), np.ones(len(rb.V)), CTOL)
            if c.any():
                return True
    if len(ru.V) and len(rv.V):
        t = rules.vv(n, m)
        d = np.hypot(ru.V[:, None, 0] - rv.V[None, :, 0], ru.V[:, None, 1] - rv.V[None, :, 1])
        if (d < t - CTOL).any():
            return True
    return False


# ---------------------------------------------------------------------------------------------- the solver
class _NetGraph(OG.Graph):
    """octigraph.Graph with a given line set (the shared window lines + the net's own join-point lines)."""

    def __init__(self, sp, lines):
        self.sp = sp
        bx0, by0, bx1, by1 = sp.box
        self.smax = math.hypot(bx1 - bx0, by1 - by0) + 1.0
        self.lines = lines
        self._via = {}


def _ls_arrays(L):
    """LineSet -> per family (c, t0, t1) arrays."""
    return [(L.C[L.off[f]:L.off[f + 1]], L.T0[L.off[f]:L.off[f + 1]], L.T1[L.off[f]:L.off[f + 1]]) for f in range(4)]


class PF:
    """discrete PathFinder among `nets` on one shared exact-offset graph.

    R: Router (true rules); fixed: route dict of every copper item that stays (other nets AND the nets' own
    pieces that are not rerouted); widths: net -> track width; box: the shared graph's box; hard: net -> gridless
    hard obstacles (e.g. region confinement); isl_filter(net, islands) -> islands to join (default: those with
    pads)."""

    def __init__(self, R, fixed, nets, widths, box, hard=None, isl_filter=None, log=print, islands_fn=None):
        import exactroute as X
        self.R, self.nets, self.box, self.log = R, list(nets), tuple(box), log
        self.widths = dict(widths)
        self.rules = Rules(R, widths)
        self.hard = hard or {}
        self.X = X
        self.islands_fn = islands_fn or X.islands
        self.work = X.Work()
        self.sp, self.isl, self.pts, self.others = {}, {}, {}, {}
        self.todo = []
        t0 = time.time()
        for n in self.nets:
            own_s = [s for s in fixed["segments"] if s["net"] == n]
            own_v = [v for v in fixed["vias"] if v["net"] == n]
            isl = [I for I in self.islands_fn(R, n, own_s, own_v) if I.pads]
            if isl_filter is not None:
                isl = isl_filter(n, isl)
            self.isl[n] = isl
            if len(isl) <= 1:
                continue
            others = dict(segments=[s for s in fixed["segments"] if s["net"] != n],
                          vias=[v for v in fixed["vias"] if v["net"] != n])
            sp = GL.Space(R, others, n, self.widths[n], self.box, self.hard.get(n, ()))
            self.sp[n] = sp
            self.others[n] = others
            self.pts[n] = [np.concatenate([GL._island_points(sp, I, li) for I in isl] or [np.zeros((0, 2))])
                           for li in range(sp.NL)]
            self.todo.append(n)
        self.t_space = time.time() - t0
        # base shared lines: union of every net's exact-offset lines (its obstacles at its distances)
        t0 = time.time()
        self.NL = len(R.g.layers)
        base = [[[] for _ in range(4)] for _ in range(self.NL)]
        for n in self.todo:
            sp = self.sp[n]
            tsg = [[sg for I in self.isl[n] for sg in GL._island_segs(sp, I, li)] for li in range(sp.NL)]
            G = OG.Graph(sp, n, self.widths[n], self.pts[n], [np.zeros((0, 2))] * sp.NL, tsg)
            for li in range(self.NL):
                for f, (c, a, b) in enumerate(_ls_arrays(G.lines[li])):
                    base[li][f].append(np.stack([c, a, b], axis=1))
        self.base = base
        self.lanes = [[[] for _ in range(4)] for _ in range(self.NL)]
        self.lane_src = set()
        self.t_lines = time.time() - t0
        self.graphs = {}
        self.hist = {}
        self.cur = {}                 # net -> Route
        self.cands = {n: {} for n in self.todo}   # net -> sig -> Route
        self.iters = []
        self._rebuild()

    # -------------------------------------------------------------------------------- graph
    def _rebuild(self):
        self.graphs = {}
        self.nlines = 0
        shared = []
        for li in range(self.NL):
            LS = OG.LineSet()
            for f in range(4):
                for A in self.base[li][f] + self.lanes[li][f]:
                    if len(A):
                        LS.add_arr(f, A[:, 0], A[:, 1], A[:, 2])
            shared.append(_ls_arrays(LS.build()))
        self.nshared = sum(len(c) for sh in shared for (c, a, b) in sh)
        for n in self.todo:
            sp = self.sp[n]
            lines = []
            for li in range(self.NL):
                LS = OG.LineSet()
                for f, (c, a, b) in enumerate(shared[li]):
                    LS.add_arr(f, c, a, b)
                OG._point_lines(LS, self.pts[n][li], OG.EXT_PT)
                lines.append(LS.build())
            self.graphs[n] = _NetGraph(sp, lines)
            self.nlines = max(self.nlines, sum(L.n for L in lines))

    def add_lanes(self, routes):
        """G02 lanes: support lines at the exact pair pitch next to each route's copper, for every width class."""
        if not LANES:
            return 0
        k = 0
        classes = sorted({(round(self.widths[n], 6), round(self.R.clr(n), 6)) for n in self.todo})
        for r in routes:
            if r.sig in self.lane_src:
                continue
            self.lane_src.add(r.sig)
            LS = OG.LineSet()
            wm = self.widths[r.net]; cm = self.R.clr(r.net)
            for (wn, cn) in classes:
                c = max(cn, cm)
                pitchn = wn + cn
                for s in r.segs:
                    G = LineString_(s)
                    OG._support_lines(LS, G, wm / 2 + c + wn / 2, OG.EXT, 0, pitchn, edges=False)
                for v in r.vias:
                    D = max(v["d"] / 2 + c, v["drill"] / 2 + self.R.HOLE_CLR) + wn / 2
                    OG._support_lines(LS, shapely.Point(v["x"], v["y"]), D, OG.EXT, 0, 0.0, edges=False)
            LS.build(None)
            for li in range(self.NL):
                for f, (c_, a_, b_) in enumerate(_ls_arrays(LS)):
                    if len(c_):
                        self.lanes[li][f].append(np.stack([c_, a_, b_], axis=1))
            k += 1
        return k

    # -------------------------------------------------------------------------------- occupancy / costs
    def _occ(self, n, pres):
        """arrays of the other nets' occupied resources with net n's exact limits and PathFinder weights."""
        rl = self.rules
        segs = [[] for _ in range(self.NL)]
        vias = []
        for m, r in self.cur.items():
            if m == n or r is None:
                continue
            for e, k in zip(r.E, r.ekeys):
                h = self.hist.get(k, 0.0)
                segs[int(e[0])].append((e[1], e[2], e[3], e[4], rl.tt(n, m), rl.vt(n, m), pres * (1 + HIST_PART * h)))
            for q, k in zip(r.V, r.vkeys):
                h = self.hist.get(k, 0.0)
                vias.append((q[0], q[1], rl.tv(n, m), rl.vv(n, m), pres * (1 + HIST_PART * h)))
        occ = []
        for li in range(self.NL):
            A = np.asarray(segs[li], float).reshape(-1, 7)
            occ.append((np.ascontiguousarray(A[:, 0:2]), np.ascontiguousarray(A[:, 2:4]), np.ascontiguousarray(A[:, 4]),
                        np.ascontiguousarray(A[:, 5]), np.ascontiguousarray(A[:, 6])))
        V = np.asarray(vias, float).reshape(-1, 5)
        allseg = [np.concatenate([o[0] for o in occ]), np.concatenate([o[1] for o in occ]),
                  np.concatenate([o[3] for o in occ]), np.concatenate([o[4] for o in occ])]
        return occ, (np.ascontiguousarray(V[:, 0:2]), np.ascontiguousarray(V[:, 2]), np.ascontiguousarray(V[:, 3]),
                     np.ascontiguousarray(V[:, 4])), [np.ascontiguousarray(a) for a in allseg]

    def _route(self, n, pres, maxexp=MAXEXP_PF, free=False, hard_others=False):
        """route net n (join all its islands) with the PathFinder costs (free: no costs at all, the fallback that
        keeps every net routed; hard_others: no costs, the other nets' current copper hard = a conflict-free
        rip-up route).  Returns a Route or None."""
        X = self.X
        sp = self.sp[n]; G = self.graphs[n]; w = self.widths[n]
        if hard_others:
            o = self.others[n]
            extra_s = [s_ for m, r in self.cur.items() if m != n and r is not None for s_ in r.segs]
            extra_v = [v_ for m, r in self.cur.items() if m != n and r is not None for v_ in r.vias]
            sp = GL.Space(self.R, dict(segments=o["segments"] + extra_s, vias=o["vias"] + extra_v), n, w, self.box,
                          self.hard.get(n, ()))
            G = _NetGraph(sp, G.lines)
            free = True
        if free:
            saved = self.cur; self.cur = {}
        try:
            occ, (VP, VT, VV, VW), (AP0, AP1, AVT, AW) = self._occ(n, pres)
            fs = self._fsoft(n, sp, pres) if FIELD_K > 0 else None
        finally:
            if free:
                self.cur = saved
        hist = {} if free else self.hist

        def epen(li, A, Bq):
            P0, P1, thr, _, wt = occ[li]
            o, _c = _edge_cost(np.ascontiguousarray(A, dtype=float), np.ascontiguousarray(Bq, dtype=float), P0, P1, thr,
                               wt, VP, VT, VW, CTOL)
            if CMODE == "edge":
                # the candidate edge is in conflict or not: mean partner weight x max(1, length / LREF)
                L_ = np.hypot(Bq[:, 0] - A[:, 0], Bq[:, 1] - A[:, 1])
                o = np.where(_c > 0, o / np.maximum(_c, 1) * np.maximum(1.0, L_ / LREF), 0.0)
            if hist:
                for k in range(len(A)):
                    h = hist.get(_ekey((li, A[k, 0], A[k, 1], Bq[k, 0], Bq[k, 1])))
                    if h:
                        o[k] += HIST_W * h
            return o

        def vpen(x, y):
            s, _c = _via_cost(x, y, AP0, AP1, AVT, AW, VP, VV, VW, CTOL)
            if CMODE == "edge" and _c > 0:
                s = s / _c
            h = hist.get(_vkey((x, y)))
            return s + (HIST_W * h if h else 0.0)

        nosoft = GL.Soft(sp, ())
        isl_work = list(self.isl[n])
        new_s, new_v, E, V = [], [], [], []
        while len(isl_work) > 1:
            si = max(range(len(isl_work)), key=lambda k: (len(isl_work[k].pads), -k))
            S = isl_work[si]
            T = [I for k, I in enumerate(isl_work) if k != si]
            src = [GL._island_points(sp, S, li) for li in range(sp.NL)]
            tgt = [np.concatenate([GL._island_points(sp, I, li) for I in T] or [np.zeros((0, 2))]) for li in range(sp.NL)]
            tsg = [[sg for I in T for sg in GL._island_segs(sp, I, li)] for li in range(sp.NL)]
            if not any(len(q) for q in src) or not (any(len(q) for q in tgt) or any(tsg)):
                return None
            self.work.searches += 1
            hw0 = OG.HW; OG.HW = HW_PF
            try:
                path = OG.search(G, nosoft, src, tgt, tsg, VCOST, self.work, epen=epen, vpen=vpen, maxexp=maxexp, fsoft=fs)
            finally:
                OG.HW = hw0
            self.last_exp = OG.LAST.get("nexp", 0)
            if path is None:
                return None
            end_l, end_p = path[-1]
            reached = None
            for t, I in enumerate(T):
                if GL._on_island(sp, I, end_l, end_p):
                    reached = t; break
            if reached is None:
                return None
            for (l0, p0), (l1, p1) in zip(path, path[1:]):
                if l0 != l1:
                    V.append(p1)
                elif p0 != p1:
                    E.append((l0, p0[0], p0[1], p1[0], p1[1]))
            segs, vias = OG._copper(self.R, sp, n, w, path)
            new_s += segs; new_v += vias
            M = X.Island()
            R_ = T[reached]
            M.pads = S.pads + R_.pads; M.segs = S.segs + R_.segs + segs; M.vias = S.vias + R_.vias + vias
            isl_work = [M] + [I for I in T if I is not R_]
        L = sum(math.dist(s["a"], s["b"]) for s in new_s)
        return Route(n, new_s, new_v, E, V, L)

    def _fsoft(self, n, sp, pres):
        """the other nets' occupied clearance zones as soft regions for the heuristic field (octigraph._field)."""
        rl = self.rules
        per = [[] for _ in range(self.NL)]
        for m, r in self.cur.items():
            if m == n or r is None:
                continue
            for e in r.E:
                a = (e[1], e[2]); b = (e[3], e[4])
                G = shapely.LineString([a, b]) if a != b else shapely.Point(a)
                per[int(e[0])].append(G.buffer(rl.tt(n, m), quad_segs=2))
            for q in r.V:
                B = shapely.Point(q[0], q[1]).buffer(rl.tv(n, m), quad_segs=2)
                for li in range(self.NL):
                    per[li].append(B)

        class _F:
            pass
        f = _F()
        f.g = []
        for li in range(self.NL):
            f.g.append([(shapely.union_all(per[li]), pres * FIELD_K, None)] if per[li] else [])
        f.any = any(f.g)
        return f

    # -------------------------------------------------------------------------------- iteration bookkeeping
    def conflicts(self):
        """pairs of nets in conflict, and the conflicting resource keys."""
        pairs, keys = set(), []
        nets = [n for n in self.todo if self.cur.get(n) is not None]
        for i, n in enumerate(nets):
            for m in nets[i + 1:]:
                cf = route_conflicts(self.cur[n], self.cur[m], self.rules)
                if cf:
                    pairs.add((n, m))
                    for a, b in cf:
                        keys.append(a); keys.append(b)
        return pairs, keys

    def run(self, budget_s, iters=50, t_start=None, order=None, stall=8, milp=True):
        t0 = t_start if t_start is not None else time.time()
        deadline = t0 + budget_s
        order = list(order) if order else list(self.todo)
        order = [n for n in order if n in self.todo]
        pres = PRES0
        failed = set()
        best = None
        redo = list(order)
        last_epoch = 0
        for it in range(iters):
            if time.time() > deadline:
                break
            for n in redo:
                if time.time() > deadline:
                    break
                old = self.cur.pop(n, None)
                r = self._route(n, pres)
                if r is None and HARD_FALLBACK:
                    r = self._route(n, 0.0, hard_others=True)
                    self.log("     %s: no costed route, hard rip-up fallback %s" % (n, "ok" if r is not None else "failed"))
                if r is None:
                    self.log("     %s: no route (%d expansions)%s" % (n, getattr(self, "last_exp", -1), "" if old else ", free fallback"))
                    if old is None:
                        r = self._route(n, 0.0, free=True)
                        if r is not None:
                            self.cur[n] = r
                            self.cands[n].setdefault(r.sig, r)
                            continue
                    if old is not None:
                        self.cur[n] = old         # PathFinder keeps a route (its conflicts stay counted)
                    else:
                        failed.add(n)
                    continue
                failed.discard(n)
                self.cur[n] = r
                cd = self.cands[n]
                if r.sig not in cd and len(cd) < MAXCAND:
                    cd[r.sig] = r
            pairs, keys = self.conflicts()
            for k in keys:
                self.hist[k] = self.hist.get(k, 0.0) + 1.0
            bad = {x for p in pairs for x in p} | failed | {n for n in self.todo if n not in self.cur}
            clean = [n for n in self.todo if n not in bad]
            rec = dict(it=it, clean=len(clean), pairs=len(pairs), conf=len(keys) // 2, failed=sorted(failed),
                       pres=round(pres, 3), t=round(time.time() - t0, 1), lines=self.nlines)
            self.iters.append(rec)
            self.log("   pf it %d: clean %d / %d, conflicting net pairs %d, resource conflicts %d, failed %d, pres %.2f, lines %d, %.0fs"
                     % (it, len(clean), len(self.todo), len(pairs), len(keys) // 2, len(failed), pres, self.nlines,
                        time.time() - t0))
            if best is None or len(clean) > best[0] or (len(clean) == best[0] and len(keys) < best[1]):
                best = (len(clean), len(keys), dict(self.cur), it)
            if not bad:
                break
            if it - best[3] >= stall:
                break
            pres *= PRES_MUL
            redo = [n for n in order if n in bad]
            if EPOCH and it + 1 - last_epoch >= EPOCH and time.time() < deadline:
                k = self.add_lanes([r for d in self.cands.values() for r in d.values()])
                if k:
                    self._rebuild()
                last_epoch = it + 1
        self.best = best
        sel = None
        if milp and best is not None and best[0] < len(self.todo):
            sel = self.milp(time_limit=max(5.0, min(60.0, deadline + 30 - time.time())))
        return best, sel

    # -------------------------------------------------------------------------------- MILP close
    def milp(self, time_limit=30.0):
        """pick at most one candidate route per net, no two in conflict, max the number of nets (ties: length)."""
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import lil_matrix
        C = [(n, r) for n in self.todo for r in self.cands[n].values()]
        if not C:
            return None
        t0 = time.time()
        conf = []
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                if C[i][0] != C[j][0] and routes_conflict(C[i][1], C[j][1], self.rules):
                    conf.append((i, j))
        nn = {n: k for k, n in enumerate(self.todo)}
        Lmax = max(r.length for _, r in C) + 1.0
        c = np.array([-(1.0 - 1e-3 * r.length / Lmax) for _, r in C])
        A = lil_matrix((len(self.todo) + len(conf), len(C)))
        for k, (n, r) in enumerate(C):
            A[nn[n], k] = 1
        for q, (i, j) in enumerate(conf):
            A[len(self.todo) + q, i] = 1; A[len(self.todo) + q, j] = 1
        res = milp(c, constraints=LinearConstraint(A.tocsr(), -np.inf, 1), integrality=np.ones(len(C)),
                   bounds=Bounds(0, 1), options=dict(time_limit=time_limit))
        if res.x is None:
            return None
        pick = {C[k][0]: C[k][1] for k in range(len(C)) if res.x[k] > 0.5}
        self.milp_info = dict(cands=len(C), conflicts=len(conf), picked=len(pick), t=round(time.time() - t0, 1),
                              status=int(res.status))
        self.log("   milp: %d candidates, %d conflicting pairs -> %d nets clean (%.1fs)" % (len(C), len(conf), len(pick), time.time() - t0))
        return pick


def LineString_(s):
    from shapely.geometry import LineString, Point
    return LineString([s["a"], s["b"]]) if tuple(s["a"]) != tuple(s["b"]) else Point(s["a"])
