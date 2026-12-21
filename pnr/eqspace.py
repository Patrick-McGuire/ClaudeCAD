"""eqspace.py - ideas100 I067: spacing equalisation LP on legal copper (post-legal, topology fixed).

Opt-in only: used by pnr/qpolish.py's `eqspace` pass; nothing in the flow imports it.

Legal copper is often packed at exact clearance even where its channel has room (the router hugs obstacles, gridless
re-routes wrap them).  This pass spreads it: with the routing topology fixed (every segment keeps its direction, pads
and vias never move, nothing crosses), it moves the free vertices of signal tracks so that each segment's clearance
slack to its neighbours is as large and as even as the channel allows.

Per cluster of tight segments (slack < cap, single-link 1.5 mm, box = bbox + pad) a pnr/legalgeom.Model is built:
movable = segments of eligible signal nets with an end in the box; fixed = everything else (pour stubs, diff pairs,
vias, pads, other copper = obstacles).  Then a sequential LP (HiGHS, scipy.optimize.linprog), one 2-D LP per round:

  variables   dx, dy per free vertex (trust region |d| <= T), |d| L1 aux, z_e per movable edge, t_k per pair
  hard        every pair (edge-obstacle, edge-edge within D + cap + reach) keeps its required centreline distance
              (linearised at the closest points; side = current geometry): d_k + n.(dp) >= D_k + margin
  slack       t_k <= d_k + n.(dp) - D_k, t_k <= cap;  z_e <= t_k for every pair of e, z_e <= cap
  directions  perp_e . (b - a) = 0 (the segment keeps its direction: 0/45/90 stays 0/45/90) and
              u_e . (b - a) >= min(L_e, minlen) (no flip; no new piece shorter than minlen = no new jog)
  objective   max  sum_e L_e z_e  (max-min slack per segment: a track between two obstacles centres itself)
                 + w_pair sum_k ov_k t_k  (secondary: parallel overlap-weighted pair slack)
                 - lam * length - mu * L1 displacement

Rounds repeat (re-linearised) until the true objective stops improving; a round that creates an exact violation in the
model halves T and is undone.  The result is a cluster move: accepted by qpolish's per-move gate (exact local check,
islands, fill-model pour guard), plus: no crossing added, no new bends / jogs / corners / bad entries / non-octilinear
length, length increase <= max(len_abs, len_rel x moved length), and the moved segments' capped slack sum must grow.
"""
import collections
import math
import os
import time

import numpy as np
import scipy.sparse as sp
import shapely
from scipy.optimize import linprog
from shapely.geometry import LineString, Point

import legalgeom as LG

BIG_T = 1e9


def _overlap(A, B, P, Q):
    """length of segment P-Q's projection onto A-B that falls on A-B (parallel overlap), + 0.05."""
    d = B - A
    L = float(np.hypot(*d))
    if L < 1e-9:
        return 0.05
    u = d / L
    p, q = float((P - A) @ u), float((Q - A) @ u)
    lo, hi = max(0.0, min(p, q)), min(L, max(p, q))
    return max(0.0, hi - lo) + 0.05


class EqLP:
    def __init__(self, M, cap, T=0.03, lam=0.2, mu=0.01, w_pair=0.1, minlen=0.3, margin=0.001, reach=0.05, pareto=True):
        self.M, self.cap, self.T, self.lam, self.mu = M, cap, T, lam, mu
        self.w_pair, self.minlen, self.margin, self.reach = w_pair, minlen, margin, reach
        self.pareto = pareto
        self.cap2 = 2.0 * cap
        M.margin = margin
        for e, (a, b) in enumerate(M.E):           # fixed directions = the input directions
            d = M.V[b] - M.V[a]
            L = math.hypot(*d)
            if L > 1e-7:
                M.edir[e] = d / L
        self.mov_e = np.array([e for e, (a, b) in enumerate(M.E) if M.free[a] or M.free[b]], dtype=np.int64)
        self.L0 = [float(np.hypot(*(M.V[b] - M.V[a]))) for a, b in M.E]

    def pairs(self):
        return self.M.pairs(reach=max(self.cap, self.cap2 if self.pareto else 0.0) + 3 * self.T + self.reach)

    def true_obj(self, pr):
        """(sum_e L_e min(cap, min slack of e), violating pairs, worst deficit) of the current geometry."""
        M = self.M
        PE, PO, PD, ME1, ME2, MD = pr
        d1, _, _, d2, _, _ = LG.pair_dists(M.V, M.E, M.OP, M.OQ, PE, PO, ME1, ME2)
        z = {e: self.cap2 for e in range(len(M.E))}        # every model edge (pinned ones too: Pareto guard), <= cap2
        for k in range(len(PE)):
            e = int(PE[k])
            z[e] = min(z[e], d1[k] - PD[k])
        for k in range(len(ME1)):
            sl = d2[k] - MD[k]
            for e in (int(ME1[k]), int(ME2[k])):
                z[e] = min(z[e], sl)
        obj = sum(self.L0[e] * min(z[e], self.cap) for e in z)
        viol = int(np.sum(PD - d1 > 2e-4) + np.sum(MD - d2 > 2e-4))
        return obj, viol, z

    def round(self, pr, T):
        M = self.M
        PE, PO, PD, ME1, ME2, MD = pr
        d1, s1, t1, d2, s2, t2 = LG.pair_dists(M.V, M.E, M.OP, M.OQ, PE, PO, ME1, ME2)
        fv = np.flatnonzero(M.free)
        fi = -np.ones(len(M.V), dtype=np.int64)
        fi[fv] = np.arange(len(fv))
        nf = len(fv)
        # columns: [0, 2nf) d; [2nf, 4nf) L1 aux; then z (per edge in a variable pair) and t (per variable pair)
        aux = []            # ("z", edge) / ("t", overlap weight) per column from 4 nf on
        ez = {}             # edge -> z column
        rows, cols, vals, rhs = [], [], [], []
        r = 0
        zcur = {}           # edge -> its current min slack (all its pairs)
        zconst = {}         # edge -> min slack of its constant pairs (both sides pinned)

        def zcol(e):
            if e not in ez:
                ez[e] = 4 * nf + len(aux)
                aux.append(("z", e))
            return ez[e]
        cap = self.cap
        m = self.margin
        # keep-floor (I067): no edge's min slack may fall below min(its current min slack, cap2); so copper with room
        # above the cap is never pulled closer than it was (beyond cap2), only spread copper below it
        zfull = collections.defaultdict(lambda: BIG_T)
        for k in range(len(PE)):
            e = int(PE[k]); zfull[e] = min(zfull[e], float(d1[k] - PD[k]))
        for k in range(len(ME1)):
            sl = float(d2[k] - MD[k])
            for e in (int(ME1[k]), int(ME2[k])):
                zfull[e] = min(zfull[e], sl)

        def addv(row, v, coef):
            k = fi[v]
            if k >= 0:
                rows.append(row); cols.append(2 * k); vals.append(coef[0])
                rows.append(row); cols.append(2 * k + 1); vals.append(coef[1])

        def pair_rows(coefs, dk, Dk, edges, ov):
            nonlocal r
            # hard: -(n.dp) <= dk - Dk - mk
            for e in edges:
                zcur[e] = min(zcur.get(e, cap), dk - Dk)
            if not any(fi[v] >= 0 for v, _ in coefs):
                for e in edges:
                    zconst[e] = min(zconst.get(e, cap), dk - Dk)
                return
            floor = min(min(zfull[e] for e in edges), self.cap2) - 1e-6 if self.pareto else -BIG_T
            mk = max(min(m, dk - Dk), floor)
            for v, c in coefs:
                addv(r, v, -c)
            rhs.append(dk - Dk - mk); r += 1
            ze = [zcol(e) for e in edges]
            tc = 4 * nf + len(aux)
            aux.append(("t", ov))
            # t <= dk + n.dp - Dk  ->  t - n.dp <= dk - Dk
            for v, c in coefs:
                addv(r, v, -c)
            rows.append(r); cols.append(tc); vals.append(1.0); rhs.append(dk - Dk); r += 1
            for zc in ze:           # z_e <= t
                rows.extend((r, r)); cols.extend((zc, tc)); vals.extend((1.0, -1.0)); rhs.append(0.0); r += 1
        for k in range(len(PE)):
            if d1[k] < 1e-9:
                continue
            e = int(PE[k]); o = int(PO[k])
            a, b = M.E[e]
            pe = M.V[a] + (M.V[b] - M.V[a]) * s1[k]
            po = M.OP[o] + (M.OQ[o] - M.OP[o]) * t1[k]
            n = (pe - po) / d1[k]
            ov = _overlap(M.V[a], M.V[b], M.OP[o], M.OQ[o])
            pair_rows([(a, (1 - s1[k]) * n), (b, s1[k] * n)], float(d1[k]), float(PD[k]), (e,), ov)
        for k in range(len(ME1)):
            if d2[k] < 1e-9:
                continue
            e = int(ME1[k]); f = int(ME2[k])
            a, b = M.E[e]; c, d = M.E[f]
            pe = M.V[a] + (M.V[b] - M.V[a]) * s2[k]
            pf = M.V[c] + (M.V[d] - M.V[c]) * t2[k]
            n = (pe - pf) / d2[k]
            ov = min(_overlap(M.V[a], M.V[b], M.V[c], M.V[d]), _overlap(M.V[c], M.V[d], M.V[a], M.V[b]))
            pair_rows([(a, (1 - s2[k]) * n), (b, s2[k] * n), (c, -(1 - t2[k]) * n), (d, -t2[k] * n)],
                      float(d2[k]), float(MD[k]), (e, f), ov)
        nv = 4 * nf + len(aux)
        c_obj = np.zeros(nv)
        c_obj[2 * nf:4 * nf] = self.mu
        for j, (kind, x) in enumerate(aux):
            c_obj[4 * nf + j] = -self.L0[x] if kind == "z" else -self.w_pair * x
        # L1 aux
        for k, v in enumerate(fv):
            for cc in range(2):
                dv = M.V[v, cc] - M.V0[v, cc]
                rows += [r, r]; cols += [2 * k + cc, 2 * nf + 2 * k + cc]; vals += [1.0, -1.0]; rhs.append(-dv); r += 1
                rows += [r, r]; cols += [2 * k + cc, 2 * nf + 2 * k + cc]; vals += [-1.0, -1.0]; rhs.append(dv); r += 1
        eqr, eqc, eqv, eqb = [], [], [], []
        q = 0
        for e, (a, b) in enumerate(M.E):
            u = M.edir[e]
            if not u.any() or not (M.free[a] or M.free[b]):
                continue
            perp = np.array([-u[1], u[0]])
            cur = M.V[b] - M.V[a]
            for v, sg in ((a, -1.0), (b, 1.0)):
                k = fi[v]
                if k >= 0:
                    eqr += [q, q]; eqc += [2 * k, 2 * k + 1]; eqv += [sg * perp[0], sg * perp[1]]
            eqb.append(-float(perp @ cur)); q += 1
            # u.(b + db - a - da) >= Lmin  ->  -u.db + u.da <= u.cur - Lmin
            Lc = float(u @ cur)
            Lmin = min(Lc, self.minlen)
            for v, sg in ((a, 1.0), (b, -1.0)):
                k = fi[v]
                if k >= 0:
                    rows += [r, r]; cols += [2 * k, 2 * k + 1]; vals += [sg * u[0], sg * u[1]]
                    c_obj[2 * k] -= sg * self.lam * u[0]; c_obj[2 * k + 1] -= sg * self.lam * u[1]
            rhs.append(Lc - Lmin); r += 1
        A_ub = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
        A_eq = sp.csr_matrix((eqv, (eqr, eqc)), shape=(q, nv)) if q else None
        bounds = []
        x0, y0, x1, y1 = M.box
        for v in fv:
            lo = (max(-T, x0 - M.V[v, 0]), max(-T, y0 - M.V[v, 1]))
            hi = (min(T, x1 - M.V[v, 0]), min(T, y1 - M.V[v, 1]))
            bounds += [(min(lo[0], 0.0), max(hi[0], 0.0)), (min(lo[1], 0.0), max(hi[1], 0.0))]
        bounds += [(0, None)] * (2 * nf)
        for kind, x in aux:
            if kind == "t":
                bounds.append((None, cap))
            else:           # z_e <= its constant pairs' slack; Pareto: no edge's min slack may drop
                hi = min(cap, zconst.get(x, cap))
                lo = min(zcur.get(x, cap), hi) - 1e-6 if self.pareto else None
                bounds.append((lo, hi))
        res = linprog(c_obj, A_ub=A_ub, b_ub=np.array(rhs), A_eq=A_eq, b_eq=np.array(eqb) if q else None,
                      bounds=bounds, method="highs")
        if res.status != 0:
            return None, res.status
        D = np.zeros_like(M.V)
        D[fv, 0] = res.x[0:2 * nf:2]; D[fv, 1] = res.x[1:2 * nf:2]
        return D, 0

    def solve(self, rounds=30, budget_s=60.0, log=None):
        M = self.M
        t0 = time.time()
        pr = self.pairs()
        obj0, viol0, z0 = self.true_obj(pr)
        best = (obj0, M.V.copy())
        T = self.T
        hist = []
        still = 0
        for rd in range(rounds):
            if time.time() - t0 > budget_s or T < 0.002:
                break
            D, st = self.round(pr, T)
            if D is None:
                hist.append(("lp", st)); break
            Vold = M.V.copy()
            M.V = M.V + D
            pr2 = self.pairs()
            obj, viol, z = self.true_obj(pr2)
            drop = self.pareto and any(z[e] < min(z0[e], self.cap2) - 2e-4 for e in z)
            if viol > viol0 or obj < best[0] - 1e-9 or drop:
                M.V = Vold
                T *= 0.5
                hist.append(("undo", round(obj, 5), viol, drop, T))
                continue
            pr = pr2
            gain = obj - best[0]
            best = (obj, M.V.copy())
            hist.append((round(float(obj), 4), round(float(np.abs(D).max()), 4)))
            still = still + 1 if gain < 1e-4 * max(1.0, abs(obj)) else 0
            if still >= 2:
                break
        M.V = best[1]
        if log:
            log("    eqlp: obj %.4f -> %.4f, %d rounds %s, %.1fs" % (obj0, best[0], len(hist), hist, time.time() - t0))
        return dict(obj0=obj0, obj=best[0], rounds=len(hist), t=time.time() - t0)


# ------------------------------------------------------------------------------------------------ helpers
def _len(s):
    return math.dist(s["a"], s["b"])


def _g(s):
    return LineString([s["a"], s["b"]]) if tuple(s["a"]) != tuple(s["b"]) else Point(s["a"])


def slack_profile(route, bd, clr, nets=None, step=0.1, cap=1.0, partner=None):
    """sampled edge-to-edge gap (mm) of track copper to other-net copper on the same layer (tracks, vias, pads), every
    `step` mm along each track of `nets` (default all); partner: {net: diff-pair partner} whose copper is ignored
    (intentional coupling).  -> list of (gap, weight mm)"""
    import compute
    layers = sorted({s["layer"] for s in route["segments"]})
    by = collections.defaultdict(list)          # layer -> [(geom, net)]
    for s in route["segments"]:
        by[s["layer"]].append((_g(s).buffer(s["w"] / 2, quad_segs=4), s["net"]))
    for v in route["vias"]:
        for L in layers:
            by[L].append((Point(v["x"], v["y"]).buffer(v["d"] / 2, quad_segs=4), v["net"]))
    for ref, f in bd["fps"].items():
        for p in f["pads"]:
            if p["kind"] == "npth":
                continue
            P = compute.mkpoly(p["poly"]) if p.get("poly") else Point(p["x"], p["y"]).buffer(max(p["w"], p["h"]) / 2)
            for L in p["layers"]:
                by[L].append((P, p["net"]))
    trees = {L: shapely.STRtree([g for g, _ in v]) for L, v in by.items()}
    out = []
    for s in route["segments"]:
        if nets is not None and s["net"] not in nets:
            continue
        L = _len(s)
        if L < 1e-6:
            continue
        nsm = max(1, int(math.ceil(L / step)))
        pts = [Point(s["a"][0] + (s["b"][0] - s["a"][0]) * (i + 0.5) / nsm, s["a"][1] + (s["b"][1] - s["a"][1]) * (i + 0.5) / nsm)
               for i in range(nsm)]
        T = trees[s["layer"]]
        G = by[s["layer"]]
        reach = cap + s["w"] / 2
        pn = (partner or {}).get(s["net"], 0)
        for P in pts:
            idx = T.query(P, predicate="dwithin", distance=reach)
            g = cap
            for j in idx:
                if G[j][1] != s["net"] and G[j][1] != pn:
                    g = min(g, max(0.0, P.distance(G[j][0]) - s["w"] / 2))
            out.append((g, L / nsm))
    return out


def slack_stats(route, bd, clr, nets=None, partner=None):
    prof = slack_profile(route, bd, clr, nets, partner=partner)
    if not prof:
        return {}
    g = np.array([p[0] for p in prof]); w = np.array([p[1] for p in prof])
    o = np.argsort(g)
    cw = np.cumsum(w[o]) / w.sum()
    p10 = float(g[o][np.searchsorted(cw, 0.10)])
    tight = lambda f: float(w[g < f * clr].sum())
    return dict(min_gap=round(float(g.min()), 4), mean_gap_cap1=round(float((g * w).sum() / w.sum()), 4),
                p10_gap=round(p10, 4), len_lt_1p1=round(tight(1.1), 2), len_lt_1p25=round(tight(1.25), 2), len_lt_1p5=round(tight(1.5), 2),
                len_lt_2=round(tight(2.0), 2), length=round(float(w.sum()), 1), clr=clr)


# ------------------------------------------------------------------------------------------------ the pass
def _vkey(net, layer, p):
    return (net, layer, round(p[0] / LG.EPS_V), round(p[1] / LG.EPS_V))


def pin_snapped(M):
    """the Model snaps T-junction ends onto the other edge's centreline (and splits edges at anchors): every vertex
    that is not exactly at its input position is pinned (its input geometry is kept).  -> {input key: vertex}"""
    vmap = {}
    for k, v in M._vk.items():
        if k[0] == "*":
            continue
        vmap[k] = v
        if abs(M.V[v, 0] - k[2] * LG.EPS_V) > 1e-7 or abs(M.V[v, 1] - k[3] * LG.EPS_V) > 1e-7:
            M.free[v] = False
    return vmap


def displaced(M, vmap, mov, nd=5):
    """the input segments with each end moved by its vertex's LP displacement (V - V0): one output segment per input
    segment, so split pieces, snaps and tiny input pieces come back exactly as they were where nothing moved."""
    out = []
    for s in mov:
        t = dict(s)
        for e in ("a", "b"):
            v = vmap.get(_vkey(s["net"], s["layer"], s[e]))
            d = (M.V[v] - M.V0[v]) if v is not None else (0.0, 0.0)
            t[e] = [round(s[e][0] + float(d[0]), nd), round(s[e][1] + float(d[1]), nd)] if (abs(d[0]) > 1e-7 or abs(d[1]) > 1e-7) else list(s[e])
        if tuple(t["a"]) != tuple(t["b"]):
            out.append(t)
    return out


def tight_segments(P, route, nets, cap):
    """(index, seg) of eligible segments whose copper is within clearance + cap of other-net copper (same layer)."""
    Q = P.Q
    clr = Q.clr
    D = clr + cap
    geo = collections.defaultdict(list)
    for s in route["segments"]:
        geo[s["layer"]].append((_g(s).buffer(s["w"] / 2), s["net"]))
    vg = [(Point(v["x"], v["y"]).buffer(v["d"] / 2), v["net"]) for v in route["vias"]]
    trees = {L: shapely.STRtree([g for g, _ in v]) for L, v in geo.items()}
    vtree = shapely.STRtree([g for g, _ in vg]) if vg else None
    out = []
    for k, s in enumerate(route["segments"]):
        if s["net"] not in nets or _len(s) < 1e-6:
            continue
        L = s["layer"]
        g = _g(s).buffer(s["w"] / 2)
        hit = any(geo[L][j][1] != s["net"] for j in trees[L].query(g, predicate="dwithin", distance=D))
        if not hit and vtree is not None:
            hit = any(vg[j][1] != s["net"] for j in vtree.query(g, predicate="dwithin", distance=D))
        if not hit and L in Q.padtree:
            hit = any(Q.padg[L][j][1] != s["net"] for j in Q.padtree[L].query(g, predicate="dwithin", distance=D))
        if hit:
            out.append((k, s))
    return out


def seg_clusters(items, link=1.5):
    """single-link clusters of segments (by centreline distance) -> list of index lists (into items)."""
    gs = [_g(s) for _, s in items]
    if not gs:
        return []
    tr = shapely.STRtree(gs)
    par = list(range(len(gs)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    I = tr.query(gs, predicate="dwithin", distance=link)
    for i, j in zip(I[0].tolist(), I[1].tolist()):
        if i != j:
            par[f(i)] = f(j)
    out = collections.defaultdict(list)
    for i in range(len(gs)):
        out[f(i)].append(i)
    return sorted(out.values(), key=lambda c: (-len(c), min(c)))


def _split_clusters(items, cl, maxn):
    """split a large cluster into spatial tiles of at most ~maxn segments (by x, then y)."""
    if len(cl) <= maxn:
        return [cl]
    xs = [(_g(items[i][1]).centroid.x, _g(items[i][1]).centroid.y, i) for i in cl]
    w = max(x for x, _, _ in xs) - min(x for x, _, _ in xs)
    h = max(y for _, y, _ in xs) - min(y for _, y, _ in xs)
    xs.sort(key=(lambda t: (t[0], t[1])) if w >= h else (lambda t: (t[1], t[0])))
    half = len(xs) // 2
    return _split_clusters(items, [t[2] for t in xs[:half]], maxn) + _split_clusters(items, [t[2] for t in xs[half:]], maxn)


SHAPE_KEYS = ("bends", "jogs", "c90", "odd", "acute", "bad_aim", "side_entries", "hops", "vias")


def pass_eqspace(P, route, nets, deadline, cap=None, pad=0.8, link=1.5, maxn=20, len_abs=0.3, len_rel=0.01,
                 cluster_s=60.0, log=print):
    """qpolish pass: spacing equalisation LP on every cluster of tight segments of `nets`.  -> (route, moves)"""
    R, Q = P.R, P.Q
    clr = Q.clr
    if cap is None:
        cap = 0.5 * clr
    elif isinstance(cap, str):
        cap = float(cap[:-1]) * clr if cap.endswith("x") else float(cap)
    elig = set(n for n in nets if n not in Q.partner and n not in Q.pour and n not in P.S.zone)
    maxn = int(os.environ.get("EQ_MAXN", maxn))      # cluster tile size (smaller = finer gate bisection)
    items = tight_segments(P, route, elig, cap)
    cls = []
    for cl in seg_clusters(items, link):
        cls += _split_clusters(items, cl, maxn)
    log("  eqspace: cap %.3f mm, %d tight segments in %d clusters" % (cap, len(items), len(cls)))
    acc = []
    for ci, cl in enumerate(cls):
        if time.time() > deadline:
            log("  eqspace: budget out")
            break
        segs = [items[i][1] for i in cl]
        xs = [c for s in segs for c in (s["a"][0], s["b"][0])]; ys = [c for s in segs for c in (s["a"][1], s["b"][1])]
        box = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        inb = lambda p: box[0] < p[0] < box[2] and box[1] < p[1] < box[3]
        mov, fix = [], []
        for s in route["segments"]:
            (mov if s["net"] in elig and (inb(s["a"]) or inb(s["b"])) else fix).append(s)
        if not mov:
            continue
        mnets = sorted({s["net"] for s in mov})
        try:
            M = LG.Model(R, dict(segments=fix, vias=route["vias"]), dict(segments=mov, vias=[]), box,
                         margin=0.001, move_vias=False, pad_slide=0.0)
            vmap = pin_snapped(M)
            if not M.free.any():
                continue
            E = EqLP(M, cap + 0.002)      # +2 um: landed copper sits just above the target, not on it
            info = E.solve(budget_s=cluster_s, log=log if os.environ.get("EQ_DEBUG") else None)
        except Exception as ex:            # noqa: BLE001  (research pass: record and go on)
            log("  eqspace cluster %d: error %r" % (ci, ex))
            P.stat["eq_error"] += 1
            continue
        if info["obj"] <= info["obj0"] + 1e-4:
            P.stat["eq_nogain"] += 1
            continue
        cand = dict(segments=fix + displaced(M, vmap, mov), vias=route["vias"])
        moved = [n for n in mnets if sorted((s["layer"], tuple(s["a"]), tuple(s["b"])) for s in route["segments"] if s["net"] == n)
                 != sorted((s["layer"], tuple(s["a"]), tuple(s["b"])) for s in cand["segments"] if s["net"] == n)]
        if not moved:
            P.stat["eq_nomove"] += 1
            continue
        for n in moved:
            cand = P.tidy(cand, n)
        # shape gate: no new bends / jogs / corners / bad entries, bounded length increase
        t0 = Q.terms(route, moved); t1 = Q.terms(cand, moved)
        worse = [k for k in SHAPE_KEYS if t1.get(k, 0) > t0.get(k, 0)]
        if t1["nonocto_mm"] > t0["nonocto_mm"] + 1e-3:
            worse.append("nonocto")
        dl = t1["length"] - t0["length"]
        if dl > max(len_abs, len_rel * t0["length"]):
            worse.append("length +%.2f" % dl)
        # slack gain on the moved nets and their neighbours (every net with copper near the changed segments; diff-pair
        # partners' mutual coupling ignored): sampled gap profile capped at clr + cap; the capped sum must grow, the
        # length below clr + cap and the minimum gap may not get worse
        ks = lambda s: (s["net"], s["layer"], tuple(s["a"]), tuple(s["b"]))
        old = {ks(s) for s in route["segments"]}
        chg = [_g(s) for s in cand["segments"] if s["net"] in moved and ks(s) not in old]
        hood = set(moved)
        if chg:
            zone = shapely.union_all(chg).buffer(clr + cap + 0.3)
            hood |= {s["net"] for s in route["segments"] if zone.intersects(_g(s))}
        before = slack_profile(route, Q.bd, clr, hood, cap=clr + cap, partner=Q.partner)
        after = slack_profile(cand, Q.bd, clr, hood, cap=clr + cap, partner=Q.partner)
        sb = sum(g * w for g, w in before); sa = sum(g * w for g, w in after)
        mb = min((g for g, _ in before), default=0); ma = min((g for g, _ in after), default=0)
        tb = sum(w for g, w in before if g < clr + cap - 1e-4); ta = sum(w for g, w in after if g < clr + cap - 1e-4)
        if ta > tb + 1e-3:
            worse.append("tight +%.2f mm" % (ta - tb))
        if worse or sa <= sb + 1e-3 or ma < mb - 2e-3:
            P.stat["eq_shape" if worse else "eq_slack"] += 1
            log("  eqspace cluster %d (%d seg, %d nets): reject %s slack %.3f -> %.3f min %.4f -> %.4f" % (
                ci, len(mov), len(moved), worse, sb, sa, mb, ma))
            continue
        cb = LG.crossings([s for s in route["segments"] if s["net"] in moved], route["segments"])
        ca = LG.crossings([s for s in cand["segments"] if s["net"] in moved], cand["segments"])
        if ca > cb:
            P.stat["eq_cross"] += 1
            continue
        ok, why = P.legal_delta(route, cand, moved)
        if not ok:
            P.stat["eq_legal"] += 1
            log("  eqspace cluster %d: legal gate %s" % (ci, why))
            continue
        P.stat["eq_ok"] += 1
        log("  eqspace cluster %d (%d seg, %d nets moved): slack %.3f -> %.3f mm2, min %.4f -> %.4f, L %+.3f, lp %.0f%% (%d rds)" % (
            ci, len(mov), len(moved), sb, sa, mb, ma, dl, 100 * (info["obj"] - info["obj0"]) / max(abs(info["obj0"]), 1e-6), info["rounds"]))
        from qpolish import net_items
        acc.append(dict(kind="eqspace", nets=moved, gain=round(sa - sb, 5), why="eq cluster %d" % ci,
                        delta={n: net_items(cand, n) for n in moved}))
        route = cand
    return route, acc
