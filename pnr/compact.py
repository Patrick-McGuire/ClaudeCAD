"""compact.py - ideas100 I021: topology-preserving LP compaction with jog insertion (C04 + A16).

Standalone research code: nothing in the flow imports it.

Input: a legalgeom.Model (movable track segments, fixed obstacles, pins).  Sequential LP (HiGHS via
scipy.optimize.linprog), one 2-D LP per round over the free vertex displacements:

  variables   dx, dy per free vertex (trust region |d| <= T, kept in the box), |x - x0| aux (L1 displacement), one
              slack per separation constraint
  separation  every pair (edge-obstacle, edge-edge) within D + 3T: linearised at the closest points with the side taken
              from the current geometry (= the topology; a pair whose centrelines cross has no side and is skipped):
              n . (p_e(d) - p_o(d)) >= D + margin - slack
  directions  (fixdir, C04) every segment keeps its direction: perp . (b - a) = 0 and u . (b - a) >= 0, so 45-degree
              copper stays 45-degree and segments only slide / stretch
  objective   L1 displacement from the input + lam * length + BIG * slack
  jogs        once the jog-free rounds stall, a constraint left with slack (no room with fixed directions, e.g. a segment between two pins) gets a
              45-degree jog pair inserted around its closest point (C04's automatic jog introduction), then the next
              round can shift the middle piece.

Rounds repeat until the model has no violation or the budget ends; keep-best on (violating pairs, total deficit).
`legalise(M, ...)` returns (copper dict of the movable copper, info).
"""
import math
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

import determ
import legalgeom as LG

# deterministic mode (determ.ON): every budget below reads the virtual clock; each LP round is charged
# LP_ROUND_S + LP_PAIR_S * candidate pairs + LP_EDGE_S * movable edges (fitted on wall time, I019_I021_integration.md)
LP_ROUND_S = 0.35
LP_PAIR_S = 1.0e-4
LP_EDGE_S = 2.0e-3

BIG = 1e3


def _set_dirs(M):
    for e, (a, b) in enumerate(M.E):
        if not M.edir[e].any():
            d = M.V[b] - M.V[a]
            L = math.hypot(*d)
            if L > 1e-7:
                M.edir[e] = d / L


def _jog(M, e, s, nvec, Lj=0.25, end=0.03):
    """insert a 45-degree jog pair around param s of edge e so its middle can move along nvec.  Returns #jogs added."""
    a, b = M.E[e]
    A, B = M.V[a].copy(), M.V[b].copy()
    L = math.hypot(*(B - A))
    u = M.edir[e] if M.edir[e].any() else (B - A) / max(L, 1e-9)
    if L < 2 * end + 0.02:
        return 0
    perp = np.array([-u[1], u[0]])
    side = 1.0 if float(perp @ nvec) >= 0 else -1.0
    j1 = (u + side * perp) / math.sqrt(2)
    j2 = (u - side * perp) / math.sqrt(2)
    s1, s2 = s * L - Lj, s * L + Lj
    do1 = not (s1 <= end and M.free[a])
    do2 = not (s2 >= L - end and M.free[b])
    s1 = min(max(s1, end), L - 2 * end)
    s2 = max(min(s2, L - end), s1 + end)
    added = 0
    net, lay = M.enet[e], M.elay[e]
    cur = e
    if do1:
        p = A + u * s1
        v1 = M.add_vertex(p, net, lay, True)
        e2 = M.split_edge(cur, v1, dir2=u)          # cur = (a, v1), e2 = (v1, b)
        v1b = M.add_vertex(p, net, lay, True)
        M.E[e2] = [v1b, M.E[e2][1]]
        M.insert_edge(v1, v1b, e, direction=j1)
        cur = e2
        added += 1
    if do2:
        p = A + u * s2
        v2 = M.add_vertex(p, net, lay, True)
        e3 = M.split_edge(cur, v2, dir2=u)
        v2b = M.add_vertex(p, net, lay, True)
        M.E[e3] = [v2b, M.E[e3][1]]
        M.insert_edge(v2, v2b, e, direction=j2)
        added += 1
    return added


def _lp_round(M, pr, T, lam, fixdir):
    PE, PO, PD, ME1, ME2, MD = pr
    d1, s1, t1, d2, s2, t2 = LG.pair_dists(M.V, M.E, M.OP, M.OQ, PE, PO, ME1, ME2)
    m = M.margin
    fv = np.flatnonzero(M.free)
    fi = -np.ones(len(M.V), dtype=np.int64)
    fi[fv] = np.arange(len(fv))
    nf = len(fv)
    rows, cols, vals, rhs = [], [], [], []
    cons = []           # (kind, k) per separation row (for jogs)
    r = 0

    def addv(row, v, coef):
        k = fi[v]
        if k >= 0:
            rows.append(row); cols.append(2 * k); vals.append(coef[0])
            rows.append(row); cols.append(2 * k + 1); vals.append(coef[1])
    nsep = 0
    sep_rows = []
    act1 = np.flatnonzero((d1 < PD + m + 3 * T) & (d1 > 1e-9))
    act2 = np.flatnonzero((d2 < MD + m + 3 * T) & (d2 > 1e-9))
    for k in act1:
        e = PE[k]; o = PO[k]
        a, b = M.E[e]
        pe = M.V[a] + (M.V[b] - M.V[a]) * s1[k]
        po = M.OP[o] + (M.OQ[o] - M.OP[o]) * t1[k]
        n = (pe - po) / d1[k]
        if not (M.free[a] or M.free[b]):
            continue
        addv(r, a, -(1 - s1[k]) * n); addv(r, b, -s1[k] * n)
        rhs.append(d1[k] - PD[k] - m); sep_rows.append(r); cons.append((1, k, n)); r += 1
    for k in act2:
        e = ME1[k]; f = ME2[k]
        a, b = M.E[e]; c, d = M.E[f]
        pe = M.V[a] + (M.V[b] - M.V[a]) * s2[k]
        pf = M.V[c] + (M.V[d] - M.V[c]) * t2[k]
        n = (pe - pf) / d2[k]
        if not (M.free[a] or M.free[b] or M.free[c] or M.free[d]):
            continue
        addv(r, a, -(1 - s2[k]) * n); addv(r, b, -s2[k] * n)
        addv(r, c, (1 - t2[k]) * n); addv(r, d, t2[k] * n)
        rhs.append(d2[k] - MD[k] - m); sep_rows.append(r); cons.append((2, k, n)); r += 1
    nsep = len(sep_rows)
    # slack columns
    base_slack = 4 * nf
    for i, row in enumerate(sep_rows):
        rows.append(row); cols.append(base_slack + i); vals.append(-1.0)
    # L1 displacement aux: (x + d - x0) <= u, -(x + d - x0) <= u
    for k, v in enumerate(fv):
        for c in range(2):
            dv = M.V[v, c] - M.V0[v, c]
            rows += [r, r]; cols += [2 * k + c, 2 * nf + 2 * k + c]; vals += [1.0, -1.0]; rhs.append(-dv); r += 1
            rows += [r, r]; cols += [2 * k + c, 2 * nf + 2 * k + c]; vals += [-1.0, -1.0]; rhs.append(dv); r += 1
    # pad-slide regions: a track end inside its own pad stays in it
    for v, (N, H) in M.vreg.items():
        k = fi[v]
        if k < 0:
            continue
        for j in range(len(H)):
            rows += [r, r]; cols += [2 * k, 2 * k + 1]; vals += [N[j, 0], N[j, 1]]
            rhs.append(max(0.0, H[j] - float(N[j] @ M.V[v]))); r += 1
    eq_rows, eq_cols, eq_vals, eq_rhs = [], [], [], []
    q = 0
    c_obj = np.zeros(4 * nf + nsep)
    c_obj[2 * nf:4 * nf] = 1.0
    c_obj[base_slack:] = BIG
    if fixdir:
        for e, (a, b) in enumerate(M.E):
            u = M.edir[e]
            if not u.any() or not (M.free[a] or M.free[b]):
                continue
            perp = np.array([-u[1], u[0]])
            cur = M.V[b] - M.V[a]
            # perp . (b + db - a - da) = 0
            for v, sg in ((a, -1.0), (b, 1.0)):
                k = fi[v]
                if k >= 0:
                    eq_rows += [q, q]; eq_cols += [2 * k, 2 * k + 1]; eq_vals += [sg * perp[0], sg * perp[1]]
            eq_rhs.append(-float(perp @ cur)); q += 1
            # no flip: -u . (b + db - a - da) <= 0
            for v, sg in ((a, 1.0), (b, -1.0)):
                k = fi[v]
                if k >= 0:
                    rows += [r, r]; cols += [2 * k, 2 * k + 1]; vals += [sg * u[0], sg * u[1]]
                    if lam:
                        c_obj[2 * k] -= sg * lam * u[0]; c_obj[2 * k + 1] -= sg * lam * u[1]
            rhs.append(float(u @ cur)); r += 1
    nv = 4 * nf + nsep
    A_ub = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    A_eq = sp.csr_matrix((eq_vals, (eq_rows, eq_cols)), shape=(q, nv)) if q else None
    bounds = []
    x0, y0, x1, y1 = M.box
    for v in fv:
        lo = (max(-T, x0 - M.V[v, 0]), max(-T, y0 - M.V[v, 1]))
        hi = (min(T, x1 - M.V[v, 0]), min(T, y1 - M.V[v, 1]))
        bounds += [(min(lo[0], 0.0), max(hi[0], 0.0)), (min(lo[1], 0.0), max(hi[1], 0.0))]
    bounds += [(0, None)] * (2 * nf) + [(0, None)] * nsep
    res = linprog(c_obj, A_ub=A_ub, b_ub=np.array(rhs), A_eq=A_eq, b_eq=np.array(eq_rhs) if q else None,
                  bounds=bounds, method="highs")
    if res.status != 0:
        return None, [], res.status
    x = res.x
    D = np.zeros_like(M.V)
    D[fv, 0] = x[0:2 * nf:2]; D[fv, 1] = x[1:2 * nf:2]
    slack = x[base_slack:]
    tight = [(cons[i], slack[i]) for i in range(nsep) if slack[i] > 1e-5]
    return D, tight, 0


def legalise(M, rounds=60, T=0.05, lam=0.01, fixdir=True, jogs=True, max_jogs=400, jog_k=6, budget_s=60.0, log=None, score=None):
    """score: optional callable(copper) -> comparable key for keep-best (default: the model's (pairs, deficit))."""
    """sequential LP compaction of the model in place; returns (best copper, info)."""
    t0 = determ.now()
    tw = time.time()
    rstats = []
    if fixdir:
        _set_dirs(M)
    pr = M.pairs(reach=3 * T + 0.05)
    ev0 = M.evaluate(pr)
    key = (lambda cu, ev: score(cu)) if score else (lambda cu, ev: (ev[0], ev[1]))
    cu0 = M.copper()
    best = key(cu0, ev0), cu0, ev0
    njog = 0
    hist = [ev0[:2]]
    status = "ok"
    for rd in range(rounds):
        if determ.now() - t0 > budget_s:
            status = "budget"; break
        tr = time.time()
        npair = len(pr[0]) + len(pr[3])
        ev = M.evaluate(pr)
        if ev[0] == 0:
            break
        D, tight, st = _lp_round(M, pr, T, lam, fixdir)
        if D is None:
            status = "lp%d" % st; break
        M.V += D
        # jogs only when the jog-free LP has stalled (deficit down < 2 % over the last 2 rounds), at most jog_k per round
        stalled = len(hist) >= 3 and hist[-1][1] > 0.98 * hist[-3][1]
        if jogs and fixdir and tight and njog < max_jogs and stalled:
            PE, PO, PD, ME1, ME2, MD = pr
            d1, s1, t1, d2, s2, t2 = LG.pair_dists(M.V, M.E, M.OP, M.OQ, PE, PO, ME1, ME2)
            done = set()
            for (kind, k, n), sl in sorted(tight, key=lambda z: -z[1]):
                if njog >= max_jogs:
                    break
                if kind == 1:
                    e, s, nv = int(PE[k]), float(s1[k]), n
                else:
                    e1, e2 = int(ME1[k]), int(ME2[k])
                    L1 = np.linalg.norm(M.V[M.E[e1][1]] - M.V[M.E[e1][0]])
                    L2 = np.linalg.norm(M.V[M.E[e2][1]] - M.V[M.E[e2][0]])
                    e, s, nv = (e1, float(s2[k]), n) if L1 >= L2 else (e2, float(t2[k]), -n)
                if e in done or len(done) >= jog_k:
                    continue
                done.add(e)
                njog += _jog(M, e, s, nv)
        pr = M.pairs(reach=3 * T + 0.05)
        ev = M.evaluate(pr)
        hist.append(ev[:2])
        if log:
            log("compact round %d: viol pairs %d deficit %.4f cross %d worst %.4f jogs %d" % (rd, ev[0], ev[1], ev[2], ev[3], njog))
        cu = M.copper()
        k = key(cu, ev)
        if k < best[0]:
            best = k, cu, ev
        rstats.append((round(time.time() - tr, 4), int(npair), len(M.E)))
        if determ.ON:
            determ.charge(LP_ROUND_S + LP_PAIR_S * npair + LP_EDGE_S * len(M.E))
    info = dict(model_before=list(ev0[:3]), model_after=list(best[2][:3]), score=best[0] if score else None, rounds=len(hist) - 1, jogs=njog,
                status=status, time_s=round(time.time() - tw, 2), round_stats=rstats)
    return best[1], info


def post_stage(R, route, budget_s=3600.0, cluster_s=120.0, pad=1.0, link=1.5, skip_nets=(), log=None):
    """I021 as a post-stage solver: legalise every exact-violation cluster of a whole route (legalgeom.legalise_route:
    box = cluster bbox + pad, every track / via with an end in the box movable, accepted only when the local exact
    count drops with no new crossing and no lost island).  R: a true-rule Router (relaxed.true_setup).  Returns
    (route, info).  Not wired into flow.py: the natural hook is after realisation (the route_pre_pourmove snapshot),
    before exact_fix / cross_fix."""
    return LG.legalise_route(R, route, lambda M, b, sc: legalise(M, budget_s=b, score=sc), pad=pad, link=link,
                             skip_nets=skip_nets, budget_s=budget_s, cluster_s=cluster_s, log=log)
