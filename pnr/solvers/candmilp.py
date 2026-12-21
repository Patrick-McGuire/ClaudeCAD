"""I012 (C07 + S06): candidate-route MILP selection in a window, with conflict-priced column generation.

  1. candidates (pnr/candroute.py, INF-D): per window net up to K exact gridless routes against the fixed copper
     (hard, confined to the region) under diverse biases: via cost, layer preference, penalised re-routing away from
     the net's own earlier candidates (other homotopy), avoidance of the other nets' first candidates
  2. exact pairwise conflict matrix between candidates of different nets (candroute.conflicts)
  3. MILP (HiGHS, scipy.optimize.milp): x_c binary, one candidate or the slack u_n per net, y_ab >= x_a + x_b - 1 per
     conflicting pair; minimise W_U * deficit_n * u_n + W_C * count_ab * y_ab + length + via cost (lexicographic:
     connections first, then violations, then length; the judge's keep-best key)
  4. pricing (column generation, conflict-weighted): every net left unrouted or in a selected conflict gets new
     columns: (a) routed hard against the fixed copper + the other nets' selected routes (a column compatible with the
     incumbent), (b) routed against the fixed copper with the other nets' selected routes and the conflict history as
     soft costs; the MILP is re-solved; keep-best by the judge's (unconnected, violations)
  Also reported: the strict set-packing optimum (no conflicts allowed) of the final pool.
"""
import math, os, sys, time

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from shapely.geometry import Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wb  # noqa: E402

K = 8                   # candidates per net in the first pool
GEN_FRAC = float(os.environ.get("I012_GEN_FRAC", 0.45))   # share of the budget for the first pool
W_U, W_C, W_VIA = 1e5, 1e3, 1.0
MESH_STEPS = (0.6, 0.45, 0.7, 0.35, 0.55)   # waypoint meshes tried when pricing stalls


def _mk_connect(win):
    import exactroute as X
    hard = {}

    def connect(cur, n, soft, vcost):
        if n not in hard:
            hard[n] = win.hard_confine(win.widths[n], n)
        isl0 = X.islands

        def islands(R, net, segs, vias):
            out = isl0(R, net, segs, vias)
            if net == n:
                for I in out:
                    if not I.pads and (I.segs or I.vias):
                        gs = [wb.seg_geom(s) for s in I.segs] + [Point(v["x"], v["y"]) for v in I.vias]
                        if any(G.intersects(win.region) for G in gs):
                            G0 = gs[0].representative_point() if not gs[0].is_empty else gs[0]
                            I.pads = [dict(poly=G0, X=G0.x, Y=G0.y, layers=[], net=net, kind="sentinel")]
            return out
        X.islands = islands
        try:
            return X.connect(win.R, cur, n, win.widths[n], win.rect, connect.work, lambda s: None, soft=soft,
                             vcost=vcost, hard=hard[n])
        finally:
            X.islands = isl0
    connect.work = X.Work()
    return connect


def select(pool, conf, nets, deficit, strict=False, tlim=20.0):
    """MILP over the pool: returns (chosen candidate per net or None, selected conflict pairs, objective)."""
    C = pool.cands
    nC, nN = len(C), len(nets)
    pairs = sorted(conf)
    nP = 0 if strict else len(pairs)
    ni = {n: k for k, n in enumerate(nets)}
    c = np.zeros(nC + nN + nP)
    for k, cd in enumerate(C):
        c[k] = cd["length"] + W_VIA * cd["nvia"]
    for n in nets:
        c[nC + ni[n]] = W_U * max(1, deficit.get(n, 1))
    for p, ab in enumerate(pairs[:nP]):
        c[nC + nN + p] = W_C * conf[ab]
    rows, cols, vals = [], [], []
    r = 0
    for n in nets:
        for cd in pool.by_net.get(n, []):
            rows.append(r); cols.append(cd["idx"]); vals.append(1.0)
        rows.append(r); cols.append(nC + ni[n]); vals.append(1.0)
        r += 1
    neq = r
    for p, (a, b) in enumerate(pairs):
        rows += [r, r]; cols += [a, b]; vals += [1.0, 1.0]
        if not strict:
            rows.append(r); cols.append(nC + nN + p); vals.append(-1.0)
        r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, len(c))).tocsr()
    lb = np.r_[np.ones(neq), np.full(r - neq, -np.inf)]
    ub = np.r_[np.ones(neq), np.ones(r - neq)]
    res = milp(c, constraints=[LinearConstraint(A, lb, ub)], integrality=np.ones(len(c)),
               bounds=Bounds(0, 1), options=dict(time_limit=tlim, disp=False))
    if res.x is None:
        return None, [], float("inf")
    x = res.x
    chosen = {n: None for n in nets}
    for k, cd in enumerate(C):
        if x[k] > 0.5:
            chosen[cd["net"]] = cd
    sel = [ab for ab in pairs if x[ab[0]] > 0.5 and x[ab[1]] > 0.5]
    return chosen, sel, float(res.fun)


def _copper(chosen, nets):
    return dict(segments=[s for n in nets if chosen.get(n) for s in chosen[n]["segs"]],
                vias=[v for n in nets if chosen.get(n) for v in chosen[n]["vias"]])


def solve(win, budget_s):
    import candroute
    from solvers import baseline
    t0 = time.time()
    R = win.R
    nets = baseline.order_nets(win)
    stop = lambda: time.time() - t0 > budget_s
    connect = _mk_connect(win)
    pool = candroute.Pool(R, win.fixed, connect, win.widths)
    sc0 = wb.judge(win, dict(segments=[], vias=[]))
    deficit = {n: max(0, r["islands"] - r["target"]) for n, r in sc0["nets"].items()}
    todo = [n for n in nets if deficit.get(n, 0) > 0]
    # 1. the first pool: base variants for every net, then avoidance variants
    gen_stop = lambda: time.time() - t0 > GEN_FRAC * budget_s
    M = pool.mesh(win.region_box, 0.8)
    kk = K if budget_s <= 200 else K + 6
    for stage in range(4):
        firsts = [pool.by_net[n][0] for n in todo if pool.by_net.get(n)]
        for n in todo:
            if gen_stop():
                break
            pool.generate(n, win.region_box, stage, k=kk, others=firsts, stop=gen_stop)
        if stage == 0:
            # sequential seeds (gridless_seq's scheme, forward and reverse order): each net hard against the nets
            # before it, so the pool holds mutually compatible columns from the start
            for order in (todo, todo[::-1]):
                got = []
                for n in order:
                    if gen_stop():
                        break
                    c = pool.add_route(n, extra=dict(segments=[x for c in got for x in c["segs"]],
                                                     vias=[x for c in got for x in c["vias"]]),
                                       soft=M, tag="seq", dup_ok=True)
                    if c is not None:
                        got.append(c)
    t_gen = time.time() - t0
    conf = candroute.conflicts(R, pool.cands)
    hist = []
    best = None
    log = []
    rounds = 0
    empty = 0
    trail = None
    milp_s = 0.0
    while True:
        tm = time.time()
        chosen, sel, obj = select(pool, conf, todo, deficit, tlim=max(2.0, min(30.0, budget_s - (time.time() - t0))))
        milp_s += time.time() - tm
        if chosen is None:
            break
        cop = _copper(chosen, todo)
        sc = wb.judge(win, cop)
        key = (sc["unconn"], sc["viol"], sc["length"])
        # judge violations the matrix did not predict: against non-window copper / pads, or between window nets whose
        # chosen candidates the matrix calls compatible
        selnets = {frozenset((pool.cands[a]["net"], pool.cands[b]["net"])) for a, b in sel}
        unp_fixed = sum(1 for v in sc["viol_pts"] if not (v[0] in chosen and v[1] in chosen))
        unp_pair = sum(1 for v in sc["viol_pts"] if v[0] in chosen and v[1] in chosen
                       and frozenset(v[:2]) not in selnets)
        log.append(dict(round=rounds, pool=len(pool.cands), pairs=len(conf), sel_pairs=len(sel),
                        unrouted=sum(1 for n in todo if chosen[n] is None), viol=sc["viol"], unconn=sc["unconn"],
                        unp_fixed=unp_fixed, unp_pair=unp_pair))
        if best is None or key < best[0]:
            best = (key, cop, rounds)
        if (sc["viol"] == 0 and sc["unconn"] == 0) or stop():
            break
        # 4. pricing: new columns for the nets left out or in a selected conflict
        bad = {n for n in todo if chosen[n] is None}
        for a, b in sel:
            bad.add(pool.cands[a]["net"]); bad.add(pool.cands[b]["net"])
        # judge violations the matrix missed (against the fixed copper): their nets too
        for v in sc["viol_pts"]:
            for m in v[:2]:
                if m in chosen:
                    bad.add(m)
            hist.append((v[2], (v[3], v[4]), (v[3], v[4]), max(win.widths.values()) + R.CLR_MAX, 2.0 * (rounds + 1)))
        rounds += 1
        n0 = len(pool.cands)
        pres = 1.5 * (1.6 ** rounds)

        def cop_of(skip, add=()):
            cs = [chosen[m] for m in todo if m not in skip and chosen[m] is not None] + list(add)
            return dict(segments=[s for c in cs for s in c["segs"]], vias=[v for c in cs for v in c["vias"]])
        # pair moves: for each selected conflict (n, m), n hard against the incumbent without m, then m hard against
        # the incumbent with the new n (two mutually compatible columns); an unrouted net rips its worst blocker
        moves = [(pool.cands[a]["net"], pool.cands[b]["net"]) for a, b in sel]
        moves += [(m, n) for n, m in moves]
        for n in todo:
            if chosen[n] is None and pool.by_net.get(n):
                blk = {}
                for c in pool.by_net[n]:
                    for m in todo:
                        cm = chosen[m]
                        if cm is not None and m != n:
                            k = (min(c["idx"], cm["idx"]), max(c["idx"], cm["idx"]))
                            if k in conf:
                                blk[m] = blk.get(m, 0) + conf[k]
                if blk:
                    moves.append((n, max(sorted(blk), key=lambda m: blk[m])))
        for n, m in moves:
            if stop():
                break
            cn = pool.add_route(n, extra=cop_of({n, m}), soft=M, tag="pair%d" % rounds, dup_ok=True)
            if cn is not None and not stop():
                pool.add_route(m, extra=cop_of({n, m}, [cn]), soft=M, tag="pair%d" % rounds)
        # negotiation trail (gridless_neg's scheme as a column generator): a persistent state, initialised from the
        # first incumbent; its nets in conflict or unrouted are rerouted in order with the trail's other nets soft
        # (present cost growing) + the violation history, the trail updated after each reroute (Gauss-Seidel)
        if trail is None:
            trail = dict(chosen)
        tbad = {n for n in todo if trail[n] is None}
        tidx = [trail[n]["idx"] for n in todo if trail[n] is not None]
        for i_, a in enumerate(tidx):
            for b in tidx[i_ + 1:]:
                if (min(a, b), max(a, b)) in conf:
                    tbad.add(pool.cands[a]["net"]); tbad.add(pool.cands[b]["net"])
        for n in sorted(tbad, key=todo.index):
            if stop():
                break
            oth = [trail[m] for m in todo if m != n and trail[m] is not None]
            soft = M + list(hist) + [it for c in oth for it in pool.corridor(c, pres, grow=win.widths[n] / 2)]
            c = pool.add_route(n, soft=soft, tag="neg%d" % rounds, dup_ok=True)
            if c is not None:
                trail[n] = c
        for n in sorted(bad, key=todo.index):
            if stop():
                break
            others = [chosen[m] for m in todo if m != n and chosen[m] is not None]
            extra = dict(segments=[s for c in others for s in c["segs"]], vias=[v for c in others for v in c["vias"]])
            pool.add_route(n, extra=extra, soft=M, tag="hard%d" % rounds)
            if stop():
                break
            soft = M + list(hist) + [it for c in others for it in pool.corridor(c, pres, grow=win.widths[n] / 2)]
            pool.add_route(n, soft=soft, tag="soft%d" % rounds)
            if empty and not stop():
                # stalled: the same pricing under a shifted waypoint mesh (other tangent-graph nodes, other paths)
                st = MESH_STEPS[rounds % len(MESH_STEPS)]
                Ms = pool.mesh(win.region_box, st)
                pool.add_route(n, extra=extra, soft=Ms, tag="hardm%d" % rounds)
                if not stop():
                    pool.add_route(n, soft=Ms + soft[len(M):], tag="softm%d" % rounds)
        if len(pool.cands) == n0:
            empty += 1                  # pricing found no new column: raise the present cost, other meshes; give up
            if empty > len(MESH_STEPS):
                break
            continue
        new = set(range(n0, len(pool.cands)))
        conf.update(candroute.conflicts(R, pool.cands, pairs_of=new))
    # strict set packing on the final pool (diagnostic: how many nets a conflict-free choice routes)
    ch_s, _, _ = select(pool, conf, todo, deficit, strict=True, tlim=10.0)
    strict_unrouted = None if ch_s is None else sum(1 for n in todo if ch_s[n] is None)
    per_net = {n: len(pool.by_net.get(n, [])) for n in todo}
    info = dict(pool=len(pool.cands), per_net=per_net, no_cand=sorted(n for n in todo if not pool.by_net.get(n)),
                pairs=len(conf), calls=pool.calls, route_fails=pool.fails, rounds=rounds, best_round=best[2] if best else None,
                t_gen=round(t_gen, 1), milp_s=round(milp_s, 2), strict_unrouted=strict_unrouted, log=log,
                tags=sorted({c["tag"] for c in pool.cands}))
    pool.space_cache.clear()
    return (best[1] if best else dict(segments=[], vias=[])), info
