"""I002 follow-up WindowBench solver (registry `toporoute2`): toporoute_solver with the realiser-aware changes of the
follow-up and the two planner changes the I002 note named.

Changes against toporoute_solver.solve:
  * realiser-aware topology (pnr/toporoute.py): pin exits priced by their track-end clearance (exit_pen, deep_exits),
    rungs (a path straight across one narrow corridor, rung_max 0.65 mm), free exits exported (no corner vertices);
    the rubber paths start / end at their terminal centre (centre exits) unless they have no crossings;
  * realiser (pnr/rubber.py): free ends frozen, rung paths hop between the clear parts of their terminals
    (rung_legal), then rubber.polish (damped batches + greedy single-spot moves);
  * via sites by topological route cost: the legal sites nearest X and Y are scored by the A* cost X -> site on the
    first layer + Y -> site on the second (TopoRouter.search goal_xy, empty sketch), the 3 cheapest kept;
  * keep-best over plans with the budget: every planning iteration (negotiation + plan moves for unrouted /
    over-capacity connections) is realised and judged (wb.judge); the best (unconnected, violations) copper is
    returned; iterations continue while the budget lasts.
"""
import math, os, sys, time

import numpy as np
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wb  # noqa: E402
import rubber, toporoute  # noqa: E402
from solvers.toporoute_solver import (Conn, _P, _export, _feat_map, _gdist, _groups, _plans, _via_sites,  # noqa: E402
                                      rules_for)

LOG = print if os.environ.get("I002_LOG") else (lambda *a: None)
NSITE = 12               # legal sites per layer pair scored by topological cost
KVIA = 3                 # via plans kept per connection


def _setup_tr(TR):
    TR.exit_pen = 20.0
    TR.deep_exits = True
    TR.free_exits = True
    TR.rungs = True
    TR.rung_max = 0.65
    for k in os.environ.get("I002_TR", "").split(","):          # diagnosis overrides: name=value
        if "=" in k:
            n, v = k.split("=")
            setattr(TR, n, type(getattr(TR, n))(float(v)) if not isinstance(getattr(TR, n), bool) else v == "1")
    return TR


def _topo_via_plans(T, TR0, c, win, R, region, vias_other):
    """via plans ('V', L1, L2, (x, y), cost): the NSITE Euclidean-best legal sites per layer pair (0.3 mm apart),
    scored by the topological route cost X -> site (L1) + Y -> site (L2) in the empty sketch; the KVIA cheapest"""
    sites = _via_sites(T, win, R, c.net, vias_other, region)
    if not len(sites):
        return []
    pts = shapely.points(sites[:, 0], sites[:, 1])
    out = []
    for L1 in sorted(c.X[1]):
        for L2 in sorted(c.Y[1]):
            if L1 == L2:
                continue
            fx = [f for f in c.X[0] if L1 in T.features[f].layers]
            fy = [f for f in c.Y[0] if L2 in T.features[f].layers]
            if not fx or not fy:
                continue
            gx = shapely.union_all([T.features[f].shape for f in fx])
            gy = shapely.union_all([T.features[f].shape for f in fy])
            sc = shapely.distance(pts, gx) + shapely.distance(pts, gy)
            chosen = []
            for i in np.argsort(sc, kind="stable"):
                q = (float(sites[i][0]), float(sites[i][1]))
                if any(math.hypot(q[0] - a[0], q[1] - a[1]) <= 0.3 for a in chosen):
                    continue
                chosen.append(q)
                if len(chosen) >= NSITE:
                    break
            for q in chosen:
                cost = 0.0
                for L, fs in ((L1, fx), (L2, fy)):
                    p = _P(0, c.net, L, c.w)
                    TR0.paths = [p]
                    TR0.term = {0: (frozenset(fs), frozenset())}
                    TR0.search(p, goal_xy=q)
                    cost += TR0.last_cost
                if cost < float("inf"):
                    out.append(("V", L1, L2, (round(q[0], 4), round(q[1], 4)), cost))
    out.sort(key=lambda x: x[4])
    return out[:KVIA]


def _realise(win, T, TR, paths, vias_new, left):
    rpaths = []
    for p in paths:
        if p.pid not in TR.route:
            continue
        f0, f1 = TR.path_terminals(p.pid)
        P = rubber.Path(len(rpaths), p.net, p.layer, p.w, [], ("f", f0), ("f", f1))
        for f, a, b in ((f0, "p0", "r0"), (f1, "p1", "r1")):
            F = T.features[f]
            reg = F.shape.intersection(win.region.buffer(-p.w / 2 - 1e-3)).buffer(-rubber.TERM_IN)
            if reg.is_empty:
                reg = F.shape.buffer(-rubber.TERM_IN)
            if reg.is_empty:
                setattr(P, b, None)
                setattr(P, a, (F.core.centroid.x, F.core.centroid.y))
            else:
                setattr(P, b, reg)
                c_ = reg.representative_point() if not reg.contains(reg.centroid) else reg.centroid
                setattr(P, a, (c_.x, c_.y))
        rpaths.append((P, p.pid))
    if not rpaths:
        return dict(segments=[], vias=list(vias_new))
    TR.paths = list(paths)
    _export(TR, rpaths)
    sig_paths = [P for P, _ in rpaths]
    for P in sig_paths:                       # centre exits
        if P.cr:
            if P.r0 is not None:
                P.x0 = tuple(P.p0)
            if P.r1 is not None:
                P.x1 = tuple(P.p1)
    sig = rubber.Sig(T, sig_paths, TR.edges)
    rounds = 12 if left > 60 else 6 if left > 25 else 2
    Rr, _ = rubber.realise(T, sig, rounds=rounds, gain=0.6, wrap=64 if left > 25 else 0, wrap_mode="select",
                           wrap_squeezed=True, freeze_free=True, rung_legal=True)
    if left > 15:
        rubber.polish(Rr, rounds=12, damp=True, greedy=40)
    return rubber.to_route(Rr, list(vias_new))


def solve(win, budget_s):
    t0 = time.time()
    bd, su, rules = rules_for(win)
    R = win.R
    layers = list(rules.g.layers)
    log = (lambda s: LOG("[%5.1fs] %s" % (time.time() - t0, s)))
    T0 = toporoute.WinTopo(bd, rules, win.region, layers=layers, fixed=win.fixed, log=log)
    TR0 = _setup_tr(toporoute.TopoRouter(T0, [], {}, log=log))
    conns = []
    info = dict(groups=0, conns=0)
    for net in win.nets:
        gr = _groups(T0, net, win.region, layers)
        info["groups"] += len(gr)
        if len(gr) < 2:
            continue
        ed = []
        for i in range(len(gr)):
            for j in range(i + 1, len(gr)):
                d, _, _ = _gdist(T0, gr[i], gr[j])
                ed.append((d + (0.0 if gr[i][1] & gr[j][1] else 1.0), i, j))
        ed.sort()
        par = list(range(len(gr)))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        for d, i, j in ed:
            if find(i) != find(j):
                par[find(i)] = find(j)
                conns.append(Conn(len(conns), net, float(win.widths.get(net, rules.default_w)), gr[i], gr[j]))
    info["conns"] = len(conns)
    if not conns:
        return dict(segments=[], vias=[]), info
    vias_plan = []
    for c in conns:
        c.plans = _plans(T0, TR0, c, win, R, win.region)
    for c in sorted(conns, key=lambda c: (bool(c.plans), c.cid)):
        c.plans += _topo_via_plans(T0, TR0, c, win, R, win.region, vias_plan)
        c.pi = 0
        if c.plans and c.plans[0][0] == "V":
            vias_plan.append(dict(net=c.net, x=c.plans[0][3][0], y=c.plans[0][3][1], d=R.VIA_D, drill=R.VIA_DRILL))
    log("%d connections, plans: %s" % (len(conns), [len(c.plans) for c in conns]))
    best = None
    it = 0
    seen = set()
    while True:
        it += 1
        key = tuple(c.pi for c in conns)
        seen.add(key)
        vias_new = []
        for c in conns:
            if c.plans and c.pi < len(c.plans) and c.plans[c.pi][0] == "V":
                pl = c.plans[c.pi]
                vias_new.append(dict(net=c.net, x=pl[3][0], y=pl[3][1], d=R.VIA_D, drill=R.VIA_DRILL))
        T = toporoute.WinTopo(bd, rules, win.region, layers=layers, fixed=dict(
            segments=win.fixed["segments"], vias=win.fixed["vias"] + vias_new), log=None)
        fm = _feat_map(T0, T)
        vfeat = {}
        for f in T.features:
            if f.kind == "fixed" and f.core.geom_type == "Point":
                vfeat[(f.net, round(f.core.x, 4), round(f.core.y, 4))] = f.fid
        paths, terms, owner = [], {}, []
        for c in conns:
            if not c.plans or c.pi >= len(c.plans):
                continue
            pl = c.plans[c.pi]
            if pl[0] == "L":
                legs = [(pl[1], [fm[f] for f in c.X[0]], [fm[f] for f in c.Y[0]])]
            else:
                vf = vfeat.get((c.net, pl[3][0], pl[3][1]))
                legs = [(pl[1], [fm[f] for f in c.X[0]], [vf]), (pl[2], [vf], [fm[f] for f in c.Y[0]])]
            for L, A, B in legs:
                A = [f for f in A if f is not None and L in T.features[f].layers]
                B = [f for f in B if f is not None and L in T.features[f].layers]
                pid = len(paths)
                paths.append(_P(pid, c.net, L, c.w))
                terms[pid] = (frozenset(A) or None, frozenset(B) or None)
                owner.append(c.cid)
        TR = _setup_tr(toporoute.TopoRouter(T, paths, terms, log=log))
        left = budget_s - (time.time() - t0)
        TR.negotiate(rounds=30, budget=max(5.0, 0.3 * left))
        ov = TR.over()
        bad_links = {(L, lid) for L, lid, _, _ in ov}
        bad = set()
        for p in paths:
            if p.pid not in TR.route or TR._uses(p, TR.route[p.pid], bad_links):
                bad.add(owner[p.pid])
        left = budget_s - (time.time() - t0)
        cop = _realise(win, T, TR, paths, vias_new, left)
        J = wb.judge(win, cop)
        score = (J["unconn"], J["viol"], J.get("out_mm", 0.0) > 0)
        log("iteration %d: %d paths, %d unrouted, %d over links -> unconn %d viol %d"
            % (it, len(paths), sum(1 for p in paths if p.pid not in TR.route), len(ov), J["unconn"], J["viol"]))
        if best is None or score < best[0]:
            best = (score, cop, it)
        if score[:2] == (0, 0) or time.time() - t0 > budget_s * 0.6:
            break
        # next plan set: the bad connections move on; when none is bad, the connections in violations move on
        movers = set(bad)
        if not movers:
            vn = {n for n, d in J["nets"].items() if d["viol"] or d["islands"] > d["target"]}
            movers = {c.cid for c in conns if c.net in vn}
        moved = False
        for c in conns:
            if c.cid in movers and c.pi + 1 < len(c.plans):
                c.pi += 1
                moved = True
        if not moved or tuple(c.pi for c in conns) in seen:
            break
    info.update(plan_iters=it, best_iter=best[2], best_unconn=best[0][0], best_viol=best[0][1])
    return best[1], info
