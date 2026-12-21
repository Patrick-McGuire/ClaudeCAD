"""I002 WindowBench solver: topological PathFinder on the exact-capacity triangulation (pnr/toporoute.py) + simultaneous
ordered rubber-band realisation (pnr/rubber.py, the I003 follow-up settings).

Per window:
  1. WinTopo: topo.Topo of the region (obstacles within 0.8 mm, region border = keep-out ring), true rules of the judge
     setup.
  2. Terminal groups per window net: its pads and fixed copper (ports included) touching the region, joined into
     copper-connected groups (shared layer + touching; vias / PTH pads join layers).  Connections = Kruskal tree over
     the groups (distance + 1 mm when no common layer).
  3. Plan per connection: one layer (each common layer, cheapest alone in the empty sketch first) or a via at a legal
     site (true-rule clearances to every fixed obstacle and the other planned vias) between a layer of each side.
  4. Topological negotiation (pnr/toporoute.TopoRouter) of all paths at once on the planar sketch; a connection whose
     path stays unrouted / over capacity moves to its next plan (vias are fixed features, so the triangulation is
     rebuilt), while the budget lasts; keep-best by (unrouted, over-capacity links).
  5. rubber.realise of the signature (gain 0.6, nested wraps Q 64, select, squeezed), returned as segments + vias.
"""
import collections, math, os, sys, time

import numpy as np
import shapely
from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wb  # noqa: E402
import topo, rubber, toporoute  # noqa: E402

LOG = print if os.environ.get("I002_LOG") else (lambda *a: None)
_RULES = {}
VIA_STEP = 0.05          # via-site grid (mm)
NEG_FRAC = 0.45          # share of the budget for planning + negotiation (the rest: realisation)


def rules_for(win):
    key = (win.board, wb.setup_key(win.setup))
    if key not in _RULES:
        _RULES.clear()
        bd = wb.load_board(win.board)
        su = wb.judge_setup(win.setup)
        _RULES[key] = (bd, su, topo.Rules(bd, su, true_rules=bool(su.get("true_rules"))))
    return _RULES[key]


class Conn:
    __slots__ = ("cid", "net", "w", "X", "Y", "plans", "pi")

    def __init__(self, cid, net, w, X, Y):
        self.cid, self.net, self.w, self.X, self.Y = cid, net, w, X, Y
        self.plans = []
        self.pi = 0


def _groups(T, net, region, layers):
    """copper-connected groups of the net's pads / fixed copper that touch the region: [(fids, layer set)]"""
    fs = [f for f in T.features if f.net == net and f.kind in ("pad", "fixed") and f.shape.intersects(region)]
    par = list(range(len(fs)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for i in range(len(fs)):
        for j in range(i + 1, len(fs)):
            if fs[i].layers & fs[j].layers and fs[i].shape.distance(fs[j].shape) <= 1e-6:
                par[find(i)] = find(j)
    gs = collections.defaultdict(list)
    for i, f in enumerate(fs):
        gs[find(i)].append(f)
    out = []
    for k in sorted(gs, key=lambda k: min(f.fid for f in gs[k])):
        ls = set()
        for f in gs[k]:
            ls |= f.layers
        out.append(([f.fid for f in gs[k]], ls & set(layers)))
    return out


def _gdist(T, A, B):
    ga = shapely.union_all([T.features[f].shape for f in A[0]])
    gb = shapely.union_all([T.features[f].shape for f in B[0]])
    return ga.distance(gb), ga, gb


def _via_sites(T, win, R, net, vias_other, region):
    """legal via centres (grid VIA_STEP) for `net`: true-rule clearance to every fixed feature of other nets, the
    region, holes, the board edge, and the planned vias of other nets"""
    x0, y0, x1, y1 = region.bounds
    rv = R.VIA_D / 2
    xs = np.arange(x0 + rv, x1 - rv + 1e-9, VIA_STEP)
    ys = np.arange(y0 + rv, y1 - rv + 1e-9, VIA_STEP)
    if not len(xs) or not len(ys):
        return np.zeros((0, 2))
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    ok = shapely.contains_xy(region.buffer(-rv), P[:, 0], P[:, 1])
    pts = shapely.points(P[:, 0], P[:, 1])
    tree = shapely.STRtree(pts)
    for f in T.features:
        if f.kind == "keepout":
            if f.ring is not None and f.core.length > 0:
                pass
            continue
        if f.kind in ("pad", "fixed") and f.net == net:
            continue
        if f.kind == "hole":
            need = max(rv + T.R.HOLE_CLR, R.VIA_DRILL / 2 + R.H2H)
        elif f.kind == "edge":
            need = rv + T.R.EDGE
        else:
            need = rv + T.obs_clr(f.fid, net)
        idx = tree.query(f.shape, predicate="dwithin", distance=need - 1e-6)
        ok[idx] = False
    for v in vias_other:
        need = R.VIA_VIA if v["net"] != net else R.OWN_VIA_MIN
        idx = tree.query(Point(v["x"], v["y"]), predicate="dwithin", distance=need)
        ok[idx] = False
    return P[ok]


def _plans(T, TR0, c, win, R, region):
    """candidate plans of a connection: ('L', layer, cost alone) for each routable common layer, then via plans"""
    plans = []
    for L in sorted(c.X[1] & c.Y[1]):
        src = [f for f in c.X[0] if L in T.features[f].layers]
        dst = [f for f in c.Y[0] if L in T.features[f].layers]
        p = _P(0, c.net, L, c.w)
        TR0.paths = [p]
        TR0.term = {0: (frozenset(src), frozenset(dst))}
        st = TR0.search(p)
        if st is not None:
            plans.append(("L", L, TR0.last_cost))
    plans.sort(key=lambda x: x[2])
    return plans


class _P:
    __slots__ = ("pid", "net", "layer", "w")

    def __init__(self, pid, net, layer, w):
        self.pid, self.net, self.layer, self.w = pid, net, layer, w


def _via_plans(T, c, win, R, region, vias_other, ga, gb, k=3):
    """up to k via plans ('V', L1, L2, (x, y), score): best sites by distance X -> site -> Y"""
    sites = _via_sites(T, win, R, c.net, vias_other, region)
    if not len(sites):
        return []
    pts = shapely.points(sites[:, 0], sites[:, 1])
    out = []
    for L1 in sorted(c.X[1]):
        for L2 in sorted(c.Y[1]):
            if L1 == L2:
                continue
            gx = shapely.union_all([T.features[f].shape for f in c.X[0] if L1 in T.features[f].layers])
            gy = shapely.union_all([T.features[f].shape for f in c.Y[0] if L2 in T.features[f].layers])
            if gx.is_empty or gy.is_empty:
                continue
            sc = shapely.distance(pts, gx) + shapely.distance(pts, gy)
            order = np.argsort(sc, kind="stable")
            chosen = []
            for i in order:
                q = sites[i]
                if all(math.hypot(q[0] - a[0], q[1] - a[1]) > 0.4 for a in chosen):
                    chosen.append((float(q[0]), float(q[1])))
                    out.append(("V", L1, L2, (round(float(q[0]), 4), round(float(q[1]), 4)), float(sc[i])))
                if len(chosen) >= k:
                    break
    out.sort(key=lambda x: x[4])
    return out[:k]


def _build(win, bd, rules, layers, conns, vias_new, log):
    fixed = dict(segments=win.fixed["segments"], vias=win.fixed["vias"] + vias_new)
    T = toporoute.WinTopo(bd, rules, win.region, layers=layers, fixed=fixed, log=log)
    # map group fids (built on the base topo) to this topo: by identity of the geometry
    return T


def _feat_map(T0, T):
    """fid in T0 -> fid in T (same kind / net / core) for pads and fixed copper"""
    key = lambda f: (f.kind, f.net, f.ref, f.num, round(f.r, 6), f.core.wkb)
    idx = {key(f): f.fid for f in T.features if f.kind in ("pad", "fixed")}
    return {f.fid: idx.get(key(f)) for f in T0.features if f.kind in ("pad", "fixed")}


def solve(win, budget_s):
    t0 = time.time()
    bd, su, rules = rules_for(win)
    R = win.R
    g = rules.g
    layers = list(g.layers)
    log = (lambda s: LOG("[%5.1fs] %s" % (time.time() - t0, s)))
    T0 = toporoute.WinTopo(bd, rules, win.region, layers=layers, fixed=win.fixed, log=log)
    TR0 = toporoute.TopoRouter(T0, [], {}, log=log)
    # ---- terminal groups and connections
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
    # ---- plans
    vias_new = []
    for c in conns:
        c.plans = _plans(T0, TR0, c, win, R, win.region)
    for c in sorted(conns, key=lambda c: (bool(c.plans), c.cid)):
        _, ga, gb = _gdist(T0, c.X, c.Y)
        vp = _via_plans(T0, c, win, R, win.region, vias_new, ga, gb)
        c.plans += vp
        c.pi = 0
        if c.plans and c.plans[0][0] == "V":
            vias_new.append(dict(net=c.net, x=c.plans[0][3][0], y=c.plans[0][3][1], d=R.VIA_D, drill=R.VIA_DRILL))
    log("%d connections, plans: %s" % (len(conns), [len(c.plans) for c in conns]))
    best = None
    neg_end = t0 + budget_s * NEG_FRAC
    it = 0
    while True:
        it += 1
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
        TR = toporoute.TopoRouter(T, paths, terms, log=log)
        left = max(5.0, neg_end - time.time())
        TR.negotiate(rounds=30, budget=left)
        ov = TR.over()
        bad_links = {(L, lid) for L, lid, _, _ in ov}
        bad = set()
        for p in paths:
            if p.pid not in TR.route or TR._uses(p, TR.route[p.pid], bad_links):
                bad.add(owner[p.pid])
        unr = sum(1 for p in paths if p.pid not in TR.route)
        score = (unr, len(ov), sum(x[2] for x in ov))
        log("iteration %d: %d paths, %d unrouted, %d over-capacity links, crossings %d"
            % (it, len(paths), unr, len(ov), TR.check_planar()))
        for p in paths:
            if p.pid not in TR.route:
                c = conns[owner[p.pid]]
                log("  unrouted path %d %s %s plan %s src %s dst %s" % (p.pid, p.net, p.layer, c.plans[c.pi][:4],
                    sorted(T.describe(f) for f in (terms[p.pid][0] or ())),
                    sorted(T.describe(f) for f in (terms[p.pid][1] or ()))))
        if best is None or score < best[0]:
            best = (score, T, TR, paths, vias_new, [c.pi for c in conns])
        if not bad or time.time() > neg_end:
            break
        moved = False
        for c in conns:
            if c.cid in bad and c.pi + 1 < len(c.plans):
                c.pi += 1
                moved = True
        if not moved:
            break
    score, T, TR, paths, vias_new, pis = best
    info.update(unrouted_paths=score[0], over_links=score[1], over_excess=round(score[2], 4), plan_iters=it,
                vias=len(vias_new), crossings=TR.check_planar(), neg_s=round(time.time() - t0, 1))
    # ---- realise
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
    sig_paths = []
    for P, pid in rpaths:
        sig_paths.append(P)
    # export the crossings with the router's own path objects, then copy to rubber paths
    TR.paths = [p for p in paths]
    for P, pid in rpaths:
        pass
    _export(TR, rpaths)
    sig = rubber.Sig(T, sig_paths, TR.edges)
    if not sig_paths:
        return dict(segments=[], vias=vias_new), info
    left = budget_s - (time.time() - t0)
    rounds = 12 if left > 60 else 6 if left > 25 else 2
    Rr, rinfo = rubber.realise(T, sig, rounds=rounds, gain=0.6, wrap=64 if left > 25 else 0,
                               wrap_mode="select", wrap_squeezed=True)
    out = rubber.to_route(Rr, vias_new)
    info.update(realise_s=round(time.time() - t0 - info["neg_s"], 1), paths=len(sig_paths))
    return out, info


def _export(TR, rpaths):
    """the signature crossings of each routed path onto its rubber.Path (TopoRouter.signature on the router's paths)"""
    class _Tmp:
        __slots__ = ("pid", "net", "layer", "w", "cr", "x0", "x1")
    tmp = []
    for p in TR.paths:
        q = _Tmp()
        q.pid, q.net, q.layer, q.w = p.pid, p.net, p.layer, p.w
        tmp.append(q)
    keep = TR.paths
    TR.paths = tmp
    # signature() builds a rubber.Sig over TR.paths; only the crossings are needed here
    for q in tmp:
        if q.pid not in TR.route:
            q.cr, q.x0, q.x1 = [], None, None
    routed = [q for q in tmp if q.pid in TR.route]
    TR.paths = routed
    try:
        TR.signature()
    finally:
        TR.paths = keep
    byid = {q.pid: q for q in routed}
    for P, pid in rpaths:
        q = byid[pid]
        P.cr, P.x0, P.x1 = q.cr, q.x0, q.x1
