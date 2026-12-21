"""viaplan.py - ideas100 I099: via planning jointly with the topology (cluster re-plan, option b of the brief).

Used only by pnr/topoflow.py with `--viaplan cluster` (opt-in; nothing else imports it).

One re-plan step works on the live TopoRouter sketch of the current via plan, after a negotiation:

 1. failing legs = unrouted legs + the legs through over-capacity links + the legs of crossing chord pairs.
 2. cluster vias = the vias those legs end on, foreign vias whose copper is within CL_GAP of a failing leg's pad or
    via, the via features of the over-capacity links, and (one ring) the vias within CL_RING of those.  Every leg
    ending on a cluster via and every failing leg is ripped from the sketch (the cluster legs).
 3. candidate sites per cluster via: exact legal centres (pnr/viasites.py slack against pads, drills, holes, edge,
    keep-outs and the NON-cluster vias) within REACH of the via, thinned to >= THIN mm apart, its current site always
    included when legal.
 4. cost of via j at site q (all priced in the sketch without the cluster legs):
      * route: sum over j's legs of the A* cost from the leg's other terminal to q (toporoute goal_xy search, crossing
        mode with XPEN per crossed path), INF -> the site is dropped;
      * obstruction (the via as a capacity resource of the topology): on every layer, each corridor link whose
        triangles the via's disk (+ clearance) touches must still pass its routed demand beside the via:
        excess = required(through nets) + d + clr - d0 > 0 costs W_OBS x (excess / pitch + 0.5);
      * pin exits: a foreign cluster-leg pad that the via leaves no track passage to (copper gap < w + 2 clr) costs
        W_PIN (the via seals that side of the pin: I095's USB_HOST via 0.355 mm off U1.40);
      * displacement W_MOVE x |q - q0| and the tabu penalties of earlier plans (below).
 5. joint choice: one site per cluster via, no two chosen sites in exact via-via conflict (copper clearance, hole
    clearance, hole-to-hole), minimum total cost: the I054 MILP (viasites.assign, HiGHS) over all cluster vias at once.
 6. feedback (logic-based Benders loop in topoflow): the next negotiation judges the plan; every site chosen for a
    cluster via within TABU_R of a leg that still fails gets W_TABU more (persistent across iterations), so the next
    MILP is pushed away from site combinations the topology rejected.  topoflow keeps the best iteration.
"""
import collections
import math

import numpy as np
from shapely.geometry import Point

import rubber
import toporoute

REACH = 1.5          # mm: candidate sites around a cluster via
STEP = 0.05          # mm: candidate grid
THIN = 0.15          # mm: min spacing of kept candidates
NCAND = 28           # candidates per via
NWIDE = 24           # extra connection-wide candidates per via (0: local only)
WIDE_THIN = 0.3
BLOCKERS = True      # cluster += vias of the paths the failing legs cross
CL_GAP = 0.6         # mm copper gap: a foreign via this close to a failing leg's terminal joins the cluster
CL_RING = 0.8        # mm centre distance: vias this close to a cluster via join it (one ring)
MAX_CLUSTER = 24
XPEN = 5.0           # mm per crossed path in the site pricing
W_OBS = 3.0
W_PIN = 25.0         # per foreign terminal pad a site leaves no track passage to
W_MOVE = 0.5
W_TABU = 3.0
TABU_R = 1.2


def failing(TR, paths):
    """pids of the failing legs: unrouted, through an over-capacity link, or in a crossing chord pair"""
    bad = {p.pid for p in paths if p.pid not in TR.route and None not in TR.term[p.pid]}
    for L, lid, ex, nets in TR.over():
        ln = TR.G[L].links[lid]
        for key in list(ln.through) + [k for e in (0, 1) for k in ln.tA[e] + ln.tB[e]]:
            if key[0] >= 0:
                bad.add(key[0])
    det = []
    if TR.check_planar(det):
        for d in det:
            bad.add(d[2][2][0])
            bad.add(d[3][2][0])
    return bad


def _vxy(v):
    return float(v["x"]), float(v["y"])


def _shape(g, vias, t):
    if t[0] == "pad":
        return g.pads[t[1]]["poly"]
    v = vias[t[1]]
    return Point(_vxy(v)).buffer(float(v["d"]) / 2, quad_segs=16)


def cluster(TR, g, vias, paths, bad, log):
    """cluster via indices for the failing legs"""
    T = TR.T
    C = []

    def add(j):
        if j not in C:
            C.append(j)
    for pid in sorted(bad):
        p = paths[pid]
        for t in (p.t0, p.t1):
            if t[0] == "via":
                add(t[1])
    for pid in sorted(bad):
        p = paths[pid]
        for t in (p.t0, p.t1):
            sh = _shape(g, vias, t)
            for j, v in enumerate(vias):
                if v["net"] == p.net:
                    continue
                if sh.distance(Point(_vxy(v))) - float(v["d"]) / 2 < CL_GAP:
                    add(j)
    for L, lid, ex, nets in TR.over():
        ln = TR.G[L].links[lid]
        for f in (ln.fa, ln.fb):
            F = T.features[f]
            if F.kind == "fixed" and F.core.geom_type == "Point":
                for j, v in enumerate(vias):
                    if v["net"] == F.net and Point(_vxy(v)).distance(F.core) < 1e-4:
                        add(j)
    # the blockers: vias of the paths each failing leg crosses in crossing mode (their plan is re-made with it)
    if BLOCKERS:
        for pid in sorted(bad):
            p = paths[pid]
            if None in TR.term[p.pid]:
                continue
            st = TR.route.get(pid)
            if st is not None:
                TR.ripup(p)
            r = TR.search(p, xpen=XPEN)
            if st is not None:
                TR.insert(p, st)
            if r is None:
                continue
            for q in sorted({k[0] for k in r[1]} - {pid}):
                for t in (paths[q].t0, paths[q].t1):
                    if t[0] == "via":
                        add(t[1])
    core = list(C)
    for j in core:
        xj, yj = _vxy(vias[j])
        for k, v in enumerate(vias):
            if k not in C and math.hypot(v["x"] - xj, v["y"] - yj) < CL_RING:
                add(k)
    if len(C) > MAX_CLUSTER:
        log("  viaplan: cluster of %d vias cut to %d" % (len(C), MAX_CLUSTER))
        C = C[:MAX_CLUSTER]
    return C


def _feat_index(T):
    pads, pts = {}, collections.defaultdict(list)
    for f in T.features:
        if f.kind == "pad":
            for L in f.layers:
                pads[(f.ref, f.num, f.net, L)] = f.fid
        elif f.kind == "fixed" and f.core.geom_type == "Point":
            for L in f.layers:
                pts[(f.net, L)].append(f)
    return pads, pts


def _feat(idx, g, vias, t, L):
    pads, pts = idx
    if t[0] == "pad":
        p = g.pads[t[1]]
        return pads.get((p["ref"], p["num"], p["net"], L))
    v = vias[t[1]]
    q = Point(_vxy(v))
    for f in pts.get((v["net"], L), ()):
        if f.core.distance(q) < 1e-4:
            return f.fid
    return None


def _price(TR, net, L, w, fs, goal):
    p = toporoute_tmp(net, L, w)
    TR.term[-1] = (frozenset(fs), frozenset())
    try:
        toporoute.TopoRouter.search(TR, p, xpen=XPEN, goal_xy=goal)
        return TR.last_cost
    finally:
        del TR.term[-1]


class toporoute_tmp:
    __slots__ = ("pid", "net", "layer", "w")

    def __init__(self, net, layer, w):
        self.pid, self.net, self.layer, self.w = -1, net, layer, w


def _link_index(TR):
    for L, G in TR.G.items():
        if not hasattr(G, "tri_link"):
            G.tri_link = {}
            for ln in G.links:
                for t in ln.tris:
                    G.tri_link[int(t)] = ln.lid


def obstruction(TR, x, y, d, net, layers):
    """cost of a via (diameter d, net) at (x, y) as a resource of the routed sketch: corridor links it sits in must
    still pass their routed demand beside it"""
    T = TR.T
    clr = T.R.clr(net)
    r = d / 2 + clr
    pts = [(x, y)] + [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12,
                                                                                         endpoint=False)]
    tot = 0.0
    for L in layers:
        G = TR.G[L]
        lids = set()
        for (px, py) in pts:
            t = T.locate(L, px, py)
            if t >= 0 and t in G.tri_link:
                lids.add(G.tri_link[t])
        for lid in lids:
            ln = G.links[lid]
            nets = TR.link_nets(G, ln)
            if not nets:
                continue
            # the via's own net passing beside it needs no clearance to it
            need = TR.required(ln, nets) + d + clr
            ex = need - ln.d0
            if ex > TR.tol:
                pitch = max(nets.values()) + clr
                tot += W_OBS * (ex / pitch + 0.5)
    return tot


def feedback(TR, g, vias, paths, log, state):
    """after the negotiation of a plan made by replan(): every site chosen for a cluster via within TABU_R of a leg
    that still fails gets W_TABU more (persistent)"""
    tabu = state.setdefault("tabu", collections.defaultdict(float))
    prev = state.get("chosen") or {}
    bad = failing(TR, paths)
    hit = 0
    for pid in sorted(bad):
        p = paths[pid]
        pts = [rubber._tpoint(g, dict(vias=vias), t, None) for t in (p.t0, p.t1)]
        for j, key in prev.items():
            if any(math.hypot(key[0] - a, key[1] - b) < TABU_R for a, b in pts):
                tabu[(j, key)] += W_TABU
                hit += 1
    log("  viaplan: feedback: %d failing legs, tabu +%d (via, site) penalties" % (len(bad), hit))
    return len(bad)


def reset_obstacles(F, vias):
    F.extra = []
    for v in vias:
        F.add_via(float(v["x"]), float(v["y"]), float(v["d"]), float(v.get("drill", 0.3)), v["net"])


def pricing_sketch(bd, rules, g, layers, vias, paths, skip, rip, log):
    """the sketch the sites are priced in: a topology WITHOUT the cluster vias (else a cluster via still seals the pin
    exits the re-plan is meant to open), every non-cluster leg routed by one PathFinder round (no history), the cluster
    legs (rip) left out.  Returns (T2, TR2, paths2)."""
    import time
    import topo
    import topoflow
    t = time.time()
    P2 = [topoflow.leg_path(g, vias, p.pid, p.net, p.layer, p.w, p.t0, p.t1) for p in paths]
    fixed = dict(segments=[], vias=[dict(net=v["net"], x=v["x"], y=v["y"], d=v["d"]) for j, v in enumerate(vias)
                                    if j not in skip])
    T2 = topo.Topo(bd, rules, layers=layers, fixed=fixed, log=lambda s: None)
    terms = toporoute.terminal_features(T2, P2, g)
    for pid in rip:
        terms[pid] = (terms[pid][0], None)
    TR2 = topoflow.TopoRouterNR(T2, P2, terms)
    TR2.exit_pen, TR2.deep_exits, TR2.free_exits, TR2.rungs, TR2.rung_max = 20.0, True, True, True, 0.65
    TR2.negotiate(rounds=1, pres0=0.5, pres_mult=1.0, hist_fac=0.0)
    TR2.hist = {}
    for pid in rip:
        if pid in TR2.route:
            TR2.ripup(P2[pid])
    TR2._req_cache.clear()
    log("  viaplan: pricing sketch without %d cluster vias: %d / %d legs routed, %d over-capacity links (%.0fs)"
        % (len(skip), len(TR2.route), len(P2) - len(rip), len(TR2.over()), time.time() - t))
    return T2, TR2, P2


def replan(T, TR, g, layers, vias, paths, F, log, state, bd=None, rules=None):
    """one joint cluster re-plan (module docstring); edits vias in place.  state: dict kept across iterations
    (tabu penalties, history).  bd / rules given: the sites are priced in a sketch without the cluster vias
    (pricing_sketch), else in the live sketch.  Returns the number of vias moved."""
    from viasites import assign
    tabu = state.setdefault("tabu", collections.defaultdict(float))
    bad = failing(TR, paths)
    if not bad:
        return 0
    C = cluster(TR, g, vias, paths, bad, log)
    log("  viaplan: %d failing legs %s, cluster %d vias %s"
        % (len(bad), sorted({paths[i].net for i in bad}), len(C), sorted({vias[j]["net"] for j in C})))
    if not C:
        return 0
    Cs = set(C)
    byvia = collections.defaultdict(list)
    for p in paths:
        for side, t in ((0, p.t0), (1, p.t1)):
            if t[0] == "via" and t[1] in Cs:
                byvia[t[1]].append((p.pid, side))
    rip = set(bad) | {pid for j in C for pid, _ in byvia[j]}
    if bd is not None:
        T, TR, paths = pricing_sketch(bd, rules, g, layers, vias, paths, Cs, rip, log)
    snap = TR.snapshot()
    for pid in sorted(rip):
        if pid in TR.route:
            TR.ripup(paths[pid])
    TR._req_cache.clear()
    _link_index(TR)
    idx = _feat_index(T)
    # obstacles without the cluster vias
    cxy = [(_vxy(vias[j]), vias[j]["net"]) for j in C]

    def is_cluster(it):
        c = it[0].centroid
        return any(it[2] == n and c.distance(Point(q)) < 1e-6 for q, n in cxy)
    keep = [it for it in F.extra if not is_cluster(it)]
    saved = F.extra
    F.extra = keep
    # foreign pads of the cluster legs (pin-exit sealing)
    cpads = {}
    for p in paths:
        for t in (p.t0, p.t1):
            if t[0] == "pad" and g.pads[t[1]]["kind"] == "smd":
                cpads[t[1]] = (p.net, max(p.w, cpads.get(t[1], (None, 0.0))[1]))
    opts = []
    try:
        for jj, j in enumerate(C):
            v = vias[j]
            x0, y0 = _vxy(v)
            d, dr = float(v["d"]), float(v.get("drill", 0.3))
            n = int(round(REACH / STEP))
            gx, gy = np.meshgrid(np.arange(-n, n + 1) * STEP, np.arange(-n, n + 1) * STEP)
            X, Y = x0 + gx.ravel(), y0 + gy.ravel()
            r = np.hypot(gx.ravel(), gy.ravel())
            m = r <= REACH + 1e-9
            X, Y, r = X[m], Y[m], r[m]
            s = F.slack(X, Y, F.probe_via(d, dr), net=v["net"])
            ok = np.nonzero(s >= 1e-3)[0]
            ok = ok[np.lexsort((-s[ok], r[ok]))]
            sites = []
            for i in ok:
                q = (float(X[i]), float(Y[i]))
                if all(math.hypot(q[0] - o[0], q[1] - o[1]) >= THIN - 1e-9 for o in sites):
                    sites.append(q)
            # spread: the nearest NCAND / 2 plus an even subsample of the rest
            if len(sites) > NCAND:
                h = NCAND // 2
                rest = sites[h:]
                sites = sites[:h] + [rest[int(k)] for k in np.linspace(0, len(rest) - 1, NCAND - h)]
            legs = byvia[j]
            if NWIDE and legs:
                # connection-wide sites: anywhere between the via's legs' other terminals (a via of a pad-to-pad
                # connection may sit at either end or in between), ranked by the Euclidean detour
                oth = np.array([rubber._tpoint(g, dict(vias=vias), paths[pid].t1 if side == 0 else paths[pid].t0, None)
                                for pid, side in legs], float)
                lo, hi = oth.min(0) - 0.5, oth.max(0) + 0.5
                X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, 0.1), np.arange(lo[1], hi[1] + 1e-9, 0.1))
                X, Y = X.ravel(), Y.ravel()
                s = F.slack(X, Y, F.probe_via(d, dr), net=v["net"])
                ok = np.nonzero(s >= 1e-3)[0]
                det = np.zeros(len(ok))
                for o in oth:
                    det += np.hypot(X[ok] - o[0], Y[ok] - o[1])
                nw = 0
                for i in ok[np.argsort(det, kind="stable")]:
                    q = (float(X[i]), float(Y[i]))
                    if all(math.hypot(q[0] - o[0], q[1] - o[1]) >= WIDE_THIN for o in sites):
                        sites.append(q)
                        nw += 1
                        if nw >= NWIDE:
                            break
            nsite = 0
            for q in sites:
                cost = W_MOVE * math.hypot(q[0] - x0, q[1] - y0)
                for pid, side in legs:
                    p = paths[pid]
                    other = p.t1 if side == 0 else p.t0
                    if other[0] == "via" and other[1] in Cs:
                        # via-to-via leg inside the cluster: both ends move, Euclidean proxy
                        xo, yo = _vxy(vias[other[1]])
                        cost += math.hypot(q[0] - xo, q[1] - yo)
                        continue
                    fo = _feat(idx, g, vias, other, p.layer)
                    if fo is None:
                        cost = math.inf
                        break
                    c = _price(TR, p.net, p.layer, p.w, [fo], q)
                    cost += c
                    if not c < math.inf:
                        break
                if not cost < 1e8:
                    continue
                rc = cost
                ob = obstruction(TR, q[0], q[1], d, v["net"], layers)
                pin = 0.0
                for pi, (pn, pw) in cpads.items():
                    if pn == v["net"]:
                        continue
                    gap = g.pads[pi]["poly"].distance(Point(q)) - d / 2
                    if gap < pw + 2 * T.R.pair(pn, v["net"]):
                        pin += W_PIN
                key = (round(q[0], 3), round(q[1], 3))
                tb = tabu.get((j, key), 0.0)
                cost = rc + ob + pin + tb
                opts.append(dict(job=jj, via=q, d=d, drill=dr, net=v["net"], cost=cost, key=key,
                                 parts=(round(rc, 2), round(ob, 2), round(pin, 2), round(tb, 2))))
                nsite += 1
            if not nsite:
                # nothing priced: keep the via where it is (a plain option at a high cost)
                key = (round(x0, 3), round(y0, 3))
                opts.append(dict(job=jj, via=(x0, y0), d=d, drill=dr, net=v["net"], cost=50.0, key=key))
            mine = sorted((o for o in opts if o["job"] == jj), key=lambda o: o["cost"])
            cur = [o for o in mine if math.hypot(o["via"][0] - x0, o["via"][1] - y0) < 1e-6]
            log("  viaplan: via %d %s: %d legal sites, %d priced, best %.2f %s (route, obstruction, pin, tabu), "
                "current %s" % (j, v["net"], len(sites), nsite, mine[0]["cost"] if mine else math.inf,
                                mine[0].get("parts") if mine else None, cur[0].get("parts") if cur else "illegal"))
    finally:
        F.extra = saved
        TR.restore(snap)
        TR._req_cache.clear()
    # exact via-via conflicts between candidates of different cluster vias
    pairs = []
    for a in range(len(opts)):
        A = opts[a]
        for b in range(a + 1, len(opts)):
            B = opts[b]
            if A["job"] == B["job"]:
                continue
            dd = math.hypot(A["via"][0] - B["via"][0], A["via"][1] - B["via"][1])
            if dd > 2.5:
                continue
            need = A["drill"] / 2 + B["drill"] / 2 + F.h2h
            if A["net"] != B["net"]:
                c = T.R.pair(A["net"], B["net"])
                need = max(need, A["d"] / 2 + B["d"] / 2 + c, A["drill"] / 2 + F.hole_clr + B["d"] / 2,
                           A["d"] / 2 + F.hole_clr + B["drill"] / 2)
            if dd < need + 1e-3:
                pairs.append((a, b))
    pairs = np.array(pairs, np.int64).reshape(-1, 2)
    choice = assign(opts, len(C), pairs, big=200.0, log=log)
    moved = 0
    chosen = {}
    for jj, j in enumerate(C):
        k = choice[jj]
        if k is None:
            continue
        o = opts[k]
        v = vias[j]
        chosen[j] = o["key"]
        if math.hypot(o["via"][0] - v["x"], o["via"][1] - v["y"]) > 1e-6:
            log("  viaplan: via %d %s (%.3f, %.3f) -> (%.3f, %.3f) cost %.2f" % (j, v["net"], v["x"], v["y"],
                                                                                o["via"][0], o["via"][1], o["cost"]))
            v["x"], v["y"] = round(o["via"][0], 4), round(o["via"][1], 4)
            moved += 1
    state["chosen"] = chosen
    # the obstacle model follows the plan
    keep = [it for it in F.extra if not is_cluster(it)]
    F.extra = keep
    for j in C:
        v = vias[j]
        F.add_via(v["x"], v["y"], float(v["d"]), float(v.get("drill", 0.3)), v["net"])
    return moved


def window_repair(TR, paths, g, vias, log, radius=2.0, grow=1.0, tries=8, rounds=25, seed=0, depth=2):
    """local re-negotiation around the open legs of a FEASIBLE sketch (no crossing, no over-capacity link; the open
    legs are unrouted): rip every path with a terminal within `radius` (+ grow per try) of an open leg's terminal,
    re-negotiate them (TopoRouter.negotiate, the open legs first, the rest in a seeded shuffled order), make the
    sketch feasible again (clean / shed / repair) and keep the result when fewer legs are open.  Returns the number
    of open legs."""
    import random
    import topoflow
    q = lambda s: None
    rng = random.Random(seed)

    def nopen():
        return [p for p in paths if p.pid not in TR.route and None not in TR.term[p.pid]]
    best = len(nopen())
    for t in range(tries):
        op = nopen()
        if not op:
            break
        snap = TR.snapshot()
        hist = dict(TR.hist)
        pts = [rubber._tpoint(g, dict(vias=vias), tt, None) for p in op for tt in (p.t0, p.t1)]
        r = radius + grow * t
        W = []
        for p in paths:
            if None in TR.term[p.pid] or p in op:
                continue
            tp = [rubber._tpoint(g, dict(vias=vias), tt, None) for tt in (p.t0, p.t1)]
            if any(math.hypot(a[0] - b[0], a[1] - b[1]) < r for a in tp for b in pts):
                W.append(p.pid)
        rng.shuffle(W)
        order = [p.pid for p in op] + W
        for pid in order:
            if pid in TR.route:
                TR.ripup(paths[pid])
        TR.negotiate(rounds=rounds, pres0=0.5, pres_mult=1.6, hist_fac=0.5, order=order)
        topoflow.clean_crossings(TR, paths, q)
        topoflow.shed_over(TR, paths, q)
        topoflow.repair_unrouted(TR, paths, q, depth=depth)
        n = len(nopen())
        log("  window repair try %d (radius %.1f mm, %d paths): %d open (best %d)" % (t, r, len(order), n, best))
        if n < best:
            best = n
        else:
            TR.restore(snap)
            TR.hist = hist
            TR._req_cache.clear()
    return best
