"""I012 follow-up: hybrid of I027's legal rip-up (columns that are mutually compatible by construction) and I012's
candidate pool + exact conflict MILP + priced columns.

  a. LEGAL RIP-UP COLUMNS: simple_ripup's loop (history + tabu) runs twice, small span first then longest first;
     every route it places (each one is legal against the whole state it joins) becomes a pool column, so every
     legal partial state the rip-up visits is a conflict-free set in the pool.
  b. DIVERSE CANDIDATES: I012's generator (pnr/candroute.Pool) with the note's cheap fixes:
       - failed searches capped (gridless.MAXEXP lowered while generating) and cached (a net whose fixed-only
         searches failed FAIL_SKIP times gets no more fixed-only variants);
       - HUG columns: for each conflicting pair of the nets' first candidates, n routed hard against the fixed
         copper + m's candidate (hugs it at exact clearance), and m against n's;
       - FORCED-SIDE columns: at each such conflict point, a soft barrier ray to the region border in each axis
         direction forces n to pass the conflict on the other side (another homotopy class).
  c. MILP over the union (candmilp.select: minimise unconnected, then conflicting item pairs, then length) with
     candmilp's column generation from the current selection (pair moves, negotiation trail, hard / soft pricing,
     shifted meshes on a stall).
  d. FINISH: the best MILP selection minus the nets in its conflicts (greedy, most-conflicting net first) seeds one
     more legal rip-up pass (simple_ripup with init) that routes the dropped nets strictly legally.
  Keep-best over every state by the judge's (unconnected, violations, length).
"""
import collections, math, os, sys, time

from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wb  # noqa: E402

F_RIP_SMALL = 0.30      # budget shares (cumulative ends): rip-up small first
F_RIP_BIG = 0.40        # rip-up longest first
F_POOL = 0.58           # I012 pool + hug / forced-side columns
F_PRICE = 0.90          # MILP + pricing; the rest: the finishing legal rip-up
K = 8
FAIL_SKIP = 2
GEN_MAXEXP = int(os.environ.get("I012H_MAXEXP", 12000))
MESH0 = float(os.environ.get("I012H_MESH", 0.8))   # base waypoint mesh step (mm)
MESH_STEPS = (0.6, 0.45, 0.7, 0.35, 0.55)


def _key(sc):
    return (sc["unconn"], sc["viol"], sc["length"])


def solve(win, budget_s, finish=True):
    import candroute, gridless
    from solvers import baseline, candmilp, simple_ripup
    t0 = time.time()
    R = win.R
    T = lambda f: t0 + f * budget_s
    stop_at = lambda f: (lambda: time.time() > T(f))
    nets = baseline.order_nets(win)
    connect = candmilp._mk_connect(win)
    pool = candroute.Pool(R, win.fixed, connect, win.widths)
    sc0 = wb.judge(win, dict(segments=[], vias=[]))
    deficit = {n: max(0, r["islands"] - r["target"]) for n, r in sc0["nets"].items()}
    todo = [n for n in nets if deficit.get(n, 0) > 0]
    stats = collections.Counter()
    best = [None]
    times = {}

    def consider(cop, tag):
        sc = wb.judge(win, cop)
        if best[0] is None or _key(sc) < best[0][0]:
            best[0] = (_key(sc), cop, tag)
        return sc

    def paths_copper(P):
        return dict(segments=[s for m in sorted(P) for s in P[m][0]], vias=[v for m in sorted(P) for v in P[m][1]])

    # a. legal rip-up columns, both orders
    def record(n, p, paths):
        if n in deficit and deficit[n] > 0:
            pool.add_external(n, p[0], p[1], tag="rip")
            stats["rip_records"] += 1
    rip_info = {}
    for order, f in (("small", F_RIP_SMALL), ("big", F_RIP_BIG)):
        bud = max(1.0, T(f) - time.time())
        cop, inf = simple_ripup.solve(win, bud, order=order, record=record)
        rip_info[order] = dict(unconn=inf.get("unconn"), routed=inf.get("routed"), steps=inf.get("steps"))
        consider(cop, "rip_" + order)
        if best[0][0][:2] == (0, 0):
            break                       # solved by the legal rip-up alone
    times["rip"] = round(time.time() - t0, 1)
    if best[0][0][:2] == (0, 0):
        return best[0][1], dict(best_from=best[0][2], rip=rip_info, times=times, **stats)
    n_rip = len(pool.cands)

    # b. diverse candidates (capped + cached failures), hug and forced-side columns
    M = pool.mesh(win.region_box, MESH0)
    fails = collections.Counter()
    gstop = stop_at(F_POOL)
    orig_route = pool._route

    def capped_route(net, extra=None, soft=(), vcost=3.0, tag="", cache_tag="fixed", dup_ok=False):
        fixed_only = extra is None
        if fixed_only and fails[net] >= FAIL_SKIP and pool.by_net.get(net):
            stats["skipped_fail_cache"] += 1
            return None
        mx = gridless.MAXEXP
        gridless.MAXEXP = GEN_MAXEXP
        try:
            f0 = pool.fails
            c = orig_route(net, extra=extra, soft=soft, vcost=vcost, tag=tag, cache_tag=cache_tag, dup_ok=dup_ok)
            if pool.fails > f0 and fixed_only:
                fails[net] += 1
            return c
        finally:
            gridless.MAXEXP = mx
    pool._route = capped_route

    def hug_side(hstop):
        # hug + forced-side columns at the worst conflict of each net pair in the pool so far
        conf = candroute.conflicts(R, pool.cands)
        seen = set()
        for (a, b), cnt in sorted(conf.items(), key=lambda kv: (-kv[1], kv[0])):
            if hstop():
                break
            ca, cb = pool.cands[a], pool.cands[b]
            pr = (ca["net"], cb["net"]) if ca["net"] < cb["net"] else (cb["net"], ca["net"])
            if pr in seen:
                continue
            seen.add(pr)
            for cn, cm in ((ca, cb), (cb, ca)):
                if hstop():
                    break
                n = cn["net"]
                stats["hug_try"] += 1
                if pool.add_route(n, extra=dict(segments=cm["segs"], vias=cm["vias"]), soft=M, tag="hug"):
                    stats["hug"] += 1
                P = _conflict_point(cn, cm)
                if P is None:
                    continue
                w = win.widths[n]
                x0, y0, x1, y1 = win.region_box
                for E in ((x0, P[1]), (x1, P[1]), (P[0], y0), (P[0], y1)):
                    if hstop():
                        break
                    bar = [(None, P, E, w / 2 + R.CLR_MAX, 40.0)]
                    if pool.add_route(n, soft=M + bar, tag="side"):
                        stats["side"] += 1
    tp = time.time()
    hmid = tp + 0.5 * max(0.0, T(F_POOL) - tp)
    try:
        for stage in (0, "hug", 1, 2, 3):
            if gstop():
                break
            times["gen_%s" % stage] = round(time.time() - t0, 1)
            if stage == "hug":
                hug_side(lambda: time.time() > hmid)
                continue
            firsts = [pool.by_net[n][0] for n in todo if pool.by_net.get(n)]
            for n in todo:
                if gstop():
                    break
                pool.generate(n, win.region_box, stage, k=n_rip_k(pool, n, K, budget_s), others=firsts, stop=gstop)
    finally:
        pool._route = orig_route
    times["pool"] = round(time.time() - t0, 1)

    # c. MILP over the union + column generation from the current selection
    conf = candroute.conflicts(R, pool.cands)
    pstop = stop_at(F_PRICE)
    hist = []
    rounds = empty = 0
    trail = None
    milp_s = 0.0
    best_sel = None
    log = []
    while True:
        tm = time.time()
        chosen, sel, obj = candmilp.select(pool, conf, todo, deficit,
                                           tlim=max(2.0, min(30.0, T(F_PRICE) - time.time())))
        milp_s += time.time() - tm
        if chosen is None:
            break
        cop = candmilp._copper(chosen, todo)
        sc = consider(cop, "milp%d" % rounds)
        if best_sel is None or _key(sc) < best_sel[0]:
            best_sel = (_key(sc), dict(chosen), list(sel))
        log.append(dict(round=rounds, pool=len(pool.cands), pairs=len(conf), sel_pairs=len(sel),
                        unrouted=sum(1 for n in todo if chosen[n] is None), viol=sc["viol"], unconn=sc["unconn"]))
        if (sc["viol"] == 0 and sc["unconn"] == 0) or pstop():
            break
        bad = {n for n in todo if chosen[n] is None}
        for a, b in sel:
            bad.add(pool.cands[a]["net"]); bad.add(pool.cands[b]["net"])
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
            if pstop():
                break
            cn = pool.add_route(n, extra=cop_of({n, m}), soft=M, tag="pair%d" % rounds, dup_ok=True)
            if cn is not None and not pstop():
                pool.add_route(m, extra=cop_of({n, m}, [cn]), soft=M, tag="pair%d" % rounds)
        if trail is None:
            trail = dict(chosen)
        tbad = {n for n in todo if trail[n] is None}
        tidx = [trail[n]["idx"] for n in todo if trail[n] is not None]
        for i_, a in enumerate(tidx):
            for b in tidx[i_ + 1:]:
                if (min(a, b), max(a, b)) in conf:
                    tbad.add(pool.cands[a]["net"]); tbad.add(pool.cands[b]["net"])
        for n in sorted(tbad, key=todo.index):
            if pstop():
                break
            oth = [trail[m] for m in todo if m != n and trail[m] is not None]
            soft = M + list(hist) + [it for c in oth for it in pool.corridor(c, pres, grow=win.widths[n] / 2)]
            c = pool.add_route(n, soft=soft, tag="neg%d" % rounds, dup_ok=True)
            if c is not None:
                trail[n] = c
        for n in sorted(bad, key=todo.index):
            if pstop():
                break
            others = [chosen[m] for m in todo if m != n and chosen[m] is not None]
            extra = dict(segments=[s for c in others for s in c["segs"]], vias=[v for c in others for v in c["vias"]])
            pool.add_route(n, extra=extra, soft=M, tag="hard%d" % rounds)
            if pstop():
                break
            soft = M + list(hist) + [it for c in others for it in pool.corridor(c, pres, grow=win.widths[n] / 2)]
            pool.add_route(n, soft=soft, tag="soft%d" % rounds)
            if empty and not pstop():
                Ms = pool.mesh(win.region_box, MESH_STEPS[rounds % len(MESH_STEPS)])
                pool.add_route(n, extra=extra, soft=Ms, tag="hardm%d" % rounds)
                if not pstop():
                    pool.add_route(n, soft=Ms + soft[len(M):], tag="softm%d" % rounds)
        if len(pool.cands) == n0:
            empty += 1
            if empty > len(MESH_STEPS):
                break
            continue
        new = set(range(n0, len(pool.cands)))
        conf.update(candroute.conflicts(R, pool.cands, pairs_of=new))
    times["price"] = round(time.time() - t0, 1)

    # d. finish: conflict-free subset of the best selection -> one more legal rip-up pass
    fin = None
    if finish and best_sel is not None and best[0][0][:2] != (0, 0):
        chosen, sel = best_sel[1], best_sel[2]
        keep = {n: c for n, c in chosen.items() if c is not None}
        pairs = [(pool.cands[a]["net"], pool.cands[b]["net"]) for a, b in sel]
        # judge-reported violations among / against the selection also drop nets
        while pairs:
            cnt = collections.Counter(x for p in pairs for x in p)
            worst = max(sorted(cnt), key=lambda n: (cnt[n], -keep[n]["length"]))
            del keep[worst]
            pairs = [p for p in pairs if worst not in p]
        init = {n: (c["segs"], c["vias"]) for n, c in keep.items()}
        sc_init = wb.judge(win, paths_copper(init))
        if sc_init["viol"] == 0:
            bud = max(1.0, budget_s - (time.time() - t0))
            cop, inf = simple_ripup.solve(win, bud, order="small", init=init)
            sc = consider(cop, "finish")
            fin = dict(init_nets=len(init), unconn=sc["unconn"], viol=sc["viol"])
        else:
            fin = dict(init_viol=sc_init["viol"])
    times["finish"] = round(time.time() - t0, 1)
    ch_s, _, _ = candmilp.select(pool, conf, todo, deficit, strict=True, tlim=10.0)
    strict_unrouted = None if ch_s is None else sum(1 for n in todo if ch_s[n] is None)
    tags = collections.Counter(c["tag"].rstrip("0123456789") for c in pool.cands)
    info = dict(best_from=best[0][2] if best[0] else None, rip=rip_info, rip_cols=n_rip, pool=len(pool.cands),
                pairs=len(conf), calls=pool.calls, route_fails=pool.fails, rounds=rounds, milp_s=round(milp_s, 2),
                strict_unrouted=strict_unrouted, no_cand=sorted(n for n in todo if not pool.by_net.get(n)),
                finish=fin, times=times, tags=dict(tags), log=log, **stats)
    pool.space_cache.clear()
    return (best[0][1] if best[0] else dict(segments=[], vias=[])), info


def n_rip_k(pool, n, k, budget_s):
    """generation cap per net: K fresh candidates on top of the rip-up columns the net already has."""
    kk = k if budget_s <= 200 else k + 6
    return kk + sum(1 for c in pool.by_net.get(n, []) if c["tag"] == "rip")


def _conflict_point(a, b):
    """a point where candidate a's copper comes closest to candidate b's (the conflict spot)."""
    from shapely.ops import nearest_points
    import shapely
    ga = [LineString([tuple(s["a"]), tuple(s["b"])]) if s["a"] != s["b"] else Point(s["a"]) for s in a["segs"]]
    ga += [Point(v["x"], v["y"]) for v in a["vias"]]
    gb = [LineString([tuple(s["a"]), tuple(s["b"])]) if s["a"] != s["b"] else Point(s["a"]) for s in b["segs"]]
    gb += [Point(v["x"], v["y"]) for v in b["vias"]]
    if not ga or not gb:
        return None
    P = nearest_points(shapely.union_all(ga), shapely.union_all(gb))[0]
    return (round(P.x, 4), round(P.y, 4))
