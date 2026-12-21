"""relaxed.py - R7-3: topology on a relaxed lattice, geometry by the gridless realiser
(research notes R7-3, not included).

Opt-in with setup "realise": "gridless_relaxed" (+ "relax_mm", default 0.1).  Without the key nothing here runs.

  1. RELAXED NEGOTIATION (flow.py): the lattice router (negotiation, finisher, the PGN pour loop, spoke stubs) runs on
     a copy of the setup whose clearances are all lowered by relax_mm (board / class clearance, hole clearance;
     widths, via size, edge clearance and hole-to-hole unchanged): passages the human uses at exactly clearance
     become lattice-reachable, so the negotiation decides order, side, layer and vias at human density.
  2. EXACT REALISATION (realise()): on the relaxed exported copper, every signal net (not a pour / plane net) is
     stripped and routed again at the TRUE rules with the gridless engine (pnr/gridless.py, setup exact_engine
     "gridless" + exact_space "kicad" are forced on the true router), net by net in an order (most constrained
     first), each inside a SLEEVE around its relaxed copper (a hard obstacle = the search box minus the sleeve),
     falling back to a wider sleeve and then to a free search.  Pour / plane copper (PGN joins, pour stubs, spoke
     stubs) stays as the relaxed flow left it.
  3. EXACT NEGOTIATION among the realised nets: PathFinder on the exact copper - every net in a geomcheck violation
     is ripped and re-routed with the other nets hard and history cost (soft regions) at the violation points of
     earlier rounds, until clean or the work budget ("realise_min", virtual minutes in deterministic mode).
     Keep-best on the exact violation count.
  Then flow.py runs the usual post-stages (pour_movable / exact_fix / cross_fix / pour_fix / replan / unrouted /
  spoke_exact / cleanup) with the true router, and the single KiCad round.
"""
import collections, copy, math, time

import shapely
from shapely.geometry import LineString, Point

import determ

SUB = "\t"


def relax_setup(su, d):
    """a copy of the setup with every clearance lowered by d (mm): board / class clearance and hole clearance.
    Widths, the via, edge clearance and hole-to-hole stay (they are not passages between two nets' copper)."""
    s = copy.deepcopy(su)
    d = float(d)
    s["clearance"] = max(0.02, float(su["clearance"]) - d)
    if su.get("net_clearance"):
        s["net_clearance"] = {n: max(0.02, float(c) - d) for n, c in su["net_clearance"].items()}
    s["hole_clearance"] = max(0.02, float(su["hole_clearance"]) - d)
    # setup "relax_pad_mm" (default relax_mm): pads relaxed by less than tracks (a pad gap the true rules close
    # cannot be realised in a sleeve; the human's zero-slack contacts are mostly track-track)
    dp = float(su.get("relax_pad_mm", d))
    if dp < d:
        s["pad_clr_add"] = round(float(su["clearance"]) - dp - s["clearance"], 6)
    # the realisation keys belong to the true router only
    for k in ("realise",):
        s.pop(k, None)
    return s


def true_setup(su):
    """the true router's setup: the gridless engine and KiCad-true exact space are what makes realisation work."""
    s = copy.deepcopy(su)
    s.setdefault("exact_engine", "gridless")
    s.setdefault("exact_space", "kicad")
    return s


# ---------------------------------------------------------------------------------------------- realisation
SLEEVES = (0.3, 0.8)     # sleeve half-widths (mm) around the relaxed copper tried in turn; then a free search
SOFT_PEN = 2.0           # cost per mm inside the relaxed corridor of a net not yet realised
NEG_PRES0 = 1.0          # exact negotiation: present cost per mm inside a conflicting partner's corridor, round 0 ...
NEG_PRES0_RIP = 3.0      # ... same for realise_neg "ripup"
NEG_PRES_MUL = 1.6       # ... multiplied each round
NEG_HIST = 1.0           # history cost per mm added at each violation point per round
NEG_STALL = 3            # exact negotiation stops after this many rounds without a new best
MAXEXP = 25000           # gridless expansions per search here (= gridless.MAXEXP); setup "realise_maxexp"
LIM = dict(boxes=3, maxexp=MAXEXP)   # free-search limits (setup "realise_boxes", "realise_maxexp"), set by realise()
NEG_SLEEVE = 1.2         # exact negotiation: sleeve half-width around the net's current copper (then free)


def _geom(s):
    a, b = tuple(s["a"]), tuple(s["b"])
    return LineString([a, b]) if a != b else Point(a)


def _bbox(gs):
    import exactroute as X
    return X._bbox(gs)


def _split(route, nets):
    """(copper of nets {net: (segs, vias)}, the rest as a route dict)."""
    own = collections.defaultdict(lambda: ([], []))
    rest = dict(segments=[], vias=[])
    for s in route["segments"]:
        if s["net"] in nets:
            own[s["net"]][0].append(s)
        else:
            rest["segments"].append(s)
    for v in route["vias"]:
        if v["net"] in nets:
            own[v["net"]][1].append(v)
        else:
            rest["vias"].append(v)
    return dict(own), rest


def _sleeve_hard(R, net, segs, vias, hw, clip):
    """hard obstacles [(geometry, 0, [layer])] = clip box minus the sleeve (relaxed copper buffered by hw, vias on
    every layer, the net's own pads) per routing layer."""
    g = R.g
    L = list(g.layers)
    per = [[] for _ in L]
    for s in segs:
        per[L.index(s["layer"])].append(_geom(s).buffer(hw + s["w"] / 2, quad_segs=4))
    for v in vias:
        D = Point(v["x"], v["y"]).buffer(max(hw, v["d"] / 2 + 0.05), quad_segs=4)
        for k in range(len(L)):
            per[k].append(D)
    for p in g.pads:
        if p["net"] == net and p["kind"] != "npth":
            for li in p["layers"]:
                if li < len(L):
                    per[li].append(p["poly"].buffer(max(hw, 0.2), quad_segs=4))
    B = shapely.box(*clip)
    out = []
    for li in range(len(L)):
        S = shapely.union_all(per[li]) if per[li] else None
        G = B.difference(S) if S is not None else B
        if not G.is_empty:
            out.append((G, 0.0, [li]))
    return out


def _corridors(R, net, w, segs, vias, pen, box=None):
    """soft corridors (exactroute.connect soft items) of another net's copper for `net` of width w."""
    out = []
    for s in segs:
        a, b = s["a"], s["b"]
        D = s["w"] / 2 + max(R.clr(net), R.clr(s["net"])) + w / 2
        if box is not None and (max(a[0], b[0]) + D < box[0] or min(a[0], b[0]) - D > box[2] or
                                max(a[1], b[1]) + D < box[1] or min(a[1], b[1]) - D > box[3]):
            continue
        out.append((s["layer"], tuple(a), tuple(b), D, pen))
    for v in vias:
        D = v["d"] / 2 + max(R.clr(net), R.clr(v["net"])) + w / 2
        p = (v["x"], v["y"])
        if box is not None and not (box[0] - D <= p[0] <= box[2] + D and box[1] - D <= p[1] <= box[3] + D):
            continue
        out.append((None, p, p, D, pen))
    return out


def _lanes(R, net, w, segs, vias, relax, box):
    """hard obstacles (exactroute / gridless 'hard' items) for another net's relaxed copper at the relaxed clearance."""
    out = []
    L = list(R.g.layers)
    for s in segs:
        a, b = s["a"], s["b"]
        D = s["w"] / 2 + max(R.clr(net), R.clr(s["net"])) - relax + w / 2
        if max(a[0], b[0]) + D < box[0] or min(a[0], b[0]) - D > box[2] or                 max(a[1], b[1]) + D < box[1] or min(a[1], b[1]) - D > box[3]:
            continue
        out.append((_geom(s), D, [L.index(s["layer"])]))
    for v in vias:
        D = v["d"] / 2 + max(R.clr(net), R.clr(v["net"])) - relax + w / 2
        if box[0] - D <= v["x"] <= box[2] + D and box[1] - D <= v["y"] <= box[3] + D:
            out.append((Point(v["x"], v["y"]), D, list(range(len(L)))))
    return out


def _grow(b, d):
    return (b[0] - d, b[1] - d, b[2] + d, b[3] + d)


def _hint(R, net, segs, vias):
    import exactroute as X
    gs = [_geom(s) for s in segs] + [Point(v["x"], v["y"]) for v in vias] + [p["poly"] for p in X.net_pads(R, net)]
    return _bbox(gs) if gs else None


def _route_net(R, cur, net, w, hint, work, log, soft, sleeves, base_segs, base_vias, free=True, extra_hard=()):
    """connect net in cur: inside each sleeve around (base_segs, base_vias) in turn (with the extra hard obstacles),
    then free (without them).  Returns the level that worked (0.. len(sleeves) - 1, len(sleeves) = free) or None."""
    import exactroute as X
    import gridless
    gb = R.g.outline.bounds
    b0, s0 = gridless._boxes, gridless._space
    for k, hw in enumerate(list(sleeves) + ([None] if free else [])):
        if hw is None:
            hard = ()
        else:
            if not base_segs and not base_vias:
                continue
            clip = _grow(hint, 3.0) if hint is not None else gb
            clip = (max(clip[0], gb[0] - 1), max(clip[1], gb[1] - 1), min(clip[2], gb[2] + 1), min(clip[3], gb[3] + 1))
            hard = _sleeve_hard(R, net, base_segs, base_vias, hw, clip) + list(extra_hard)
        # inside a sleeve: one search box (the first one, hint + 2.5 mm, holds the whole sleeve; bigger boxes cannot
        # help) and the free space of one connect call cached across its island joins (the other copper does not
        # change within a call)
        cache = {}

        def sp_cached(R_, others, net_, w_, bx, hard_, cache_):
            ck = (net_, bx, round(w_, 6))
            if ck not in cache:
                cache[ck] = gridless.Space(R_, others, net_, w_, bx, hard_)
            return cache[ck]
        m0 = gridless.MAXEXP
        try:
            gridless._space = sp_cached
            # free search: no 12 mm box and a lower expansion limit (a failing search in a crowded board otherwise
            # costs many minutes; the exact negotiation retries the net)
            nb = 1 if hw is not None else LIM["boxes"]
            gridless._boxes = lambda R_, geoms, bh: b0(R_, geoms, bh)[:nb]
            gridless.MAXEXP = min(m0, LIM["maxexp"])
            ok = X.connect(R, cur, net, w, hint, work, log, soft=soft, hard=hard)
        finally:
            gridless._boxes, gridless._space, gridless.MAXEXP = b0, s0, m0
        if ok is True:
            return k
    return None


def realise(R, route_rel, su, log=print, budget_min=None, order=None, pass1=True, hist=None):
    """exact realisation of the relaxed copper (module doc, steps 2 and 3).  R: the true router (gridless engine,
    kicad space).  Returns (route, info).
    Clearance continuation (ideas100 S10 / A09, setup "realise_contin"): pass1=False skips the sleeve pass (the input is
    already exact copper of the previous, slightly larger clearance; only the nets in violation at R's rules move, in
    the exact negotiation); hist (a list) carries the exact negotiation's history points across calls."""
    import exactroute as X
    import geomcheck
    import pull
    t_wall = time.time()
    v0 = determ.now()
    budget = 60.0 * float(budget_min if budget_min is not None else su.get("realise_min", 60.0))
    sleeves = tuple(su.get("realise_sleeves", SLEEVES))
    relax = float(su.get("relax_mm", 0.1))
    use_lanes = bool(su.get("realise_lanes", False))
    accept_local = su.get("realise_accept") == "local"
    LIM.update(boxes=int(su.get("realise_boxes", 3)), maxexp=int(su.get("realise_maxexp", MAXEXP)))
    soft_mm = float(su.get("realise_soft_mm", 3.0))      # pass 1: later nets' corridors within this of the net
    neg_mode = su.get("realise_neg", "pathfinder")      # "pathfinder" | "ripup"
    hist_r = 0.15 if neg_mode == "pathfinder" else 0.3
    is_sig = X.signal_nets(R)
    route_rel = dict(segments=[dict(s) for s in route_rel["segments"]], vias=[dict(v) for v in route_rel["vias"]])
    sig = sorted({s["net"] for s in route_rel["segments"]} | {v["net"] for v in route_rel["vias"]} |
                 {p["net"] for p in R.g.pads if p["net"]})
    sig = [n for n in sig if is_sig(n) and len(X.net_pads(R, n)) >= 2]
    rel, cur = _split(route_rel, set(sig))
    v_rel = geomcheck.check(R, route_rel)
    cnt = collections.Counter()
    for (na, nb, *_r) in v_rel:
        for n in {na, nb}:
            if n in sig:
                cnt[n] += 1
    if order is None:
        order = sorted(sig, key=lambda n: (-cnt[n], -len(X.net_pads(R, n)), n))
    widths = {n: X.net_width(R, route_rel, n) for n in sig}
    log("realise: %d signal nets, relaxed copper has %d exact violations at true rules (%d nets)" % (
        len(sig), len(v_rel), len(cnt)))
    if not pass1:
        # clearance continuation: no sleeve pass, the input copper goes straight to the exact negotiation
        levels, failed, work = collections.Counter(), [], X.Work()
        cur = dict(segments=[dict(s) for s in route_rel["segments"]], vias=[dict(v) for v in route_rel["vias"]])
    elif not su.get("realise_pass", True):
        # setup "realise_pass": false - the relaxed copper goes to the post-stages as it is
        return route_rel, dict(signal_nets=len(sig), viol_relaxed_true=len(v_rel), viol_after=len(v_rel), skipped=True)
    else:
        work = X.Work()
        levels = collections.Counter()
        failed = []
    for k, net in enumerate(order if pass1 else ()):
        segs, vias = rel.get(net, ([], []))
        w = widths[net]
        hint = _hint(R, net, segs, vias)
        soft = []
        lanes = []
        if hint is not None:
            bx = _grow(hint, soft_mm)
            for m in order[k + 1:]:
                if m in rel:
                    soft += _corridors(R, net, w, rel[m][0], rel[m][1], SOFT_PEN, bx)
                    if use_lanes:
                        lanes += _lanes(R, net, w, rel[m][0], rel[m][1], relax, bx)
        tn = time.time()
        if use_lanes and lanes:
            # setup "realise_lanes": the nets not yet realised keep their relaxed lanes, hard at the relaxed
            # clearance (the room the relaxed negotiation gave this net); then soft (measured worse on test board A)
            lv = _route_net(R, cur, net, w, hint, work, log, [], sleeves, segs, vias, free=False, extra_hard=lanes)
            if lv is None:
                lv = _route_net(R, cur, net, w, hint, work, log, soft, sleeves[-1:], segs, vias)
                lv = None if lv is None else lv + len(sleeves)
        else:
            lv = _route_net(R, cur, net, w, hint, work, log, soft, sleeves, segs, vias)
        if time.time() - tn > 60:
            log("realise: slow net %s: level %s, %d soft items, %.0fs" % (net, lv, len(soft), time.time() - tn))
        if lv is not None and accept_local:
            # setup "realise_accept": "local" - the realised net is kept only if it has no more exact violations
            # than its relaxed copper against the same context (the nets realised so far, the relaxed copper of
            # the nets to come and of the nets kept relaxed); else its relaxed copper stays
            own, ctx = _split(cur, {net})
            ns, nv_ = own.get(net, ([], []))
            ctx = dict(segments=ctx["segments"] + [s_ for m in order[k + 1:] for s_ in rel.get(m, ([], []))[0]],
                       vias=ctx["vias"] + [v_ for m in order[k + 1:] for v_ in rel.get(m, ([], []))[1]])
            r_new = dict(segments=ctx["segments"] + ns, vias=ctx["vias"] + nv_)
            r_old = dict(segments=ctx["segments"] + list(segs), vias=ctx["vias"] + list(vias))
            box = X.changed_box(r_old, r_new, {net})
            if box is not None:
                a_new = len(X.local_check(R, r_new, {net}, box))
                a_old = len(X.local_check(R, r_old, {net}, box))
                if a_new > a_old:
                    cur["segments"] = [s_ for s_ in cur["segments"] if s_["net"] != net]
                    cur["vias"] = [v_ for v_ in cur["vias"] if v_["net"] != net]
                    levels["rejected"] += 1
                    lv = None
        if lv is None:
            failed.append(net)
            levels["failed"] += 1
            if accept_local:
                # (accept mode: a net kept relaxed is an obstacle for the nets after it)
                cur["segments"] += list(segs)
                cur["vias"] += list(vias)
        else:
            levels[lv] += 1
        if (k + 1) % 10 == 0:
            log("realise: %d / %d nets, levels %s, %.0fs" % (k + 1, len(order), dict(levels), time.time() - t_wall))
    # nets with no exact route keep their relaxed copper (in conflict): the negotiation below takes them on
    for net in (failed if not accept_local else []):
        cur["segments"] += rel.get(net, ([], []))[0]
        cur["vias"] += rel.get(net, ([], []))[1]
    viol = geomcheck.check(R, cur) if pass1 else v_rel
    n_real = len(viol)
    log("realise: pass 1 done: sleeve levels %s, failed %s, %d exact violations (%.0fs, %d searches)" % (
        dict(levels), failed[:20], n_real, time.time() - t_wall, work.searches))
    # ---- exact negotiation among the signal nets (PathFinder on exact copper); its budget (realise_min) starts
    # here, after pass 1 (pass 1 has no budget: on a dense board it alone used to exceed realise_min, and the
    # negotiation then never ran)
    v1 = determ.now()
    best = (len(viol), cur, viol)
    hist = [] if hist is None else hist
    pres = NEG_PRES0 if neg_mode == "pathfinder" else NEG_PRES0_RIP
    rounds = []
    it = 0
    it_best = -1
    while viol and determ.now() - v1 < budget:
        cntv = collections.Counter()
        partners = collections.defaultdict(set)
        for (na, nb, layer, x, y, gap) in viol:
            for n in (na, nb):
                if n in widths:
                    cntv[n] += 1
            if na in widths and nb in widths and na != nb:
                partners[na].add(nb); partners[nb].add(na)
            hist.append((layer if layer in R.g.layers else None, (x, y), (x, y), hist_r, NEG_HIST))
        if not cntv:
            break
        moved = 0
        nhard = nrip = 0
        for net in sorted(cntv, key=lambda n: (-cntv[n], n)):
            if determ.now() - v1 > budget:
                break
            own, rest = _split(cur, {net})
            segs, vias = own.get(net, ([], []))
            w = widths[net]
            hint = _hint(R, net, segs, vias)
            bx = _grow(hint, 3.0) if hint is not None else None
            soft_h = [h for h in hist if bx is None or (bx[0] <= h[1][0] <= bx[2] and bx[1] <= h[1][1] <= bx[3])]
            if neg_mode == "pathfinder":
                # PathFinder: the conflicting signal partners are soft (present cost growing per round, history at
                # earlier violation points), everything else hard; every reroute is accepted, keep-best per round
                nets_ = {net} | partners[net]
                own2, rest2 = _split(cur, nets_)
                soft = list(soft_h)
                for m in sorted(partners[net]):
                    ms, mv = own2.get(m, ([], []))
                    soft += _corridors(R, net, w, ms, mv, pres, bx)
                tmp = dict(segments=list(rest2["segments"]), vias=list(rest2["vias"]))
                n0s, n0v = len(tmp["segments"]), len(tmp["vias"])
                lv = _route_net(R, tmp, net, w, hint, work, log, soft, (NEG_SLEEVE,), segs, vias)
                if lv is None:
                    continue
                cur = dict(segments=[s for s in cur["segments"] if s["net"] != net] + tmp["segments"][n0s:],
                           vias=[v for v in cur["vias"] if v["net"] != net] + tmp["vias"][n0v:])
                nrip += 1; moved += 1
                continue
            # "ripup" 1. reroute with every other net's copper hard: accepted as it is (it adds no violation)
            tmp = dict(segments=list(rest["segments"]), vias=list(rest["vias"]))
            n0s, n0v = len(tmp["segments"]), len(tmp["vias"])
            lv = _route_net(R, tmp, net, w, hint, work, log, soft_h, (NEG_SLEEVE,), segs, vias)
            if lv is None and partners[net]:
                # 2. rip-up: the conflicting signal partners are soft (present cost); kept only when the violations
                # among net + partners near the change go down (the partners then reroute in their turn)
                nets_ = {net} | partners[net]
                own2, rest2 = _split(cur, nets_)
                soft = list(soft_h)
                for m in sorted(partners[net]):
                    ms, mv = own2.get(m, ([], []))
                    soft += _corridors(R, net, w, ms, mv, pres, bx)
                tmp = dict(segments=list(rest2["segments"]), vias=list(rest2["vias"]))
                n0s, n0v = len(tmp["segments"]), len(tmp["vias"])
                lv = _route_net(R, tmp, net, w, hint, work, log, soft, (NEG_SLEEVE,), segs, vias)
                if lv is None:
                    continue
                new = dict(segments=[s for s in cur["segments"] if s["net"] != net] + tmp["segments"][n0s:],
                           vias=[v for v in cur["vias"] if v["net"] != net] + tmp["vias"][n0v:])
                box = X.changed_box(cur, new, {net})
                if box is None or len(X.local_check(R, new, nets_, box)) >= len(X.local_check(R, cur, nets_, box)):
                    continue
                cur = new
                nrip += 1; moved += 1
                continue
            if lv is None:
                continue
            new_s, new_v = tmp["segments"][n0s:], tmp["vias"][n0v:]
            cur = dict(segments=[s for s in cur["segments"] if s["net"] != net] + new_s,
                       vias=[v for v in cur["vias"] if v["net"] != net] + new_v)
            nhard += 1; moved += 1
        viol = geomcheck.check(R, cur)
        rounds.append(dict(round=it, hard=nhard, rip=nrip, viol=len(viol), vnow=round(determ.now() - v0)))
        log("realise: negotiation round %d: %d nets moved (%d hard, %d rip-up), %d exact violations (best %d), virtual %.0fs, wall %.0fs" % (
            it, moved, nhard, nrip, len(viol), best[0], determ.now() - v0, time.time() - t_wall))
        if len(viol) < best[0]:
            best = (len(viol), cur, viol)
            it_best = it
        pres *= NEG_PRES_MUL
        it += 1
        if not moved or it - it_best > NEG_STALL:
            break
    nv, cur, viol = best
    kept_input = False
    if nv > len(v_rel):
        # keep-best: the realisation never hands over more exact violations than the relaxed copper it started from
        nv, cur, viol, kept_input = len(v_rel), route_rel, v_rel, True
        log("realise: realised copper worse than the relaxed copper (%d > %d): relaxed copper kept" % (best[0], nv))
    open_nets = []
    for n in sig:
        ss = [s for s in cur["segments"] if s["net"] == n]
        vv = [v for v in cur["vias"] if v["net"] == n]
        if pull.net_islands(R, n, ss, vv) > 1:
            open_nets.append(n)
    info = dict(signal_nets=len(sig), viol_relaxed_true=len(v_rel), levels={str(k): v for k, v in levels.items()},
                failed=failed, viol_after_pass=n_real, viol_after=nv, kept_input=kept_input, rounds=rounds, open_nets=open_nets,
                searches=work.searches, t_wall=round(time.time() - t_wall, 1),
                virtual_s=round(determ.now() - v0, 1) if determ.ON else None)
    log("realise: %d -> %d -> %d exact violations, %d open nets, %.0fs" % (len(v_rel), n_real, nv, len(open_nets),
                                                                          time.time() - t_wall))
    return cur, info


def main():
    import argparse, json, os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from router import Router
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("route"); ap.add_argument("setup"); ap.add_argument("out")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--budget-min", type=float, default=None)
    a = ap.parse_args()
    if a.deterministic:
        determ.enable()
    bd = json.load(open(_paths().extract_json(a.board)))
    su = true_setup(json.load(open(a.setup)))
    R = Router(bd, su, log=lambda s: None, seed=0)
    rt = json.load(open(a.route))
    new, info = realise(R, rt, su, log=lambda s: print(s, flush=True), budget_min=a.budget_min)
    json.dump(new, open(a.out, "w"))
    json.dump(info, open(a.out + ".info.json", "w"), indent=1)


def _paths():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths
    return paths


if __name__ == "__main__":
    main()
