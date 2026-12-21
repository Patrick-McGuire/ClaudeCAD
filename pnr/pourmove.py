"""pourmove.py - elastic pour copper (research round 5, idea R5-1; research notes).

The router gives every pad of a pour / plane net its own stub (pad -> track -> via to the plane), and the exact
repair stages (exactroute, tangle, replan) treat that copper as fixed walls (exactroute.signal_nets excludes pour
nets).  On test board C det/all s0, 17 of 33 KiCad errors involve such copper; the human connects many of those pads through
an outer-layer pour with no copper of its own.  This module makes pour copper optional and movable:

  1. prune(): REDUNDANT pour copper is removed.  A unit is one copper island of a pour net (KiCad joining rules,
     exactroute.islands: a pad's stub + via, a chain of pads, a pourfix join), then each single via of the islands
     that stay (with the track chain that only serves it).  A unit is dropped when the fill model (default and the
     strict at-risk model of replan) predicts no more pour unconnected items and no more starved thermals without
     it.  Units in exact violation go first.  Removing copper never adds an exact violation.
  2. reroute(): pour copper still in exact violation is ripped (the island's tracks / vias near the violation) and
     re-joined by an own-net exact path from the pad (or the remaining copper) to any legal point of the net's
     predicted fill / main group (pourfix.try_group machinery: exact free space, vias where the via disk is clear).
     Accepted when the board's exact violations drop and the fill score does not rise.  This is "move a pour via".
  3. movable(): the predicate the exact stages use instead of exactroute.signal_nets when the setup key is on, so
     tangle / exactroute / replan may rip pour copper next to a signal they move (setup "pour_movable": true).

Opt-in: setup "pour_movable": true.  flow.py runs stage() right before exact_fix (so the exact stages see the pruned
copper) and again after replan; offline: an offline test script (not included).  Deterministic: every order is sorted and
the fill predictions are charged to the virtual clock.
"""
import collections, math, time

import shapely
from shapely.geometry import Point

import determ
import pull
import exactroute as xr
import fillmodel as fm
import geomcheck
import pourfix as pf

STRICT_KW = dict(tip_tol=0.0, erode_tol=0.0)
MAX_UNITS = 400         # units tried per prune pass


def zone_nets(su):
    return pf.zone_nets(su)


def movable(R):
    """signal nets plus pour / plane nets (setup "pour_movable"); never "<...>" pseudo nets."""
    return lambda n: bool(n) and not n.startswith("<")


def _sid(s):
    return (s["net"], s["layer"], round(s["a"][0], 5), round(s["a"][1], 5), round(s["b"][0], 5), round(s["b"][1], 5),
            round(s["w"], 5))


def _vid(v):
    return (v["net"], round(v["x"], 5), round(v["y"], 5))


class Judge:
    """fill score (default + strict model) of a route, with a small cache by copper of the pour nets."""

    def __init__(self, R, su, nets):
        self.R, self.su, self.nets = R, su, nets
        self.model = pf.make_model(R, su)
        self.smodel = pf.make_model(R, su, **STRICT_KW)
        self.n = 0

    def score(self, route, bound=None):
        """((default score, strict score), default FillResult); with bound = (sc, ss), the strict model is skipped
        (strict score 10**6) when the default score is already above sc."""
        self.n += 1
        fr = pf.predict(self.R, self.su, route, self.model)
        sc = pf.score(fr, self.nets)
        if bound is not None and sc > bound[0]:
            self.last_strict = None
            return (sc, 10 ** 6), fr
        frs = pf.predict(self.R, self.su, route, self.smodel)
        self.last_strict = frs
        return (sc, pf.score(frs, self.nets)), fr


def units(R, route, nets, viol):
    """candidate removal units: (key, net, seg ids, via ids, in violation, kind)."""
    bad_pts = collections.defaultdict(list)
    for v in viol:
        for n in v[:2]:
            if n in nets:
                bad_pts[n].append((v[3], v[4]))
    out = []
    for net in sorted(nets):
        segs = [s for s in route["segments"] if s["net"] == net]
        vias = [v for v in route["vias"] if v["net"] == net]
        if not segs and not vias:
            continue
        for I in xr.islands(R, net, segs, vias):
            if not I.segs and not I.vias:
                continue
            gs = [xr._geom(s) for s in I.segs] + [Point(v["x"], v["y"]) for v in I.vias]
            hit = any(min(G.distance(Point(p)) for G in gs) < 0.3 for p in bad_pts[net]) if bad_pts[net] else False
            bb = xr._bbox(gs)
            key = (round(bb[0], 3), round(bb[1], 3), round(bb[2], 3), round(bb[3], 3))
            out.append(dict(key=key, net=net, segs={_sid(s) for s in I.segs}, vias={_vid(v) for v in I.vias},
                            hit=hit, kind="island", pads=["%s.%s" % (p["ref"], p["num"]) for p in I.pads]))
    out.sort(key=lambda u: (not u["hit"], u["net"], u["key"]))
    return out


def via_units(R, route, nets, viol):
    """single vias of pour nets with the track chain that only leads to them (a chain of segments joined end to end
    without a pad or another via or a branch): removing the via and its private chain."""
    bad_pts = collections.defaultdict(list)
    for v in viol:
        for n in v[:2]:
            if n in nets:
                bad_pts[n].append((v[3], v[4]))
    g = R.g
    out = []
    for net in sorted(nets):
        segs = [s for s in route["segments"] if s["net"] == net]
        vias = [v for v in route["vias"] if v["net"] == net]
        pads = xr.net_pads(R, net)
        ends = collections.Counter()
        for s in segs:
            ends[(s["layer"], xr._key(s["a"]))] += 1
            ends[(s["layer"], xr._key(s["b"]))] += 1
        for v in sorted(vias, key=lambda v: (v["x"], v["y"])):
            P_ = (v["x"], v["y"])
            chain = []
            # walk each track that ends at the via centre, while the far end is a plain degree-2 joint
            for s0 in segs:
                for e0, e1 in ((s0["a"], s0["b"]), (s0["b"], s0["a"])):
                    if math.dist(e0, P_) > 1e-4:
                        continue
                    cur, far = s0, e1
                    used = {id(s0)}
                    path = [s0]
                    while True:
                        k = (cur["layer"], xr._key(far))
                        if ends[k] != 2:
                            break
                        if any(math.hypot(far[0] - w["x"], far[1] - w["y"]) < 1e-4 for w in vias):
                            break
                        F = Point(far)
                        if any(cur["layer"] in {g.layers[l] for l in p["layers"]} and p["poly"].distance(F) < 1e-6
                               for p in pads):
                            break
                        nxt = None
                        for s in segs:
                            if id(s) in used or s["layer"] != cur["layer"]:
                                continue
                            if xr._key(s["a"]) == xr._key(far):
                                nxt, far2 = s, s["b"]
                            elif xr._key(s["b"]) == xr._key(far):
                                nxt, far2 = s, s["a"]
                            if nxt is not None:
                                break
                        if nxt is None:
                            break
                        used.add(id(nxt)); path.append(nxt); cur, far = nxt, far2
                    # only a private chain: its far end ends on a pad (the stub) or at a free end
                    chain += path
            gs = [Point(P_)] + [xr._geom(s) for s in chain]
            hit = any(min(G.distance(Point(p)) for G in gs) < 0.3 for p in bad_pts[net]) if bad_pts[net] else False
            out.append(dict(key=(round(P_[0], 3), round(P_[1], 3)), net=net, segs={_sid(s) for s in chain},
                            vias={_vid(v)}, hit=hit, kind="via", pads=[]))
    out.sort(key=lambda u: (not u["hit"], u["net"], u["key"]))
    return out


def _without(route, u):
    return dict(segments=[s for s in route["segments"] if _sid(s) not in u["segs"]],
                vias=[v for v in route["vias"] if _vid(v) not in u["vias"]])


def prune(R, su, route, log=print, judge=None, only_hit=False, budget_s=None, vias_too=True):
    """greedy removal of redundant pour copper.  Returns (new route, info)."""
    t0 = time.time()
    v0 = determ.now()
    nets = zone_nets(su)
    route = dict(segments=[dict(s) for s in route["segments"]], vias=[dict(v) for v in route["vias"]])
    info = dict(removed=[], kept=0)
    if not nets:
        return route, info
    J = judge or Judge(R, su, nets)
    viol = geomcheck.check(R, route)
    (sc, ss), fr = J.score(route)
    info["before"] = dict(score=sc, at_risk=ss, violations=len(viol),
                          segs=sum(1 for s in route["segments"] if s["net"] in nets),
                          vias=sum(1 for v in route["vias"] if v["net"] in nets))
    log("pour prune: pour score %d, at-risk %d, %d exact violations, %d pour segments, %d pour vias" % (
        sc, ss, len(viol), info["before"]["segs"], info["before"]["vias"]))
    passes = [("island", units)] + ([("via", via_units)] if vias_too else [])
    for kind, fn in passes:
        U = fn(R, route, nets, viol)
        if only_hit:
            U = [u for u in U if u["hit"]]
        done = set()
        for u in U[:MAX_UNITS]:
            if budget_s is not None and (determ.now() - v0 if determ.ON else time.time() - t0) > budget_s:
                log("pour prune: budget used")
                break
            # the unit may have lost copper to an earlier removal
            have_s = {_sid(s) for s in route["segments"]}
            have_v = {_vid(v) for v in route["vias"]}
            if not (u["segs"] & have_s or u["vias"] & have_v) or (u["segs"] | u["vias"]) & done:
                continue
            new = _without(route, u)
            (sc1, ss1), fr1 = J.score(new, bound=(sc, ss))
            if sc1 <= sc and ss1 <= ss:
                route = new
                done |= u["segs"] | u["vias"]
                info["removed"].append(dict(kind=kind, net=u["net"], at=list(u["key"]), pads=u["pads"],
                                            segs=len(u["segs"]), vias=len(u["vias"]), hit=u["hit"]))
                log("  pour prune: %s %s %s at %s (%d segs, %d vias)%s: score %d -> %d, at-risk %d -> %d" % (
                    kind, u["net"], "/".join(u["pads"][:3]) or "-", u["key"], len(u["segs"]), len(u["vias"]),
                    " [in violation]" if u["hit"] else "", sc, sc1, ss, ss1))
                sc, ss, fr = sc1, ss1, fr1
            else:
                info["kept"] += 1
                if u["hit"]:
                    left = ["%s:%s" % (n, "/".join(G.pads[:2]) or "-") for n in sorted(nets) if n in fr1.nets
                            for G in fr1.nets[n].stranded]
                    log("  pour prune: kept %s %s %s at %s [in violation]: score %d -> %d, at-risk %d -> %s; "
                        "stranded %s, starved %s" % (kind, u["net"], "/".join(u["pads"][:3]) or "-", u["key"], sc,
                                                     sc1, ss, ss1 if ss1 < 10 ** 6 else "-", left[:6],
                                                     [s_[:3] for s_ in fr1.starved][:4]))
        viol = geomcheck.check(R, route)
    info["after"] = dict(score=sc, at_risk=ss, violations=len(viol),
                         segs=sum(1 for s in route["segments"] if s["net"] in nets),
                         vias=sum(1 for v in route["vias"] if v["net"] in nets))
    info.update(fill_calls=J.n, t_wall=round(time.time() - t0, 1))
    log("pour prune: %d units removed; pour score %d -> %d, at-risk %d -> %d, exact violations %d -> %d, "
        "pour vias %d -> %d, %d fill calls, %.0fs" % (
            len(info["removed"]), info["before"]["score"], sc, info["before"]["at_risk"], ss,
            info["before"]["violations"], len(viol), info["before"]["vias"], info["after"]["vias"], J.n,
            time.time() - t0))
    return route, info


# ---------------------------------------------------------------------------------------------- moves
def new_violations(R, route0, nets, box, vloc):
    """vloc (violations of nets near box on the new copper) less the ones that were already there: per net pair,
    only the violations above that pair's count on route0 in the same box count (replan / unrouted acceptance with
    exact violations present in the window, R5-1 (c))."""
    old = collections.Counter(tuple(sorted(map(str, v[:2]))) for v in xr.local_check(R, route0, nets, box))
    newc = collections.Counter(tuple(sorted(map(str, v[:2]))) for v in vloc)
    return [v for v in vloc if newc[tuple(sorted(map(str, v[:2])))] > old[tuple(sorted(map(str, v[:2])))]]


def _vkey(v):
    return (v[0], v[1], v[2], round(v[3], 2), round(v[4], 2))


def rejoin(R, su, route, J, target, keys0, log, max_joins=6):
    """own-net exact joins (pourfix.try_group) for the groups that are stranded now but were not before (keys0),
    smallest first, until the fill score is back at target = (default, strict).  Returns (route, score, fr) or None."""
    work = xr.Work()
    nets = J.nets
    for k in range(max_joins + 1):
        (sc1, ss1), fr1 = J.score(route)
        if sc1 <= target[0] and ss1 <= target[1]:
            return route, (sc1, ss1), fr1
        if k == max_joins:
            break
        done = False
        for F_ in (fr1, J.last_strict) if J.last_strict is not None else (fr1,):
            cand = []
            for n in sorted(nets):
                nr = F_.nets.get(n)
                if nr is None:
                    continue
                for G in nr.stranded:
                    if pf.gkey(n, G) not in keys0:
                        cand.append((G.area, len(G.pads), pf.gkey(n, G), n, G, nr.main))
            cand.sort(key=lambda c: c[:3])
            for area, npad, gk, n, G, main in cand:
                r = pf.try_group(R, su, route, F_, n, G, main, work, lambda s_: None)
                if r is None:
                    continue
                route = r[0]
                done = True
                break
            if done:
                break
        if not done:
            break
    return None


def local_units(R, route, nets, viol, cl_dist=1.5):
    """per pour net, the copper near one cluster of its violation points (exactroute.strip_net's local reach): the
    rest of a multi-pad chain stays, only the offending piece moves."""
    reach = R.CLR_MAX + 0.6
    out = []
    for net in sorted(nets):
        pts = sorted({(round(v[3], 4), round(v[4], 4)) for v in viol if net in v[:2]})
        if not pts:
            continue
        par = list(range(len(pts)))

        def f(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if math.dist(pts[i], pts[j]) <= cl_dist:
                    par[f(j)] = f(i)
        groups = collections.OrderedDict()
        for i in range(len(pts)):
            groups.setdefault(f(i), []).append(Point(pts[i]))
        for P in groups.values():
            segs = {_sid(s) for s in route["segments"] if s["net"] == net and
                    any(xr._geom(s).distance(q) <= reach for q in P)}
            vias = {_vid(v) for v in route["vias"] if v["net"] == net and
                    any(Point(v["x"], v["y"]).distance(q) <= reach + v["d"] / 2 for q in P)}
            if segs or vias:
                out.append(dict(key=(round(P[0].x, 3), round(P[0].y, 3)), net=net, segs=segs, vias=vias, hit=True,
                                kind="local", pads=[]))
    return out


def _units_hit(R, route, nets, viol):
    U = [u for u in via_units(R, route, nets, viol) if u["hit"]]
    U += [u for u in units(R, route, nets, viol) if u["hit"]]
    U += local_units(R, route, nets, viol)
    return U


def _partners(u, route, viol, is_sig):
    """signal nets in exact violation with the unit's copper."""
    gs = [xr._geom(s) for s in route["segments"] if _sid(s) in u["segs"]] + \
        [Point(v["x"], v["y"]) for v in route["vias"] if _vid(v) in u["vias"]]
    out = set()
    if not gs:
        return []
    for v in viol:
        if u["net"] not in v[:2]:
            continue
        o = v[1] if v[0] == u["net"] else v[0]
        if is_sig(o) and min(G.distance(Point(v[3], v[4])) for G in gs) < 0.3:
            out.add(o)
    return sorted(out)


def _islands_ok(R, route0, new, nets):
    for p in nets:
        b0 = pull.net_islands(R, p, [s for s in route0["segments"] if s["net"] == p],
                              [v for v in route0["vias"] if v["net"] == p])
        b1 = pull.net_islands(R, p, [s for s in new["segments"] if s["net"] == p],
                              [v for v in new["vias"] if v["net"] == p])
        if b1 > max(b0, 1):
            return False
    return True


def fix(R, su, route, log=print, judge=None, budget_s=None, max_rounds=40):
    """pour copper in exact violation: rip it and re-join the pads it served elsewhere (pour moves), or with the
    signal partner rerouted in the space the pour copper left (before or after the re-join).  Returns (route,
    info)."""
    import tangle as tg
    t0 = time.time()
    v0 = determ.now()
    nets = zone_nets(su)
    is_sig = xr.signal_nets(R)
    info = dict(moves=[], failed=[])
    if not nets:
        return route, info
    J = judge or Judge(R, su, nets)
    route = dict(segments=[dict(s) for s in route["segments"]], vias=[dict(v) for v in route["vias"]])
    viol = geomcheck.check(R, route)
    (sc, ss), fr = J.score(route)
    frs = J.last_strict
    info["before"] = dict(score=sc, at_risk=ss, violations=len(viol))
    log("pour move: pour score %d, at-risk %d, %d exact violations (%d with pour copper)" % (
        sc, ss, len(viol), sum(1 for v in viol if v[0] in nets or v[1] in nets)))
    tried = set()
    work = xr.Work()

    def spent():
        return (determ.now() - v0) if determ.ON else (time.time() - t0)
    for rnd in range(max_rounds):
        if budget_s is not None and spent() > budget_s:
            log("pour move: budget used")
            break
        U = _units_hit(R, route, nets, viol)
        keys0 = {pf.gkey(n, G) for F_ in (fr, frs) for n in sorted(nets) if n in F_.nets for G in F_.nets[n].stranded}
        old = {_vkey(v) for v in viol}
        progress = False
        for u in U:
            if budget_s is not None and spent() > budget_s:
                break
            uk = (u["kind"], u["net"], u["key"], len(viol))
            if uk in tried:
                continue
            tried.add(uk)
            partners = _partners(u, route, viol, is_sig)
            base = _without(route, u)
            # the partners' own cluster partners too (a diff-pair half next to the pour copper)
            wide = sorted(set(partners) | {o for v in viol for p in partners if p in v[:2]
                                           for o in v[:2] if o != p and is_sig(o)})
            plans = [("rejoin", [])] + [("yield", [p]) for p in partners]
            if len(partners) > 1:
                plans.append(("yield", partners))
            if len(wide) > len(partners) and len(wide) <= 3:
                plans.append(("yield", wide))
            for kind, ps in plans:
                # pour->sig: re-join, then the signal reroutes around it; sig->pour: the reverse; rip: the signal is
                # stripped, the pour re-joins in the space it left, then the signal reconnects around the join
                seqs = [(o, "local") for o in (("pour", "sig"), ("sig", "pour"), ("strip", "pour", "connect"))]
                if ps and all(len(xr.net_pads(R, p)) <= xr.FULL_MAX_PADS for p in ps):
                    # small partner nets: also fully ripped (a QFN pin's only exit may be under the whole net)
                    seqs += [(o, "full") for o in (("strip", "pour", "connect"), ("sig", "pour"))]
                for order, smode in (seqs if ps else [(("pour",), "local")]):
                    cur = dict(segments=list(base["segments"]), vias=list(base["vias"]))
                    ok = True
                    failed_at = None
                    hints = {}
                    for step in order:
                        if step == "pour":
                            r = rejoin(R, su, cur, J, (sc, ss), keys0, log)
                            if r is None:
                                ok = False
                                failed_at = "pour join"
                                break
                            cur = r[0]
                            continue
                        if step in ("sig", "strip"):
                            for p in ps:
                                vp = [v for v in viol if p in v[:2]]
                                hints[p] = xr.strip_net(R, cur, p, smode, vp)
                        if step in ("sig", "connect"):
                            with tg.lifted(R, route, ps, log):
                                for p in ps:
                                    if not xr.connect(R, cur, p, xr.net_width(R, route, p), hints.get(p), work, log):
                                        ok = False
                                        failed_at = p
                                        break
                            if not ok:
                                break
                    if not ok:
                        VERB and log("    pour move %s %s %s %s/%s/%s: no route (%s)" % (
                            u["kind"], u["net"], u["key"], kind, "->".join(order), smode, failed_at))
                        continue
                    vall = geomcheck.check(R, cur)
                    newv = [v for v in vall if _vkey(v) not in old and (u["net"] in v[:2] or set(ps) & set(v[:2]))]
                    if newv or len(vall) >= len(viol):
                        VERB and log("    pour move %s %s %s/%s: violations %d -> %d, new %s" % (
                            u["net"], u["key"], kind, "+".join(ps), len(viol), len(vall), newv[:2]))
                        continue
                    if not _islands_ok(R, route, cur, ps):
                        continue
                    (sc1, ss1), fr1 = J.score(cur, bound=(sc, ss))
                    if sc1 > sc or ss1 > ss:
                        continue
                    nv0 = sum(1 for v in route["vias"] if v["net"] == u["net"])
                    nv1 = sum(1 for v in cur["vias"] if v["net"] == u["net"])
                    log("  pour move %s %s %s at %s%s: violations %d -> %d, pour score %d -> %d, at-risk %d -> %d, "
                        "%s vias %d -> %d" % (kind, u["kind"], u["net"], u["key"],
                                              " (%s, %s)" % ("+".join(ps), "->".join(order)) if ps else "",
                                              len(viol), len(vall), sc, sc1, ss, ss1, u["net"], nv0, nv1))
                    info["moves"].append(dict(kind=kind, unit=u["kind"], net=u["net"], at=list(u["key"]),
                                              partners=ps, order=list(order), strip=smode, viol=[len(viol), len(vall)]))
                    route, viol, sc, ss, fr, frs = cur, vall, sc1, ss1, fr1, J.last_strict
                    progress = True
                    break
                if progress:
                    break
            if progress:
                break
            info["failed"].append(dict(net=u["net"], unit=u["kind"], at=list(u["key"]), partners=partners))
        if not progress:
            break
    info["after"] = dict(score=sc, at_risk=ss, violations=len(viol))
    info.update(fill_calls=J.n, t_wall=round(time.time() - t0, 1), searches=work.searches)
    log("pour move: %d moves; exact violations %d -> %d, pour score %d -> %d, at-risk %d -> %d, %.0fs" % (
        len(info["moves"]), info["before"]["violations"], len(viol), info["before"]["score"], sc,
        info["before"]["at_risk"], ss, time.time() - t0))
    return route, info


VERB = True             # log every failed pour move (few per board)


def stage(R, route, su, log=print, out=None):
    """the flow stage (setup "pour_movable": true): prune redundant pour copper, then move pour copper still in
    exact violation.  Budget "pour_move_min" (default 20 virtual minutes, half each)."""
    import json, os
    if out:
        json.dump(route, open(os.path.join(out, "route_pre_pourmove.json"), "w"))
    nets = zone_nets(su)
    if not nets:
        return route, {}
    J = Judge(R, su, nets)
    budget = 60.0 * float(su.get("pour_move_min", 20.0))
    # setup "pour_prune": "all" (default; every redundant unit), "hit" (only units in exact violation: removing
    # redundant copper elsewhere trusts the fill model, which misjudged a few units on test board N / test board O /
    # test board P and stranded GND in KiCad), false (no prune)
    pm = su.get("pour_prune", "all")
    if pm in (False, None, "off", "none"):
        pinfo = dict(skipped=True)
    else:
        route, pinfo = prune(R, su, route, log=log, judge=J, budget_s=0.5 * budget, only_hit=(pm == "hit"))
    route, finfo = fix(R, su, route, log=log, judge=J, budget_s=0.5 * budget)
    return route, dict(prune=pinfo, move=finfo)
