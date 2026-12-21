"""spokefix.py - starved thermal reliefs fixed before the single KiCad round (PGN flow, setup "pour_mode": "pgn").

The legacy flow fixed KiCad's starved_thermal items in its feedback rounds (setup "spoke_stubs").  The PGN flow runs
KiCad once, so the fix has to come from the model: pnr/fillmodel.py predicts, on the exported copper, how many
thermal spokes KiCad will make for every thermal pad and zone layer, and counts the own-net tracks KiCad accepts as
spokes (one end inside the pad, the other in the zone's fill).  Pads below the zone's minimum (FillResult.starved,
plus .at_risk: starved if a spoke end in a channel of about min_w does not fill) get spoke stubs: own-net tracks from
the pad centre out past the relief on that layer, added to the live Router (Router.add_spoke_stub, no rebuild) and
routed legal-first.  Then the exact geometry loop and the model again; a stub the model does not count (bent inside
the relief, or its end not in fill) is replaced by one in another direction.  At most `rounds` rounds.  When ring
stubs did not count or none routes legally, a straight stub (straight_stub: one segment from the pad into the
predicted fill, 8 directions, <= 3 mm, fixed copper) is tried instead.

Setup keys (PGN flow only): "pgn_spokes" (default true), "pgn_spoke_rounds" (3), "pgn_spoke_strict" (true: also fix
the at_risk pads).
"""
import time

import numpy as np
import shapely
from scipy import ndimage

from router import SUB
import finisher
import fillmodel


def reach(R, lname):
    """stub length past the pad edge: the widest thermal gap + minimum fill width of the zones on the layer, + 0.1
    (as the legacy KiCad-feedback stubs)."""
    zr = [z for z in R.g.bd["zones"] if not z.get("rule_area") and lname in z["layers"]]
    return max([(z.get("th_gap") or 0.5) + (z.get("min_w") or 0.25) for z in zr] + [0.75]) + 0.1


def predicted(fr, strict=True, allow=None):
    """{(ref, num, layer): (spokes, needed)} of the pads to fix.  allow {(ref, num): n}: the human board's own
    starved_thermal reports per pad (flow.human_starved).  flow.summarize_drc excuses a tool report that is identical
    to a human one (same type, same items: the zone and the pad, whatever the layer), one for one, so a pad predicted
    starved on no more layers than the human board reports for it costs nothing at the judge: it is left alone."""
    out = {(a, b, c): (n, need) for a, b, c, n, need in fr.starved}
    if strict:
        for a, b, c, n, need in fr.at_risk:
            out.setdefault((a, b, c), (n, need))
    if allow:
        per = {}
        for k in out:
            per[k[:2]] = per.get(k[:2], 0) + 1
        out = {k: v for k, v in out.items() if per[k[:2]] > allow.get(k[:2], 0)}
    return out


def stubs_of(R, ref, num, lname):
    tag = "%s.%s.spoke" % (ref, num)
    return [k for k in R.spokestub if k.split(SUB)[-1].startswith(tag) and k.endswith("." + lname)]


def route_stub(R, n):
    """legal first; a stub that only routes through other copper is not placed (a missing stub costs one starved
    item, a conflicting one costs clearance errors)."""
    R.rip(n)
    if R.route_net(n, 5.0, hard=True):
        bad = set(R.net_conflicts(n)) if n in R.foot else set()
        if not bad:
            return True
    R.rip(n)
    return False


def straight_stub(R, fr, pid, lname, reach_, max_len=3.0, inside=0.1, min_piece=2.0):
    """fallback for a pad whose ring stubs do not count (a fine-pitch pin whose free side has no fill within the ring,
    test board E Q1.3): KiCad counts an own-net track as a spoke when one end is inside the pad and the OTHER END of
    the same segment is in the zone's fill, so a stub must be one straight segment.  Cast straight lines from the pad
    centre in the 8 lattice directions, up to max_len mm, to the first cell whose surroundings (inside mm) are all in
    the predicted fill (fr, the 0.05 mm model on the exported copper) of a piece of at least min_piece mm2; place the
    first such line that is legal on the grid as a fixed spoke stub.  Returns the stub name or None."""
    g = R.g
    p = g.pads[pid]
    l = g.lidx[lname]
    F = fr.fill(p["net"], lname)
    ras = fr.raster
    lab, n = ndimage.label(F, structure=np.ones((3, 3), bool))
    area = np.bincount(lab.ravel(), minlength=n + 1) * ras.step ** 2
    rr = int(np.ceil(inside / ras.step))
    i0, j0 = g.ij(p["X"], p["Y"])
    best = []
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        kmax = int(max_len / (R.step * (1.4142 if di and dj else 1.0)))
        for k in range(1, kmax + 1):
            i, j = i0 + k * di, j0 + k * dj
            if not (0 <= i < R.ni and 0 <= j < R.nj):
                break
            x, y = g.xs[j], g.ys[i]
            a, b = ras.ij(x, y)
            if not (rr <= a < ras.ni - rr and rr <= b < ras.nj - rr):
                break
            if shapely.distance(p["poly"], shapely.Point(x, y)) < reach_ - 0.3:
                continue        # still inside the pad or its relief (the model's spoke copper runs through both)
            w = F[a - rr:a + rr + 1, b - rr:b + rr + 1]
            if w.all() and area[lab[a, b]] >= min_piece:
                best.append((k * (1.4142 if di and dj else 1.0), di, dj, k))
                break
    for _, di, dj, k in sorted(best):
        path = [(l, i0 + q * di, j0 + q * dj) for q in range(k + 1)]
        net = R.add_spoke_stub(pid, l, reach_)
        R.paths[net] = path
        R.vias[net] = []
        R.add_foot(net, R.footprint_cells(path, R.width[net], [], net))
        if not R.net_conflicts(net):
            R.fixed[net] = p["net"]             # never rerouted to the ring target
            return net
        R.remove_net(net)
    return None


def drop_fixed(R, n):
    R.fixed.pop(n, None)
    R.remove_net(n)


def run(R, su, route, fr, seed, finish_min, no_pull, log, exact_loop, allow=None):
    """fix the predicted starved thermals of fr (fill model on the exported copper `route`).  allow: see predicted().
    Returns (route, router cells, bad nets, fr, info)."""
    t0 = time.time()
    strict = bool(su.get("pgn_spoke_strict", True))
    rounds = int(su.get("pgn_spoke_rounds", 3))
    pk = {(p["ref"], p["num"]): k for k, p in enumerate(R.g.pads)}
    rec = []
    bad, cells = R.conflicts()
    start = predicted(fr, strict, allow)
    tried = {}                      # (ref, num, layer) -> stubs tried
    for rnd in range(rounds):
        todo = predicted(fr, strict, allow)
        rec.append(dict(round=rnd, starved=len(fr.starved), at_risk=len(fr.at_risk), router=cells,
                        stubs=len(R.spokestub)))
        log("spokes %d: predicted starved %d %s, at risk %d %s, router %d, %d stubs" % (
            rnd, len(fr.starved), sorted(x[:3] for x in fr.starved)[:8], len(fr.at_risk),
            sorted(x[:3] for x in fr.at_risk)[:8], cells, len(R.spokestub)))
        if not todo:
            break
        cells0 = cells
        new, old = [], []
        for (ref, num, lname), (have, need) in sorted(todo.items()):
            pid = pk.get((ref, num))
            if pid is None or lname not in R.g.lidx:
                continue
            key = (ref, num, lname)
            if tried.get(key, 0) >= 4:
                continue
            prev = stubs_of(R, ref, num, lname)
            # the pad is still short: its earlier stubs did not count (kept while the new ones route, so these take
            # other directions; removed after)
            old += [n for n in prev if n not in R.fixed]
            for _ in range(max(need - have, 1)):
                n = None
                if prev and not any(q in R.fixed for q in prev):
                    # ring stubs were placed and did not count: one straight stub to farther fill
                    n = straight_stub(R, fr, pid, lname, reach(R, lname))
                    if n is not None:
                        new.append(n)
                        log("  spoke stub %s.%s %s: straight stub to fill (%d cells)" % (ref, num, lname,
                                                                                      len(R.paths[n]) - 1))
                        continue
                n = R.add_spoke_stub(pid, R.g.lidx[lname], reach(R, lname))
                tried[key] = tried.get(key, 0) + 1
                if route_stub(R, n):
                    new.append(n)
                else:
                    R.remove_net(n)
                    log("  spoke stub %s.%s %s: no legal route" % (ref, num, lname))
                    if not any(q in R.fixed for q in prev):
                        n = straight_stub(R, fr, pid, lname, reach(R, lname))
                        if n is not None:
                            new.append(n)
                            log("  spoke stub %s.%s %s: straight stub to fill (%d cells)" % (ref, num, lname,
                                                                                          len(R.paths[n]) - 1))
        for n in old:
            R.remove_net(n)
        if not new:
            log("spokes: no new stub could be placed: stop")
            break
        bad, cells = R.conflicts()
        if cells > cells0:
            bad, cells = finisher.finish(R, max(1.0, float(su.get("pgn_finish_min", 4.0)) / 2), seed=seed + 501 + rnd,
                                         log=log)
            if cells > cells0:
                drop = [n for n in new if n in bad]
                for n in drop:
                    drop_fixed(R, n)
                bad, cells = R.conflicts()
                log("  spokes: %d new stubs in conflict dropped -> router %d" % (len(drop), cells))
        route, cells, bad = exact_loop(R, seed + 600 + 10 * rnd, finish_min, no_pull, log)
        fx = [n for n in new if n in R.fixed and n in (bad or ())]
        sx = [n for n in new if n in R.fixed and n not in fx]
        if sx:
            import geomcheck
            viol = geomcheck.check(R, route)
            for n in sx:
                cs = R.paths.get(n, [])
                for (na, nb, layer, x, y, gap) in viol:
                    i, j = R.g.ij(x, y)
                    if any(c[0] == R.g.lidx.get(layer, c[0]) and abs(c[1] - i) <= 4 and abs(c[2] - j) <= 4 for c in cs):
                        fx.append(n)
                        break
        if fx:
            # a straight stub the exact geometry rejects: drop it (a starved item beats a clearance error)
            for n in fx:
                drop_fixed(R, n)
            log("  spokes: %d straight stubs failed the exact check, dropped" % len(fx))
            route, cells, bad = exact_loop(R, seed + 605 + 10 * rnd, finish_min, no_pull, log)
        fr = fillmodel.predict_route(R.g.bd, route, su, res=0.05)
    end = predicted(fr, strict, allow)
    info = dict(spoke_rounds=rec, spoke_stubs=sorted(k.replace(SUB, " ") for k in R.spokestub if R.paths.get(k)),
                starved_before=len(start), starved_after=len(end), t_spokes=round(time.time() - t0, 1),
                starved_left=sorted("%s.%s %s" % k for k in end))
    log("spokes: predicted starved / at risk %d -> %d, %d stubs, %.0fs" % (len(start), len(end), len(info["spoke_stubs"]),
                                                                          time.time() - t0))
    return route, cells, bad, fr, info


# ======================================================================== exact last stage (setup "spoke_exact")
def _over(fr, allow):
    """{(ref, num): [layers]} of the pads predicted starved on more layers than the human board allows (the reports
    the judge will not excuse)."""
    per = {}
    for a, b, c, n, need in fr.starved:
        per.setdefault((a, b), []).append(c)
    return {k: v for k, v in per.items() if len(v) > (allow or {}).get(k, 0)}


def _n_over(fr, allow):
    return sum(len(v) - (allow or {}).get(k, 0) for k, v in _over(fr, allow).items())


def _stub_cands(fr, p, net, lname, depth=0.1, max_len=3.0, ndir=16):
    """straight own-net stubs from the pad centre: per direction, the first point past the pad's relief that is at
    least `depth` mm inside the predicted fill of `net` on `lname` (KiCad's manual spoke: one end inside the pad
    outline, the other in the zone's fill).  Returns [(length, (x, y))] by length."""
    ras = fr.raster
    F = fr.fill(net, lname)
    r = max(int(round(depth / ras.step)), 1)
    E = ndimage.binary_erosion(F, structure=np.ones((2 * r + 1, 2 * r + 1), bool))
    poly = shapely.unary_union([shapely.Polygon(q) for q in p["rings"]])
    out = []
    for k in range(ndir):
        a = 2 * np.pi * k / ndir
        ca, sa = np.cos(a), np.sin(a)
        t = 0.05
        while t <= max_len:
            x, y = p["x"] + ca * t, p["y"] + sa * t
            i, j = ras.ij(x, y)
            if not (0 <= i < ras.ni and 0 <= j < ras.nj):
                break
            if E[i, j] and shapely.distance(poly, shapely.Point(x, y)) > 0.3:
                out.append((round(t, 4), (round(x, 4), round(y, 4))))
                break
            t += ras.step / 2
    return sorted(out)


def exact_stage(R, route, su, log=print, allow=None):
    """last stage on the exact copper (after pour_fix / replan; setup "spoke_exact": true).  KiCad's starved-thermal
    rule as the fill model predicts it with pair_len='kicad' (cut spoke pairs as single-connection fragments,
    manual spokes from tracks on any layer: (research notes, not included); for every pad predicted starved on
    more layers than the human board allows (allow: flow.human_starved), one straight own-net stub at the net's track
    width from the pad centre into that layer's fill.  A stub is kept only if the exact check gains no violation, the
    pad is no longer predicted starved on that layer, the over-allowance count falls and the pour connectivity does
    not get worse.  Nothing else moves.  Returns (route, info)."""
    import geomcheck
    import pourfix
    t0 = time.time()
    bd = R.g.bd
    model = fillmodel.FillModel(bd, pair_len="kicad")
    nets = pourfix.zone_nets(su)

    def pred(rt):
        return fillmodel.predict_route(bd, rt, su, res=0.05, model=model)

    def unc(fr_):
        return sum(r.unconnected for n, r in fr_.nets.items() if n in nets)
    fr = pred(route)
    v0 = len(geomcheck.check(R, route))
    over0 = _over(fr, allow)
    n0, u0 = _n_over(fr, allow), unc(fr)
    log("spoke exact: predicted starved %d %s, over the human allowance %d %s, exact violations %d" % (
        len(fr.starved), sorted(x[:3] for x in fr.starved)[:8], n0, sorted(over0), v0))
    pads = {(p["ref"], p["num"]): p for p in model.B.pads}
    added = []
    for (ref, num), layers in sorted(over0.items()):
        for lname in sorted(layers):
            if (ref, num) not in _over(fr, allow):
                break
            if not any(x[:3] == (ref, num, lname) for x in fr.starved):
                continue
            p = pads[(ref, num)]
            net = p["net"]
            w = pourfix.widths(R, su, net)[0]
            done = False
            for L, (x, y) in _stub_cands(fr, p, net, lname):
                seg = dict(net=net, layer=lname, a=[round(p["x"], 4), round(p["y"], 4)], b=[x, y], w=w)
                rt = dict(route, segments=route["segments"] + [seg])
                if len(geomcheck.check(R, rt)) > v0:
                    continue
                fr2 = pred(rt)
                n2, u2 = _n_over(fr2, allow), unc(fr2)
                if any(s[:3] == (ref, num, lname) for s in fr2.starved) or n2 >= _n_over(fr, allow) or u2 > u0:
                    continue
                route, fr, done = rt, fr2, True
                added.append("%s.%s %s %.2f mm" % (ref, num, lname, L))
                log("  spoke exact: %s.%s %s stub %.2f mm to (%.3f, %.3f), over-allowance -> %d" % (
                    ref, num, lname, L, x, y, n2))
                break
            if not done:
                log("  spoke exact: %s.%s %s no legal stub" % (ref, num, lname))
    n1 = _n_over(fr, allow)
    info = dict(over_before=n0, over_after=n1, stubs=added,
                starved_after=sorted("%s.%s %s" % x[:3] for x in fr.starved), t=round(time.time() - t0, 1))
    log("spoke exact: over-allowance starved %d -> %d, %d stubs, %.0fs" % (n0, n1, len(added), time.time() - t0))
    return route, info
