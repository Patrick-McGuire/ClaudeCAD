"""unrouted.py - connections the lattice never completed as a defect class of the exact stages (research round 5,
idea R5-3; research notes).

The exact ladder (exactroute / tangle) only takes exact-violation clusters, pourfix and replan only pour nets.  A
signal net the negotiation never finished (a "failing" net, a pad left without copper, a net whose exported copper
falls apart into several islands) reaches KiCad as an unconnected item and no stage looks at it.  This stage runs
last (after pour_fix / replan) on the exported copper:

  1. ITEMS: every signal net (exactroute.signal_nets: not a pour / plane net) whose pads are in more than one island
     of its copper (exactroute.islands: KiCad's joining rules; a pad without copper is its own island).
  2. DIRECT: exactroute.connect at the net's own width (its existing track width, one width per net) between the
     islands, everything else fixed.
  3. YIELD: if there is no exact path, the replan oracle (minimum-blocker corridor, pnr/replan.py) for this signal
     net between its main island and the others: the smallest sets of other signal nets whose removal joins them,
     then replan.try_set lays the join in the corridor and reconnects the blockers around it (local, then full rip;
     blockers of blockers as in replan.run / tangle).
  4. ACCEPT only when no exact violation involves the net or a moved net near the change, the board total of exact
     violations does not rise, no moved net gets more islands, the net gets fewer islands, and the fill model does
     not predict more pour unconnected items + starved thermals.

Nothing to do (every signal net one island): the route is returned unchanged, so a legal board's route.json is
byte-identical with the stage on.  Deterministic: sorted iteration, work charged to determ's virtual clock by the
exactroute calls; budget setup "unrouted_min" (virtual minutes, default 20).

Opt-in hook: setup "unrouted_fix": true runs stage() last in flow.py's PGN path.  Offline: an offline test script (not included).
"""
import collections, math, time
import numpy as np
from shapely.geometry import Point

import determ
import exactroute as xr
import geomcheck
import pull
import replan as rp
import tangle as tg

BOXES = (2.0, 5.0, 10.0)     # oracle boxes: the islands' box grown by these (mm)


def _isl(R, route, net):
    """the net's pad islands (exactroute.islands), merged where a track's centreline crosses a pad of another island
    on a shared layer: KiCad joins those (test board H det/all s0: a 3V3_OUT track runs through U4.8 off its
    centre with both ends outside it, and KiCad reports no unconnected item)."""
    isl = [I for I in xr.islands(R, net, [s for s in route["segments"] if s["net"] == net],
                                 [v for v in route["vias"] if v["net"] == net]) if I.pads]
    if len(isl) < 2:
        return isl
    g = R.g
    par = list(range(len(isl)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, Ia in enumerate(isl):
        for b, Ib in enumerate(isl):
            if a == b or f(a) == f(b):
                continue
            if any(s["layer"] in {g.layers[l] for l in p["layers"]} and p["poly"].intersects(xr._geom(s))
                   for p in Ia.pads for s in Ib.segs):
                par[f(b)] = f(a)
    out = collections.OrderedDict()
    for k, I in enumerate(isl):
        M = out.setdefault(f(k), xr.Island())
        M.pads += I.pads; M.segs += I.segs; M.vias += I.vias
    return list(out.values())


def items(R, route):
    """[(net, number of pad islands, [pad names per island])] for every signal net that is not one island."""
    is_sig = xr.signal_nets(R)
    nets = sorted({p["net"] for p in R.g.pads if p["net"] and p["kind"] != "npth" and p["layers"]})
    out = []
    for n in nets:
        if not is_sig(n) or len(xr.net_pads(R, n)) < 2:
            continue
        isl = _isl(R, route, n)
        if len(isl) > 1:
            out.append((n, len(isl), [["%s.%s" % (p["ref"], p["num"]) for p in I.pads] for I in isl]))
    return out


def _ends(R, ras, I, w, free):
    m = xr.join_mask(R, ras, I, w).astype(bool) & free
    if not m.any():
        m = xr.pad_fallback_mask(R, ras, I, free).astype(bool)
    return m


def _oracle(R, route, net, w, isl, grow):
    """(Oracle, src, tgt) for the net's main island (most pads) vs the others, in the islands' box + grow."""
    g = R.g
    geoms = [p["poly"] for I in isl for p in I.pads] + [xr._geom(s) for I in isl for s in I.segs]
    ob = g.outline.bounds
    bx = xr._grow(xr._bbox(geoms), grow)
    bx = (max(bx[0], ob[0]), max(bx[1], ob[1]), min(bx[2], ob[2]), min(bx[3], ob[3]))
    area = (bx[2] - bx[0]) * (bx[3] - bx[1])
    h = math.ceil(max(rp.OR_HMIN, math.sqrt(area / rp.OR_CELLS)) / 0.005) * 0.005
    O = rp.Oracle(R, route, net, w, bx, h)
    si = max(range(len(isl)), key=lambda k: (len(isl[k].pads), -k))
    src = _ends(R, O.ras, isl[si], w, O.free0)
    tgt = np.zeros_like(src)
    for k, I in enumerate(isl):
        if k != si:
            tgt |= _ends(R, O.ras, I, w, O.free0)
    if not src.any() or not tgt.any():
        return None
    O.ends = [(src, tgt)]
    return O, src, tgt


def run(R, route, su, log=print, budget_min=None, max_b=None):
    """returns (new route, info).  route is not modified; it is returned as is when there is nothing to do."""
    t_wall = time.time()
    v0 = determ.now()
    budget = 60.0 * float(budget_min if budget_min is not None else su.get("unrouted_min", 20.0))
    max_b = rp.MAX_B if max_b is None else max_b
    todo = items(R, route)
    info = dict(items=[dict(net=n, islands=k, pads=ps) for n, k, ps in todo], fixed=[], failed=[])
    if not todo:
        log("unrouted: every signal net is one island")
        return route, info
    log("unrouted: %d signal nets not complete: %s" % (len(todo), ["%s (%d islands: %s)" % (
        n, k, " | ".join("/".join(p[:3]) for p in ps)) for n, k, ps in todo][:8]))
    route = dict(segments=[dict(s) for s in route["segments"]], vias=[dict(v) for v in route["vias"]])
    is_sig = xr.signal_nets(R)
    pour = xr.Pour(R, su)
    p0 = pour.score(route)
    nviol = len(geomcheck.check(R, route))
    work = xr.Work()
    for net, _, _ in todo:
        while determ.now() - v0 < budget:
            isl = _isl(R, route, net)
            if len(isl) <= 1:
                break
            k0 = len(isl)
            w = xr.net_width(R, route, net)
            done = None

            def check(new, S, net=net, k0=k0):
                nets = set(S) | {net}
                box = xr.changed_box(route, new, nets)
                vloc = xr.local_check(R, new, nets, box) if box is not None else []
                if vloc:
                    return False, "%d violations, e.g. %s" % (len(vloc), vloc[:2]), None
                for n in sorted(S):
                    b0 = pull.net_islands(R, n, [s for s in route["segments"] if s["net"] == n],
                                          [v for v in route["vias"] if v["net"] == n])
                    b1 = pull.net_islands(R, n, [s for s in new["segments"] if s["net"] == n],
                                          [v for v in new["vias"] if v["net"] == n])
                    if b1 > max(b0, 1):
                        return False, "islands %s %d > %d" % (n, b1, b0), None
                k1 = len(_isl(R, new, net))
                if k1 >= k0:
                    return False, "islands %s %d -> %d" % (net, k0, k1), None
                vall = geomcheck.check(R, new)
                if len(vall) > nviol:
                    return False, "board violations %d > %d" % (len(vall), nviol), None
                p1 = pour.score(new)
                if p1 > p0:
                    return False, "pour score %d > %d" % (p1, p0), None
                return True, "ok, islands %d -> %d, violations %d, pour score %d" % (k0, k1, len(vall), p1), \
                    (len(vall), p1, new)

            # 1. direct: own-net exact path, everything else fixed
            cur = dict(segments=list(route["segments"]), vias=list(route["vias"]))
            if xr.connect(R, cur, net, w, None, work, log):
                good, why, res = check(cur, set())
                log("  unrouted %s: direct exact join w %.3f: %s" % (net, w, why))
                if good:
                    done = (dict(net=net, kind="direct", w=w, why=why), res)
            else:
                log("  unrouted %s: no direct exact path (w %.3f)" % (net, w))
            # 2. yield: minimum blocker sets of other signal nets, moved around the join
            if done is None:
                for grow in BOXES:
                    if done is not None or determ.now() - v0 > budget:
                        break
                    ob = _oracle(R, route, net, w, isl, grow)
                    if ob is None:
                        log("  unrouted %s: no free end cells in the %.0f mm box" % (net, grow))
                        continue
                    O, src, tgt = ob
                    sets = O.blocker_sets(src, tgt, max_b=max_b, movable=is_sig, log=log)
                    msets = [T for T, _ in sets if all(is_sig(n) for n in T)]
                    log("  unrouted %s (box +%.0f mm): blocker sets %s" % (net, grow, [list(T) for T, _ in sets[:8]]))
                    if not msets:
                        continue

                    def ranked(T):
                        cor = O.corridor(T, src, tgt, w)
                        Lc = cor[1] if cor else 1e9
                        copper = sum(math.dist(s["a"], s["b"]) for s in route["segments"] if s["net"] in T)
                        return (len(T), round(Lc, 3), round(copper, 3), T)
                    msets = sorted(msets, key=ranked)[:rp.MAX_SETS]
                    queue = [(T, (), False) for T in msets]
                    qseen = set(queue)
                    ntry = 0
                    while queue and ntry < rp.MAX_TRIES and determ.now() - v0 < budget:
                        T, ex, fb = queue.pop(0)
                        ntry += 1
                        if ex or fb:
                            log("    set %s + blockers of blockers %s%s" % (list(T), list(ex),
                                                                         " (many-pad nets fully ripped)" if fb else ""))
                        r, fails = rp.try_set(R, su, route, O, src, tgt, net, T, [w], work, log, check, extra=ex,
                                              fullbig=fb)
                        if r is not None:
                            cur, rec, res = r
                            rec["kind"] = "yield"
                            done = (rec, res)
                            break
                        if not fb and any(len(xr.net_pads(R, n)) > xr.FULL_MAX_PADS for n in set(T) | set(ex)):
                            k3 = (T, ex, True)
                            if k3 not in qseen:
                                qseen.add(k3)
                                queue.append(k3)
                        if len(T) + len(ex) >= rp.MAX_MOVE:
                            continue
                        ev = collections.Counter()
                        rank = {}
                        done_n = set()
                        for (n, st, hint) in fails:
                            if n in done_n or len(done_n) >= 2:
                                continue
                            done_n.add(n)
                            cands = rp.near_nets(R, st, hint, rp.NEAR, set(T) | set(ex) | {net, n}, is_sig)
                            for o in tg.blockers(R, st, n, xr.net_width(R, route, n), hint, cands, log):
                                ev[o] += 1
                                rank.setdefault(o, len(rank))
                        if ev:
                            log("    blockers of %s: %s" % (sorted(done_n), dict(ev)))
                        add = []
                        for o in sorted(ev, key=lambda o: (-ev[o], rank[o]))[:3]:
                            k2 = (T, tuple(sorted(set(ex) | {o})), fb)
                            if k2 not in qseen:
                                qseen.add(k2)
                                add.append(k2)
                        queue = add + queue
            if done is None:
                info["failed"].append(dict(net=net, islands=k0, why="no move validated"))
                log("  unrouted %s: not fixed (%d islands)" % (net, k0))
                break
            rec, (nv1, p1, new) = done
            moved = sorted(set(rec.get("blockers", [])) | set(rec.get("extra", [])))
            L0 = sum(math.dist(s["a"], s["b"]) for s in route["segments"] if s["net"] in moved or s["net"] == net)
            L1 = sum(math.dist(s["a"], s["b"]) for s in new["segments"] if s["net"] in moved or s["net"] == net)
            rec.update(islands=k0, length0=round(L0, 2), length1=round(L1, 2))
            log("  unrouted %s: fixed (%s%s), length %.1f -> %.1f mm; %s" % (
                net, rec["kind"], ", moved " + "+".join(moved) if moved else "", L0, L1, rec["why"]))
            info["fixed"].append(rec)
            route, nviol, p0 = new, nv1, p1
    left = items(R, route)
    info.update(left=[n for n, _, _ in left], searches=work.searches, expansions=work.exp,
                t_wall=round(time.time() - t_wall, 1), virtual_s=round(determ.now() - v0, 1) if determ.ON else None)
    log("unrouted: %d -> %d incomplete signal nets, %d fixes, %d exact violations, %.0fs" % (
        len(todo), len(left), len(info["fixed"]), nviol, time.time() - t_wall))
    return route, info


def stage(R, route, su, log=print, out=None):
    """the flow stage (setup "unrouted_fix": true, last before KiCad).  Writes out/route_pre_unrouted.json when
    there is something to do.  Returns (route, info)."""
    import json, os
    if out and items(R, route):
        json.dump(route, open(os.path.join(out, "route_pre_unrouted.json"), "w"))
    return run(R, route, su, log=log)
