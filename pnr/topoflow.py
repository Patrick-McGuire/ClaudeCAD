"""topoflow.py - I095: the whole-board topological router (pnr/toporoute.py + pnr/rubber.py) as a routing engine.

Standalone: nothing in the flow imports it.  Pipeline (run as a script, see main()):

 1. via plan (human-free): the layer assignment and via sites of a coarse tool routing (default: the relaxed lattice
    copper of a flow run, `route_relaxed.json`: the d = 0.1 mm lattice negotiation, before any realisation).  Each via
    is snapped to the nearest legal site at the true rules (pnr/viasites.py exact slack against pads / drills / holes /
    edge / keep-outs and the vias already placed).  The tracks themselves are discarded: per (net, layer) the coarse
    copper only says which terminals (pads, vias) one copper island joins; each island becomes a Euclidean minimum
    spanning tree of 2-terminal paths between its terminals (mode "mst"; mode "nodes" keeps the coarse copper's
    junction points as fixed terminals instead, as the I002 window test did with the human's).
 2. toporoute negotiation of all paths (signal nets and the pour net's stubs alike) on the whole board, every layer,
    with the I002 follow-up's realiser-aware settings (exit pricing, deep / free exits, rungs, centre exits).
 3. rubber.realise (wrap select, squeezed bends, frozen free ends, legal rung hops) + rubber.polish (damped + greedy).
 4. compact.post_stage (I021 LP compaction) on the realised copper.
 5. KiCad: the copper on a stripped board copy + zone refill + DRC (checkpoint.kicad_judge, as flow.py), and
    optionally the flow's post-stage chain from pour_movable (checkpoint.py resume on a synthetic run dir).

Every stage writes its route.json-like copper and a result json into the out dir.
"""
import collections
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import shapely
from shapely.geometry import LineString, Point

import topo
import rubber
import toporoute


# ------------------------------------------------------------------------------------------------- via plan
def snap_vias(bd, su, vias, log, step=0.01, rmax=0.8, room=0.0, room_rmax=1.0):
    """each via moved to the nearest legal centre (true rules) in a disc of radius rmax, given the vias placed before
    it (order: as given).  room > 0 (escape-aware): first the nearest centre within room_rmax whose copper keeps
    `room` mm more than the rule from every foreign obstacle (a track still passes between the via and a pin), and
    only if there is none the nearest legal one.  Returns (vias, stats)."""
    import viasites
    F = viasites.Fixed(bd, su)
    out, moved, fails, dist, roomy = [], 0, 0, [], 0
    n = int(round(rmax / step))
    gx, gy = np.meshgrid(np.arange(-n, n + 1) * step, np.arange(-n, n + 1) * step)
    off = np.stack([gx.ravel(), gy.ravel()], 1)
    r = np.hypot(off[:, 0], off[:, 1])
    keep = r <= rmax + 1e-9
    off, r = off[keep], r[keep]
    o = np.argsort(r, kind="stable")
    off, r = off[o], r[o]
    for v in vias:
        x, y, d, dr = float(v["x"]), float(v["y"]), float(v["d"]), float(v.get("drill", 0.3))
        probe = F.probe_via(d, dr)
        ok = []
        if room > 0:
            pr2 = F.probe_via(d + 2 * room, dr)
            m = r <= room_rmax + 1e-9
            s2 = F.slack(x + off[m, 0], y + off[m, 1], pr2, net=v["net"])
            # the edge rule scales with the probe too: judge the edge at the true via size
            se = F.slack(x + off[m, 0], y + off[m, 1], probe, net=v["net"])
            ok = np.nonzero((s2 >= 1e-4) & (se >= 1e-4))[0]
            if len(ok):
                roomy += 1
        if not len(ok):
            s = F.slack(x + off[:, 0], y + off[:, 1], probe, net=v["net"])
            ok = np.nonzero(s >= 1e-4)[0]
        w = dict(v)
        if len(ok):
            k = ok[0]
            w["x"], w["y"] = round(x + off[k, 0], 4), round(y + off[k, 1], 4)
            if r[k] > 1e-9:
                moved += 1
                dist.append(float(r[k]))
        else:
            fails += 1
            log("  via %s at (%.3f, %.3f): no legal site within %.2f mm (kept)" % (v["net"], x, y, rmax))
        F.add_via(w["x"], w["y"], d, dr, w["net"])
        out.append(w)
    return out, dict(vias=len(vias), moved=moved, fails=fails, roomy=roomy, room=room, max_move=round(max(dist or [0.0]), 4),
                     mean_move=round(float(np.mean(dist)) if dist else 0.0, 4))


def islands(g, route, layers, nets=None):
    """per (net, layer): the copper islands of route (segments + own pads + vias touching), as lists of terminals
    ('pad', i) / ('via', j) plus the island's max track width.  Returns [(net, layer, w, [terminals])]"""
    out = []
    by = collections.defaultdict(list)
    for s in route["segments"]:
        if s.get("net") and s["layer"] in layers and (nets is None or s["net"] in nets):
            by[(s["net"], s["layer"])].append(s)
    pads_by = collections.defaultdict(list)
    for i, p in enumerate(g.pads):
        if p["net"] and p["kind"] != "npth":
            for l in p["layers"]:
                pads_by[(p["net"], g.layers[l])].append(i)
    vias_by = collections.defaultdict(list)
    for j, v in enumerate(route["vias"]):
        for L in (v.get("layers") or layers):
            vias_by[(v["net"], L)].append(j)
    for (net, L), ss in sorted(by.items()):
        items = []
        for s in ss:
            a, b = tuple(s["a"]), tuple(s["b"])
            items.append((LineString([a, b]) if a != b else Point(a), s["w"] / 2, None, s["w"]))
        for i in pads_by.get((net, L), []):
            items.append((g.pads[i]["poly"], 0.0, ("pad", i), 0.0))
        for j in vias_by.get((net, L), []):
            v = route["vias"][j]
            items.append((Point(v["x"], v["y"]), v["d"] / 2, ("via", j), 0.0))
        par = list(range(len(items)))

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        tree = shapely.STRtree([it[0] for it in items])
        ii, jj = tree.query([it[0] for it in items], predicate="dwithin", distance=1.0)
        for i, j in zip(ii, jj):
            if i < j and items[i][0].distance(items[j][0]) <= items[i][1] + items[j][1] + 1e-4:
                par[f(i)] = f(j)
        grp = collections.defaultdict(list)
        for k in range(len(items)):
            grp[f(k)].append(k)
        for ks in grp.values():
            terms = [items[k][2] for k in ks if items[k][2] is not None]
            ws = [items[k][3] for k in ks if items[k][2] is None]
            if len(terms) >= 2 and ws:
                out.append((net, L, max(ws), terms))
    return out


def _tshape(g, vias, t):
    if t[0] == "pad":
        return g.pads[t[1]]["poly"]
    v = vias[t[1]]
    return Point(v["x"], v["y"]).buffer(v["d"] / 2, quad_segs=16)


def mst_paths(g, isl, vias):
    """rubber.Path list: per island a minimum spanning tree (shape-to-shape distance) over its terminals; terminals
    whose copper already touches are joined without a path"""
    paths = []
    for net, L, w, terms in isl:
        terms = sorted(set(terms))
        sh = [_tshape(g, vias, t) for t in terms]
        n = len(terms)
        D = [[sh[i].distance(sh[j]) if i != j else 0.0 for j in range(n)] for i in range(n)]
        inn, key, par = [False] * n, [math.inf] * n, [-1] * n
        key[0] = 0.0
        for _ in range(n):
            u = min((k for k in range(n) if not inn[k]), key=lambda k: (key[k], k))
            inn[u] = True
            if par[u] >= 0 and D[u][par[u]] > 1e-4:
                t0, t1 = terms[par[u]], terms[u]
                P = rubber.Path(len(paths), net, L, w, [], t0, t1)
                route = dict(vias=vias)
                P.p0 = rubber._tpoint(g, route, t0, None)
                P.p1 = rubber._tpoint(g, route, t1, None)
                P.pts = [P.p0, P.p1]
                P.r0 = rubber._tregion(g, route, t0)
                P.r1 = rubber._tregion(g, route, t1)
                paths.append(P)
            for k in range(n):
                if not inn[k] and D[u][k] < key[k]:
                    key[k], par[k] = D[u][k], u
    return paths


# ------------------------------------------------------------------------------------- layer re-planning
VIA_COST = 1.0           # mm charged per new via in a plan comparison
NSITE = 8                # legal via sites per leg (spaced along the leg) scored by topological cost
SITE_STEP = 0.1          # via site grid (mm)
SITE_REACH = 1.5         # sites within the leg's terminal bbox + this (mm)
BLOCK_GAP = 0.6          # a via closer than this (copper to copper) to an unrouted leg's foreign pad is moved off it
MAX_DETOUR = 25.0        # a re-plan move may cost at most this much more than the leg's route (mm)


class Conn:
    """a 2-terminal connection of a net: X, Y terminals ('pad', i) / ('via', j); legs [(layer, ta, tb)] (one leg: a
    single-layer path; more: split by planned vias)"""
    __slots__ = ("net", "w", "X", "Y", "legs", "moves")

    def __init__(self, net, w, X, Y, legs):
        self.net, self.w, self.X, self.Y, self.legs = net, w, X, Y, legs
        self.moves = 0


def term_layers(g, layers, t):
    if t[0] == "pad":
        return {g.layers[l] for l in g.pads[t[1]]["layers"]} & set(layers)
    return set(layers)


def leg_path(g, vias, pid, net, L, w, t0, t1):
    P = rubber.Path(pid, net, L, w, [], t0, t1)
    route = dict(vias=vias)
    P.p0 = rubber._tpoint(g, route, t0, None)
    P.p1 = rubber._tpoint(g, route, t1, None)
    P.pts = [P.p0, P.p1]
    P.r0 = rubber._tregion(g, route, t0)
    P.r1 = rubber._tregion(g, route, t1)
    return P


def conns_from_paths(paths):
    return [Conn(p.net, p.w, p.t0, p.t1, [(p.layer, p.t0, p.t1)]) for p in paths]


class TopoRouterNR(toporoute.TopoRouter):
    """TopoRouter whose routes never pass the same link twice (I095).  A route that does (a U-turn around an obstacle
    and back through the same corridor) is inserted with both passes' slot indices taken from the sketch without the
    path, so the second pass lands on the wrong side of the first and its chords cross other paths (crossdbg.py: all
    whole-board crossings were of this kind).  The A* is re-run with the repeated links closed to this path."""
    max_retry = 6

    def search(self, p, xpen=None, goal_xy=None):
        if goal_xy is not None:
            return super().search(p, xpen, goal_xy)
        injected = []
        r = None
        try:
            for _ in range(self.max_retry):
                r = super().search(p, xpen, goal_xy)
                if r is None:
                    break
                steps = r[0] if xpen is not None else r
                lids = [st[1] for st in steps if st[0] in ("startlink", "link", "goallink")]
                dup = sorted({l for l in lids if lids.count(l) > 1})
                if not dup:
                    break
                for l in dup:
                    k = (p.layer, l, p.net)
                    self._req_cache[k] = toporoute.INF
                    injected.append(k)
                r = None
            if r is None:
                self.last_cost = toporoute.INF
            return r
        finally:
            for k in injected:
                self._req_cache.pop(k, None)


def build(bd, rules, g, layers, vias, conns, log, stall=8):
    """Topo + TopoRouter for the current plan.  Returns (T, TR, paths, owner) with owner[pid] = (conn index, leg)"""
    paths, owner = [], []
    for ci, c in enumerate(conns):
        for k, (L, ta, tb) in enumerate(c.legs):
            paths.append(leg_path(g, vias, len(paths), c.net, L, c.w, ta, tb))
            owner.append((ci, k))
    fixed = dict(segments=[], vias=[dict(net=v["net"], x=v["x"], y=v["y"], d=v["d"]) for v in vias])
    T = topo.Topo(bd, rules, layers=layers, fixed=fixed, log=lambda s: None)
    terms = toporoute.terminal_features(T, paths, g)
    TR = TopoRouterNR(T, paths, terms, log=log)
    TR.exit_pen, TR.deep_exits, TR.free_exits, TR.rungs, TR.rung_max = 20.0, True, True, True, 0.65
    TR.stall = stall
    nt = sum(1 for v in terms.values() if None in v)
    if nt:
        log("  build: %d paths without a terminal feature" % nt)
    return T, TR, paths, owner


class _Tmp:
    __slots__ = ("pid", "net", "layer", "w")

    def __init__(self, pid, net, layer, w):
        self.pid, self.net, self.layer, self.w = pid, net, layer, w


def _feat(T, g, vias, t, L):
    """topo feature id of terminal t on layer L"""
    if t[0] == "pad":
        p = g.pads[t[1]]
        for f in T.features:
            if f.kind == "pad" and L in f.layers and f.ref == p["ref"] and f.num == p["num"] and f.net == p["net"]:
                return f.fid
        return None
    v = vias[t[1]]
    q = Point(v["x"], v["y"])
    for f in T.features:
        if f.kind == "fixed" and f.net == v["net"] and L in f.layers and f.core.geom_type == "Point" \
                and f.core.distance(q) < 1e-4:
            return f.fid
    return None


XPEN_PLAN = 5.0          # plan pricing: mm per crossed path (the re-negotiation after the move resolves them)


def _cost(TR, net, L, w, fs, goal=None, dst=None, xpen=XPEN_PLAN):
    """A* cost of a temporary path in the live sketch; xpen: crossing mode (crossing another path costs xpen)"""
    p = _Tmp(-1, net, L, w)
    TR.term[-1] = (frozenset(fs), frozenset(dst or ()))
    toporoute.TopoRouter.search(TR, p, xpen=xpen, goal_xy=goal)
    c = TR.last_cost
    del TR.term[-1]
    return c


def _sites(F, g, vias, net, ta, tb, d, drill, n=NSITE):
    """legal via sites for a leg ta -> tb: grid points in the leg's bbox + SITE_REACH with exact slack >= 0 (true
    rules, all planned vias), the n best by detour |ta V| + |V tb|, at least 0.4 mm apart"""
    pa = np.array(rubber._tpoint(g, dict(vias=vias), ta, None))
    pb = np.array(rubber._tpoint(g, dict(vias=vias), tb, None))
    lo = np.minimum(pa, pb) - SITE_REACH
    hi = np.maximum(pa, pb) + SITE_REACH
    xs = np.arange(lo[0], hi[0] + 1e-9, SITE_STEP)
    ys = np.arange(lo[1], hi[1] + 1e-9, SITE_STEP)
    X, Y = np.meshgrid(xs, ys)
    X, Y = X.ravel(), Y.ravel()
    s = F.slack(X, Y, F.probe_via(d, drill), net=net)
    ok = s >= 1e-3
    X, Y = X[ok], Y[ok]
    sc = np.hypot(X - pa[0], Y - pa[1]) + np.hypot(X - pb[0], Y - pb[1])
    out = []
    for i in np.argsort(sc, kind="stable"):
        q = (float(X[i]), float(Y[i]))
        if all(math.hypot(q[0] - o[0], q[1] - o[1]) >= 0.4 for o in out):
            out.append(q)
            if len(out) >= n:
                break
    return out


def move_vias(T, TR, g, layers, vias, conns, paths, owner, F, log, reach=2.0, step=0.05, nsite=12, max_moves=8):
    """re-site the vias that unrouted legs end on (the coarse plan's via can sit in a pocket the true-rule corridors
    close): candidate legal centres within `reach` of it (exact slack against everything but the via itself), priced
    as the sum over every leg ending on the via of its A* cost to the site in the live sketch (legs ripped); the via
    moves to the cheapest site when every leg reaches it.  Returns the number of vias moved."""
    import viasites
    unr = [p.pid for p in paths if p.pid not in TR.route]
    byvia = collections.defaultdict(list)
    for p in paths:
        for side, t in ((0, p.t0), (1, p.t1)):
            if t[0] == "via":
                byvia[t[1]].append((p.pid, side))
    targets = []
    avoid = collections.defaultdict(list)
    for pid in unr:
        for t in (paths[pid].t0, paths[pid].t1):
            if t[0] == "via" and t[1] not in targets:
                targets.append(t[1])
    # foreign vias crowding an unrouted leg's pad (a fan-out via parked in front of the next pin): move them too,
    # to a site that leaves a track's passage (BLOCK_GAP) to that pad
    for pid in unr:
        for t in (paths[pid].t0, paths[pid].t1):
            if t[0] != "pad":
                continue
            poly = g.pads[t[1]]["poly"]
            for j, v in enumerate(vias):
                if v["net"] == paths[pid].net:
                    continue
                gap = poly.distance(Point(v["x"], v["y"])) - v["d"] / 2
                if gap < BLOCK_GAP:
                    avoid[j].append(poly)
                    if j not in targets:
                        targets.append(j)
    moved = 0
    for j in targets[:max_moves]:
        v = vias[j]
        legs = byvia[j]
        x0, y0 = float(v["x"]), float(v["y"])
        # obstacles without this via
        keep = [it for it in F.extra if not (it[2] == v["net"] and it[0].centroid.distance(Point(x0, y0)) < 1e-6)]
        n = int(round(reach / step))
        gx, gy = np.meshgrid(np.arange(-n, n + 1) * step, np.arange(-n, n + 1) * step)
        X, Y = x0 + gx.ravel(), y0 + gy.ravel()
        r = np.hypot(gx.ravel(), gy.ravel())
        m = (r <= reach) & (r > 1e-9)
        X, Y, r = X[m], Y[m], r[m]
        saved = F.extra
        F.extra = keep
        try:
            s = F.slack(X, Y, F.probe_via(float(v["d"]), float(v.get("drill", 0.3))), net=v["net"])
        finally:
            F.extra = saved
        ok = np.nonzero(s >= 1e-3)[0]
        ok = ok[np.argsort(r[ok], kind="stable")]
        sites = []
        for i in ok:
            q = (float(X[i]), float(Y[i]))
            if any(pg.distance(Point(q)) - float(v["d"]) / 2 < BLOCK_GAP for pg in avoid.get(j, ())):
                continue
            if all(math.hypot(q[0] - o[0], q[1] - o[1]) >= 0.25 for o in sites):
                sites.append(q)
                if len(sites) >= nsite:
                    break
        if not sites:
            log("  via move %s #%d: no legal site within %.1f mm" % (v["net"], j, reach))
            continue
        ripped = []
        for pid, side in legs:
            st = TR.route.get(pid)
            if st is not None:
                TR.ripup(paths[pid])
                ripped.append((pid, st))
        best = None
        for q in sites:
            tot = 0.0
            for pid, side in legs:
                p = paths[pid]
                other = p.t1 if side == 0 else p.t0
                fo = _feat(T, g, vias, other, p.layer)
                if fo is None:
                    tot = math.inf
                    break
                tot += _cost(TR, p.net, p.layer, p.w, [fo], goal=q)
                if tot == math.inf:
                    break
            if tot < math.inf and (best is None or tot < best[0]):
                best = (tot, q)
        for pid, st in ripped:
            TR.insert(paths[pid], st)
        if best is None:
            log("  via move %s #%d: %d legal sites, none reached by all %d legs" % (v["net"], j, len(sites), len(legs)))
            continue
        q = best[1]
        F.extra = keep
        F.add_via(q[0], q[1], float(v["d"]), float(v.get("drill", 0.3)), v["net"])
        v["x"], v["y"] = round(q[0], 4), round(q[1], 4)
        moved += 1
        log("  via move %s #%d (%.3f, %.3f) -> (%.3f, %.3f), %d legs, cost %.2f" % (v["net"], j, x0, y0, q[0], q[1],
                                                                                 len(legs), best[0]))
    return moved


def replan(T, TR, g, layers, vias, conns, paths, owner, F, via_size, log, max_moves=12):
    """move connections off the over-capacity links / out of the unrouted set by a layer change: the leg on the
    other layer (both terminals there), or split by one via (a terminal on each layer), or a two-via detour (the middle
    on the other layer).  Each alternative is priced in the live sketch (the leg itself ripped up): A* cost from each
    terminal to the via site + VIA_COST per via (+ Euclidean middle leg); a move is taken when it is cheaper than the
    leg's own route now.  At most one move per over-capacity link.  Returns the number of moves (vias / conns edited
    in place)."""
    ov = TR.over()
    unr = [p.pid for p in paths if p.pid not in TR.route]
    cand = []                                  # (pid, link key or None)
    seen = set()
    for pid in unr:
        cand.append((pid, ("unrouted", pid)))
        seen.add(pid)
    for L, lid, ex, nets in sorted(ov, key=lambda x: -x[2]):
        ln = TR.G[L].links[lid]
        for key in list(ln.through):
            if key[0] not in seen and key[0] >= 0:
                cand.append((key[0], (L, lid)))
                seen.add(key[0])
    d, drill = via_size
    best = []
    for pid, lk in cand:
        p = paths[pid]
        ci, k = owner[pid]
        c = conns[ci]
        if c.moves >= 2:
            continue
        L, ta, tb = c.legs[k]
        steps = TR.route.get(pid)
        if steps is not None:
            TR.ripup(p)
        cur = TR.last_cost if TR.search(p) is not None else math.inf
        opts = []
        la, lb = term_layers(g, layers, ta), term_layers(g, layers, tb)
        for L2 in sorted((la & lb) - {L}):
            fa, fb = _feat(T, g, vias, ta, L2), _feat(T, g, vias, tb, L2)
            if fa is None or fb is None:
                continue
            cc = _cost(TR, p.net, L2, p.w, [fa], dst=[fb])
            if cc < math.inf:
                opts.append((cc, [(L2, ta, tb)], []))
        sites = None
        for L1 in sorted(la):
            for L2 in sorted(lb):
                if L1 == L2:
                    continue
                fa, fb = _feat(T, g, vias, ta, L1), _feat(T, g, vias, tb, L2)
                if fa is None or fb is None:
                    continue
                sites = sites if sites is not None else _sites(F, g, vias, p.net, ta, tb, d, drill)
                for q in sites:
                    ca = _cost(TR, p.net, L1, p.w, [fa], goal=q)
                    if ca == math.inf:
                        continue
                    cb = _cost(TR, p.net, L2, p.w, [fb], goal=q)
                    if cb < math.inf:
                        opts.append((ca + cb + VIA_COST, [(L1, ta, ("new", 0)), (L2, ("new", 0), tb)], [q]))
        if not opts and L in la and L in lb:
            # two-via detour: off the layer near ta, back near tb (the middle leg on another layer)
            fa, fb = _feat(T, g, vias, ta, L), _feat(T, g, vias, tb, L)
            sites = sites if sites is not None else _sites(F, g, vias, p.net, ta, tb, d, drill)
            if fa is not None and fb is not None and len(sites) >= 2:
                pa = rubber._tpoint(g, dict(vias=vias), ta, None)
                pb = rubber._tpoint(g, dict(vias=vias), tb, None)
                sa = sorted(sites, key=lambda q: math.hypot(q[0] - pa[0], q[1] - pa[1]))[:3]
                sb = sorted(sites, key=lambda q: math.hypot(q[0] - pb[0], q[1] - pb[1]))[:3]
                for L2 in sorted(set(layers) - {L}):
                    for qa in sa:
                        ca = _cost(TR, p.net, L, p.w, [fa], goal=qa)
                        for qb in sb:
                            if math.hypot(qa[0] - qb[0], qa[1] - qb[1]) < 0.7:
                                continue
                            cb = _cost(TR, p.net, L, p.w, [fb], goal=qb)
                            c3 = ca + cb + math.hypot(qa[0] - qb[0], qa[1] - qb[1]) + 2 * VIA_COST
                            if c3 < math.inf:
                                opts.append((c3, [(L, ta, ("new", 0)), (L2, ("new", 0), ("new", 1)),
                                                  (L, ("new", 1), tb)], [qa, qb]))
        if steps is not None:
            TR.insert(p, steps)
        if not opts:
            continue
        opts.sort(key=lambda o: o[0])
        # PathFinder share: with the leg ripped its own route looks free (the link is over only with it), so a path
        # on an over-capacity link is moved by the smallest extra cost (delta may be > 0), one per link; an unrouted
        # leg by any finite plan
        delta = opts[0][0] - cur if cur < math.inf else -1e9
        if delta < MAX_DETOUR:
            best.append((-delta, pid, lk, opts[0]))
    best.sort(key=lambda x: -x[0])
    done_links, moved, nm = set(), set(), 0
    for gain, pid, lk, (cc, legs, qs) in best:
        if lk in done_links or nm >= max_moves:
            continue
        ci, k = owner[pid]
        if ci in moved:
            continue
        c = conns[ci]
        # a via site still legal against the vias placed in this round
        okq = []
        for q in qs:
            if F.slack([q[0]], [q[1]], F.probe_via(d, drill), net=c.net)[0] < 1e-3:
                break
            okq.append(q)
        if len(okq) != len(qs):
            continue
        newt = []
        for q in qs:
            vias.append(dict(net=c.net, x=round(q[0], 4), y=round(q[1], 4), d=d, drill=drill, planned=True))
            F.add_via(q[0], q[1], d, drill, c.net)
            newt.append(("via", len(vias) - 1))
        fix = lambda t: newt[t[1]] if t[0] == "new" else t
        c.legs[k:k + 1] = [(L_, fix(a_), fix(b_)) for L_, a_, b_ in legs]
        c.moves += 1
        moved.add(ci)
        done_links.add(lk)
        nm += 1
        log("  replan %s %s -> %s (gain %.2f, %d vias)" % (c.net, (paths[pid].layer, paths[pid].t0, paths[pid].t1),
                                                          [x[0] for x in legs], gain, len(qs)))
    return nm


def negotiate_inc(TR, rounds=60, pres0=0.5, pres_mult=1.3, hist_fac=0.5, stall=12, log=None, t0=None,
                  budget=None, score_fn=None):
    """incremental PathFinder on the TopoRouter sketch (I095): round 0 routes every path (TR.negotiate's round 0);
    later rounds rip up and re-route only the paths on over-capacity links (and the unrouted ones), so the rest of
    the planar sketch keeps its topology.  Blocked paths use TR's crossing mode (rip the crossed paths, requeue).
    History grows on over-capacity links each round, the present factor by pres_mult.  Keep-best by (unrouted,
    over links, excess); score_fn(TR) -> comparable replaces that key (I099: open legs after shedding).  Returns the
    per-round stats."""
    import collections as _c
    log = log or (lambda s: None)
    t0 = t0 or time.time()
    stats = TR.negotiate(rounds=1, pres0=pres0, pres_mult=1.0, hist_fac=hist_fac, t0=t0)
    TR.pres = pres0
    paths = TR.paths
    best = None
    quiet = 0
    for rnd in range(1, rounds):
        ov = TR.over()
        unr = [p.pid for p in paths if p.pid not in TR.route and None not in TR.term[p.pid]]
        exc = sum(x[2] for x in ov)
        score = (len(unr), len(ov), round(exc, 4)) if score_fn is None else score_fn(TR)
        if best is None or score < best[0]:
            best = (score, TR.snapshot(), rnd)
            quiet = 0
        else:
            quiet += 1
        if (not ov and not unr) or quiet >= stall or (budget and time.time() - t0 > budget):
            break
        for L, lid, ex, nets in ov:
            pitch = max(TR.T.R.width(n) for n in nets) + TR.T.R.CLR
            TR.hist[(L, lid)] = TR.hist.get((L, lid), 0.0) + hist_fac * max(ex / pitch, 0.25)
        TR.pres *= pres_mult
        TR._req_cache.clear()
        overset = {(L, lid) for L, lid, _, _ in ov}
        sel = set(unr)
        for L, lid, _, _ in ov:
            ln = TR.G[L].links[lid]
            for key in list(ln.through):
                sel.add(key[0])
        queue = _c.deque(sorted(sel))
        budget_rip = 3 * len(queue) + 20
        ripped = 0
        fails = 0
        while queue:
            i = queue.popleft()
            p = paths[i]
            if None in TR.term[p.pid]:
                continue
            TR.ripup(p)
            st = TR.search(p)
            if st is not None and TR._uses(p, st, overset):
                c0 = TR.last_cost
                r = TR.search(p, xpen=TR.xpen)
                if r is not None and r[1] and TR.last_cost < c0 - 1e-6 and ripped < budget_rip:
                    for q in sorted({k[0] for k in r[1]} - {p.pid}):
                        TR.ripup(paths[q])
                        queue.append(q)
                        ripped += 1
                    st = TR.search(p)
            tries = 0
            while st is None and ripped < budget_rip and tries < 4:
                tries += 1
                r = TR.search(p, xpen=TR.xpen)
                if r is None:
                    break
                for q in sorted({k[0] for k in r[1]} - {p.pid}):
                    TR.ripup(paths[q])
                    queue.append(q)
                    ripped += 1
                st = TR.search(p)
            if st is None:
                fails += 1
                continue
            TR.insert(p, st)
        ov2 = TR.over()
        stats.append(dict(round=rnd, rerouted=len(sel), ripped=ripped, over=len(ov2),
                          excess=round(sum(x[2] for x in ov2), 4), fails=fails, pres=round(TR.pres, 3)))
        log("inc round %d: %d re-routed (+%d ripped), %d over-capacity links (excess %.3f), %d unrouted, pres %.2f, "
            "%.0fs" % (rnd, len(sel), ripped, len(ov2), stats[-1]["excess"],
                       sum(1 for p in paths if p.pid not in TR.route), TR.pres, time.time() - t0))
    ov = TR.over()
    unr = [p.pid for p in paths if p.pid not in TR.route and None not in TR.term[p.pid]]
    score = (len(unr), len(ov), round(sum(x[2] for x in ov), 4)) if score_fn is None else score_fn(TR)
    if best is not None and best[0] < score:
        TR.restore(best[1])
        log("inc: keep round %d %s" % (best[2], best[0]))
    return stats


def coarse_path(g, coarse, vias, p):
    """fallback copper for an unrouted leg: the shortest chain of the coarse copper of its (net, layer) between its two
    terminals (a terminal = its pad, or its via at the current or the coarse position), plus a joining segment where
    the via was moved.  None when the coarse copper has no such chain (e.g. a via planned here)."""
    import heapq as _hq
    segs = [sg for sg in coarse["segments"] if sg["net"] == p.net and sg["layer"] == p.layer]
    if not segs:
        return None

    def shape(t):
        if t[0] == "pad":
            return g.pads[t[1]]["poly"].buffer(1e-3), None
        v = vias[t[1]]
        sh = Point(v["x"], v["y"]).buffer(v["d"] / 2 + 1e-3)
        if t[1] < len(coarse["vias"]):
            c = coarse["vias"][t[1]]
            sh = sh.union(Point(c["x"], c["y"]).buffer(c["d"] / 2 + 1e-3))
        return sh, (v["x"], v["y"])
    A, ca = shape(p.t0)
    B, cb = shape(p.t1)
    adj = collections.defaultdict(list)
    for k, sg in enumerate(segs):
        a_, b_ = rubber._key(sg["a"]), rubber._key(sg["b"])
        ln = math.hypot(sg["b"][0] - sg["a"][0], sg["b"][1] - sg["a"][1])
        adj[a_].append((b_, k, ln))
        adj[b_].append((a_, k, ln))
    src = [n for n in adj if A.contains(Point(n))]
    dst = {n for n in adj if B.contains(Point(n))}
    if not src or not dst:
        return None
    dist = {n: 0.0 for n in src}
    prev = {}
    hq = [(0.0, n) for n in sorted(src)]
    end = None
    while hq:
        d, n = _hq.heappop(hq)
        if d > dist.get(n, math.inf):
            continue
        if n in dst:
            end = n
            break
        for m, k, ln in adj[n]:
            if d + ln < dist.get(m, math.inf):
                dist[m] = d + ln
                prev[m] = (n, k)
                _hq.heappush(hq, (d + ln, m))
    if end is None:
        return None
    out = []
    n = end
    while n in prev:
        n, k = prev[n]
        out.append(dict(segs[k]))
    w = max(sg["w"] for sg in out) if out else p.w
    for c, t in ((ca, p.t0), (cb, p.t1)):
        if c is None:
            continue
        # the via moved: join the chain end inside its coarse disk to the via centre
        for n in (end, n):
            if Point(n).distance(Point(c)) < 1.0 and (n == end) == (t == p.t1):
                if math.hypot(n[0] - c[0], n[1] - c[1]) > 1e-4:
                    out.append(dict(net=p.net, layer=p.layer, w=w, a=list(n), b=list(c)))
    return out


def clean_crossings(TR, paths, log, maxit=50):
    """rip one path of each crossing chord pair and re-route it in the (planar) sketch; a path that cannot be re-routed
    stays unrouted.  Returns (re-routed, left unrouted)."""
    rer, lost = 0, 0
    for _ in range(maxit):
        det = []
        if not TR.check_planar(det):
            break
        pid = max(det[0][2][2][0], det[0][3][2][0])
        p = paths[pid]
        TR.ripup(p)
        st = TR.search(p)
        if st is not None:
            TR.insert(p, st)
            if TR.check_planar() < len(det):
                rer += 1
                continue
            TR.ripup(p)
        lost += 1
        log("  crossing: %s %s %s -> %s left unrouted" % (p.net, p.layer, p.t0, p.t1))
    return rer, lost


def shed_over(TR, paths, log, maxit=200):
    """make the sketch capacity-feasible by shedding: on the worst over-capacity link rip one through path and re-route
    it at a prohibitive present factor; if its new route still enters an over-capacity link it stays unrouted (the
    flow's unrouted stage gets it).  Returns (re-routed, left unrouted)."""
    rer, lost = 0, 0
    pres = TR.pres
    TR.pres = 1e6
    TR._req_cache.clear()
    for _ in range(maxit):
        ov = TR.over()
        if not ov:
            break
        L, lid, ex, nets = max(ov, key=lambda x: x[2])
        ln = TR.G[L].links[lid]
        keys = [k for k in ln.through]
        if not keys:
            break
        # the widest-detour candidate: the path with the most crossings ripped first (long paths have alternatives)
        pid = max(keys, key=lambda k: (len(TR.route.get(k[0], ())), k[0]))[0]
        p = paths[pid]
        TR.ripup(p)
        st = TR.search(p)
        overset = {(x[0], x[1]) for x in TR.over()}
        if st is not None and not TR._uses(p, st, overset) and TR.last_cost < 1e5:
            TR.insert(p, st)
            rer += 1
            continue
        lost += 1
        log("  over-capacity: %s %s %s -> %s left unrouted" % (p.net, p.layer, p.t0, p.t1))
    TR.pres = pres
    TR._req_cache.clear()
    return rer, lost


def repair_unrouted(TR, paths, log, passes=3, depth=2):
    """local search on a feasible sketch (no over-capacity link, no crossing): for each unrouted path, route it in
    crossing mode, rip the paths it crosses, insert it, and re-route the ripped ones (recursively up to `depth`
    levels, the same way) at a prohibitive present factor.  Kept only when every ripped path is back, the sketch has
    no over-capacity link and no crossing; else the snapshot is restored.  Returns the number of paths routed."""
    pres = TR.pres
    TR.pres = 1e6
    TR._req_cache.clear()
    done = 0

    def place(p, lvl, banned):
        st = TR.search(p)
        if st is not None and TR.last_cost < 1e5:
            TR.insert(p, st)
            return True
        if lvl >= depth:
            return False
        r = TR.search(p, xpen=TR.xpen)
        if r is None or TR.last_cost >= 1e5:
            return False
        steps, xk = r
        qs = sorted({k[0] for k in xk} - {p.pid})
        if not qs or any(q in banned for q in qs):
            return False
        for q in qs:
            TR.ripup(paths[q])
        st = TR.search(p)
        if st is None:
            return False
        TR.insert(p, st)
        for q in qs:
            if not place(paths[q], lvl + 1, banned | {p.pid} | set(qs)):
                return False
        return True

    for _ in range(passes):
        unr = [p for p in paths if p.pid not in TR.route and None not in TR.term[p.pid]]
        if not unr:
            break
        gained = 0
        for p in unr:
            snap = TR.snapshot()
            ok = place(p, 0, frozenset())
            if ok and not TR.over() and not TR.check_planar():
                gained += 1
                log("  repair: %s %s %s -> %s routed" % (p.net, p.layer, p.t0, p.t1))
            else:
                TR.restore(snap)
        done += gained
        if not gained:
            break
    TR.pres = pres
    TR._req_cache.clear()
    return done


def open_after_shed(TR, paths, depth=2):
    """I099: the number of legs left open once the sketch is made feasible (clean_crossings, shed_over,
    repair_unrouted), with the sketch restored afterwards; returns (open legs, over-capacity excess)"""
    snap = TR.snapshot()
    pres = TR.pres
    q = lambda s: None
    ex = round(sum(x[2] for x in TR.over()), 4)
    clean_crossings(TR, paths, q)
    shed_over(TR, paths, q)
    if depth > 0:
        repair_unrouted(TR, paths, q, depth=depth)
    n = sum(1 for p in paths if p.pid not in TR.route and None not in TR.term[p.pid])
    TR.restore(snap)
    TR.pres = pres
    TR._req_cache.clear()
    return (n, ex)


def pad_partition(g, route, layers):
    """{net: frozenset of frozensets of pad indices}: which pads the copper joins (pads only via copper; pours not
    modelled), the connectivity measure"""
    items = []
    for s in route["segments"]:
        a, b = tuple(s["a"]), tuple(s["b"])
        items.append((LineString([a, b]) if a != b else Point(a), s["w"] / 2, {s["layer"]}, s["net"], None))
    for v in route["vias"]:
        items.append((Point(v["x"], v["y"]), v["d"] / 2, set(layers), v["net"], None))
    for i, p in enumerate(g.pads):
        if p["net"] and p["kind"] != "npth":
            items.append((p["poly"], 0.0, {g.layers[l] for l in p["layers"]}, p["net"], i))
    par = list(range(len(items)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    tree = shapely.STRtree([it[0] for it in items])
    ii, jj = tree.query([it[0] for it in items], predicate="dwithin", distance=1.5)
    for i, j in zip(ii, jj):
        if i >= j:
            continue
        A, B = items[i], items[j]
        if A[3] != B[3] or not (A[2] & B[2]):
            continue
        if A[0].distance(B[0]) <= A[1] + B[1] + 1e-4:
            par[f(i)] = f(j)
    grp = collections.defaultdict(lambda: collections.defaultdict(set))
    for k, it in enumerate(items):
        if it[4] is not None:
            grp[it[3]][f(k)].add(it[4])
    return {n: frozenset(frozenset(s) for s in d.values()) for n, d in grp.items()}


def spots(viol, r=0.1):
    """distinct places (same net pair and layer within r mm), as I003"""
    out = []
    for v in viol:
        k = (frozenset((v[0], v[1])), v[2])
        if not any(k == o[0] and math.hypot(v[3] - o[1], v[4] - o[2]) <= r for o in out):
            out.append((k, v[3], v[4]))
    return len(out)


# ----------------------------------------------------------------------------------------------------- driver
def main():
    import argparse
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, HERE)
    import paths as PATHS
    ap = argparse.ArgumentParser()
    ap.add_argument("board")
    ap.add_argument("--run", required=True,
                    help="flow run dir: setup_used.json and the coarse copper (read only)")
    ap.add_argument("--coarse", default="route_relaxed.json", help="coarse copper file in --run (via plan source)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", default="mst", choices=["mst", "nodes"])
    ap.add_argument("--no-snap", action="store_true")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--stall", type=int, default=8)
    ap.add_argument("--neg", default="full", choices=["full", "inc"], help="toporoute negotiation: full rip-up "
                    "rounds (TopoRouter.negotiate) or incremental (negotiate_inc)")
    ap.add_argument("--pres0", type=float, default=0.5)
    ap.add_argument("--pres-mult", type=float, default=1.6)
    ap.add_argument("--hist", type=float, default=0.5)
    ap.add_argument("--rr-rounds", type=int, default=12)
    ap.add_argument("--polish", type=int, default=12)
    ap.add_argument("--polish-greedy", type=int, default=80)
    ap.add_argument("--compact-budget", type=float, default=1800.0)
    ap.add_argument("--replan", type=int, default=0, help="layer re-planning iterations (mode mst)")
    ap.add_argument("--repair-depth", type=int, default=2, help="repair_unrouted rip depth (0: off)")
    ap.add_argument("--via-moves", type=int, default=8, help="vias re-sited per iteration (move_vias; 0: off)")
    ap.add_argument("--viaplan", default="none", choices=["none", "cluster", "sites"],
                    help="re-planning move (with --replan N): I095 layer / via moves, or I099 joint cluster via re-plan "
                         "(pnr/viaplan.py: exact sites x topological cost, MILP, tabu feedback, from the best plan), or I099 "
                         "sites: the cluster's vias movable over candidate sites that are nodes of the negotiation "
                         "(pnr/viaplan_sites.py)")
    ap.add_argument("--site-rounds", type=int, default=30, help="--viaplan sites: negotiation rounds")
    ap.add_argument("--site-cluster", type=int, default=16, help="--viaplan sites: max movable vias")
    ap.add_argument("--site-pres-max", type=float, default=0.0, help="--viaplan sites: present factor cap (0: none)")
    ap.add_argument("--score", default="count", choices=["count", "open"],
                    help="keep-best key of the negotiation rounds and plan iterations: unrouted / over-capacity counts "
                         "(I095), or the legs open after shedding (I099)")
    ap.add_argument("--window-repair", type=int, default=0, help="I099: tries of local re-negotiation around the legs "
                    "open after shedding (viaplan.window_repair; 0: off)")
    ap.add_argument("--snap-room", type=float, default=0.0, help="escape-aware via snapping room (mm)")
    ap.add_argument("--fallback", default="none", choices=["none", "coarse"],
                    help="unrouted legs: open, or the coarse copper's chain between their terminals")
    ap.add_argument("--straight", action="store_true", help="unrouted paths as straight segments (default: open)")
    ap.add_argument("--drop-dangling", type=int, default=1, help="leave out planned vias with no routed path")
    ap.add_argument("--max-moves",type=int, default=12, help="re-planning moves per iteration")
    ap.add_argument("--from-stage", default="plan", choices=["plan", "compact", "kicad"])
    ap.add_argument("--neg-only", action="store_true", help="stop after the negotiation (feasibility of a via plan)")
    ap.add_argument("--kicad", action="store_true",help="KiCad DRC of the final copper (direct, no flow post-stages)")
    a = ap.parse_args()
    a.out = a.out or PATHS.runs("topoflow", a.board)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    logf = open(os.path.join(a.out, "log.txt"), "a", buffering=1)

    def log(s):
        line = "[%6.0fs] %s" % (time.time() - t0, s)
        print(line, flush=True)
        logf.write(line + "\n")
    import wb, relaxed, geomcheck, router as RT
    bd = wb.load_board(a.board)
    su0 = json.load(open(os.path.join(a.run, "setup_used.json")))
    su = wb.judge_setup(su0)
    sut = relaxed.true_setup(su0)
    sut.update(dict(true_rules=True, fp_exit_base_clr=True))
    sut.pop("realise", None)
    Rt = RT.Router(bd, su, log=lambda s: None, seed=0)
    g = Rt.g
    layers = [L for L in [l["name"] for l in bd["layers"]] if L in g.layers]
    res_fn = os.path.join(a.out, "result.json")
    res = json.load(open(res_fn)) if os.path.exists(res_fn) and a.from_stage != "plan" else {}
    res.update(board=a.board, run=a.run, coarse=a.coarse, mode=a.mode)

    def save():
        json.dump(res, open(res_fn, "w"), indent=1)

    def judge(rt, tag):
        t = time.time()
        v = geomcheck.check(Rt, rt)
        res[tag] = dict(items=len(v), spots=spots(v), segments=len(rt["segments"]), vias=len(rt["vias"]),
                        length=round(sum(math.hypot(s["b"][0] - s["a"][0], s["b"][1] - s["a"][1])
                                         for s in rt["segments"]), 1))
        log("judge %s: %d exact items (%d spots), %d segments, %d vias, %.1f mm (%.0fs)"
            % (tag, len(v), res[tag]["spots"], len(rt["segments"]), len(rt["vias"]), res[tag]["length"], time.time() - t))
        save()
        return v

    coarse = json.load(open(os.path.join(a.run, a.coarse)))
    cin = pad_partition(g, coarse, layers)
    rules = topo.Rules(bd, sut)

    def conn(rt, tag):
        c = pad_partition(g, rt, layers)
        broken = sorted(n for n in cin if cin[n] != c.get(n))
        # a net is "worse" when some pad pair the coarse copper joined is no longer joined
        worse = []
        for n in cin:
            m = {p: k for k, s in enumerate(c.get(n, ())) for p in s}
            for s in cin[n]:
                if len({m.get(p, ("x", p)) for p in s}) > 1:
                    worse.append(n)
                    break
        res[tag]["partition_changed"] = len(broken)
        res[tag]["nets_disconnected"] = sorted(worse)
        log("connectivity %s: %d nets with a changed pad partition, %d with pads the coarse copper joined now apart %s"
            % (tag, len(broken), len(worse), worse[:10]))
        save()

    if a.from_stage == "plan":
        judge(coarse, "coarse")
        conn(coarse, "coarse")
        # ---------------------------------------------------------------- 1. via plan
        t = time.time()
        vcache = os.path.join(a.out, "vias_snapped%s.json" % ("_room%g" % a.snap_room if a.snap_room else ""))
        if a.no_snap:
            vias, vst = [dict(v) for v in coarse["vias"]], dict(snapped=False)
        elif os.path.exists(vcache):
            vias, vst = json.load(open(vcache))
            vst["cached"] = True
        else:
            vias, vst = snap_vias(bd, su, coarse["vias"], log, room=a.snap_room)
            json.dump([vias, vst], open(vcache, "w"))
        log("via plan: %s (%.0fs)" % (vst, time.time() - t))
        res["via_plan"] = vst
        cr = dict(segments=coarse["segments"], vias=vias)
        if a.mode == "mst":
            # islands from the coarse copper as drawn (its own via positions; indices = the snapped vias)
            isl = islands(g, coarse, layers)
            paths = mst_paths(g, isl, vias)
            fixed = dict(segments=[], vias=[dict(net=v["net"], x=v["x"], y=v["y"], d=v["d"]) for v in vias])
            log("plan: %d islands -> %d MST paths, %d vias" % (len(isl), len(paths), len(vias)))
        else:
            # the coarse copper's junctions stay fixed terminals; via-attached ends follow the snapped vias
            paths, fixed = rubber.decompose(bd, rules, cr, layers)
            log("plan: %d paths between pads / vias / coarse junctions, %d fixed nodes" % (len(paths),
                                                                                          len(fixed["segments"])))
        res["plan"] = dict(paths=len(paths), secs=round(time.time() - t))
        # ---------------------------------------------------------------- 2. negotiation (+ layer re-planning)
        t = time.time()
        if a.mode == "mst":
            conns = conns_from_paths(paths)
            import viasites
            Fv = viasites.Fixed(bd, su)
            for v in vias:
                Fv.add_via(v["x"], v["y"], v["d"], v.get("drill", 0.3), v["net"])
            via_size = tuple(su.get("via", [0.6, 0.3]))
        iters = []
        bestit = None
        vpstate = {}
        for it in range(a.replan + 1 if a.mode == "mst" else 1):
            tb = time.time()
            if a.mode == "mst":
                T, TR, paths, owner = build(bd, rules, g, layers, vias, conns, log, stall=a.stall)
            else:
                T = topo.Topo(bd, rules, layers=layers, fixed=fixed, log=lambda s: None)
                TR = toporoute.TopoRouter(T, paths, toporoute.terminal_features(T, paths, g))
                TR.exit_pen, TR.deep_exits, TR.free_exits, TR.rungs, TR.rung_max = 20.0, True, True, True, 0.65
                TR.stall = a.stall
            tn = time.time()
            if a.neg == "inc":
                sf = (lambda R_, P_=paths: open_after_shed(R_, P_, a.repair_depth)) if a.score == "open" else None
                st = negotiate_inc(TR, rounds=a.rounds, pres0=a.pres0, pres_mult=a.pres_mult, hist_fac=a.hist,
                                   stall=a.stall, log=log, t0=t0, score_fn=sf)
            else:
                st = TR.negotiate(rounds=a.rounds, pres0=a.pres0, pres_mult=a.pres_mult, hist_fac=a.hist, t0=t0)
            ov = TR.over()
            unr = [p.pid for p in paths if p.pid not in TR.route]
            rec = dict(it=it, paths=len(paths), vias=len(vias), rounds=len(st), over_links=len(ov),
                       over_excess=round(sum(x[2] for x in ov), 4), unrouted=len(unr), crossings=TR.check_planar(),
                       build_secs=round(tn - tb), route_secs=round(time.time() - tn))
            iters.append(rec)
            log("iteration %d: %d paths, %d vias: %d over-capacity links (excess %.3f mm), %d unrouted, %d crossings "
                "(build %ds, negotiation %ds)" % (it, len(paths), len(vias), len(ov), rec["over_excess"], len(unr),
                                                  rec["crossings"], rec["build_secs"], rec["route_secs"]))
            # opens after shedding ~ unrouted + one per over-capacity link + one per crossing pair
            score = (len(unr) + len(ov) + rec["crossings"], rec["over_excess"])
            if a.score == "open":
                score = open_after_shed(TR, paths, a.repair_depth)
                rec["open_after_shed"] = score[0]
                log("iteration %d: %d legs open after shedding" % (it, score[0]))
            if bestit is None or score < bestit[0]:
                bestit = (score, it, T, TR, paths, [dict(v) for v in vias])
            res["iterations"] = iters
            save()
            if not ov and not unr and not rec["crossings"]:
                break
            if a.mode != "mst" or it == a.replan:
                break
            if a.viaplan == "sites":
                import viaplan
                import viaplan_sites
                # from the best plan so far: its failing cluster's vias become movable over candidate sites
                vias[:] = [dict(v) for v in bestit[5]]
                bT, bTR, bP = bestit[2], bestit[3], bestit[4]
                viaplan.MAX_CLUSTER = a.site_cluster
                viaplan_sites.PRES_MAX = a.site_pres_max or None
                C = viaplan.cluster(bTR, g, vias, bP, viaplan.failing(bTR, bP), log)
                tried = vpstate.setdefault("tried", set())
                key = tuple(sorted((j, vias[j]["x"], vias[j]["y"]) for j in C))
                if not C or key in tried:
                    log("viaplan sites: nothing new to move")
                    break
                tried.add(key)
                del T, TR
                viaplan.reset_obstacles(Fv, vias)
                sT, sTR, sP, SP = viaplan_sites.build_sites(bd, rules, g, layers, vias, bP, C, Fv, log)
                viaplan_sites.negotiate_sites(SP, rounds=a.site_rounds, pres0=a.pres0, pres_mult=a.pres_mult,
                                              hist_fac=a.hist, stall=10, log=log,
                                              score_fn=lambda R_: open_after_shed(R_, sP, a.repair_depth))
                nv = viaplan_sites.plan_vias(SP, vias)
                nm = sum(1 for j in C if (nv[j]["x"], nv[j]["y"]) != (vias[j]["x"], vias[j]["y"]))
                log("viaplan sites: %d of %d movable vias moved" % (nm, len(C)))
                vias[:] = nv
                viaplan.reset_obstacles(Fv, vias)
                del sT, sTR, sP, SP
            elif a.viaplan == "cluster":
                import viaplan
                if it > 0:
                    viaplan.feedback(TR, g, vias, paths, log, vpstate)
                # re-plan from the best plan so far (its sketch prices the sites)
                vias[:] = [dict(v) for v in bestit[5]]
                viaplan.reset_obstacles(Fv, vias)
                nm = viaplan.replan(bestit[2], bestit[3], g, layers, vias, bestit[4], Fv, log, vpstate,
                                    bd=bd, rules=rules)
                del T, TR
            else:
                nm = replan(T, TR, g, layers, vias, conns, paths, owner, Fv, via_size, log, max_moves=a.max_moves)                     if a.max_moves > 0 else 0
                if a.via_moves:
                    nm += move_vias(T, TR, g, layers, vias, conns, paths, owner, Fv, log, max_moves=a.via_moves)
            if not nm:
                log("replan: no improving move")
                break
        _, bi, T, TR, paths, vias = bestit
        ov = TR.over()
        unr = [p.pid for p in paths if p.pid not in TR.route]
        res["negotiation"] = dict(best_iteration=bi, over_links=len(ov), over_excess=round(sum(x[2] for x in ov), 4),
                                  unrouted=len(unr), crossings=TR.check_planar(), secs=round(time.time() - t),
                                  vias=len(vias), paths=len(paths))
        log("negotiation (best iteration %d): %d over-capacity links, %d unrouted, %d crossings (%.0fs)"
            % (bi, len(ov), len(unr), res["negotiation"]["crossings"], time.time() - t))
        for L, lid, ex, nets in ov[:30]:
            ln = TR.G[L].links[lid]
            log("  over: %s %s / %s d0 %.4f excess %.4f nets %s" % (L, T.describe(ln.fa), T.describe(ln.fb), ln.d0,
                                                                     ex, nets))
        if unr:
            # diagnosis: can each unrouted path be routed alone (empty sketch)?
            snap = TR.snapshot()
            for p in paths:
                if p.pid in TR.route:
                    TR.ripup(p)
            for pid in unr[:30]:
                p = paths[pid]
                alone = TR.search(p) is not None
                f0, f1 = TR.term[pid]
                log("  unrouted: %s %s %s -> %s (%s / %s): alone %s" % (
                    p.net, p.layer, p.t0, p.t1, [T.describe(f) for f in f0 or ()], [T.describe(f) for f in f1 or ()],
                    "routable" if alone else "NOT routable"))
            TR.restore(snap)
        # feasible subset for the realiser: no crossings, no over-capacity link (the shed paths stay open)
        t = time.time()
        cx = clean_crossings(TR, paths, log)
        so = shed_over(TR, paths, log)
        rp = repair_unrouted(TR, paths, log, depth=a.repair_depth) if a.repair_depth > 0 else 0
        if a.window_repair > 0:
            import viaplan
            wr = viaplan.window_repair(TR, paths, g, vias, log, tries=a.window_repair, depth=a.repair_depth)
            res["window_repair_open"] = wr
        unr = [p.pid for p in paths if p.pid not in TR.route]
        res["shed"] = dict(crossing_rerouted=cx[0], crossing_open=cx[1], over_rerouted=so[0], over_open=so[1], repaired=rp,
                           over_links=len(TR.over()), crossings=TR.check_planar(), unrouted=len(unr),
                           secs=round(time.time() - t))
        log("shed: %s" % res["shed"])
        if a.drop_dangling:
            used = {t_[1] for p in paths if p.pid in TR.route for t_ in (p.t0, p.t1) if t_[0] == "via"}
            res["shed"]["planned_vias_unused"] = sum(1 for j, v in enumerate(vias) if v.get("planned")
                                                     and j not in used)
        save()
        sig = TR.signature()
        for p in paths:                 # centre exits
            if p.r0 is not None and p.cr:
                p.x0 = tuple(p.p0)
            if p.r1 is not None and p.cr:
                p.x1 = tuple(p.p1)
        routed = [p for p in paths if p.pid in TR.route]
        fc = TR.fine_check(sig)
        res["negotiation"]["fine_overfull"] = len(fc)
        res["negotiation"]["short_exits"] = len(TR.exits())
        log("fine-edge check: %d over-full edges, %d short exits" % (len(fc), res["negotiation"]["short_exits"]))
        if a.neg_only:
            save()
            return
        for i, p in enumerate(routed):
            p.pid = i
        sig = rubber.Sig(T, routed, sig.edges)
        # unrouted paths: open (left to the flow's unrouted stage), or with --straight joined by a straight segment
        straight = []
        nfb = [0, 0]
        for p in paths:
            if a.straight and p not in routed:
                straight.append(dict(net=p.net, layer=p.layer, w=p.w, a=list(p.p0), b=list(p.p1)))
            elif a.fallback == "coarse" and p not in routed:
                fb = coarse_path(g, coarse, vias, p)
                nfb[fb is None] += 1
                if fb:
                    straight += fb
                    log("  fallback: %s %s %s -> %s: %d coarse segments" % (p.net, p.layer, p.t0, p.t1, len(fb)))
        res["fallback"] = dict(coarse_paths=nfb[0], failed=nfb[1])
        if a.drop_dangling:
            # planned vias no routed path ends on are left out (renumbered: routed paths keep their via terminals)
            used = {t_[1] for p in routed for t_ in (p.t0, p.t1) if t_[0] == "via"}
            vias = [v for j, v in enumerate(vias) if not v.get("planned") or j in used]
        vias = [{k: v[k] for k in v if k != "planned"} for v in vias]
        save()
        # ---------------------------------------------------------------- 3. realise + polish
        t = time.time()
        R, info = rubber.realise(T, sig, rounds=a.rr_rounds, log=log, gain=0.6, wrap=64, wrap_mode="select",
                                 wrap_squeezed=True, freeze_free=True, rung_legal=True)
        res["realise"] = dict(secs=round(time.time() - t), history=info["history"])
        out = rubber.to_route(R, vias, keep_segments=straight)
        json.dump(out, open(os.path.join(a.out, "route_realised.json"), "w"))
        judge(out, "realised")
        conn(out, "realised")
        t = time.time()
        pol = rubber.polish(R, rounds=a.polish, log=log, damp=True, greedy=a.polish_greedy)
        res["polish_secs"] = round(time.time() - t)
        out = rubber.to_route(R, vias, keep_segments=straight)
        json.dump(out, open(os.path.join(a.out, "route_polished.json"), "w"))
        judge(out, "polished")
        conn(out, "polished")
        res["realise_secs_total"] = round(time.time() - t0)
        save()
    # -------------------------------------------------------------------- 4. compaction
    if a.from_stage in ("plan", "realise", "compact"):
        import compact
        out = json.load(open(os.path.join(a.out, "route_polished.json")))
        t = time.time()
        out2, cinfo = compact.post_stage(Rt, out, budget_s=a.compact_budget, log=log)
        res["compact_secs"] = round(time.time() - t)
        json.dump(out2, open(os.path.join(a.out, "route_compact.json"), "w"))
        judge(out2, "compact")
        conn(out2, "compact")
    # -------------------------------------------------------------------- 5. KiCad
    if a.kicad:
        import checkpoint
        hfn = PATHS.human_drc(a.board)
        human = json.load(open(hfn)) if os.path.exists(hfn) else None
        kd = os.path.join(a.out, "kicad")
        os.makedirs(kd, exist_ok=True)
        t = time.time()
        d, sd = checkpoint.kicad_judge(a.board, os.path.join(a.out, "route_compact.json"), kd, human, log)
        res["kicad"] = dict(errors=sd["errors"], by_type=sd["errors_by_type"], unconnected=sd["unconnected"],
                            items=sd["errors"] + sd["unconnected"], secs=round(time.time() - t))
        log("KiCad: %s" % res["kicad"])
        save()
    res["secs_total_this_call"] = round(time.time() - t0)
    save()


if __name__ == "__main__":
    main()
