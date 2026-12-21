"""crossfix.py - crossing resolver: one net of an exact crossing goes around (or under) the other, through pour copper
that moves out of its way, with the board's own edge rule (research notes, not included).

The tangle stage (pnr/tangle.py) rips every signal net of a cluster and re-routes them in enumerated orders.  On a
QFN corner where one net (B) must wrap around the other (A) that is not enough:
  - A's shortest route walls B's pad in, so every "A first" order fails, and "B first" takes the short way across A;
  - the only way around runs between small passives and the board edge, where the setup's default copper-to-edge
    clearance (0.3 mm, used when the board rule is 0) is stricter than the board's own rule and the human copper;
  - pour-net stubs (a pad -> track -> via to the plane) sit in that path, and no exact stage may move them.

This stage, run after exact_fix / tangle, takes each remaining cluster of exact violations between signal nets and
tries, for each core net M ("the mover", fewest pads / shortest copper first), keeping every other net fixed:
  1. strip M (its chains at the violation points, then the full net);
  2. route M on the exact free space (exactroute.connect: octilinear A* with vias, so "around" and "under" are both
     searched) with the POUR copper inside a window around the cluster made transparent (ghosted);
     edge clearance: the setup's first, then the relaxed one (setup "cross_fix_edge"; default "human": the human
     board's smallest copper-to-edge distance, never below the board rule nor above the setup's);
     via cost: normal, then cheap ("go under");
  3. remove the pour copper M's new copper now violates (the hit tracks / vias and whatever of their island is left
     without a pad), and re-join the pour groups this strands (pourmove.rejoin: exact own-net joins, fill model);
  4. accept only when: no violation involving M or a moved pour net that was not there before; M has no more
     islands than before; the fill model (default and strict) predicts no more pour problems; and the board's exact
     violation count drops.  A net moved with the relaxed edge keeps that edge (R.edge_net) for the later checks.

Opt-in: setup "cross_fix": true (pour copper is ghosted only with "pour_movable": true or "cross_fix_pour": true).
Budget "cross_fix_min" (default 20, virtual minutes in deterministic mode).  Every loop is sorted: repeatable.
"""
import collections, math, time

import numpy as np
import shapely
from shapely.geometry import LineString, Point

import determ
import exactroute as X
import geomcheck
import pourfix as pf
import pourmove as pm
import pull
import tangle as tg

WIN = 2.5               # mm: pour copper within this of the cluster / the stripped copper is ghosted
WIN_STRIP = 2.0         # mm: the "window" strip removes the mover's copper within this of the cluster
VIA_LOW = 0.6           # cheap via cost ("go under")
DUMP = __import__("os").environ.get("PNR_CROSSFIX_DUMP")    # debug: directory for failed attempts


def human_edge(R):
    """smallest copper-to-edge distance of the human board's tracks / vias (extract), or None."""
    bd = R.g.bd
    bnd = R.g.outline.boundary
    d = None
    for t in bd.get("tracks", []):
        a, b = tuple(t["a"]), tuple(t["b"])
        G = LineString([a, b]) if a != b else Point(a)
        x = bnd.distance(G) - t["w"] / 2
        d = x if d is None else min(d, x)
    for v in bd.get("vias", []):
        x = bnd.distance(Point(v["x"], v["y"])) - v["d"] / 2
        d = x if d is None else min(d, x)
    return d


def relaxed_edge(R, su):
    """the looser edge clearance the resolver may use for a moved net: never below the board rule, never above the
    setup's."""
    rule = float((R.g.bd.get("rules") or {}).get("edge_clearance") or 0.0)
    st = su.get("cross_fix_edge", "human")
    if isinstance(st, (int, float)) and not isinstance(st, bool):
        e = float(st)
    elif st == "human":
        h = human_edge(R)
        e = R.EDGE if h is None else math.floor(h * 100 + 1e-6) / 100.0
    else:
        e = R.EDGE
    return round(max(rule, min(R.EDGE, e)), 4)


def _box_pts(pts, grow):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return (min(xs) - grow, min(ys) - grow, max(xs) + grow, max(ys) + grow)


def _ghost(route, pour, box):
    """route without the pour-net copper that touches box."""
    B = shapely.box(*box)
    return dict(segments=[s for s in route["segments"] if not (s["net"] in pour and B.intersects(X._geom(s)))],
                vias=[v for v in route["vias"] if not (v["net"] in pour and B.intersects(Point(v["x"], v["y"])))])


def strip_window(R, cur, net, box):
    """remove net's copper that touches box (and the pieces left without a pad): a local rip wider than the violation
    chains, so the reroute may also move the net's first via; the copper outside box stays (a cut track end is a
    join target, no chain erosion as in exactroute.prune).  Returns the removed copper's bbox."""
    B = shapely.box(*box)
    segs = [s for s in cur["segments"] if s["net"] == net]
    vias = [v for v in cur["vias"] if v["net"] == net]
    k_s = [s for s in segs if not B.intersects(X._geom(s))]
    k_v = [v for v in vias if not B.intersects(Point(v["x"], v["y"]))]
    keep_s, keep_v = [], []
    for I in X.islands(R, net, k_s, k_v):
        if I.pads:
            keep_s += I.segs; keep_v += I.vias
    ks = {id(s) for s in keep_s}; kv = {id(v) for v in keep_v}
    rm = [X._geom(s) for s in segs if id(s) not in ks] + [Point(v["x"], v["y"]) for v in vias if id(v) not in kv]
    cur["segments"] = [s for s in cur["segments"] if s["net"] != net] + keep_s
    cur["vias"] = [v for v in cur["vias"] if v["net"] != net] + keep_v
    return X._bbox(rm) if rm else None


def _hit_pour(R, route, M, segs, vias, pour):
    """pour tracks / vias that the mover's new copper (segs, vias) violates: ({seg ids}, {via ids})."""
    Ln = list(R.g.layers)
    geo = [(X._geom(s), s["w"] / 2, {s["layer"]}) for s in segs] + \
        [(Point(v["x"], v["y"]), v["d"] / 2, set(Ln)) for v in vias]
    hs, hv = set(), set()
    if not geo:
        return hs, hv
    tree = shapely.STRtree([g[0] for g in geo])
    cM = R.clr(M)
    for s in route["segments"]:
        if s["net"] not in pour:
            continue
        G = X._geom(s)
        c = max(cM, R.clr(s["net"]))
        for k in tree.query(G, predicate="dwithin", distance=s["w"] / 2 + c + 1.0):
            g, r, ls = geo[k]
            if s["layer"] in ls and G.distance(g) < s["w"] / 2 + r + c - 1e-4:
                hs.add(pm._sid(s)); break
    for v in route["vias"]:
        if v["net"] not in pour:
            continue
        P_ = Point(v["x"], v["y"])
        c = max(cM, R.clr(v["net"]))
        for k in tree.query(P_, predicate="dwithin", distance=v["d"] / 2 + max(c, R.HOLE_CLR) + 1.0):
            g, r, ls = geo[k]
            # copper clearance from the via pad, hole clearance from its drill
            if P_.distance(g) < max(v["d"] / 2 + r + c, v["drill"] / 2 + r + R.HOLE_CLR) - 1e-4:
                hv.add(pm._vid(v)); break
    return hs, hv


def _cut(R, route, hs, hv):
    """remove the hit pour items and the pieces of their islands left without a pad (they only served it)."""
    nets = sorted({k[0] for k in hs} | {k[0] for k in hv})
    out_s = [s for s in route["segments"] if s["net"] not in nets]
    out_v = [v for v in route["vias"] if v["net"] not in nets]
    for n in nets:
        segs = [s for s in route["segments"] if s["net"] == n]
        vias = [v for v in route["vias"] if v["net"] == n]
        touched = set()
        for k, I in enumerate(X.islands(R, n, segs, vias)):
            if any(pm._sid(s) in hs for s in I.segs) or any(pm._vid(v) in hv for v in I.vias):
                touched |= {pm._sid(s) for s in I.segs} | {pm._vid(v) for v in I.vias}
        keep_s = [s for s in segs if pm._sid(s) not in hs]
        keep_v = [v for v in vias if pm._vid(v) not in hv]
        # islands of the touched copper that lost their pad go too
        drop_s, drop_v = set(), set()
        for I in X.islands(R, n, [s for s in keep_s if pm._sid(s) in touched],
                           [v for v in keep_v if pm._vid(v) in touched]):
            if not I.pads:
                drop_s |= {pm._sid(s) for s in I.segs}; drop_v |= {pm._vid(v) for v in I.vias}
        out_s += [s for s in keep_s if pm._sid(s) not in drop_s]
        out_v += [v for v in keep_v if pm._vid(v) not in drop_v]
    return dict(segments=out_s, vias=out_v), nets


def _route(R, cur, M, w, hint, edge, vc, work, log, soft=()):
    """connect M in cur (a copy) with M's edge clearance set to edge: (route, new segs, new vias) or None."""
    tmp = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
    n0s, n0v = len(tmp["segments"]), len(tmp["vias"])
    en = R.edge_net
    old = en.get(M)
    en[M] = edge
    try:
        if not X.connect(R, tmp, M, w, hint, work, log, vcost=vc, soft=soft):
            return None
    finally:
        if old is None:
            en.pop(M, None)
        else:
            en[M] = old
    return tmp, tmp["segments"][n0s:], tmp["vias"][n0v:]


def attempt(R, su, route, M, strip, edge, vc, cl, viol, pour, J, s0, keys0, work, log):
    """one mover try: ([(new route, moved pour nets, order)], reason).  Orders: "signal first" (M routes through
    the ghosted pour copper, the pour copper it hits is cut and re-joined around M) and "pour first" (the hit pour
    copper is cut and re-joined while M is stripped, then M routes around the new pour copper)."""
    cur = dict(segments=list(route["segments"]), vias=list(route["vias"]))
    pts = [(v[3], v[4]) for v in cl["pts"]]
    if strip == "window":
        hint = strip_window(R, cur, M, _box_pts(pts, WIN_STRIP))
    else:
        hint = X.strip_net(R, cur, M, strip, viol)
    if hint is not None:
        pts += [(hint[0], hint[1]), (hint[2], hint[3])]
    box = _box_pts(pts, WIN)
    w = X.net_width(R, route, M)
    r = _route(R, _ghost(cur, pour, box) if pour else cur, M, w, hint, edge, vc, work, log)
    if r is None:
        return [], "no route"
    _, ns, nv = r
    new = dict(segments=cur["segments"] + ns, vias=cur["vias"] + nv)
    if not pour:
        return [(new, [], "signal first")], "routed"
    hs, hv = _hit_pour(R, new, M, ns, nv, pour)
    if not hs and not hv:
        return [(new, [], "signal first")], "routed"
    out, why = [], []
    cut, moved = _cut(R, new, hs, hv)
    rj = pm.rejoin(R, su, cut, J, s0, keys0, lambda s_: None)
    if rj is not None:
        out.append((rj[0], moved, "signal first"))
    else:
        why.append("signal first: pour %s not re-joined" % "+".join(moved))
        if DUMP:
            import json, os
            json.dump(cut, open(os.path.join(DUMP, "fail_%s_%s_%.2f_%.1f.json" % (M[-2:], strip, edge, vc)), "w"))
    cut2, moved2 = _cut(R, cur, hs, hv)
    rj2 = pm.rejoin(R, su, cut2, J, s0, keys0, lambda s_: None)
    if rj2 is None:
        why.append("pour first: pour %s not re-joined" % "+".join(moved2))
    else:
        r2 = _route(R, rj2[0], M, w, hint, edge, vc, work, log)
        if r2 is None:
            why.append("pour first: no route")
            if DUMP:
                import json, os
                json.dump(rj2[0], open(os.path.join(DUMP, "pf_%s_%s_%.2f_%.1f.json" % (M[-2:], strip, edge, vc)), "w"))
        else:
            out.append((r2[0], moved2, "pour first"))
    return out, "; ".join(why) or "routed"


PAD_KEEP = 0.8          # mm: cut_window keeps a net's copper this close to its own pads
PUSH_WIN = 3.0          # mm: signal nets with copper within this of the cluster are push candidates
PUSH_MAX = 24           # ... at most this many, nearest first, are tested for opening a path
PUSH_PAIRS = 6          # pairs of blockers are tested among the first PUSH_PAIRS candidates
PUSH_ORDERS = 12        # re-join orders tried when the other cluster nets are cut too


def _without(R, route, nets, box):
    """a copy of route with the copper of nets cut out of box (cut_window)."""
    cur = dict(segments=list(route["segments"]), vias=list(route["vias"]))
    for n in sorted(nets):
        cut_window(R, cur, n, box)
    return cur


def cut_window(R, cur, net, box):
    """cut net's copper at the edge of box: segments crossing it keep their parts outside (a long track keeps its
    far ends, so the re-join is a short local search on a fine raster, not a re-route of the whole track); vias
    inside go; pieces left without a pad go.  The net's own copper within PAD_KEEP of its pads stays (the pad exit
    stub: a re-join that has to start inside a 0.5 mm pitch pin field finds no free raster cell at the pad).
    Returns the bbox of the removed copper or None."""
    B = shapely.box(*box)
    pads = [p["poly"].buffer(PAD_KEEP) for p in X.net_pads(R, net) if B.intersects(p["poly"].buffer(PAD_KEEP))]
    if pads:
        B = B.difference(shapely.unary_union(pads))
    keep_s, rm = [], []
    for s in cur["segments"]:
        if s["net"] != net:
            continue
        G = X._geom(s)
        if not B.intersects(G):
            keep_s.append(s)
            continue
        rm.append(G.intersection(B) if G.length > 0 else G)
        if G.length <= 0:
            continue
        rest = G.difference(B)
        for p in getattr(rest, "geoms", [rest]):
            if p.is_empty or p.geom_type != "LineString" or p.length < 0.05:
                continue
            c = list(p.coords)
            t = dict(s)
            t["a"] = [round(c[0][0], 4), round(c[0][1], 4)]
            t["b"] = [round(c[-1][0], 4), round(c[-1][1], 4)]
            keep_s.append(t)
    vias = [v for v in cur["vias"] if v["net"] == net]
    k_v = [v for v in vias if not B.intersects(Point(v["x"], v["y"]))]
    rm += [Point(v["x"], v["y"]) for v in vias if B.intersects(Point(v["x"], v["y"]))]
    ks, kv = [], []
    for I in X.islands(R, net, keep_s, k_v):
        if I.pads:
            ks += I.segs; kv += I.vias
        else:
            rm += [X._geom(s) for s in I.segs] + [Point(v["x"], v["y"]) for v in I.vias]
    cur["segments"] = [s for s in cur["segments"] if s["net"] != net] + ks
    cur["vias"] = [v for v in cur["vias"] if v["net"] != net] + kv
    rm = [g for g in rm if not g.is_empty]
    return X._bbox(rm) if rm else None


def _opens(R, cur, M, w, box, hint, work):
    """does M's exact free space (cur's other copper fixed) join its islands?  (necessary condition, no search)"""
    g = R.g
    own_s = [s for s in cur["segments"] if s["net"] == M]
    own_v = [v for v in cur["vias"] if v["net"] == M]
    isl = [I for I in X.islands(R, M, own_s, own_v) if I.pads]
    if len(isl) <= 1:
        return True
    gb = g.outline.bounds
    bx = X._grow(hint, 2.5) if hint is not None else box
    bx = (max(bx[0], gb[0]), max(bx[1], gb[1]), min(bx[2], gb[2]), min(bx[3], gb[3]))
    area = (bx[2] - bx[0]) * (bx[3] - bx[1])
    h = math.ceil(max(X.H_MIN, math.sqrt(area / X.MAX_CELLS)) / 0.005) * 0.005
    others = dict(segments=[s for s in cur["segments"] if s["net"] != M],
                  vias=[v for v in cur["vias"] if v["net"] != M])
    ras, free, vfree = X.free_space(R, others, M, w, bx, h)
    work.cells += free.size
    if determ.ON:
        determ.charge(X.CELL_S * free.size / max(1, free.shape[0]))
    S = isl[0]
    src = X.join_mask(R, ras, S, w) & free
    if not src.any():
        src = X.pad_fallback_mask(R, ras, S, free)
    tgt = np.zeros_like(src)
    for I in isl[1:]:
        tm = X.join_mask(R, ras, I, w) & free
        if not tm.any():
            tm = X.pad_fallback_mask(R, ras, I, free)
        tgt |= tm
    return bool(src.any() and tgt.any() and X.reachable(free, vfree, src, tgt))


def _sequence(R, cur, M, w, hint, edge, od, hints, route, pour, box, vc, soft, S, bbox_, work, log):
    """route the nets of od one after the other on cur (the mover M with _route, the others re-joined with
    exactroute.connect); soft: M pays X.PEN in the old corridors of the blockers S.  Returns (cur, new segments,
    new vias) or a reason string."""
    sc = []
    if soft:
        BB = shapely.box(*bbox_)
        for s_ in route["segments"]:
            if s_["net"] in S and X._geom(s_).intersects(BB):
                sc.append((s_["layer"], tuple(s_["a"]), tuple(s_["b"]),
                           s_["w"] / 2 + max(R.clr(M), R.clr(s_["net"])) + w / 2, X.PEN))
    ns, nv = [], []
    for B in od:
        if B == M:
            r = _route(R, _ghost(cur, pour, box) if pour else cur, M, w, hint, edge, vc, work, log, soft=sc)
            if r is None:
                return "mover no route"
            bs, bv = r[1], r[2]
        else:
            if hints[B] is None:
                continue
            g_ = _ghost(cur, pour, X._grow(hints[B], WIN)) if pour else cur
            m0s, m0v = len(g_["segments"]), len(g_["vias"])
            if not X.connect(R, g_, B, X.net_width(R, route, B), hints[B], work, log, vcost=vc):
                if DUMP:
                    import json, os
                    json.dump(cur, open(os.path.join(DUMP, "push_%s_%s_%d_%.1f.json" % (
                        M.split("/")[-1], B.split("/")[-1], len(od), vc)), "w"))
                return "%s not re-joined" % B
            bs, bv = g_["segments"][m0s:], g_["vias"][m0v:]
        cur["segments"] += bs
        cur["vias"] += bv
        ns += bs
        nv += bv
    return cur, ns, nv


NEG_ITERS = 10          # PathFinder rounds of a push negotiation
NEG_PRES0, NEG_PRES_MUL, NEG_HIST = 1.0, 1.8, 1.5


def _negotiate(R, cur, nets, hints, widths, pour, box, vc, work, budget_left):
    """PathFinder on the exact free space for nets (all cut out of cur): each round every net is re-joined with the
    fixed copper hard and the other nets' current copper soft (present cost growing each round, history cost at
    their conflict points); ends when the nets keep clearance from each other.  Returns (cur with the nets' new
    copper, new segments, new vias) or None."""
    base = _ghost(cur, pour, X._grow(box, WIN)) if pour else cur
    wmax = max(widths.values())
    paths = {}
    hist = []
    pres = NEG_PRES0
    for it in range(NEG_ITERS):
        for n in nets:
            if budget_left() <= 0:
                return None
            soft = list(hist)
            for m in nets:
                if m == n or m not in paths:
                    continue
                c = max(R.clr(n), R.clr(m)) + widths[n] / 2 + widths[m] / 2
                soft += [(s["layer"], s["a"], s["b"], c, pres) for s in paths[m][0]]
                soft += [(None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + c - widths[m] / 2, pres)
                         for v in paths[m][1]]
            tmp = dict(segments=list(base["segments"]), vias=list(base["vias"]))
            n0s, n0v = len(tmp["segments"]), len(tmp["vias"])
            if hints.get(n) is None and n in paths:
                continue
            if not X.connect(R, tmp, n, widths[n], hints.get(n), work, lambda s_: None, soft=soft, vcost=vc):
                return None
            paths[n] = (tmp["segments"][n0s:], tmp["vias"][n0v:])
        ns = [s for n in nets for s in paths[n][0]]
        nv = [v for n in nets for v in paths[n][1]]
        new = dict(segments=cur["segments"] + ns, vias=cur["vias"] + nv)
        bx = X.changed_box(cur, new, set(nets))
        if bx is None:
            return None
        bad = [v for v in X.local_check(R, new, set(nets), bx) if v[0] in nets and v[1] in nets]
        if not bad:
            return new, ns, nv
        for (na, nb, layer, x, y, gap) in bad:
            hist.append((layer, (x, y), (x, y), wmax + R.CLR_MAX, NEG_HIST * (it + 1)))
        pres *= NEG_PRES_MUL
    return None


def push(R, su, route, cl, viol, pour, edge, J, s0, keys0, work, log, budget_left):
    """the push move (_push) with the thermal-spoke reservations that the cluster's own copper and its neighbours'
    already overlap near the cluster lifted for its duration: the exact stages treat them as walls, so a net whose
    current path runs through one cannot even be re-joined along that path (test board R PA4 through C23.2's north
    spoke site).  The fill-model judge in validate() still rejects a move that starves a pad."""
    pts = [(v[3], v[4]) for v in cl["pts"]]
    Bx = shapely.box(*_box_pts(pts, PUSH_WIN + 5.0))
    nets = set(cl["nets"])
    for s_ in route["segments"]:
        if Bx.intersects(X._geom(s_)):
            nets.add(s_["net"])
    G = [X._geom(s_).buffer(s_["w"] / 2 + R.clr(s_["net"])) for s_ in route["segments"]
         if s_["net"] in nets and s_["net"] not in pour and Bx.intersects(X._geom(s_))]
    old = getattr(R, "thermals", None)
    if not G or not old:
        return _push(R, su, route, cl, viol, pour, edge, J, s0, keys0, work, log, budget_left)
    U = shapely.unary_union(G)
    keep = [t for t in old if not (Bx.intersects(t[0]) and t[0].intersects(U))]
    if len(keep) < len(old):
        log("    push: %d thermal spoke reservations under existing copper lifted" % (len(old) - len(keep)))
    R.thermals = keep
    try:
        return _push(R, su, route, cl, viol, pour, edge, J, s0, keys0, work, log, budget_left)
    finally:
        R.thermals = old


def _push(R, su, route, cl, viol, pour, edge, J, s0, keys0, work, log, budget_left):
    """chained move for a crossing no single mover can fix because the free space does not join the mover's pads
    (I139, test board R PWM2 / PA4: the only via site for the lane swap is under another net's B.Cu track).  The
    blockers are chosen by topology, not distance: for each mover M (window strip around the cluster, pour copper
    ghosted) whose free space does not join its pieces, the signal nets with copper near the cluster are cut out
    one at a time and in pairs (cut_window: the cluster box + the mover's freed corridor), and the sets whose
    removal makes M's free space join are the push sets.  Moves: first every mover's sets negotiated (_negotiate:
    M, the push nets and the other cluster nets together), then the sequential plans: M routed, then the push nets
    re-joined (plain; with M paying a soft cost in the push nets' old corridors; and with the other cluster nets
    cut too, in up to PUSH_ORDERS routing orders), both via costs; pour copper hit by the new copper is cut and re-joined as in
    attempt(); accepted by validate().  Returns (new route, M, moved nets, tag) or None."""
    pts = [(v[3], v[4]) for v in cl["pts"]]
    cbox = _box_pts(pts, PUSH_WIN)
    CB = shapely.box(*cbox)
    is_sig = X.signal_nets(R)
    near = collections.Counter()
    P0 = shapely.MultiPoint(pts)
    for s in route["segments"]:
        n = s["net"]
        if n in cl["nets"] or not is_sig(n) or n in pour:
            continue
        G = X._geom(s)
        if CB.intersects(G):
            d = G.distance(P0)
            near[n] = min(near.get(n, 1e9), d) if n in near else d
    for v in route["vias"]:
        n = v["net"]
        if n in cl["nets"] or not is_sig(n) or n in pour:
            continue
        P_ = Point(v["x"], v["y"])
        if CB.intersects(P_):
            d = P_.distance(P0)
            near[n] = min(near.get(n, 1e9), d) if n in near else d
    cand = sorted(near, key=lambda n: (round(near[n], 3), n))[:PUSH_MAX]
    if not cand:
        return None
    L = collections.Counter()
    for s in route["segments"]:
        if s["net"] in cl["nets"]:
            L[s["net"]] += math.dist(s["a"], s["b"])
    movers = sorted(cl["nets"], key=lambda n: (len(X.net_pads(R, n)), round(L[n], 3), n))
    ctx = {}                                # mover -> (hint, bbox_, box, w, opening sets, route with M stripped)
    for M in movers:
        if budget_left() <= 0:
            return None
        base = dict(segments=list(route["segments"]), vias=list(route["vias"]))
        # window strip, not the full net: a full-net box gets a coarse raster whose margin closes fine-pitch pad
        # exits (test board R U5, 0.5 mm pitch: no free cell at the pad, 0 searches in every plain mover try)
        hint = strip_window(R, base, M, cbox)
        # the blockers are cut out of the cluster box and the mover's freed corridor (+ 1 mm)
        bbox_ = X._union(cbox, X._grow(hint, 1.0)) if hint is not None else cbox
        box = _box_pts(pts + ([(hint[0], hint[1]), (hint[2], hint[3])] if hint else []), WIN)
        ghost = _ghost(base, pour, box) if pour else base
        w = X.net_width(R, route, M)
        if _opens(R, ghost, M, w, box, hint, work):
            continue                        # M has a path: the plain mover tries covered it
        sets = []
        for B in cand:
            if budget_left() <= 0:
                break
            if _opens(R, _without(R, ghost, {B}, bbox_), M, w, box, hint, work):
                sets.append((B,))
        # pairs too (after the singles): a single blocker may open the mover's path and still have no room left
        # for its own re-join, while a pair can share the freed space (test board R: PE15 + PE14, the two B.Cu tracks
        # 1.0 mm apart around the only via site)
        for a, b in __import__("itertools").combinations(cand[:PUSH_PAIRS], 2):
            if budget_left() <= 0:
                break
            if _opens(R, _without(R, ghost, {a, b}, bbox_), M, w, box, hint, work):
                sets.append((a, b))
        log("    push %s: blockers opening a path %s (of %d near nets)" % (M, sets, len(cand)))
        if sets:
            ctx[M] = (hint, bbox_, box, w, sets, base)
    if not ctx:
        return None
    plans = []
    for M in ctx:
        others = tuple(n for n in cl["nets"] if n != M)
        for S in ctx[M][4]:
            # PathFinder over the mover, the blockers and the other cluster nets together (exact free space, the
            # rest of the board fixed): the coordinated geometry a lane swap needs, which no sequential order finds
            for vc in (X.VIA_MM, VIA_LOW):
                plans.append((M, ctx[M], S, vc, "neg", others, (M,) + tuple(S) + others))
    for M in ctx:
        others = tuple(n for n in cl["nets"] if n != M)
        for S in ctx[M][4]:
            for soft, part in ((False, ()), (True, ()), (True, others)):
                # routing orders: the mover, then the blockers in turn; with the partners (the other cluster nets)
                # cut too, every order of the lot, partners first (the mover's shortest path is not always the one
                # that leaves room for the rest: test board R PA4 must climb to its lane before PWM2 surfaces)
                if part:
                    ords = list(__import__("itertools").permutations(tuple(part) + (M,) + tuple(S)))[:PUSH_ORDERS]
                else:
                    ords = [(M,) + tuple(S)]
                for od in ords:
                    for vc in (X.VIA_MM, VIA_LOW):
                        plans.append((M, ctx[M], S, vc, soft, part, od))
    for M, (hint, bbox_, box, w, _, base), S, vc, soft, part, od in plans:
        if budget_left() <= 0:
            return None
        cur = dict(segments=list(base["segments"]), vias=list(base["vias"]))
        hints = {M: hint}
        for B in tuple(S) + tuple(part):
            hints[B] = cut_window(R, cur, B, bbox_)
        if soft == "neg":
            tag = "%s via %s negotiated with %s, %.1f" % (M, "+".join(S), "+".join(part), vc)
            r = _negotiate(R, cur, od, hints, {n: X.net_width(R, route, n) for n in od}, pour, box, vc, work,
                           budget_left)
            if r is None:
                log("    push %s: no negotiated solution" % tag)
                continue
            cur, ns, nv = r
        else:
            tag = "%s via %s%s%s, %.1f" % (M, "+".join(S), " soft" if soft else "",
                                           (" +" + "+".join(part) + " order " +
                                            ">".join(n.split("/")[-1] for n in od)) if part else "", vc)
            r = _sequence(R, cur, M, w, hint, edge, od, hints, route, pour, box, vc, soft, S, bbox_, work, log)
            if isinstance(r, str):
                log("    push %s: %s" % (tag, r))
                continue
            cur, ns, nv = r
        moved = list(S) + list(part)
        if pour:
            hs, hv = _hit_pour(R, cur, M, ns, nv, pour)
            if hs or hv:
                cut, pm_nets = _cut(R, cur, hs, hv)
                rj = pm.rejoin(R, su, cut, J, s0, keys0, lambda s_: None)
                if rj is None:
                    log("    push %s: pour %s not re-joined" % (tag, "+".join(pm_nets)))
                    continue
                cur = rj[0]
                moved += pm_nets
        ok, why = validate(R, route, cur, M, moved, edge, viol, J, s0, isl_nets=[M] + list(S) + list(part))
        log("    push %s: %s" % (tag, why))
        if ok:
            return cur, M, moved, "push " + tag
    return None


def run(R, route, su, log=print, budget_min=None):
    """the crossing resolver on the final signal copper: returns (route, info)."""
    t_wall = time.time()
    v0 = determ.now()
    budget = 60.0 * float(budget_min if budget_min is not None else su.get("cross_fix_min", 20.0))
    if getattr(R, "edge_net", None) is None:
        R.edge_net = {}
    is_sig = X.signal_nets(R)
    route = dict(segments=[dict(s) for s in route["segments"]], vias=[dict(v) for v in route["vias"]])
    viol = geomcheck.check(R, route)
    n0 = len(viol)
    info = dict(viol_before=n0, fixed=[])
    if not viol:
        log("cross fix: no exact violations")
        info.update(viol_after=0)
        return route, info
    pour = set(pf.zone_nets(su)) if (su.get("pour_movable") or su.get("cross_fix_pour")) else set()
    J = pm.Judge(R, su, sorted(pf.zone_nets(su)))
    e_rel = relaxed_edge(R, su)
    edges = [R.EDGE] + ([e_rel] if e_rel < R.EDGE - 1e-9 else [])
    work = X.Work()
    log("cross fix: %d exact violations, edge %s, pour ghosted %s" % (n0, edges, sorted(pour)))
    tried = set()
    progress = True
    while progress and viol and determ.now() - v0 < budget:
        progress = False
        s0, fr0 = J.score(route)
        keys0 = {pf.gkey(n, G) for n, nr in fr0.nets.items() for G in nr.stranded}
        if J.last_strict is not None:
            keys0 |= {pf.gkey(n, G) for n, nr in J.last_strict.nets.items() for G in nr.stranded}
        cls = tg.clusters(viol, is_sig)
        cls.sort(key=lambda c: (-len(c["pts"]), c["nets"]))
        for cl in cls:
            ck = (tuple(cl["nets"]), tuple(sorted(((v[0], v[1], round(v[3], 1), round(v[4], 1)) for v in cl["pts"]), key=repr)))
            if ck in tried or not cl["nets"]:
                continue
            tried.add(ck)
            L = collections.Counter()
            for s in route["segments"]:
                if s["net"] in cl["nets"]:
                    L[s["net"]] += math.dist(s["a"], s["b"])
            movers = sorted(cl["nets"], key=lambda n: (len(X.net_pads(R, n)), round(L[n], 3), n))
            log("  cross fix cluster %s (%d points near %.2f, %.2f)" % (
                "+".join(cl["nets"]), len(cl["pts"]), cl["pts"][0][3], cl["pts"][0][4]))
            done = None
            for M in movers:
                if done or determ.now() - v0 > budget:
                    break
                for edge in edges:
                    if done or determ.now() - v0 > budget:
                        break
                    for strip in ("local", "window", "full"):
                        if done or determ.now() - v0 > budget:
                            break
                        for vc in (X.VIA_MM, VIA_LOW):
                            if determ.now() - v0 > budget:
                                break
                            cands, why = attempt(R, su, route, M, strip, edge, vc, cl, viol, pour, J, s0,
                                                 keys0, work, log)
                            tag = "%s/%s edge %.2f via %.1f" % (M, strip, edge, vc)
                            if not cands:
                                log("    %s: %s" % (tag, why))
                                continue
                            for new, moved, order in cands:
                                ok, why2 = validate(R, route, new, M, moved, edge, viol, J, s0)
                                log("    %s, %s: %s%s" % (tag, order, why2,
                                                         (" (pour moved: %s)" % "+".join(moved)) if moved else ""))
                                if ok:
                                    done = (M, new, moved, edge, tag + ", " + order)
                                    break
                            if done:
                                break
            if done is None and su.get("cross_fix_push", True) and determ.now() - v0 < budget:
                # chained move: push the nets that wall the mover in (I139)
                pr = push(R, su, route, cl, viol, pour, edges[0], J, s0, keys0, work, log,
                          lambda: budget - (determ.now() - v0))
                if pr is not None:
                    done = (pr[1], pr[0], pr[2], edges[0], pr[3])
            if done is None:
                log("  cross fix cluster %s: not solved" % "+".join(cl["nets"]))
                continue
            M, new, moved, edge, tag = done
            if edge < R.EDGE - 1e-9:
                R.edge_net[M] = edge
            vall = geomcheck.check(R, new)
            nets = {M} | set(moved)
            L0 = sum(math.dist(s["a"], s["b"]) for s in route["segments"] if s["net"] in nets)
            L1 = sum(math.dist(s["a"], s["b"]) for s in new["segments"] if s["net"] in nets)
            log("  cross fix %s: violations %d -> %d, length %.1f -> %.1f mm, vias %d -> %d" % (
                tag, len(viol), len(vall), L0, L1, sum(1 for v in route["vias"] if v["net"] in nets),
                sum(1 for v in new["vias"] if v["net"] in nets)))
            info["fixed"].append(dict(net=M, plan=tag, pour_moved=moved, edge=edge, L0=round(L0, 2), L1=round(L1, 2)))
            route, viol = new, vall
            progress = True
            break
    info.update(viol_after=len(viol), searches=work.searches, expansions=work.exp, raster_cells=work.cells,
                edge_net=dict(sorted(R.edge_net.items())), t_wall=round(time.time() - t_wall, 1),
                virtual_s=round(determ.now() - v0, 1) if determ.ON else None)
    log("cross fix: %d -> %d exact violations, %d fixes, %d searches, %.0fs" % (
        n0, len(viol), len(info["fixed"]), work.searches, time.time() - t_wall))
    return route, info


def validate(R, route0, new, M, moved, edge, viol, J, s0, isl_nets=None):
    """(ok, reason) for a mover result, with M's edge clearance set to the one it was routed with."""
    nets = {M} | set(moved)
    en = R.edge_net
    old = en.get(M)
    en[M] = edge
    try:
        box = X.changed_box(route0, new, nets)
        if box is None:
            return False, "no copper"           # neither route has copper of the moved nets (nothing to judge)
        vloc = X.local_check(R, new, nets, box)
        vnew = pm.new_violations(R, route0, nets, box, vloc)
        if vnew:
            return False, "%d new violations, e.g. %s" % (len(vnew), vnew[:2])
        if not pm._islands_ok(R, route0, new, isl_nets or [M]):
            return False, "islands"
        (sc, ss), _ = J.score(new)
        if sc > s0[0] or ss > s0[1]:
            return False, "pour %s > %s" % ((sc, ss), s0)
        vall = geomcheck.check(R, new)
        if len(vall) >= len(viol):
            return False, "total %d >= %d" % (len(vall), len(viol))
        return True, "ok"
    finally:
        if old is None:
            en.pop(M, None)
        else:
            en[M] = old
