"""pnr/toolbox/netplan.py - long-range whole-net re-plan (ideas100 I100, toolbox v2).

Window tools see 7-10 mm; a net whose join has to go round a component or through a corridor held by other nets
needs a board-wide plan.  `replan NETS` does it without ever holding a big exact free space in memory:

1. rip: the named nets' copper is ripped (`--rip auto`: the chains at the net's exact violations if it has any, else
   nothing - an open net is only re-joined; `all`: the whole net; `viol`; `box:x0,y0,x1,y1`: the net's copper
   touching the box; dangling copper is pruned).
2. join(net, depth) - recursive, with backtracking:
   a. direct: the islands joined with everything hard (gridless in the island-gap box with only nearby copper, then
      the raster engine with bounded cells).  Done if that works.
   b. at the depth limit (`--depth`): fail.
   c. coarse plan: the exactroute raster A* (`--cells` per layer: memory bounded) in a box ladder (the island gap +
      the islands' bbox, then the whole board), with the copper of the *ripable* nets (signal nets not locked by an
      outer level) removed from the obstacles and charged as a soft corridor (`--pen` per mm inside its clearance
      band).  The raster path is legal against everything hard; the ripable nets it hits are its blockers.
   d. corridor realisation: corridor = the coarse path buffered by `--corr` mm.  The net is re-routed by the gridless
      engine confined to the corridor (hard obstacle = board minus corridor, own pads carved) with only the copper
      near the corridor in its free space; the blockers' copper is not an obstacle.  Fallbacks: the raster engine
      in the corridor, then the coarse copper.
   e. blocker copper that the new path violates is ripped locally (exactroute.strip_net "local") and each blocker is
      re-joined by join(blocker, depth + 1) with the outer nets locked.  A blocker that cannot be re-joined becomes
      hard for this net and the net is planned again (at most `--tries` plans per net).
3. each pen of `--pens` gives one candidate; the best by (open signal joins + violations, opens) is returned with a
   per-net report.  The caller (Session.replan) judges it on the board (strict by default: neither the exact
   violations nor the open signal joins may grow).
"""
import collections, math, time

EDGE_BAND = 1.5         # mm: with the pour guard on, the coarse plan pays `pen` per mm this close to the board edge

import shapely
from shapely.geometry import LineString, Point


def _geom(s):
    return LineString([s["a"], s["b"]]) if tuple(s["a"]) != tuple(s["b"]) else Point(s["a"])


def _copy(r):
    return dict(segments=list(r["segments"]), vias=list(r["vias"]))


def n_islands(R, n, cur):
    import exactroute as X
    ss = [s for s in cur["segments"] if s["net"] == n]
    vv = [v for v in cur["vias"] if v["net"] == n]
    return len([I for I in X.islands(R, n, ss, vv) if I.pads])


def prune_net(R, cur, n):
    import exactroute as X
    ss = [s for s in cur["segments"] if s["net"] == n]
    vv = [v for v in cur["vias"] if v["net"] == n]
    ks, kv = X.prune(R, n, ss, vv)
    cur["segments"] = [s for s in cur["segments"] if s["net"] != n] + list(ks)
    cur["vias"] = [v for v in cur["vias"] if v["net"] != n] + list(kv)


def rip(S, cur, n, mode):
    """rip net n's copper in cur (in place); returns a one-line description."""
    import exactroute as X
    R = S.R
    s0 = sum(1 for s in cur["segments"] if s["net"] == n) + sum(1 for v in cur["vias"] if v["net"] == n)
    if mode == "auto":
        viol = [v for v in S.judge(cur)["viol"] if n in (v[0], v[1])]
        mode = "viol" if viol else "none"
    if mode == "none":
        return "%s: nothing ripped (re-join only)" % n
    if mode == "all":
        cur["segments"] = [s for s in cur["segments"] if s["net"] != n]
        cur["vias"] = [v for v in cur["vias"] if v["net"] != n]
    elif mode == "viol":
        viol = [v for v in S.judge(cur)["viol"] if n in (v[0], v[1])]
        X.strip_net(R, cur, n, "local", viol)
    elif mode.startswith("box:"):
        B = shapely.box(*[float(x) for x in mode[4:].split(",")])
        cur["segments"] = [s for s in cur["segments"] if s["net"] != n or not B.intersects(_geom(s))]
        cur["vias"] = [v for v in cur["vias"] if v["net"] != n or not B.contains(Point(v["x"], v["y"]))]
        prune_net(R, cur, n)
    else:
        raise ValueError("--rip auto|none|all|viol|box:x0,y0,x1,y1")
    s1 = sum(1 for s in cur["segments"] if s["net"] == n) + sum(1 for v in cur["vias"] if v["net"] == n)
    return "%s: rip %s, %d of %d items ripped, %d islands" % (n, mode, s0 - s1, s0, n_islands(R, n, cur))


def soft_items(R, cur, n, w, nets, pen):
    out = []
    cn = R.clr(n)
    for s in cur["segments"]:
        if s["net"] in nets:
            cl = max(cn, R.clr(s["net"])) + w / 2 + s["w"] / 2
            out.append((s["layer"], tuple(s["a"]), tuple(s["b"]), cl, pen))
    for v in cur["vias"]:
        if v["net"] in nets:
            cl = max(cn, R.clr(v["net"])) + w / 2 + v["d"] / 2
            out.append((None, (v["x"], v["y"]), (v["x"], v["y"]), cl, pen))
    return out


def gap_box(R, cur, n, grow):
    """bbox of the closest gap between two pad islands of n in cur, grown."""
    import exactroute as X
    from shapely.ops import nearest_points
    ss = [s for s in cur["segments"] if s["net"] == n]
    vv = [v for v in cur["vias"] if v["net"] == n]
    geo = []
    for I in X.islands(R, n, ss, vv):
        if I.pads:
            geo.append(shapely.union_all([_geom(s) for s in I.segs] + [Point(v["x"], v["y"]) for v in I.vias] +
                                         [p["poly"] for p in I.pads]))
    best = None
    for i in range(len(geo)):
        for k in range(i + 1, len(geo)):
            d = geo[i].distance(geo[k])
            if best is None or d < best[0]:
                best = (d, i, k)
    if best is None:
        return None
    p, q = nearest_points(geo[best[1]], geo[best[2]])
    return (min(p.x, q.x) - grow, min(p.y, q.y) - grow, max(p.x, q.x) + grow, max(p.y, q.y) + grow)


def near_copper(cur, n, box, pad=3.0):
    B = shapely.box(*box).buffer(pad)
    return dict(segments=[s for s in cur["segments"] if s["net"] == n or B.intersects(_geom(s))],
                vias=[v for v in cur["vias"] if v["net"] == n or B.contains(Point(v["x"], v["y"]))])


def edge_soft(S, pen):
    """pour-aware (pour guard on): a track along the board edge cuts the pour strip between it and the edge
    (stranded islands): the band within EDGE_BAND mm of the outline costs `pen` per mm."""
    if not getattr(S, "pourguard", False):
        return []
    ol = S.R.g.outline
    rings = [ol.exterior] if hasattr(ol, "exterior") else [g_.exterior for g_ in ol.geoms]
    out = []
    for ring in rings:
        cs_ = list(ring.coords)
        for a_, b_ in zip(cs_, cs_[1:]):
            out.append((None, tuple(a_), tuple(b_), EDGE_BAND, pen))
    return out


def direct(S, cur, n, w, maxarea, log):
    """join n's islands with everything hard: gridless in the gap box (small free space), then the raster engine
    (bounded cells).  -> (segs, vias, engine) or None."""
    import exactroute as X
    import gridless
    R = S.R
    bx = gap_box(R, cur, n, 2.0)
    if bx is None:
        return [], [], "none"
    if (bx[2] - bx[0]) * (bx[3] - bx[1]) <= maxarea:
        t = near_copper(cur, n, bx, 8.0)
        k0, v0 = len(t["segments"]), len(t["vias"])
        bb = gridless.BOX_BIG
        gridless.BOX_BIG = 4.0
        try:
            ok = gridless.connect(R, t, n, w, bx, X.Work(), log, soft=edge_soft(S, 15.0))
        except MemoryError:
            ok = False
        finally:
            gridless.BOX_BIG = bb
        if ok is True:
            ns, nv = t["segments"][k0:], t["vias"][v0:]
            # only nearby copper was in its free space: check the path against the whole board
            if not conflicts(S, dict(segments=cur["segments"] + ns, vias=cur["vias"] + nv), n, ns, nv):
                return ns, nv, "gridless"
    t = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
    k0, v0 = len(t["segments"]), len(t["vias"])
    if X._connect_raster(R, t, n, w, bx, X.Work(), log, soft=edge_soft(S, 15.0)) is True:
        return t["segments"][k0:], t["vias"][v0:], "raster"
    return None


def coarse(S, cur, n, w, ripable, pen, cells, log):
    """the raster plan of n with the ripable nets soft, in a box ladder (gap box + 3 mm with the islands' bbox,
    then the board).  -> (segs, vias) or None."""
    import exactroute as X
    R = S.R
    hard_cur = dict(segments=[s for s in cur["segments"] if s["net"] not in ripable],
                    vias=[v for v in cur["vias"] if v["net"] not in ripable])
    k0, v0 = len(hard_cur["segments"]), len(hard_cur["vias"])
    soft = soft_items(R, cur, n, w, ripable, pen)
    soft += edge_soft(S, pen)
    gb = tuple(R.g.outline.bounds)
    bx = gap_box(R, cur, n, 1.0)
    mc = X.MAX_CELLS
    X.MAX_CELLS = cells
    try:
        for box in ([bx] if bx else []) + [gb]:
            t = dict(segments=list(hard_cur["segments"]), vias=list(hard_cur["vias"]))
            if X._connect_raster(R, t, n, w, box, X.Work(), log, soft=soft, vcost=3.0) is True:
                return t["segments"][k0:], t["vias"][v0:]
    finally:
        X.MAX_CELLS = mc
    return None


def corridor_of(segs, vias, c):
    gs = [_geom(s).buffer(c + s["w"] / 2, quad_segs=4) for s in segs] + [Point(v["x"], v["y"]).buffer(c + v["d"] / 2, quad_segs=4) for v in vias]
    return shapely.union_all(gs) if gs else None


def realise(S, cur, n, w, corr, drop, maxarea, log):
    """re-route n's islands inside the corridor polygon (gridless, then fine raster); the copper of the nets in drop
    is not an obstacle.  -> (segs, vias, engine) or None."""
    import exactroute as X
    import gridless
    R = S.R
    g = R.g
    near = corr.buffer(2.5)
    nb = near.bounds
    sub = dict(segments=[], vias=[])
    for s in cur["segments"]:
        if s["net"] == n or (s["net"] not in drop and near.intersects(_geom(s))):
            sub["segments"].append(s)
    for v in cur["vias"]:
        if v["net"] == n or (v["net"] not in drop and near.contains(Point(v["x"], v["y"]))):
            sub["vias"].append(v)
    G = shapely.box(*g.outline.bounds).buffer(5.0, join_style=2).difference(corr)
    own = [p["poly"].buffer(w + 0.05) for p in g.pads if p["net"] == n and p["kind"] != "npth" and p["poly"].intersects(corr)]
    if own:
        G = G.difference(shapely.union_all(own).intersection(corr.buffer(w / 2 + 1e-6)))
    hard = [(G, w / 2, [li]) for li in range(len(g.layers))]
    cb = corr.bounds
    area = (cb[2] - cb[0]) * (cb[3] - cb[1])
    tries = []
    if area <= maxarea:
        tries.append("gridless")
    tries.append("raster")
    for eng in tries:
        t = _copy(sub)
        k0, v0 = len(t["segments"]), len(t["vias"])
        try:
            if eng == "gridless":
                bb = gridless.BOX_BIG
                gridless.BOX_BIG = 3.0
                try:
                    ok = gridless.connect(R, t, n, w, cb, X.Work(), log, hard=hard)
                finally:
                    gridless.BOX_BIG = bb
            else:
                mc = X.MAX_CELLS
                X.MAX_CELLS = 250000
                try:
                    ok = X._connect_raster(R, t, n, w, cb, X.Work(), log, hard=hard)
                finally:
                    X.MAX_CELLS = mc
        except MemoryError:
            ok = False
        if ok is True:
            return t["segments"][k0:], t["vias"][v0:], eng
    return None


def conflicts(S, cur, n, segs, vias):
    """exact violations between n's new copper and other nets: {net: [viol tuples]}."""
    import exactroute as X
    R = S.R
    if not segs and not vias:
        return {}
    gs = [_geom(s) for s in segs] + [Point(v["x"], v["y"]) for v in vias]
    bx = shapely.union_all(gs).bounds
    viol = X.local_check(R, cur, {n}, bx)
    out = collections.defaultdict(list)
    for v in viol:
        m = v[1] if v[0] == n else v[0]
        if m and m != n:
            out[m].append(v)
    return out


class Ctx:
    def __init__(self, S, depth, pen, corr_w, cells, maxarea, deadline, tries, log):
        self.S, self.depth, self.pen, self.corr_w, self.cells = S, depth, pen, corr_w, cells
        self.maxarea, self.deadline, self.tries, self.log = maxarea, deadline, tries, log
        self.locked = set()
        self.rep = []
        self.partials = []          # (net, try, copper): top-level plans with a blocker left open (net-gain fallback)
        self.strip = "cut"
        self.child_best = {}        # net -> its best partial plan (a deeper level failed)
        cur = S.cur
        sig = {s["net"] for s in cur["segments"]} | {v["net"] for v in cur["vias"]} | set(S.pads_of)
        self.signal = {m for m in sig if m and m not in S.zone}


def join(ctx, cur, n, d):
    """re-join net n's islands in cur (a new copper dict is returned, cur is not changed) or None.  Direct exact join
    first; else the coarse plan with the ripable nets soft, corridor realisation, the blockers ripped locally and
    re-joined recursively (depth + 1); a blocker that cannot be re-joined becomes hard for n and n is planned again
    (at most ctx.tries plans per net)."""
    import exactroute as X
    S = ctx.S
    R = S.R
    ind = "  " * (d + 1)
    if n_islands(R, n, cur) <= 1:
        return cur
    w = S.net_w(n)
    r = direct(S, cur, n, w, ctx.maxarea, ctx.log)
    if r is not None:
        ns, nv, eng = r
        new = dict(segments=cur["segments"] + ns, vias=cur["vias"] + nv)
        line = "%s%s d%d: direct %s %.1f mm %d vias" % (ind, n, d, eng, sum(math.dist(s["a"], s["b"]) for s in ns), len(nv))
        if getattr(S, "pourguard", False) and S.pour_score(new) > S.pour_score(cur):
            ctx.rep.append(line + " - splits the pour (pour guard), planning instead")
        else:
            ctx.rep.append(line)
            return new
    if d >= ctx.depth:
        ctx.rep.append("%s%s d%d: no direct join (depth limit)" % (ind, n, d))
        return None
    hardset = set()
    partial = []
    for attempt in range(ctx.tries):
        if time.time() > ctx.deadline:
            ctx.rep.append("%s%s d%d: budget spent" % (ind, n, d))
            break
        ripable = ctx.signal - ctx.locked - hardset - {n}
        c = coarse(S, cur, n, w, ripable, ctx.pen, ctx.cells, ctx.log)
        if c is None:
            ctx.rep.append("%s%s d%d: no coarse path (ripable %d, hard %s)" % (ind, n, d, len(ripable), ",".join(sorted(hardset)) or "-"))
            break
        cs, cv = c
        clen = sum(math.dist(s["a"], s["b"]) for s in cs)
        cur_c = dict(segments=cur["segments"] + cs, vias=cur["vias"] + cv)
        hits = set(conflicts(S, cur_c, n, cs, cv)) & ripable
        corr = corridor_of(cs, cv, ctx.corr_w)
        r = realise(S, cur, n, w, corr, hits, ctx.maxarea, ctx.log) if corr is not None else None
        ns, nv, eng = (cs, cv, "coarse") if r is None else r
        new = dict(segments=cur["segments"] + ns, vias=cur["vias"] + nv)
        cf = conflicts(S, new, n, ns, nv)
        if any(m not in ripable for m in cf):           # realised copper hit a hard net: keep the coarse copper
            ns, nv, eng = cs, cv, "coarse"
            new = dict(segments=cur["segments"] + ns, vias=cur["vias"] + nv)
            cf = conflicts(S, new, n, ns, nv)
        blockers = sorted(m for m in cf if m in ripable)
        for m in blockers:
            if ctx.strip == "cut":
                strip_cut(S, new, m, n, ns, nv)
            else:
                X.strip_net(R, new, m, "local", cf[m])
        ctx.rep.append("%s%s d%d try %d: coarse %.1f mm %d vias -> %s %.1f mm %d vias; blockers %s" % (
            ind, n, d, attempt, clen, len(cv), eng, sum(math.dist(s["a"], s["b"]) for s in ns), len(nv), ",".join(blockers) or "-"))
        saved = set(ctx.locked)
        ctx.locked |= {n} | set(blockers)
        ok = True
        for m in blockers:
            r2 = join(ctx, new, m, d + 1)
            if r2 is None:
                ok = False
                hardset.add(m)
                # keep going with the blocker's best partial plan (or its stripped copper): the partial plan is a
                # net-gain fallback (a re-joined net also joins its other islands: it may close other opens)
                new = ctx.child_best.pop(m, new)
                continue
            new = r2
            if ctx.strip == "cut":
                prune_net(R, new, m)
        ctx.locked = saved
        if ok:
            return new
        partial.append((n, attempt, new))
    if partial:
        bp = min(partial, key=lambda x: board_score(ctx, x[2]))
        if d == 0:
            ctx.partials = partial
        else:
            ctx.child_best[n] = bp[2]
    return None


def strip_cut(S, cur, m, n, ns, nv, margin=0.03):
    """cut net m's copper only where it violates n's new copper (ns, nv): each m segment loses the part inside n's
    clearance band on its layer, m vias in the band go; the stubs stay (the gap to re-join is just the crossing).
    In place."""
    R = S.R
    g = R.g
    cl = max(R.clr(n), R.clr(m)) + margin
    wm = max([s["w"] for s in cur["segments"] if s["net"] == m] or [R.DEFAULT_W])
    band = collections.defaultdict(list)
    allb = []
    for s in ns:
        G = _geom(s).buffer(s["w"] / 2 + cl + wm / 2, quad_segs=6)
        band[s["layer"]].append(G); allb.append((s["layer"], G))
    for v in nv:
        G = Point(v["x"], v["y"]).buffer(v["d"] / 2 + cl + wm / 2, quad_segs=6)
        for L in g.layers:
            band[L].append(G)
        allb.append((None, G))
    band = {L: shapely.union_all(gs) for L, gs in band.items()}
    out = []
    for s in cur["segments"]:
        if s["net"] != m or s["layer"] not in band or not band[s["layer"]].intersects(_geom(s)):
            out.append(s); continue
        rest = _geom(s).difference(band[s["layer"]])
        parts = [rest] if rest.geom_type == "LineString" else list(getattr(rest, "geoms", []))
        for P_ in parts:
            if P_.geom_type == "LineString" and P_.length > 1e-3:
                c = list(P_.coords)
                out.append(dict(s, a=[round(c[0][0], 6), round(c[0][1], 6)], b=[round(c[-1][0], 6), round(c[-1][1], 6)]))
    cur["segments"] = out
    # vias of m within reach of n's new copper (any layer)
    vb = []
    for s in ns:
        vb.append(_geom(s).buffer(s["w"] / 2 + cl, quad_segs=6))
    for v in nv:
        vb.append(Point(v["x"], v["y"]).buffer(v["d"] / 2 + cl, quad_segs=6))
    VB = shapely.union_all(vb) if vb else None
    cur["vias"] = [v for v in cur["vias"] if v["net"] != m or VB is None or
                   VB.distance(Point(v["x"], v["y"])) > v["d"] / 2 + 1e-6]


def board_score(ctx, c):
    S = ctx.S
    j = S.judge(c)
    pg = max(0, S.pour_score(c) - S.pour_score(S.cur)) if getattr(S, "pourguard", False) else 0
    return len(j["viol"]) + sum(j["opens"].values()) + pg


def plan_once(S, base, nets, rip_mode, depth, pen, corr_w, cells, maxarea, budget, log, tries=3):
    """rip the nets, then join them in order; the nets of one call are not locked against each other (a later net
    may rip an earlier one as a blocker, one level deeper).  If some stay open, the plan is repeated with the open
    nets first (sequential routing order), keep-best by open nets."""
    import exactroute as X
    ctx = Ctx(S, depth, pen, corr_w, cells, maxarea, time.time() + budget, tries, log)
    # a blocker is only re-joined to the state it had: islands that were already apart before this call (other
    # opens of that net) are hidden from its joins, so a blocker's re-plan does not take on its old opens
    skip = {}
    for m in S.judge(base)["opens"]:
        if m in nets:
            continue
        ss = [x for x in base["segments"] if x["net"] == m]
        vv = [x for x in base["vias"] if x["net"] == m]
        isl = sorted([I for I in X.islands(S.R, m, ss, vv) if I.pads], key=lambda I: -len(I.pads))
        skip[m] = {frozenset((p_["ref"], p_["num"]) for p_ in I.pads) for I in isl[1:]}
    isl0 = X.islands

    def islands(R_, net, segs, vias):
        out = isl0(R_, net, segs, vias)
        if net in skip:
            out = [I for I in out if not (I.pads and frozenset((p_["ref"], p_["num"]) for p_ in I.pads) in skip[net])]
        return out
    X.islands = islands
    try:
        return _plan(S, ctx, base, nets, rip_mode)
    finally:
        X.islands = isl0


def _plan(S, ctx, base, nets, rip_mode):
    ripped = _copy(base)
    for n in nets:
        ctx.rep.append("  " + rip(S, ripped, n, rip_mode))
    order = list(nets)
    seen = set()
    best = None
    while True:
        seen.add(tuple(order))
        ctx.locked = set()
        cur = _copy(ripped)
        if len(nets) > 1:
            ctx.rep.append("  order %s" % ",".join(order))
        for n in order:
            ctx.partials = []
            r = join(ctx, cur, n, 0)
            if r is None and ctx.partials:
                # every plan left a blocker open: take the partial plan with the best board score if it beats
                # leaving n open (it may close other opens: a re-joined net also joins its other islands)
                def sc(c):
                    return board_score(ctx, c)
                base_sc = sc(cur)
                bn, bt, bc = min(ctx.partials, key=lambda x: sc(x[2]))
                if sc(bc) < base_sc:
                    r = bc
                    ctx.rep.append("  %s: partial plan (try %d) taken: board score %d -> %d" % (n, bt, base_sc, sc(bc)))
            if r is None:
                ctx.rep.append("  %s: not re-joined" % n)
            else:
                cur = r
        still = [n for n in order if n_islands(S.R, n, cur) > 1]
        if best is None or len(still) < best[0]:
            best = (len(still), cur)
        nxt = still + [n for n in order if n not in still]
        if not still or len(nets) == 1 or time.time() > ctx.deadline or tuple(nxt) in seen:
            break
        order = nxt
    return best[1], ctx.rep


def replan(S, nets, rip_mode="auto", depth=2, pens=(4.0, 15.0, 60.0), corr_w=1.0, cells=300000, maxarea=400.0,
           budget=600.0, log=lambda s: None, tries=3):
    """-> (best candidate copper, report lines, judge of the best, its pen)."""
    best = None
    lines = []
    t0 = time.time()
    for pen in pens:
        if time.time() - t0 > budget:
            break
        cand, rep = plan_once(S, S.cur, nets, rip_mode, depth, pen, corr_w, cells, maxarea,
                              budget - (time.time() - t0), log, tries)
        j = S.judge(cand)
        u = sum(j["opens"].values())
        pg = 0
        if getattr(S, "pourguard", False):         # pour guard on: a candidate that splits the pour ranks lower
            pg = max(0, S.pour_score(cand) - S.pour_score(S.cur))
        key = (u + len(j["viol"]) + pg, u, len(cand["segments"]) + len(cand["vias"]))
        lines.append("pen %g: viol %d open %d%s (%.0fs)" % (pen, len(j["viol"]), u,
                                                       " pour +%d" % pg if getattr(S, "pourguard", False) else "", time.time() - t0))
        lines += rep
        if best is None or key < best[0]:
            best = (key, cand, j, pen)
        if u == 0 and not j["viol"]:
            break
    return best[1], lines, best[2], best[3]
