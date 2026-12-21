"""pnr/bgaplan.py - BGA escape as a joint cluster plan (ideas100 I105).

The I102 cluster plan (pnr/clusterplan.py) with per-ball escape columns built for a fine-pitch BGA:

* escape candidates per ball (exact, legal against the fixed copper):
  - via-in-pad: a via of the smallest board via size at the ball centre (KiCad 9 has no rule against a via over its
    own pad; reproduced on test board T, i105_scripts/repro_vip.py);
  - dog-bone: a stub from the ball to a legal medial via site (pnr/viasites) of each board via size within reach;
  - same-layer exit: no via, the join leaves on the ball's layer (between the balls at exact clearance).
* each escape is joined to the rest of the net by the gridless engine with the board's smallest via (the router's
  setup via, 0.6 / 0.3 on test board T, does not fit under a 0.8 mm-pitch array), checked exactly;
* the columns go into clusterplan's pool, exact pairwise conflicts and the HiGHS MILP pick a conflict-free set.

Entry: plan(S, box, nets=None, ...) -> (copper, report lines, info) like clusterplan.plan.
"""
import contextlib, math, time

import shapely
from shapely.geometry import LineString, Point

import clusterplan as CP


def board_vias(S):
    """[(d, drill)] the board's rules allow (pnr/viasites.Fixed.via_sizes), smallest first."""
    F = _fixed(S)
    return sorted(F.via_sizes(), key=lambda v: (v[0], v[1]))


def _fixed(S):
    import viasites
    if not hasattr(S, "_vf"):
        S._vf = viasites.Fixed(S.R.g.bd, S.su)
    return S._vf


@contextlib.contextmanager
def via_size(R, d, drill):
    """the gridless / raster engines place R.VIA_D / R.VIA_DRILL vias: set them for the duration."""
    old = R.VIA_D, R.VIA_DRILL
    R.VIA_D, R.VIA_DRILL = float(d), float(drill)
    try:
        yield
    finally:
        R.VIA_D, R.VIA_DRILL = old


def _load_extra(S, base, n, box):
    F = _fixed(S)
    F.extra = []
    B = shapely.box(*box).buffer(1.0)
    for s in base["segments"]:
        if s["net"] != n and B.intersects(CP._geom(s)):
            F.add_track([tuple(s["a"]), tuple(s["b"])], s["w"], s["layer"], s["net"])
    for v in base["vias"]:
        if v["net"] != n and B.contains(Point(v["x"], v["y"])):
            F.add_via(v["x"], v["y"], v["d"], v["drill"], v["net"])
    return F


def ball_escapes(S, base, n, pad, reach=0.9, k=4, spread=0.2, sizes=None):
    """escape candidates of one ball against base: [dict(kind, segs, vias, cost)], cheapest first.  Each is exactly
    legal against base (local_check)."""
    import exactroute as X
    R = S.R
    w = S.net_w(n)
    c = pad["poly"].centroid
    L = R.g.layers[sorted(pad["layers"])[0]]
    sizes = sizes or board_vias(S)
    out = [dict(kind="exit", segs=[], vias=[], cost=0.0, size=None)]

    def legal(segs, vias):
        t = dict(segments=base["segments"] + segs, vias=base["vias"] + vias)
        gs = [CP._geom(s) for s in segs] + [Point(v["x"], v["y"]) for v in vias]
        bx = shapely.union_all(gs).buffer(0.7).bounds
        return not X.local_check(R, t, {n}, bx)
    for d, dr in sizes:
        v = dict(net=n, x=round(c.x, 6), y=round(c.y, 6), d=d, drill=dr)
        if legal([], [v]):
            out.append(dict(kind="vip%.1f" % d, segs=[], vias=[v], cost=0.2, size=(d, dr)))
    box = (c.x - reach, c.y - reach, c.x + reach, c.y + reach)
    F = _load_extra(S, base, n, box)
    try:
        for d, dr in sizes:
            P = F.sites(F.probe_via(d, dr), net=n, box=box)
            pts = sorted((math.hypot(x - c.x, y - c.y), x, y) for x, y, sl in P
                         if sl >= 0.0 and math.hypot(x - c.x, y - c.y) <= reach)
            got = []
            for dist, x, y in pts:
                if any(math.hypot(x - a, y - b) < spread for a, b in got):
                    continue
                if pad["poly"].contains(Point(x, y)):
                    continue                       # covered by via-in-pad
                segs = [dict(net=n, layer=L, w=w, a=[round(c.x, 6), round(c.y, 6)], b=[round(x, 6), round(y, 6)])]
                vias = [dict(net=n, x=round(x, 6), y=round(y, 6), d=d, drill=dr)]
                if legal(segs, vias):
                    got.append((x, y))
                    out.append(dict(kind="dog%.1f" % d, segs=segs, vias=vias, cost=dist + 0.1 * d, size=(d, dr)))
                if len(got) >= k:
                    break
    finally:
        F.extra = []
    return out


def escape_join(S, base, n, pad, cand, soft=(), box_big=4.0, rb=None, engine="gridless", raster_fallback=True):
    """the net joined from an escape candidate: base + the candidate's copper, gridless join with the smallest
    board via.  -> (segs, vias) of the candidate + join, cleaned to the padded islands, or None"""
    d, dr = board_vias(S)[0]
    t = CP._copy(base)
    t["segments"] += cand["segs"]
    t["vias"] += cand["vias"]
    w = S.net_w(n)
    if rb is None:
        import exactroute as X
        own = [CP._geom(s) for s in base["segments"] if s["net"] == n] + [p["poly"] for p in S.pads_of[n]]
        rb = X._bbox(own)
    with via_size(S.R, d, dr):
        r = CP.route_alt(S, t, n, w, rb, soft=soft, box_big=box_big, engine=engine)
        if r is None and engine == "gridless" and raster_fallback:
            # long fan-outs: the gridless search runs out of expansions where the raster engine still finds a path
            r = CP.route_alt(S, t, n, w, rb, soft=soft, box_big=box_big, engine="raster")
    if r is None:
        return None
    col_s, col_v = list(cand["segs"]) + list(r[0]), list(cand["vias"]) + list(r[1])
    own_s = [s for s in base["segments"] if s["net"] == n]
    own_v = [v for v in base["vias"] if v["net"] == n]
    ks, kv = CP.padded(S.R, n, own_s + col_s, own_v + col_v)
    ids = {id(x) for x in ks} | {id(x) for x in kv}
    if any(id(v) not in ids for v in cand["vias"]):
        return None
    return [s for s in col_s if id(s) in ids], [v for v in col_v if id(v) in ids]


def pin_exits(S, ripped, n, pad, rb, per_kind=2, log=None):
    """clusterplan pin_exits hook: escape columns of one ball, [(tag, (segs, vias))].  The join of a via escape is
    charged strongly on the ball's layer (it leaves through the via: else the via dangles); the same-layer exit is
    charged on the other layers (it leaves between the balls)."""
    if pad["ref"] not in getattr(S, "_bga_refs", (pad["ref"],)):
        return []
    L = S.R.g.layers[sorted(pad["layers"])[0]]
    cands = ball_escapes(S, ripped, n, pad)
    seen = {}
    out = []
    for c in cands:
        kk = c["kind"][:3]
        if seen.get(kk, 0) >= per_kind:
            continue
        if c["kind"] == "exit":
            soft = [x for Lq in S.R.g.layers if Lq != L for x in CP.layer_soft(S, rb, Lq, CP.LAYER_PEN_STRONG)]
        else:
            soft = CP.layer_soft(S, rb, L, CP.LAYER_PEN_STRONG)
        r = escape_join(S, ripped, n, pad, c, soft=soft, rb=rb)
        if r is not None:
            seen[kk] = seen.get(kk, 0) + 1
            tag = c["kind"] + ("@%.2f,%.2f" % (c["vias"][0]["x"], c["vias"][0]["y"]) if c["vias"] else "")
            out.append((tag, r))
    if log:
        log("      ball %s-%s %s: candidates %s -> joined %d" % (pad["ref"], pad["num"], n,
            ",".join(c["kind"] for c in cands), len(out)))
    return out


def piece_pads(S, z, segs, vias):
    """pads of pour net z that the piece's copper touches."""
    out = []
    g = S.R.g
    for p in S.pads_of.get(z, []):
        Ls = {g.layers[l] for l in p["layers"]} if p["layers"] and isinstance(next(iter(p["layers"])), int) else set(p["layers"])
        hit = False
        for s in segs:
            if s["layer"] in Ls and p["poly"].distance(CP._geom(s)) <= s["w"] / 2 + 1e-6:
                hit = True
                break
        if not hit:
            for v in vias:
                if p["poly"].distance(Point(v["x"], v["y"])) <= v["d"] / 2 + 1e-6:
                    hit = True
                    break
        if hit:
            out.append(p)
    return out


def pour_alts(S, ripped, pn, z, segs, vias, box, k=3, log=None):
    """clusterplan pour_alts hook: a pour piece (pour-net tracks / vias joining pads to the fill) replaced by a direct
    escape of each of its pads (via-in-pad or dog-bone via: the via lands in the pour-layer fill).  A column is kept only
    if the fill-model pour score of the board with it (instead of the piece) does not grow."""
    pads = [p for p in piece_pads(S, z, segs, vias) if p["kind"] == "smd" and len(p["layers"]) == 1]
    if not pads:
        return []
    # the piece in S.cur, matched by value
    key = lambda s: (s["layer"], tuple(s["a"]), tuple(s["b"]))
    sk = {key(s) for s in segs}
    vk = {(v["x"], v["y"]) for v in vias}
    rest = dict(segments=[s for s in S.cur["segments"] if not (s["net"] == z and key(s) in sk)],
                vias=[v for v in S.cur["vias"] if not (v["net"] == z and (v["x"], v["y"]) in vk)])
    p0 = S.pour_score(S.cur)
    per = []
    for p in pads:
        c = [x for x in ball_escapes(S, ripped, z, p) if x["kind"] != "exit"]
        per.append(c)
    out = []
    for i in range(k):
        cs, cv = [], []
        for c in per:
            if c:
                x = c[min(i, len(c) - 1)]
                cs += x["segs"]
                cv += x["vias"]
        if not cv:
            continue
        # the chosen escapes must not violate each other (same net: only via-via of one net, which KiCad allows)
        trial = dict(segments=rest["segments"] + cs, vias=rest["vias"] + cv)
        p1 = S.pour_score(trial)
        if log:
            log("    pour alt %s #%d: %d vias, pour %d -> %d" % (pn, i, len(cv), p0, p1))
        if p1 <= p0:
            out.append(("esc%d" % i, (cs, cv)))
    return out + pour_reroutes(S, ripped, pn, z, segs, vias, box, log=log)


@contextlib.contextmanager
def only_pads(z, keep):
    """exactroute.net_pads of pour net z restricted to the pads in keep ((ref, num)): a join of net z then joins only
    the islands holding those pads (the pour net has dozens of islands board-wide that the pour joins anyway)."""
    import exactroute as X
    old = X.net_pads

    def np_(R, net):
        ps = old(R, net)
        return [p for p in ps if (p["ref"], p["num"]) in keep] if net == z else ps
    X.net_pads = np_
    try:
        yield
    finally:
        X.net_pads = old


def pour_reroutes(S, ripped, pn, z, segs, vias, box, log=None):
    """a pour piece re-routed: the pads it joins, joined again by the gridless engine (restricted to those pads) under
    a few layer preferences; kept if the fill-model pour score of the board with it does not grow."""
    pads = piece_pads(S, z, segs, vias)
    if len(pads) < 2:
        return []
    keep = {(p["ref"], p["num"]) for p in pads}
    key = lambda s: (s["layer"], tuple(s["a"]), tuple(s["b"]))
    sk = {key(s) for s in segs}
    vk = {(v["x"], v["y"]) for v in vias}
    rest = dict(segments=[s for s in S.cur["segments"] if not (s["net"] == z and key(s) in sk)],
                vias=[v for v in S.cur["vias"] if not (v["net"] == z and (v["x"], v["y"]) in vk)])
    p0 = S.pour_score(S.cur)
    w = max(s["w"] for s in segs) if segs else S.net_w(z)
    rb = (box[0] - 1.0, box[1] - 1.0, box[2] + 1.0, box[3] + 1.0)
    out = []
    variants = [("free", ())] + [("avoid " + L, CP.layer_soft(S, rb, L, CP.LAYER_PEN_STRONG)) for L in S.R.g.layers]
    for tg, sf in variants:
        with only_pads(z, keep):
            r = CP.route_alt(S, ripped, z, w, rb, soft=sf)
        if r is None:
            continue
        trial = dict(segments=rest["segments"] + list(r[0]), vias=rest["vias"] + list(r[1]))
        p1 = S.pour_score(trial)
        if log:
            log("    pour reroute %s %s: %d segs %d vias, pour %d -> %d" % (pn, tg, len(r[0]), len(r[1]), p0, p1))
        if p1 <= p0:
            out.append(("rr " + tg, r))
    return out
