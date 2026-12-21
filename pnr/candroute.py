"""candroute.py - candidate-route generator and exact pairwise conflict matrix (ideas100 INF-D, built by I012).

Nothing imports this module by default.  It serves window solvers that pick one route per net from a pool:

  Pool(R, fixed, connect_fn)       a per-window pool of exact gridless candidate routes per net
    .generate(net, box, stage)     routes net against the fixed copper (hard) under diverse soft biases
                                   (via cost, layer preference, penalised re-routing away from the net's earlier
                                   candidates = a different homotopy, avoidance of other nets' candidates) and keeps
                                   the geometrically distinct ones
    .add_route(net, extra, soft, tag)  one more candidate against fixed + extra copper (pricing / repair columns)
  conflicts(R, cands)              exact pairwise conflict matrix between candidates of different nets:
                                   {(i, j): number of violating item pairs} (geomcheck's rules: track / via clearance
                                   by net class, via drill hole clearance, hole-to-hole)

A candidate is dict(net, segs, vias, length, nvia, tag, key).  Candidates are routed hard against the fixed copper
only, so a set of candidates with no pairwise conflict is exactly legal against each other; against the fixed copper
they are as legal as the gridless engine (the caller's judge confirms).

connect_fn(cur, net, soft, vcost) -> True / False must route `net` in `cur` (appending its copper) - the caller
supplies it (region confinement, sentinel pads, ...).  A space cache keyed on the fixed copper makes the repeated
searches of one net against the same fixed copper cheap (gridless._space is wrapped while generating).
"""
import contextlib, math

import shapely
from shapely.geometry import LineString, Point

EPS = 2e-4              # geomcheck tolerance


def _key(segs, vias):
    s = sorted((x["layer"], round(min(x["a"][0], x["b"][0]), 3), round(min(x["a"][1], x["b"][1]), 3),
                round(max(x["a"][0], x["b"][0]), 3), round(max(x["a"][1], x["b"][1]), 3)) for x in segs)
    v = sorted((round(x["x"], 3), round(x["y"], 3)) for x in vias)
    return (tuple(s), tuple(v))


def _geom(s):
    a, b = tuple(s["a"]), tuple(s["b"])
    return LineString([a, b]) if a != b else Point(a)


@contextlib.contextmanager
def cached_space(cache, tag):
    """while active, gridless spaces built for (tag, net, box, w) are reused (hard obstacles included: the caller
    guarantees they depend only on the net)."""
    import gridless
    orig = gridless._space

    def _space(R, others, net, w, bx, hard, c):
        if tag is None:
            return orig(R, others, net, w, bx, hard, c)
        k = (tag, net, bx, round(w, 6))
        if k not in cache:
            cache[k] = orig(R, others, net, w, bx, hard, None)
        return cache[k]
    gridless._space = _space
    try:
        yield
    finally:
        gridless._space = orig


class Pool:
    def __init__(self, R, fixed, connect_fn, widths):
        self.R = R
        self.fixed = fixed
        self.connect = connect_fn
        self.widths = widths
        self.cands = []             # all candidates (global index = position)
        self.by_net = {}
        self.keys = set()
        self.by_key = {}
        self.space_cache = {}
        self.calls = 0
        self.fails = 0

    def _route(self, net, extra=None, soft=(), vcost=3.0, tag="", cache_tag="fixed", dup_ok=False):
        cur = dict(segments=list(self.fixed["segments"]), vias=list(self.fixed["vias"]))
        if extra:
            cur["segments"] += extra["segments"]; cur["vias"] += extra["vias"]
            cache_tag = None
        k0, v0 = len(cur["segments"]), len(cur["vias"])
        self.calls += 1
        with cached_space(self.space_cache, cache_tag):
            ok = self.connect(cur, net, soft, vcost)
        if ok is not True:
            self.fails += 1
            return None
        segs, vias = cur["segments"][k0:], cur["vias"][v0:]
        key = (net,) + _key(segs, vias)
        if key in self.keys:
            return self.by_key[key] if dup_ok else None
        self.keys.add(key)
        c = dict(net=net, segs=segs, vias=vias, length=sum(math.dist(s["a"], s["b"]) for s in segs),
                 nvia=len(vias), tag=tag, key=key, idx=len(self.cands))
        self.cands.append(c)
        self.by_net.setdefault(net, []).append(c)
        self.by_key[key] = c
        return c

    def add_route(self, net, extra=None, soft=(), vcost=3.0, tag="price", dup_ok=False):
        """one more candidate (None if it fails, or if it is a duplicate unless dup_ok: then the existing one)."""
        return self._route(net, extra=extra, soft=soft, vcost=vcost, tag=tag, dup_ok=dup_ok)

    def add_external(self, net, segs, vias, tag="ext"):
        """register a route computed elsewhere (e.g. a legal rip-up state) as a candidate; returns the candidate
        (the existing one if it is a duplicate)."""
        segs, vias = list(segs), list(vias)
        key = (net,) + _key(segs, vias)
        if key in self.keys:
            return self.by_key[key]
        self.keys.add(key)
        c = dict(net=net, segs=segs, vias=vias, length=sum(math.dist(s["a"], s["b"]) for s in segs),
                 nvia=len(vias), tag=tag, key=key, idx=len(self.cands))
        self.cands.append(c)
        self.by_net.setdefault(net, []).append(c)
        self.by_key[key] = c
        return c

    def corridor(self, c, pen, grow=0.0):
        """soft items covering candidate c's copper (an item of net n is penalised where a track of n would clash)."""
        R = self.R
        out = []
        for s in c["segs"]:
            out.append((s["layer"], s["a"], s["b"], s["w"] / 2 + R.CLR_MAX + grow, pen))
        for v in c["vias"]:
            out.append((None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + R.CLR_MAX + grow, pen))
        return out

    def mesh(self, region_box, step):
        """waypoint mesh: tiny soft circles (negligible cost) on a step grid over the box.  Their vertices become extra
        nodes of the gridless tangent graph, so the search finds paths its own node set misses (via-site / waypoint
        variants)."""
        x0, y0, x1, y1 = region_box
        nx, ny = max(1, int((x1 - x0) / step)), max(1, int((y1 - y0) / step))
        D = min(0.1, step / 5)
        return [(None, (x0 + (i + 0.5) * (x1 - x0) / nx, y0 + (j + 0.5) * (y1 - y0) / ny),
                 (x0 + (i + 0.5) * (x1 - x0) / nx, y0 + (j + 0.5) * (y1 - y0) / ny), D, 0.01)
                for i in range(nx) for j in range(ny)]

    def generate(self, net, region_box, stage, k=8, others=(), stop=lambda: False):
        """more distinct candidates of net against the fixed copper (at most k in all), one stage of variants:
          0  plain, waypoint mesh 0.8 mm (and finer meshes while the net has no candidate)
          1  via cost (cheap / expensive), layer preference (each layer penalised in turn)
          2  penalised re-routing away from the net's own candidates (cumulative; other homotopy classes)
          3  avoidance of the other nets' candidates `others` (where they want to be)"""
        g = self.R.g
        cx, cy = (region_box[0] + region_box[2]) / 2, (region_box[1] + region_box[3]) / 2
        rad = math.hypot(region_box[2] - region_box[0], region_box[3] - region_box[1]) / 2 + 1.0
        w = self.widths[net]
        M = self.mesh(region_box, 0.8)
        have = lambda: len(self.by_net.get(net, []))
        got = []

        def run(soft, vc, name):
            if have() >= k or stop():
                return
            c = self._route(net, soft=soft, vcost=vc, tag=name)
            if c:
                got.append(c)
        if stage == 0:
            run((), 3.0, "plain")
            run(M, 3.0, "mesh0.8")
            for st in (0.5, 0.3):
                if not have():
                    run(self.mesh(region_box, st), 3.0, "mesh%g" % st)
        elif stage == 1:
            run(M, 0.6, "cheapvia")
            run(M, 12.0, "novia")
            for L in g.layers:
                run(M + [(L, (cx, cy), (cx, cy), rad, 1.5)], 1.5, "avoid_" + L)
        elif stage == 2:
            for pen in (2.0, 6.0, 20.0):
                if not have():
                    break
                run(M + [it for c in self.by_net[net] for it in self.corridor(c, pen, grow=w / 2)], 3.0, "away%g" % pen)
        elif stage == 3 and others:
            for pen in (1.0, 4.0):
                run(M + [it for c in others if c["net"] != net for it in self.corridor(c, pen, grow=w / 2)], 3.0,
                    "yield%g" % pen)
        return got


def _items(R, c):
    out = []
    allL = frozenset(R.g.layers)
    for s in c["segs"]:
        out.append((_geom(s), frozenset([s["layer"]]), s["w"] / 2, R.clr(c["net"]), None))
    for v in c["vias"]:
        out.append((Point(v["x"], v["y"]), allL, v["d"] / 2, R.clr(c["net"]), v["drill"] / 2))
    return out


def conflicts(R, cands, pairs_of=None):
    """exact conflicts between candidates of different nets: {(i, j): count} with i < j (indices into cands).
    pairs_of: optional set of candidate indices; only pairs with at least one of them are computed."""
    geoms, meta = [], []
    for ci, c in enumerate(cands):
        for it in _items(R, c):
            geoms.append(it[0]); meta.append((ci, c["net"]) + it[1:])
    if not geoms:
        return {}
    rmax = max(m[3] for m in meta)
    tree = shapely.STRtree(geoms)
    out = {}
    A, B = tree.query(geoms, predicate="dwithin", distance=R.CLR_MAX + 2 * rmax + R.HOLE_CLR + R.H2H + 0.01)
    for a, b in zip(A.tolist(), B.tolist()):
        if a >= b:
            continue
        ca, na, la, ra, cla, dra = meta[a]
        cb, nb, lb, rb, clb, drb = meta[b]
        if na == nb or ca == cb:
            continue
        if pairs_of is not None and ca not in pairs_of and cb not in pairs_of:
            continue
        d0 = geoms[a].distance(geoms[b])
        bad = False
        if la & lb and d0 - ra - rb < max(cla, clb) - EPS:
            bad = True
        if not bad and dra is not None and d0 - dra - rb < R.HOLE_CLR - EPS:
            bad = True
        if not bad and drb is not None and d0 - drb - ra < R.HOLE_CLR - EPS:
            bad = True
        if not bad and dra is not None and drb is not None and d0 - dra - drb < R.H2H - EPS:
            bad = True
        if bad:
            k = (min(ca, cb), max(ca, cb))
            out[k] = out.get(k, 0) + 1
    return out
