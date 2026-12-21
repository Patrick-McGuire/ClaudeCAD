"""tangle.py - topology enumeration for persistent local tangles, on exact free space (research round 3, idea R3-3;
research notes not included).

exactroute.py's ladder (rip chains, rip net, pair in both orders, cluster negotiation) only moves the nets that are in
violation.  Some tangles need room that other nets hold: on test board D the only escape of D9 uses D4's via site, and D4's
other escapes are blocked by nets outside the cluster.  This stage, run after the ladder on what is left:

  1. clusters the remaining signal violations (single link, CL_DIST); the core nets C are the signal nets in them;
  2. searches over RIP SETS S = C + a few OUTSIDE nets (signal nets whose copper is near the cluster), best first:
     outside nets are ranked by blocker evidence (a net whose copper, once removed, makes a net that failed to route
     reachable in its exact free space) and then by distance; sets grow from failures (blockers of the net that
     failed), at most MAX_RIP nets and MAX_SETS sets per cluster;
  3. for a rip set, strips every net (full rip; many-pad nets only their chains near the cluster, then a retry with
     them fully ripped), lifts the router's thermal-spoke reservations that the set's copper already crosses (they
     are not KiCad rules; the fill-model guard catches a new starved thermal), routes each net alone ("ideal"), then
     enumerates ORDERS (all for <= 3 nets, else a bounded deterministic list) and, per order, a small BEAM search over
     topology VARIANTS per net: yield (the later nets' ideal corridors are hard walls; normal and cheap vias), plain
     (those corridors soft), other layer (the net's ideal layer made costly), other side (its own ideal corridor made
     costly) and early layer change (cheap vias: "escape straight, stagger the vias").  Yield states are kept first;
  4. a finished state is accepted only as exactroute accepts a repair: geomcheck finds no violation involving a moved
     net, no moved net has more islands than before (pull.net_islands rules), the fill model predicts no more pour
     problems, and the board's total exact violations drop.

Work is charged to the deterministic clock (exactroute.connect / free_space do it); every order is sorted, so the
result is repeatable.  Budget: setup "tangle_min" (default 20, virtual minutes in deterministic mode); one cluster
may use at most CLUSTER_FRAC of it.

Opt-in: setup "exact_fix": "tangle" (or "tangle_fix": true together with "exact_fix").
"""
import collections, contextlib, itertools, math, time
import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point

import determ
import exactroute as X
import pull

CL_DIST = 1.5           # mm: violation points closer than this belong to one cluster
NEAR = 2.0              # mm: outside nets with copper this close to a cluster violation point are candidates
K_OUT = 8               # outside candidates per cluster
MAX_RIP = 5             # nets ripped together
MAX_SETS = 10           # rip sets tried per cluster
MAX_ORDERS = 8          # orders per rip set
CLUSTER_FRAC = 0.5       # share of the tangle budget one cluster may use
BEAM = 3                # partial states kept per net in an order
VIA_LOW = 0.6           # via cost of the "early layer change" variant
LAYER_PEN = 1.5         # extra cost per mm on the net's ideal layer ("other layer" variant)
SIDE_PEN = 3.0          # extra cost per mm in its own ideal corridor ("other side" variant)
VERB = X.VERB


# ---------------------------------------------------------------------------------------------- clusters
def clusters(viol, is_sig):
    """single-link clusters of the violation points that involve a signal net: [dict(nets, pts)]."""
    pts = [v for v in viol if is_sig(v[0]) or is_sig(v[1])]
    pts.sort(key=lambda v: (round(v[3], 3), round(v[4], 3), v[0] or "", v[1] or ""))   # None: a pad without net
    par = list(range(len(pts)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if math.hypot(pts[i][3] - pts[j][3], pts[i][4] - pts[j][4]) <= CL_DIST:
                par[f(j)] = f(i)
    groups = collections.OrderedDict()
    for i in range(len(pts)):
        groups.setdefault(f(i), []).append(pts[i])
    out = []
    for g in groups.values():
        nets = sorted({n for v in g for n in v[:2] if is_sig(n)})
        out.append(dict(nets=nets, pts=g))
    return out


def outside_candidates(R, route, cl, is_sig):
    """signal nets not in the cluster with copper within NEAR of a cluster point: [(distance, net)] nearest first."""
    P = [Point(v[3], v[4]) for v in cl["pts"]]
    core = set(cl["nets"])
    best = {}
    for s in route["segments"]:
        n = s["net"]
        if n in core or not is_sig(n):
            continue
        G = X._geom(s)
        d = min(G.distance(p) for p in P) - s["w"] / 2
        if d <= NEAR and d < best.get(n, 1e9):
            best[n] = d
    for v in route["vias"]:
        n = v["net"]
        if n in core or not is_sig(n):
            continue
        d = min(Point(v["x"], v["y"]).distance(p) for p in P) - v["d"] / 2
        if d <= NEAR and d < best.get(n, 1e9):
            best[n] = d
    return sorted(((round(d, 4), n) for n, d in best.items()))[:K_OUT]


# ---------------------------------------------------------------------------------------------- reachability
def _labels(free, vfree):
    from scipy import ndimage
    NL = free.shape[0]
    labs = []
    off = 0
    for l in range(NL):
        lab, n = ndimage.label(free[l], structure=np.ones((3, 3), int))
        labs.append(np.where(lab > 0, lab + off, 0)); off += n + 1
    par = np.arange(off + 1)

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    if NL > 1 and vfree.any():
        for row in np.unique(np.stack([labs[l][vfree > 0] for l in range(NL)], axis=1), axis=0):
            r0 = f(row[0])
            for x in row[1:]:
                if x and r0:
                    par[f(x)] = r0
    return labs, f


def connectable(R, cur, net, w, box_hint, drop=()):
    """necessary condition: are all of net's islands (its kept copper in cur) joined by its exact free space (turn
    limits ignored), with the copper of the nets in drop removed too?"""
    if getattr(R, "XENGINE", None) in ("gridless", "gridless_raster"):
        # setup exact_engine "gridless": the exact (polygon) free space, which enters zero-slack passages
        import gridless
        return gridless.connectable(R, cur, net, w, box_hint, drop=drop)
    g = R.g
    own_s = [s for s in cur["segments"] if s["net"] == net]
    own_v = [v for v in cur["vias"] if v["net"] == net]
    isl = [I for I in X.islands(R, net, own_s, own_v) if I.pads]
    if len(isl) <= 1:
        return True
    drop = set(drop)
    others = dict(segments=[s for s in cur["segments"] if s["net"] != net and s["net"] not in drop],
                  vias=[v for v in cur["vias"] if v["net"] != net and v["net"] not in drop])
    geoms = [p["poly"] for I in isl for p in I.pads] + [X._geom(s) for I in isl for s in I.segs]
    ib = X._bbox(geoms)
    bx = X._grow(X._union(box_hint, ib) if box_hint is not None else ib, 3.0)
    gb = g.outline.bounds
    bx = (max(bx[0], gb[0]), max(bx[1], gb[1]), min(bx[2], gb[2]), min(bx[3], gb[3]))
    area = (bx[2] - bx[0]) * (bx[3] - bx[1])
    h = math.ceil(max(X.H_MIN, math.sqrt(area / X.MAX_CELLS)) / 0.005) * 0.005
    ras, free, vfree = X.free_space(R, others, net, w, bx, h)
    labs, f = _labels(free, vfree)
    roots = []
    for I in isl:
        m = X.join_mask(R, ras, I, w) & free
        if not m.any():
            m = X.pad_fallback_mask(R, ras, I, free)
        roots.append({f(x) for l in range(ras.NL) for x in np.unique(labs[l][m[l] > 0]) if x})
    # islands sharing a free-space component are joined; all must end in one group
    par = list(range(len(isl)))

    def fi(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a in range(len(isl)):
        for b in range(a + 1, len(isl)):
            if roots[a] & roots[b]:
                par[fi(b)] = fi(a)
    return len({fi(a) for a in range(len(isl))}) == 1


def blockers(R, cur, net, w, hint, cands, log):
    """outside nets whose copper alone keeps net from being connectable in cur (single removal)."""
    out = []
    if connectable(R, cur, net, w, hint):
        VERB and log("      %s: connectable (the failure is turns / search, not a wall)" % net)
        return out
    for o in cands:
        if connectable(R, cur, net, w, hint, drop={o}):
            out.append(o)
    VERB and log("      blockers of %s: %s" % (net, out))
    return out


# ---------------------------------------------------------------------------------------------- one rip set
def _strip(R, cur, net, cl, viol, fullbig=False):
    """full rip of a small net; a many-pad net loses only its chains near the cluster (its violation points, or
    the points of its copper nearest the cluster's points), unless fullbig."""
    if fullbig or len(X.net_pads(R, net)) <= X.FULL_MAX_PADS:
        return X.strip_net(R, cur, net, "full", viol)
    vn = [v for v in viol if net in (v[0], v[1])]
    if not vn:
        geo = [X._geom(s) for s in cur["segments"] if s["net"] == net] + \
            [Point(v["x"], v["y"]) for v in cur["vias"] if v["net"] == net]
        if geo:
            G = shapely.GeometryCollection(geo)
            for v in cl["pts"]:
                q = shapely.ops.nearest_points(G, Point(v[3], v[4]))[0]
                vn.append((net, net, v[2], q.x, q.y, 0.0))
    return X.strip_net(R, cur, net, "local", vn)


def _orders(nets, first):
    """deterministic bounded list of orders: all permutations for <= 3 nets; else the base order, each net moved to
    the front, then the reverse."""
    base = list(first)
    if len(nets) <= 3:
        perms = sorted(itertools.permutations(base), key=lambda p: (sum(i != j for i, j in zip(p, base)), p))
        return [list(p) for p in perms][:MAX_ORDERS]
    out = [base]
    for n in base[1:]:
        out.append([n] + [m for m in base if m != n])
    out.append(base[::-1])
    seen, res = set(), []
    for o in out:
        if tuple(o) not in seen:
            seen.add(tuple(o)); res.append(o)
    return res[:MAX_ORDERS]


def _key(cur, nets):
    return tuple(sorted((s["net"], s["layer"], tuple(s["a"]), tuple(s["b"])) for s in cur["segments"] if s["net"] in nets)) + \
        tuple(sorted((v["net"], v["x"], v["y"]) for v in cur["vias"] if v["net"] in nets))


def _cost(cur, nets):
    return sum(math.dist(s["a"], s["b"]) for s in cur["segments"] if s["net"] in nets) + \
        X.VIA_MM * sum(1 for v in cur["vias"] if v["net"] in nets)


def spent_thermals(R, route, S):
    """thermal-spoke reservations (router regions, not KiCad rules) that the rip set's current copper already
    crosses: the reroute may cross them again (the fill-model guard rejects a new starved thermal).  Without this a
    pad can be walled in: test board M Q8.5 (BTS_DEN) sits behind a reservation its own track already crossed."""
    geo = [X._geom(s).buffer(s["w"] / 2) for s in route["segments"] if s["net"] in S] + \
        [Point(v["x"], v["y"]).buffer(v["d"] / 2) for v in route["vias"] if v["net"] in S]
    if not geo:
        return set()
    tree = shapely.STRtree(geo)
    out = set()
    for k, t in enumerate(getattr(R, "thermals", [])):
        if len(tree.query(t[0], predicate="intersects")):
            out.add(k)
    return out


@contextlib.contextmanager
def lifted(R, route, S, log):
    """thermal reservations the copper of S already crosses are lifted inside the block."""
    spent = spent_thermals(R, route, set(S))
    th0 = getattr(R, "thermals", [])
    if spent:
        VERB and log("    %d spent thermal reservations lifted" % len(spent))
        R.thermals = [t for k, t in enumerate(th0) if k not in spent]
    try:
        yield
    finally:
        if spent:
            R.thermals = th0


def solve_set(R, route, S, first, cl, viol, work, log, budget_end, validate, fullbig=False):
    """try to route the rip set S (ordered list `first` is the base order; call inside lifted()).  Returns (new
    route or None, failures [(net, state, hint)])."""
    cur0 = dict(segments=list(route["segments"]), vias=list(route["vias"]))
    widths = {n: X.net_width(R, route, n) for n in S}
    hints = {}
    for n in first:
        hints[n] = _strip(R, cur0, n, cl, viol, fullbig and any(n in v[:2] for v in cl["pts"]))
    # ideal routes: each net alone in the stripped copper (corridors, layer, side), and a per-net feasibility test
    ideal = {}
    for n in first:
        tmp = dict(segments=list(cur0["segments"]), vias=list(cur0["vias"]))
        n0s, n0v = len(tmp["segments"]), len(tmp["vias"])
        if not X.connect(R, tmp, n, widths[n], hints[n], work, log):
            VERB and log("    %s: %s cannot route alone" % ("+".join(first), n))
            return None, [(n, cur0, hints[n])]
        ideal[n] = (tmp["segments"][n0s:], tmp["vias"][n0v:])
    wmax = max(widths.values())
    fails = []
    tried_final = set()
    for order in _orders(S, first):
        if determ.now() > budget_end:
            break
        states = [(0.0, cur0)]
        failed = None
        for k, n in enumerate(order):
            later = order[k + 1:]
            cl_n = lambda m: max(R.clr(n), R.clr(m), R.CLR) + widths[n] / 2 + widths[m] / 2
            fut = [(s["layer"], s["a"], s["b"], cl_n(m)) for m in later for s in ideal[m][0]] + \
                  [(None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + cl_n(m) - widths[m] / 2)
                   for m in later for v in ideal[m][1]]
            lay = collections.Counter()
            for s in ideal[n][0]:
                lay[s["layer"]] += math.dist(s["a"], s["b"])
            main = sorted(lay, key=lambda l: (-lay[l], l))[0] if lay else None
            own = [(s["layer"], s["a"], s["b"], widths[n] + 2 * R.clr(n), SIDE_PEN) for s in ideal[n][0]]
            Ln = list(R.g.layers)
            hard = [(LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"]), cl_n(m), [Ln.index(s["layer"])])
                    for m in later for s in ideal[m][0]] +                    [(Point(v["x"], v["y"]), v["d"] / 2 + cl_n(m) - widths[m] / 2, list(range(len(Ln))))
                    for m in later for v in ideal[m][1]]
            variants = []
            if hard:
                variants.append(("yield", fut, X.VIA_MM, hard))       # the later nets' ideal corridors are walls
                variants.append(("yield-via", fut, VIA_LOW, hard))
            variants.append(("plain", fut, X.VIA_MM, ()))
            if main is not None:
                variants.append(("layer", fut + [(main, (0.0, 0.0), (0.0, 0.0), 1e4, LAYER_PEN)], X.VIA_MM, ()))
            variants.append(("side", fut + own, X.VIA_MM, ()))
            variants.append(("via", fut, VIA_LOW, ()))
            new = []
            seen = set()
            for c0, st in states:
                cache = {}
                for vn, soft, vc, hd in variants:
                    if determ.now() > budget_end:
                        break
                    tmp = dict(segments=list(st["segments"]), vias=list(st["vias"]))
                    if not X.connect(R, tmp, n, widths[n], hints[n], work, log, soft=soft, cache=cache, vcost=vc,
                                     hard=hd):
                        continue
                    kk = _key(tmp, {n})
                    if kk in seen:
                        continue
                    seen.add(kk)
                    new.append((c0 + _cost(tmp, {n}), vn, tmp))
            if not new:
                failed = (n, states[0][1], hints[n])
                break
            # states that leave the later nets' ideal corridors free first (else the cheapest, greedy states win)
            new.sort(key=lambda t: (not t[1].startswith("yield"), round(t[0], 4), t[1]))
            states = [(c, st) for c, _, st in new[:BEAM]]
        if failed is not None:
            VERB and log("    order %s: %s fails" % (">".join(order), failed[0]))
            fails.append(failed)
            continue
        for c, st in states:
            kk = _key(st, set(S))
            if kk in tried_final:
                continue
            tried_final.add(kk)
            ok, why = validate(st, S)
            VERB and log("    order %s: cost %.1f -> %s" % (">".join(order), c, why))
            if ok:
                return st, fails
    return None, fails


# ---------------------------------------------------------------------------------------------- driver
def run(R, route, su, viol, pour, p0, log=print, budget_min=None):
    """the tangle stage on exactroute's result: returns (route, violations, pour score, info)."""
    t_wall = time.time()
    v0 = determ.now()
    budget = 60.0 * float(budget_min if budget_min is not None else su.get("tangle_min", 20.0))
    is_sig = X.signal_nets(R)
    n0 = len(viol)
    work = X.Work()
    fixed = []
    tried = set()
    log("tangle: %d exact violations" % n0)

    def validate(new, S):
        nets = set(S)
        box = X.changed_box(route_[0], new, nets)
        vnew = X.local_check(R, new, nets, box)
        if vnew:
            return False, "%d violations, e.g. %s" % (len(vnew), vnew[:2])
        for n in sorted(nets):
            b0 = pull.net_islands(R, n, [s for s in route_[0]["segments"] if s["net"] == n],
                                  [v for v in route_[0]["vias"] if v["net"] == n])
            b1 = pull.net_islands(R, n, [s for s in new["segments"] if s["net"] == n],
                                  [v for v in new["vias"] if v["net"] == n])
            if b1 > max(b0, 1):
                return False, "islands %s" % n
        p1 = pour.score(new)
        new0 = new
        if p1 > p0_[0]:
            # I143 combined move: pourfix on the candidate's copper, judged with it (exactroute.Pour.reconnect)
            r2, p2 = pour.reconnect(new, p0_[0]) if hasattr(pour, "reconnect") else (None, None)
            if r2 is None:
                return False, "pour %d > %d" % (p1, p0_[0])
            new = r2
        vall = X.geomcheck.check(R, new)
        if len(vall) >= len(viol_[0]):
            return False, "total %d >= %d" % (len(vall), len(viol_[0]))
        if new is not new0:
            repl[id(new0)] = new
            log("  tangle: pour score %d > %d, reconnected by pour fix in the same move" % (p1, p0_[0]))
        return True, "ok"
    repl = {}                   # id(candidate route) -> the candidate + its pourfix reconnection (I143)
    route_ = [route]; viol_ = [viol]; p0_ = [p0]
    progress = True
    while progress and viol_[0] and determ.now() - v0 < budget:
        progress = False
        cls = clusters(viol_[0], is_sig)
        cls.sort(key=lambda c: (-len(c["pts"]), c["nets"]))
        for cl in cls:
            if determ.now() - v0 > budget:
                log("tangle: budget used")
                break
            ck = (tuple(cl["nets"]), tuple(sorted(((v[0], v[1], round(v[3], 1), round(v[4], 1)) for v in cl["pts"]), key=repr)))
            if ck in tried or not cl["nets"]:
                continue
            tried.add(ck)
            route = route_[0]
            cnt = collections.Counter(n for v in cl["pts"] for n in v[:2] if is_sig(n))
            core = sorted(cl["nets"], key=lambda n: (-cnt[n], n))
            cands = outside_candidates(R, route, cl, is_sig)
            dist = {n: d for d, n in cands}
            log("  tangle cluster %s (%d points near %.2f, %.2f): outside candidates %s" % (
                "+".join(core), len(cl["pts"]), cl["pts"][0][3], cl["pts"][0][4], [n for _, n in cands]))
            evidence = collections.Counter()
            big = any(len(X.net_pads(R, n)) > X.FULL_MAX_PADS for n in core)
            queue = [(tuple(core), False)]
            seen = {(frozenset(core), False)}
            nsets = 0
            solved = None
            cend = min(v0 + budget, determ.now() + CLUSTER_FRAC * budget)     # one cluster may not take it all
            while queue and nsets < MAX_SETS and determ.now() < cend:
                S, fb = queue.pop(0)
                S = list(S)
                nsets += 1
                first = core + [n for n in S if n not in core]
                VERB and log("    rip set %s%s" % ("+".join(first), " (many-pad nets fully ripped)" if fb else ""))
                with lifted(R, route, S, log):
                    new, fails = solve_set(R, route, S, first, cl, viol_[0], work, log, cend, validate, fb)
                    if new is not None:
                        solved = (S, first, new)
                        break
                    # grow the rip set: blockers of the nets that failed (in the failing state), then the nearest
                    done_b = set()
                    for (n, st, hint) in fails[:3]:
                        if n in done_b or determ.now() > cend:
                            continue
                        done_b.add(n)
                        out = [o for _, o in cands if o not in S]
                        for o in blockers(R, st, n, X.net_width(R, route, n), hint, out, log):
                            evidence[o] += 1
                if big and not fb and (frozenset(S), True) not in seen:
                    # a many-pad core net (power / enable tree) kept its far copper: retry with it fully ripped
                    seen.add((frozenset(S), True))
                    queue.append((tuple(S), True))
                if len(S) < MAX_RIP:
                    ext = [o for _, o in cands if o not in S]
                    ext.sort(key=lambda o: (-evidence[o], dist[o], o))
                    for o in ext[:3]:
                        T = (frozenset(S + [o]), fb)
                        if T not in seen:
                            seen.add(T)
                            queue.append((tuple(S + [o]), fb))
                    queue.sort(key=lambda T: (-sum(evidence[o] for o in T[0]), len(T[0]), T[1],
                                              sum(dist.get(o, 0.0) for o in T[0]), T[0]))
            if solved is None:
                log("  tangle cluster %s: not solved (%d rip sets, evidence %s)" % (
                    "+".join(core), nsets, dict(evidence)))
                continue
            S, first, new = solved
            new = repl.get(id(new), new)
            repl.clear()
            nets = set(S)
            vall = X.geomcheck.check(R, new)
            L0 = sum(math.dist(s["a"], s["b"]) for s in route["segments"] if s["net"] in nets)
            L1 = sum(math.dist(s["a"], s["b"]) for s in new["segments"] if s["net"] in nets)
            p1 = pour.score(new)
            log("  tangle fix %s: violations %d -> %d, length %.1f -> %.1f mm, vias %d -> %d" % (
                "+".join(first), len(viol_[0]), len(vall), L0, L1,
                sum(1 for v in route["vias"] if v["net"] in nets), sum(1 for v in new["vias"] if v["net"] in nets)))
            fixed.append(dict(nets=first, outside=[n for n in first if n not in core], L0=round(L0, 2),
                              L1=round(L1, 2)))
            route_[0], viol_[0], p0_[0] = new, vall, p1
            progress = True
            break           # clusters change: recluster
    info = dict(viol_before=n0, viol_after=len(viol_[0]), fixed=fixed, searches=work.searches,
                expansions=work.exp, raster_cells=work.cells, t_wall=round(time.time() - t_wall, 1),
                virtual_s=round(determ.now() - v0, 1) if determ.ON else None)
    log("tangle: %d -> %d exact violations, %d fixes, %d searches, %.0fs" % (
        n0, len(viol_[0]), len(fixed), work.searches, time.time() - t_wall))
    return route_[0], viol_[0], p0_[0], info
