"""pnr/clusterplan.py - joint layer / topology re-plan of a whole cluster (ideas100 I102).

Single-net re-plans (I100 `replan`) and via moves (I099) in a dense cluster only swap one open for another: the nets'
pin exits interleave and their layer / island assignments wall each other in.  Here every signal net with copper or
pads in a box is ripped inside the box together, and the cluster is re-planned jointly:

1. rip: each cluster net loses its copper that touches the box (netplan.rip box mode, dangling copper pruned); the
   rest of the board (all other nets, the cluster nets' copper outside the box, GND) is fixed.
2. columns: per net a pool of alternatives, each an exact copper set (gridless engine, raster fallback) that joins all
   of the net's islands against the fixed copper.  Diversity:
   - layer preference (a soft penalty on one layer over the whole box: F-first / B-first / free);
   - negotiation: the other nets' currently selected alternatives as soft corridors (penalty growing per round, plus a
     history cost on the corridors that were contested before) - the route a net takes when others push it;
   - compatible completion: the selected alternatives of the other nets as hard copper (a column that fits the
     current selection exactly, if one exists).
3. exact pairwise conflicts between alternatives of different nets: the geomcheck copper rules (track / via
   clearance per layer, drill-to-copper hole clearance, hole-to-hole).  Each alternative is legal against the fixed
   copper by construction (checked again), so a conflict-free choice is exactly legal.
4. selection: a MILP (scipy HiGHS): at most one alternative per net, no conflicting pair, minimise
   OPEN * (open nets) + length + VIA * vias.  The open nets of the selection drive the next round of columns.
5. the best selection (fewest opens, then cost) is assembled with the fixed copper and judged.

Entry: plan(S, box, nets=None, rounds=8, budget=900, log=print) -> (copper, report lines, info).
"""
import collections, hashlib, json, math, os, pickle, random, time

import numpy as np
import shapely
from shapely.geometry import LineString, Point

OPEN = 1000.0          # MILP cost of an open net
VIA = 1.5              # ... of a via (mm-equivalent)
LAYER_PEN = 2.0        # soft penalty per mm on the non-preferred layer (layer-preference columns)
ZDEAR = 1500.0          # MILP cost of dropping a pour-net piece that strands pour copper (fill model)
LAYER_PEN_STRONG = 25.0  # ... strong: escape to the other layer by vias wherever possible
POUR_ITEM = 1000.0     # MILP cost of one predicted pour item (fill model) a column adds (pour_linear): = an open


def _geom(s):
    return LineString([s["a"], s["b"]]) if tuple(s["a"]) != tuple(s["b"]) else Point(s["a"])


def _copy(r):
    return dict(segments=list(r["segments"]), vias=list(r["vias"]))


class Alt:
    __slots__ = ("net", "segs", "vias", "length", "key", "tag", "geo", "bounds", "opens")

    def __init__(self, net, segs, vias, tag, opens=0):
        self.net, self.segs, self.vias, self.tag, self.opens = net, list(segs), list(vias), tag, opens
        self.length = sum(math.dist(s["a"], s["b"]) for s in segs)
        k = sorted((s["layer"], round(s["a"][0], 3), round(s["a"][1], 3), round(s["b"][0], 3), round(s["b"][1], 3)) for s in segs)
        k += sorted(("v", round(v["x"], 3), round(v["y"], 3)) for v in vias)
        self.key = hashlib.md5(json.dumps([net, k]).encode()).hexdigest()
        self.geo = None
        gs = [_geom(s) for s in segs] + [Point(v["x"], v["y"]) for v in vias]
        self.bounds = shapely.union_all(gs).bounds if gs else None

    def cost(self):
        return OPEN * self.opens + self.length + VIA * len(self.vias)


def cluster_nets(S, box, cur=None):
    """signal nets (>= 2 pads, not a zone net) with copper or a pad in the box."""
    cur = cur or S.cur
    B = shapely.box(*box)
    out = set()
    for s in cur["segments"]:
        if B.intersects(_geom(s)):
            out.add(s["net"])
    for v in cur["vias"]:
        if B.contains(Point(v["x"], v["y"])):
            out.add(v["net"])
    for n, pads in S.pads_of.items():
        if any(B.intersects(p["poly"]) for p in pads):
            out.add(n)
    return sorted(n for n in out if n and n not in S.zone and len(S.pads_of.get(n, ())) >= 2)


# ---------------------------------------------------------------------------------------------- exact conflicts
class Rules:
    def __init__(self, R):
        self.R = R
        self.eps = float(R.su.get("drc_epsilon", 2e-4))
        self.margin = 0.0            # geomcheck's rule exactly (the judge the start copper passes)

    def items(self, a):
        if a.geo is None:
            R = self.R
            it = []
            for s in a.segs:
                it.append((_geom(s), s["layer"], s["w"] / 2, R.clr(a.net), None))
            for v in a.vias:
                it.append((Point(v["x"], v["y"]), None, v["d"] / 2, R.clr(a.net), v["drill"] / 2))
            a.geo = it
        return a.geo

    def conflict_items(self, a, b):
        """indices (into a.segs + a.vias, b.segs + b.vias) of the item pairs that violate (PathFinder history)."""
        out = []
        if a.net == b.net or a.bounds is None or b.bounds is None:
            return out
        R = self.R
        lim_h = R.HOLE_CLR - self.eps + self.margin
        for i, (G, L, r, cl, dr) in enumerate(self.items(a)):
            for k, (G2, L2, r2, cl2, dr2) in enumerate(self.items(b)):
                d0 = G.distance(G2)
                bad = (L is None or L2 is None or L == L2) and d0 - r - r2 < max(cl, cl2) - self.eps + self.margin
                bad = bad or (dr is not None and (d0 - dr - r2 < lim_h or (dr2 is not None and d0 - dr - dr2 < R.H2H - self.eps)))
                bad = bad or (dr2 is not None and d0 - dr2 - r < lim_h)
                if bad:
                    out.append((i, k))
        return out

    def conflict(self, a, b):
        if a.net == b.net or a.bounds is None or b.bounds is None:
            return False
        R = self.R
        reach = R.CLR_MAX + 1.0
        ab, bb = a.bounds, b.bounds
        if ab[0] > bb[2] + reach or bb[0] > ab[2] + reach or ab[1] > bb[3] + reach or bb[1] > ab[3] + reach:
            return False
        for G, L, r, cl, dr in self.items(a):
            for G2, L2, r2, cl2, dr2 in self.items(b):
                if L is not None and L2 is not None and L != L2:
                    pass
                else:
                    if G.distance(G2) - r - r2 < max(cl, cl2) - self.eps + self.margin:
                        return True
                if dr is not None:
                    d = G.distance(G2) - dr - r2
                    if d < R.HOLE_CLR - self.eps + self.margin:
                        return True
                    if dr2 is not None and G.distance(G2) - dr - dr2 < R.H2H - self.eps + self.margin:
                        return True
                if dr2 is not None and G2.distance(G) - dr2 - r < R.HOLE_CLR - self.eps + self.margin:
                    return True
        return False


# ---------------------------------------------------------------------------------------------- columns
EXTRA_SOFT = []         # (I106) soft items added to every column route of a plan (plan(extra_soft=...))
VCOST = None            # (I106) via cost override of the column routes (plan(vcost=...))


def route_alt(S, base, n, w, box, soft=(), engine="gridless", box_big=2.0, vcost=3.0):
    """one alternative of n: its islands joined in base (fixed copper + n's kept copper + extra hard copper) with the
    soft items; -> (segs, vias) or None.  The result is checked exactly against base."""
    import exactroute as X
    import gridless
    soft = list(soft) + EXTRA_SOFT
    if VCOST is not None:
        vcost = VCOST
    t = _copy(base)
    k0, v0 = len(t["segments"]), len(t["vias"])
    try:
        if engine == "gridless":
            bb = gridless.BOX_BIG
            gridless.BOX_BIG = box_big
            try:
                ok = gridless.connect(S.R, t, n, w, box, X.Work(), lambda s: None, soft=list(soft), vcost=vcost)
            finally:
                gridless.BOX_BIG = bb
        else:
            mc = X.MAX_CELLS
            X.MAX_CELLS = 200000
            try:
                ok = X._connect_raster(S.R, t, n, w, box, X.Work(), lambda s: None, soft=list(soft), vcost=vcost)
            finally:
                X.MAX_CELLS = mc
    except MemoryError:
        return None
    if ok is not True:
        return None
    ns, nv = t["segments"][k0:], t["vias"][v0:]
    gs = [_geom(s) for s in ns] + [Point(v["x"], v["y"]) for v in nv]
    if not gs:
        return ns, nv
    bx = shapely.union_all(gs).bounds
    if X.local_check(S.R, t, {n}, bx):
        return None
    return ns, nv


def padded(R, net, segs, vias):
    """the copper of net's islands that hold a pad (exactroute.prune would also drop a stub whose far end dangles,
    even when a new path tees into its middle: that broke the joined columns)."""
    import exactroute as X
    ks, kv = [], []
    for I in X.islands(R, net, segs, vias):
        if I.pads:
            ks += I.segs
            kv += I.vias
    return ks, kv


def repair_alt(S, hard, m, w, box, b, a):
    """column b of net m cut where it violates column a (netplan.strip_cut: only the clearance band of a's copper),
    then re-joined against hard (which must not hold m's column); dangling copper pruned.  -> (segs, vias) or None"""
    import exactroute as X
    import netplan as NP
    if b is None:
        return None
    stub = dict(segments=list(b.segs), vias=list(b.vias))
    NP.strip_cut(S, stub, m, a.net, a.segs, a.vias)
    base = _copy(hard)
    base["segments"] += stub["segments"]
    base["vias"] += stub["vias"]
    r = route_alt(S, base, m, w, box)
    if r is None:
        return None
    col_s = stub["segments"] + list(r[0])
    col_v = stub["vias"] + list(r[1])
    own_s = [s for s in hard["segments"] if s["net"] == m]
    own_v = [v for v in hard["vias"] if v["net"] == m]
    ks, kv = padded(S.R, m, own_s + col_s, own_v + col_v)
    ids = {id(x) for x in ks} | {id(x) for x in kv}
    return [s for s in col_s if id(s) in ids], [v for v in col_v if id(v) in ids]


def escape_sites(S, base, n, pad, k=4, rmax=1.4, spread=0.35):
    """legal via sites (pnr/viasites, exact slack against the board and base's copper of the other nets) within rmax of
    an SMD pad of n, nearest first, at least `spread` apart.  -> [(x, y)]"""
    import viasites
    if not hasattr(S, "_vf"):
        S._vf = viasites.Fixed(S.R.g.bd, S.su)
    F = S._vf
    F.extra = []
    c = pad["poly"].centroid
    box = (c.x - rmax, c.y - rmax, c.x + rmax, c.y + rmax)
    B = shapely.box(*box).buffer(1.0)
    for s in base["segments"]:
        if s["net"] != n and B.intersects(_geom(s)):
            F.add_track([tuple(s["a"]), tuple(s["b"])], s["w"], s["layer"], s["net"])
    for v in base["vias"]:
        if v["net"] != n and B.contains(Point(v["x"], v["y"])):
            F.add_via(v["x"], v["y"], v["d"], v["drill"], v["net"])
    try:
        P = F.sites(F.probe_via(S.R.VIA_D, S.R.VIA_DRILL), net=n, box=box)
    finally:
        F.extra = []
    pts = sorted(((math.hypot(x - c.x, y - c.y), x, y) for x, y, sl in P if sl >= 0.0 and
                  math.hypot(x - c.x, y - c.y) <= rmax and not pad["poly"].contains(Point(x, y))))
    out = []
    for d, x, y in pts:
        if all(math.hypot(x - a, y - b) >= spread for a, b in out):
            out.append((x, y))
        if len(out) >= k:
            break
    return out


def escape_alt(S, base, n, w, box, pad, site, soft=()):
    """a pin-exit column: a straight stub from the pad centre to a via at site on the pad's layer, then the net's
    islands joined (the via lets the join leave on the other layer).  -> (segs, vias) or None"""
    import exactroute as X
    g = S.R.g
    c = pad["poly"].centroid
    L = g.layers[sorted(pad["layers"])[0]]
    stub = dict(net=n, layer=L, w=w, a=[round(c.x, 6), round(c.y, 6)], b=[round(site[0], 6), round(site[1], 6)])
    via = dict(net=n, x=round(site[0], 6), y=round(site[1], 6), d=S.R.VIA_D, drill=S.R.VIA_DRILL)
    t = _copy(base)
    t["segments"].append(stub)
    t["vias"].append(via)
    bx = shapely.box(*_geom(stub).bounds).buffer(S.R.VIA_D).bounds
    if X.local_check(S.R, t, {n}, bx):
        return None
    r = route_alt(S, t, n, w, box, soft=soft)
    if r is None:
        return None
    col_s, col_v = [stub] + list(r[0]), [via] + list(r[1])
    own_s = [s for s in base["segments"] if s["net"] == n]
    own_v = [v for v in base["vias"] if v["net"] == n]
    ks, kv = padded(S.R, n, own_s + col_s, own_v + col_v)
    ids = {id(x) for x in ks} | {id(x) for x in kv}
    if id(via) not in ids:
        return None
    return [s for s in col_s if id(s) in ids], [v for v in col_v if id(v) in ids]


def _near_viol(S, base, z, segs, vias):
    """exact violations of the new pour-net items against base's copper near them (geomcheck)."""
    import geomcheck
    gs = [_geom(s) for s in segs] + [Point(v["x"], v["y"]) for v in vias]
    bx = shapely.union_all(gs).bounds
    B = shapely.box(*bx).buffer(S.R.CLR_MAX + 1.5)
    sub = dict(segments=[s for s in base["segments"] if B.intersects(_geom(s))] + list(segs),
               vias=[v for v in base["vias"] if B.contains(Point(v["x"], v["y"]))] + list(vias))
    near = shapely.box(*bx).buffer(S.R.CLR_MAX + 0.6)
    return [e for e in geomcheck.check(S.R, sub) if (e[0] == z or e[1] == z) and near.contains(Point(e[3], e[4]))]


def gnd_alts(S, base, z, pad, w, n_esc=4, spoke_len=(0.35, 0.7, 1.1), p2p=2.5):
    """pour-net join columns of one pad (I102 follow-up: the pour net as a cluster member): every way the pad can
    reach its fill / another own-net pad that is exactly legal against base:
      spoke   a straight track from the pad centre out of the pad in one of 8 directions (its end in the fill);
      esc     a stub to a via at a legal via site beside the pad (the via drops into the other layer's fill);
      p2p     a short octilinear track to another own-net pad on a shared layer (within p2p mm).
    Whether a column really joins the fill is decided by the caller (fill model).  -> [(segs, vias, tag)]"""
    import closeopens as CO
    g = S.R.g
    c = pad["poly"].centroid
    out = []
    lays = [g.layers[li] for li in sorted(pad["layers"]) if li < len(g.layers)]
    ref = "%s-%s" % (pad["ref"], pad["num"])
    bnd = pad["poly"].boundary
    for L in lays:
        for k in range(8):
            th = k * math.pi / 4
            dx, dy = math.cos(th), math.sin(th)
            ray = LineString([(c.x, c.y), (c.x + 6 * dx, c.y + 6 * dy)])
            hit = ray.intersection(bnd)
            if hit.is_empty:
                continue
            r0 = min(Point(c.x, c.y).distance(Point(q)) for q in
                     [pt for gg in getattr(hit, "geoms", [hit]) for pt in gg.coords])
            for l in spoke_len:
                e = (round(c.x + (r0 + l) * dx, 4), round(c.y + (r0 + l) * dy, 4))
                sg = [dict(net=z, layer=L, w=w, a=[round(c.x, 4), round(c.y, 4)], b=list(e))]
                if not _near_viol(S, base, z, sg, []):
                    out.append((sg, [], "gspoke %s %s %d %.2f" % (ref, L[:1], k, l)))
                    break               # the shortest legal spoke per direction
    if pad["kind"] == "smd" and len(lays) == 1:
        for site in escape_sites(S, base, z, pad, k=n_esc):
            sg = [dict(net=z, layer=lays[0], w=w, a=[round(c.x, 4), round(c.y, 4)], b=[round(site[0], 4), round(site[1], 4)])]
            vs = [dict(net=z, x=round(site[0], 4), y=round(site[1], 4), d=S.R.VIA_D, drill=S.R.VIA_DRILL)]
            if not _near_viol(S, base, z, sg, vs):
                out.append((sg, vs, "gesc %s @%.2f,%.2f" % (ref, site[0], site[1])))
    if p2p:
        for q in S.pads_of.get(z, []):
            if q is pad or (q["ref"], q["num"]) == (pad["ref"], pad["num"]):
                continue
            cq = q["poly"].centroid
            if math.hypot(cq.x - c.x, cq.y - c.y) > p2p:
                continue
            for L in lays:
                if g.layers.index(L) not in q["layers"]:
                    continue
                for path in CO._octi((round(c.x, 4), round(c.y, 4)), (round(cq.x, 4), round(cq.y, 4))):
                    sg = [dict(net=z, layer=L, w=w, a=list(a), b=list(b)) for a, b in zip(path[:-1], path[1:])
                          if math.dist(a, b) > 1e-4]
                    if sg and not _near_viol(S, base, z, sg, []):
                        out.append((sg, [], "gp2p %s-%s-%s %s" % (ref, q["ref"], q["num"], L[:1])))
                        break
    return out


def bridge_sets(S, wo, bc, target, starts=5, per_pair=2, max_set=4, pool_k=14):
    """sets of kbridge candidates (closeopens.kbridge_cands on the copper without a pour piece) that together restore
    the pour as well as the piece did (fill model score <= target): greedy, each set from a different first bridge
    (the best few by score), then the bridge that lowers the score most, up to max_set bridges.
    -> [(segs, vias, label)]"""
    import collections as C_
    k_ = C_.Counter()
    cs = []
    for lab, sg, vs, g_ in bc:
        if sg is None or k_[lab] >= per_pair:
            continue
        k_[lab] += 1
        cs.append((lab, sg, vs))
    if not cs:
        return []

    def sc(sel):
        return S.pour_score(dict(segments=wo["segments"] + [x for c in sel for x in c[1]],
                                 vias=wo["vias"] + [x for c in sel for x in c[2]]))
    first = sorted(((sc([c]), i) for i, c in enumerate(cs)))
    top = [cs[i] for _, i in first[:pool_k]]          # the greedy steps only try the best single members
    out, seen = [], set()
    for s0, i0 in first[:starts]:
        sel, cur = [cs[i0]], s0
        while cur > target and len(sel) < max_set:
            best = None
            for c in top:
                if c in sel or c[0] in {x[0] for x in sel}:
                    continue
                v = sc(sel + [c])
                if v < cur and (best is None or v < best[0]):
                    best = (v, c)
            if best is None:
                break
            cur = best[0]
            sel.append(best[1])
        key = tuple(sorted(c[0] + str(c[1][:1]) + str(c[2][:1]) for c in sel))
        if cur <= target and key not in seen:
            seen.add(key)
            out.append(([x for c in sel for x in c[1]], [x for c in sel for x in c[2]], "+".join(c[0] for c in sel)))
    return out


def soft_of(S, alts, n, w, pen):
    R = S.R
    out = []
    cn = R.clr(n)
    for a in alts:
        cl0 = max(cn, R.clr(a.net)) + w / 2
        for s in a.segs:
            out.append((s["layer"], tuple(s["a"]), tuple(s["b"]), cl0 + s["w"] / 2, pen))
        for v in a.vias:
            out.append((None, (v["x"], v["y"]), (v["x"], v["y"]), max(cl0 + v["d"] / 2, R.HOLE_CLR + v["drill"] / 2 + w / 2), pen))
    return out


def layer_soft(S, box, layer, pen):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = math.hypot(box[2] - box[0], box[3] - box[1]) / 2 + 3.0
    return [(layer, (cx, cy), (cx, cy), r, pen)]


# ---------------------------------------------------------------------------------------------- selection
def select(pool, nets, conf, none_cost=None, covers=(), extra=None):
    """MILP: at most one alternative per net, no conflicting pair; min OPEN * open + cost (a net with no alternative
    chosen costs none_cost[net], default OPEN).  covers: [(keep, demand, cost)] (pour pads of a multi-pad pour
    piece): cost is paid unless a column of net keep or a column of net demand is chosen.
    -> {net: Alt or None}"""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    cols = [(n, a) for n in nets for a in pool[n]]
    if not cols:
        return {n: None for n in nets}
    idx = {a.key: i for i, (n, a) in enumerate(cols)}
    nc = none_cost or {}
    covers = [cv for cv in covers if cv[0] in pool and cv[1] in pool]
    ex = extra or {}
    c = np.array([a.cost() + ex.get(a.key, 0.0) - nc.get(n, OPEN) for n, a in cols] + [cv[2] for cv in covers])
    nv = len(cols) + len(covers)
    rows = []
    for n in nets:
        if pool[n]:
            rows.append([idx[a.key] for a in pool[n]])
    pairs = [(idx[k1], idx[k2]) for (k1, k2) in conf if k1 in idx and k2 in idx]
    A = lil_matrix((len(rows) + len(pairs) + len(covers), nv))
    for r, ii in enumerate(rows):
        for i in ii:
            A[r, i] = 1
    for r, (i, k) in enumerate(pairs):
        A[len(rows) + r, i] = 1
        A[len(rows) + r, k] = 1
    r0 = len(rows) + len(pairs)
    for r, (kp, dm, _) in enumerate(covers):
        # a column of kp (the piece or a whole replacement) + a column of dm + slack >= 1
        for a in pool[kp] + pool[dm]:
            A[r0 + r, idx[a.key]] = -1
        A[r0 + r, len(cols) + r] = -1
    ub = np.array([1.0] * (len(rows) + len(pairs)) + [-1.0] * len(covers))
    integ = np.array([1] * len(cols) + [0] * len(covers))
    res = milp(c, constraints=[LinearConstraint(A.tocsr(), -np.inf, ub)], integrality=integ,
               bounds=Bounds(0, 1), options=dict(time_limit=60))
    sel = {n: None for n in nets}
    if res.x is None:
        return sel
    for i, (n, a) in enumerate(cols):
        if res.x[i] > 0.5:
            sel[n] = a
    return sel


def sel_cost(sel, none_cost=None, covers=(), extra=None):
    nc = none_cost or {}
    ex = extra or {}
    out = sum(nc.get(n, OPEN) if a is None else a.cost() + ex.get(a.key, 0.0) for n, a in sel.items())
    for kp, dm, cst in covers:
        a = sel.get(kp)
        if a is None and sel.get(dm) is None:
            out += cst
    return out


def sel_open(sel, none_cost=None, skip=()):
    nc = none_cost or {}
    return sum(round(nc.get(n, OPEN) / OPEN) if a is None else a.opens for n, a in sel.items() if n not in skip)


# ---------------------------------------------------------------------------------------------- driver
def rip_box(S, cur, nets, box, prune=True):
    """the cluster nets' copper touching the box removed.  prune=False (I106): the copper left outside the box is kept
    as it is (dangling stubs stay; the joins start at their ends) instead of being pruned back to the pads."""
    import netplan as NP
    cur = _copy(cur)
    lines = []
    if not prune:
        B = shapely.box(*box)
        ns = set(nets)
        cur["segments"] = [s for s in cur["segments"] if s["net"] not in ns or not B.intersects(_geom(s))]
        cur["vias"] = [v for v in cur["vias"] if v["net"] not in ns or not B.contains(Point(v["x"], v["y"]))]
        return cur, ["%d nets ripped in the box (no prune)" % len(nets)]
    for n in nets:
        lines.append(NP.rip(S, cur, n, "box:%s" % ",".join("%g" % x for x in box)))
    return cur, lines


def plan(S, box, nets=None, rounds=8, budget=900.0, log=print, seed=0, route_box=None, keep=None, push_k=2, cache=None, pf=True, pf_hist=1.0, negotiate=True, escapes=4, zdrop=200.0, push_depth=2, pour_polish=True, pin_exits=None, esc_nets=None, r0_variants=None, pour_alts=None, gnd_member=False, gnd_lazy=2, gnd_box=1.0, push_deep=None, gnd_starts=5, cache_recheck=False, pour_linear=False, bundle_alts=None, prune=True, extra_soft=None, vcost=None):
    """joint re-plan of the cluster in box.  nets: the cluster nets (default: cluster_nets).  keep: nets of the box
    that stay fixed.  bundle_alts (I106): fn(S, ripped, box, rb, start_cols, log) -> [(tag, {net: (segs, vias)})]
    whole-bundle alternatives (pnr/busplan.py), added after round 0.  -> (copper, report lines, info)"""
    global EXTRA_SOFT, VCOST
    es0, vc0 = EXTRA_SOFT, VCOST
    EXTRA_SOFT, VCOST = list(extra_soft or []), vcost
    try:
        return _plan(S, box, nets, rounds, budget, log, seed, route_box, keep, push_k, cache, pf, pf_hist, negotiate,
                     escapes, zdrop, push_depth, pour_polish, pin_exits, esc_nets, r0_variants, pour_alts, bundle_alts, prune,
                     gnd_member=gnd_member, gnd_lazy=gnd_lazy, gnd_box=gnd_box, push_deep=push_deep, gnd_starts=gnd_starts,
                     cache_recheck=cache_recheck, pour_linear=pour_linear)
    finally:
        EXTRA_SOFT, VCOST = es0, vc0


def _plan(S, box, nets, rounds, budget, log, seed, route_box, keep, push_k, cache, pf, pf_hist, negotiate, escapes, zdrop,
          push_depth, pour_polish, pin_exits, esc_nets, r0_variants, pour_alts, bundle_alts, prune,
          gnd_member=False, gnd_lazy=2, gnd_box=1.0, push_deep=None, gnd_starts=5, cache_recheck=False, pour_linear=False):
    import netplan as NP
    t0 = time.time()
    rnd = random.Random(seed)
    nets = list(nets or cluster_nets(S, box))
    if keep:
        nets = [n for n in nets if n not in set(keep)]
    rb = route_box or (box[0] - 1.0, box[1] - 1.0, box[2] + 1.0, box[3] + 1.0)
    ripped, rep = rip_box(S, S.cur, nets, box, prune=prune)
    need = [n for n in nets if NP.n_islands(S.R, n, ripped) > 1]
    rep.append("cluster %d nets, %d to re-join: %s" % (len(nets), len(need), ", ".join(need)))
    log(rep[-1])
    W = {n: S.net_w(n) for n in need}
    j0 = S.judge(S.cur)
    none_cost = {n: OPEN * (NP.n_islands(S.R, n, ripped) - 1) for n in need}
    # pour-net copper in the box (GND spokes / stubs: the pour joins them anyway) is optional: each of its connected
    # pieces is a pseudo-net with one column (keep it) that the MILP may drop at ZDROP (the pour guard and KiCad judge)
    zreal = {}
    if zdrop is not None:
        import exactroute as X
        Bz = shapely.box(*box)
        for z in sorted(S.zone):
            zs = [s for s in ripped["segments"] if s["net"] == z and Bz.intersects(_geom(s))]
            zv = [v for v in ripped["vias"] if v["net"] == z and Bz.contains(Point(v["x"], v["y"]))]
            if not zs and not zv:
                continue
            ids = {id(x) for x in zs} | {id(x) for x in zv}
            ripped = dict(segments=[s for s in ripped["segments"] if id(s) not in ids],
                          vias=[v for v in ripped["vias"] if id(v) not in ids])
            for k, I in enumerate([I_ for I_ in X.islands(S.R, z, zs, zv) if I_.segs or I_.vias]):
                pn = "%s#%d" % (z, k)
                zreal[pn] = (z, I.segs, I.vias)
                need.append(pn)
                none_cost[pn] = zdrop
        if zreal:
            # a piece whose removal strands pour copper / a pad in the fill model is expensive to drop (more than an
            # open signal join); a spoke the pour reaches anyway is cheap
            p0 = S.pour_score(S.cur)
            dear = 0
            for pn, (z, zs, zv) in zreal.items():
                ids = {id(x) for x in zs} | {id(x) for x in zv}
                c_ = dict(segments=[s for s in S.cur["segments"] if id(s) not in ids],
                          vias=[v for v in S.cur["vias"] if id(v) not in ids])
                if S.pour_score(c_) > p0:
                    none_cost[pn] = ZDEAR
                    dear += 1
            rep.append("optional pour copper: %d pieces (%s), %d of them strand pour copper if dropped" % (
                len(zreal), ", ".join(sorted({v[0] for v in zreal.values()})), dear))
            log(rep[-1])
    routable = [n for n in need if n not in zreal]
    rules = Rules(S.R)
    pool = {n: [] for n in need}
    keys = set()
    conf = set()
    tried = set()
    hist = collections.Counter()      # net -> rounds it blocked an open net's columns (history factor)

    def add(n, r, tag, opens=0):
        if r is None:
            return False
        a = Alt(zreal[n][0] if n in zreal else n, r[0], r[1], tag, opens)
        if a.key in keys:
            return False
        if n not in zreal:
            # the column's true open count on the ripped copper (the MILP must not trust a column that does not join)
            t_ = dict(segments=[s for s in ripped["segments"] if s["net"] == n] + a.segs,
                      vias=[v for v in ripped["vias"] if v["net"] == n] + a.vias)
            a.opens = max(opens, NP.n_islands(S.R, n, t_) - 1)
        keys.add(a.key)
        for m in need:
            if m == n:
                continue
            for b in pool[m]:
                if rules.conflict(a, b):
                    conf.add((a.key, b.key) if a.key < b.key else (b.key, a.key))
        pool[n].append(a)
        return True

    # the start: each net's ripped copper as a column (with its old opens): the selection is never worse than the start
    rs = {id(x) for x in ripped["segments"]}
    rv = {id(x) for x in ripped["vias"]}
    # (I121) with keep (--fix) nets, the start columns are not legal against the fixed copper by construction: a
    # fixed net's copper (e.g. a transplanted route) may cross a cluster net's old copper, and the old column would
    # then be selected with that violation (only alternative-vs-alternative conflicts are in the MILP).  Check each
    # start column against the fixed copper and drop it if it adds violations there.
    nstart_bad = 0
    for n in routable:
        col = ([x for x in S.cur["segments"] if x["net"] == n and id(x) not in rs],
               [x for x in S.cur["vias"] if x["net"] == n and id(x) not in rv])
        if keep and (col[0] or col[1]):
            import exactroute as X
            gs = [_geom(x) for x in col[0]] + [Point(v["x"], v["y"]) for v in col[1]]
            bb = shapely.union_all(gs).bounds
            v1 = X.local_check(S.R, dict(segments=ripped["segments"] + col[0], vias=ripped["vias"] + col[1]), {n}, bb)
            v0 = X.local_check(S.R, ripped, {n}, bb)
            if len(v1) > len(v0):
                nstart_bad += 1
                continue
        add(n, col, "start", j0["opens"].get(n, 0))
    if keep:
        rep.append("start columns illegal against the fixed copper (dropped): %d" % nstart_bad)
        log(rep[-1])
    for pn, (z, zs, zv) in zreal.items():
        add(pn, (zs, zv), "start")
    if pour_alts is not None:
        # (I105) re-routed pour pieces: a caller's generator returns columns that keep the fill-model pour score
        for pn, (z, zs, zv) in zreal.items():
            if time.time() - t0 > budget:
                break
            k_ = 0
            for tg, col in pour_alts(S, ripped, pn, z, zs, zv, box):
                k_ += add(pn, col, "pour " + tg)
            log("  pour piece %s: %d %s copper, %d alternative columns (%.0fs)" % (pn, len(zs) + len(zv), z, k_, time.time() - t0))
    covers = []
    if gnd_member and zreal:
        # the pour net as a cluster member (I102 follow-up): a pour piece whose drop strands pour copper gets
        # alternative join columns for its pads (other spoke directions, a stub + via into the other layer's fill, a
        # short track to a near own-net pad), exactly legal against the fixed copper; the MILP sees their exact
        # conflicts with the signal columns.  A column is kept only if the fill model (on the start copper with the
        # piece replaced by it) predicts no more pour items than with the piece.
        import exactroute as X
        import pourfix
        p_full = S.pour_score(S.cur)
        for pn, (z, zs, zv) in list(zreal.items()):
            if none_cost[pn] != ZDEAR:
                continue
            ids = {id(x) for x in zs} | {id(x) for x in zv}
            wo = dict(segments=[s for s in S.cur["segments"] if id(s) not in ids],
                      vias=[v for v in S.cur["vias"] if id(v) not in ids])
            pads = []
            for I in X.islands(S.R, z, zs, zv):
                if I.segs or I.vias:
                    pads += list(I.pads)
            wz = max([s["w"] for s in zs] or [S.net_w(z)])
            per = []
            for p in pads:
                cand = gnd_alts(S, ripped, z, p, wz)
                ok = []
                pq = "%s.%s" % (p["ref"], p["num"])
                for sg, vs, tag in cand:
                    t_ = dict(segments=wo["segments"] + sg, vias=wo["vias"] + vs)
                    if len(pads) == 1:
                        if S.pour_score(t_) <= p_full:
                            ok.append((sg, vs, tag))
                            add(pn, (sg, vs), tag)
                    elif pq not in pourfix.predict(S.R, S.su, t_, S._pmodel).nets[z].stranded_pads:
                        ok.append((sg, vs, tag))      # this pad joins the main fill group without the piece
                per.append((p, cand, ok))
                log("    gnd %s %s-%s: %d candidates, %d join the fill" % (pn, p["ref"], p["num"], len(cand), len(ok)))
            if getattr(S, "kfills", None) is not None:
                # bridges (closeopens.kbridge_cands, I101) from the stranded copper / fill pieces the piece's drop
                # leaves (KiCad's fill of the start copper without the piece) to another fill component, legal
                # against the fixed copper and the other pour pieces; a bridge replaces the whole piece
                import closeopens as CO
                fl = S.kfills(wo)
                if fl and z in fl:
                    oth = [x for q, (z_, a_, b_) in zreal.items() if q != pn and z_ == z for x in a_]
                    othv = [x for q, (z_, a_, b_) in zreal.items() if q != pn and z_ == z for x in b_]
                    base_b = dict(segments=ripped["segments"] + oth, vias=ripped["vias"] + othv)
                    Bb = shapely.union_all([p["poly"] for p in pads] + [_geom(x) for x in zs]).buffer(1.5).bounds
                    bc = CO.kbridge_cands(S.R, S.su, base_b, {z: fl[z]}, lambda s_: None, max_len=CO.BR_MAX * 1.6,
                                          per_pair=6, only_box=Bb)
                    kb = 0
                    # the pads' own join columns are set members too (a spoke / via for one pad + bridges for the rest)
                    bc = list(bc) + [(tag, sg, vs, None) for p, cand, ok in per for sg, vs, tag in cand[:6]]
                    for sg, vs, lab in bridge_sets(S, wo, bc, p_full, starts=gnd_starts):
                        kb += add(pn, (sg, vs), "gbridge " + lab)
                    log("    gnd %s: %d kbridge candidates, %d bridge-set columns (fill model)" % (pn, len(bc), kb))
            if len(per) >= 2:
                # a piece holding several pads: each pad is a demand of its own (covered by the piece kept or by
                # one of the pad's join columns, else ZDEAR / pads); a pair of single-pad columns also replaces a
                # two-pad piece as one column
                for p, cand, ok in per:
                    dm = "%s@%s-%s" % (z, p["ref"], p["num"])
                    zreal[dm] = (z, [], [])
                    need.append(dm)
                    pool[dm] = []
                    none_cost[dm] = 0.0
                    for sg, vs, tag in ok:
                        add(dm, (sg, vs), tag)
                    covers.append((pn, dm, ZDEAR / len(per)))
                none_cost[pn] = zdrop
                if len(per) == 2:
                    (p1, c1, _), (p2, c2, _) = per
                    for a1 in c1[:4]:
                        for a2 in c2[:4]:
                            sg, vs = a1[0] + a2[0], a1[1] + a2[1]
                            t_ = dict(segments=wo["segments"] + sg, vias=wo["vias"] + vs)
                            if S.pour_score(t_) <= p_full:
                                add(pn, (sg, vs), a1[2] + " + " + a2[2])
            log("  gnd %s: %d columns (%.0fs)" % (pn, len(pool[pn]), time.time() - t0))

    # linearised fill-model pour cost of each signal column (pour_linear): the pour items (fill model: unconnected +
    # starved) of the start copper with only that net's box copper replaced by the column, minus the start's, at
    # POUR_ITEM per item.  The MILP then trades a signal open against the pour items its column costs.
    pour_pen = {}
    pcache = {}
    if pour_linear and cache and os.path.exists(cache + ".pour"):
        with open(cache + ".pour", "rb") as f:
            pcache.update(pickle.load(f))

    def pour_cols(pool_):
        p0 = S.pour_score(S.cur)
        startc = {n_: next((a_ for a_ in pool_[n_] if a_.tag == "start"), None) for n_ in routable}
        k_ = 0
        for n_ in routable:
            st = startc.get(n_)
            ids = ({id(x) for x in st.segs} | {id(x) for x in st.vias}) if st is not None else set()
            for a_ in pool_[n_]:
                if a_.key not in pcache:
                    t_ = dict(segments=[x for x in S.cur["segments"] if id(x) not in ids] + list(a_.segs),
                              vias=[x for x in S.cur["vias"] if id(x) not in ids] + list(a_.vias))
                    pcache[a_.key] = S.pour_score(t_) - p0
                    k_ += 1
                pour_pen[a_.key] = POUR_ITEM * pcache[a_.key]
        if cache:
            with open(cache + ".pour", "wb") as f:
                pickle.dump(pcache, f)
        bad = sum(1 for v in pour_pen.values() if v > 0)
        log("  pour-linear: %d columns scored (%d new), %d cost pour items, %d save some (%.0fs)" % (
            len(pour_pen), k_, bad, sum(1 for v in pour_pen.values() if v < 0), time.time() - t0))

    def solve():
        sel_ = select(pool, need, conf, none_cost, covers, pour_pen)
        return sel_, sel_open(sel_, none_cost, zreal), sel_cost(sel_, none_cost, covers, pour_pen)

    def opened(sel_):
        return [n for n, a in sel_.items() if n not in zreal and (a is None or a.opens)]

    def hard_of(T, m):
        hard = _copy(ripped)
        for q, b in T.items():
            if q != m and b is not None:
                hard["segments"] += b.segs
                hard["vias"] += b.vias
        return hard

    def reroute(T, m, prev, a_cut, depth, locked, got, it):
        """re-route blocker m (T[m] is None) against the tentative selection T: a local cut-repair of its previous
        column, else a full re-route; else (depth > 0) a route with the unlocked others soft, whose own blockers are
        ripped and re-routed one level deeper.  T is updated in place; False (T restored) if m stays unrouted."""
        if time.time() - t0 > budget:
            return False
        hard = hard_of(T, m)
        r, how = (repair_alt(S, hard, m, W[m], rb, prev, a_cut), "cut") if prev is not None else (None, "")
        if r is not None:
            ra = Alt(m, r[0], r[1], "x")
            if any(b is not None and q != m and rules.conflict(ra, b) for q, b in T.items()):
                r = None
        if r is None:
            r, how = route_alt(S, hard, m, W[m], rb), "full"
        if r is None and depth > 0:
            # the others that may move are soft, the locked ones (and the pour pieces) hard
            hard2 = _copy(ripped)
            soft = []
            for q, b in T.items():
                if q == m or b is None:
                    continue
                if q in locked or q in zreal:
                    hard2["segments"] += b.segs
                    hard2["vias"] += b.vias
                else:
                    soft += soft_of(S, [b], m, W[m], 20.0)
            rs = route_alt(S, hard2, m, W[m], rb, soft=soft)
            if rs is not None:
                ca = Alt(m, rs[0], rs[1], "x")
                bl2 = [q for q, b in T.items() if b is not None and q != m and q not in locked and rules.conflict(ca, b)]
                saved = {q: T[q] for q in bl2}
                add(m, rs, "deep%d" % it)
                T[m] = next((b for b in pool[m] if b.key == ca.key), ca)
                for q in bl2:
                    T[q] = None
                ok = True
                for q in bl2:
                    if q in zreal:
                        continue
                    if not reroute(T, q, saved[q], T[m], depth - 1, locked | {m}, got, it):
                        ok = False
                        break
                if ok:
                    got.append("%s/deep(%s)" % (m, ",".join(bl2)))
                    return True
                for q, b in saved.items():
                    T[q] = b
                T[m] = None
            return False
        if r is None:
            return False
        add(m, r, "push%d%s" % (it, how))
        ra = Alt(m, r[0], r[1], "x")
        T[m] = next((b for b in pool[m] if b.key == ra.key), ra)
        got.append(m + "/" + how)
        return True

    def save():
        if cache:
            for al in pool.values():
                for a in al:
                    a.geo = None
            with open(cache, "wb") as f:
                pickle.dump(dict(pool=pool, tried=tried), f)

    layers = list(S.R.g.layers)
    if cache and os.path.exists(cache):
        # a column pool from an earlier call on the same copper and box: columns are exact and stay valid
        with open(cache, "rb") as f:
            c_ = pickle.load(f)
        nbad = 0
        for n in need:
            for a in c_["pool"].get(n, []):
                if cache_recheck and n in zreal:
                    continue            # pour pieces are numbered per copper: their columns are not carried over
                if cache_recheck:
                    # a pool from other start copper (same box): keep only the columns still legal against this
                    # copper's fixed part
                    gs = [_geom(x) for x in a.segs] + [Point(v["x"], v["y"]) for v in a.vias]
                    if gs:
                        import exactroute as X
                        t_ = dict(segments=ripped["segments"] + list(a.segs), vias=ripped["vias"] + list(a.vias))
                        if X.local_check(S.R, t_, {a.net}, shapely.union_all(gs).bounds):
                            nbad += 1
                            continue
                add(n, (a.segs, a.vias), a.tag, a.opens)
        if cache_recheck:
            log("  cache recheck: %d columns dropped (illegal on this copper)" % nbad)
        tried.update(c_.get("tried", set()))
        if not c_.get("tried"):         # an early cache: its round 0 ran the free and the weak layer variants
            tried.update((n, t) for n in need for t in ["free"] + ["avoid " + L for L in layers])
        log("  columns from cache: %d" % sum(map(len, pool.values())))
    # round 0: free / layer-preference columns against the fixed copper only: weak preference (a few mm of detour)
    # and strong (the net escapes to the other layer by vias wherever it can: the layer re-assignment columns)
    variants = [("free", ())]
    for L in layers:
        variants.append(("avoid " + L, layer_soft(S, rb, L, LAYER_PEN)))
    for L in layers:
        variants.append(("AVOID " + L, layer_soft(S, rb, L, LAYER_PEN_STRONG)))
    if r0_variants is not None:
        variants = [v for v in variants if v[0] in r0_variants]
    for n in routable:
        k0 = len(pool[n])
        for tag, sf in variants:
            if time.time() - t0 > budget or (n, tag) in tried:
                continue
            tried.add((n, tag))
            add(n, route_alt(S, ripped, n, W[n], rb, soft=sf), tag)
        # pin-exit columns: each SMD pad of n in the box escapes by a via at one of its nearest legal sites
        if escapes:
            Bx = shapely.box(*box)
            for p in S.pads_of.get(n, []):
                if p["kind"] != "smd" or len(p["layers"]) != 1 or not Bx.intersects(p["poly"]):
                    continue
                tag0 = "esc3 %s-%s" % (p["ref"], p["num"])
                if (n, tag0) in tried or time.time() - t0 > budget:
                    continue
                tried.add((n, tag0))
                if esc_nets is not None and n not in esc_nets:
                    continue
                if pin_exits is not None:
                    # (I105) a caller's escape generator: [(tag, (segs, vias))] per pad
                    got = 0
                    for tg, col in pin_exits(S, ripped, n, p, rb):
                        got += add(n, col, "%s %s" % (tag0, tg))
                    log("    escape %s %s-%s: %d columns (%.0fs)" % (n, p["ref"], p["num"], got, time.time() - t0))
                    continue
                Lp = S.R.g.layers[sorted(p["layers"])[0]]
                sites = escape_sites(S, ripped, n, p, k=escapes)
                got = 0
                for i, site in enumerate(sites):
                    # the join is charged on the pad's layer: it leaves through the via (else the via dangles)
                    got += add(n, escape_alt(S, ripped, n, W[n], rb, p, site, soft=layer_soft(S, rb, Lp, LAYER_PEN_STRONG)),
                               "%s@%.2f,%.2f" % (tag0, site[0], site[1]))
                log("    escape %s %s-%s: %d sites %s, %d columns" % (n, p["ref"], p["num"], len(sites),
                                                                   " ".join("%.2f,%.2f" % s for s in sites), got))
        if len(pool[n]) <= 1 and (n, "raster") not in tried:
            tried.add((n, "raster"))
            add(n, route_alt(S, ripped, n, W[n], rb, engine="raster"), "raster")
        if len(pool[n]) > k0:
            log("  r0 %s: %d alts (%.0fs)" % (n, len(pool[n]), time.time() - t0))
    if pour_linear and S.zone:
        pour_cols(pool)
    if bundle_alts is not None and time.time() - t0 <= budget:
        # (I106) whole-bundle alternatives: each group's columns are mutually conflict-free by construction
        st = {n: (pool[n][0].segs, pool[n][0].vias) for n in routable if pool[n] and pool[n][0].tag == "start"}
        ng = 0
        for tg, grp in bundle_alts(S, ripped, box, rb, st, log):
            k_ = sum(add(n, col, tg) for n, col in grp.items() if n in pool)
            ng += 1
            log("  %s: %d new columns (%s)" % (tg, k_, ",".join(sorted(grp))))
        rep.append("bundle alternatives: %d groups" % ng)
        log(rep[-1])
    sel, o, cst = solve()
    best = (o, cst, dict(sel))
    save()
    rep.append("round 0: %d columns, %d conflicts, open %d: %s" % (sum(map(len, pool.values())), len(conf), o,
                                                                  ",".join(opened(sel))))
    log(rep[-1])
    gfit_tried = set()

    def gnd_fit(T, m):
        """join columns of pour piece m that fit the tentative selection T exactly (bridge sets from KiCad's fill
        of T's copper without the piece, legal against all of T); added to the pool.  -> [Alt] that fit T"""
        import closeopens as CO
        import exactroute as X
        if getattr(S, "kfills", None) is None:
            return []
        z, zs, zv = zreal[m]
        woT = hard_of(T, m)
        tgt = S.pour_score(dict(segments=woT["segments"] + list(zs), vias=woT["vias"] + list(zv)))
        fl = S.kfills(woT)
        if not fl or z not in fl:
            return []
        Bb = shapely.union_all([_geom(x) for x in zs] + [Point(v["x"], v["y"]) for v in zv]).buffer(2.0).bounds
        bc = CO.kbridge_cands(S.R, S.su, woT, {z: fl[z]}, lambda s_: None, max_len=CO.BR_MAX * 1.6, per_pair=6, only_box=Bb)
        # the piece's pads' own join columns (spokes, stub + via, pad-to-pad) against T, as set members too
        isl_ = [I for I in X.islands(S.R, z, zs, zv) if I.segs or I.vias]
        wz = max([x["w"] for x in zs] or [S.net_w(z)])
        for I in isl_:
            for p in I.pads:
                bc += [(tag, sg, vs, None) for sg, vs, tag in gnd_alts(S, woT, z, p, wz)[:6]]
        k0 = len(pool[m])
        for sg, vs, lab in bridge_sets(S, woT, bc, tgt, starts=3):
            add(m, (sg, vs), "gfit " + lab)
        new_ = pool[m][k0:]
        fit_ = [b for b in sorted(new_, key=lambda b: b.cost()) if all(
            c_ is None or q_ == m or not ((b.key, c_.key) in conf or (c_.key, b.key) in conf) for q_, c_ in T.items())]
        log("    gnd fit %s: %d bridges, %d set columns, %d fit (%.0fs)" % (m, len(bc), len(new_), len(fit_), time.time() - t0))
        return fit_

    pen = 3.0
    pfcur, pfhist, pf_pen = {}, {}, 1.0
    for it in range(1, rounds + 1):
        if best[0] == 0 or time.time() - t0 > budget:
            break
        opens = opened(sel)
        # new columns for the open nets and (negotiation) for the selected nets their joined columns collide with
        blame = collections.Counter()
        for n in opens:
            for a in pool[n]:
                if a.opens:
                    continue
                for m, b in sel.items():
                    if b is not None and ((a.key, b.key) in conf or (b.key, a.key) in conf):
                        blame[m] += 1
        for m, _ in blame.most_common(8):
            hist[m] += 1
        work = (list(opens) + [m for m, _ in blame.most_common(8) if m not in opens and m not in zreal]) if negotiate else []
        rnd.shuffle(work)
        log("  round %d: open %s; pushing %s" % (it, ",".join(opens), ",".join(m for m, _ in blame.most_common(8))))
        for n in work:
            if time.time() - t0 > budget:
                break
            others = [a for m, a in sel.items() if m != n and a is not None]
            # (a) compatible completion: the others' selection hard
            hard = _copy(ripped)
            for a in others:
                hard["segments"] += a.segs
                hard["vias"] += a.vias
            g1 = add(n, route_alt(S, hard, n, W[n], rb), "fit%d" % it)
            # (b) negotiated: the others soft (pen x history), both layer preferences
            soft = []
            for a in others:
                soft += soft_of(S, [a], n, W[n], pen * (1.0 + 0.5 * hist[a.net]))
            g2 = add(n, route_alt(S, ripped, n, W[n], rb, soft=soft), "neg%d" % it)
            L = rnd.choice(layers)
            g3 = add(n, route_alt(S, ripped, n, W[n], rb, soft=soft + layer_soft(S, rb, L, LAYER_PEN)), "neg%d-%s" % (it, L))
            log("    %s: fit %s neg %s neg/%s %s (%d alts, %.0fs)" % (n, g1, g2, L, g3, len(pool[n]), time.time() - t0))
        # (c) push: commit an open net's joined column, rip the selected columns it conflicts with and re-route those
        # blockers one by one against the tentative selection (hard); the MILP then decides
        for n in opens:
            if time.time() - t0 > budget:
                break
            cands = [a for a in pool[n] if not a.opens]
            if not cands:
                continue

            def blockers(a):
                return [m for m, b in sel.items() if m != n and b is not None and
                        ((a.key, b.key) in conf or (b.key, a.key) in conf)]
            cands.sort(key=lambda a: (len(blockers(a)), a.cost()))
            for a_n in cands[:push_k]:
                T = dict(sel)
                T[n] = a_n
                bl = blockers(a_n)
                for m in bl:
                    T[m] = None
                rnd.shuffle(bl)
                got = []
                for m in [q for q in bl if q not in zreal]:
                    reroute(T, m, sel[m], a_n, (push_deep or {}).get(n, push_depth), {n}, got, it)
                for m in [q for q in bl if q in zreal]:
                    # a pour piece in the way: its cheapest other join column that fits the tentative selection
                    # (the MILP decides; this only logs whether one exists)
                    fit = [b for b in sorted(pool[m], key=lambda b: b.cost()) if all(
                        c_ is None or q_ == m or not ((b.key, c_.key) in conf or (c_.key, b.key) in conf)
                        for q_, c_ in T.items())]
                    if not fit and gnd_member and (n, m, a_n.key) not in gfit_tried and                             time.time() - t0 < budget and (zreal[m][1] or zreal[m][2]):
                        # none fits: bridge sets against the tentative selection (its signal copper hard), KiCad's
                        # fill of that copper without the piece (pour member "fit" columns)
                        gfit_tried.add((n, m, a_n.key))
                        fit = gnd_fit(T, m)
                    if fit:
                        T[m] = fit[0]
                        got.append("%s/%s" % (m, fit[0].tag))
                log("    push %s (%s): blockers %s, re-routed %s (%.0fs)" % (n, a_n.tag, ",".join(bl), ",".join(got) or "-",
                                                                         time.time() - t0))
        # (d) PathFinder sweep: every net re-routed in a random order against the fixed copper, with the other nets'
        # current routes soft (present penalty growing per round) and a per-location history cost on the copper that
        # was contested in earlier sweeps; every route is a column
        if pf and time.time() - t0 <= budget:
            if not pfcur:
                pfcur.update({m: a for m, a in sel.items() if a is not None})
            order = list(routable)
            rnd.shuffle(order)
            for n in order:
                if time.time() - t0 > budget:
                    break
                soft = []
                for m, a in pfcur.items():
                    if m != n:
                        soft += soft_of(S, [a], n, W[n], pf_pen)
                soft += [(L_, a_, b_, cl_ + W[n] / 2, h_) for (L_, a_, b_, cl_), h_ in pfhist.items()]
                r = route_alt(S, ripped, n, W[n], rb, soft=soft)
                if r is not None:
                    add(n, r, "pf%d" % it)
                    ra = Alt(n, r[0], r[1], "x")
                    pfcur[n] = next((b for b in pool[n] if b.key == ra.key), ra)
            nconf = 0
            ks = sorted(pfcur)
            for i in range(len(ks)):
                for k in range(i + 1, len(ks)):
                    a, b = pfcur[ks[i]], pfcur[ks[k]]
                    pairs = rules.conflict_items(a, b)
                    if pairs:
                        nconf += 1
                    for (p, q) in pairs:
                        for col, idx in ((a, p), (b, q)):
                            if idx < len(col.segs):
                                s = col.segs[idx]
                                key = (s["layer"], tuple(s["a"]), tuple(s["b"]), max(S.R.clr(col.net), 0.1) + s["w"] / 2)
                            else:
                                v = col.vias[idx - len(col.segs)]
                                key = (None, (v["x"], v["y"]), (v["x"], v["y"]), max(S.R.clr(col.net), 0.1) + v["d"] / 2)
                            pfhist[key] = pfhist.get(key, 0.0) + pf_hist
            log("    pathfinder sweep %d: present pen %.1f, %d conflicting net pairs, %d history items (%.0fs)" % (
                it, pf_pen, nconf, len(pfhist), time.time() - t0))
            pf_pen *= 1.5
        if pour_linear and S.zone:
            pour_cols(pool)
        sel, o, cst = solve()
        save()
        rep.append("round %d: %d columns, %d conflicts, open %d: %s (cost %.1f)" % (
            it, sum(map(len, pool.values())), len(conf), o, ",".join(opened(sel)), cst))
        log(rep[-1])
        if (o, cst) < best[:2]:
            best = (o, cst, dict(sel))
        pen *= 1.6
    sel = best[2]

    def assemble(sel_):
        o_ = _copy(ripped)
        for n_, a_ in sel_.items():
            if a_ is not None:
                o_["segments"] += a_.segs
                o_["vias"] += a_.vias
        return o_
    if gnd_member and gnd_lazy and S.zone:
        # lazy pour demands: pour pads the selection strands (fill model) in the box become cluster members with
        # their own join columns (exact conflicts with every signal column), then the MILP is solved again
        import pourfix
        Bg = shapely.box(*box).buffer(gnd_box)
        for lz in range(gnd_lazy):
            asm = assemble(sel)
            ps0 = S.pour_score(asm)
            fr = pourfix.predict(S.R, S.su, asm, S._pmodel)
            new = 0
            for z in sorted(S.zone):
                if z not in fr.nets:
                    continue
                for rn in fr.nets[z].stranded_pads:
                    ref, num = rn.rsplit(".", 1) if "." in rn else (rn, "")
                    pn = "%s@%s-%s" % (z, ref, num)
                    if pn in pool:
                        continue
                    ps_ = [p for p in S.pads_of.get(z, []) if p["ref"] == ref and str(p["num"]) == num and Bg.intersects(p["poly"])]
                    if not ps_:
                        continue
                    zreal[pn] = (z, [], [])
                    need.append(pn)
                    pool[pn] = []
                    none_cost[pn] = OPEN
                    wz = S.net_w(z)
                    k_ = 0
                    for p in ps_:
                        for sg, vs, tag in gnd_alts(S, ripped, z, p, wz):
                            t_ = dict(segments=asm["segments"] + sg, vias=asm["vias"] + vs)
                            if S.pour_score(t_) < ps0:
                                k_ += add(pn, (sg, vs), tag)
                    new += 1
                    log("  lazy %d: stranded %s: %d join columns (%.0fs)" % (lz, pn, k_, time.time() - t0))
            if not new:
                break
            sel2, o2, c2 = solve()
            rep.append("lazy pour demands %d: %d new, open %d -> %d, cost %.1f -> %.1f" % (lz, new, best[0], o2, sel_cost(sel, none_cost, covers, pour_pen), c2))
            log(rep[-1])
            if o2 <= best[0]:
                sel = sel2
                best = (o2, c2, dict(sel2))
    if pour_polish and S.zone:
        # the MILP does not see the pour: swap columns (same or fewer opens, conflict-free with the rest of the
        # selection) while the fill-model pour score drops; first improvement, a few passes
        def ok_with(a, n_, sel_):
            for m_, b_ in sel_.items():
                if m_ != n_ and b_ is not None and ((a.key, b_.key) in conf or (b_.key, a.key) in conf):
                    return False
            return True
        ps = S.pour_score(assemble(sel))
        p_start = ps
        for _pass in range(3):
            better = False
            for n in need:
                if n not in sel or n not in pool:
                    continue        # a lazy pour-demand pseudo-net the kept selection does not carry
                cur_a = sel[n]
                lim = cur_a.opens if cur_a is not None else (99 if n in zreal else round(none_cost[n] / OPEN))
                for a in pool[n]:
                    if a is cur_a or a.opens > lim or not ok_with(a, n, sel):
                        continue
                    trial = dict(sel)
                    trial[n] = a
                    p1 = S.pour_score(assemble(trial))
                    if p1 < ps:
                        sel, ps, better = trial, p1, True
                        cur_a = a
                        lim = a.opens
            if not better:
                break
        rep.append("pour polish: fill-model pour score %d -> %d" % (p_start, ps))
        log(rep[-1])
    out = assemble(sel)
    info = dict(nets=nets, need=need, open=opened(sel), columns=sum(map(len, pool.values())),
                conflicts=len(conf), t=time.time() - t0, tags={n: (a.tag if a else None) for n, a in sel.items()},
                pool=pool, conf=conf, ripped=ripped, sel=sel, none_cost=none_cost, zreal=zreal)
    rep.append("best: open %d (%s), %d columns, %.0fs; new columns used: %s" % (
        best[0], ",".join(info["open"]) or "-", info["columns"], info["t"],
        ", ".join("%s=%s" % (n, t) for n, t in sorted(info["tags"].items()) if t != "start") or "-"))
    return out, rep, info
