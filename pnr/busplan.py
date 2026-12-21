"""pnr/busplan.py - order-aware bus re-planning (ideas100 I106).

A dense fan-out often runs as a *bundle*: several signal nets side by side on one layer at (near) minimum pitch.
When the order of the nets at one end of a bundle differs from the order at the other end (or between two
consecutive bundle stretches), some nets must cross: on one layer that is a crossing, and inside the bundle no via
fits (pitch 0.254 against a 0.7 mm via).  Single-net re-plans (I100 `replan`) and the plain cluster plan (I102) do
not see this structure: they rip one net and look for any path; the via has to be placed *outside* the bundle,
which only a bundle-aware generator proposes deliberately.

1. detection (`bundles`): same-layer signal segments of different nets, parallel (angle within `ang` degrees),
   perpendicular distance <= `pitch`, projected overlap >= `min_len`; union-find into bundles.  Each bundle has an
   axis, a span along it and the order of its nets across it (signed perpendicular offset).
2. order flips (`chains`): two bundles on the same layer with the same axis that share >= 2 nets and lie one after
   the other along the axis (gap <= `gap`): the shared nets' orders are compared.  `flip_sets` lists the minimal
   sets of nets whose removal makes the two orders agree (the complement of each longest common subsequence, plus
   one larger alternative): those nets must change layer.
3. whole-bundle alternatives (`bundle_alts`), each a set of columns for clusterplan's MILP (conflict-free among
   themselves by construction):
   - "swap": the flip-set nets change layer *outside* the bundle: at each loose end of their kept copper (the end of
     the bundle stretch they keep) a legal via site (pnr/viasites, exact slack against the fixed copper and the
     other members' columns) is taken with a stub on the bundle layer, and the net is joined with the bundle layer
     charged strongly (it leaves through that via); the other members keep their columns; the flip nets are routed
     in each order;
   - "swap-free": the same without an explicit via (the engine chooses where it leaves the bundle layer);
   - "river": every member re-routed in the consistent order (outermost first, in both directions) on the bundle
     layer (the other layers charged), the flip-set nets afterwards with the bundle layer charged.
   The MILP sees the members' columns of one alternative as a mutually compatible set; it may also mix them with
   the cluster's other columns (a superset of the whole-bundle choice).

Entry: `alts_for(S, ripped, box, rb, start_cols, log)` -> [(tag, {net: (segs, vias)})], used through
`clusterplan.plan(..., bundle_alts=...)`; `report(S, cur, box)` -> text lines (detection only).
"""
import itertools, math

import shapely
from shapely.geometry import LineString, Point

import clusterplan as CP

STRONG = CP.LAYER_PEN_STRONG


# ---------------------------------------------------------------------------------------------- detection
class Bundle:
    def __init__(self, layer, segs, theta):
        self.layer, self.segs, self.theta = layer, segs, theta
        ux, uy = math.cos(theta), math.sin(theta)
        self.u = (ux, uy)
        self.nrm = (-uy, ux)
        off = {}
        ts = []
        for s in segs:
            for p in (s["a"], s["b"]):
                ts.append(p[0] * ux + p[1] * uy)
            m = ((s["a"][0] + s["b"][0]) / 2, (s["a"][1] + s["b"][1]) / 2)
            L = math.dist(s["a"], s["b"])
            o = m[0] * self.nrm[0] + m[1] * self.nrm[1]
            a = off.setdefault(s["net"], [0.0, 0.0])
            a[0] += o * L
            a[1] += L
        self.off = {n: v[0] / max(v[1], 1e-9) for n, v in off.items()}
        self.order = sorted(self.off, key=lambda n: self.off[n])
        self.t0, self.t1 = min(ts), max(ts)
        self.hull = shapely.union_all([LineString([s["a"], s["b"]]) for s in segs]).convex_hull

    def __repr__(self):
        return "%s %.0fdeg t %.2f..%.2f [%s]" % (self.layer, math.degrees(self.theta), self.t0, self.t1, " ".join(self.order))


def _theta(s):
    t = math.atan2(s["b"][1] - s["a"][1], s["b"][0] - s["a"][0])
    t = t % math.pi
    return t


def bundles(S, cur, box=None, pitch=0.65, min_len=0.6, ang=3.0, min_nets=2):
    """parallel same-layer bundles of different signal nets in cur (optionally within box)."""
    B = shapely.box(*box) if box else None
    segs = [s for s in cur["segments"] if s["net"] and s["net"] not in S.zone and tuple(s["a"]) != tuple(s["b"])
            and math.dist(s["a"], s["b"]) >= min_len and (B is None or B.intersects(CP._geom(s)))]
    par = list(range(len(segs)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    th = [_theta(s) for s in segs]
    tol = math.radians(ang)
    for i in range(len(segs)):
        a = segs[i]
        for k in range(i + 1, len(segs)):
            b = segs[k]
            if a["layer"] != b["layer"] or a["net"] == b["net"]:
                continue
            d = abs(th[i] - th[k])
            if min(d, math.pi - d) > tol:
                continue
            t = th[i]
            ux, uy = math.cos(t), math.sin(t)
            # perpendicular distance of b's midpoint to a's line, and projected overlap
            m = ((b["a"][0] + b["b"][0]) / 2, (b["a"][1] + b["b"][1]) / 2)
            pd = abs((m[0] - a["a"][0]) * -uy + (m[1] - a["a"][1]) * ux)
            if pd > pitch or pd < 1e-3:
                continue
            ta = sorted(p[0] * ux + p[1] * uy for p in (a["a"], a["b"]))
            tb = sorted(p[0] * ux + p[1] * uy for p in (b["a"], b["b"]))
            if min(ta[1], tb[1]) - max(ta[0], tb[0]) < min_len:
                continue
            par[find(i)] = find(k)
    groups = {}
    for i in range(len(segs)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for g in groups.values():
        nets = {segs[i]["net"] for i in g}
        if len(nets) < min_nets:
            continue
        # mean axis angle (mod pi) of the group
        cx = sum(math.cos(2 * th[i]) for i in g)
        cy = sum(math.sin(2 * th[i]) for i in g)
        out.append(Bundle(segs[g[0]]["layer"], [segs[i] for i in g], (math.atan2(cy, cx) / 2) % math.pi))
    return out


def lcs_sets(a, b):
    """all longest common subsequences of the sequences a, b (as tuples)."""
    import functools

    @functools.lru_cache(None)
    def go(i, k):
        if i == len(a) or k == len(b):
            return {()}
        if a[i] == b[k]:
            return {(a[i],) + t for t in go(i + 1, k + 1)}
        x, y = go(i + 1, k), go(i, k + 1)
        lx, ly = len(next(iter(x))), len(next(iter(y)))
        return x if lx > ly else y if ly > lx else x | y
    return go(0, 0)


def flip_sets(oa, ob, extra=1):
    """minimal sets of nets whose removal makes the orders oa, ob (same nets) agree; plus the sets one larger that
    keep a different consistent subsequence (e.g. {GPIO19} and {GPIO17, GPIO20} for 19-20-17 / 20-17-19)."""
    sh = [n for n in oa if n in ob]
    oa2, ob2 = tuple(sh), tuple(n for n in ob if n in sh)
    if oa2 == ob2:
        return []
    L = lcs_sets(oa2, ob2)
    m = len(next(iter(L)))
    out = []
    for keep in sorted(L):
        out.append(tuple(sorted(set(sh) - set(keep))))
    # consistent subsequences one shorter (a larger flip set): every subset of size m - extra that is in order in both
    if m - extra >= 1:
        pos_a = {n: i for i, n in enumerate(oa2)}
        pos_b = {n: i for i, n in enumerate(ob2)}
        for keep in itertools.combinations(sh, m - extra):
            ka = sorted(keep, key=pos_a.get)
            kb = sorted(keep, key=pos_b.get)
            if ka == kb:
                fs = tuple(sorted(set(sh) - set(keep)))
                if fs not in out and not any(set(o) < set(fs) for o in out):
                    out.append(fs)
    out = sorted(set(out), key=lambda f: (len(f), f))
    return out


def chains(bnds, gap=2.5, ang=5.0):
    """consecutive bundle pairs (same layer, same axis, >= 2 shared nets, one after the other along the axis) whose
    shared nets' orders differ.  -> [(A, B, order_a, order_b, flip sets)]"""
    out = []
    tol = math.radians(ang)
    for A, B in itertools.combinations(bnds, 2):
        if A.layer != B.layer:
            continue
        d = abs(A.theta - B.theta)
        if min(d, math.pi - d) > tol:
            continue
        sh = set(A.order) & set(B.order)
        if len(sh) < 2:
            continue
        ux, uy = A.u
        tb = [p[0] * ux + p[1] * uy for s in B.segs for p in (s["a"], s["b"])]
        b0, b1 = min(tb), max(tb)
        g = max(b0 - A.t1, A.t0 - b1)
        if g > gap:
            continue
        nx, ny = A.nrm
        ob = sorted(B.off, key=lambda n: sum(((s["a"][0] + s["b"][0]) / 2 * nx + (s["a"][1] + s["b"][1]) / 2 * ny)
                                             for s in B.segs if s["net"] == n) / max(1, sum(1 for s in B.segs if s["net"] == n)))
        oa = [n for n in A.order if n in sh]
        ob = [n for n in ob if n in sh]
        if oa == ob:
            continue
        # A first along the axis
        if b1 < A.t0:
            A, B, oa, ob = B, A, ob, oa
        out.append((A, B, oa, ob, flip_sets(oa, ob)))
    return out


def report(S, cur, box, **kw):
    bn = bundles(S, cur, box, **kw)
    lines = ["%d bundles in %s" % (len(bn), box)]
    lines += ["  " + repr(b) for b in bn]
    for A, B, oa, ob, fs in chains(bn):
        lines.append("  ORDER FLIP %s: %s -> %s; flip sets %s" % (A.layer, " ".join(oa), " ".join(ob),
                                                                   " | ".join("{%s}" % ",".join(f) for f in fs)))
    return lines


# ---------------------------------------------------------------------------------------------- alternatives
def loose_ends(S, cur, n):
    """track endpoints of n in cur that touch nothing else of n (no other segment end, via or pad): where the kept
    copper of a ripped net stops.  -> [(x, y, layer)]"""
    import collections
    cnt = collections.Counter()
    pts = {}
    for s in cur["segments"]:
        if s["net"] != n:
            continue
        for p in (s["a"], s["b"]):
            k = (round(p[0], 4), round(p[1], 4), s["layer"])
            cnt[k] += 1
            pts[k] = p
    vias = [(v["x"], v["y"]) for v in cur["vias"] if v["net"] == n]
    pads = S.pads_of.get(n, [])
    out = []
    for k, c in cnt.items():
        if c != 1:
            continue
        x, y, L = k
        if any(math.hypot(x - vx, y - vy) < 1e-3 for vx, vy in vias):
            continue
        P = Point(x, y)
        if any(p["poly"].distance(P) < 1e-4 for p in pads):
            continue
        # touching the middle of another own segment (a tee) is not loose
        if any(s["net"] == n and s["layer"] == L and CP._geom(s).distance(P) < 1e-4 and
               P.distance(Point(s["a"])) > 1e-4 and P.distance(Point(s["b"])) > 1e-4 for s in cur["segments"]):
            continue
        out.append((x, y, L))
    return out


def sites_near(S, base, n, p, rmax=2.6, k=6, spread=0.3, avoid=None):
    """legal via sites for n within rmax of point p against base (exact slack), outside the `avoid` geometry."""
    import bgaplan as BP
    box = (p[0] - rmax, p[1] - rmax, p[0] + rmax, p[1] + rmax)
    F = BP._load_extra(S, base, n, box)
    try:
        P = F.sites(F.probe_via(S.R.VIA_D, S.R.VIA_DRILL), net=n, box=box)
    finally:
        F.extra = []
    pts = sorted((math.hypot(x - p[0], y - p[1]), x, y) for x, y, sl in P if sl >= 0.0)
    out = []
    for d, x, y in pts:
        if d > rmax or (avoid is not None and avoid.contains(Point(x, y))):
            continue
        if all(math.hypot(x - a, y - b) >= spread for a, b in out):
            out.append((x, y))
        if len(out) >= k:
            break
    return out


def via_exit(S, base, n, w, rb, end, site, layer):
    """stub from a loose end to a via at site on the end's layer, then n joined with that layer charged."""
    import exactroute as X
    stub = dict(net=n, layer=layer, w=w, a=[round(end[0], 6), round(end[1], 6)], b=[round(site[0], 6), round(site[1], 6)])
    via = dict(net=n, x=round(site[0], 6), y=round(site[1], 6), d=S.R.VIA_D, drill=S.R.VIA_DRILL)
    t = CP._copy(base)
    t["segments"].append(stub)
    t["vias"].append(via)
    bx = shapely.box(*CP._geom(stub).bounds).buffer(S.R.VIA_D).bounds
    if X.local_check(S.R, t, {n}, bx):
        return None
    r = CP.route_alt(S, t, n, w, rb, soft=CP.layer_soft(S, rb, layer, STRONG))
    if r is None:
        return None
    col_s, col_v = [stub] + list(r[0]), [via] + list(r[1])
    own_s = [s for s in base["segments"] if s["net"] == n]
    own_v = [v for v in base["vias"] if v["net"] == n]
    ks, kv = CP.padded(S.R, n, own_s + col_s, own_v + col_v)
    ids = {id(x) for x in ks} | {id(x) for x in kv}
    if id(via) not in ids:
        return None
    return [s for s in col_s if id(s) in ids], [v for v in col_v if id(v) in ids]


def _with(base, cols):
    t = CP._copy(base)
    for segs, vias in cols:
        t["segments"] += segs
        t["vias"] += vias
    return t


def _kept_outside(S, ripped, n, box):
    """n's board copper (S.cur) that is not in ripped and does not touch the box: the part the box rip pruned."""
    B = shapely.box(*box)
    rs = {id(x) for x in ripped["segments"]}
    rv = {id(x) for x in ripped["vias"]}
    ks = [s for s in S.cur["segments"] if s["net"] == n and id(s) not in rs and not B.intersects(CP._geom(s))]
    kv = [v for v in S.cur["vias"] if v["net"] == n and id(v) not in rv and not B.contains(Point(v["x"], v["y"]))]
    return ks, kv


def _joined(S, ripped, n, col):
    import netplan as NP
    t = dict(segments=[s for s in ripped["segments"] if s["net"] == n] + list(col[0]),
             vias=[v for v in ripped["vias"] if v["net"] == n] + list(col[1]))
    return NP.n_islands(S.R, n, t) <= 1


def alts_for(S, ripped, box, rb, start_cols, log=print, max_sites=4, chain_box_grow=3.0, deadline=None):
    """whole-bundle alternatives for every order flip of the bundles around box.  start_cols: {net: (segs, vias)}
    (the cluster's start columns: the members that keep their copper).  -> [(tag, {net: (segs, vias)})]"""
    import time
    gb = (box[0] - chain_box_grow, box[1] - chain_box_grow, box[2] + chain_box_grow, box[3] + chain_box_grow)
    bn = bundles(S, S.cur, gb)
    ch = chains(bn)
    out = []
    W = {}
    for A, B, oa, ob, fsets in ch:
        members = [n for n in oa if n in start_cols]
        log("  bus %s: %s -> %s, flip sets %s" % (A.layer, " ".join(oa), " ".join(ob), " | ".join("{%s}" % ",".join(f) for f in fsets)))
        if not members:
            continue
        lay = A.layer
        hulls = shapely.union_all([A.hull.buffer(0.15), B.hull.buffer(0.15)])
        for n in oa:
            W[n] = S.net_w(n)
        others_layers = [L for L in S.R.g.layers if L != lay]
        for fs in fsets:
            fs = [f for f in fs if f in start_cols]
            if not fs:
                continue
            keepers = [n for n in members if n not in fs]
            # every other cluster net keeps its start column (the group is then consistent with all of them)
            base0 = _with(ripped, [c for n, c in start_cols.items() if n not in fs])
            for order in itertools.permutations(fs):
                if deadline and time.time() > deadline:
                    return out
                # (a) explicit via outside the bundle at each loose end of the flip net's kept copper
                grp_variants = [dict()]
                for f in order:
                    nxt = []
                    for g in grp_variants:
                        base = _with(base0, list(g.values()))
                        # f's own copper outside the box as it is on the board (the box rip prunes it back to the
                        # pads): the kept bundle stretch ends at the box edge, that loose end is where f leaves
                        kept = _kept_outside(S, ripped, f, box)
                        base = _with(base, [kept])
                        ends = [e for e in loose_ends(S, base, f)]
                        got = 0
                        for e in ends:
                            sites = sites_near(S, base, f, e[:2], k=max_sites, avoid=hulls)
                            log("      %s end %.3f,%.3f %s: sites %s" % (f, e[0], e[1], e[2], " ".join("%.2f,%.2f" % q for q in sites)))
                            for site in sites:
                                col = via_exit(S, base, f, W[f], rb, e[:2], site, e[2])
                                if col is not None:
                                    col = (list(kept[0]) + list(col[0]), list(kept[1]) + list(col[1]))
                                if col is not None and _joined(S, ripped, f, col):
                                    g2 = dict(g)
                                    g2[f] = col
                                    nxt.append(g2)
                                    got += 1
                                    if got >= 2:
                                        break
                            if got >= 2:
                                break
                        # (b) no explicit via: the bundle layer charged, the engine chooses
                        col = CP.route_alt(S, base, f, W[f], rb, soft=CP.layer_soft(S, rb, lay, STRONG))
                        if col is not None:
                            col = (list(kept[0]) + list(col[0]), list(kept[1]) + list(col[1]))
                        if col is not None and _joined(S, ripped, f, col):
                            g2 = dict(g)
                            g2[f] = col
                            nxt.append(g2)
                    grp_variants = nxt[:4]
                    log("    swap {%s} order %s: %s -> %d partial groups" % (",".join(fs), ",".join(order), f, len(grp_variants)))
                    if not grp_variants:
                        break
                for g in grp_variants:
                    if len(g) == len(fs):
                        out.append(("bus-swap{%s}" % ",".join(fs), g))
            # (c) river: the keepers re-routed in the consistent order on the bundle layer, then the flip nets
            for direction, consistent in ((1, False), (-1, False), (1, True), (-1, True)):
                if deadline and time.time() > deadline:
                    return out
                seq = keepers[::direction]
                # consistent: the cluster's other nets keep their start columns (hard), so the group fits them
                base = _with(ripped, [c for n, c in start_cols.items() if n not in members]) if consistent else CP._copy(ripped)
                g = {}
                ok = True
                stay = []
                for L in others_layers:
                    stay += CP.layer_soft(S, rb, L, STRONG)
                for n in seq + list(fs):
                    sf = stay if n in keepers else CP.layer_soft(S, rb, lay, STRONG)
                    col = CP.route_alt(S, base, n, W[n], rb, soft=sf)
                    if col is None or not _joined(S, ripped, n, col):
                        ok = False
                        break
                    g[n] = col
                    base = _with(base, [col])
                log("    river {%s} dir %d%s: %s" % (",".join(fs), direction, " fit" if consistent else "", "joined" if ok else "failed at %s" % n))
                if ok:
                    out.append(("bus-river{%s}%+d%s" % (",".join(fs), direction, "f" if consistent else ""), g))
    return out


# ---------------------------------------------------------------------------------------------- KiCad-gated pick
DAMAGE = {}             # column key -> extra MILP cost (kicad_column_damage x weight), used by select_k


def select_k(pool, nets, conf, none_cost, chg=0.0, nogood=(), zkeep=0.0):
    """clusterplan.select with a change cost per non-start column (fewer nets moved: fewer fill passages cut) and
    no-good cuts (each a list of column keys that may not all be chosen again).  -> {net: Alt or None}"""
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    cols = [(n, a) for n in nets for a in pool[n]]
    idx = {a.key: i for i, (n, a) in enumerate(cols)}
    c = np.array([a.cost() - none_cost.get(n, CP.OPEN) + (0.0 if a.tag == "start" else chg) + DAMAGE.get(a.key, 0.0)
                  for n, a in cols])
    rows = [[idx[a.key] for a in pool[n]] for n in nets if pool[n]]
    pairs = [(idx[k1], idx[k2]) for (k1, k2) in conf if k1 in idx and k2 in idx]
    ng = [[idx[k] for k in g if k in idx] for g in nogood]
    ng = [g for g in ng if g]
    A = lil_matrix((len(rows) + len(pairs) + len(ng), len(cols)))
    ub = []
    r = 0
    for ii in rows:
        for i in ii:
            A[r, i] = 1
        ub.append(1)
        r += 1
    for i, k in pairs:
        A[r, i] = 1
        A[r, k] = 1
        ub.append(1)
        r += 1
    for g in ng:
        for i in g:
            A[r, i] = 1
        ub.append(len(g) - 1)
        r += 1
    res = milp(c, constraints=[LinearConstraint(A.tocsr(), -np.inf, np.array(ub, dtype=float))],
               integrality=np.ones(len(cols)), bounds=Bounds(0, 1), options=dict(time_limit=60))
    sel = {n: None for n in nets}
    if res.x is None:
        return None
    for i, (n, a) in enumerate(cols):
        if res.x[i] > 0.5:
            sel[n] = a
    return sel


def assemble(ripped, sel):
    o = CP._copy(ripped)
    for a in sel.values():
        if a is not None:
            o["segments"] += a.segs
            o["vias"] += a.vias
    return o


def kicad_pick(S, info, k0, j0, chgs=(0.0, 10.0, 40.0, 150.0), per=3, log=print, deadline=None, force=False):
    """re-solve the plan's MILP with change costs and no-good cuts, judge each distinct selection exactly and by
    KiCad; -> (best copper or None, rows).  Accepted: exact violations and open signal joins do not grow, KiCad
    errors do not grow, KiCad items strictly drop."""
    import time
    pool, conf, need, nc, ripped = info["pool"], info["conf"], info["need"], info["none_cost"], info["ripped"]
    seen = set()
    rows = []
    best = None
    v0, u0 = len(j0["viol"]), sum(j0["opens"].values())
    if force:
        # every signal net of the cluster must be joined (the opens of the plan's best): enumerate the joined
        # selections, cheapest first, each one cut off after it was judged
        zr = info.get("zreal", {})
        nc = {n: (c if n in zr else 1e5 * max(1.0, c / CP.OPEN)) for n, c in nc.items()}
    for chg in chgs:
        nogood = []
        for _ in range(per):
            if deadline and time.time() > deadline:
                return best, rows
            sel = select_k(pool, need, conf, nc, chg=chg, nogood=nogood)
            if sel is None:
                break
            ks = [a.key for a in sel.values() if a is not None and a.tag != "start"]
            if force and any(a is None for n, a in sel.items() if n not in info.get("zreal", {})):
                break
            nogood.append((ks or ["-"]) if not force else [a.key for a in sel.values() if a is not None])
            key = tuple(sorted(a.key for a in sel.values() if a is not None))
            if key in seen:
                continue
            seen.add(key)
            cand = assemble(ripped, sel)
            j1 = S.judge(cand)
            v1, u1 = len(j1["viol"]), sum(j1["opens"].values())
            k1 = S.kicad_eval(cand)
            moved = sorted(n for n, a in sel.items() if a is not None and a.tag != "start")
            ok = v1 <= v0 and u1 <= u0 and k1[0] <= k0[0] and k1[0] + k1[1] < k0[0] + k0[1]
            rows.append((chg, v1, u1, k1[0], k1[1], len(moved), ok))
            log("    pick chg %g: exact viol %d opens %d, KiCad %d+%d, %d nets moved (%s)%s" % (
                chg, v1, u1, k1[0], k1[1], len(moved), ",".join(moved), " OK" if ok else ""))
            if ok and (best is None or (k1[0] + k1[1], v1 + u1) < best[0]):
                best = ((k1[0] + k1[1], v1 + u1), cand)
            if not ks:
                break
    return (best[1] if best else None), rows


def kicad_column_damage(S, info, log=print, deadline=None, only_joined=True):
    """KiCad-measured pour damage of every non-start column: the board copper with only that net's copper in the box
    replaced by the column, KiCad unconnected minus the board's (pour splits, mostly: the MILP cannot see the fill).
    -> {column key: damage >= 0}"""
    import time
    pool, ripped, zr = info["pool"], info["ripped"], info.get("zreal", {})
    u0 = S.kicad_eval(S.cur)[1]
    out = {}
    for n, al in pool.items():
        if n in zr:
            continue
        keep_s = [s for s in ripped["segments"] if s["net"] == n]
        keep_v = [v for v in ripped["vias"] if v["net"] == n]
        for a in al:
            if a.tag == "start" or (only_joined and a.opens):
                continue
            if deadline and time.time() > deadline:
                return out
            c = dict(segments=[s for s in S.cur["segments"] if s["net"] != n] + keep_s + a.segs,
                     vias=[v for v in S.cur["vias"] if v["net"] != n] + keep_v + a.vias)
            u1 = S.kicad_eval(c)[1]
            out[a.key] = max(0, u1 - u0)
        log("    damage %s: %s" % (n, " ".join("%s=%d" % (a.tag, out[a.key]) for a in al if a.key in out)))
    return out
