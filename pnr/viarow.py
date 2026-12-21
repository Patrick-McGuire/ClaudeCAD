"""viarow.py - I118: joint via-row solver for bundle layer changes.

k parallel lanes at minimum pitch cannot change layer side by side: a via is wider than a track, so the via of one
lane sits closer to its neighbour lanes than the via-to-track clearance allows (pitch p = w + clr < D_vt =
via_d / 2 + w / 2 + clr).  The vias have to be staggered along the bundle (echelon / two-row / across a corner) and the
neighbours have to jog around them.  This module solves that jointly and exactly.

Problem (one *task* per net): a start end a = (point, outward direction, layer) - the end of the net's lane coming
in - and a target end b = (point, outward direction or None, layer set) - the lane going on, an own track, a pad.
A net whose a layer is not in b's layers changes layer (one via); the others stay on their layer and may jog.

  * rule numbers (`rules`): pitch p, D_vt (via centre to a neighbour track centre: copper and hole clearance), D_vv
    (via to via: copper, hole-to-hole, drill-to-copper), J = D_vt - p (the jog a neighbour lane needs past a via on
    the lane line), the echelon stagger s_e = sqrt(D_vv^2 - D_vt^2) of two neighbour vias, the corner stagger D_vt per
    axis;
  * waypoints per net: a lattice in the frame of its start end (along u, across n; step 0.05 mm by default) and of its
    target end, plus the analytic pattern seeds (echelon both ways, two-row, split-sides) at the exact rule distances;
  * candidates per net: start -> octilinear 2-leg path -> waypoint (the via of a changing net) -> octilinear 2-leg path
    -> target, both bend orders; non-changing nets of a straight bundle also get flat trapezoid bulges (two
    waypoints); turns sharper than 90 degrees are refused;
  * every candidate is checked exactly against everything that is not a task net's new copper (pads with class /
    local clearance and arc error, tracks, vias, holes, board edge, keep-outs: the corridor obstacle model; the via
    site with viasites' exact slack), and every pair of candidates of two nets exactly against each other (track /
    track per layer, via / track with copper and hole clearance, via / via with copper, hole-to-hole and
    drill-to-copper);
  * exact branch and bound picks the conflict-free set with the least cost (length + 0.1 per bend + 0.3 per
    90-degree turn + 2 per via); the result is checked by the exact judge (geomcheck); a violation it finds is added
    as a nogood (candidate or pair) and the solve repeats.

API
  rules(R, nets, w, vd, vdr) -> dict
  solve(R, route, tasks, ...) -> (route or None, report lines, info)
  zone_tasks(R, route, nets, box, ...) -> (ripped route, tasks)      ends of the nets cut at a zone box
Toolbox command (pnr/toolbox/session.py): viarow (see its help line).  corridor.py uses solve() as the joint
layer-change step of a corridor end when the spec says viarow (opt-in).
"""
import itertools
import math

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point

import geomcheck

TOL = 1e-6
MARGIN = 0.0003         # model slack demanded on every exact distance (coordinates are rounded to 1e-4 on export)


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _r(p):
    return [round(p[0], 4), round(p[1], 4)]


def _unit(a, b):
    L = _d(a, b)
    return ((b[0] - a[0]) / L, (b[1] - a[1]) / L)


class End:
    """p: point; u: outward unit direction (into the change zone; None for a pad / mid-track target); layers: set"""

    def __init__(self, p, u, layers, pad=None):
        self.p = (float(p[0]), float(p[1]))
        self.u = None if u is None else (float(u[0]), float(u[1]))
        self.layers = set(layers) if not isinstance(layers, str) else {layers}
        self.pad = pad

    def __repr__(self):
        return "End(%s %s %s)" % (self.p, self.u, sorted(self.layers))


# ------------------------------------------------------------------------------------------------ rule numbers
def clr_pair(R, a, b):
    return max(R.clr(a), R.clr(b))


def rules(R, nets, w, vd=None, vdr=None):
    """the rule distances of a via row for these nets (w: {net: width})"""
    vd = vd or R.VIA_D
    vdr = vdr or R.VIA_DRILL
    c = max(R.clr(n) for n in nets)
    wm = max(w[n] for n in nets)
    p = min(w[a] / 2 + w[b] / 2 + clr_pair(R, a, b) for a in nets for b in nets if a != b) if len(nets) > 1 else wm + c
    dvt = max(vd / 2 + wm / 2 + c, vdr / 2 + wm / 2 + R.HOLE_CLR)
    dvv = max(vd + c, vdr + R.H2H, vdr / 2 + R.HOLE_CLR + vd / 2)
    J = max(0.0, dvt - p)
    se = math.sqrt(max(0.0, dvv * dvv - dvt * dvt))
    return dict(p=p, dvt=dvt, dvv=dvv, J=J, s_echelon=se, s_corner=dvt, vd=vd, vdr=vdr, clr=c, w=wm)


def rules_text(Q, k):
    two = Q["s_echelon"]
    return ("rules: pitch %.4f, via %.3f/%.3f, via-track %.4f, via-via %.4f -> neighbour jog J %.4f, echelon stagger "
            "%.4f (k=%d: %.3f mm along, bundle widens %.3f), two-row stagger %.4f (spread to pitch %.4f, %.3f mm along), "
            "corner stagger %.4f per axis" % (
                Q["p"], Q["vd"], Q["vdr"], Q["dvt"], Q["dvv"], Q["J"], Q["s_echelon"], k, (k - 1) * Q["s_echelon"],
                (k - 1) * Q["J"], two, Q["dvt"], two if k > 1 else 0.0, Q["s_corner"]))


# ------------------------------------------------------------------------------------------------ paths
def octi(a, b):
    """the two octilinear two-leg paths a -> b (straight first / diagonal first); one if a-b is octilinear"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    ax, ay = abs(dx), abs(dy)
    if ax < TOL or ay < TOL or abs(ax - ay) < TOL:
        return [[tuple(a), tuple(b)]]
    sx, sy = math.copysign(1, dx), math.copysign(1, dy)
    m = min(ax, ay)
    p1 = (b[0] - sx * m, b[1] - sy * m)
    p2 = (a[0] + sx * m, a[1] + sy * m)
    return [[tuple(a), p1, tuple(b)], [tuple(a), p2, tuple(b)]]


def _clean(pts):
    q = [tuple(pts[0])]
    for p in pts[1:]:
        if _d(p, q[-1]) > 1e-5:
            q.append(tuple(p))
    k = 1
    while k < len(q) - 1:
        a, b, c = q[k - 1], q[k], q[k + 1]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        dt = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])
        if abs(cr) < 1e-9 and dt > 0:
            del q[k]
        else:
            k += 1
    return q


def _turns(dirs):
    """(bends, right-angle turns, too sharp?) of a direction sequence"""
    nb = n90 = 0
    for d0, d1 in zip(dirs, dirs[1:]):
        c = d0[0] * d1[0] + d0[1] * d1[1]
        if c > 1 - 1e-6:
            continue
        if c < -1e-6:
            return nb, n90, True
        nb += 1
        if c < 0.5:
            n90 += 1
    return nb, n90, False


def _path_cost(legs, a, b, nvia):
    """legs [(layer, pts)] -> (cost, bends) or None (a turn sharper than 90 degrees)"""
    dirs = []
    if a.u is not None:
        dirs.append(a.u)
    L = 0.0
    for _, pts in legs:
        for k in range(len(pts) - 1):
            if _d(pts[k], pts[k + 1]) > 1e-5:
                dirs.append(_unit(pts[k], pts[k + 1]))
                L += _d(pts[k], pts[k + 1])
    if b.u is not None:
        dirs.append((-b.u[0], -b.u[1]))
    # a via resets the direction (the two legs meet at the via, any angle is fine there)
    nb, n90, bad = 0, 0, False
    if nvia:
        k0 = len(legs[0][1]) - 1 + (1 if a.u is not None else 0)
        segs = [dirs[:k0], dirs[k0:]]
    else:
        segs = [dirs]
    for ds in segs:
        x, y, z = _turns(ds)
        nb += x; n90 += y; bad = bad or z
    if bad:
        return None
    return L + 0.1 * nb + 0.3 * n90 + 2.0 * nvia, nb


def _leg_cost(pts, u_in, u_out):
    """(cost, bends) of one leg (u_in: direction arriving at its first point, u_out: outward direction of the lane at
    its last point) or None (a turn sharper than 90 degrees)"""
    dirs = [u_in] if u_in is not None else []
    L = 0.0
    for k in range(len(pts) - 1):
        if _d(pts[k], pts[k + 1]) > 1e-5:
            dirs.append(_unit(pts[k], pts[k + 1]))
            L += _d(pts[k], pts[k + 1])
    if u_out is not None:
        dirs.append((-u_out[0], -u_out[1]))
    nb, n90, bad = _turns(dirs)
    if bad:
        return None
    return L + 0.1 * nb + 0.3 * n90, nb


def dev_span(t, c, u0=None):
    """(min, max) along the task's start direction of the candidate's vertices off its start lane line and its via
    (None if it never leaves the lane line): where the change happens"""
    u = t["a"].u
    if u is None:
        return None
    n = (-u[1], u[0])
    ref = t["a"].p[0] * n[0] + t["a"].p[1] * n[1]
    v = u0 or u            # project onto u0 (a common bundle direction) when given
    pr = []
    for L, pts in c.legs:
        for q in pts:
            if abs(q[0] * n[0] + q[1] * n[1] - ref) > 1e-4:
                pr.append(q[0] * v[0] + q[1] * v[1])
    if c.via is not None:
        pr.append(c.via[0] * v[0] + c.via[1] * v[1])
    return (min(pr), max(pr)) if pr else None


COMPACT = 0.01          # cost per mm of a candidate's change span (ties of equal length: the compact pattern)


class Cand:
    __slots__ = ("net", "legs", "via", "cost", "bends", "g", "gv", "gall", "key", "bb")


def _mk(net, legs, via, cost, bends):
    c = Cand()
    c.net, c.legs, c.via, c.cost, c.bends = net, legs, via, cost, bends
    c.g = {}
    for L, pts in legs:
        if len(pts) > 1:
            c.g.setdefault(L, []).append(pts)
    c.g = {L: (LineString(v[0]) if len(v) == 1 else MultiLineString(v)) for L, v in c.g.items()}
    c.gv = Point(via) if via is not None else None
    gs = list(c.g.values())
    c.gall = gs[0] if len(gs) == 1 else (shapely.union_all(gs) if gs else None)
    c.bb = None
    c.key = (tuple(tuple(_r(p)) for _, pts in legs for p in pts), None if via is None else tuple(_r(via)))
    return c


# ------------------------------------------------------------------------------------------------ obstacles
def _obstacles(R, route, layer, box, exclude_ids=()):
    import corridor as CO
    B = shapely.box(*box)
    ex = set(exclude_ids)
    r2 = dict(route, segments=[s for s in route["segments"] if id(s) not in ex], vias=[v for v in route["vias"] if id(v) not in ex])
    obs = [o for o in CO.obstacles(R, r2, set(), layer) if o[0].intersects(B) or o[3] == "board edge"]
    return obs


class _Layer:
    def __init__(self, obs):
        self.obs = obs
        self.geoms = np.array([o[0] for o in obs], dtype=object)
        self.tree = shapely.STRtree(self.geoms) if len(obs) else None

    def lims(self, net):
        return np.array([o[1] + o[2](net) for o in self.obs]) if self.obs else np.zeros(0)

    def nets(self):
        return [o[4] for o in self.obs]


def _track_ok(LY, net, w, geoms):
    """bool array: each geometry (tracks of net, width w) clears every obstacle of the layer (own net excluded)"""
    n = len(geoms)
    ok = np.ones(n, bool)
    if LY.tree is None or not n:
        return ok
    lim = LY.lims(net)
    onet = LY.nets()
    own = np.array([x == net for x in onet])
    dmax = float(lim.max()) + w / 2 + MARGIN + 0.01
    G = np.array(geoms, dtype=object)
    ii, jj = LY.tree.query(G, predicate="dwithin", distance=dmax)
    if not len(ii):
        return ok
    keep = ~own[jj]
    ii, jj = ii[keep], jj[keep]
    d = shapely.distance(G[ii], LY.geoms[jj]) - lim[jj] - w / 2
    bad = d < MARGIN
    ok[np.unique(ii[bad])] = False
    # a track must stay inside the board outline
    return ok


def _via_slack(R, route, net, pts, vd, vdr, box, exclude_ids=()):
    """exact via-site slack (viasites) at points for net, against every other net's copper / pads / drills / edge"""
    import viasites
    if not len(pts):
        return np.zeros(0)
    if not hasattr(R, "_vs_fixed"):
        R._vs_fixed = viasites.Fixed(R.g.bd, R.su)
    F = R._vs_fixed
    F.extra = []
    B = shapely.box(*box)
    ex = set(exclude_ids)
    for s in route["segments"]:
        if s["net"] != net and id(s) not in ex:
            g = LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"])
            if B.intersects(g):
                F.add_track([tuple(s["a"]), tuple(s["b"])], s["w"], s["layer"], s["net"])
    for v in route["vias"]:
        if v["net"] != net and id(v) not in ex and B.contains(Point(v["x"], v["y"])):
            F.add_via(v["x"], v["y"], v["d"], v["drill"], v["net"])
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    sl = F.slack(xs, ys, F.probe_via(vd, vdr), net=net)
    F.extra = []
    return sl


# ------------------------------------------------------------------------------------------------ candidates
def _frame_pts(e, alphas, betas):
    u = e.u
    n = (-u[1], u[0])
    return [(e.p[0] + u[0] * a + n[0] * b, e.p[1] + u[1] * a + n[1] * b) for a in alphas for b in betas]


def _seeds(tasks, Q):
    """analytic pattern seeds for a straight bundle (all start ends parallel): via positions of echelon (both lateral
    senses, both along orders), two-row (spread to pitch D_vt) and split-sides (half the vias outside each side)"""
    out = {i: [] for i in range(len(tasks))}
    ch = [i for i, t in enumerate(tasks) if t["change"] and t["a"].u is not None]
    if len(ch) < 1:
        return out
    u = tasks[ch[0]]["a"].u
    if any(abs(tasks[i]["a"].u[0] * u[0] + tasks[i]["a"].u[1] * u[1] - 1) > 1e-6 for i in ch):
        return out
    n = (-u[1], u[0])
    # lateral order of the changing lanes and the common along origin (the furthest start end)
    lat = {i: tasks[i]["a"].p[0] * n[0] + tasks[i]["a"].p[1] * n[1] for i in ch}
    alo = {i: tasks[i]["a"].p[0] * u[0] + tasks[i]["a"].p[1] * u[1] for i in ch}
    t0 = max(alo.values())
    order = sorted(ch, key=lambda i: -lat[i])
    k = len(order)
    J, dvt, se = Q["J"], Q["dvt"], Q["s_echelon"]

    def put(i, al, la):
        e = tasks[i]["a"]
        da, db = al - alo[i], la - lat[i]
        out[i].append((e.p[0] + u[0] * da + n[0] * db, e.p[1] + u[1] * da + n[1] * db))
    for lead in (0.2, 0.4, 0.6, 1.0):
        for sense in (+1, -1):
            for rev in (False, True):
                oo = order[::-1] if rev else order
                for r, i in enumerate(oo):
                    put(i, t0 + lead + r * se, lat[i] + sense * (1 if not rev else -1) * (-r * J))
            # two-row: spread to pitch D_vt about the bundle centre, alternate rows
            c = sum(lat.values()) / k
            for r, i in enumerate(order):
                put(i, t0 + lead + (r % 2) * se, c + ((k - 1) / 2 - r) * dvt)
            # split-sides: upper half outside the top lane, lower half outside the bottom lane
            top, bot = lat[order[0]], lat[order[-1]]
            h = (k + 1) // 2
            for r, i in enumerate(order):
                if r < h:
                    put(i, t0 + lead + (h - 1 - r) * se, top + dvt * (h - r) - (h - r) * 0.0)
                else:
                    put(i, t0 + lead + (r - h) * se, bot - dvt * (r - h + 1))
    return out


def inline_patterns(tasks, Q, margin=0.002):
    """joint spread / two-row patterns of a straight bundle (every task's start and target ends face each other on one
    lateral line): the lanes fan out to pitch D_vt where a changing lane has a neighbour (staggered 45-degree jogs,
    outer lanes first, so parallel diagonals stay a pitch apart), the vias sit on the spread lanes - neighbouring
    changing lanes alternate between two rows s_e apart - and the lanes fan back in (mirror image).
    -> (patterns [{task index: (legs, via or None)}], zone length needed, info text) or ([], None, why)"""
    k = len(tasks)
    if any(t["a"].u is None or t["b"].u is None or not _facing(t["a"], t["b"]) for t in tasks):
        return [], None, "not a straight bundle"
    u = tasks[0]["a"].u
    if any(abs(t["a"].u[0] * u[0] + t["a"].u[1] * u[1] - 1) > 1e-6 for t in tasks):
        return [], None, "lanes not parallel"
    n = (-u[1], u[0])
    lat = [t["a"].p[0] * n[0] + t["a"].p[1] * n[1] for t in tasks]
    ta = [t["a"].p[0] * u[0] + t["a"].p[1] * u[1] for t in tasks]
    tb = [t["b"].p[0] * u[0] + t["b"].p[1] * u[1] for t in tasks]
    order = sorted(range(k), key=lambda i: -lat[i])          # top (+n) first
    ch = [tasks[i]["change"] for i in order]
    if not any(ch):
        return [], None, "no layer change"
    P = Q["dvt"] + margin
    p = Q["p"]
    gaps = [P if (ch[r] or ch[r + 1]) else max(p, lat[order[r]] - lat[order[r + 1]]) for r in range(k - 1)]
    z = [0.0]
    for gp in gaps:
        z.append(z[-1] - gp)
    o = [lat[i] for i in order]
    sh = sorted(o[r] - z[r] for r in range(k))[k // 2] if k % 2 else \
        sum(sorted(o[r] - z[r] for r in range(k))[k // 2 - 1:k // 2 + 1]) / 2
    y = [z[r] + sh for r in range(k)]
    D = [y[r] - o[r] for r in range(k)]
    g = (math.sqrt(2) - 1) * max(p, 1e-9) + margin
    s = [0.0] * k
    up = [r for r in range(k) if D[r] > 1e-9]
    dn = [r for r in range(k) if D[r] < -1e-9]
    for q, r in enumerate(sorted(up)):
        s[r] = q * g
    for q, r in enumerate(sorted(dn, reverse=True)):
        s[r] = q * g
    # a top up-mover starts first (rank 0), the next one below g later, ..; down-movers mirrored from the bottom
    tj = max([s[r] + abs(D[r]) for r in range(k)] + [0.0])
    se = Q["s_echelon"] + margin
    pats, need = [], None
    t0 = max(ta)
    room = min(tb) - t0
    for d0 in ((math.sqrt(2) - 1) * Q["dvt"] + margin, Q["dvt"]):
        for first in (0, 1):
            row = [None] * k
            cur = None
            for r in range(k):
                if not ch[r]:
                    cur = None
                    continue
                cur = first if cur is None else 1 - cur
                row[r] = cur
            two = any(row[r] is not None and row[r + 1] is not None for r in range(k - 1))
            tA = tj + d0
            tB = tA + (se if two else 0.0)
            T = tA + tB
            need = T if need is None else min(need, T)
            if T > room + 1e-9:
                continue
            pat = {}
            for r, i in enumerate(order):
                pt = lambda tt, yy: (u[0] * tt + n[0] * yy, u[1] * tt + n[1] * yy)
                a_ = abs(D[r])
                path = [tasks[i]["a"].p, pt(t0 + s[r], o[r]), pt(t0 + s[r] + a_, y[r]),
                        pt(t0 + T - s[r] - a_, y[r]), pt(t0 + T - s[r], o[r]), tasks[i]["b"].p]
                if not ch[r]:
                    pat[i] = ([(tasks[i]["layer"], _clean(path))], None)
                    continue
                tv = t0 + (tA if (row[r] == 0) else tB)
                v = pt(tv, y[r])
                h1 = [q for q in path[:3]] + [v]
                h2 = [v] + [q for q in path[3:]]
                pat[i] = ([(tasks[i]["layer"], _clean(h1)), (tasks[i]["to"], _clean(h2))], v)
            pats.append(pat)
    info = "spread / two-row pattern: lanes to pitch %.4f, jog %.3f mm, zone needs %.3f mm (room %.3f)" % (
        P, tj, need, room)
    return pats, need, info


def candidates(R, route, task, LYS, Q, box, step=0.05, reach=3.0, seeds=(), maxc=400, exclude_ids=(), log=None):
    """the exactly legal (against the fixed copper) candidate paths of one task, cheapest first (best per waypoint)"""
    net, a, b, w = task["net"], task["a"], task["b"], task["w"]
    La = task["layer"]
    change = task["change"]
    Lb = task["to"]
    vd, vdr = Q["vd"], Q["vdr"]
    span = max(_d(a.p, b.p), 0.5)
    alph = np.arange(0.0, min(reach, span + 1.5) + 1e-9, step)
    bmax = Q["dvt"] + Q["p"] * 2 + Q["J"] * 3
    beta = np.arange(-bmax, bmax + 1e-9, step)
    wps = []
    if a.u is not None:
        wps += _frame_pts(a, alph, beta)
    if b.u is not None and (change or not _facing(a, b)):
        wps += _frame_pts(b, alph, beta)
    if a.u is None and b.u is None:
        f = End(a.p, _unit(a.p, b.p) if _d(a.p, b.p) > 1e-6 else (1, 0), a.layers)
        wps += _frame_pts(f, alph, beta)
    wps += list(seeds)
    wps = [p for p in wps if box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]]
    # dedupe at 1e-4
    seen, W = set(), []
    for p in wps:
        k_ = (round(p[0], 4), round(p[1], 4))
        if k_ not in seen:
            seen.add(k_); W.append(k_)
    cands = []
    if change:
        sl = _via_slack(R, route, net, W, vd, vdr, box, exclude_ids)
        W = [p for p, s in zip(W, sl) if s >= MARGIN]
        # the two legs (start -> via on the start layer, via -> target on the target layer) are independent against
        # the fixed copper: check every leg once, then join the 2 cheapest legal legs of each side per via site
        best = {}
        for side, e, L, exts in (("a", a, La, EXT_A), ("b", b, Lb, EXT_B)):
            legs, own = [], []
            for wi, m in enumerate(W):
                for p in _via_legs(e, m, exts):
                    p = _clean(p if side == "a" else p[::-1])
                    lc = _leg_cost(p, a.u if side == "a" else None, None if side == "a" else b.u)
                    if lc is not None and len(p) > 1:
                        legs.append((lc, p)); own.append(wi)
            okl = _track_ok(LYS[L], net, w, [LineString(p) for _, p in legs]) if legs else []
            bs = {}
            for (lc, p), wi, o in zip(legs, own, okl):
                if o:
                    bs.setdefault(wi, []).append((lc, p))
            for wi in bs:
                # the cheapest leg per shape (direction leaving the end, length of that first run in 0.2 mm bins,
                # direction into the via): equal-cost legs of one shape are interchangeable, different shapes (and
                # jog positions) clear different neighbours
                shp = {}
                for lc, p in sorted(bs[wi], key=lambda x: (x[0][0], x[0][1])):
                    q = p if side == "a" else p[::-1]
                    key = (_dkey(q[0], q[1]), _dkey(q[-2], q[-1]), round(_d(q[0], q[1]) / 0.2))
                    if key not in shp:
                        shp[key] = (lc, p)
                bs[wi] = list(shp.values())[:LEGS_KEEP]
            best[side] = bs
        for wi, m in enumerate(W):
            for (ca, pa) in best["a"].get(wi, []):
                for (cb, pb) in best["b"].get(wi, []):
                    cands.append(_mk(net, [(La, pa), (Lb, pb)], m, ca[0] + cb[0] + 2.0, ca[1] + cb[1]))
    else:
        ends = [None] + W
        for m in ends:
            pths = [[a.p, b.p]] if m is None and _straight_ok(a, b) else []
            if m is None:
                pths += octi(a.p, b.p)
            else:
                for p1 in octi(a.p, m):
                    for p2 in octi(m, b.p):
                        pths.append(list(p1) + list(p2[1:]))
            for pth in pths:
                legs = [(La, _clean(pth))]
                pc = _path_cost(legs, a, b, 0)
                if pc is not None:
                    cands.append(_mk(net, legs, None, pc[0], pc[1]))
        # flat trapezoid bulges of a straight lane (start and target on one line, facing each other)
        if a.u is not None and b.u is not None and _facing(a, b):
            u = a.u
            n = (-u[1], u[0])
            Lt = _d(a.p, b.p)
            for bb in beta:
                if abs(bb) < 1e-9:
                    continue
                for a1 in np.arange(0.0, Lt, step * 2):
                    for a2 in np.arange(a1 + abs(bb) * 2, Lt + 1e-9, step * 2):
                        q = [a.p,
                             (a.p[0] + u[0] * a1, a.p[1] + u[1] * a1),
                             (a.p[0] + u[0] * (a1 + abs(bb)) + n[0] * bb, a.p[1] + u[1] * (a1 + abs(bb)) + n[1] * bb),
                             (a.p[0] + u[0] * (a2 - abs(bb)) + n[0] * bb, a.p[1] + u[1] * (a2 - abs(bb)) + n[1] * bb),
                             (a.p[0] + u[0] * a2, a.p[1] + u[1] * a2), b.p]
                        legs = [(La, _clean(q))]
                        pc = _path_cost(legs, a, b, 0)
                        if pc is not None:
                            cands.append(_mk(net, legs, None, pc[0], pc[1]))
    # fixed-copper legality per layer
    ok = np.ones(len(cands), bool)
    for L in {L for c in cands for L in c.g}:
        idx = [k for k, c in enumerate(cands) if L in c.g]
        okL = _track_ok(LYS[L], net, w, [cands[k].g[L] for k in idx])
        for k, o in zip(idx, okL):
            if not o:
                ok[k] = False
    # inside the outline (with edge clearance: the edge is an obstacle already)
    cands = [c for c, o in zip(cands, ok) if o]
    for c in cands:
        sp = dev_span(task, c)
        c.cost += COMPACT * (sp[1] - sp[0] if sp else 0.0)
    cands.sort(key=lambda c: (c.cost, c.bends))
    # dedupe identical copper, keep the best per via site / per path
    out, seen, per = [], set(), {}
    for c in cands:
        if c.key in seen:
            continue
        seen.add(c.key)
        # the full list keeps at most PER_SITE candidates per via site (or mid point): sites, not leg variants,
        # are what a joint pattern runs out of
        p = c.via if c.via is not None else c.legs[0][1][len(c.legs[0][1]) // 2]
        sk = (round(p[0], 3), round(p[1], 3))
        if per.get(sk, 0) >= PER_SITE:
            continue
        per[sk] = per.get(sk, 0) + 1
        out.append(c)
    return _diverse(out, maxc), out[:FULLMAX]


FULLMAX = 12000
PER_SITE = 4
LEGS_KEEP = 12         # legal leg shapes kept per side and via site (cheapest first)


def _dkey(p, q):
    u = _unit(p, q) if _d(p, q) > 1e-9 else (0.0, 0.0)
    return (round(u[0], 2), round(u[1], 2))
EXT_A = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
EXT_B = (0.0, 0.2, 0.35, 0.5, 0.75, 1.0)


def _via_legs(e, m, exts):
    """paths from end e to waypoint m: straight out of e by lam (along its direction), then octilinear 2-leg"""
    out = []
    lams = exts if e.u is not None else (0.0,)
    for lam in lams:
        q = (e.p[0] + e.u[0] * lam, e.p[1] + e.u[1] * lam) if lam > 0 else e.p
        if lam > 0 and _d(q, m) < 1e-4:
            continue
        for pth in octi(q, m):
            out.append(([e.p] if lam > 0 else []) + list(pth))
    return out


def _diverse(cs, maxc):
    """the cheapest maxc candidates, but at most 3 per 0.1 mm cell of the via / mid point (a joint pattern may need a
    costlier site for one net)"""
    if len(cs) <= maxc:
        return cs
    cnt, out, rest = {}, [], []
    for c in cs:
        p = c.via if c.via is not None else c.legs[0][1][len(c.legs[0][1]) // 2]
        k = (round(p[0] / 0.1), round(p[1] / 0.1))
        if cnt.get(k, 0) < 3:
            cnt[k] = cnt.get(k, 0) + 1
            out.append(c)
        else:
            rest.append(c)
        if len(out) >= maxc:
            break
    return out


def _straight_ok(a, b):
    return True


def _facing(a, b):
    """start and target ends on one straight line, pointing at each other"""
    if a.u is None or b.u is None:
        return False
    if abs(a.u[0] * b.u[0] + a.u[1] * b.u[1] + 1) > 1e-6:
        return False
    v = (b.p[0] - a.p[0], b.p[1] - a.p[1])
    return abs(v[0] * a.u[1] - v[1] * a.u[0]) < 1e-4 and v[0] * a.u[0] + v[1] * a.u[1] > 0


# ------------------------------------------------------------------------------------------------ pairwise
def _bounds(cs):
    out = np.zeros((len(cs), 4))
    for k, x in enumerate(cs):
        if getattr(x, "bb", None) is None:
            gs = [g for g in (x.gall, x.gv) if g is not None]
            x.bb = np.array(shapely.union_all(gs).bounds) if gs else np.array([0.0, 0.0, 0.0, 0.0])
        out[k] = x.bb
    return out


def _conf(R, ci, cj, wi, wj, ni, nj, Q):
    """bool matrix (len ci x len cj): True = the two candidates conflict (exact distances; pairs whose bounding
    boxes are further apart than the largest clearance distance are skipped)"""
    c = clr_pair(R, ni, nj)
    vd, vdr = Q["vd"], Q["vdr"]
    nI, nJ = len(ci), len(cj)
    C = np.zeros((nI, nJ), bool)
    if not nI or not nJ:
        return C
    thr = max(Q["dvv"], vd / 2 + max(wi, wj) / 2 + c, vdr / 2 + max(wi, wj) / 2 + R.HOLE_CLR, (wi + wj) / 2 + c) + 0.01
    Bi, Bj = _bounds(ci), _bounds(cj)
    gx = np.maximum(Bj[None, :, 0] - Bi[:, None, 2], Bi[:, None, 0] - Bj[None, :, 2])
    gy = np.maximum(Bj[None, :, 1] - Bi[:, None, 3], Bi[:, None, 1] - Bj[None, :, 3])
    near = np.maximum(gx, gy) < thr
    ii, jj = np.nonzero(near)
    if not len(ii):
        return C
    E = shapely.Point()

    def arr(cs, f, idx):
        return np.array([f(cs[t]) if f(cs[t]) is not None else E for t in idx], dtype=object)
    bad = np.zeros(len(ii), bool)
    layers = {L for x in ci for L in x.g} & {L for x in cj for L in x.g}
    for L in layers:
        d = shapely.distance(arr(ci, lambda x: x.g.get(L), ii), arr(cj, lambda x: x.g.get(L), jj))
        bad |= np.nan_to_num(d, nan=9e9) < (wi + wj) / 2 + c + MARGIN
    Ai, Aj = arr(ci, lambda x: x.gall, ii), arr(cj, lambda x: x.gall, jj)
    Vi, Vj = arr(ci, lambda x: x.gv, ii), arr(cj, lambda x: x.gv, jj)
    d = np.nan_to_num(shapely.distance(Vi, Aj), nan=9e9)
    bad |= (d < vd / 2 + wj / 2 + c + MARGIN) | (d < vdr / 2 + wj / 2 + R.HOLE_CLR + MARGIN)
    d = np.nan_to_num(shapely.distance(Ai, Vj), nan=9e9)
    bad |= (d < vd / 2 + wi / 2 + c + MARGIN) | (d < vdr / 2 + wi / 2 + R.HOLE_CLR + MARGIN)
    d = np.nan_to_num(shapely.distance(Vi, Vj), nan=9e9)
    bad |= d < Q["dvv"] + MARGIN
    C[ii[bad], jj[bad]] = True
    return C


# ------------------------------------------------------------------------------------------------ branch and bound
def bnb(costs, compat, budget=60.0):
    """exact min-cost choice of one candidate per net with every chosen pair compatible.
    costs: [np.array]; compat[(i, j)] (i < j): bool matrix.  -> (total, [index per net]) or None"""
    import time
    k = len(costs)
    order = sorted(range(k), key=lambda i: len(costs[i]))
    best = [math.inf, None]
    t0 = time.time()
    nodes = [0]

    def rec(t, chosen, masks, acc):
        if time.time() - t0 > budget:
            return
        if t == k:
            if acc < best[0]:
                best[0], best[1] = acc, dict(chosen)
            return
        i = order[t]
        allowed = np.nonzero(masks[i])[0]
        if not len(allowed):
            return
        # lower bound: the cheapest allowed candidate of every net still open
        lb = acc + sum(float(costs[j][masks[j]].min()) if masks[j].any() else math.inf for j in order[t:])
        if lb >= best[0] - 1e-9:
            return
        for ci in allowed[np.argsort(costs[i][allowed], kind="stable")]:
            c = acc + float(costs[i][ci])
            nodes[0] += 1
            nm = dict(masks)
            dead = False
            for j in order[t + 1:]:
                M = compat[(i, j)][ci, :] if i < j else compat[(j, i)][:, ci]
                nm[j] = masks[j] & M
                if not nm[j].any():
                    dead = True
                    break
            if dead:
                continue
            rest = sum(float(costs[j][nm[j]].min()) for j in order[t + 1:])
            if c + rest >= best[0] - 1e-9:
                continue
            chosen[i] = int(ci)
            rec(t + 1, chosen, nm, c)
            del chosen[i]
    rec(0, {}, {i: np.ones(len(costs[i]), bool) for i in range(k)}, 0.0)
    if best[1] is None:
        return None, nodes[0]
    return (best[0], [best[1][i] for i in range(k)]), nodes[0]


# ------------------------------------------------------------------------------------------------ solve
def _box(tasks, grow):
    xs = [t[e].p[0] for t in tasks for e in ("a", "b")]
    ys = [t[e].p[1] for t in tasks for e in ("a", "b")]
    return (min(xs) - grow, min(ys) - grow, max(xs) + grow, max(ys) + grow)


def copper_of(c, w, vd, vdr):
    segs = []
    for L, pts in c.legs:
        for k in range(len(pts) - 1):
            if _d(pts[k], pts[k + 1]) > 1e-4:
                segs.append(dict(net=c.net, layer=L, w=w, a=_r(pts[k]), b=_r(pts[k + 1])))
    vias = [dict(net=c.net, x=round(c.via[0], 4), y=round(c.via[1], 4), d=vd, drill=vdr)] if c.via is not None else []
    return segs, vias


def describe(tasks, chosen, Q):
    """pattern summary: via positions along / across the bundle (frame of the first changing net's start end)"""
    ch = [(t, c) for t, c in zip(tasks, chosen) if c.via is not None]
    out = []
    if ch:
        e = ch[0][0]["a"]
        u = e.u or (1.0, 0.0)
        n = (-u[1], u[0])
        al = [((c.via[0] - e.p[0]) * u[0] + (c.via[1] - e.p[1]) * u[1]) for _, c in ch]
        la = [((c.via[0] - e.p[0]) * n[0] + (c.via[1] - e.p[1]) * n[1]) for _, c in ch]
        rows = len({round(x / 0.05) for x in al})
        kind = "one row" if rows == 1 else "two-row" if rows == 2 and len(ch) > 2 else "echelon"
        out.append("  pattern %s: vias %s; along %s, across %s" % (
            kind, " ".join("(%.4f,%.4f)" % c.via for _, c in ch), " ".join("%.3f" % x for x in al),
            " ".join("%.3f" % x for x in la)))
    # bundle length the change needs: extent of the new copper along the start direction
    if tasks[0]["a"].u is not None:
        # the bundle length the change takes: the along-extent of every vertex / via off its own start lane line
        u = tasks[0]["a"].u
        n = (-u[1], u[0])
        pr = []
        for t, c in zip(tasks, chosen):
            sp = dev_span(t, c, u)
            if sp:
                pr += list(sp)
        out.append("  change takes %.3f mm along the bundle; copper %.3f mm, %d bends, %d vias" % (
            (max(pr) - min(pr)) if pr else 0.0,
            sum(sum(_d(p[k], p[k + 1]) for k in range(len(p) - 1)) for c in chosen for _, p in c.legs),
            sum(c.bends for c in chosen), sum(1 for c in chosen if c.via is not None)))
    return out


def _near_new(R, vi, new_s, new_v):
    gs = [LineString([s["a"], s["b"]]) for s in new_s if s["a"] != s["b"]] + [Point(v["x"], v["y"]) for v in new_v]
    if not gs:
        return []
    G = shapely.union_all(gs)
    reach = R.VIA_D / 2 + R.CLR_MAX + 0.3
    return [v for v in vi if G.distance(Point(v[3], v[4])) <= reach]


def solve(R, route, tasks, vd=None, vdr=None, step=0.05, reach=3.0, grow=1.2, maxc=400, budget=120.0, log=None,
          exclude_ids=(), rounds=12):
    """tasks: [dict(net, a=End, b=End, w)] (layer = a's layer; change if it is not in b's layers; to = b's layer)
    -> (route with the copper, report lines, info) or (None, report lines, info)"""
    import time
    import viashift as VS
    log = log or (lambda s: None)
    t0 = time.time()
    rep = []
    nets = [t["net"] for t in tasks]
    for t in tasks:
        a, b = t["a"], t["b"]
        t["layer"] = sorted(a.layers)[0]
        t["change"] = t["layer"] not in b.layers
        t["to"] = sorted(b.layers)[0] if t["change"] else t["layer"]
    Q = rules(R, nets, {t["net"]: t["w"] for t in tasks}, vd, vdr)
    rep.append("  " + rules_text(Q, sum(1 for t in tasks if t["change"])))
    box = _box(tasks, grow)
    layers = {t["layer"] for t in tasks} | {t["to"] for t in tasks}
    LYS = {L: _Layer(_obstacles(R, route, L, (box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1), exclude_ids)) for L in layers}
    sd = _seeds(tasks, Q)
    pools, fulls = [], []
    for i, t in enumerate(tasks):
        cs, full = candidates(R, route, t, LYS, Q, box, step, reach, sd.get(i, ()), maxc, exclude_ids)
        pools.append(cs); fulls.append(full)
        rep.append("  %s: %s %d candidates (%d legal in all)%s" % (
            t["net"], "%s->%s" % (t["layer"], t["to"]) if t["change"] else t["layer"], len(cs), len(full),
            "" if not cs else " (best %.3f)" % cs[0].cost))
    info = dict(rules=Q, box=box)
    k = len(tasks)
    # joint patterns of a straight bundle (spread / two-row): every lane's copper of a pattern goes into its pool
    pats, need, ptxt = inline_patterns(tasks, Q)
    info["pattern_need"] = need
    if need is not None:
        rep.append("  " + ptxt)
    npat = 0
    for pat in pats:
        cs = []
        for i, t in enumerate(tasks):
            legs, v = pat[i]
            pc = _path_cost(legs, t["a"], t["b"], 1 if v is not None else 0)
            if pc is None:
                break
            c = _mk(t["net"], legs, v, pc[0], pc[1])
            sp = dev_span(t, c)
            c.cost += COMPACT * (sp[1] - sp[0] if sp else 0.0)
            if not _fixed_ok(R, route, t, c, LYS, Q, box, exclude_ids):
                break
            cs.append(c)
        if len(cs) == k:
            npat += 1
            for i, c in enumerate(cs):
                if c.key not in {x.key for x in pools[i]}:
                    pools[i].append(c)
    if pats:
        rep.append("  %d of %d patterns clear the fixed copper" % (npat, len(pats)))
    if any(not p for p in pools):
        rep.append("  no candidate for %s" % [t["net"] for t, p in zip(tasks, pools) if not p])
        return None, rep, info

    def conf_all():
        cm = {}
        for i in range(k):
            for j in range(i + 1, k):
                cm[(i, j)] = ~_conf(R, pools[i], pools[j], tasks[i]["w"], tasks[j]["w"], tasks[i]["net"], tasks[j]["net"], Q)
        return cm
    compat = conf_all()
    costs = [np.array([c.cost for c in p]) for p in pools]
    rep.append("  pools %s, conflicts %.0fs" % ([len(p) for p in pools], time.time() - t0))
    grown = False
    for rd in range(rounds):
        res, nodes = bnb(costs, compat, budget)
        if res is None and not grown:
            # pool growth: greedy chains over the full legal lists (every net order, the first net's few cheapest
            # sites; each next net takes its cheapest candidate compatible with the chain so far); every chain that
            # closes adds its members to the pools, then the exact search runs again on the grown pools
            grown = True
            nch = _grow(R, tasks, pools, fulls, Q, rep)
            rep.append("  no conflict-free set in the first pools (%d nodes): %d greedy chains closed, pools %s" % (
                nodes, nch, [len(p) for p in pools]))
            if nch:
                compat = conf_all()
                costs = [np.array([c.cost for c in p]) for p in pools]
                res, nodes = bnb(costs, compat, budget)
            for mult in (2, 4):
                if res is not None:
                    break
                # larger pools (more sites per net), keeping the pattern / chain candidates
                for i in range(k):
                    have = {c.key for c in pools[i]}
                    for c in _diverse(fulls[i], maxc * mult):
                        if c.key not in have:
                            pools[i].append(c); have.add(c.key)
                compat = conf_all()
                costs = [np.array([c.cost for c in p]) for p in pools]
                res, nodes = bnb(costs, compat, budget)
                rep.append("  pools grown to %s (%.0fs): %s" % ([len(p) for p in pools], time.time() - t0,
                                                              "solved" if res is not None else "no conflict-free set"))
        if res is None:
            rep.append("  no conflict-free set (%d nodes)" % nodes)
            return None, rep, info
        tot, pick = res
        chosen = [pools[i][pick[i]] for i in range(k)]
        new_s, new_v = [], []
        for t, c in zip(tasks, chosen):
            s_, v_ = copper_of(c, t["w"], Q["vd"], Q["vdr"])
            new_s += s_; new_v += v_
        ex = set(exclude_ids)
        r = dict(route, segments=[s for s in route["segments"] if id(s) not in ex] + new_s,
                 vias=[v for v in route["vias"] if id(v) not in ex] + new_v)
        vi = _near_new(R, VS.local_viol(R, r, set(nets), box), new_s, new_v)
        if not vi:
            rep.append("  solved (round %d, %d nodes, cost %.3f, %.0fs)" % (rd, nodes, tot, time.time() - t0))
            rep += describe(tasks, chosen, Q)
            for t, c in zip(tasks, chosen):
                rep.append("    %s: %s%s" % (t["net"], " | ".join("%s %s" % (L, " ".join("(%.4f,%.4f)" % p for p in pts))
                                                                  for L, pts in c.legs),
                                              "" if c.via is None else " via (%.4f,%.4f)" % c.via))
            info.update(chosen=chosen, cost=tot)
            return r, rep, info
        # nogoods: a violation between two task nets bans that pair, one against fixed copper bans the candidate
        rep.append("  round %d: exact judge %d violations (%s): nogood" % (rd, len(vi), "; ".join(
            "%s/%s %.3f" % (v[0].split("/")[-1], v[1].split("/")[-1], v[5]) for v in vi[:3])))
        for v in vi:
            a_, b_ = v[0], v[1]
            if a_ in nets and b_ in nets:
                i, j = sorted((nets.index(a_), nets.index(b_)))
                compat[(i, j)][pick[i], pick[j]] = False
            else:
                i = nets.index(a_ if a_ in nets else b_)
                costs[i][pick[i]] = 1e9
                for (p, q), M in compat.items():
                    if p == i:
                        M[pick[i], :] = False
                    elif q == i:
                        M[:, pick[i]] = False
    return None, rep, info


def _fixed_ok(R, route, t, c, LYS, Q, box, exclude_ids):
    """one candidate against the fixed copper (tracks per layer, via site slack)"""
    for L, G in c.g.items():
        if not _track_ok(LYS[L], t["net"], t["w"], [G])[0]:
            return False
    if c.via is not None:
        sl = _via_slack(R, route, t["net"], [c.via], Q["vd"], Q["vdr"], box, exclude_ids)
        if not len(sl) or sl[0] < MARGIN:
            return False
    return True


def _grow(R, tasks, pools, fulls, Q, rep, first=6, max_orders=12, tries=20):
    k = len(tasks)
    orders = list(itertools.permutations(range(k)))
    if len(orders) > max_orders:
        lat = sorted(range(k), key=lambda i: tasks[i]["a"].p[0] * 7 + tasks[i]["a"].p[1])
        orders = [tuple(lat), tuple(lat[::-1])] + [o for o in orders if o not in (tuple(lat), tuple(lat[::-1]))][:max_orders - 2]
    nch = 0
    cache = {}
    for od in orders:
        i0 = od[0]
        seen_cells, starts = set(), []
        for c in fulls[i0]:
            p = c.via if c.via is not None else c.legs[0][1][len(c.legs[0][1]) // 2]
            cell = (round(p[0] / 0.25), round(p[1] / 0.25))
            if cell not in seen_cells:
                seen_cells.add(cell); starts.append(c)
            if len(starts) >= first:
                break
        for c0 in starts:
            # forward-checked greedy: a net takes its cheapest candidate that leaves every later net of the order at
            # least one compatible candidate in its full list (up to `tries` candidates per step)
            def cm(i, ci, r):
                key = (id(ci), r)
                if key not in cache:
                    cache[key] = ~_conf(R, [ci], fulls[r], tasks[i]["w"], tasks[r]["w"], tasks[i]["net"], tasks[r]["net"], Q)[0]
                return cache[key]
            masks = {r: cm(i0, c0, r) for r in od[1:]}
            if not all(m.any() for m in masks.values()):
                continue
            chain = {i0: c0}
            ok = True
            for t, j in enumerate(od[1:]):
                rest = od[2 + t:]
                took = False
                for x in np.nonzero(masks[j])[0][:tries]:
                    c = fulls[j][int(x)]
                    nm = {r: masks[r] & cm(j, c, r) for r in rest}
                    if all(m.any() for m in nm.values()):
                        chain[j] = c
                        masks.update(nm)
                        took = True
                        break
                if not took:
                    ok = False
                    break
            if ok:
                nch += 1
                for i, c in chain.items():
                    if c.key not in {x.key for x in pools[i]}:
                        pools[i].append(c)
    return nch


# ------------------------------------------------------------------------------------------------ zone tasks
def zone_tasks(R, route, nets, box, change=None, to=None):
    """cut the nets' copper inside box; each net's two cut ends (dangling track ends on the box boundary) become its
    start / target ends.  change / to (planning, dry): treat the target end of these nets as on layer `to`.
    -> (ripped route, tasks)"""
    import corridor as CO
    import exactroute as X
    env = shapely.box(*box)
    r, nc, nv = CO.rip(R, route, set(nets), env, None)
    tasks = []
    bnd = env.boundary
    for n in nets:
        ends = []
        ss = [s for s in r["segments"] if s["net"] == n]
        for s in ss:
            for e, o in (("a", "b"), ("b", "a")):
                p = tuple(s[e])
                if bnd.distance(Point(p)) < 2e-3 and _d(s["a"], s["b"]) > 1e-4:
                    deg = sum(1 for x in ss if x is not s and x["layer"] == s["layer"] and
                              (_d(x["a"], p) < 1e-4 or _d(x["b"], p) < 1e-4))
                    if deg == 0:
                        ends.append(End(p, _unit(s[o], p), s["layer"]))
        if len(ends) != 2:
            raise ValueError("%s: %d cut ends at the zone boundary (need 2)" % (n, len(ends)))
        a, b = ends
        tasks.append(dict(net=n, a=a, b=b, w=CO.net_width(R, route, n)))
    if change:
        # the bundle direction: from the first net's a towards its b; a = the upstream end of every net
        for t in tasks:
            pass
        u = _unit(tasks[0]["a"].p, tasks[0]["b"].p)
        for t in tasks:
            pa = t["a"].p[0] * u[0] + t["a"].p[1] * u[1]
            pb = t["b"].p[0] * u[0] + t["b"].p[1] * u[1]
            if pb < pa:
                t["a"], t["b"] = t["b"], t["a"]
            if t["net"] in change:
                t["b"] = End(t["b"].p, t["b"].u, {to})
    return r, tasks
