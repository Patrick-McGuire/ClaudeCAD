"""cleanup.py - post-legal copper cleanup (research notes, Q1 + Q4; report 2026-11-22_cleanup.md).

Runs on the final exported copper (route.json: exact segments and vias), after every other post-stage and before the
KiCad apply (flow.py, setup "cleanup": true).  Every change removes copper or replaces copper with exactly legal
copper; nothing else moves, widths never change.

Q1  dangling copper and fold-backs
    trim    every segment is cut back to the part its net needs: the hull of its connected ends and of the other items'
            anchors that rely on it (other tracks' ends, via and pad centres on it).  A track end is connected with
            KiCad's rule (CN_ANCHOR::IsDangling): another same-net item on the layer within the track's half width
            of the end (pad shape, via disk, track hull, own-net zone fill from the fill model).  Repeated, so chains of
            stubs go too; exact duplicates and zero-length pieces covered by other copper go first.
    vias    a via joined to fewer than 2 items (KiCad via_dangling) is removed, its stub then trims away.
    fold    a 180 degree fold-back a -> b -> a' (b joined to nothing else) becomes the straight a - a'.
    acute   a visible corner sharper than 90 degrees (degree-2 point, not in a pad, not a via) is replaced by the
            cheapest octilinear shortcut over a window of up to 3 points each side that is exactly legal
            (pull.Obstacles), has no corner sharper than 90 degrees and is not longer than the old piece + 0.3 mm.
Q4  layer excursions ("hops"): a signal net's piece on one layer that holds exactly 2 of the net's vias, no pad, and is
    shorter than 5 mm.  The piece and both vias are removed and the net is reconnected by exactroute's exact A*
    (vias priced out); kept only when no via is added, the length grows by at most hop_slack_mm (default 4 mm = less
    than the 2 vias' cost), geomcheck finds nothing new on the net and the fill model is no worse.
Acceptance per net: never more islands (pull.net_islands, KiCad's joining rule); globally: the fill model predicts no
more unconnected pour items and no new starved thermal (else the zone nets' changes are undone one net at a time),
and geomcheck finds no more violations than before (else everything is undone).

Setup keys: "cleanup": true (all of Q1 + Q4), "cleanup_hops": false (Q1 only), "cleanup_acute": false,
"hop_slack_mm" (4.0), "cleanup_min" (work budget for the hop stage, default 5 min).
CLI (offline): python pnr/cleanup.py <board> <route.json> <setup.json> <out_route.json> [--extract bd.json]
"""
import math, collections, copy, json, os, sys, time
import shapely
from shapely.geometry import LineString, Point

import determ
import geomcheck
import pull

TOL = 1e-6
MIN_LEN = 1e-4          # pieces shorter than this are points
ACUTE_SLACK = 0.3       # mm an acute-corner shortcut may add
HOP_MAX = 5.0           # mm: excursion length limit (metric M2)


def _geom(s):
    a, b = tuple(s["a"]), tuple(s["b"])
    return LineString([a, b]) if a != b else Point(a)


def _len(s):
    return math.dist(s["a"], s["b"])


def _key(p):
    return (round(p[0], 5), round(p[1], 5))


def _proj(s, q):
    """parameter t of q's projection on s (0 at a, 1 at b), clipped."""
    ax, ay = s["a"]; bx, by = s["b"]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-18:
        return 0.0
    return min(1.0, max(0.0, ((q[0] - ax) * dx + (q[1] - ay) * dy) / L2))


# ---------------------------------------------------------------------------------------------- per-net context
class NetCtx:
    """the net's pads per layer and a fill lookup (fill model: own-net zone fill per layer)."""

    def __init__(self, R, fr):
        self.R = R; self.g = R.g; self.fr = fr
        self.pads = collections.defaultdict(list)          # (net, layer) -> [pad]
        for p in R.g.pads:
            if p["net"] and p["kind"] != "npth":
                for l in p["layers"]:
                    self.pads[(p["net"], R.g.layers[l])].append(p)
        self._fill = {}
        self._ptree = {k: shapely.STRtree([p["poly"] for p in v]) for k, v in self.pads.items()}

    def pads_near(self, net, layer, G, d):
        k = (net, layer)
        if k not in self._ptree:
            return []
        ps = self.pads[k]
        return [ps[i] for i in self._ptree[k].query(G, predicate="dwithin", distance=d)]

    def fill_at(self, net, layer, pt, r):
        """own-net fill (predicted) within r of pt."""
        fr = self.fr
        if fr is None or net not in fr.nets:
            return False
        k = (net, layer)
        if k not in self._fill:
            try:
                self._fill[k] = fr.fill(net, layer)
            except Exception:
                self._fill[k] = None
        F = self._fill[k]
        if F is None:
            return False
        ras = fr.raster
        i, j = ras.ij(pt[0], pt[1])
        n = int(math.ceil((r + 0.5 * ras.step) / ras.step))
        i0, i1, j0, j1 = max(i - n, 0), min(i + n + 1, F.shape[0]), max(j - n, 0), min(j + n + 1, F.shape[1])
        if i0 >= i1 or j0 >= j1:
            return False
        for ii in range(i0, i1):
            for jj in range(j0, j1):
                if F[ii, jj]:
                    x, y = ras.xy(ii, jj)
                    if math.hypot(x - pt[0], y - pt[1]) <= r + 0.5 * ras.step:
                        return True
        return False


def _net_items(route, net):
    return [s for s in route["segments"] if s["net"] == net], [v for v in route["vias"] if v["net"] == net]


# ---------------------------------------------------------------------------------------------- Q1: trim
def trim_net(C, net, segs, vias):
    """one trim pass on a net's copper, segment by segment (each decision sees the earlier ones); returns
    (segs, vias, changed).

    KiCad's track_dangling rule (CONNECTIVITY_DATA::TestTrackEndpointDangling, see end_items): a piece lying on one
    track, or wholly inside one pad, is dangling at one end."""
    g = C.g
    changed = False
    # exact duplicates
    seen = set(); out = []
    for s in segs:
        k = (s["layer"], s["w"], tuple(sorted([_key(s["a"]), _key(s["b"])])))
        if k in seen:
            changed = True; continue
        seen.add(k); out.append(s)
    segs = out
    geo = [_geom(s) for s in segs]
    alive = [True] * len(segs)
    by_layer = collections.defaultdict(list)
    for k, s in enumerate(segs):
        by_layer[s["layer"]].append(k)
    trees = {l: (shapely.STRtree([geo[k] for k in ks]), ks) for l, ks in by_layer.items()}
    wmax = max([s["w"] for s in segs] + [0.0])
    vtree = shapely.STRtree([Point(v["x"], v["y"]) for v in vias]) if vias else None
    dmax = max([v["d"] for v in vias] + [0.0])

    def near_segs(layer, G, d):
        if layer not in trees:
            return []
        t, ks = trees[layer]
        return [ks[i] for i in t.query(G, predicate="dwithin", distance=d) if alive[ks[i]]]

    def near_vias(G, d):
        if vtree is None:
            return []
        return list(vtree.query(G, predicate="dwithin", distance=d))

    def end_items(k, skip=()):
        """KiCad's TestTrackEndpointDangling for segment k: every same-net item touching the track (within its half
        width of an end) counts for ONE end - the end nearer to it (a track: its nearer endpoint; a pad / via: its
        centre); own fill counts for both ends.  Returns (items at a, items at b)."""
        s = segs[k]; r = s["w"] / 2; layer = s["layer"]
        A, B = Point(s["a"]), Point(s["b"])
        Sa, Sb = set(), set()

        def put(key, ha, hb, da, db):
            if ha and hb:
                (Sa if da <= db else Sb).add(key)
            elif ha:
                Sa.add(key)
            elif hb:
                Sb.add(key)
        for p in C.pads_near(net, layer, geo[k], r + TOL):
            c = (p["X"], p["Y"])
            put(("p", id(p)), p["poly"].distance(A) <= r + TOL, p["poly"].distance(B) <= r + TOL,
                math.dist(c, s["a"]), math.dist(c, s["b"]))
        for i in near_vias(geo[k], r + dmax / 2 + TOL):
            v = vias[i]; c = (v["x"], v["y"]); R_ = v["d"] / 2 + r + TOL
            put(("v", i), math.dist(c, s["a"]) <= R_, math.dist(c, s["b"]) <= R_, math.dist(c, s["a"]),
                math.dist(c, s["b"]))
        for k2 in near_segs(layer, geo[k], r + wmax / 2 + TOL):
            if k2 == k or k2 in skip:
                continue
            s2 = segs[k2]; R_ = s2["w"] / 2 + r + TOL
            put(("s", k2), geo[k2].distance(A) <= R_, geo[k2].distance(B) <= R_,
                min(math.dist(s2["a"], s["a"]), math.dist(s2["b"], s["a"])),
                min(math.dist(s2["a"], s["b"]), math.dist(s2["b"], s["b"])))
        if C.fill_at(net, layer, s["a"], r):
            Sa.add(("f",))
        if C.fill_at(net, layer, s["b"], r):
            Sb.add(("f",))
        return Sa, Sb

    for k in range(len(segs)):
        s = segs[k]
        L = _len(s)
        r = s["w"] / 2
        Sa, Sb = end_items(k)
        if Sa and Sb:
            continue
        ts = ([0.0] if Sa else []) + ([1.0] if Sb else [])
        ends_items = Sa | Sb
        # other items whose join relies on this segment's body
        for k2 in near_segs(s["layer"], geo[k], r + wmax / 2 + TOL):
            if k2 == k:
                continue
            s2 = segs[k2]
            hit = [e for e in (s2["a"], s2["b"]) if geo[k].distance(Point(e)) <= r + s2["w"] / 2 + TOL]
            if not hit:
                continue
            S2a, S2b = end_items(k2, skip=(k,))
            for e in hit:
                if not (S2a if e is s2["a"] else S2b):
                    ts.append(_proj(s, e))
        for i in near_vias(geo[k], r + dmax / 2 + TOL):
            v = vias[i]
            q = (v["x"], v["y"])
            if ("v", i) not in ends_items and geo[k].distance(Point(q)) <= r + v["d"] / 2 + TOL:
                ts.append(_proj(s, q))
        for p in C.pads_near(net, s["layer"], geo[k], r + TOL):
            q = (p["X"], p["Y"])
            if ("p", id(p)) not in ends_items and geo[k].distance(Point(q)) <= r + TOL:
                ts.append(_proj(s, q))
        if not ts or (max(ts) - min(ts)) * L < MIN_LEN:
            # nothing (or only one point, which the item there covers) needs this piece
            alive[k] = False
            changed = True
            continue
        t0, t1 = min(ts), max(ts)
        if (1.0 - (t1 - t0)) * L > MIN_LEN:
            ax, ay = s["a"]; bx, by = s["b"]
            a2 = [round(ax + (bx - ax) * t0, 5), round(ay + (by - ay) * t0, 5)]
            b2 = [round(ax + (bx - ax) * t1, 5), round(ay + (by - ay) * t1, 5)]
            segs[k] = dict(s, a=a2, b=b2)
            geo[k] = _geom(segs[k])
            changed = True
    segs = [s for k, s in enumerate(segs) if alive[k]]
    # dangling vias: joined to fewer than 2 items (tracks touching it, pads holding it, own fill on a layer)
    vk = []
    for v in vias:
        P_ = Point(v["x"], v["y"]); r = v["d"] / 2
        n_it = 0
        for s in segs:
            if _geom(s).distance(P_) <= r + s["w"] / 2 + TOL:
                n_it += 1
        for l in g.layers:
            n_it += len(C.pads_near(net, l, P_, r + TOL))
            if C.fill_at(net, l, (v["x"], v["y"]), r):
                n_it += 1
        if n_it >= 2:
            vk.append(v)
        else:
            changed = True
    return segs, vk, changed


def fold_net(C, net, segs, vias):
    """180 degree fold-backs at points joined to nothing else -> one straight piece."""
    changed = False
    while True:
        ends = collections.defaultdict(list)
        for k, s in enumerate(segs):
            if _len(s) < MIN_LEN:
                continue
            ends[(s["layer"], _key(s["a"]))].append((k, 0))
            ends[(s["layer"], _key(s["b"]))].append((k, 1))
        done = False
        for (layer, b), lst in sorted(ends.items()):
            if len(lst) != 2:
                continue
            (k1, e1), (k2, e2) = lst
            s1, s2 = segs[k1], segs[k2]
            if s1["w"] != s2["w"]:
                continue
            a = s1["b"] if e1 == 0 else s1["a"]
            a2 = s2["b"] if e2 == 0 else s2["a"]
            u = (a[0] - b[0], a[1] - b[1]); v = (a2[0] - b[0], a2[1] - b[1])
            lu, lv = math.hypot(*u), math.hypot(*v)
            if lu < MIN_LEN or lv < MIN_LEN:
                continue
            cos = (u[0] * v[0] + u[1] * v[1]) / (lu * lv)
            cr = abs(u[0] * v[1] - u[1] * v[0]) / (lu * lv)
            if cos < 0.9998 or cr > 0.02:
                continue
            # b must hold nothing else: no via, no pad, no other track touching it
            P_ = Point(b)
            if any(math.hypot(vv["x"] - b[0], vv["y"] - b[1]) <= vv["d"] / 2 + s1["w"] / 2 for vv in vias):
                continue
            if any(p["poly"].distance(P_) <= s1["w"] / 2 for p in C.pads.get((net, layer), [])):
                continue
            if any(k not in (k1, k2) and s["layer"] == layer and _geom(s).distance(P_) <= (s["w"] + s1["w"]) / 2 + TOL
                   for k, s in enumerate(segs)):
                continue
            if math.dist(a, a2) < MIN_LEN:
                rep = []
            else:
                rep = [dict(s1, a=list(a), b=list(a2))]
            segs = [s for k, s in enumerate(segs) if k not in (k1, k2)] + rep
            changed = done = True
            break
        if not done:
            return segs, changed


# ---------------------------------------------------------------------------------------------- Q1: acute corners
def _turn(p0, p1, p2):
    """direction change at p1 in degrees (0 straight, 180 fold-back)."""
    u = (p1[0] - p0[0], p1[1] - p0[1]); v = (p2[0] - p1[0], p2[1] - p1[1])
    lu, lv = math.hypot(*u), math.hypot(*v)
    if lu < 1e-9 or lv < 1e-9:
        return 0.0
    c = max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (lu * lv)))
    return math.degrees(math.acos(c))


def acute_nodes(C, route, net=None):
    """(net, layer, point) of visible corners sharper than 90 degrees (the metric's rule: degree-2 point, not a via,
    not in any pad copper of the layer).  net: only that net."""
    g = C.g
    if not hasattr(C, "_padl"):
        C._padl = collections.defaultdict(list)
        for p in g.pads:
            if p["kind"] != "npth":
                for l in p["layers"]:
                    C._padl[g.layers[l]].append(p["poly"])
        C._padt = {l: shapely.STRtree(ps) for l, ps in C._padl.items()}
    nodes = collections.defaultdict(list)
    for s in route["segments"]:
        if _len(s) < 1e-6 or (net is not None and s["net"] != net):
            continue
        a, b = _key(s["a"]), _key(s["b"])
        nodes[(s["net"], s["layer"], a)].append(b)
        nodes[(s["net"], s["layer"], b)].append(a)
    vset = {(v["net"], _key((v["x"], v["y"]))) for v in route["vias"]}
    out = []
    for (n, l, p), nb in sorted(nodes.items()):
        if len(nb) != 2 or (n, p) in vset:
            continue
        if l in C._padt and any(C._padl[l][i].contains(Point(p)) for i in C._padt[l].query(Point(p))):
            continue
        if _turn(nb[0], p, nb[1]) > 90.5:
            out.append((n, l, p))
    return out


def _chain_through(segs, p, anchors):
    """points of the degree-2 chain of segs (one net / layer / width) through p, and the indices used."""
    adj = collections.defaultdict(list)
    for k, s in enumerate(segs):
        a, b = _key(s["a"]), _key(s["b"])
        adj[a].append((b, k)); adj[b].append((a, k))
    if len(adj[p]) != 2:
        return None, None
    stop = lambda q: q in anchors or len(adj[q]) != 2
    sides = []
    used = set()
    for nb, k in adj[p]:
        pts = [nb]; used.add(k); cur, prev = nb, p
        while not stop(cur) and len(pts) < 12:
            nxt = [(q, kk) for q, kk in adj[cur] if kk not in used]
            if not nxt:
                break
            q, kk = nxt[0]; used.add(kk); pts.append(q); prev, cur = cur, q
        sides.append(pts)
    return sides[0][::-1] + [p] + sides[1], used


def fix_acute(C, route, O, net, layer, p, log):
    """replace the window around acute corner p by the cheapest legal octilinear shortcut.  In place; True if done."""
    g = C.g
    groups = collections.defaultdict(list)
    for k, s in enumerate(route["segments"]):
        if s["net"] == net and s["layer"] == layer:
            groups[s["w"]].append(k)
    for w, ks in groups.items():
        segs = [route["segments"][k] for k in ks]
        if not any(_key(s["a"]) == p or _key(s["b"]) == p for s in segs):
            continue
        anchors = {_key((v["x"], v["y"])) for v in route["vias"] if v["net"] == net}
        for pd in C.pads.get((net, layer), []):
            for s in segs:
                for e in (s["a"], s["b"]):
                    if pd["poly"].covers(Point(e)):
                        anchors.add(_key(e))
        for s in route["segments"]:          # other widths of the net / T-joins on bodies
            if s["net"] == net and s["layer"] == layer and s["w"] != w:
                anchors.add(_key(s["a"])); anchors.add(_key(s["b"]))
        pts, used = _chain_through(segs, p, anchors)
        if pts is None:
            return False
        ip = pts.index(p)
        old_len = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        best = None
        pull._PADS = []
        for i in range(ip - 1, max(-1, ip - 4), -1):
            for j in range(ip + 1, min(len(pts), ip + 4)):
                for cand in pull.candidates(pts[i], pts[j]):
                    new = pull.simplify(pts[:i] + cand + pts[j + 1:])
                    if any(_turn(new[k - 1], new[k], new[k + 1]) > 90.5 for k in range(1, len(new) - 1)):
                        continue
                    L = sum(math.dist(a, b) for a, b in zip(new, new[1:]))
                    if L > old_len + ACUTE_SLACK:
                        continue
                    if not O.ok(net, layer, cand, w):
                        continue
                    c = pull.cost(new)
                    if best is None or c < best[0]:
                        best = (c, new)
        if best is None:
            return False
        new = best[1]
        keep = [s for k2, s in enumerate(segs) if k2 not in used]
        rest = [s for s in route["segments"] if not (s["net"] == net and s["layer"] == layer and s["w"] == w)]
        route["segments"] = rest + keep + [dict(net=net, layer=layer, w=w, a=list(a), b=list(b))
                                           for a, b in zip(new, new[1:])]
        return True
    return False


# ---------------------------------------------------------------------------------------------- Q4: hops
def hops(R, route, sig):
    """[(net, layer, [segments], [vias])]: a signal net's copper piece on one layer with exactly 2 of the net's vias,
    no pad and < HOP_MAX mm (metric M2, same joining rule as the metric: ends within 0.02 mm)."""
    g = R.g
    out = []
    nets = sorted({s["net"] for s in route["segments"] if sig(s["net"])})
    for n in nets:
        vn = [v for v in route["vias"] if v["net"] == n]
        if len(vn) < 2:
            continue
        for lay in g.layers:
            ts = [s for s in route["segments"] if s["net"] == n and s["layer"] == lay and _len(s) > 1e-6]
            if not ts:
                continue
            par = list(range(len(ts)))

            def f(i):
                while par[i] != i:
                    par[i] = par[par[i]]; i = par[i]
                return i
            ends = [(tuple(t["a"]), tuple(t["b"])) for t in ts]
            for i in range(len(ts)):
                for j in range(i + 1, len(ts)):
                    if min(math.dist(p, q) for p in ends[i] for q in ends[j]) < 0.02:
                        par[f(i)] = f(j)
            comps = collections.defaultdict(list)
            for i in range(len(ts)):
                comps[f(i)].append(i)
            for c in comps.values():
                pts = [p for i in c for p in ends[i]]
                L = sum(_len(ts[i]) for i in c)
                hv = [v for v in vn if any(math.dist(p, (v["x"], v["y"])) < v["d"] / 2 for p in pts)]
                pads = [p for p in g.pads if p["net"] == n and lay in [g.layers[l] for l in p["layers"]] and
                        any(p["poly"].distance(Point(q)) < 1e-3 for q in pts)]
                if len(hv) == 2 and not pads and L < HOP_MAX:
                    out.append((n, lay, [ts[i] for i in c], hv))
    return out


def fix_hop(R, route, net, layer, hsegs, hvias, slack, log):
    """remove the excursion and its 2 vias, reconnect the net with no via.  Returns the new route or None."""
    import exactroute as X
    ids = {id(s) for s in hsegs}; idv = {id(v) for v in hvias}
    cur = dict(segments=[s for s in route["segments"] if id(s) not in ids],
               vias=[v for v in route["vias"] if id(v) not in idv])
    L0 = sum(_len(s) for s in route["segments"] if s["net"] == net)
    nv0 = sum(1 for v in cur["vias"] if v["net"] == net)
    w = hsegs[0]["w"]
    pts = [p for s in hsegs for p in (s["a"], s["b"])] + [(v["x"], v["y"]) for v in hvias]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    box = (min(xs), min(ys), max(xs), max(ys))
    work = X.Work()
    # the rest of the net (now 2+ islands) is reconnected; only ever without vias
    own_s = [s for s in cur["segments"] if s["net"] == net]
    own_v = [v for v in cur["vias"] if v["net"] == net]
    own_s, own_v = X.prune(R, net, own_s, own_v)
    cur = dict(segments=[s for s in cur["segments"] if s["net"] != net] + own_s,
               vias=[v for v in cur["vias"] if v["net"] != net] + own_v)
    try:
        ok = X.connect(R, cur, net, w, box, work, lambda s_: None, vcost=1.0e4)
    except Exception as e:      # a failed search never fails the stage
        log("  cleanup hop %s: search error %r" % (net, e))
        return None
    why = None
    L1 = sum(_len(s) for s in cur["segments"] if s["net"] == net)
    if not ok:
        why = "no via-free path"
    elif sum(1 for v in cur["vias"] if v["net"] == net) > nv0:
        why = "path needs a via"
    elif L1 > L0 + slack:
        why = "length +%.1f mm" % (L1 - L0)
    else:
        segs1, vias1 = _net_items(cur, net)
        if pull.net_islands(R, net, segs1, vias1) > 1:
            why = "net split"
        else:
            bx = X.changed_box(route, cur, {net})
            if bx is not None and X.local_check(R, cur, {net}, bx):
                why = "exact violation"
    if why:
        log("  cleanup hop %s on %s: kept (%s)" % (net, layer, why))
        return None
    return cur


def fix_hop_pair(R, route, net, layer, hsegs, hvias, slack, sig, log):
    """the hop crosses other signal nets on the layers it avoids: rip those blockers locally (exactroute.strip_net
    "local" at the crossing points, at most 2 nets), route the net via-free, then the blockers (vias allowed).
    Kept when the signal vias of the nets involved drop, their length grows by at most slack, and everything is
    exactly legal and connected.  Returns the new route or None."""
    import exactroute as X
    g = R.g
    w = hsegs[0]["w"]
    foot = shapely.unary_union([_geom(s) for s in hsegs]).buffer(w / 2 + R.CLR_MAX + 0.3)
    others = [l for l in g.layers if l != layer]
    hit = collections.defaultdict(list)
    for s in route["segments"]:
        if s["net"] != net and s["layer"] in others and sig(s["net"]) and _geom(s).intersects(foot):
            x = _geom(s).intersection(foot)
            P_ = x.representative_point() if not x.is_empty else Point(s["a"])
            hit[s["net"]].append((P_.x, P_.y, s["layer"]))
    if not hit or len(hit) > 2:
        return None
    blockers = sorted(hit)
    nets = [net] + blockers
    vias0 = sum(1 for v in route["vias"] if v["net"] in nets)
    L0 = sum(_len(s) for s in route["segments"] if s["net"] in nets)
    ids = {id(s) for s in hsegs}; idv = {id(v) for v in hvias}
    cur = dict(segments=[s for s in route["segments"] if id(s) not in ids],
               vias=[v for v in route["vias"] if id(v) not in idv])
    own_s, own_v = X.prune(R, net, [s for s in cur["segments"] if s["net"] == net],
                           [v for v in cur["vias"] if v["net"] == net])
    cur = dict(segments=[s for s in cur["segments"] if s["net"] != net] + own_s,
               vias=[v for v in cur["vias"] if v["net"] != net] + own_v)
    boxes = {}
    for m in blockers:
        viol = [(m, net, l_, x, y, 0.0) for (x, y, l_) in hit[m]]
        boxes[m] = X.strip_net(R, cur, m, "local", viol)
    pts = [p for s in hsegs for p in (s["a"], s["b"])]
    box = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
    work = X.Work()
    nv_net = sum(1 for v in cur["vias"] if v["net"] == net)
    try:
        if not X.connect(R, cur, net, w, box, work, lambda s_: None, vcost=1.0e4):
            return None
        if sum(1 for v in cur["vias"] if v["net"] == net) > nv_net:
            return None
        for m in blockers:
            wm = X.net_width(R, route, m)
            if not X.connect(R, cur, m, wm, boxes[m], work, lambda s_: None):
                return None
    except Exception as e:
        log("  cleanup hop %s: pair search error %r" % (net, e))
        return None
    vias1 = sum(1 for v in cur["vias"] if v["net"] in nets)
    L1 = sum(_len(s) for s in cur["segments"] if s["net"] in nets)
    why = None
    if vias1 >= vias0:
        why = "pair: vias %d -> %d" % (vias0, vias1)
    elif L1 > L0 + slack:
        why = "pair: length +%.1f mm" % (L1 - L0)
    else:
        for n in nets:
            s_, v_ = _net_items(cur, n)
            if pull.net_islands(R, n, s_, v_) > 1:
                why = "pair: %s split" % n
                break
        if why is None:
            bx = X.changed_box(route, cur, set(nets))
            if bx is not None and X.local_check(R, cur, set(nets), bx):
                why = "pair: exact violation"
    if why:
        log("  cleanup hop %s on %s: kept (%s, blockers %s)" % (net, layer, why, blockers))
        return None
    log("  cleanup hop %s on %s: removed with %s moved (vias %d -> %d, length %+.1f mm)" % (
        net, layer, blockers, vias0, vias1, L1 - L0))
    return cur


# ---------------------------------------------------------------------------------------------- stage
def pair_nets(bd):
    """nets with a diff-pair partner (the metric's name rules, compute.classify)."""
    try:
        import compute
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import compute
    return set(compute.classify(bd)[1])


def _fill_ok(fr0, fr1, nets):
    for n in nets:
        u0 = fr0.nets[n].unconnected if n in fr0.nets else 0
        u1 = fr1.nets[n].unconnected if n in fr1.nets else 0
        if u1 > u0:
            return False
    s0 = {tuple(x[:3]) for x in fr0.starved}
    s1 = {tuple(x[:3]) for x in fr1.starved}
    return not (s1 - s0)


def run(R, route, su, log=print, budget_min=None):
    """cleanup on route (not modified); returns (new route, info)."""
    import pourfix
    t0 = time.time()
    v0 = determ.now()
    budget = 60 * float(budget_min if budget_min is not None else su.get("cleanup_min", 5.0))
    route0 = route
    route = copy.deepcopy(route)
    zn = pourfix.zone_nets(su)
    planes = set((su.get("planes") or {}).keys())
    model = pourfix.make_model(R, su)
    fr0 = pourfix.predict(R, su, route0, model)
    viol0 = len(geomcheck.check(R, route0))
    C = NetCtx(R, fr0)
    info = dict(segs0=len(route["segments"]), vias0=len(route["vias"]), viol0=viol0)
    nets = sorted({s["net"] for s in route["segments"]} | {v["net"] for v in route["vias"]})
    isl0 = {}
    for n in nets:
        s_, v_ = _net_items(route, n)
        isl0[n] = pull.net_islands(R, n, s_, v_)

    def q1(route, tag):
        """trim / fold per net with the islands guard; returns (route, nets changed)."""
        changed_nets = []
        for n in nets:
            segs, vias = _net_items(route, n)
            if not segs and not vias:
                continue
            s1, v1 = list(segs), list(vias)
            any_ch = False
            for _ in range(30):
                s1, v1, ch = trim_net(C, n, s1, v1)
                s1, ch2 = fold_net(C, n, s1, v1)
                any_ch |= ch or ch2
                if not (ch or ch2):
                    break
            if not any_ch:
                continue
            if pull.net_islands(R, n, s1, v1) > isl0[n]:
                log("  cleanup %s: %s would split the net: kept" % (tag, n))
                continue
            route = dict(segments=[s for s in route["segments"] if s["net"] != n] + s1,
                         vias=[v for v in route["vias"] if v["net"] != n] + v1)
            changed_nets.append(n)
        return route, changed_nets

    route, ch1 = q1(route, "trim")
    info["trim_nets"] = len(ch1)
    # acute corners
    nac0 = len(acute_nodes(C, route))
    fixed = 0
    if su.get("cleanup_acute", True):
        O = pull.Obstacles(R, route)
        for (n, l, p) in acute_nodes(C, route):
            cur_a = acute_nodes(C, route, n)
            if (n, l, p) not in cur_a:
                continue                                # gone with an earlier fix
            before = list(route["segments"])
            na = len(cur_a)
            if fix_acute(C, route, O, n, l, p, log):
                s_, v_ = _net_items(route, n)
                na1 = len(acute_nodes(C, route, n))
                if pull.net_islands(R, n, s_, v_) > isl0[n] or na1 >= na:
                    route["segments"] = before
                    continue
                fixed += 1
                O.route = route; O.rebuild_layer(l)
    info["acute_before"] = nac0; info["acute_fixed"] = fixed
    info["acute_after"] = len(acute_nodes(C, route))
    pad_net = {(p["ref"], p["num"]): p["net"] for p in R.g.pads}

    def settle(route):
        """fill-model acceptance: the zone nets whose prediction got worse (more unconnected items, or a new starved
        pad of theirs) get their copper back from the input; then all zone nets; (route, fill) or (route0, None)."""
        fr1 = pourfix.predict(R, su, route, model)
        if _fill_ok(fr0, fr1, zn):
            return route, fr1
        s0 = {tuple(x[:3]) for x in fr0.starved}
        bad = {n for n in zn if (fr1.nets[n].unconnected if n in fr1.nets else 0) >
               (fr0.nets[n].unconnected if n in fr0.nets else 0)}
        bad |= {pad_net.get(tuple(x[:2])) for x in fr1.starved if tuple(x[:3]) not in s0} & zn
        for step in (sorted(bad), sorted(zn)):
            for n in step:
                old_s, old_v = _net_items(route0, n)
                route = dict(segments=[s for s in route["segments"] if s["net"] != n] + old_s,
                             vias=[v for v in route["vias"] if v["net"] != n] + old_v)
            log("  cleanup: fill model worse, changes of %s undone" % ", ".join(step))
            fr1 = pourfix.predict(R, su, route, model)
            if _fill_ok(fr0, fr1, zn):
                return route, fr1
        return route0, None

    route, fr_base = settle(route)
    if fr_base is None:
        info["undone"] = "fill"
        return route0, info
    # Q4 hops
    hop_info = dict(found=0, removed=0)
    if su.get("cleanup_hops", True):
        # diff-pair nets are left to a pair-aware pass (round 8 Q3): moving one partner alone uncouples the pair
        pairs = pair_nets(R.g.bd)
        sig = lambda n: n not in zn and n not in planes and not n.startswith("<") and n not in pairs
        slack = float(su.get("hop_slack_mm", 4.0))
        todo = hops(R, route, sig)
        hop_info["found"] = len(todo)
        done_nets = set()
        for (n, l, hs, hv) in todo:
            if determ.now() - v0 > budget:
                hop_info["budget_out"] = True
                break
            # the copper may have changed since the list was made: find this hop again
            vk = {_key((v["x"], v["y"])) for v in hv}
            cur_h = [h for h in hops(R, route, lambda m: m == n)
                     if h[1] == l and {_key((v["x"], v["y"])) for v in h[3]} == vk]
            if not cur_h:
                continue
            n, l, hs, hv = cur_h[0]
            new = fix_hop(R, route, n, l, hs, hv, slack, log)
            if new is None and su.get("cleanup_hop_pairs", True):
                new = fix_hop_pair(R, route, n, l, hs, hv, slack, sig, log)
            if new is None:
                continue
            fr1 = pourfix.predict(R, su, new, model)
            if not _fill_ok(fr_base, fr1, zn):
                log("  cleanup hop %s on %s: fill model worse, kept" % (n, l))
                continue
            route = new
            fr_base = fr1
            done_nets.add(n)
            hop_info["removed"] += 1
            log("  cleanup hop %s on %s (%.2f mm, 2 vias): removed" % (n, l, sum(_len(s) for s in hs)))
        if hop_info["removed"]:
            route, _ = q1(route, "trim2")
    info["hops"] = hop_info
    # global acceptance: fill model, then geomcheck
    route, fr1 = settle(route)
    if fr1 is None:
        log("  cleanup: fill model still worse: everything undone")
        info["undone"] = "fill"
        return route0, info
    viol1 = len(geomcheck.check(R, route))
    info["viol1"] = viol1
    if viol1 > viol0:
        log("  cleanup: geomcheck %d > %d: everything undone" % (viol1, viol0))
        info["undone"] = "geomcheck"
        return route0, info
    info.update(segs1=len(route["segments"]), vias1=len(route["vias"]),
                len0=round(sum(_len(s) for s in route0["segments"]), 2),
                len1=round(sum(_len(s) for s in route["segments"]), 2), t=round(time.time() - t0, 1))
    # deterministic order: as the input (segments of a net together is fine for export / KiCad)
    log("cleanup: segments %d -> %d, vias %d -> %d, acute %d -> %d, hops %d/%d removed, length %.1f -> %.1f (%.0fs)" % (
        info["segs0"], info["segs1"], info["vias0"], info["vias1"], nac0, info["acute_after"], hop_info["removed"],
        hop_info["found"], info["len0"], info["len1"], info["t"]))
    return route, info


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("route"); ap.add_argument("setup"); ap.add_argument("out")
    ap.add_argument("--extract", default=None)
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args()
    if a.deterministic:
        determ.enable()
    here = os.path.dirname(os.path.abspath(__file__))
    from router import Router
    bd = json.load(open(a.extract or _paths().extract_json(a.board)))
    su = json.load(open(a.setup))
    R = Router(bd, su, log=lambda s: None, seed=0)
    route, info = run(R, json.load(open(a.route)), su)
    json.dump(route, open(a.out, "w"))
    print(json.dumps(info))


def _paths():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths
    return paths


if __name__ == "__main__":
    main()
