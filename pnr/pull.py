"""pull.py - geometric pull-tight of an exported route (generic successor of v6 trace_opt).

The grid router leaves lattice staircases, small jogs where off-grid pads join the lattice, and detours around
copper that later moved.  For every net and layer the tracks are split into chains between anchors (points in the
net's pad copper, vias, junctions with degree != 2, width changes).  Each chain is pulled tight: from each point
the farthest later point that a legal octilinear replacement can reach (straight; 45 + straight in both orders;
straight + 45 + straight with the diagonal slid along) replaces everything between.  Legal = exact clearance
(centreline distance minus half widths, like geomcheck / KiCad) to every other net's tracks, vias and pads, drill
holes, the board edge, no-track rule areas and reserved thermal spokes, and no corner sharper than 90 degrees
(also where the replacement meets the rest of the chain).  A replacement is kept only when it lowers
  cost = length + BEND * bends + JOG * jogs (pieces < 0.25 mm between two bends)
Passes repeat until no chain improves.  Anchors never move, so connectivity is unchanged; widths never change.
"""
import math, collections
import shapely
from shapely.geometry import LineString, Point
from grid import mkpoly

EPS = 2e-4
BEND = 0.3
JOG = 3.0
JOG_LEN = 0.25


def R5(p):
    return (round(p[0], 5), round(p[1], 5))


def octi(dx, dy):
    return abs(dx) < 1e-7 or abs(dy) < 1e-7 or abs(abs(dx) - abs(dy)) < 1e-7


def turn_ok(p0, p1, p2):
    u = (p1[0] - p0[0], p1[1] - p0[1]); v = (p2[0] - p1[0], p2[1] - p1[1])
    if (abs(u[0]) < 1e-9 and abs(u[1]) < 1e-9) or (abs(v[0]) < 1e-9 and abs(v[1]) < 1e-9):
        return True
    return u[0] * v[0] + u[1] * v[1] >= -1e-9


def simplify(pts):
    out = [pts[0]]
    for p in pts[1:]:
        if p == out[-1]:
            continue
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            cr = (b[0] - a[0]) * (p[1] - b[1]) - (b[1] - a[1]) * (p[0] - b[0])
            dot = (b[0] - a[0]) * (p[0] - b[0]) + (b[1] - a[1]) * (p[1] - b[1])
            if abs(cr) < 1e-8 and dot > 0:
                out[-1] = p; continue
        out.append(p)
    return out


_PADS = []      # pad polygons of the chain being pulled (set by pull_chain): copper inside them is invisible


def _inpad(p):
    return any(P.covers(Point(p)) for P in _PADS)


def cost(pts):
    """length + BEND per visible bend + JOG per visible jog (piece < JOG_LEN between bends) or visible
    non-octilinear piece.  Corners and pieces inside the end pads' copper are invisible and free."""
    pts = simplify(pts)
    L = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    nb = sum(1 for k in range(1, len(pts) - 1) if not _inpad(pts[k]))
    jogs = 0
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]
        vis = not (_inpad(a) and _inpad(b))
        if not vis:
            continue
        if not octi(b[0] - a[0], b[1] - a[1]):
            jogs += 1
        elif 1 <= k < len(pts) - 2 and math.dist(a, b) < JOG_LEN:
            jogs += 1
    return L + BEND * nb + JOG * jogs + ENTRY * _bad_entries(pts)


ENTRY = 2.0     # a pad entry whose crossing segment does not aim at the pad centre (v6 chain cost: 2 / bad entry)


def _bad_entries(pts):
    """chain ends sitting at an end pad's centre whose segment crossing the pad edge does not pass within 0.05 mm of
    that centre (the metric's rule; landing on an elongated pad's centre line is fine)."""
    n = 0
    for P in _PADS:
        for c, seq in ((pts[0], pts), (pts[-1], pts[::-1])):
            if not P.covers(Point(c)):
                continue
            for a, b in zip(seq, seq[1:]):
                if P.covers(Point(a)) and not P.covers(Point(b)):
                    dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy)
                    if L < 1e-9:
                        break
                    d = abs((c[0] - a[0]) * dy - (c[1] - a[1]) * dx) / L
                    if d > 0.05:
                        x0, y0, x1, y1 = P.bounds
                        W, H = x1 - x0, y1 - y0
                        if not (max(W, H) > 1.2 * min(W, H) and (abs(a[0] - c[0]) < 0.05 or abs(a[1] - c[1]) < 0.05)):
                            n += 1
                    break
            break
    return n


def candidates(a, b, nslide=4):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if octi(dx, dy):
        return [[a, b]]
    m = min(abs(dx), abs(dy)); sx, sy = math.copysign(1, dx), math.copysign(1, dy)
    horiz = abs(dx) > abs(dy)
    rest = abs(abs(dx) - abs(dy))
    out = []
    for f in [0.0, 1.0] + [k / (nslide + 1) for k in range(1, nslide + 1)]:
        s_ = rest * f
        p1 = (a[0] + sx * s_, a[1]) if horiz else (a[0], a[1] + sy * s_)
        p2 = (p1[0] + sx * m, p1[1] + sy * m)
        out.append(simplify([a, R5(p1), R5(p2), b]))
    return out


class Obstacles:
    """exact other-net geometry per layer: (centre geometry, net, extra radius, clearance)."""

    def __init__(self, R, route):
        self.R = R; g = R.g
        self.layers = list(g.layers)
        self.static = {l: [] for l in self.layers}
        for p in g.pads:
            if p["kind"] == "npth":
                continue
            for l in p["layers"]:
                if getattr(R, "TRUE", False) and p.get("ovr") is not None:
                    # true_rules override: the pair clearance is the override whatever the track's class (stored
                    # negative: ok() uses it as is instead of the class max)
                    self.static[g.layers[l]].append((p["poly"], p["net"], 0.0, -(max(p["ovr"], p["mask_exp"]) + 0.002)))
                else:
                    self.static[g.layers[l]].append((p["poly"], p["net"], 0.0, max(R.clr(p["net"]), p.get("cfl") or 0.0, p["mask_exp"]) + 0.002))
        for h in g.holes:
            for l in self.layers:
                self.static[l].append((g.hole_geom(h), "<hole>", h[2], R.HOLE_CLR))
        for poly, ls in R.rule_keep:
            for l in ls:
                self.static[g.layers[l]].append((poly, "<keepout>", 0.0, 0.0))
        for poly, l, allowed in getattr(R, "mask_keep", []):
            an = [k for k, v in R.netid.items() if v == allowed and "\t" not in k]
            self.static[g.layers[l]].append((poly, an[0] if an else "<mask>", 0.0, 0.0))
        for (poly, nid, ls, zclr, pk) in getattr(R, "thermals", []):
            net = [k for k, v in R.netid.items() if v == nid and "\t" not in k]
            for l in ls:
                self.static[g.layers[l]].append((poly, net[0] if net else "<therm>", 0.0, zclr))
        self.route = route
        self.rebuild()

    def rebuild(self):
        self.trees = {}
        self.rmax = {}
        for l in self.layers:
            self.rebuild_layer(l)

    def rebuild_layer(self, l):
        items = list(self.static[l])
        for s in self.route["segments"]:
            if s["layer"] == l:
                a, b = tuple(s["a"]), tuple(s["b"])
                items.append((LineString([a, b]) if a != b else Point(a), s["net"], s["w"] / 2, self.R.clr(s["net"])))
        for v in self.route["vias"]:
            items.append((Point(v["x"], v["y"]), v["net"], v["d"] / 2, self.R.clr(v["net"])))
            items.append((Point(v["x"], v["y"]), v["net"] + "<hole>", v["drill"] / 2, self.R.HOLE_CLR))
        self.trees[l] = (shapely.STRtree([it[0] for it in items]), items)
        self.rmax[l] = max([it[2] for it in items] + [0.0])

    def ok(self, net, layer, pts, w):
        R = self.R
        tree, items = self.trees[layer]
        bnd = R.g.outline.boundary
        for a, b in zip(pts, pts[1:]):
            L = LineString([a, b]) if a != b else Point(a)
            E = (getattr(R, "edge_net", None) or {}).get(net, R.EDGE)     # per-net override (pnr/crossfix.py)
            if bnd.distance(L) < E + w / 2 - EPS or not R.g.outline.contains(L):
                return False
            for k in tree.query(L, predicate="dwithin", distance=w / 2 + max(R.CLR_MAX, R.HOLE_CLR) + self.rmax[layer] + 0.05):
                G, onet, r, clr = items[k]
                if onet == net or onet == net + "<hole>":
                    continue
                lim = -clr if clr < 0 else (clr if (onet or "").endswith("<hole>") else max(clr, R.clr(net)))
                if L.distance(G) < w / 2 + r + lim - EPS:
                    return False
        return True


def chains(segs, anchors):
    """split one net/layer/width segment set into maximal chains between anchors / junctions."""
    adj = collections.defaultdict(list)
    for k, s in enumerate(segs):
        a, b = R5(s["a"]), R5(s["b"])
        adj[a].append((b, k)); adj[b].append((a, k))
    used = set(); out = []
    stop = lambda p: p in anchors or len(adj[p]) != 2
    for start in list(adj):
        if not stop(start):
            continue
        for nb, k in adj[start]:
            if k in used:
                continue
            pts = [start, nb]; used.add(k); ks = [k]
            cur, prev = nb, start
            while not stop(cur):
                nxt = [(q, kk) for q, kk in adj[cur] if kk not in used]
                if not nxt:
                    break
                q, kk = nxt[0]
                used.add(kk); ks.append(kk); pts.append(q); prev, cur = cur, q
            out.append((pts, ks))
    # pure loops (no anchor): leave as they are
    return out


AIM = 0.05     # a run may end up to this far off a pad centre (still "aimed at the centre"), the rest in pad copper


def pad_tol_cands(a, b, padpoly, at_end):
    """near-octilinear a -> b where b (at_end) or a (start) is a pad centre: shift the pad-side end by <= AIM inside
    the pad so the visible run is exactly octilinear; the correction is an in-pad piece (invisible copper)."""
    out = []
    dx, dy = b[0] - a[0], b[1] - a[1]
    for (ex, ey) in ((dx, 0.0), (0.0, dy), (math.copysign(abs(dy), dx), dy), (dx, math.copysign(abs(dx), dy))):
        # target vector (ex, ey) octilinear; the pad end moves by the difference
        mx, my = ex - dx, ey - dy
        if math.hypot(mx, my) > AIM or (abs(ex) < 1e-9 and abs(ey) < 1e-9):
            continue
        if at_end:
            q = R5((b[0] + mx, b[1] + my))
            if padpoly.covers(Point(q)):
                out.append([a, q, b])
        else:
            q = R5((a[0] - mx, a[1] - my))
            if padpoly.covers(Point(q)):
                out.append([a, q, b])
    return out


def pull_chain(O, net, layer, w, pts, before=None, after=None, pad0=None, pad1=None):
    """greedy farthest-reach pull of one chain; before/after: neighbouring points outside the chain at its ends
    (for the corner check where the chain meets the rest of the net).  Repair mode: when the chain itself breaks
    exact clearance, any legal replacement is taken, even a longer one."""
    global _PADS
    _PADS = [P for P in (pad0, pad1) if P is not None]
    pts = simplify(pts)
    repair = not O.ok(net, layer, pts, w)
    if len(pts) < 3 and not repair:
        return pts
    out = [pts[0]]
    i = 0
    n = len(pts)
    while i < n - 1:
        best = None
        for j in range(n - 1, i, -1):
            if j == i + 1 and best is None:
                best = (j, [pts[i], pts[j]])
                break
            cand = None
            cl = candidates(pts[i], pts[j])
            if j == n - 1 and pad1 is not None:
                cl = cl + pad_tol_cands(pts[i], pts[j], pad1, True)
            if i == 0 and pad0 is not None:
                cl = cl + pad_tol_cands(pts[i], pts[j], pad0, False)
            for c in cl:
                seq = out[:-1] + c
                # corners inside the candidate and where it meets the chain before / after
                full = ([before] if before is not None and len(out) == 1 else []) + seq + \
                       (pts[j + 1:j + 2] if j + 1 < n else ([after] if after is not None else []))
                if not all(turn_ok(full[k - 1], full[k], full[k + 1]) for k in range(1, len(full) - 1)):
                    continue
                if not O.ok(net, layer, c, w):
                    continue
                if cand is None or cost(c) < cost(cand):
                    cand = c
            if cand is not None:
                # only accept a long reach if it is no worse than the original sub-chain (repair: if that sub-chain
                # is illegal, any legal reach is better)
                if cost(cand) <= cost(pts[i:j + 1]) + 1e-9 or (repair and not O.ok(net, layer, pts[i:j + 1], w)):
                    best = (j, cand)
                    break
        j, c = best
        out = out[:-1] + c
        i = j
    out = simplify(out)
    if repair:
        return out if O.ok(net, layer, out, w) else pts
    return out if cost(out) < cost(pts) - 1e-6 else pts


def _isect(A, u, B, v):
    """intersection of the lines A + s u and B + t v (None if parallel)."""
    den = u[0] * v[1] - u[1] * v[0]
    if abs(den) < 1e-12:
        return None
    s = ((B[0] - A[0]) * v[1] - (B[1] - A[1]) * v[0]) / den
    return (A[0] + s * u[0], A[1] + s * u[1])


def slide_chain(O, net, layer, w, pts, align=()):
    """slide interior straight runs sideways: run k (pts[k] -> pts[k+1], both ends at bends) is translated
    perpendicular to itself and its two neighbours keep their directions (re-intersected).  Candidate offsets put
    the run on an alignment coordinate (pad centre lines of the chain's anchors) or make a neighbouring segment
    vanish (removes jogs / staircases).  Accepted when legal (exact clearance, no corner > 90 deg) and cheaper."""
    pts = simplify(pts)
    improved = True
    guard = 0
    while improved and guard < 50:
        improved = False; guard += 1
        n = len(pts)
        for k in range(1, n - 2):
            A, B = pts[k], pts[k + 1]
            d = (B[0] - A[0], B[1] - A[1]); L = math.hypot(*d)
            if L < 1e-9:
                continue
            u = (d[0] / L, d[1] / L); nrm = (-u[1], u[0])
            P0, P3 = pts[k - 1], pts[k + 2]
            u0 = (A[0] - P0[0], A[1] - P0[1]); u2 = (P3[0] - B[0], P3[1] - B[1])
            if math.hypot(*u0) < 1e-9 or math.hypot(*u2) < 1e-9:
                continue
            offs = set()
            # make the previous / next segment vanish: the run passes through P0 / P3
            offs.add(round((P0[0] - A[0]) * nrm[0] + (P0[1] - A[1]) * nrm[1], 6))
            offs.add(round((P3[0] - A[0]) * nrm[0] + (P3[1] - A[1]) * nrm[1], 6))
            for q in align:            # pad centre lines
                offs.add(round((q[0] - A[0]) * nrm[0] + (q[1] - A[1]) * nrm[1], 6))
            best = None
            for o in offs:
                if abs(o) < 1e-6 or abs(o) > 2.0:
                    continue
                A2 = (A[0] + nrm[0] * o, A[1] + nrm[1] * o)
                nA = _isect(P0, u0, A2, u); nB = _isect(A2, u, P3, u2)
                if nA is None or nB is None:
                    continue
                cand = simplify(pts[:k] + [R5(nA), R5(nB)] + pts[k + 2:])
                # directions of the neighbours must not flip (the neighbour would turn back on itself)
                if (nA[0] - P0[0]) * u0[0] + (nA[1] - P0[1]) * u0[1] < -1e-9 or (P3[0] - nB[0]) * u2[0] + (P3[1] - nB[1]) * u2[1] < -1e-9:
                    continue
                if not all(turn_ok(cand[i - 1], cand[i], cand[i + 1]) for i in range(1, len(cand) - 1)):
                    continue
                if cost(cand) >= cost(pts) - 1e-6:
                    continue
                if not O.ok(net, layer, cand, w):
                    continue
                if best is None or cost(cand) < cost(best):
                    best = cand
            if best is not None:
                pts = best; improved = True
                break
    return pts


def net_islands(R, net, segs, vias):
    """number of separate islands that contain this net's pads, with KiCad's connection rule: items join through
    their anchors only - a track end with its round cap (touching the other item's copper), a via's or pad's centre
    inside the other item's copper; vias
    and PTH pads span all layers.  1 = every pad connected."""
    g = R.g
    items = []          # (kind, geometry, radius, layers, endpoints)
    for s in segs:
        a, b = tuple(s["a"]), tuple(s["b"])
        items.append(("t", LineString([a, b]) if a != b else Point(a), s["w"] / 2, {s["layer"]}, (Point(a), Point(b))))
    for v in vias:
        P_ = Point(v["x"], v["y"])
        items.append(("v", P_, v["d"] / 2, set(g.layers), (P_,)))
    npad = 0
    for p in g.pads:
        if p["net"] == net and p["kind"] != "npth" and p["layers"]:
            items.append(("p", p["poly"], 0.0, {g.layers[l] for l in p["layers"]}, (Point(p["X"], p["Y"]),))); npad += 1
    if npad + len(vias) < 2:
        return 1
    par = list(range(len(items)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    tree = shapely.STRtree([it[1] for it in items])
    rmax = max(it[2] for it in items)
    for k, (kind, G, r, ls, ends) in enumerate(items):
        # a track end joins with its round cap (distance <= both half widths); a pad / via joins by its centre
        rc = r if kind == "t" else 0.0
        for e in ends:
            for j in tree.query(e, predicate="dwithin", distance=rmax + rc + 1e-6):
                if j == k:
                    continue
                kind2, G2, r2, ls2, _ = items[j]
                if ls & ls2 and G2.distance(e) <= r2 + rc + 1e-6:
                    par[f(j)] = f(k)
    # islands holding a pad or a via: a stub (pad -> track -> via) detached from its via counts as two
    nv0 = len(items) - npad - len(vias)
    anchored = {f(k) for k in range(nv0, len(items))}
    return len(anchored)


def pull(R, route, passes=6, log=print, nets=None):
    """in place on route (segments / vias); returns (cost before, cost after).  nets: only these nets move (the rest
    are obstacles)."""
    g = R.g
    O = Obstacles(R, route)
    vset = collections.defaultdict(set)
    for v in route["vias"]:
        vset[v["net"]].add(R5((v["x"], v["y"])))
    padpolys = collections.defaultdict(list)
    for k, p in enumerate(g.pads):
        p["_pid"] = k
        if p["net"] and p["kind"] != "npth":
            for l in p["layers"]:
                padpolys[(p["net"], g.layers[l])].append(p)
    # split every segment at same-net via positions and pad centres lying on it, so they become chain nodes
    stops = collections.defaultdict(set)
    for v in route["vias"]:
        stops[v["net"]].add(R5((v["x"], v["y"])))
    for p in g.pads:
        if p["net"] and p["kind"] != "npth":
            stops[p["net"]].add(R5((p["X"], p["Y"])))
    out = []
    for s in route["segments"]:
        if nets is not None and s["net"] not in nets:
            out.append(s)
            continue
        a, b = R5(s["a"]), R5(s["b"])
        L = math.dist(a, b)
        cuts = []
        for q in stops.get(s["net"], ()):
            if q in (a, b) or L < 1e-9:
                continue
            t = ((q[0] - a[0]) * (b[0] - a[0]) + (q[1] - a[1]) * (b[1] - a[1])) / (L * L)
            if 0 < t < 1 and abs((q[0] - a[0]) * (b[1] - a[1]) - (q[1] - a[1]) * (b[0] - a[0])) / L < 1e-4:
                cuts.append((t, q))
        pts = [a] + [q for _, q in sorted(cuts)] + [b]
        for p0, p1 in zip(pts, pts[1:]):
            out.append(dict(s, a=list(p0), b=list(p1)))
    route["segments"] = out
    tot0 = None
    for ps in range(passes):
        gain = 0.0; total = 0.0
        groups = collections.defaultdict(list)
        for s in route["segments"]:
            groups[(s["net"], s["layer"], s["w"])].append(s)
        for key in list(groups):
            net, layer, w = key
            if nets is not None and net not in nets:
                continue
            segs = groups[key]
            newsegs = []
            # anchors: vias, points inside own pads (pad copper), ends of segments of other widths
            pts_all = {R5(s["a"]) for s in segs} | {R5(s["b"]) for s in segs}
            anchors = set(p for p in pts_all if p in vset[net])
            adj = collections.defaultdict(set)
            for s in segs:
                a_, b_ = R5(s["a"]), R5(s["b"])
                adj[a_].add(b_); adj[b_].add(a_)
            for p in padpolys.get((net, layer), []):
                c = R5((p["X"], p["Y"]))
                inside = [q for q in pts_all if p["poly"].covers(Point(q))]
                anchors.update(inside)
                if c in pts_all:
                    # the centre's own lead-in (degree-2 points reached from the centre without leaving the pad) is
                    # free, so the visible track can aim straight from the centre; points where other copper passes
                    # through the pad stay anchors (the pad joins them)
                    for nb in adj[c]:
                        prev, cur = c, nb
                        while cur != c and len(adj[cur]) == 2 and p["poly"].covers(Point(cur)) and cur not in vset[net]:
                            anchors.discard(cur)
                            nxt = [q for q in adj[cur] if q != prev]
                            if not nxt:
                                break
                            prev, cur = cur, nxt[0]
                    pid = p["_pid"]
                    hd = R.midrow.get(pid)
                    if hd is not None:
                        # fine-pitch mid-row pin: the first on-axis point past the pad edge stays (straight axis exit)
                        ax = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)][hd]   # (dx, dy)
                        half = (p["W"] if ax[0] else p["H"]) / 2
                        cand = [q for q in pts_all if not p["poly"].covers(Point(q)) and
                                abs((q[0] - c[0]) * ax[1] - (q[1] - c[1]) * ax[0]) < 1e-3 and
                                (q[0] - c[0]) * ax[0] + (q[1] - c[1]) * ax[1] > half]
                        if cand:
                            anchors.add(min(cand, key=lambda q: math.dist(q, c)))
            for s in route["segments"]:
                if s["net"] == net and s["layer"] == layer and s["w"] != w:
                    anchors.add(R5(s["a"])); anchors.add(R5(s["b"]))
            for pts, ks in chains(segs, anchors):
                c0 = cost(pts)
                pc = {R5((p["X"], p["Y"])): p["poly"] for p in padpolys.get((net, layer), []) if R.midrow.get(p["_pid"]) is None}
                newp = pull_chain(O, net, layer, w, pts, pad0=pc.get(pts[0]), pad1=pc.get(pts[-1]))
                # slide runs onto pad centre lines / remove jogs, then pull again
                al = [newp[0], newp[-1]] + [(p["X"], p["Y"]) for p in padpolys.get((net, layer), [])
                                            if p["poly"].covers(Point(newp[0])) or p["poly"].covers(Point(newp[-1]))]
                s2 = slide_chain(O, net, layer, w, newp, al)
                if s2 != newp:
                    newp = pull_chain(O, net, layer, w, s2, pad0=pc.get(s2[0]), pad1=pc.get(s2[-1]))
                c1 = cost(newp)
                total += c1
                if c1 < c0 - 1e-6:
                    gain += c0 - c1
                for a, b in zip(newp, newp[1:]):
                    newsegs.append(dict(net=net, layer=layer, w=w, a=list(a), b=list(b)))
            # segments not in any chain (loops): keep
            inch = set()
            for pts, ks in chains(segs, anchors):
                inch.update(ks)
            for k, s in enumerate(segs):
                if k not in inch:
                    newsegs.append(s)
            changed = len(newsegs) != len(segs) or any(
                (R5(a["a"]), R5(a["b"])) != (R5(b["a"]), R5(b["b"])) for a, b in zip(newsegs, segs))
            if changed:
                # connectivity guard: the net's pads must stay as connected as before (exact geometry)
                vv = [v for v in route["vias"] if v["net"] == net]
                others = [s_ for k_, gs in groups.items() if k_[0] == net and k_ != key for s_ in gs]
                before = net_islands(R, net, others + segs, vv)
                after = net_islands(R, net, others + newsegs, vv)
                if after > before:
                    log("  pull: %s on %s would split the net (%d -> %d islands): kept" % (net, layer, before, after))
                    newsegs = segs; changed = False
            groups[key] = newsegs
            if changed:          # later nets see this net's new copper
                route["segments"] = [s for gs in groups.values() for s in gs]
                O.route = route
                O.rebuild_layer(layer)
        route["segments"] = [s for gs in groups.values() for s in gs]
        O.route = route; O.rebuild()
        if tot0 is None:
            tot0 = total + gain
        log("pull pass %d: gain %.2f (cost %.1f)" % (ps, gain, total))
        if gain < 0.05:
            break
    return tot0, total
