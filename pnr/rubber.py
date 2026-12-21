"""rubber.py - I003: simultaneous ordered rubber-band realisation of a topology (ideas100 C02 + G03 steps 3-4), plus
INF-E, the topology-signature extractor.  Standalone: nothing in the flow calls it.

Topology (INF-E, `extract`)
---------------------------
Any copper (human, relaxed, tool) is cut, per layer and net, into *paths*: maximal track chains between anchors.  An
anchor is a node of degree != 2, a node inside its own net's pad on that layer, or a node on its own net's via.
Each path end is a terminal: ('pad', pad index) -> the pad centre; ('via', via index) -> the via centre; ('node', xy)
-> a junction (T-point) or a dangling end, kept at its point.  Junctions become fixed point features of their net (a
disk of the widest incident track) and vias fixed via features, so the triangulation of pnr/topo.py (INF-B) sees
every terminal as an obstacle and the dual-graph walk of a path is its homotopy class.

A path's signature is its reduced sequence of crossed triangle edges (gap edges between two features: a crossing
immediately undone through the same edge cancels; touching an obstacle vertex is not a crossing) and, on every
triangle edge, the order of all crossings along it (from the copper).  `Sig.gap_sequence(p)` / `Sig.gap_order(L)` give
the reduced gap-level view (topo.gap_sequence and the order of the nets through each CDT gap, by projection on its cut)
that a topological router (I002) negotiates on.

Realisation (`realise`)
-----------------------
Only the signature is used: the geometry of the input copper is discarded (except terminals: pad / via / junction
points).  Each path is the shortest path through its channel of portals (one per crossed edge), every portal shrunk
to the slot the topology allows:
  * the obstacle interval of the edge: the points at the exact KiCad clearance (topo.obs_clr: classes, pad overrides,
    hole / edge rules) + w/2 from both end features and from the third features of the two adjacent triangles (own
    pads / vias / junctions: no limit);
  * the neighbours on the edge in the topology's order: s_j >= s_i + (w_i/2 + clr_ij + w_j/2) / sin(theta), theta the
    tracks' crossing angle with the edge (0 between two tracks of one net).
All paths are solved together by Gauss-Seidel on the funnel (string-pulling) problem: every path in turn takes its
shortest path through its current slots, the neighbour slots move with it, until nothing moves (block coordinate
descent on total length; no net order survives at the fixed point, there is no stale partner copper).  Portal limits
hold by construction; what portals cannot see (a chord cutting the corner of an obstacle between two fan edges, two
non-parallel tracks between portals) is found by an exact distance check and turned into a lazy margin on the two
portals around it (constraint generation), then Gauss-Seidel resumes.  Output: any-angle segments (KiCad accepts
them; octilinearisation is a later step), vias unchanged.

Exact bend geometry (I003 follow-up, `realise(wrap=Q, wrap_mode="select", wrap_squeezed=True)`)
-----------------------------------------------------------------------------------------------
Tracks spaced D along fan edges come out D cos(phi / 2) apart between the edges.  C02's fix: every bend of the
funnel solution nests around a root obstacle (the chain of neighbours holding it on its slot, down to the obstacle,
`wrap_root`) at the radius rho = clearance + the hard pair spacings of everything nested inside; consecutive same-side
bends are one node and the path is the taut hull chain around the union of the roots' offsets (core.buffer(rho), an
exact parallel offset of the inner tracks' curves, inscribed polygons of Q quad segments: < 0.1 um sagitta at Q = 64).
`select_wraps` switches single bends or whole same-root bundles to their wrap where the exact check improves.

API
---
    paths, fixed = rubber.decompose(bd, rules, route, layers)      # paths + junction / via features
    T = topo.Topo(bd, rules, fixed=fixed)
    sig = rubber.extract(T, paths)                                    # INF-E
    out, info = rubber.realise(T, sig, ...)                           # route.json-like
"""
import collections
import math

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point

import topo

MARG = 0.0             # mm added to every clearance kept by the realiser (the human packs at exactly the rule)
SINMIN = 1.0           # floor of sin(crossing angle) in the neighbour spacing (1: constant spacing D, jointly convex)
WRAP_CLIP = 0.15       # wrap bodies are clipped to the bend's funnel points' hull + this (mm)
WRAP_SNAP = 1e-4       # X / Y not a hull vertex but within this of one (on a body): the chain starts there
WRAP_TIE = 2e-5        # wrap bodies sit this far inside their exact offset (ties between touching bodies resolve)
EXIT_SNAP_LEN = 0.8     # free path ends on a pad face at most this long snap to the face middle (realise exit_snap)
FREEZE_ENDS = 60       # sweep of round 0 after which free path ends (x0 / x1 None) are fixed
QSEG = 64              # quad segments of the clearance buffers (inscribed error < 0.04 um at 0.4 mm)


# ------------------------------------------------------------------------------------------------ decomposition
class Path:
    __slots__ = ("pid", "net", "layer", "w", "pts", "t0", "t1", "p0", "p1", "r0", "r1", "x0", "x1", "cr")

    def __init__(self, pid, net, layer, w, pts, t0, t1):
        self.pid, self.net, self.layer, self.w, self.pts = pid, net, layer, w, pts
        self.t0, self.t1 = t0, t1          # terminals ('pad', i) / ('via', i) / ('node', (x, y))
        self.p0 = self.p1 = None           # terminal points
        self.r0 = self.r1 = None           # terminal regions (the path may end anywhere in its own pad / via)
        self.x0 = self.x1 = None           # pin exit: own-terminal vertex of the first / last crossed fan edge
        self.cr = []                       # crossings [(edge id, s_input, left_is_a)]


def _key(p):
    return (round(p[0], 4), round(p[1], 4))


def decompose(bd, rules, route, layers, nets=None):
    """cut route.json-like copper into paths (see module doc).  Returns (paths, fixed): `fixed` is the topo.Topo
    `fixed=` dict of the terminals that must be obstacles (vias, junction / dangling nodes as zero-length segments).
    nets: only these nets' tracks become paths (None = all)."""
    g = rules.g
    pads_by = collections.defaultdict(list)          # (net, layer) -> [(pad index, poly)]
    for i, p in enumerate(g.pads):
        if p["net"] and p["kind"] != "npth":
            for l in p["layers"]:
                pads_by[(p["net"], g.layers[l])].append((i, p["poly"]))
    vias_by = collections.defaultdict(list)          # (net, layer) -> [(via index, x, y, r)]
    for i, v in enumerate(route.get("vias", [])):
        ls = v.get("layers") or layers
        for L in ls:
            vias_by[(v["net"], L)].append((i, float(v["x"]), float(v["y"]), float(v["d"]) / 2))
    by = collections.defaultdict(list)
    for s in route.get("segments", []):
        if s["layer"] in layers and s.get("net") and (nets is None or s["net"] in nets):
            by[(s["net"], s["layer"])].append((float(s["w"]), tuple(s["a"]), tuple(s["b"])))
    paths, nodes = [], {}
    for (net, L), ss in sorted(by.items()):
        PB = pads_by.get((net, L), [])
        VB = vias_by.get((net, L), [])
        adj = collections.defaultdict(list)
        pos = {}
        for k, (w, a, b) in enumerate(ss):
            for p in (a, b):
                adj[_key(p)].append(k)
                pos.setdefault(_key(p), p)

        def term(n):
            x, y = pos[n]
            for i, poly in PB:
                if poly.distance(Point(x, y)) < 1e-4:
                    return ("pad", i)
            for i, vx, vy, r in VB:
                if math.hypot(vx - x, vy - y) <= r + 1e-4:
                    return ("via", i)
            return None

        tm = {n: term(n) for n in adj}
        anchor = {n for n in adj if len(adj[n]) != 2 or tm[n] is not None}
        used = [False] * len(ss)

        def walk(n0, k0):
            pts, ws, n, k = [pos[n0]], [], n0, k0
            while True:
                used[k] = True
                w, a, b = ss[k]
                n = _key(b) if _key(a) == n else _key(a)
                pts.append(pos[n])
                ws.append(w)
                if n in anchor:
                    return pts, ws, n
                nxt = [j for j in adj[n] if not used[j]]
                if not nxt:
                    return pts, ws, n
                k = nxt[0]

        chains = []
        for n0 in sorted(anchor):
            for k0 in adj[n0]:
                if not used[k0]:
                    chains.append((n0,) + walk(n0, k0))
        for k0 in range(len(ss)):           # loops without an anchor
            if not used[k0]:
                n0 = _key(ss[k0][1])
                anchor.add(n0)
                chains.append((n0,) + walk(n0, k0))
        for n0, pts, ws, n1 in chains:
            t0 = tm[n0] or ("node", n0)
            t1 = tm[n1] or ("node", n1)
            if t0 == t1 and t0[0] != "node":
                continue                     # copper inside its own pad / via
            if t0 == t1 and len(pts) <= 2:
                continue
            for t, n in ((t0, n0), (t1, n1)):
                if t[0] == "node":
                    wmax = max(ss[k][0] for k in adj[n])
                    nodes[(net, L, n)] = dict(net=net, layer=L, w=wmax, a=pos[n], b=pos[n])
            P = Path(len(paths), net, L, max(ws), [tuple(p) for p in pts], t0, t1)
            P.p0 = _tpoint(g, route, t0, pos[n0])
            P.p1 = _tpoint(g, route, t1, pos[n1])
            P.r0 = _tregion(g, route, t0)
            P.r1 = _tregion(g, route, t1)
            paths.append(P)
    fixed = dict(segments=list(nodes.values()),
                 vias=[dict(net=v["net"], x=v["x"], y=v["y"], d=v["d"]) for v in route.get("vias", [])])
    return paths, fixed


TERM_IN = 0.001        # a track end lies this far inside its terminal pad / via (KiCad connectivity)


def _tregion(g, route, t):
    """the region a path end may sit in: its own pad / via shrunk by TERM_IN (None: a fixed point)"""
    if t[0] == "pad":
        r = g.pads[t[1]]["poly"].buffer(-TERM_IN)
    elif t[0] == "via":
        v = route["vias"][t[1]]
        r = Point(float(v["x"]), float(v["y"])).buffer(max(float(v["d"]) / 2 - TERM_IN, 1e-4), quad_segs=16)
    else:
        return None
    return None if r.is_empty else r


def _tpoint(g, route, t, xy):
    if t[0] == "pad":
        c = g.pads[t[1]]["poly"].centroid
        return (c.x, c.y)
    if t[0] == "via":
        v = route["vias"][t[1]]
        return (float(v["x"]), float(v["y"]))
    return tuple(xy)


# ------------------------------------------------------------------------------------------ INF-E: signature
class Edges:
    """the gap edges (triangle edges between two features) of one topo layer, with their adjacent third vertices."""

    def __init__(self, T, L):
        lay = T.layer[L]
        P, lab = lay.pts, lay.pfeat
        idx = {}
        va, vb, third, gap = [], [], [], []
        ti, ki = np.nonzero(lay.edge_gap >= 0)
        for t, k in zip(ti, ki):
            a, b = int(lay.tri[t, (k + 1) % 3]), int(lay.tri[t, (k + 2) % 3])
            e = (min(a, b), max(a, b))
            c = int(lay.tri[t, k])
            if e in idx:
                third[idx[e]].append(c)
                continue
            idx[e] = len(va)
            va.append(e[0])
            vb.append(e[1])
            third.append([c])
            gap.append(int(lay.edge_gap[t, k]))
        self.L = L
        self.va, self.vb = np.array(va), np.array(vb)
        self.A, self.B = P[self.va], P[self.vb]
        self.fa, self.fb = lab[self.va], lab[self.vb]
        self.third = [sorted(set(int(lab[c]) for c in cs)) for cs in third]
        self.gap = np.array(gap)
        d = self.B - self.A
        self.len = np.hypot(d[:, 0], d[:, 1])
        self.u = d / np.maximum(self.len, 1e-12)[:, None]
        self.lines = shapely.linestrings(np.stack([self.A, self.B], axis=1))
        self.tree = shapely.STRtree(self.lines)


def _cross(ux, uy, vx, vy):
    return ux * vy - uy * vx


class Sig:
    """topology signature: per path its crossings [(edge, s, left_is_a)], per layer and edge the crossing order."""

    def __init__(self, T, paths, edges):
        self.T, self.paths, self.edges = T, paths, edges
        self.order = {L: collections.defaultdict(list) for L in edges}     # L -> edge -> [(pid, k)] in s order
        for p in paths:
            for k, (e, s, la) in enumerate(p.cr):
                self.order[p.layer][e].append((s, p.pid, k))
        for L in self.order:
            for e, lst in self.order[L].items():
                lst.sort()
                self.order[L][e] = [(pid, k) for _, pid, k in lst]

    def gap_sequence(self, p):
        """the reduced gap-level sequence of path p: consecutive crossings of one gap (a fan) are one"""
        E = self.edges[p.layer]
        out = []
        for e, s, la in p.cr:
            g = int(E.gap[e])
            if not out or out[-1] != g:
                out.append(g)
        return out

    def gap_order(self, L):
        """{gap: [pid, ...]} the paths through each CDT gap of L in order along its cut (from fa to fb)"""
        E = self.edges[L]
        lay = self.T.layer[L]
        acc = collections.defaultdict(list)
        for p in self.paths:
            if p.layer != L:
                continue
            last = None
            for e, s, la in p.cr:
                g = int(E.gap[e])
                if g == last:
                    continue
                last = g
                cid = lay.gap_cut.get(g)
                x = E.A[e] + s * E.u[e]
                if cid is not None:
                    c = self.T.cut_list[cid]
                    t = LineString([c.p, c.q]).project(Point(x)) if c.d0 > 0 else 0.0
                else:
                    t = s
                acc[g].append((t, p.pid))
        return {g: [pid for _, pid in sorted(v)] for g, v in acc.items()}


def _crossings(E, pts):
    """[(edge, s, left_is_a)] of a polyline over the gap edges, reduced (immediate backtracks cancel)."""
    ln = LineString(pts)
    P = np.asarray(pts, float)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    ev = []
    for e in E.tree.query(ln, predicate="intersects"):
        e = int(e)
        a, u, le = E.A[e], E.u[e], E.len[e]
        for i in range(len(P) - 1):
            p, q = P[i], P[i + 1]
            d = q - p
            den = _cross(d[0], d[1], u[0], u[1])
            if abs(den) < 1e-14:
                continue
            w = a - p
            t = _cross(w[0], w[1], u[0], u[1]) / den        # along the polyline segment
            s = _cross(w[0], w[1], d[0], d[1]) / den        # along the edge
            if -1e-12 <= t <= 1 + 1e-12 and 1e-7 < s < le - 1e-7:
                la = _cross(d[0], d[1], a[0] - p[0] - t * d[0], a[1] - p[1] - t * d[1]) > 0
                ev.append((cum[i] + t * (cum[i + 1] - cum[i]), e, s, la))
    ev.sort()
    st = []
    for x, e, s, la in ev:
        if st and st[-1][1] == e and abs(st[-1][0] - x) < 1e-9:
            continue                       # the same crossing found from two polyline segments (at a vertex)
        if st and st[-1][1] == e:
            st.pop()
        else:
            st.append((x, e, s, la))
    return [(e, s, la) for x, e, s, la in st]


def extract(T, paths):
    """the signature of the paths on T's triangulation.  Pin exit: when the first (last) crossed edge is a fan edge of the
    path's own start (end) pad / via, the path leaves the terminal at that edge's own-terminal vertex (x0 / x1); the
    realiser starts the funnel there (a start point inside the fan would lie past some of its portals)."""
    edges = {L: Edges(T, L) for L in T.layers}
    trees = {}
    for L in T.layers:
        F = [f for f in T.features if L in f.layers and f.kind in ("pad", "fixed") and f.net]
        trees[L] = (shapely.STRtree([f.shape for f in F]), F)
    for p in paths:
        E = edges[p.layer]
        cr = _crossings(E, p.pts) if len(p.pts) >= 2 else []
        tree, F = trees[p.layer]

        def own(pt):
            return {F[i].fid for i in tree.query(Point(pt), predicate="dwithin", distance=1e-4) if F[i].net == p.net}
        f0, f1 = own(p.pts[0]), own(p.pts[-1])
        p.cr = cr
        p.x0 = p.x1 = None
        if cr:
            for k, fs, attr in ((0, f0, "x0"), (len(cr) - 1, f1, "x1")):
                e = cr[k][0]
                v = E.A[e] if int(E.fa[e]) in fs else E.B[e] if int(E.fb[e]) in fs else None
                if v is not None:
                    setattr(p, attr, (float(v[0]), float(v[1])))
    return Sig(T, paths, edges)


# -------------------------------------------------------------------------------------------------- funnel
def funnel(start, end, L, R):
    """shortest path from start to end through portals (L[k], R[k]) (left / right as seen along the travel, left =
    positive cross product).  Returns [(point, portal index)] of the apexes, start (-1) and end (len(L))."""
    n = len(L)
    PL = [start] + list(L) + [end]
    PR = [start] + list(R) + [end]
    out = [(start, -1)]
    ax, ay = start
    fl, fr = start, start
    li = ri = ai = 0
    i = 1
    guard = 0
    while i < n + 2:
        guard += 1
        if guard > (n + 2) * (n + 2) + 100:
            break
        lx, ly = PL[i]
        rx, ry = PR[i]
        # right side
        if _cross(fr[0] - ax, fr[1] - ay, rx - ax, ry - ay) >= 0:
            same = abs(fr[0] - ax) < 1e-12 and abs(fr[1] - ay) < 1e-12
            if same or _cross(fl[0] - ax, fl[1] - ay, rx - ax, ry - ay) <= 0:
                fr, ri = (rx, ry), i
            else:
                ax, ay = fl
                ai = li
                out.append((fl, li - 1))
                fl = fr = (ax, ay)
                li = ri = ai
                i = ai + 1
                continue
        # left side
        if _cross(fl[0] - ax, fl[1] - ay, lx - ax, ly - ay) <= 0:
            same = abs(fl[0] - ax) < 1e-12 and abs(fl[1] - ay) < 1e-12
            if same or _cross(fr[0] - ax, fr[1] - ay, lx - ax, ly - ay) >= 0:
                fl, li = (lx, ly), i
            else:
                ax, ay = fr
                ai = ri
                out.append((fr, ri - 1))
                fl = fr = (ax, ay)
                li = ri = ai
                i = ai + 1
                continue
        i += 1
    if out[-1][1] != n:
        out.append((end, n))
    return out


# -------------------------------------------------------------------------------------------------- realiser
class Realiser:
    def __init__(self, T, sig, log=None, sinmin=SINMIN, marg=MARG):
        self.T, self.sig, self.R = T, sig, T.R
        self.log = log or (lambda s: None)
        self.sinmin, self.marg = sinmin, marg
        self.paths = sig.paths
        self._obs = {}
        self._obsf = {}                # same key -> (feature binding the low end, feature binding the high end)
        self.wrapq = 0                 # >0: nested-offset bend geometry (wrap_polylines) with this many quad segments
        self.wrapfac = 1.0             # wrap body radius factor (1: inscribed; 1 / cos(pi / 4Q): circumscribed)
        self.wrap_squeezed = False     # a squeezed bend (between its bounds) still nests around its closer side
        self.wrap_along = False        # wrap radius from the along-edge slot distance (True) or the nesting sum
        self.rung_legal = False        # paths with no crossings hop between the clear parts of their terminals
        self.exit_legal = False        # free pin exits (x0 / x1 None) end only where the track end keeps clearance
        self._legal = {}
        self.wrap_passes = 0           # refinement passes of wrap_polylines (inner copper / features in the bodies)
        self.poly = None
        P = self.paths
        # per crossing state
        self.s = [np.array([c[1] for c in p.cr], float) for p in P]
        self.sin = [np.ones(len(p.cr)) for p in P]
        self.mlo = [np.zeros(len(p.cr)) for p in P]
        self.mhi = [np.zeros(len(p.cr)) for p in P]
        self.pairm = collections.defaultdict(float)          # (pid, k, pid2, k2) -> extra spacing
        self.sinf = None                                      # frozen crossing sines (realise(freeze_sin=True))
        self.soft_marg = 0.0                                  # soft extra clearance (set_soft_margin)
        self.slo = [np.zeros(len(p.cr)) for p in P]
        self.shi = [np.zeros(len(p.cr)) for p in P]
        self.lo0 = []
        self.hi0 = []
        for p in P:
            E = sig.edges[p.layer]
            lo, hi = [], []
            for e, s, la in p.cr:
                a, b = self.obstacle_interval(E, e, p.net, p.w)
                lo.append(a)
                hi.append(b)
            self.lo0.append(np.array(lo))
            self.hi0.append(np.array(hi))
        # neighbours on each edge (in order)
        self.pos = {}                  # (pid, k) -> (layer, edge, index in order)
        for L, od in sig.order.items():
            for e, lst in od.items():
                for i, (pid, k) in enumerate(lst):
                    self.pos[(pid, k)] = (L, e, i)
        self.apex = [None] * len(P)

    # ---- obstacle interval of an edge for a net
    def obstacle_interval(self, E, e, net, w):
        key = (E.L, e, net, w)
        r = self._obs.get(key)
        if r is not None:
            return r
        T = self.T
        a, b, le = E.A[e], E.B[e], E.len[e]
        seg = LineString([tuple(a), tuple(b)])
        forb = []
        for f in sorted({int(E.fa[e]), int(E.fb[e])} | set(E.third[e])):
            F = T.features[f]
            if F.kind in ("pad", "fixed") and F.net is not None and F.net == net:
                continue
            D = T.obs_clr(f, net) + w / 2 + self.marg
            if F.kind == "keepout":
                D = w / 2 + self.marg
            zone = F.core.buffer(F.r + D, quad_segs=QSEG)
            it = zone.intersection(seg)
            if it.is_empty:
                continue
            ts = [seg.project(Point(xy)) for xy in shapely.get_coordinates(it)]
            forb.append((min(ts), max(ts), f))
        forb.sort()
        free, cur, fcur = [], 0.0, None
        for x0, x1, f in forb:
            if x0 > cur:
                free.append((cur, x0, fcur, f))
            if x1 > cur:
                cur, fcur = x1, f
        if cur < le:
            free.append((cur, le, fcur, None))
        if not free:
            # closed for this net: the midpoint of the least-blocked spot (a degenerate slot)
            m = le / 2
            r = (m, m)
            fb = (None, None)
        else:
            x = max(free, key=lambda x: x[1] - x[0])
            r, fb = (x[0], x[1]), (x[2], x[3])
        self._obs[key] = r
        self._obsf[key] = fb
        return r

    def spacing(self, p, k, q, j, soft=True):
        P, Q = self.paths[p], self.paths[q]
        if P.net == Q.net:
            return 0.0
        D = P.w / 2 + Q.w / 2 + self.R.pair(P.net, Q.net) + self.marg
        if not soft:
            return D
        D += self.soft_marg + self.pairm.get((min((p, k), (q, j)), max((p, k), (q, j))), 0.0)
        if self.sinf is not None:        # angle-aware spacing, frozen at the last round (soft: never destabilises)
            return D / max(self.sinf[p][k], self.sinf[q][j], 0.3)
        sn = 1.0 if self.sinmin >= 1.0 else max(self.sin[p][k], self.sin[q][j], self.sinmin)
        return D / sn

    def _bounds1(self, p, k, soft):
        P = self.paths[p]
        lo = self.lo0[p][k] + ((self.mlo[p][k] + self.slo[p][k]) if soft else 0.0)
        hi = self.hi0[p][k] - ((self.mhi[p][k] + self.shi[p][k]) if soft else 0.0)
        lst = self.sig.order[P.layer][P.cr[k][0]]
        i = self.pos[(p, k)][2]
        for j in range(i):
            q, kk = lst[j]
            v = self.s[q][kk] + self.spacing(q, kk, p, k, soft)
            if v > lo:
                lo = v
        for j in range(i + 1, len(lst)):
            q, kk = lst[j]
            v = self.s[q][kk] - self.spacing(p, k, q, kk, soft)
            if v < hi:
                hi = v
        return lo, hi

    def bounds(self, p):
        """current slot [lo, hi] (s along each crossed edge) of path p's crossings, given its neighbours.  The lazy
        margins are soft: a slot they close is computed without them; a slot closed even then (neighbours not yet
        apart) shrinks to its midpoint, clamped to the obstacle interval."""
        P = self.paths[p]
        n = len(P.cr)
        lo = np.empty(n)
        hi = np.empty(n)
        bad = 0
        for k in range(n):
            a, b = self._bounds1(p, k, True)
            if a > b:
                ms = 0.5 * (a + b)                 # the soft slot's balance point
                a, b = self._bounds1(p, k, False)
                if a > b:
                    if a > b + 1e-5:
                        bad += 1
                    m = min(max(0.5 * (a + b), self.lo0[p][k]), self.hi0[p][k])
                else:
                    m = min(max(ms, a), b)         # as much of the margins as fits, balanced
                a = b = m
            lo[k], hi[k] = a, b
        return lo, hi, bad

    def solve_path(self, p):
        P = self.paths[p]
        n = len(P.cr)
        if n == 0:
            a, b = P.p0, P.p1
            if P.r0 is not None or P.r1 is not None:
                g0 = P.r0 if P.r0 is not None else Point(P.p0)
                g1 = P.r1 if P.r1 is not None else Point(P.p1)
                if self.rung_legal:
                    # a path with no crossings (a rung across one corridor, I002): the shortest hop between the
                    # parts of its two terminals where a track end keeps its clearance
                    if P.r0 is not None:
                        g0 = self._legal_region(p, 0, P.r0)
                    if P.r1 is not None:
                        g1 = self._legal_region(p, 1, P.r1)
                A, B = shapely.ops.nearest_points(g0, g1)
                a, b = (A.x, A.y), (B.x, B.y)
            self.apex[p] = [(a, -1), (b, 0)]
            return 0.0, 0
        E = self.sig.edges[P.layer]
        lo, hi, bad = self.bounds(p)
        Ls, Rs = [], []
        for k, (e, s0, la) in enumerate(P.cr):
            a, u = E.A[e], E.u[e]
            pl = (a[0] + lo[k] * u[0], a[1] + lo[k] * u[1])
            ph = (a[0] + hi[k] * u[0], a[1] + hi[k] * u[1])
            if la:
                Ls.append(pl)
                Rs.append(ph)
            else:
                Ls.append(ph)
                Rs.append(pl)
        p0, p1 = self.ends(p, E)
        ap = funnel(p0, p1, Ls, Rs)
        self.apex[p] = ap
        # crossing positions and angles
        snew = self.s[p].copy()
        for (q0, k0), (q1, k1) in zip(ap[:-1], ap[1:]):
            dx, dy = q1[0] - q0[0], q1[1] - q0[1]
            dl = math.hypot(dx, dy)
            for k in range(max(k0, 0), min(k1, n - 1) + 1):
                e = P.cr[k][0]
                a, u = E.A[e], E.u[e]
                den = _cross(dx, dy, u[0], u[1])
                if dl > 1e-12 and abs(den) > 1e-14:
                    wx, wy = a[0] - q0[0], a[1] - q0[1]
                    s = _cross(wx, wy, dx, dy) / den
                    snew[k] = min(max(s, lo[k]), hi[k])
                    sn = abs(den) / dl
                    if k == k0 and k != k1:
                        self.sin[p][k] = min(self.sin[p][k], sn)     # an apex: min of its two segments
                    else:
                        self.sin[p][k] = sn
                else:
                    snew[k] = min(max(snew[k], lo[k]), hi[k])
        mv = float(np.max(np.abs(snew - self.s[p]))) if n else 0.0
        self.s[p] = snew
        return mv, bad

    def ends(self, p, E):
        """the path's end points: fixed points, or the point of its terminal region nearest to the apex next to it"""
        P = self.paths[p]
        ap = self.apex[p]
        out = []
        for r, pt, side, x in ((P.r0, P.p0, 0, P.x0), (P.r1, P.p1, 1, P.x1)):
            if r is None:
                out.append(pt)
                continue
            if x is not None:
                out.append(x)      # exactly the portal's own vertex (on the pad / via edge: the track overlaps it)
                continue
            if ap is not None and len(ap) >= 3:
                tgt = ap[1][0] if side == 0 else ap[-2][0]
            else:
                k = 0 if side == 0 else len(P.cr) - 1
                e = P.cr[k][0]
                tgt = tuple(E.A[e] + self.s[p][k] * E.u[e])
            if r.contains(Point(tgt)):
                out.append(pt)
                continue
            if self.exit_legal:
                r = self._legal_region(p, side, r)
            q = shapely.ops.nearest_points(r, Point(tgt))[0]
            out.append((q.x, q.y))
        return out

    def snap_exit(self, r, q, maxlen=EXIT_SNAP_LEN):
        """the middle of the pad face that a free path end q lies on (the human leaves a pin through the middle of its
        end face): the side of the region's minimum rotated rectangle nearest q, when the region is rectangle-like and
        that side is at most maxlen long; else q"""
        try:
            rect = r.minimum_rotated_rectangle
        except Exception:
            return q
        if rect.geom_type != "Polygon" or r.area < 0.85 * rect.area:
            return q
        c = list(rect.exterior.coords)[:4]
        best = None
        for a, b in zip(c, c[1:] + c[:1]):
            d = LineString([a, b]).distance(Point(q))
            if best is None or d < best[0]:
                best = (d, a, b)
        _, a, b = best
        if math.hypot(b[0] - a[0], b[1] - a[1]) > maxlen:
            return q
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        # onto the region boundary (the rectangle side of a rounded pad touches it at the side's middle)
        mp = shapely.ops.nearest_points(r, Point(m))[0]
        return (mp.x, mp.y)

    def _legal_region(self, p, side, r):
        """the part of terminal region r where path p's track end keeps its clearance to every other feature (I002
        follow-up: a free pin exit slides along its pad only as far as the neighbours allow); r if none is left"""
        key = (p, side)
        c = self._legal.get(key)
        if c is None:
            P = self.paths[p]
            T = self.T
            cuts = []
            for f in T.features:
                if P.layer not in f.layers or f.shape.distance(r) > 1.0:
                    continue
                if f.kind in ("pad", "fixed") and f.net is not None and f.net == P.net:
                    continue
                D = (T.obs_clr(f.fid, P.net) if f.kind != "keepout" else 0.0) + P.w / 2
                cuts.append(f.core.buffer(f.r + D, quad_segs=QSEG))
            c = r.difference(shapely.unary_union(cuts)) if cuts else r
            if c.is_empty:
                c = r
            self._legal[key] = c
        return c

    def set_soft_margin(self, m):
        """a soft extra clearance m on every pair spacing and every non-own obstacle side (yields where a slot is
        tight, like the lazy margins): covers the chord effect of nested wraps between portals"""
        self.soft_marg = m
        for p, P in enumerate(self.paths):
            E = self.sig.edges[P.layer]
            for k, (e, s0, la) in enumerate(P.cr):
                fa, fb = self.T.features[int(E.fa[e])], self.T.features[int(E.fb[e])]
                own = lambda F: F.kind in ("pad", "fixed") and F.net is not None and F.net == P.net
                self.slo[p][k] = 0.0 if own(fa) else m
                self.shi[p][k] = 0.0 if own(fb) else m

    def init_slots(self):
        """topology-only start: the crossings of each edge spread evenly over the edge in their order"""
        for L, od in self.sig.order.items():
            E = self.sig.edges[L]
            for e, lst in od.items():
                m = len(lst)
                for i, (p, k) in enumerate(lst):
                    self.s[p][k] = E.len[e] * (i + 1) / (m + 1)

    def sweep(self, order):
        mv, bad = 0.0, 0
        for p in order:
            a, b = self.solve_path(p)
            mv = max(mv, a)
            bad += b
        return mv, bad

    def polylines(self):
        if self.poly is not None:
            return self.poly
        return [[q for q, _ in self.apex[p]] for p in range(len(self.paths))]

    # ---- C02 exact bend geometry: nested offset wraps (I003 follow-up)
    def binding(self, p, k, low):
        """what holds crossing k of path p at its low (high) slot end: ('obs', feature or None, obstacle end s) or
        ('nbr', q, kk); None when the crossing is not at that end"""
        P = self.paths[p]
        e = P.cr[k][0]
        E = self.sig.edges[P.layer]
        self.obstacle_interval(E, e, P.net, P.w)
        fl, fh = self._obsf[(E.L, e, P.net, P.w)]
        if low:
            best = (self.lo0[p][k] + self.mlo[p][k] + self.slo[p][k], ("obs", fl, self.lo0[p][k]))
        else:
            best = (-(self.hi0[p][k] - self.mhi[p][k] - self.shi[p][k]), ("obs", fh, self.hi0[p][k]))
        lst = self.sig.order[P.layer][e]
        i = self.pos[(p, k)][2]
        for j in (range(i) if low else range(i + 1, len(lst))):
            q, kk = lst[j]
            if low:
                v = self.s[q][kk] + self.spacing(q, kk, p, k, True)
            else:
                v = -(self.s[q][kk] - self.spacing(p, k, q, kk, True))
            if v > best[0] + 1e-9:
                best = (v, ("nbr", q, kk))
        sv = self.s[p][k] if low else -self.s[p][k]
        if abs(sv - best[0]) > 1e-5 and not (self.wrap_squeezed and sv < best[0]):
            return None                  # not at this end (a squeezed slot sits below both of its bounds)
        return best[1]

    def wrap_root(self, p, k, low):
        """(feature, rho) of the obstacle a bend of path p at crossing k (low / high slot end) nests around: the chain
        of neighbours holding it down to the obstacle; rho = the obstacle's clearance radius for the innermost track +
        the hard pair spacings of the chain (C02: clearance + the widths of everything nested inside), i.e. p's
        offset curve is the core's offset at rho, an exact parallel offset of the inner tracks' curves (wrap_along:
        the slot distance along the edge instead, >= the nesting sum on an oblique edge)"""
        P = self.paths[p]
        q, kk = p, k
        acc = 0.0                       # sum of the hard pair spacings down the chain (exact nesting)
        for _ in range(10000):
            b = self.binding(q, kk, low)
            if b is None:
                return None
            if b[0] == "nbr":
                acc += self.spacing(q, kk, b[1], b[2], False)
                q, kk = b[1], b[2]
                continue
            f = b[1]
            if f is None:
                return None
            F = self.T.features[f]
            Q = self.paths[q]
            clr_q = self.T.obs_clr(f, Q.net) if F.kind != "keepout" else 0.0
            clr_p = self.T.obs_clr(f, P.net) if F.kind != "keepout" else 0.0
            if self.wrap_along:
                rho = F.r + clr_q + Q.w / 2 + abs(self.s[p][k] - b[2])
            else:
                rho = F.r + clr_q + Q.w / 2 + acc
            return f, max(rho, F.r + clr_p + P.w / 2)
        return None

    def _chain_desc(self, p, k, low):
        out, q, kk = [], p, k
        for _ in range(50):
            b = self.binding(q, kk, low)
            if b is None or b[0] == "obs":
                out.append(str(b if b is None else self.T.describe(b[1]) if b[1] is not None else None))
                return out
            q, kk = b[1], b[2]
            out.append("%s(s=%.4f)" % (self.paths[q].net, self.s[q][kk]))
        return out

    def _body(self, f, rho):
        key = (f, round(rho, 7))
        c = self._bodies.get(key)
        if c is None:
            Q = self.wrapq
            # inscribed (vertices on the offset curve), WRAP_TIE inside so exact ties resolve outward: the polygon
            # edges lie at most rho (1 - cos(pi / 4Q)) + WRAP_TIE inside the exact offset (< 0.1 um at Q = 64)
            g = self.T.features[f].core.buffer(rho * self.wrapfac - WRAP_TIE, quad_segs=Q)
            if g.geom_type == "MultiPolygon":
                g = max(g.geoms, key=lambda x: x.area)
            c = [tuple(x) for x in np.asarray(g.exterior.coords)[:-1, :2]]
            self._bodies[key] = c
        return c

    @staticmethod
    def _hull_chain(V, X, Y, left):
        """the taut chain from X to Y around the convex body V (vertex list) with the body on the left (right) of the
        travel: the hull of V + {X, Y} walked counter-clockwise (clockwise); [] = the body does not touch; None = X or
        Y inside the body (undefined)"""
        H = shapely.MultiPoint(list(V) + [X, Y]).convex_hull
        if H.geom_type != "Polygon":
            return None
        H = shapely.geometry.polygon.orient(H, 1.0 if left else -1.0)
        ring = [tuple(c) for c in np.asarray(H.exterior.coords)[:-1, :2]]
        def find(P):
            try:
                return ring.index(tuple(P))
            except ValueError:
                d = [math.hypot(c[0] - P[0], c[1] - P[1]) for c in ring]
                i = int(np.argmin(d))
                return i if d[i] < WRAP_SNAP else None
        ix, iy = find(X), find(Y)
        if ix is None or iy is None or ix == iy:
            return None
        n = len(ring)
        out = []
        i = (ix + 1) % n
        while i != iy:
            out.append(ring[i])
            i = (i + 1) % n
        return out

    def _wrap_nodes(self, p, st):
        """the bends of path p's funnel solution, grouped: consecutive bends on one side around one root obstacle (or
        around no root) are one node {pt, root (f, rho) | None, left, inner_q, inner_f}: inner_q / inner_f = the
        other-net paths / obstacle features between the path and the pivot side on the node's crossed edges (what the
        path nests around)"""
        P = self.paths[p]
        ap = self.apex[p]
        lo, hi, _ = self.bounds(p)
        E = self.sig.edges[P.layer]
        nodes = []
        for pt, k in ap[1:-1]:
            if k < 0 or k >= len(P.cr):
                nodes.append(dict(pt=pt, roots={}, fixed=[], left=None, inner_q=set(), inner_f=set(), bpts=[tuple(pt)]))
                st["bad index"] += 1
                continue
            low = abs(self.s[p][k] - lo[k]) <= abs(self.s[p][k] - hi[k])
            r = self.wrap_root(p, k, low)
            e, s0, la = P.cr[k]
            left = la if low else (not la)
            lst = self.sig.order[P.layer][e]
            i = self.pos[(p, k)][2]
            iq = {q for q, kk in (lst[:i] if low else lst[i + 1:]) if self.paths[q].net != P.net}
            fp = int(E.fa[e]) if low else int(E.fb[e])
            F = self.T.features[fp]
            iff = set() if (F.kind in ("pad", "fixed") and F.net is not None and F.net == P.net) else {fp}
            if r is not None:
                dcore = self.T.features[r[0]].core.distance(Point(pt))
                if r[1] - dcore > 1e-3:
                    st["rho > apex dist + 1um"] += 1
            st["bend wrapped" if r is not None else "bend without root"] += 1
            if nodes and nodes[-1]["left"] == left:
                # same side as the previous bend: one node (the taut path around consecutive same-side convex bodies
                # is the hull chain of their union)
                nd = nodes[-1]
                st["bend merged"] += 1
            else:
                nd = dict(pt=pt, roots={}, fixed=[], left=left, inner_q=set(), inner_f=set(), bpts=[])
                nodes.append(nd)
            nd["bpts"].append(tuple(pt))
            if r is not None:
                nd["roots"][r[0]] = max(nd["roots"].get(r[0], 0.0), r[1])
            else:
                nd["fixed"].append(tuple(pt))      # no root: the funnel's bend point stays a point obstacle
            nd["inner_q"] |= iq
            nd["inner_f"] |= iff
        return nodes

    def _node_body(self, p, nd, X, Y, chain, polys):
        """vertex list of what node nd wraps: the root obstacle offset at rho, and (polys given) the inner features at
        their clearance and the inner paths' current copper at the pair spacing, clipped near the node's cap (the hull
        of X, its chain, Y); all offsets circumscribed (exact or outside)"""
        P = self.paths[p]
        pts = list(nd["fixed"])
        reg = None
        for f, rho in nd["roots"].items():
            B = self._body(f, rho)
            if reg is None:
                reg = shapely.MultiPoint(nd["bpts"] + [X, Y]).convex_hull.buffer(WRAP_CLIP)
            g = shapely.Polygon(B)
            if not reg.contains(g):
                g = g.intersection(reg)          # only the part near the bend (long fixed copper, big pads)
            pts += [tuple(c) for c in shapely.get_coordinates(g)]
        if polys is None or (not nd["inner_q"] and not nd["inner_f"]):
            return pts
        Q = self.wrapq
        cp = [X] + list(chain) + [Y]
        cap = shapely.MultiPoint(cp).convex_hull
        for f in nd["inner_f"]:
            if f in nd["roots"]:
                continue
            F = self.T.features[f]
            rho = F.r + (self.T.obs_clr(f, P.net) if F.kind != "keepout" else 0.0) + P.w / 2
            g = shapely.Polygon(self._body(f, rho)).intersection(cap.buffer(rho + 0.2))
            pts += [tuple(c) for c in shapely.get_coordinates(g)]
        for q in nd["inner_q"]:
            pq = polys[q]
            if len(pq) < 2:
                continue
            Qp = self.paths[q]
            D = P.w / 2 + Qp.w / 2 + self.R.pair(P.net, Qp.net)
            g = LineString(pq).intersection(cap.buffer(D + 0.2))
            if g.is_empty:
                continue
            g = g.buffer(D * self.wrapfac - WRAP_TIE, quad_segs=Q)
            pts += [tuple(c) for c in shapely.get_coordinates(g)]
        return pts

    def _wrap_path(self, p, S, Z, nodes, polys, st, iters=60):
        m = len(nodes)
        chains = [list(nd["chain"]) for nd in nodes]
        for it in range(iters):
            changed = False
            for j in range(m):
                nd = nodes[j]
                if nd["left"] is None:
                    continue
                X = next((chains[i][-1] for i in range(j - 1, -1, -1) if chains[i]), S)
                Y = next((chains[i][0] for i in range(j + 1, m) if chains[i]), Z)
                V = self._node_body(p, nd, X, Y, chains[j], polys)
                if not V:
                    continue
                c = self._hull_chain(V, X, Y, nd["left"])
                if c is None:
                    nd["undef"] = True
                    if getattr(self, "wrapdbg", False) and it == 0 and polys is None:
                        H = shapely.MultiPoint(V).convex_hull
                        P = self.paths[p]
                        print("UNDEF %s %s node %d/%d X%s %s in %.4f  Y%s %s in %.4f roots %s fixed %d" % (
                            P.net, P.layer, j, m, "(S)" if X == S else "", tuple(round(v, 3) for v in X),
                            -H.exterior.distance(Point(X)) if H.contains(Point(X)) else H.distance(Point(X)),
                            "(Z)" if Y == Z else "", tuple(round(v, 3) for v in Y),
                            -H.exterior.distance(Point(Y)) if H.contains(Point(Y)) else H.distance(Point(Y)),
                            [(self.T.describe(f), round(r, 4)) for f, r in nd["roots"].items()], len(nd["fixed"])))
                    continue
                nd["undef"] = False
                if c != chains[j]:
                    chains[j] = c
                    changed = True
            if not changed:
                break
        for nd, c in zip(nodes, chains):
            nd["chain"] = c
        pl = [S]
        for c in chains:
            for q in c:
                if q != pl[-1]:
                    pl.append(q)
        if Z != pl[-1] or len(pl) == 1:
            pl.append(Z)
        return pl

    def wrap_polylines(self, passes=None):
        """C02's exact bend geometry on the funnel solution: every bend becomes the taut chain around what it nests
        around (Gauss-Seidel over the bends of a path until the tangent points stop moving).  Pass 0: the bend's root
        obstacle (wrap_root) offset at rho, an exact parallel offset of the inner tracks' curves (circumscribed
        polygons, quad segments self.wrapq).  Passes 1..: also the inner features and the inner paths' current copper
        at the pair spacing (a track that leaves the bundle or a pad next to the root).  Returns (polylines, stats)."""
        if not hasattr(self, "_bodies"):
            self._bodies = {}
        passes = self.wrap_passes if passes is None else passes
        st = collections.Counter()
        polys = []
        work = []
        for p, P in enumerate(self.paths):
            ap = self.apex[p]
            if len(ap) <= 2 or not P.cr:
                polys.append([q for q, _ in ap])
                work.append(None)
                continue
            nodes = self._wrap_nodes(p, st)
            for nd in nodes:
                nd["chain"] = [nd["pt"]]
            S, Z = ap[0][0], ap[-1][0]
            polys.append(self._wrap_path(p, S, Z, nodes, None, st))
            work.append((S, Z, nodes))
        for ps in range(passes):
            for p in range(len(self.paths)):
                if work[p] is None:
                    continue
                S, Z, nodes = work[p]
                polys[p] = self._wrap_path(p, S, Z, nodes, polys, st, iters=20)
        self._wrapwork = work
        self.wrapinfo = []
        for p in range(len(self.paths)):
            info = {}
            if work[p] is not None:
                for nd in work[p][2]:
                    kind = "kept" if nd["left"] is None else "undef" if nd.get("undef") else "wrap"
                    st["node " + kind] += 1
                    for q in nd["chain"]:
                        info[q] = kind
            self.wrapinfo.append(info)
        return polys, st

    # ---- exact check of the current polylines (what portals cannot see) and lazy margins
    def check(self, polys=None):
        """[(pid, x, y, deficit, side point (x, y), other pid or None)] of the realised paths vs features / each other"""
        T = self.T
        out = []
        polys = self.polylines() if polys is None else polys
        for L in T.layers:
            segs = []           # (pid, i, LineString)
            for p, P in enumerate(self.paths):
                if P.layer != L:
                    continue
                pl = polys[p]
                for i in range(len(pl) - 1):
                    if pl[i] != pl[i + 1]:
                        segs.append((p, i, LineString([pl[i], pl[i + 1]])))
                    else:
                        segs.append((p, i, Point(pl[i])))
            if not segs:
                continue
            feats = [f for f in T.features if L in f.layers]
            ftree = shapely.STRtree([f.shape for f in feats])
            G = [s[2] for s in segs]
            si, fi = ftree.query(G, predicate="dwithin", distance=0.8)
            for a, b in zip(si, fi):
                p, i, ln = segs[a]
                P = self.paths[p]
                F = feats[b]
                if F.kind in ("pad", "fixed") and F.net is not None and F.net == P.net:
                    continue
                D = (T.obs_clr(F.fid, P.net) if F.kind != "keepout" else 0.0) + P.w / 2
                d = ln.distance(F.core) - F.r
                if d < D - 2e-4:
                    pa, pb = shapely.ops.nearest_points(ln, F.core)
                    out.append((p, pa.x, pa.y, D - d, (pb.x, pb.y), None))
            stree = shapely.STRtree(G)
            ii, jj = stree.query(G, predicate="dwithin", distance=1.0)
            for a, b in zip(ii, jj):
                if a >= b:
                    continue
                p, i, la = segs[a]
                q, j, lb = segs[b]
                P, Q = self.paths[p], self.paths[q]
                if P.net == Q.net:
                    continue
                D = P.w / 2 + Q.w / 2 + self.R.pair(P.net, Q.net)
                d = la.distance(lb)
                if d < D - 2e-4:
                    pa, pb = shapely.ops.nearest_points(la, lb)
                    out.append((p, pa.x, pa.y, D - d, (pb.x, pb.y), q))
                    out.append((q, pb.x, pb.y, D - d, (pa.x, pa.y), p))
        return out

    def _bracket(self, p, x, y):
        """the crossings of path p just before and after the point (x, y) on its polyline"""
        P = self.paths[p]
        pl = [q for q, _ in self.apex[p]]
        ln = LineString(pl)
        t = ln.project(Point(x, y))
        E = self.sig.edges[P.layer]
        best_lo, best_hi = None, None
        for k, (e, s0, la) in enumerate(P.cr):
            c = E.A[e] + self.s[p][k] * E.u[e]
            tk = ln.project(Point(c))
            if tk <= t and (best_lo is None or tk > best_lo[0]):
                best_lo = (tk, k)
            if tk >= t and (best_hi is None or tk < best_hi[0]):
                best_hi = (tk, k)
        ks = []
        for b in (best_lo, best_hi):
            if b is not None and b[1] not in ks:
                ks.append(b[1])
        return ks, ln, t

    def select_wraps(self, log=None, radius=0.3, maxit=400):
        """exact bend geometry where it helps: start from the funnel polylines (self.apex, after the lazy margins), compute
        every bend's nested-offset wrap (wrap_polylines), then greedily switch single bends (nodes) of the paths in the
        remaining hits to their wrapped chain, a switch kept only when the exact check's (total deficit, hits) drops.
        Sets self.poly; returns (hits before, hits after, switches)."""
        log = log or (lambda s: None)
        self.poly = None
        base = [[q for q, _ in self.apex[p]] for p in range(len(self.paths))]
        self.wrap_polylines()
        work = self._wrapwork
        mask = [None if w is None else [False] * len(w[2]) for w in work]

        def build(p):
            if work[p] is None:
                return base[p]
            S, Z, nodes = work[p]
            pl = [S]
            for nd, m in zip(nodes, mask[p]):
                for q in (nd["chain"] if m else nd["bpts"]):
                    if q != pl[-1]:
                        pl.append(q)
            if Z != pl[-1] or len(pl) == 1:
                pl.append(Z)
            return pl
        polys = [build(p) for p in range(len(self.paths))]
        score = lambda v: (round(sum(max(x[3] - 2e-4, 0.0) for x in v), 7), len(v))
        viol = self.check(polys)
        best = score(viol)
        n0 = len(viol)
        log("select wraps: start %d hits, deficit %.4f" % (best[1], best[0]))
        switched = 0
        tried = set()
        for it in range(maxit):
            cand = []
            for p, x, y, defi, (ox, oy), q in viol:
                for pid, px, py in ((p, x, y), (q, ox, oy)):
                    if pid is None or work[pid] is None:
                        continue
                    for j, nd in enumerate(work[pid][2]):
                        if nd["left"] is None:
                            continue
                        pts = nd["chain"] + nd["bpts"]
                        if min(math.hypot(a - px, b - py) for a, b in pts) < radius:
                            cand.append(((pid, j),))
                            if nd["roots"]:
                                # the bundle: every node of the layer around one of the same roots near the hit,
                                # switched together (nested wraps only fit as a set)
                                grp = [(pid, j)]
                                L = self.paths[pid].layer
                                for r2, w2 in enumerate(work):
                                    if w2 is None or r2 == pid or self.paths[r2].layer != L:
                                        continue
                                    for j2, nd2 in enumerate(w2[2]):
                                        if nd2["left"] is None or not (set(nd2["roots"]) & set(nd["roots"])):
                                            continue
                                        pts2 = nd2["chain"] + nd2["bpts"]
                                        if min(math.hypot(a - px, b - py) for a, b in pts2) < 3 * radius:
                                            grp.append((r2, j2))
                                if len(grp) > 1:
                                    cand.append(tuple(grp))
            cand = [c for c in dict.fromkeys(cand) if c not in tried]
            if not cand:
                break
            improved = False
            for c in cand:
                tried.add(c)
                old = {}
                for pid, j in c:
                    mask[pid][j] = not mask[pid][j]
                    old.setdefault(pid, polys[pid])
                for pid in old:
                    polys[pid] = build(pid)
                v2 = self.check(polys)
                sc = score(v2)
                if sc < best:
                    best, viol = sc, v2
                    switched += 1
                    improved = True
                    tried = set()
                    break
                for pid, j in c:
                    mask[pid][j] = not mask[pid][j]
                for pid, pl in old.items():
                    polys[pid] = pl
            if not improved:
                break
        log("select wraps: %d switches, %d hits, deficit %.4f" % (switched, best[1], best[0]))
        self.poly = polys
        return n0, best[1], switched

    def nest_margins(self):
        """C02 nesting on the slots (bundle-aware spacing at bends): every bend at a slot end whose chain of neighbours
        reaches an obstacle (wrap_root) must lie on the obstacle's offset at the nesting radius rho (clearance + the
        pair spacings of everything nested inside), not just rho along the edge; where the edge is oblique to the core the
        slot end is moved out to that offset (a margin on the bend's portal).  Returns the number of margins raised."""
        n = 0
        for p, P in enumerate(self.paths):
            ap = self.apex[p]
            if len(ap) <= 2 or not P.cr:
                continue
            lo, hi, _ = self.bounds(p)
            E = self.sig.edges[P.layer]
            for pt, k in ap[1:-1]:
                if k < 0 or k >= len(P.cr):
                    continue
                low = abs(self.s[p][k] - lo[k]) <= abs(self.s[p][k] - hi[k])
                r = self.wrap_root(p, k, low)
                if r is None:
                    continue
                f, rho = r
                F = self.T.features[f]
                e = P.cr[k][0]
                a, b = E.A[e], E.B[e]
                seg = LineString([tuple(a), tuple(b)])
                it = F.core.buffer(rho, quad_segs=QSEG).intersection(seg)
                if it.is_empty:
                    continue
                ts = [seg.project(Point(xy)) for xy in shapely.get_coordinates(it)]
                if low:
                    t = max(ts)
                    if t - self.s[p][k] > 1e-5 and t < E.len[e] - 1e-9:
                        self.mlo[p][k] = max(self.mlo[p][k], t - self.lo0[p][k])
                        n += 1
                else:
                    t = min(ts)
                    if self.s[p][k] - t > 1e-5 and t > 1e-9:
                        self.mhi[p][k] = max(self.mhi[p][k], self.hi0[p][k] - t)
                        n += 1
        return n

    def bump(self, viol, gain=1.0):
        """turn each violation into margins on the portals around it (side = the other copper's side of the path).
        Within one call each portal margin / pair spacing grows by the largest of its requests, not their sum (a long
        parallel run gives many segment-pair hits on the same portals)."""
        n = 0
        req_pair = collections.defaultdict(float)
        req_m = collections.defaultdict(float)
        for p, x, y, defi, (ox, oy), q in viol:
            P = self.paths[p]
            if not P.cr:
                continue
            ks, ln, t = self._bracket(p, x, y)
            # travel direction at the point
            t0, t1 = max(t - 0.01, 0.0), min(t + 0.01, ln.length)
            A, B = ln.interpolate(t0), ln.interpolate(t1)
            dx, dy = B.x - A.x, B.y - A.y
            left = _cross(dx, dy, ox - x, oy - y) > 0
            amt0 = gain * defi + 0.0005
            E = self.sig.edges[P.layer]
            od = self.sig.order[P.layer]
            for k in ks:
                e, s0, la = P.cr[k]
                amt = amt0 / max(self.sin[p][k], 0.3)     # along the edge
                toward_a = (left == la)          # the other copper lies on the edge's a side of the path
                if q is not None:
                    lst = od[e]
                    i = self.pos[(p, k)][2]
                    rng = range(i - 1, -1, -1) if toward_a else range(i + 1, len(lst))
                    hit = None
                    for j in rng:
                        r, kk = lst[j]
                        if self.paths[r].net == P.net:
                            continue
                        hit = (r, kk)
                        break
                    if hit is not None and hit[0] == q:
                        key = (min((p, k), hit), max((p, k), hit))
                        req_pair[key] = max(req_pair[key], amt)
                        n += 1
                        continue
                key = (p, k, toward_a)
                req_m[key] = max(req_m[key], amt)
                n += 1
        for key, v in req_pair.items():
            self.pairm[key] += v
        for (p, k, ta), v in req_m.items():
            if ta:
                self.mlo[p][k] += v
            else:
                self.mhi[p][k] += v
        return n


def realise(T, sig, sweeps=400, tol=1e-4, rounds=12, log=None, init=True, sinmin=SINMIN, marg=MARG, stall=3,
            freeze_sin=False, gain=1.0, soft_marg=0.0, wrap=0, wrap_passes=0, wrap_mode="all", wrap_squeezed=False, nest=False,
            exit_legal=False, exit_snap=False, freeze_free=False, rung_legal=False):
    """realise every path of the signature at once (module doc).  wrap > 0: every round's funnel solution is turned
    into exact nested-offset bends (Realiser.wrap_polylines, quad segments `wrap`) before the exact check, so the lazy
    margins only see what the bend geometry leaves.  Returns (Realiser, info)."""
    log = log or (lambda s: None)
    R = Realiser(T, sig, log=log, sinmin=sinmin, marg=marg)
    R.wrapq = int(wrap)
    R.wrap_passes = int(wrap_passes)
    R.wrap_squeezed = bool(wrap_squeezed)
    R.exit_legal = bool(exit_legal)
    R.rung_legal = bool(rung_legal)
    if soft_marg:
        R.set_soft_margin(soft_marg)
    if init:
        R.init_slots()
    order = list(range(len(sig.paths)))
    hist = []
    best = None
    frozen = False
    for rnd in range(rounds + 1):
        it = 0
        for it in range(sweeps):
            o = order if it % 2 == 0 else order[::-1]
            mv, bad = R.sweep(o)
            conv = mv < tol and it > 2
            if freeze_free and rnd == 0 and not frozen and (it == FREEZE_ENDS or conv):
                frozen = True
                # free pin exits (no x0 / x1: the end slides to the pad point nearest the next bend) can flip between
                # two pad faces and keep the sweeps from converging: fix them where they are now
                nf = 0
                for p, P in enumerate(R.paths):
                    if not P.cr or (P.r0 is None or P.x0 is not None) and (P.r1 is None or P.x1 is not None):
                        continue
                    e0, e1 = R.ends(p, sig.edges[P.layer])
                    if P.r0 is not None and P.x0 is None:
                        P.x0 = R.snap_exit(P.r0, tuple(e0)) if exit_snap else tuple(e0)
                        nf += 1
                    if P.r1 is not None and P.x1 is None:
                        P.x1 = R.snap_exit(P.r1, tuple(e1)) if exit_snap else tuple(e1)
                        nf += 1
                if nf:
                    log("  sweep %d: %d free path ends fixed" % (it, nf))
                    conv = False
            if it % 25 == 0:
                log("  sweep %d: max move %.5f, squeezed portals %d" % (it, mv, bad))
            if conv:
                break
        R.poly = None
        if R.wrapq and wrap_mode == "all":
            R.poly, wst = R.wrap_polylines()
            log("  wrap: %s" % dict(wst))
        viol = R.check()
        hist.append(dict(round=rnd, sweeps=it + 1, move=round(mv, 6), squeezed=bad, viol=len(viol)))
        log("rubber round %d: %d sweeps, last move %.5f, squeezed portals %d, internal violations %d"
            % (rnd, it + 1, mv, bad, len(viol)))
        if best is None or len(viol) < best[0]:
            best = (len(viol), rnd, [list(a) for a in R.apex], [x.copy() for x in R.s], R.poly,
                    [x.copy() for x in R.mlo], [x.copy() for x in R.mhi], dict(R.pairm))
        if not viol or rnd == rounds or rnd - best[1] >= stall:
            break
        R.bump(viol, gain=gain)
        if nest:
            log("  nest margins: %d" % R.nest_margins())
        if freeze_sin:
            R.sinf = [x.copy() for x in R.sin]
    if best is not None and best[1] != hist[-1]["round"]:
        R.apex, R.s, R.poly = best[2], best[3], best[4]
        R.mlo, R.mhi = best[5], best[6]
        R.pairm = collections.defaultdict(float, best[7])
        log("rubber: keep round %d (%d internal violations)" % (best[1], best[0]))
    hist.append(dict(kept=best[1] if best else None))
    if R.wrapq and wrap_mode == "select":
        hist.append(dict(select=R.select_wraps(log=log)))
    return R, dict(history=hist)


def _polish_apply(polys, hits, scale=1.0):
    """polylines with each hit's closest point moved away from the other copper by its deficit x scale (half each for
    two tracks): the vertex there, or a new vertex on the segment (terminals never move)"""
    moves = {}
    new = [list(pl) for pl in polys]
    ins = collections.defaultdict(list)
    for p, x, y, defi, (ox, oy), q in hits:
        pl = new[p]
        dx, dy = x - ox, y - oy
        d = math.hypot(dx, dy)
        if d < 1e-9 or len(pl) < 2:
            continue
        amt = (defi / 2 if q is not None else defi) * scale + 0.0005
        ux, uy = dx / d * amt, dy / d * amt
        best_i, best_d = None, 1e9
        for i, v in enumerate(pl):
            dv = math.hypot(v[0] - x, v[1] - y)
            if dv < best_d:
                best_i, best_d = i, dv
        if best_d < 0.005:
            if 0 < best_i < len(pl) - 1:
                key = (p, best_i)
                if key not in moves or amt > math.hypot(*moves[key]):
                    moves[key] = (ux, uy)
            continue
        ln = LineString(pl)
        t = ln.project(Point(x, y))
        ins[p].append((t, (x + ux, y + uy)))
    for (p, i), (ux, uy) in moves.items():
        v = new[p][i]
        new[p][i] = (v[0] + ux, v[1] + uy)
    for p, lst in ins.items():
        pl = new[p]
        cum = [0.0]
        for a, b in zip(pl[:-1], pl[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        add = collections.defaultdict(list)
        for t, pt in lst:
            j = max(1, min(len(pl) - 1, int(np.searchsorted(cum, t, side="right"))))
            add[j].append((t, pt))
        out = []
        for j, v in enumerate(pl):
            for t, pt in sorted(add.get(j, [])):
                out.append(pt)
            out.append(v)
        new[p] = out
    return new


def polish(R, rounds=12, log=None, damp=False, greedy=0):
    """final exact polish of the realised polylines (after realise): every remaining hit of the internal check moves
    the path's closest point away from the other copper by its deficit (half each for two tracks), inserting a vertex
    there (terminals never move); a batch of moves is kept only when the hits' total deficit drops.  damp: a batch that
    does not improve is retried at half the move (down to 1/8) before polishing stops.  greedy > 0: then up to that many
    single-spot moves (one hit pair at a time, worst first, full or half deficit), each kept only when the total
    deficit drops (I002 follow-up: a batch move of a long segment makes new hits elsewhere).  Sets R.poly."""
    log = log or (lambda s: None)
    polys = [list(pl) for pl in R.polylines()]
    viol = R.check(polys)
    score = lambda v: (round(sum(x[3] for x in v), 7), len(v))
    best = score(viol)
    log("polish start: %d hits, total deficit %.4f" % (best[1], best[0]))
    scale = 1.0
    for it in range(rounds):
        if not viol:
            break
        new = _polish_apply(polys, viol, scale)
        v2 = R.check(new)
        sc = score(v2)
        log("polish %d: %d hits, total deficit %.4f" % (it, sc[1], sc[0]))
        if sc < best:
            best, polys, viol = sc, new, v2
            scale = 1.0
        elif damp and scale > 0.2:
            scale *= 0.5
        else:
            break
    acc = 0
    tried = set()
    while greedy and acc < greedy and viol:
        done = False
        for h in sorted(viol, key=lambda x: -x[3]):
            # the spot: this hit and its mirror (the other track's entry), or the same path's hits next to it
            pair = [x for x in viol if {x[0], x[5]} == {h[0], h[5]} and math.hypot(x[1] - h[1], x[2] - h[2]) < 0.6]
            key = (h[0], h[5], round(h[1], 3), round(h[2], 3))
            if key in tried:
                continue
            tried.add(key)
            for sc_ in (1.0, 0.5, 1.5, 2.5):
                new = _polish_apply(polys, pair or [h], sc_)
                v2 = R.check(new)
                sc = score(v2)
                if sc < best:
                    best, polys, viol = sc, new, v2
                    acc += 1
                    done = True
                    tried = set()
                    break
            if done:
                break
        if not done:
            break
    if greedy:
        log("polish greedy: %d moves, %d hits, total deficit %.4f" % (acc, best[1], best[0]))
    R.poly = polys
    return best


def simplify(pl, tol=1e-4):
    """drop polyline vertices within tol (mm) of the chord of their neighbours (a run pinned to one slot end on a fan
    of portals is one straight segment, not one per portal)"""
    if len(pl) <= 2:
        return list(pl)
    out = [pl[0]]
    for i in range(1, len(pl) - 1):
        a, b, c = out[-1], pl[i], pl[i + 1]
        dx, dy = c[0] - a[0], c[1] - a[1]
        L = math.hypot(dx, dy)
        if L < 1e-9:
            dev = math.hypot(b[0] - a[0], b[1] - a[1])
        else:
            t = ((b[0] - a[0]) * dx + (b[1] - a[1]) * dy) / (L * L)
            dev = abs(_cross(dx, dy, b[0] - a[0], b[1] - a[1])) / L if 0.0 <= t <= 1.0 else tol + 1
        if dev > tol:
            out.append(b)
    out.append(pl[-1])
    return out


def to_route(R, vias, keep_segments=(), tol=1e-4):
    """route.json-like output: the realised paths as segments (simplified, see simplify), the vias unchanged (plus
    keep_segments as given)"""
    segs = list(keep_segments)
    for p, P in enumerate(R.paths):
        pl = simplify(R.poly[p] if getattr(R, "poly", None) is not None else [q for q, _ in R.apex[p]], tol)
        for a, b in zip(pl[:-1], pl[1:]):
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-6:
                continue
            segs.append(dict(net=P.net, layer=P.layer, w=P.w, a=[round(a[0], 6), round(a[1], 6)],
                             b=[round(b[0], 6), round(b[1], 6)]))
    return dict(segments=segs, vias=list(vias))
