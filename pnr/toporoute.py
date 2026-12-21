"""toporoute.py - I002: topological PathFinder on the triangulation of pnr/topo.py (ideas100 C01 + A01 + G03 steps 1-3).

Standalone: nothing in the flow imports it.  It routes 2-terminal *paths* (net, layer, width, source feature, target
feature) at the topological level and hands a crossing-free, capacity-checked signature to pnr/rubber.py (I003) for
the geometry.

Graph (per layer, on topo.Topo's triangulation of the free space)
-----------------------------------------------------------------
* junction: a kept triangle whose 3 vertices lie on 3 different features;
* link: a corridor between two features A, B: the chain of 2-feature triangles between two junctions (or a single
  triangle edge shared by two junctions).  Every fine triangle edge of a link belongs to the same gap (A, B).  A link
  is the routing resource: its exact capacity is topo's cut length d0 for (A, B) (the shortest segment between the two
  exact shapes; the narrowest fine edge of the corridor when the gap has several corridors), and the demand of the
  nets through it is topo.Topo.required (true-rule clearances, own-net passes overlap their pad by w / 2);
* terminals: a path starts / ends at its feature (pad, via, junction node): at a junction vertex on that feature, or
  inside a link corridor that has the feature as one side.

Crossing-free by construction (a sketch)
----------------------------------------
Every link keeps the order of the paths in it (A side to B side): terminators on A at each end, through paths, then
terminators on B.  Every junction keeps the chords of the paths through it (entry -> exit on its boundary cycle).  A
path is routed in the *slot graph* of all the others: state = (junction, entry edge, slot between the existing
crossings); inside a junction it may only move to an exit slot in the same face of the chord arrangement; through a link
its slot index is kept.  So a routed path never crosses another one, and the whole routing is always a planar sketch
per layer: 0 crossings at every step, the order on every edge is defined.

Negotiation (PathFinder over links)
-----------------------------------
Each round every path is ripped up and re-routed (A*, cost = centreline length + unit * (history + present * excess
tracks) on the links it enters; a link the net alone cannot pass is closed), present factor grows each round, history
grows on over-capacity links.  Stops when no link is over capacity.

API
---
    G = toporoute.TopoRouter(T, paths, log=log)        # paths: rubber.Path-like (net, layer, w, pid) + terminal fids
    G.negotiate(rounds=40)                              # -> stats; G.over() the over-capacity links
    sig = G.signature()                                 # rubber.Sig (crossings, orders, pin exits) for rubber.realise
    G.check_planar()                                    # independent chord-crossing check of the sketch
"""
import collections
import heapq
import math

import numpy as np
import shapely
from shapely.geometry import Point

import topo
import rubber

EPS = 1e-3
INF = float("inf")


class Link:
    __slots__ = ("lid", "L", "gap", "fa", "fb", "edges", "tris", "ends", "length", "d0", "through", "tA", "tB",
                 "rungs")

    def __init__(self, lid, L, gap, fa, fb, edges, tris, ends, length):
        self.lid, self.L, self.gap, self.fa, self.fb = lid, L, gap, fa, fb
        self.edges, self.tris, self.ends, self.length = edges, tris, ends, length
        self.d0 = None
        self.through = []
        self.tA = [[], []]
        self.tB = [[], []]
        self.rungs = []                # paths straight across the corridor from fa to fb (no crossings; close it)

    def present(self, end):
        return self.tA[end] + self.through + self.tB[end]

    def edge_list(self, i, depth=None):
        """the ordered keys on the link's i-th fine edge (terminators cross only the end edge of their end, or, with
        depth {key: d}, the d + 1 edges nearest their end: a pin exit deeper in the corridor, see TopoRouter.exit_depth)"""
        last = len(self.edges) - 1
        dp = depth or {}
        out = []
        out += [k for k in self.tA[0] if dp.get(k, 0) >= i]
        out += [k for k in self.tA[1] if dp.get(k, 0) >= last - i]
        out += self.through
        out += [k for k in self.tB[0] if dp.get(k, 0) >= i]
        out += [k for k in self.tB[1] if dp.get(k, 0) >= last - i]
        return out


class _CutLike:
    __slots__ = ("fa", "fb")

    def __init__(self, fa, fb):
        self.fa, self.fb = fa, fb


class LayerGraph:
    def __init__(self, T, L, E):
        self.T, self.L, self.E = T, L, E
        lay = T.layer[L]
        self.P, self.lab, self.tri, self.nbr, self.eg = lay.pts, lay.pfeat, lay.tri, lay.nbr, lay.edge_gap
        P, lab, tri, nbr, eg = self.P, self.lab, self.tri, self.nbr, self.eg
        key2e = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(E.va, E.vb))}
        m = len(tri)
        fe = -np.ones((m, 3), np.int64)
        for k in range(3):
            a, b = tri[:, (k + 1) % 3], tri[:, (k + 2) % 3]
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            for t in np.nonzero(eg[:, k] >= 0)[0]:
                fe[t, k] = key2e[(int(lo[t]), int(hi[t]))]
        self.fe = fe
        tl = lab[tri]
        nf = 1 + (tl[:, 0] != tl[:, 1]) + ((tl[:, 2] != tl[:, 0]) & (tl[:, 2] != tl[:, 1]))
        self.junc = nf == 3
        self.cent = P[tri].mean(axis=1)
        self.emid = (E.A + E.B) / 2
        self.links = []
        self.end_link = {}             # (J, k) -> (lid, end)
        self.edge_link = {}            # fine edge -> (lid, index in link.edges)
        for J in np.nonzero(self.junc)[0]:
            J = int(J)
            for k in range(3):
                if fe[J, k] < 0 or nbr[J, k] < 0 or (J, k) in self.end_link:
                    continue
                self._walk(J, k)
        # capacities
        bygap = collections.defaultdict(list)
        for ln in self.links:
            bygap[ln.gap].append(ln)
        for g, lns in bygap.items():
            cid = lay.gap_cut.get(g)
            cut = T.cut_list[cid] if cid is not None else None
            for ln in lns:
                dmin = float(min(E.len[e] for e in ln.edges))
                if cut is not None and len(lns) == 1:
                    ln.d0 = min(cut.d0, dmin) if cut.approx else cut.d0
                else:
                    ln.d0 = dmin
                    if cut is not None and not cut.approx:
                        tm = T.locate(L, *cut.mid)
                        if tm in set(ln.tris) or any(tm == x[0] for x in ln.ends if x is not None):
                            ln.d0 = min(dmin, cut.d0)
        # terminal access per feature
        self.vert_junc = collections.defaultdict(list)       # fid -> [(J, j)]
        for J in np.nonzero(self.junc)[0]:
            for j in range(3):
                self.vert_junc[int(lab[tri[J, j]])].append((int(J), j))
        self.side_links = collections.defaultdict(list)      # fid -> [(lid, side 0=A / 1=B)]
        for ln in self.links:
            if ln.tris:
                self.side_links[ln.fa].append((ln.lid, 0))
                self.side_links[ln.fb].append((ln.lid, 1))
        self.chords = collections.defaultdict(list)          # J -> [(key, ref_in, ref_out)]
        # A side of each link end edge sits at local vertex k+1 of the junction?
        self.aside = {}
        for (J, k), (lid, end) in self.end_link.items():
            self.aside[(J, k)] = int(lab[tri[J, (k + 1) % 3]]) == self.links[lid].fa

    def _walk(self, J, k):
        fe, nbr, eg = self.fe, self.nbr, self.eg
        edges = [int(fe[J, k])]
        tris = []
        t = int(nbr[J, k])
        end2 = None
        seen = set()
        while True:
            if self.junc[t]:
                for kk in range(3):
                    if fe[t, kk] == edges[-1]:
                        end2 = (t, kk)
                        break
                break
            if t in seen:
                break
            seen.add(t)
            tris.append(t)
            nxt = None
            for kk in range(3):
                if fe[t, kk] >= 0 and fe[t, kk] != edges[-1]:
                    nxt = kk
            if nxt is None or nbr[t, nxt] < 0:
                break
            edges.append(int(fe[t, nxt]))
            t = int(nbr[t, nxt])
        lay = self.T.layer[self.L]
        g = int(eg[J, k])
        fa, fb = lay.gaps[g]
        mids = self.emid[edges]
        length = float(np.hypot(*np.diff(mids, axis=0).T).sum()) if len(edges) > 1 else 0.0
        ln = Link(len(self.links), self.L, g, int(fa), int(fb), edges, tris, [(J, k), end2], length)
        self.links.append(ln)
        self.end_link[(J, k)] = (ln.lid, 0)
        if end2 is not None:
            self.end_link[end2] = (ln.lid, 1)
        for i, e in enumerate(edges):
            self.edge_link[e] = (ln.lid, i)

    # ---- boundary positions in a junction (cycle [0, 3): vertex j at j, edge k between k+1 and k+2)
    def epos(self, J, k, c, m, slot=False):
        t = (c + 0.5) / (m + 1) if slot else (c + 1.0) / (m + 1)
        base = (k + 1) % 3
        return base + (t if self.aside[(J, k)] else 1.0 - t)

    def link_at(self, J, k):
        return self.end_link.get((J, k))


def _same(ch, u, v):
    for x, y, _ in ch:
        if (x < u < y) != (x < v < y):
            return False
    return True


def _sep(ch, u, v):
    """keys of the chords separating boundary positions u and v"""
    return [k for x, y, k in ch if (x < u < y) != (x < v < y)]


class TopoRouter:
    """topological PathFinder.  paths: objects with pid, net, layer, w; terms: {pid: (source fid, target fid)}."""

    def __init__(self, T, paths, terms, log=None, unit=1.0, tol=topo.TOL):
        self.T, self.paths = T, paths
        # pid -> (source fids, target fids): a path may start at any feature of its source set (a pad, or every piece of
        # an already connected copper island) and end at any feature of its target set
        self.term = {pid: tuple(None if v is None else frozenset([v]) if isinstance(v, (int, np.integer))
                                else frozenset(v) for v in tv) for pid, tv in terms.items()}
        self.log = log or (lambda s: None)
        self.unit, self.tol = unit, tol
        self.edges = {L: rubber.Edges(T, L) for L in T.layers}
        self.G = {L: LayerGraph(T, L, self.edges[L]) for L in T.layers}
        for L, G in self.G.items():
            self.log("toporoute %s: %d junctions, %d links (%d with corridor triangles)"
                     % (L, int(G.junc.sum()), len(G.links), sum(1 for l in G.links if l.tris)))
        self.hist = {}                      # (L, lid) -> history
        self.pres = 0.5
        self.route = {}                     # pid -> steps
        self.items = {}                     # pid -> [(kind, L, ...)] for rip-up
        self.keys = {}                      # pid -> key of each step (None: no link)
        self.netw = {}                      # key -> (net, w)
        self._req_cache = {}
        self._hcache = {}
        self.xpen = 5.0                     # mm per crossed path in the blocked-path search
        self.stall = 8                      # negotiation stops after this many rounds without a new best
        self.slack = 0.0                    # extra length demanded of every link with >= 2 nets (mm)
        self.cross_neg = True               # also try crossing routes when cheaper (rounds > 0)
        self.npripped = {}
        # realiser-aware terminal access (I002 follow-up): the realiser ends a path exactly at its pin-exit vertex (the
        # own-terminal vertex of the first / last crossed fan edge, or the junction vertex of a vertex goal).  A vertex
        # deep in a fine-pitch pad gap leaves the track end short of the neighbour pad's clearance, which the link
        # capacities (pin exits not counted) do not see.  An exit whose track end is short by more than exit_tol costs
        # exit_pen mm + exit_fac x the shortfall in mm (exit_pen INF: closed).
        self.exit_pen = 0.0
        self.exit_fac = 0.0
        self.exit_tol = 1e-3
        self.exit_target = 0.0              # wanted slack of a pin exit's track end (mm; deep_exits picks for it)
        self.exit_lam = 0.0                 # > 0: deep_exits picks the vertex of max slack - exit_lam x distance
        self.exit_soft = 0.0                # cost (mm) of an exit with no slack, falling to 0 at exit_target
        self._exit_cache = {}
        self._depth_cache = {}
        self.rungs = False                  # allow rungs (paths straight across one corridor, see search)
        self.rung_cost = 0.0
        self.rung_max = 0.5                 # only across a corridor this narrow (mm): a short pin-to-pad / via hop
        self.free_exits = False             # export no pin-exit vertices: rubber ends the path at its pad / via point
                                            # nearest the next bend (Realiser.ends)
        self.deep_exits = False             # export pin exits at the first clear vertex inside the corridor
        self._ftree = {}
        # spread (I002 follow-up option b): a link loaded with less than spread_t mm of slack (two or more nets) costs
        # spread_w x (1 - slack / spread_t) mm, so tight links are used only when no slacker alternative is cheaper
        self.spread_t = 0.0
        self.spread_w = 0.0

    # ------------------------------------------------------------------ capacity
    def link_nets(self, G, ln):
        """{net: width} of the through paths of the link.  Terminators (a path that starts / ends on one of the link's
        two features, i.e. a pin exit from its own pad into the corridor) are not a pass between the features
        (topo.Topo.topo_demand, validated on human copper in I001); an own-net path that runs *through* the corridor
        is (topo.required: no clearance to its own side, w / 2 of it beyond the pad)."""
        nets = {}
        for key in ln.through:
            n, w = self.netw[key]
            nets[n] = max(w, nets.get(n, 0.0))
        return nets

    def _own(self, ln):
        A, B = self.T.features[ln.fa], self.T.features[ln.fb]
        return {x.net for x in (A, B) if x.kind in ("pad", "fixed") and x.net}

    def required(self, ln, nets):
        T = self.T
        A, B = T.features[ln.fa], T.features[ln.fb]
        order = sorted(nets, key=lambda n: (0 if n == A.net else 2 if n == B.net else 1, n))
        pa = [(n, nets[n], "track", frozenset()) for n in order]
        return T.required(_CutLike(ln.fa, ln.fb), pa)

    def excess(self, G, ln, net=None, w=0.0):
        nets = self.link_nets(G, ln)
        if net is not None:
            if net in nets:
                return self._need(ln, nets) - ln.d0, False
            alone = self.required(ln, {net: w}) - ln.d0
            if alone > self.tol:
                return alone, True
            nets[net] = w
        return self._need(ln, nets) - ln.d0, False

    def _need(self, ln, nets):
        """required length + the slack target (setup `slack`, only between two or more nets: room the realiser needs
        for bends / non-parallel tracks that the cut model does not see)"""
        return self.required(ln, nets) + (self.slack if len(nets) >= 2 else 0.0)

    def link_cost(self, G, ln, net, w):
        key = (G.L, ln.lid, net)
        r = self._req_cache.get(key)
        if r is None:
            ex, closed = self.excess(G, ln, net, w)
            if closed:
                r = INF
            else:
                pitch = w + self.T.R.clr(net)
                over = max(0.0, ex) / pitch if ex > self.tol else 0.0
                if ex > self.tol:
                    over = max(over, 0.25)
                r = self.unit * (self.hist.get((G.L, ln.lid), 0.0) + self.pres * over)
                if self.spread_t > 0 and ex <= self.tol and len(self.link_nets(G, ln).keys() | {net}) >= 2:
                    r += self.spread_w * max(0.0, 1.0 - (-ex) / self.spread_t)
            self._req_cache[key] = r
        return r

    def over(self):
        """[(L, lid, excess mm, nets)] of the over-capacity links"""
        out = []
        for L, G in self.G.items():
            for ln in G.links:
                if not ln.through and not any(ln.tA) and not any(ln.tB):
                    continue
                ex, _ = self.excess(G, ln)
                if ex > self.tol:
                    out.append((L, ln.lid, ex, sorted(self.link_nets(G, ln))))
        return out

    # ------------------------------------------------------------------ terminal access
    def exit_short(self, L, xy, net, w):
        """how far (mm) a track end of (net, w) at point xy on layer L is short of its clearance to every other feature"""
        key = (L, round(float(xy[0]), 6), round(float(xy[1]), 6), net, w)
        r = self._exit_cache.get(key)
        if r is not None:
            return r
        if L not in self._ftree:
            F = [f for f in self.T.features if L in f.layers]
            self._ftree[L] = (shapely.STRtree([f.shape for f in F]), F)
        tree, F = self._ftree[L]
        pt = Point(float(xy[0]), float(xy[1]))
        r = 0.0
        for i in tree.query(pt, predicate="dwithin", distance=1.0):
            f = F[int(i)]
            if f.kind in ("pad", "fixed") and f.net is not None and f.net == net:
                continue
            D = (self.T.obs_clr(f.fid, net) if f.kind != "keepout" else 0.0) + w / 2
            d = f.core.distance(pt) - f.r
            r = max(r, D - d)
        self._exit_cache[key] = r
        return r

    def _xcost(self, sh):
        """cost of a pin exit whose track end has shortfall sh (negative: slack): exit_pen + exit_fac x sh when short;
        exit_soft x (1 - slack / exit_target) when it is clear by less than exit_target"""
        if sh > self.exit_tol:
            return self.exit_pen + self.exit_fac * sh
        if self.exit_target > 0 and self.exit_soft:
            return self.exit_soft * max(0.0, 1.0 - max(-sh, 0.0) / self.exit_target)
        return 0.0

    def exit_cost(self, L, xy, net, w):
        if not self.exit_pen and not self.exit_fac and not self.exit_soft:
            return 0.0
        return self._xcost(self.exit_short(L, xy, net, w))

    def exit_depth(self, G, ln, end, side, net, w):
        """(depth, xy, shortfall) of a terminator's pin exit in link ln at `end` on side (0: fa, 1: fb).  The link end
        edges sit at pad corners; the human leaves a pad from mid-face.  deep_exits: the first fine edge from that end
        inward (depth 0 = the end edge) whose vertex on the terminal feature leaves the track end clear by exit_target
        (slack = -shortfall); none that clear: the clearest vertex (the nearest the end among equals); none clear at
        all: the end edge (depth 0) and its shortfall."""
        key = (G.L, ln.lid, end, side, net, w)
        r = self._depth_cache.get(key)
        if r is not None:
            return r
        E = G.E
        f = ln.fa if side == 0 else ln.fb
        n = len(ln.edges)
        first = None
        best = None
        r = None
        for d in range(n if self.deep_exits else 1):
            e = ln.edges[d] if end == 0 else ln.edges[n - 1 - d]
            xy = E.A[e] if int(E.fa[e]) == f else E.B[e] if int(E.fb[e]) == f else None
            if xy is None:
                continue
            sh = self.exit_short(G.L, xy, net, w)
            if first is None:
                first = (0, xy, sh)
            if sh <= self.exit_tol and (best is None or sh < best[2] - 1e-6):
                best = (d, xy, sh)
            if self.exit_lam > 0:
                # the clearest exit near the end: max slack - exit_lam x distance from the end-edge vertex (the
                # mid-face point of a pin-row pad's end face), within 1 mm
                dist = math.hypot(xy[0] - first[1][0], xy[1] - first[1][1])
                if dist > 1.0:
                    break
                sc = -sh - self.exit_lam * dist
                if sh <= self.exit_tol and (r is None or sc > r[3] + 1e-9):
                    r = (d, xy, sh, sc)
                continue
            if -sh >= self.exit_target:
                r = (d, xy, sh)
                break
        if r is not None and len(r) == 4:
            r = r[:3]
        if r is None:
            r = best if best is not None else first if first is not None else (0, None, 0.0)
        self._depth_cache[key] = r
        return r

    def link_exit_xy(self, G, ln, end, side):
        """the pin-exit vertex of a terminator of link ln at `end` on side (0: fa, 1: fb): the end fan edge's vertex on
        that feature (as signature() / rubber.extract set x0 / x1)"""
        e = ln.edges[0] if end == 0 else ln.edges[-1]
        E = G.E
        f = ln.fa if side == 0 else ln.fb
        if int(E.fa[e]) == f:
            return E.A[e]
        if int(E.fb[e]) == f:
            return E.B[e]
        return None

    def _lexit_cost(self, G, ln, end, side, net, w):
        if not self.exit_pen and not self.exit_fac and not self.exit_soft:
            return 0.0
        d, xy, sh = self.exit_depth(G, ln, end, side, net, w)
        if xy is None:
            return 0.0
        return self._xcost(sh)

    def exits(self, sig=None):
        """[(pid, end, xy, shortfall)] of the pin exits of the current paths (or a signature's) short by > exit_tol"""
        out = []
        for p in (sig.paths if sig is not None else self.paths):
            for end, x in ((0, p.x0), (1, p.x1)):
                if x is None:
                    continue
                sh = self.exit_short(p.layer, x, p.net, p.w)
                if sh > self.exit_tol:
                    out.append((p.pid, end, tuple(x), sh))
        return out

    # ------------------------------------------------------------------ search
    def _h(self, G, fs, xy):
        k = (fs, round(xy[0], 5), round(xy[1], 5))
        v = self._hcache.get(k)
        if v is None:
            pt = Point(xy)
            v = min(max(0.0, self.T.features[f].core.distance(pt) - self.T.features[f].r) for f in fs)
            self._hcache[k] = v
        return v

    def _chordpos(self, G, J, cache):
        r = cache.get(J)
        if r is not None:
            return r
        out = []
        for key, ra, rb in G.chords.get(J, ()):
            ps = []
            for ref in (ra, rb):
                if ref[0] == "v":
                    ps.append(float(ref[1]))
                else:
                    _, k, kk = ref
                    lid, end = G.end_link[(J, k)]
                    lst = G.links[lid].present(end)
                    ps.append(G.epos(J, k, lst.index(kk), len(lst)))
            out.append((min(ps), max(ps), key))
        cache[J] = out
        return out

    def search(self, p, xpen=None, goal_xy=None):
        """A* over the slot graph for path p; returns the step list or None.  xpen: crossing mode - inside a junction
        the path may cross other paths' chords at cost xpen each; returns (steps, crossed keys) then.  goal_xy: the
        goal is the free-space point (x, y) instead of the target features (topological cost of a via site: the search
        ends in the junction or corridor triangle that contains it; self.last_cost, the steps are not insertable)."""
        G = self.G[p.layer]
        net, w = p.net, p.w
        src, dst = self.term[p.pid]
        gtri, gl = -1, None
        if goal_xy is not None:
            dst = frozenset()
            gtri = self.T.locate(p.layer, goal_xy[0], goal_xy[1])
            if gtri < 0:
                self.last_cost = INF
                return None
            if not hasattr(G, "tri_link"):
                G.tri_link = {}
                for ln in G.links:
                    for t in ln.tris:
                        G.tri_link[int(t)] = ln.lid
            gl = G.tri_link.get(gtri)
            gx, gy = goal_xy
        P, tri, lab = G.P, G.tri, G.lab
        cache = {}
        heap = []
        cnt = 0
        best = {}
        parent = {}
        dpt = None

        def push(state, g, pt, prev, step, xk=()):
            nonlocal cnt
            if g >= best.get(state, INF):
                return
            best[state] = g
            parent[state] = (prev, step, xk)
            h = 0.0 if state[0] == "goal" else (math.hypot(pt[0] - gx, pt[1] - gy) if goal_xy is not None
                                                 else self._h(G, dst, pt))
            cnt += 1
            heapq.heappush(heap, (g + h, cnt, g, state, pt))

        # ---- starts
        starts_v = [x for f in sorted(src) for x in G.vert_junc.get(f, ())]
        starts_l = [x for f in sorted(src) for x in G.side_links.get(f, ())]
        for J, j in starts_v:
            st = ("V", J, j)
            push(st, self.exit_cost(p.layer, P[tri[J, j]], net, w), tuple(P[tri[J, j]]), None, ("startvert", J, j))
        for lid, side in starts_l:
            ln = G.links[lid]
            for end in (0, 1):
                if ln.ends[end] is None:
                    continue
                J, k = ln.ends[end]
                c = self._lexit_cost(G, ln, end, side, net, w)
                nA, nT, nB = len(ln.tA[end]), len(ln.through), len(ln.tB[end])
                rng = range(0, nA + 1) if side == 0 else range(nA + nT, nA + nT + nB + 1)
                e = ln.edges[0] if end == 0 else ln.edges[-1]
                for j in rng:
                    idx = j if side == 0 else j - nA - nT
                    push(("A", J, k, j), c, tuple(G.emid[e]), None, ("startlink", lid, end, side, idx))
        if self.rungs:
            # a path between the two features of one corridor (a pin next to its own exposed pad, a via beside its
            # pad) crosses it directly: a rung, no crossings, which closes the corridor to through paths
            for lid, side in starts_l:
                ln = G.links[lid]
                other = ln.fb if side == 0 else ln.fa
                if other in dst and ln.tris and not ln.through and ln.d0 <= self.rung_max:
                    push(("goal",), self.rung_cost, tuple(G.emid[ln.edges[len(ln.edges) // 2]]),
                         None, ("rung", lid, side))
        goal = None
        while heap:
            f, _, g, state, pt = heapq.heappop(heap)
            if g > best.get(state, INF):
                continue
            if state[0] == "goal":
                goal = state
                break
            if state[0] == "V":
                _, J, j = state
                us = [(j - EPS) % 3, (j + EPS) % 3]
                kin = -1
                refin = ("v", j)
            else:
                _, J, kin, slot = state
                lid0, end0 = G.end_link[(J, kin)]
                m0 = len(G.links[lid0].present(end0))
                us = [G.epos(J, kin, slot, m0, slot=True)]
                refin = ("e", kin)
            if goal_xy is not None and J == gtri:
                push(("goal",), g + math.hypot(pt[0] - gx, pt[1] - gy), (gx, gy), state, ("goalpt", J))
                continue
            ch = self._chordpos(G, J, cache)
            if xpen is None:
                def cross(v):
                    return () if any(_same(ch, u, v) for u in us) else None
            else:
                def cross(v):
                    return min((_sep(ch, u, v) for u in us), key=len)
            # goal at a vertex of J
            for jj in range(3):
                if int(lab[tri[J, jj]]) in dst and not (state[0] == "V" and jj == state[2]):
                    xa, xb = cross((jj - EPS) % 3), cross((jj + EPS) % 3)
                    xk = xa if xb is None or (xa is not None and len(xa) <= len(xb)) else xb
                    if xk is not None:
                        q = tuple(P[tri[J, jj]])
                        push(("goal",), g + math.hypot(q[0] - pt[0], q[1] - pt[1]) + (xpen or 0) * len(xk)
                             + self.exit_cost(p.layer, q, net, w), q, state,
                             ("goalvert", J, jj, refin), xk)
            for k2 in range(3):
                if k2 == kin:
                    continue
                le = G.end_link.get((J, k2))
                if le is None:
                    continue
                lid, end = le
                ln = G.links[lid]
                c = self.link_cost(G, ln, net, w)
                if goal_xy is not None and lid == gl and c < INF:
                    q = tuple(G.emid[ln.edges[0] if end == 0 else ln.edges[-1]])
                    push(("goal",), g + math.hypot(q[0] - pt[0], q[1] - pt[1]) + c + math.hypot(q[0] - gx, q[1] - gy),
                         (gx, gy), state, ("goalpt", J))
                isgoal = bool(ln.tris) and (ln.fa in dst or ln.fb in dst)
                if c == INF and not isgoal:
                    continue
                nA, nT, nB = len(ln.tA[end]), len(ln.through), len(ln.tB[end])
                m2 = nA + nT + nB
                e = ln.edges[0] if end == 0 else ln.edges[-1]
                q = tuple(G.emid[e])
                g0 = g + math.hypot(q[0] - pt[0], q[1] - pt[1])
                g1 = g0 + c
                for j2 in range(m2 + 1):
                    xk = cross(G.epos(J, k2, j2, m2, slot=True))
                    if xk is None:
                        continue
                    gx = g1 + (xpen or 0) * len(xk)
                    gt = g0 + (xpen or 0) * len(xk)
                    if (c < INF and nA <= j2 <= nA + nT and ln.ends[1 - end] is not None
                            and (not ln.rungs or xpen is not None)):
                        # a rung closes its corridor; in crossing mode passing it rips the rung's path
                        xr = tuple(xk) + tuple(ln.rungs)
                        J2, kb = ln.ends[1 - end]
                        tidx = j2 - nA
                        e2 = ln.edges[-1] if end == 0 else ln.edges[0]
                        push(("A", J2, kb, len(ln.tA[1 - end]) + tidx), gx + ln.length + (xpen or 0) * len(ln.rungs),
                             tuple(G.emid[e2]), state, ("link", lid, end, tidx, refin, k2), xr)
                    if ln.tris:
                        if ln.fa in dst and j2 <= nA:
                            push(("goal",), gt + self._lexit_cost(G, ln, end, 0, net, w), q,
                                 state, ("goallink", lid, end, 0, j2, refin, k2), xk)
                        if ln.fb in dst and j2 >= nA + nT:
                            push(("goal",), gt + self._lexit_cost(G, ln, end, 1, net, w), q,
                                 state, ("goallink", lid, end, 1, j2 - nA - nT, refin, k2), xk)
        if goal is None:
            self.last_cost = INF
            return None
        self.last_cost = best[goal]
        steps = []
        xks = set()
        s = goal
        while s is not None:
            prev, step, xk = parent[s]
            steps.append(step)
            xks.update(xk)
            s = prev
        steps.reverse()
        if xpen is not None:
            return steps, xks
        return steps

    # ------------------------------------------------------------------ sketch edits
    def insert(self, p, steps):
        G = self.G[p.layer]
        items = []
        keys = []
        hop = 0
        cur = None            # (J, ref) where the path currently is inside junction J (entry ref)
        for st in steps:
            kind = st[0]
            if kind == "rung":
                _, lid, side = st
                key = (p.pid, hop)
                hop += 1
                self.netw[key] = (p.net, p.w)
                G.links[lid].rungs.append(key)
                items.append(("r", lid, key))
                keys.append(key)
            elif kind == "startvert":
                _, J, j = st
                cur = (J, ("v", j))
                keys.append(None)
            elif kind == "startlink":
                _, lid, end, side, idx = st
                ln = G.links[lid]
                key = (p.pid, hop)
                hop += 1
                self.netw[key] = (p.net, p.w)
                (ln.tA if side == 0 else ln.tB)[end].insert(idx, key)
                items.append(("t", lid, end, side, key))
                J, k = ln.ends[end]
                cur = (J, ("e", k, key))
                keys.append(key)
            elif kind == "link":
                _, lid, end, tidx, refin, k2 = st
                ln = G.links[lid]
                key = (p.pid, hop)
                hop += 1
                self.netw[key] = (p.net, p.w)
                J = ln.ends[end][0]
                ch = (key, cur[1], ("e", k2, key))
                G.chords[J].append(ch)
                items.append(("c", J, ch))
                ln.through.insert(tidx, key)
                items.append(("l", lid, key))
                J2, kb = ln.ends[1 - end]
                cur = (J2, ("e", kb, key))
                keys.append(key)
            elif kind == "goallink":
                _, lid, end, side, idx, refin, k2 = st
                ln = G.links[lid]
                key = (p.pid, hop)
                hop += 1
                self.netw[key] = (p.net, p.w)
                J = ln.ends[end][0]
                ch = (key, cur[1], ("e", k2, key))
                G.chords[J].append(ch)
                items.append(("c", J, ch))
                (ln.tA if side == 0 else ln.tB)[end].insert(idx, key)
                items.append(("t", lid, end, side, key))
                cur = None
                keys.append(key)
            elif kind == "goalvert":
                _, J, jj, refin = st
                key = (p.pid, hop)
                hop += 1
                ch = (key, cur[1], ("v", jj))
                G.chords[J].append(ch)
                items.append(("c", J, ch))
                cur = None
                keys.append(None)
        self.route[p.pid] = steps
        self.items[p.pid] = items
        self.keys[p.pid] = keys
        self._req_cache.clear()

    def ripup(self, p):
        G = self.G[p.layer]
        for it in self.items.pop(p.pid, ()):
            if it[0] == "t":
                _, lid, end, side, key = it
                (G.links[lid].tA if side == 0 else G.links[lid].tB)[end].remove(key)
            elif it[0] == "l":
                G.links[it[1]].through.remove(it[2])
            elif it[0] == "c":
                G.chords[it[1]].remove(it[2])
            elif it[0] == "r":
                G.links[it[1]].rungs.remove(it[2])
        self.route.pop(p.pid, None)
        self.keys.pop(p.pid, None)
        self._req_cache.clear()

    # ------------------------------------------------------------------ negotiation
    def negotiate(self, rounds=40, pres0=0.5, pres_mult=1.6, hist_fac=0.5, order=None, budget=None, t0=None):
        import time
        t0 = t0 or time.time()
        order = list(order if order is not None else range(len(self.paths)))
        self.pres = pres0
        stats = []
        bestsnap = None
        for rnd in range(rounds):
            fails = 0
            overset = {(L, lid) for L, lid, _, _ in self.over()}
            queue = collections.deque(order)
            budget_rip = 3 * len(order)
            ripped = 0
            while queue:
                i = queue.popleft()
                p = self.paths[i]
                if None in self.term[p.pid]:
                    fails += 1
                    continue
                self.ripup(p)
                st = self.search(p)
                if st is not None and rnd > 0 and self.cross_neg and self._uses(p, st, overset):
                    # PathFinder over crossings too: a cheaper route through other paths rips them (they re-route)
                    c0 = self.last_cost
                    r = self.search(p, xpen=self.xpen)
                    if r is not None and r[1] and self.last_cost < c0 - 1e-6 and ripped < budget_rip:
                        for q in sorted({k[0] for k in r[1]} - {p.pid}):
                            self.ripup(self.paths[q])
                            self.npripped[q] = self.npripped.get(q, 0) + 1
                            queue.append(q)
                            ripped += 1
                        st = self.search(p)
                tries = 0
                while st is None and ripped < budget_rip and tries < 4:
                    tries += 1
                    r = self.search(p, xpen=self.xpen)
                    if r is None:
                        break
                    pids = sorted({k[0] for k in r[1]} - {p.pid})
                    for q in pids:
                        self.ripup(self.paths[q])
                        self.npripped[q] = self.npripped.get(q, 0) + 1
                        queue.append(q)
                        ripped += 1
                    st = self.search(p)
                if st is None:
                    fails += 1
                    continue
                self.insert(p, st)
            ov = self.over()
            exc = sum(x[2] for x in ov)
            stats.append(dict(round=rnd, over=len(ov), excess=round(exc, 4), fails=fails, pres=round(self.pres, 3)))
            self.log("toporoute round %d: %d over-capacity links (excess %.3f mm), %d unrouted, pres %.2f, %.0fs"
                     % (rnd, len(ov), exc, fails, self.pres, time.time() - t0))
            score = (fails, len(ov), exc)
            if bestsnap is None or score < bestsnap[0]:
                bestsnap = (score, self.snapshot(), rnd)
            if not ov and not fails:
                break
            if rnd - bestsnap[2] >= self.stall:
                break
            if budget is not None and time.time() - t0 > budget:
                break
            for L, lid, ex, nets in ov:
                G = self.G[L]
                ln = G.links[lid]
                pitch = max(self.T.R.width(n) for n in nets) + self.T.R.CLR
                self.hist[(L, lid)] = self.hist.get((L, lid), 0.0) + hist_fac * max(ex / pitch, 0.25)
            self.pres *= pres_mult
            self._req_cache.clear()
        if bestsnap is not None and bestsnap[2] != stats[-1]["round"]:
            self.restore(bestsnap[1])
            self.log("toporoute: keep round %d" % bestsnap[2])
        return stats

    def _uses(self, p, steps, links):
        for st in steps:
            if st[0] in ("startlink", "link", "goallink") and (p.layer, st[1]) in links:
                return True
        return False

    # ------------------------------------------------------------------ checks / export
    def check_planar(self, details=None):
        """number of crossing chord pairs in all junctions (must be 0)"""
        bad = 0
        for L, G in self.G.items():
            for J in list(G.chords):
                ch = self._chordpos(G, J, {})
                for i in range(len(ch)):
                    x1, y1, k1 = ch[i]
                    for j in range(i + 1, len(ch)):
                        x2, y2, k2 = ch[j]
                        if (x1 < x2 < y1 < y2) or (x2 < x1 < y2 < y1):
                            bad += 1
                            if details is not None:
                                details.append((L, J, ch[i], ch[j], G.chords[J][i], G.chords[J][j]))
        return bad

    def _depths(self):
        """{(L, lid): {key: depth}} of the terminators' pin exits (deep_exits): exit_depth per terminator, made
        monotone in each terminator list (the one nearest its feature exits nearest the end), and dropped to 0 where
        the two ends' deep runs would meet"""
        out = {}
        if not self.deep_exits or self.free_exits:
            return out             # free exits: the realiser picks the pad point itself (exit_depth only prices the exit)
        for L, G in self.G.items():
            for ln in G.links:
                if not ln.tris or not (any(ln.tA) or any(ln.tB)):
                    continue
                dp = {}
                ext = {}
                for side, lists in ((0, ln.tA), (1, ln.tB)):
                    for end in (0, 1):
                        lst = lists[end]
                        ds = []
                        for key in lst:
                            P = self.paths[key[0]]
                            ds.append(self.exit_depth(G, ln, end, side, P.net, P.w)[0])
                        # tA: index 0 nearest A -> smallest depth; tB: the last index nearest B -> smallest depth
                        seq = ds if side == 0 else ds[::-1]
                        m = 0
                        for i in range(len(seq)):
                            m = max(m, seq[i])
                            seq[i] = m
                        ds = seq if side == 0 else seq[::-1]
                        for key, d in zip(lst, ds):
                            dp[key] = d
                        ext[(side, end)] = max(ds) if ds else 0
                n = len(ln.edges)
                for side, lists in ((0, ln.tA), (1, ln.tB)):
                    if ext.get((side, 0), 0) + ext.get((side, 1), 0) >= n - 1:
                        for key in lists[1]:
                            dp[key] = 0
                        if ext.get((side, 0), 0) >= n - 1:
                            for key in lists[0]:
                                dp[key] = 0
                out[(L, ln.lid)] = dp
        return out

    def signature(self):
        """rubber.Sig of the current sketch: per path its fine crossings (edge, s, left_is_a) with s spread in the
        sketch order, pin exits x0 / x1 (deep_exits: a terminator starts at its clear vertex inside the corridor)"""
        depths = self._depths()
        for p in self.paths:
            G = self.G[p.layer]
            E = G.E
            cr = []
            for st, key in zip(self.route.get(p.pid, ()), self.keys.get(p.pid, ())):
                kind = st[0]
                if kind in ("startlink", "goallink"):
                    lid, end = st[1], st[2]
                    ln = G.links[lid]
                    dp = depths.get((p.layer, lid), {})
                    d = dp.get(key, 0)
                    n = len(ln.edges)
                    seq = ([ln.ends[0][0] if ln.ends[0] else None] + list(ln.tris)
                           + [ln.ends[1][0] if ln.ends[1] else None])
                    idxs = list(range(d + 1)) if end == 0 else [n - 1 - j for j in range(d + 1)]
                    run = []
                    for i in idxs:
                        # toward the end: at end 0 edge i is crossed from seq[i + 1] to seq[i]; at end 1 the other way
                        a, b = (seq[i + 1], seq[i]) if end == 0 else (seq[i], seq[i + 1])
                        run.append(self._cross(G, ln, i, a, b, key, dp))
                    if kind == "startlink":
                        cr += run[::-1]
                    else:
                        cr += [(e, s_, not la) for e, s_, la in run]
                elif kind == "link":
                    ln = G.links[st[1]]
                    seq = [ln.ends[0][0]] + list(ln.tris) + [ln.ends[1][0]]
                    idxs = list(range(len(ln.edges)))
                    if st[2] == 1:
                        seq = seq[::-1]
                        idxs = idxs[::-1]
                    dp = depths.get((p.layer, st[1]), {})
                    for n_, i in enumerate(idxs):
                        cr.append(self._cross(G, ln, i, seq[n_], seq[n_ + 1], key, dp))
            p.cr = cr
            p.x0 = p.x1 = None
            if p.cr and not self.free_exits:
                f0, f1 = self.term[p.pid]
                for k, f, attr in ((0, f0, "x0"), (len(p.cr) - 1, f1, "x1")):
                    e = p.cr[k][0]
                    v = E.A[e] if int(E.fa[e]) in f else E.B[e] if int(E.fb[e]) in f else None
                    if v is not None:
                        setattr(p, attr, (float(v[0]), float(v[1])))
        return rubber.Sig(self.T, self.paths, self.edges)

    def path_terminals(self, pid):
        """(start feature, end feature) of a routed path"""
        p = self.paths[pid]
        G = self.G[p.layer]
        st = self.route.get(pid)
        if not st:
            return None, None
        a = st[0]
        if a[0] == "rung":
            ln = G.links[a[1]]
            return (ln.fa, ln.fb) if a[2] == 0 else (ln.fb, ln.fa)
        if a[0] == "startvert":
            f0 = int(G.lab[G.tri[a[1], a[2]]])
        else:
            ln = G.links[a[1]]
            f0 = ln.fa if a[3] == 0 else ln.fb
        b = st[-1]
        if b[0] == "goalvert":
            f1 = int(G.lab[G.tri[b[1], b[2]]])
        else:
            ln = G.links[b[1]]
            f1 = ln.fa if b[3] == 0 else ln.fb
        return f0, f1

    def _cross(self, G, ln, i, ta, tb, key, depth=None):
        E = G.E
        e = ln.edges[i]
        lst = ln.edge_list(i, depth)
        c = lst.index(key)
        m = len(lst)
        frac = (c + 1.0) / (m + 1)
        s = frac * E.len[e] if int(E.fa[e]) == ln.fa else (1.0 - frac) * E.len[e]
        mid = G.emid[e]
        if tb is None:              # a link end on the region border (no junction there): direction from ta
            d = mid - G.cent[ta]
        elif ta is None:
            d = G.cent[tb] - mid
        else:
            d = G.cent[tb] - G.cent[ta]
        a = E.A[e]
        la = (d[0] * (a[1] - mid[1]) - d[1] * (a[0] - mid[0])) > 0
        return (int(e), float(s), bool(la))

    def snapshot(self):
        st = {}
        for L, G in self.G.items():
            st[L] = ([(list(l.through), [list(x) for x in l.tA], [list(x) for x in l.tB], list(l.rungs))
                      for l in G.links],
                     {J: list(c) for J, c in G.chords.items() if c})
        return (st, dict(self.route), dict(self.items), dict(self.keys))

    def restore(self, snap):
        st, self.route, self.items, self.keys = snap[0], dict(snap[1]), dict(snap[2]), dict(snap[3])
        for L, G in self.G.items():
            ls, ch = st[L]
            for l, (th, ta, tb, rg) in zip(G.links, ls):
                l.through, l.tA, l.tB = list(th), [list(x) for x in ta], [list(x) for x in tb]
                l.rungs = list(rg)
            G.chords = collections.defaultdict(list, {J: list(c) for J, c in ch.items()})
        self._req_cache.clear()

    def fine_check(self, sig, top=20):
        """the realiser's own feasibility of a signature, per fine edge (as i003_scripts/sigdiag.py): the ordered stack
        of crossings (own obstacle interval at both ends, hard spacing between nets) must fit the edge.  Returns
        [(deficit, layer, edge, link id, index in link, n, nets)] worst first."""
        R = rubber.Realiser(self.T, sig)
        out = []
        for L, od in sig.order.items():
            G = self.G[L]
            for e, lst in od.items():
                pos = None
                worst = 0.0
                for p, k in lst:
                    lo, hi = R.lo0[p][k], R.hi0[p][k]
                    v = lo if pos is None else max(lo, pos[0] + R.spacing(pos[1], pos[2], p, k, soft=False))
                    if v > hi + 1e-4:
                        worst = max(worst, v - hi)
                    pos = (v, p, k)
                if worst > 0:
                    li = G.edge_link.get(int(e), (None, None))
                    out.append((round(worst, 4), L, int(e), li[0], li[1], len(lst),
                                [sig.paths[p].net for p, k in lst]))
        out.sort(key=lambda x: -x[0])
        return out

    def demand_of(self, sig):
        """the link demand of a given signature (e.g. the human's): [(L, lid, excess, nets)] over capacity, and the
        number of links used"""
        use = collections.defaultdict(dict)
        for p in sig.paths:
            G = self.G[p.layer]
            runs = []
            for e, s, la in p.cr:
                li = G.edge_link.get(int(e))
                if li is None:
                    continue
                if not runs or runs[-1][0] != li[0]:
                    runs.append([li[0], 0])
                runs[-1][1] += 1
            f0, f1 = self.term.get(p.pid, (None, None)) if hasattr(self, "term") else (None, None)
            for i, (lid, n) in enumerate(runs):
                ln = G.links[lid]
                sides = {ln.fa, ln.fb}
                # a terminator: the path's first / last link, entered / left through one end edge only, and the
                # path starts / ends on one of its two features
                if i == 0 and f0 and (f0 & sides) and ln.tris:
                    continue
                if i == len(runs) - 1 and f1 and (f1 & sides) and ln.tris:
                    continue
                use[(p.layer, lid)][p.net] = max(p.w, use[(p.layer, lid)].get(p.net, 0.0))
        out = []
        for (L, lid), nets in use.items():
            ln = self.G[L].links[lid]
            ex = self.required(ln, nets) - ln.d0
            if ex > self.tol:
                out.append((L, lid, ex, sorted(nets)))
        return out, len(use)


def terminal_features(T, paths, g):
    """{pid: (f0, f1)}: the topo feature ids of rubber.Path terminals: ('pad', i) -> the pad's feature on the path's layer,
    ('via', i) / ('node', xy) -> the fixed point feature at that point"""
    by_layer = {}
    for L in T.layers:
        F = [f for f in T.features if L in f.layers]
        by_layer[L] = (shapely.STRtree([f.shape for f in F]), F)
    out = {}
    for p in paths:
        tree, F = by_layer[p.layer]
        res = []
        for t, pt in ((p.t0, p.p0), (p.t1, p.p1)):
            cand = [F[i] for i in tree.query(Point(pt), predicate="dwithin", distance=1e-3)]
            if t[0] == "pad":
                pp = g.pads[t[1]]
                cand = [f for f in cand if f.kind == "pad" and f.ref == pp["ref"] and f.num == pp["num"]
                        and f.net == p.net]
                cand.sort(key=lambda f: f.core.distance(Point(pt)))
            else:
                cand = [f for f in cand if f.kind == "fixed" and f.net == p.net and f.core.geom_type == "Point"
                        and f.core.distance(Point(pt)) < 1e-4]
            res.append(cand[0].fid if cand else None)
        out[p.pid] = tuple(res)
    return out


# ---------------------------------------------------------------------------------------------- window topology
class WinTopo(topo.Topo):
    """topo.Topo restricted to a region (WindowBench): only the obstacles within `clip` mm of the region, the region
    boundary as a no-tracks keep-out ring (copper stays inside: w / 2 from it), triangles outside the region dropped."""

    def __init__(self, bd, rules, region, layers=None, fixed=None, clip=0.8, log=None, sample=topo.SAMPLE,
                 reach=topo.REACH):
        self.region = region
        self.clipg = region.buffer(clip)
        g = rules.g
        self._outline = g.outline
        g.outline = g.outline.intersection(region)
        try:
            super().__init__(bd, rules, layers=layers, fixed=fixed, reach=reach, sample=sample, log=log)
        finally:
            g.outline = self._outline

    def _build_features(self, g, fixed):
        from shapely.geometry import LineString as LS
        Ls = set(self.layers)
        clip = self.clipg
        for p in g.pads:
            if p["kind"] == "npth" or not p["poly"].intersects(clip):
                continue
            ls = {g.layers[l] for l in p["layers"]} & Ls
            if not ls:
                continue
            if "core" in p:
                core, r = p["core"], p["core_r"]
                ae = 0.002 if p["arc_err"] is None else p["arc_err"]
            else:
                core, r, ae = p["poly"], 0.0, 0.002
            if core.geom_type == "MultiPolygon":
                core = max(core.geoms, key=lambda x: x.area)
            self._add("pad", p["net"], ls, core, r, ae, ref=p["ref"], num=p["num"], ovr=p.get("ovr"),
                      cfl=p.get("cfl"), mask=p.get("mask_exp") or 0.0)
        for h in g.holes:
            x, y, r, p = h
            hg = g.hole_geom(h)
            if hg.distance(clip) > r:
                continue
            self._add("hole", None, set(Ls), hg, r, 0.0, ref=p["ref"], num=p["num"])
        polys = [self._outline] if self._outline.geom_type == "Polygon" else list(self._outline.geoms)
        rings = []
        for poly in polys:
            for rg in [poly.exterior] + list(poly.interiors):
                rings.append(("edge", list(rg.coords), set(Ls)))
        for z in self.bd["zones"]:
            if not z.get("rule_area") or not z.get("no_tracks"):
                continue
            zl = set(z["layers"]) & Ls
            poly = topo.gridmod.mkpoly(z["outline"])
            if not zl or poly is None:
                continue
            for pp in ([poly] if poly.geom_type == "Polygon" else list(poly.geoms)):
                for rg in [pp.exterior] + list(pp.interiors):
                    rings.append(("keepout", list(rg.coords), zl))
        rings.append(("keepout", list(self.region.exterior.coords), set(Ls)))
        for ring, (kind, coords, ls) in enumerate(rings):
            segs = topo._ring_segments(coords)
            tot = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)
            pos = 0.0
            for a, b in segs:
                ln = LS([a, b])
                if ln.intersects(clip):
                    self._add(kind, None, set(ls), ln, ring=(ring, tot), pos=pos)
                pos += math.hypot(b[0] - a[0], b[1] - a[1])
        for s in (fixed or {}).get("segments", []):
            if s["layer"] in Ls:
                a, b = tuple(s["a"]), tuple(s["b"])
                core = LS([a, b]) if a != b else Point(a)
                if core.distance(clip) > s["w"] / 2:
                    continue
                self._add("fixed", s["net"], {s["layer"]}, core, s["w"] / 2)
        for v in (fixed or {}).get("vias", []):
            if Point(v["x"], v["y"]).distance(clip) > v["d"] / 2:
                continue
            ls = set(v["layers"]) & Ls if v.get("layers") else set(Ls)
            self._add("fixed", v["net"], ls, Point(v["x"], v["y"]), v["d"] / 2)
