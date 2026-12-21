"""qpolish.py - legality-preserving quality pass on legal copper (ideas100 I125).

  python pnr/qpolish.py <board> <route.json> <setup.json> <out_dir> [--routed routed.json] [--drc drc.json]
                        [--passes local,reroute,local] [--budget-min m] [--modes raster:3,raster:12,gridless:3,gridless:12]
                        [--no-kicad] [--name session]

Input: KiCad-legal copper (route.json: segments + vias) of a board and its setup.  Output (out_dir): route.json (the
polished copper), moves.json (every accepted move), report.json (quality before / after, per pass, KiCad results).

The pass never trades legality for quality.  It works net by net on the current copper:

  local    defect-driven re-lay of short chain windows (pull.py's octilinear candidate family): every non-octilinear
           piece, jog (< 0.25 mm between two bends), badly aimed pad entry, acute / odd-angle corner and via hop seeds
           windows of up to 4 vertices on each side; a chain end that sits inside its own pad may move to the pad
           centre (so the entry aims at it).  Candidates are legal against pull.Obstacles (exact clearances), have no
           corner sharper than 90 degrees, and are scored by the real metric (below).
  reroute  rip-and-reroute of whole signal nets (worst first: vias, detour, defects) with the exact engines
           (exactroute raster A* / gridless tangent graph) at several via costs, each result pruned and pulled tight;
           the best-scoring alternative replaces the net if it beats the current copper.
I126 opt-in passes (not in the default --passes; the default run is I125's, unchanged):
  via      single-connection rip of a connection holding a via, re-joined at via cost 60 (single-layer re-route);
           kept only when the net loses a via
  conn     single-connection rip-up of multi-pin nets (one pad/junction-to-pad/junction path, its interior vias
           included) re-joined by the exact engines at the --modes via costs (the re-join may attach anywhere)
  spread   squeeze spreading: squeezed interior segments (and their chain neighbours) dragged sideways, neighbours
           keeping their directions, when the squeeze term outweighs the length / bend cost
  bundle   parallel bundles (same layer, < 2.5 pitches apart, > 1 mm side by side) re-laid as one corridor
           (pnr/corridor.py, lane margin 0.15 / 0.4 x clearance) with fans to the old copper at both ends
I070 opt-in pass (pnr/plns.py):
  lns      Pareto large-neighbourhood search: multi-net destroy sets (via-kill with its blockers, defect windows,
           nets sharing footprints) re-routed together, Pareto archive over the score's components, annealing walk;
           one pass = one epoch of at most --lns-min minutes, returning the front member with the best real Q
I067 opt-in pass:
  eqspace  spacing equalisation LP (pnr/eqspace.py): per cluster of tight segments, a sequential LP slides segments
           sideways (directions, pads, vias and topology fixed) to maximise each segment's clearance slack up to
           --eq-cap mm (default 0.5 x clearance); kept when slack grows with no new bends / jogs / corners
A move is accepted only when (1) the net-local quality score strictly drops, (2) geomcheck finds no more violations
involving the moved nets near the change, (3) no moved net gets more islands (KiCad's joining rule).  At the end of
each pass the board gate runs: the exact judge (violations and open signal joins may not grow), the fill-model pour
guard (pour unconnected + starved thermals may not grow) and KiCad DRC with parity (checkpoint.kicad_judge: 0 errors,
0 unconnected, parity_new 0).  A failing pass is bisected: the longest passing prefix of its moves is kept, the first
failing move dropped, the rest re-tested.

Quality score (lower is better): compute.quality_score's terms (an offline test script, not included: hops, signal vias, side
entries, acute, length, jogs, 90-degree and odd corners, uncoupled pair length; each divided by the human board's
count) plus the scoreboard's red-cell metrics that Q does not hold: badly aimed pad entries (/ human count), bends
(0.25 / human count) and non-octilinear length (0.1 per mm; the human boards have none).  The score is additive over
nets, so a move is scored on the moved nets (and diff-pair partners) only, with the same compute() code on a board
view holding just their copper and footprints.  Widths never change (one width per net, nothing narrowed).
"""
import argparse, collections, copy, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "toolbox")):
    if p not in sys.path:
        sys.path.insert(0, p)
import paths  # noqa: E402

import shapely  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

import compute  # noqa: E402
import pull  # noqa: E402
import exactroute as X  # noqa: E402

R5 = pull.R5
W_EXTRA = dict(bad_aim=1.0, bends=0.25)
W_NONOCTO_MM = 0.1
W_SQUEEZE = 0.5          # squeezed length (own side x 2 for both nets) / the human board's squeezed length
Q_KEYS = ("hops", "signal_vias", "side_entries", "acute", "length", "jogs", "c90", "odd", "uncoupled_mm")
EPS_GAIN = 1e-6
WIN = 4                 # window reach (vertices) on each side of a defect
LOCAL_NET_CAP_S = 120.0  # I142: wall cap per net in pass_local; on test board Y the pass spent its whole 45-min
                         # budget (26 moves) on a few big nets and every later pass was skipped


def _len(s):
    return math.dist(s["a"], s["b"])


def _geom(s):
    return LineString([s["a"], s["b"]]) if tuple(s["a"]) != tuple(s["b"]) else Point(s["a"])


def nonocto_mm(segs):
    t = 0.0
    for s in segs:
        L = _len(s)
        if L < 1e-6:
            continue
        ang = math.degrees(math.atan2(s["b"][1] - s["a"][1], s["b"][0] - s["a"][0])) % 45
        if min(ang, 45 - ang) > 0.5:
            t += L
    return t


class Quality:
    """net-local quality score (additive over nets) with the metric's own code."""

    def __init__(self, bd, human, su):
        self.bd, self.su = bd, su
        self.H = human
        self.HT = compute.q_terms(human)
        self.Hbad = human["aesthetics"]["pad_entries_bad_aim"]
        self.Hbends = human["aesthetics"]["bends"]
        self.classes, self.partner = compute.classify(bd)
        self.pour = compute.pour_set(bd, su, self.classes)
        self.fps_of = collections.defaultdict(set)
        for ref, f in bd["fps"].items():
            for p in f["pads"]:
                if p["net"]:
                    self.fps_of[p["net"]].add(ref)
        self._cache = {}
        self.clr = (su or {}).get("clearance") or bd["rules"].get("min_clearance") or 0.15
        self.Hsq = max(human["dfm"]["squeezed_share"] * human["efficiency"]["length_mm"], 1.0)
        self.padg = collections.defaultdict(list)          # layer -> [(poly, net)]
        for ref, f in bd["fps"].items():
            for p in f["pads"]:
                if p["kind"] == "npth":
                    continue
                P = compute.mkpoly(p["poly"]) if p.get("poly") else None
                if P is None:
                    P = Point(p["x"], p["y"]).buffer(max(p["w"], p["h"]) / 2)
                for l in p["layers"]:
                    self.padg[l].append((P, p["net"]))
        self.padtree = {l: shapely.STRtree([g for g, _ in v]) for l, v in self.padg.items()}

    def squeezed_mm(self, route, nets):
        """centreline length of the nets' tracks whose copper is within 1.1 x clearance of other-net copper (the
        metric's squeezed_share numerator, own side only)."""
        D = 1.1 * self.clr
        own = [s for s in route["segments"] if s["net"] in nets and _len(s) > 1e-6]
        if not own:
            return 0.0
        xs = [c for s in own for c in (s["a"][0], s["b"][0])]; ys = [c for s in own for c in (s["a"][1], s["b"][1])]
        bx = (min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2)
        inb = lambda x, y: bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]
        oth = collections.defaultdict(list)
        for s in route["segments"]:
            if s["net"] not in nets and (inb(*s["a"]) or inb(*s["b"])):
                oth[s["layer"]].append(_geom(s).buffer(s["w"] / 2))
        vg = [Point(v["x"], v["y"]).buffer(v["d"] / 2) for v in route["vias"] if v["net"] not in nets and inb(v["x"], v["y"])]
        # I142: STRtree prefilter (same result): board-wide nets (pour nets in pass_local) made this O(own x other),
        # ~15 s per score on test board Z (/5V, /3V3) and a 28-min local pass
        cand = {L: oth[L] + vg for L in oth}
        tree = {L: shapely.STRtree(c) for L, c in cand.items() if c}
        vtree = shapely.STRtree(vg) if vg else None
        tot = 0.0
        for s in own:
            L = s["layer"]
            g = _geom(s).buffer(s["w"] / 2)
            if L in tree:
                near = [cand[L][j] for j in sorted(tree[L].query(g, predicate="dwithin", distance=D))]
            else:
                near = [vg[j] for j in sorted(vtree.query(g, predicate="dwithin", distance=D))] if vtree is not None else []
            near = [q for q in near if g.distance(q) < D]
            if L in self.padtree:
                for j in self.padtree[L].query(g, predicate="dwithin", distance=D):
                    P, pn = self.padg[L][j]
                    if pn != s["net"]:
                        near.append(P)
            if near:
                zone = shapely.union_all(near).buffer(D + s["w"] / 2)
                tot += _geom(s).intersection(zone).length
        return tot

    def group(self, nets):
        g = set(nets)
        for n in list(g):
            if n in self.partner:
                g.add(self.partner[n])
        return g

    def metrics(self, route, nets):
        refs = set().union(*[self.fps_of.get(n, set()) for n in nets]) if nets else set()
        sub = dict(self.bd, fps={r: self.bd["fps"][r] for r in sorted(refs)},
                   tracks=[dict(s) for s in route["segments"] if s["net"] in nets],
                   vias=[dict(v, top="F.Cu", bot="B.Cu") for v in route["vias"] if v["net"] in nets], arcs=[])
        return compute.compute(sub, None, None, self.su), sub

    def terms(self, route, nets):
        nets = self.group(nets)
        key = (tuple(sorted(nets)), repr(sorted((s["net"], s["layer"], R5(s["a"]), R5(s["b"])) for s in route["segments"] if s["net"] in nets)),
               repr(sorted((v["net"], round(v["x"], 4), round(v["y"], 4)) for v in route["vias"] if v["net"] in nets)))
        if key in self._cache:
            return self._cache[key]
        m, sub = self.metrics(route, nets)
        t = compute.q_terms(m, None)
        t["length"] = sum(_len(s) for s in sub["tracks"])
        t["bad_aim"] = m["aesthetics"]["pad_entries_bad_aim"]
        t["bends"] = m["aesthetics"]["bends"]
        t["nonocto_mm"] = nonocto_mm(sub["tracks"])
        t["vias"] = len(sub["vias"])
        if len(self._cache) > 20000:
            self._cache.clear()
        self._cache[key] = t
        return t

    def score_t(self, t):
        s = W_SQUEEZE * 2 * t.get("squeezed_mm", 0.0) / self.Hsq
        s += sum(compute.Q_WEIGHTS[k] * t.get(k, 0) / max(self.HT.get(k, 0), 1.0) for k in Q_KEYS if k in self.HT)
        s += W_EXTRA["bad_aim"] * t["bad_aim"] / max(self.Hbad, 1)
        s += W_EXTRA["bends"] * t["bends"] / max(self.Hbends, 1)
        s += W_NONOCTO_MM * t["nonocto_mm"]
        return s

    def score(self, route, nets):
        t = dict(self.terms(route, nets), squeezed_mm=self.squeezed_mm(route, self.group(nets)))
        return self.score_t(t)


# ------------------------------------------------------------------------------------------------ helpers
def net_items(route, n):
    return [s for s in route["segments"] if s["net"] == n], [v for v in route["vias"] if v["net"] == n]


def routable(R, t):
    """I142 guard: copy of t without segments on layers the router grid does not hold (e.g. a GND stub on a plane
    layer, test board Z In1.Cu): exactroute.free_space raised ValueError on them and killed the run.  The hidden
    copper is never another net's obstacle on a routed layer; callers keep the full t for the result."""
    lay = set(R.g.layers)
    if all(s["layer"] in lay for s in t["segments"]):
        return t
    return dict(t, segments=[s for s in t["segments"] if s["layer"] in lay])


def replace_nets(route, delta):
    """delta: {net: (segs, vias)} -> new route with those nets' copper replaced."""
    return dict(segments=[s for s in route["segments"] if s["net"] not in delta] + [s for n in sorted(delta) for s in delta[n][0]],
                vias=[v for v in route["vias"] if v["net"] not in delta] + [v for n in sorted(delta) for v in delta[n][1]])


def _sig(route, n):
    ss, vv = net_items(route, n)
    return (sorted((s["layer"], tuple(s["a"]), tuple(s["b"])) for s in ss), sorted((v["x"], v["y"]) for v in vv))


def split_tees(segs, vias, eps=1e-4):
    """I070b: split each track of one net where another of its track ends (same layer) or a via centre joins the
    track's body away from the track's own ends (a T joint) -> new segment list, same copper."""
    pts = collections.defaultdict(list)
    for s in segs:
        for e in (s["a"], s["b"]):
            pts[s["layer"]].append((tuple(e), s["w"] / 2))
    out = []
    for s in segs:
        a, b = tuple(s["a"]), tuple(s["b"])
        L = math.dist(a, b)
        cuts = []
        if L > 2 * eps:
            G = LineString([a, b])
            cand = [(e, r) for e, r in pts[s["layer"]]] + [((v["x"], v["y"]), 0.0) for v in vias]
            for e, r in cand:
                if G.distance(Point(e)) <= s["w"] / 2 + r + 1e-6:
                    t = G.project(Point(e))
                    if eps < t < L - eps:
                        cuts.append(t)
        if not cuts:
            out.append(s)
            continue
        q = [a] + [tuple(round(x, 6) for x in G.interpolate(t).coords[0]) for t in sorted(set(round(t, 6) for t in cuts))] + [b]
        out += [dict(s, a=list(q[k]), b=list(q[k + 1])) for k in range(len(q) - 1)]
    return out


class Polish:
    def __init__(self, S, Q, log=print):
        self.S, self.R, self.Q, self.log = S, S.R, Q, log
        self.g = S.R.g
        self.padpolys = collections.defaultdict(list)       # (net, layer name) -> pads
        for k, p in enumerate(self.g.pads):
            if p["net"] and p["kind"] != "npth":
                for l in p["layers"]:
                    self.padpolys[(p["net"], self.g.layers[l])].append(p)
        self.moves = []
        self.stat = collections.Counter()   # I126 pass diagnostics
        self.pour0 = None           # fill-model pour score of the start copper (per-move guard)
        import cleanup
        self.C = cleanup.NetCtx(S.R, None)
        self.tee_split = False      # I070b opt-in (set by plns during an lns pass): tidy never splits a net at a T joint

    def tidy(self, route, n):
        """drop dangling copper of net n (exactroute.prune; signal nets also cleanup.py's KiCad-rule trim and fold).
        With tee_split (I070b): if that leaves the net in more islands than before (prune drops a whole segment whose
        far end dangles although another track end / via joins its body, a T joint that pull can create), split the
        net's segments at their T joints and tidy again, so only the overshoot past the joint is dropped."""
        out = self._tidy(route, n)
        if self.tee_split and len(self.S.pads_of.get(n, [])) >= 2 and _sig(route, n) != _sig(out, n):
            a = pull.net_islands(self.R, n, *net_items(route, n))
            if pull.net_islands(self.R, n, *net_items(out, n)) > a:
                ss, vv = net_items(route, n)
                out2 = self._tidy(replace_nets(route, {n: (split_tees(ss, vv), vv)}), n)
                if pull.net_islands(self.R, n, *net_items(out2, n)) <= a:
                    self.stat["tidy tee split"] += 1
                    return out2
                self.stat["tidy tee split failed"] += 1
        return out

    def _tidy(self, route, n):
        import cleanup
        ss, vv = X.prune(self.R, n, *net_items(route, n))
        ss, vv = list(ss), list(vv)
        if n not in self.S.zone and n not in self.Q.pour:
            for _ in range(30):
                ss, vv, ch = cleanup.trim_net(self.C, n, ss, vv)
                ss, ch2 = cleanup.fold_net(self.C, n, ss, vv)
                if not (ch or ch2):
                    break
        return replace_nets(route, {n: (ss, vv)})

    # ---------------------------------------------------------------- legality of one move
    def legal_delta(self, route0, route1, nets):
        box = X.changed_box(route0, route1, nets)
        if box is None:
            return True, "empty"
        v0 = len(X.local_check(self.R, route0, nets, box))
        v1 = len(X.local_check(self.R, route1, nets, box))
        if v1 > v0:
            return False, "viol %d -> %d" % (v0, v1)
        for n in nets:
            if len(self.S.pads_of.get(n, [])) < 2:
                continue
            a = pull.net_islands(self.R, n, *net_items(route0, n))
            b = pull.net_islands(self.R, n, *net_items(route1, n))
            if b > a:
                return False, "%s islands %d -> %d" % (n, a, b)
        if self.pour0 is not None:
            p1 = self.S.pour_score(route1)
            if p1 > self.pour0:
                return False, "pour %d -> %d" % (self.pour0, p1)
        return True, "ok"

    # ---------------------------------------------------------------- local window re-lay
    def defects(self, route, n):
        """seed segments (as (layer, R5 a, R5 b)) of net n's visible defects."""
        segs, vias = net_items(route, n)
        vset = {R5((v["x"], v["y"])) for v in vias}
        out = set()
        by = collections.defaultdict(list)
        for s in segs:
            if _len(s) > 1e-6:
                by[s["layer"]].append(s)
        for L, ss in by.items():
            pads = self.padpolys.get((n, L), [])
            inpad = lambda q: any(p["poly"].covers(Point(q)) for p in pads)
            adj = collections.defaultdict(list)
            for s in ss:
                a, b = R5(s["a"]), R5(s["b"])
                adj[a].append(b); adj[b].append(a)
            bendp = set()
            for q, nb in adj.items():
                if len(nb) == 2 and q not in vset and not inpad(q):
                    t = _turn(nb[0], q, nb[1])
                    if t > 1.0:
                        bendp.add(q)
                        if t > 90.5 or abs(t - 45) > 1.0 and abs(t - 90) > 1.0:      # acute / odd corner
                            out.add((L, q, nb[0])); out.add((L, q, nb[1]))
            for s in ss:
                a, b = R5(s["a"]), R5(s["b"])
                vis = not (inpad(a) and inpad(b))
                if vis and not pull.octi(b[0] - a[0], b[1] - a[1]):
                    out.add((L, a, b))
                if _len(s) < 0.25 and a in bendp and b in bendp:
                    out.add((L, a, b))
                for p in pads:
                    ia, ib = p["poly"].covers(Point(a)), p["poly"].covers(Point(b))
                    if ia == ib:
                        continue
                    c = (p["X"], p["Y"])
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    Ls = math.hypot(dx, dy)
                    d = abs((c[0] - a[0]) * dy - (c[1] - a[1]) * dx) / Ls
                    if d > 0.05:
                        out.add((L, a, b))
        return sorted(out)

    def chain_of(self, route, n, L, a, b):
        """the maximal degree-2 chain of net n on layer L through segment a-b (stops: vias, junctions, ends).
        -> (pts, seg indices into route['segments'])"""
        vset = {R5((v["x"], v["y"])) for v in route["vias"] if v["net"] == n}
        adj = collections.defaultdict(list)
        for k, s in enumerate(route["segments"]):
            if s["net"] == n and s["layer"] == L and _len(s) > 1e-6:
                p, q = R5(s["a"]), R5(s["b"])
                adj[p].append((q, k)); adj[q].append((p, k))
        k0 = next((k for q, k in adj.get(a, []) if q == b), None)
        if k0 is None:
            return None, None
        stop = lambda p: p in vset or len(adj[p]) != 2

        def walk(start, prev, k):
            pts, ks = [], []
            cur = start
            while not stop(cur):
                nxt = [(q, kk) for q, kk in adj[cur] if kk != k]
                if not nxt:
                    break
                q, kk = nxt[0]
                if kk in ks or kk == k0:
                    break
                pts.append(q); ks.append(kk); prev, cur, k = cur, q, kk
            return pts, ks
        fa, ka = walk(a, b, k0)
        fb, kb = walk(b, a, k0)
        pts = fa[::-1] + [a, b] + fb
        ks = ka[::-1] + [k0] + kb
        return pts, ks

    def relay(self, route, n, L, a, b, O):
        """best window re-lay around segment a-b of net n on layer L -> (new route, gain, why) or None."""
        pts, ks = self.chain_of(route, n, L, a, b)
        if pts is None:
            return None
        segs_ch = [route["segments"][k] for k in ks]
        w = segs_ch[0]["w"]
        if any(abs(s["w"] - w) > 1e-9 for s in segs_ch):
            return None
        k = pts.index(a) if pts.index(a) < pts.index(b) else pts.index(b)
        vset = {R5((v["x"], v["y"])) for v in route["vias"] if v["net"] == n}
        deg = collections.Counter()
        for s in route["segments"]:
            if s["net"] == n and s["layer"] == L and _len(s) > 1e-6:
                deg[R5(s["a"])] += 1; deg[R5(s["b"])] += 1
        pads = self.padpolys.get((n, L), [])

        def end_alts(q):
            """alternatives for a window end: itself, or (a dead end inside an own pad) the pad centre"""
            alts = [q]
            if deg[q] == 1 and q not in vset:
                for p in pads:
                    if p["poly"].covers(Point(q)):
                        c = R5((p["X"], p["Y"]))
                        if c != q:
                            alts.append(c)
            return alts
        keyset = set(ks)
        base = [s for j, s in enumerate(route["segments"]) if j not in keyset]
        s0 = self.Q.score(route, [n])
        best = None
        tried = set()
        for i in range(max(0, k - WIN), k + 1):
            for j in range(k + 1, min(len(pts), k + 2 + WIN)):
                for A in (end_alts(pts[i]) if i == 0 else [pts[i]]):
                    for B in (end_alts(pts[j]) if j == len(pts) - 1 else [pts[j]]):
                        cl = pull.candidates(A, B, nslide=6)
                        for P in pads:
                            if P["poly"].covers(Point(B)) and j == len(pts) - 1:
                                cl = cl + pull.pad_tol_cands(A, B, P["poly"], True)
                            if P["poly"].covers(Point(A)) and i == 0:
                                cl = cl + pull.pad_tol_cands(A, B, P["poly"], False)
                        for c in cl:
                            newp = pull.simplify(pts[:i] + list(c) + pts[j + 1:])
                            key = tuple(newp)
                            if key in tried or newp == pull.simplify(pts):
                                continue
                            tried.add(key)
                            if not all(pull.turn_ok(newp[m - 1], newp[m], newp[m + 1]) for m in range(1, len(newp) - 1)):
                                continue
                            if not O.ok(n, L, list(c), w):
                                continue
                            # an end that moved to a pad centre keeps the old in-pad end joined through the pad
                            if not O.ok(n, L, newp, w):
                                continue
                            new_segs = [dict(net=n, layer=L, w=w, a=list(p), b=list(q)) for p, q in zip(newp, newp[1:])
                                        if p != q]
                            cand = dict(segments=base + new_segs, vias=route["vias"])
                            s1 = self.Q.score(cand, [n])
                            if s1 < s0 - EPS_GAIN and (best is None or s1 < best[1]):
                                best = (cand, s1)
        if best is None:
            return None
        cand, s1 = best
        cand = self.tidy(cand, n)
        s1 = self.Q.score(cand, [n])
        if s1 >= s0 - EPS_GAIN:
            return None
        ok, why = self.legal_delta(route, cand, [n])
        if not ok:
            return None
        return cand, s0 - s1, "relay %s %s" % (L, pull.R5(a))

    def pass_local(self, route, nets, deadline):
        O = pull.Obstacles(self.R, route)
        acc = []
        for n in nets:
            if time.time() > deadline:
                self.log("  local: budget out")
                break
            t_net = time.time()
            for rnd in range(6):
                improved = False
                for (L, a, b) in self.defects(route, n):
                    if time.time() > deadline:
                        break
                    if time.time() - t_net > LOCAL_NET_CAP_S:     # I142 guard (see LOCAL_NET_CAP_S)
                        self.stat["local net cap"] += 1
                        break
                    r = self.relay(route, n, L, a, b, O)
                    if r is None:
                        continue
                    cand, gain, why = r
                    acc.append(dict(kind="local", nets=[n], gain=round(gain, 5), why=why,
                                    delta={n: net_items(cand, n)}))
                    route = cand
                    O.route = route
                    O.rebuild_layer(L)
                    improved = True
                    break
                if not improved:
                    break
        return route, acc

    # ---------------------------------------------------------------- rip and reroute
    def reroute_one(self, route, n, w, mode, vc):
        import gridless
        t = dict(segments=[s for s in route["segments"] if s["net"] != n], vias=[v for v in route["vias"] if v["net"] != n])
        pads = self.S.pads_of[n]
        xs = [p["X"] for p in pads]; ys = [p["Y"] for p in pads]
        box = (min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0)
        log = lambda s: None
        try:
            if mode == "gridless":
                sub = netplan_near(routable(self.R, t), n, box, 8.0)
                k0, v0 = len(sub["segments"]), len(sub["vias"])
                ok = gridless.connect(self.R, sub, n, w, box, X.Work(), log, vcost=vc)
                if ok is not True:
                    return None
                ns, nv = sub["segments"][k0:], sub["vias"][v0:]
            else:
                tg = routable(self.R, t)
                tt = dict(segments=list(tg["segments"]), vias=list(tg["vias"]))
                k0, v0 = len(tt["segments"]), len(tt["vias"])
                if X._connect_raster(self.R, tt, n, w, box, X.Work(), log, vcost=vc) is not True:
                    return None
                ns, nv = tt["segments"][k0:], tt["vias"][v0:]
        except MemoryError:
            return None
        cand = dict(segments=t["segments"] + [dict(s, w=w) for s in ns], vias=t["vias"] + list(nv))
        cand = self.tidy(cand, n)
        pull.pull(self.R, cand, log=lambda s: None, nets={n})
        return self.tidy(cand, n)

    def rank_nets(self, route, nets):
        sc = []
        for n in nets:
            t = self.Q.terms(route, [n])
            sc.append((-self.Q.score_t(t), n))
        return [n for _, n in sorted(sc)]

    def pass_reroute(self, route, nets, modes, deadline):
        acc = []
        for n in self.rank_nets(route, nets):
            if time.time() > deadline:
                self.log("  reroute: budget out")
                break
            segs, vias = net_items(route, n)
            ws = {round(s["w"], 6) for s in segs}
            if len(ws) != 1:
                continue
            w = segs[0]["w"]
            s0 = self.Q.score(route, [n])
            best = None
            for mode, vc in modes:
                t0 = time.time()
                cand = self.reroute_one(route, n, w, mode, vc)
                if cand is None:
                    continue
                cand, _ = self.pass_local(cand, [n], min(deadline, time.time() + 60))
                s1 = self.Q.score(cand, [n])
                if s1 < s0 - EPS_GAIN and (best is None or s1 < best[1]):
                    best = (cand, s1, "%s:%g" % (mode, vc))
            if best is None:
                continue
            cand, s1, how = best
            ok, why = self.legal_delta(route, cand, [n])
            if not ok:
                self.log("  reroute %s %s: better (%.4f -> %.4f) but %s" % (n, how, s0, s1, why))
                continue
            t0_, t1_ = self.Q.terms(route, [n]), self.Q.terms(cand, [n])
            self.log("  reroute %s %s: %.4f -> %.4f (vias %d -> %d, L %.1f -> %.1f, bad aim %d -> %d)" % (
                n, how, s0, s1, t0_["vias"], t1_["vias"], t0_["length"], t1_["length"], t0_["bad_aim"], t1_["bad_aim"]))
            acc.append(dict(kind="reroute", nets=[n], gain=round(s0 - s1, 5), why=how, delta={n: net_items(cand, n)}))
            route = cand
        return route, acc

    # ================================================================ I126 move types (opt-in passes)
    def _netpads(self, n):
        return [p for (nn, L), ps in self.padpolys.items() if nn == n for p in ps]

    def connections(self, route, n):
        """the pad-to-pad / junction-to-junction connections of net n: maximal paths through degree-2 points and through
        vias (a via joining one track on each side counts as degree 2).  -> [(seg indices, interior via indices)]"""
        vidx = {R5((v["x"], v["y"])): j for j, v in enumerate(route["vias"]) if v["net"] == n}
        node = lambda L, p: ("v", p) if p in vidx else (L, p)
        adj = collections.defaultdict(list)
        for k, s in enumerate(route["segments"]):
            if s["net"] == n and _len(s) > 1e-6:
                a, b = node(s["layer"], R5(s["a"])), node(s["layer"], R5(s["b"]))
                adj[a].append((b, k)); adj[b].append((a, k))
        pads = self._netpads(n)
        padl = collections.defaultdict(list)
        for (nn, L), ps in self.padpolys.items():
            if nn == n:
                padl[L] += ps
        memo = {}

        def stop(nd):
            if nd not in memo:
                pp = pads if nd[0] == "v" else padl.get(nd[0], [])
                memo[nd] = len(adj[nd]) != 2 or any(p["poly"].covers(Point(nd[1])) for p in pp)
            return memo[nd]
        used, out = set(), []
        for s0 in sorted(adj):
            if not stop(s0):
                continue
            for nb, k in adj[s0]:
                if k in used:
                    continue
                ks, vs, cur, kk = [k], [], nb, k
                while not stop(cur) and len(ks) < 10000:
                    if cur[0] == "v":
                        vs.append(vidx[cur[1]])
                    nxt = [(q, k2) for q, k2 in adj[cur] if k2 != kk]
                    if not nxt or nxt[0][1] in ks:
                        break
                    cur, kk = nxt[0]
                    ks.append(kk)
                used.update(ks)
                out.append((ks, vs))
        return out

    def _reconnect(self, t, n, w, box, mode, vc):
        """re-join net n's islands in t (other nets + n's kept copper) -> new route or None"""
        import gridless
        log = lambda s: None
        try:
            if mode == "gridless":
                sub = netplan_near(routable(self.R, t), n, box, 8.0)
                k0, v0 = len(sub["segments"]), len(sub["vias"])
                if gridless.connect(self.R, sub, n, w, box, X.Work(), log, vcost=vc) is not True:
                    return None
                ns, nv = sub["segments"][k0:], sub["vias"][v0:]
            else:
                tg = routable(self.R, t)
                tt = dict(segments=list(tg["segments"]), vias=list(tg["vias"]))
                k0, v0 = len(tt["segments"]), len(tt["vias"])
                if X._connect_raster(self.R, tt, n, w, box, X.Work(), log, vcost=vc) is not True:
                    return None
                ns, nv = tt["segments"][k0:], tt["vias"][v0:]
        except MemoryError:
            return None
        cand = dict(segments=t["segments"] + [dict(s, w=w) for s in ns], vias=t["vias"] + list(nv))
        cand = self.tidy(cand, n)
        pull.pull(self.R, cand, log=lambda s: None, nets={n})
        return self.tidy(cand, n)

    def conn_one(self, route, n, w, chain, mode, vc):
        """rip one connection (its segments and interior vias) of net n and re-join the net."""
        ks, vs = chain
        kset, vset = set(ks), set(vs)
        t = dict(segments=[s for k, s in enumerate(route["segments"]) if k not in kset],
                 vias=[v for j, v in enumerate(route["vias"]) if j not in vset])
        pts = [q for k in ks for q in (route["segments"][k]["a"], route["segments"][k]["b"])]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        box = (min(xs) - 1.0, min(ys) - 1.0, max(xs) + 1.0, max(ys) + 1.0)
        return self._reconnect(t, n, w, box, mode, vc)

    def _chain_badness(self, route, chain):
        ks, vs = chain
        segs = [route["segments"][k] for k in ks]
        L = sum(_len(s) for s in segs)
        ends = collections.Counter()
        for s in segs:
            ends[R5(s["a"])] += 1; ends[R5(s["b"])] += 1
        e = [p for p, c in ends.items() if c == 1]
        d = math.dist(*e[:2]) if len(e) >= 2 else L
        return 3.0 * len(vs) + max(0.0, L - 1.05 * d) + 0.2 * max(0, len(segs) - 3)

    def pass_conn(self, route, nets, modes, deadline, via_only=False, max_tries=8):
        """I126 single-connection rip-up (via_only: connections holding a via, re-joined at a high via cost, kept
        only when the net loses a via)."""
        acc = []
        tag = "via" if via_only else "conn"
        for n in self.rank_nets(route, nets):
            if time.time() > deadline:
                self.log("  %s: budget out" % tag)
                break
            segs, vias = net_items(route, n)
            if len({round(s["w"], 6) for s in segs}) != 1:
                continue
            if via_only and not vias:
                continue
            if not via_only and len(self.S.pads_of.get(n, [])) < 3:
                continue
            w = segs[0]["w"]
            tried = set()
            for _ in range(max_tries):
                if time.time() > deadline:
                    break
                chs = [c for c in self.connections(route, n) if (c[1] or not via_only)]
                chs = [c for c in chs if self._chain_badness(route, c) > 0.05 or via_only]
                key = lambda c: tuple(sorted({R5(route["segments"][k][e]) for k in c[0] for e in "ab"}))
                chs = [c for c in chs if key(c) not in tried]
                if not chs:
                    break
                c = max(chs, key=lambda c: (self._chain_badness(route, c), key(c)))
                tried.add(key(c))
                s0 = self.Q.score(route, [n])
                nv0 = len(vias)
                best = None
                for mode, vc in modes:
                    cand = self.conn_one(route, n, w, c, mode, vc)
                    if cand is None:
                        self.stat[tag + " no path"] += 1
                        continue
                    cand, _ = self.pass_local(cand, [n], min(deadline, time.time() + 30))
                    if via_only and len(net_items(cand, n)[1]) >= nv0:
                        self.stat[tag + " via kept"] += 1
                        continue
                    s1 = self.Q.score(cand, [n])
                    if s1 >= s0 - EPS_NEW:
                        self.stat[tag + " no gain"] += 1
                    if s1 < s0 - EPS_NEW and (best is None or s1 < best[1]):
                        best = (cand, s1, "%s:%g" % (mode, vc))
                if best is None:
                    continue
                cand, s1, how = best
                ok, why = self.legal_delta(route, cand, [n])
                if not ok:
                    self.log("  %s %s %s: better (%.4f -> %.4f) but %s" % (tag, n, how, s0, s1, why))
                    continue
                t0_, t1_ = self.Q.terms(route, [n]), self.Q.terms(cand, [n])
                self.log("  %s %s %s: %.4f -> %.4f (vias %d -> %d, L %.1f -> %.1f)" % (
                    tag, n, how, s0, s1, t0_["vias"], t1_["vias"], t0_["length"], t1_["length"]))
                acc.append(dict(kind=tag, nets=[n], gain=round(s0 - s1, 5), why=how, delta={n: net_items(cand, n)}))
                route = cand
                vias = net_items(route, n)[1]
        return route, acc

    # ---------------------------------------------------------------- squeeze spreading (segment drag)
    def squeezed_segs(self, route, n):
        """(layer, R5 a, R5 b) of net n's segments that run within 1.1 x clearance of other-net copper / pads."""
        D = 1.1 * self.Q.clr
        out = []
        own = [s for s in route["segments"] if s["net"] == n and _len(s) > 1e-6]
        if not own:
            return out
        xs = [c for s in own for c in (s["a"][0], s["b"][0])]; ys = [c for s in own for c in (s["a"][1], s["b"][1])]
        bx = shapely.box(min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2)
        oth = collections.defaultdict(list)
        for s in route["segments"]:
            if s["net"] != n and bx.intersects(_geom(s)):
                oth[s["layer"]].append(_geom(s).buffer(s["w"] / 2))
        vg = [Point(v["x"], v["y"]).buffer(v["d"] / 2) for v in route["vias"] if v["net"] != n and bx.contains(Point(v["x"], v["y"]))]
        for s in own:
            L = s["layer"]
            g = _geom(s).buffer(s["w"] / 2)
            hit = any(g.distance(q) < D for q in oth[L] + vg)
            if not hit and L in self.Q.padtree:
                hit = any(self.Q.padg[L][j][1] != n for j in self.Q.padtree[L].query(g, predicate="dwithin", distance=D))
            if hit:
                out.append((L, R5(s["a"]), R5(s["b"])))
        return out

    def drag(self, route, n, L, a, b, O, offs=(0.02, 0.04, 0.06, 0.1, 0.15, 0.2, 0.3)):
        """shift one interior segment a-b of net n sideways (its neighbours keep their directions) -> best or None"""
        pts, ks = self.chain_of(route, n, L, a, b)
        if pts is None:
            return None
        segs_ch = [route["segments"][k] for k in ks]
        w = segs_ch[0]["w"]
        if any(abs(s["w"] - w) > 1e-9 for s in segs_ch):
            return None
        i = min(pts.index(a), pts.index(b))
        if i < 1 or i + 2 >= len(pts):
            return None
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        u = (p2[0] - p1[0], p2[1] - p1[1])
        keyset = set(ks)
        base = [s for j, s in enumerate(route["segments"]) if j not in keyset]
        s0 = self.Q.score(route, [n])
        best = None

        def meet(q0, q1, m):
            """point on line q0->q1 that lies on the line through p1 + m with direction u"""
            d = (q1[0] - q0[0], q1[1] - q0[1])
            den = d[0] * u[1] - d[1] * u[0]
            if abs(den) < 1e-12:
                return None
            c = (p1[0] + m[0] - q0[0], p1[1] + m[1] - q0[1])
            t = (c[0] * u[1] - c[1] * u[0]) / den
            if t <= 1e-6:
                return None
            return R5((q0[0] + t * d[0], q0[1] + t * d[1]))
        for dd in offs:
            for m in ((dd, 0.0), (-dd, 0.0), (0.0, dd), (0.0, -dd)):
                if abs(m[0] * u[1] - m[1] * u[0]) < 1e-9:       # moves along the segment's own line
                    continue
                q1, q2 = meet(p0, p1, m), meet(p3, p2, m)
                if q1 is None or q2 is None:
                    continue
                if (q2[0] - q1[0]) * u[0] + (q2[1] - q1[1]) * u[1] <= 1e-6:
                    continue
                newp = pull.simplify(pts[:i] + [q1, q2] + pts[i + 2:])
                if not all(pull.turn_ok(newp[k - 1], newp[k], newp[k + 1]) for k in range(1, len(newp) - 1)):
                    continue
                if not O.ok(n, L, [p0, q1, q2, p3], w):
                    continue
                new_segs = [dict(net=n, layer=L, w=w, a=list(p), b=list(q)) for p, q in zip(newp, newp[1:]) if p != q]
                cand = dict(segments=base + new_segs, vias=route["vias"])
                s1 = self.Q.score(cand, [n])
                if s1 < s0 - EPS_NEW and (best is None or s1 < best[1]):
                    best = (cand, s1, m)
        if best is None:
            return None
        cand = self.tidy(best[0], n)
        s1 = self.Q.score(cand, [n])
        if s1 >= s0 - EPS_NEW:
            return None
        ok, why = self.legal_delta(route, cand, [n])
        if not ok:
            return None
        return cand, s0 - s1, "drag %s %s by %s" % (L, a, best[2])

    def pass_spread(self, route, nets, deadline):
        """I126 squeeze spreading: squeezed segments (and their chain neighbours) are dragged sideways into free space
        when the score (squeeze term vs length / bends) drops."""
        O = pull.Obstacles(self.R, route)
        acc = []
        for n in nets:
            if time.time() > deadline:
                self.log("  spread: budget out")
                break
            if n in self.Q.partner:
                continue
            for rnd in range(8):
                improved = False
                seeds = []
                for (L, a, b) in self.squeezed_segs(route, n):
                    pts, ks = self.chain_of(route, n, L, a, b)
                    if pts is None:
                        continue
                    i = min(pts.index(a), pts.index(b))
                    for j in (i, i - 1, i + 1):
                        if 1 <= j and j + 2 < len(pts) and (L, pts[j], pts[j + 1]) not in seeds:
                            seeds.append((L, pts[j], pts[j + 1]))
                for (L, a, b) in seeds:
                    if time.time() > deadline:
                        break
                    r = self.drag(route, n, L, a, b, O)
                    if r is None:
                        continue
                    cand, gain, why = r
                    acc.append(dict(kind="spread", nets=[n], gain=round(gain, 5), why=why, delta={n: net_items(cand, n)}))
                    route = cand
                    O.route = route
                    O.rebuild_layer(L)
                    improved = True
                    break
                if not improved:
                    break
        return route, acc

    # ---------------------------------------------------------------- bundle re-lay (pnr/corridor.py)
    def bundles(self, route, nets, maxn=6):
        """groups of nets on one layer running parallel (< 2.5 pitches apart, > 1 mm side by side) -> [(layer, nets,
        spine net, overlap mm)]"""
        nets = set(nets)
        by = collections.defaultdict(list)
        for s in route["segments"]:
            if s["net"] in nets and _len(s) > 0.8:
                by[s["layer"]].append(s)
        out = []
        for L in sorted(by):
            ss = by[L]
            tree = shapely.STRtree([_geom(s) for s in ss])
            par = collections.defaultdict(lambda: collections.defaultdict(float))     # net -> net -> overlap mm
            for i, s in enumerate(ss):
                ua = (s["b"][0] - s["a"][0], s["b"][1] - s["a"][1]); La = _len(s)
                ua = (ua[0] / La, ua[1] / La)
                pitch = s["w"] + self.Q.clr
                for j in tree.query(_geom(s), predicate="dwithin", distance=2.5 * pitch + s["w"]):
                    t = ss[j]
                    if j <= i or t["net"] == s["net"]:
                        continue
                    ub = (t["b"][0] - t["a"][0], t["b"][1] - t["a"][1]); Lb = _len(t)
                    if abs(ua[0] * ub[1] - ua[1] * ub[0]) / Lb > 0.01:
                        continue
                    pa = sorted([0.0, La]); pb = sorted([(t["a"][0] - s["a"][0]) * ua[0] + (t["a"][1] - s["a"][1]) * ua[1],
                                                         (t["b"][0] - s["a"][0]) * ua[0] + (t["b"][1] - s["a"][1]) * ua[1]])
                    ov = min(pa[1], pb[1]) - max(pa[0], pb[0])
                    if ov > 0.3:
                        par[s["net"]][t["net"]] += ov; par[t["net"]][s["net"]] += ov
            # union-find on pairs with > 1 mm side by side
            parent = {}
            fnd = lambda x: x if parent.setdefault(x, x) == x else fnd(parent[x])
            for a in sorted(par):
                for b, ov in sorted(par[a].items()):
                    if ov > 1.0:
                        parent[fnd(a)] = fnd(b)
            groups = collections.defaultdict(list)
            for a in sorted(par):
                if any(ov > 1.0 for ov in par[a].values()):
                    groups[fnd(a)].append(a)
            for g in groups.values():
                if 2 <= len(g) <= maxn:
                    spine = max(g, key=lambda a: (sum(par[a][b] for b in g), a))
                    out.append((L, sorted(g), spine, sum(par[spine][b] for b in g)))
        return sorted(out, key=lambda x: -x[3])

    def bundle_spine(self, route, L, g, sn):
        """the spine net's longest chain on L, cut to the stretch where other bundle nets run beside it"""
        import shapely.ops
        segs = [s for s in route["segments"] if s["net"] == sn and s["layer"] == L and _len(s) > 0.8]
        if not segs:
            return None
        s = max(segs, key=_len)
        pts, ks = self.chain_of(route, sn, L, R5(s["a"]), R5(s["b"]))
        if pts is None or len(pts) < 2:
            return None
        line = LineString(pts)
        pr = []
        for t in route["segments"]:
            if t["net"] in g and t["net"] != sn and t["layer"] == L and line.distance(_geom(t)) < 3 * (t["w"] + self.Q.clr):
                pr += [line.project(Point(t["a"])), line.project(Point(t["b"]))]
        if not pr:
            return None
        a, b = max(min(pr), 0.3), min(max(pr), line.length - 0.3)
        if b - a < 1.0:
            return None
        sub = shapely.ops.substring(line, a, b)
        sp = [R5(p) for p in sub.coords]
        if not all(pull.octi(q[0] - p[0], q[1] - p[1]) for p, q in zip(sp, sp[1:])):
            return None
        return sp

    def pass_bundle(self, route, nets, deadline, max_bundles=12):
        """I126 bundle re-lay: parallel bundles re-laid as one corridor (pnr/corridor.py: evenly spaced lanes, fans to
        the old copper at both ends; viarow joins when an end changes layer)."""
        import corridor
        acc = []
        done = set()
        for (L, g, sn, ov) in self.bundles(route, nets)[:max_bundles]:
            if time.time() > deadline:
                self.log("  bundle: budget out")
                break
            if (L, tuple(g)) in done:
                continue
            done.add((L, tuple(g)))
            sp = self.bundle_spine(route, L, g, sn)
            if sp is None:
                continue
            s0 = self.Q.score(route, g)
            best = None
            for mfac in (0.15, 0.4):
                spec = dict(nets=g, layer=L, spine=sp, start="copper", end="copper", order="auto", rip="layer",
                            fit=True, margin=round(mfac * self.Q.clr, 4))
                try:
                    cand, rep, P = corridor.apply(self.R, copy.deepcopy(route), spec, log=None)
                except Exception as e:          # noqa: BLE001  (a corridor that cannot be laid is just no move)
                    self.log("  bundle %s %s: %s" % (L, ",".join(g), str(e)[:80]))
                    continue
                if getattr(P, "fails", None):
                    continue
                for n in g:
                    cand = self.tidy(cand, n)
                    segs_n = net_items(cand, n)[0]
                    isl = [I for I in X.islands(self.R, n, *net_items(cand, n)) if I.pads]
                    if len(isl) > 1 and segs_n:         # a fan that left the net split: re-join with the exact engine
                        pts = [q for s in segs_n for q in (s["a"], s["b"])]
                        bx = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
                        cand = self._reconnect(cand, n, segs_n[0]["w"], bx, "raster", 3.0) or cand
                pull.pull(self.R, cand, log=lambda s: None, nets=set(g))
                for n in g:
                    cand = self.tidy(cand, n)
                if any(len({round(s["w"], 6) for s in net_items(cand, n)[0]}) > 1 for n in g):
                    continue
                s1 = self.Q.score(cand, g)
                if s1 < s0 - EPS_NEW and (best is None or s1 < best[1]):
                    best = (cand, s1, mfac)
            if best is None:
                continue
            cand, s1, mfac = best
            ok, why = self.legal_delta(route, cand, g)
            if not ok:
                self.log("  bundle %s %s: better (%.4f -> %.4f) but %s" % (L, ",".join(g), s0, s1, why))
                continue
            self.log("  bundle %s %s margin %.2f clr: %.4f -> %.4f" % (L, ",".join(g), mfac, s0, s1))
            acc.append(dict(kind="bundle", nets=list(g), gain=round(s0 - s1, 5), why="corridor %s m%.2f" % (L, mfac),
                            delta={n: net_items(cand, n) for n in g}))
            route = cand
        return route, acc


VIA_MODES = (("raster", 60.0), ("gridless", 60.0))
EPS_NEW = 1e-3         # I126 moves: minimum net-score gain (no churn for 1e-5 gains)


def _turn(p0, p1, p2):
    """direction change (degrees) at p1."""
    a1 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a2 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    d = abs(math.degrees(a2 - a1)) % 360
    return min(d, 360 - d)


def netplan_near(cur, n, box, pad):
    B = shapely.box(*box).buffer(pad)
    return dict(segments=[s for s in cur["segments"] if s["net"] == n or B.intersects(_geom(s))],
                vias=[v for v in cur["vias"] if v["net"] == n or B.contains(Point(v["x"], v["y"]))])


# ------------------------------------------------------------------------------------------------ board gate
class Gate:
    """board-level gate: exact judge no worse than the start, pour guard, KiCad legal."""

    def __init__(self, S, start, out_dir, kicad=True, log=print):
        self.S, self.start, self.out, self.kicad, self.log = S, start, out_dir, kicad, log
        self.j0 = S.judge(start)
        self.p0 = S.pour_score(start)
        self.n_kicad = 0
        self.last = {}
        self.dang0 = None           # KiCad dangling track / via warnings of the start copper (may not grow)
        self.zone_merge = False     # with zone_guard: also accept fewer islands in a zone whose area did not shrink
        self.zone_guard = False     # I067 opt-in: KiCad zone fill islands per zone / layer unchanged, area loss bounded
        self.zone0 = None
        self.ZONE_LOSS_MM2 = 5.0

    def ok(self, route):
        S = self.S
        j = S.judge(route)
        if len(j["viol"]) > len(self.j0["viol"]) or sum(j["opens"].values()) > sum(self.j0["opens"].values()):
            return False, "exact %s" % S.line(j)
        p = S.pour_score(route)
        if p > self.p0:
            return False, "pour %d -> %d" % (self.p0, p)
        if not self.kicad:
            return True, "exact+pour ok (KiCad skipped)"
        import checkpoint
        od = os.path.join(self.out, "kicad")
        os.makedirs(od, exist_ok=True)
        rj = os.path.join(od, "route.json")
        json.dump(dict(segments=route["segments"], vias=route["vias"]), open(rj, "w"))
        t = time.time()
        d, sd = checkpoint.kicad_judge(S.board, rj, od, S.human, lambda s: None)
        self.n_kicad += 1
        dang = sum(1 for v in d["violations"] if v["type"] in ("track_dangling", "via_dangling"))
        if self.dang0 is None:
            self.dang0 = dang
        self.last = dict(sd, dangling=dang)
        why = "KiCad errors %d %s unconnected %d parity_new %d dangling %d (%.0fs)" % (
            sd["errors"], sd["errors_by_type"], sd["unconnected"], sd["parity_new"], dang, time.time() - t)
        zok = True
        if self.zone_guard:
            zs = zone_stats(S.board, od)
            if self.zone0 is None:
                self.zone0 = zs
            bad = []
            for k in sorted(set(self.zone0) | set(zs)):
                i0, a0 = self.zone0.get(k, (0, 0.0)); i1, a1 = zs.get(k, (0, 0.0))
                merge = self.zone_merge and i1 < i0 and a1 >= a0      # pieces joined, no area lost (owner OK 12-11)
                if (i1 != i0 and not merge) or a1 < a0 - self.ZONE_LOSS_MM2:
                    bad.append("%s islands %d->%d area %.1f->%.1f" % (k, i0, i1, a0, a1))
            zok = not bad
            why += " zones %s" % ("ok" if zok else bad)
        return bool(sd["legal"]) and dang <= self.dang0 and zok, why

    def filter(self, base, moves):
        """keep the longest legal prefix sequence of moves (bisecting failures). -> (route, kept moves)"""
        def apply(ms):
            r = base
            for m in ms:
                r = replace_nets(r, m["delta"])
            return r
        kept, rest = [], list(moves)
        while rest:
            ok, why = self.ok(apply(kept + rest))
            self.log("  gate %d+%d moves: %s %s" % (len(kept), len(rest), "OK" if ok else "FAIL", why))
            if ok:
                kept += rest
                break
            lo, hi = 0, len(rest)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                ok2, why2 = self.ok(apply(kept + rest[:mid]))
                self.log("    bisect %d: %s %s" % (len(kept) + mid, "OK" if ok2 else "FAIL", why2))
                if ok2:
                    lo = mid
                else:
                    hi = mid
            kept += rest[:lo]
            self.log("  gate: dropped move %s %s" % (rest[lo]["nets"], rest[lo]["why"]))
            rest = rest[lo + 1:]
        return apply(kept), kept


def zone_stats(board, od):
    """I067 zone guard: {(net, layer, priority): (filled islands, area mm2)} of the KiCad-filled board in od/board."""
    import subprocess
    import flow
    man = paths.manifest_entry(board)
    pcb = os.path.join(od, "board", man["pcb"])
    zone_stats.n = getattr(zone_stats, "n", 0) + 1
    fn = os.path.join(od, "zones_%d.json" % zone_stats.n)      # a fresh name per call (Windows file locks)
    for _ in range(3):
        try:   # timeout: a KiCad assert dialog once hung this call for hours (test board S, 2026-12-11)
            subprocess.run([paths.kicad_python(),
                            os.path.join(HERE, "kicad", "zonestats.py"), pcb, fn],
                           capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            pass
        if os.path.exists(fn):
            break
        time.sleep(2)
    out = {}
    for z in json.load(open(fn)):
        k = "%s/%s/%s" % (z["net"], z["layer"], z["prio"])
        i, a = out.get(k, (0, 0.0))
        out[k] = (i + z["islands"], a + z["area_mm2"])
    try:
        os.remove(fn)
    except OSError:
        pass
    return out


# ------------------------------------------------------------------------------------------------ driver
def board_metrics(bd, route, drc, hd, su):
    b = dict(bd, tracks=[dict(s) for s in route["segments"]], vias=[dict(v, top="F.Cu", bot="B.Cu") for v in route["vias"]], arcs=[])
    return compute.compute(b, drc, hd, su)


SB_KEYS = [("length mm", ("efficiency", "length_mm")), ("vias", ("efficiency", "vias")),
           ("detour p90", ("efficiency", "detour_p90")), ("bends/m", ("aesthetics", "bends_per_m")),
           ("jogs", ("aesthetics", "jogs")), ("bad entry %", ("aesthetics", "pad_entry_bad_share")),
           ("non-octo %", ("aesthetics", "non_octilinear_share")), ("squeezed %", ("dfm", "squeezed_share")),
           ("pwr margin", ("power", "min_margin"))]


def sb_row(m):
    out = {}
    for lab, p in SB_KEYS:
        v = m
        for k in p:
            v = v.get(k) if isinstance(v, dict) else None
        out[lab] = v
    return out


def run(board, route_fn, setup_fn, out, routed=None, drc_fn=None, passes=("local", "reroute", "local"),
        modes=(("raster", 3.0), ("raster", 12.0), ("gridless", 3.0), ("gridless", 12.0)), budget_min=120.0,
        kicad=True, name=None, log=print, eq_cap=None, zone_guard=False, zone_merge=False, lns_min=20.0, lns_seed=0, lns_pour_pen=0.0):
    import session as SS
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    deadline = t_start + 60 * budget_min
    S = SS.Session()
    log(S.load(route_fn, name=name or "qp_" + board, board=board, setup=setup_fn).splitlines()[0])
    S.strict = True
    rd = os.path.dirname(os.path.abspath(route_fn))
    routed = routed or os.path.join(rd, "routed.json")
    bd = json.load(open(routed)) if os.path.exists(routed) else json.load(open(paths.extract_json(board)))
    hd = S.human
    drc_fn = drc_fn or os.path.join(rd, "drc.json")
    drc0 = json.load(open(drc_fn)) if os.path.exists(drc_fn) else None
    H = compute.compute(json.load(open(paths.extract_json(board))), hd, hd, S.su)
    Q = Quality(bd, H, S.su)
    P = Polish(S, Q, log)
    start = dict(segments=S.cur["segments"], vias=S.cur["vias"])
    m0 = board_metrics(bd, start, drc0, hd, S.su)
    q0 = compute.quality_score(m0, H)[0]
    allnets = sorted({s["net"] for s in start["segments"] if s["net"]})
    sig = [n for n in allnets if n not in Q.pour and n not in S.zone and len(S.pads_of.get(n, [])) >= 2]
    rer = [n for n in sig if n not in Q.partner]
    score0 = sum(Q.score(start, [n]) for n in allnets)
    log("start: Q %.3f, polish score %.3f, %d nets (%d signal, %d reroutable)" % (q0, score0, len(allnets), len(sig), len(rer)))
    gate = Gate(S, start, out, kicad=kicad, log=log)
    gate.zone_guard = zone_guard
    gate.zone_merge = zone_merge
    P.pour0 = gate.p0
    if kicad:
        ok, why = gate.ok(start)
        log("start KiCad: %s %s" % (ok, why))
        if not ok:
            raise SystemExit("input copper is not KiCad-legal: %s" % why)
    route = start
    kept_all, rep = [], []
    for ps in passes:
        t = time.time()
        if time.time() > deadline:
            break
        if ps == "local":
            new, acc = P.pass_local(route, allnets, deadline)
        elif ps == "reroute":
            new, acc = P.pass_reroute(route, rer, list(modes), deadline)
        elif ps == "conn":                  # I126 opt-in passes from here
            new, acc = P.pass_conn(route, rer, list(modes), deadline)
        elif ps == "via":
            new, acc = P.pass_conn(route, rer, list(VIA_MODES), deadline, via_only=True)
        elif ps == "spread":
            new, acc = P.pass_spread(route, sig, deadline)
        elif ps == "bundle":
            new, acc = P.pass_bundle(route, rer, deadline)
        elif ps == "lns":                   # I070 opt-in: Pareto LNS (pnr/plns.py)
            import plns
            nlns = sum(1 for r_ in rep if r_["pass_"] == "lns")
            bq = lambda r_: compute.quality_score(board_metrics(bd, r_, drc0, hd, S.su), H)[0]
            new, acc = plns.pass_lns(P, route, rer, list(modes), min(deadline, time.time() + 60 * lns_min), log, bq,
                                     seed=lns_seed + nlns, gate_fn=gate.ok if kicad else None, zone_guard=zone_guard,
                                     pour_pen=lns_pour_pen)
        elif ps == "eqspace":               # I067 opt-in: spacing equalisation LP (pnr/eqspace.py)
            import eqspace
            new, acc = eqspace.pass_eqspace(P, route, sig, deadline, cap=eq_cap, log=log)
        else:
            raise ValueError(ps)
        sc_new = sum(Q.score(new, [n]) for n in allnets)
        log("pass %s: %d moves, score %.3f -> %.3f (%.0fs)" % (ps, len(acc), sum(Q.score(route, [n]) for n in allnets), sc_new, time.time() - t))
        if acc:
            route2, kept = gate.filter(route, acc)
        else:
            route2, kept = route, []
        sc2 = sum(Q.score(route2, [n]) for n in allnets)
        rep.append(dict(pass_=ps, proposed=len(acc), kept=len(kept), score=round(sc2, 4), t=round(time.time() - t)))
        log("pass %s gated: %d of %d moves kept, score %.3f" % (ps, len(kept), len(acc), sc2))
        if P.stat:
            log("  stats %s" % dict(sorted(P.stat.items())))
        route = route2
        kept_all += [dict(pass_=ps, **{k: v for k, v in m.items() if k != "delta"}) for m in kept]
        # I142 guard: checkpoint the gated copper after every pass (a crash / timeout kill no longer loses the run)
        json.dump(dict(segments=route["segments"], vias=route["vias"]), open(os.path.join(out, "route_partial.json"), "w"))
    # final judge
    json.dump(dict(segments=route["segments"], vias=route["vias"]), open(os.path.join(out, "route.json"), "w"))
    final = dict(legal=None)
    drc1 = None
    if kicad:
        ok, why = gate.ok(route)
        final = dict(gate.last, ok=ok, why=why)
        drc1 = json.load(open(os.path.join(out, "kicad", "drc.json")))
        log("final KiCad: %s" % why)
    m1 = board_metrics(bd, route, drc1, hd, S.su)
    q1 = compute.quality_score(m1, H)[0]
    j1 = S.judge(route)
    score1 = sum(Q.score(route, [n]) for n in allnets)
    rpt = dict(board=board, src=os.path.abspath(route_fn), Q_before=q0, Q_after=q1, Q_human=compute.quality_score(H, H)[0],
               polish_before=round(score0, 4), polish_after=round(score1, 4),
               terms_before=compute.q_terms(m0, H), terms_after=compute.q_terms(m1, H), terms_human=compute.q_terms(H),
               sb_before=sb_row(m0), sb_after=sb_row(m1), sb_human=sb_row(H),
               exact_after=S.line(j1), kicad_final=final, kicad_runs=gate.n_kicad, passes=rep,
               moves=len(kept_all), t_s=round(time.time() - t_start), lns=getattr(P, "lns_info", None))
    json.dump(kept_all, open(os.path.join(out, "moves.json"), "w"), indent=1)
    json.dump(rpt, open(os.path.join(out, "report.json"), "w"), indent=1, default=str)
    import shutil
    shutil.rmtree(os.path.join(out, "kicad", "board"), ignore_errors=True)
    log("done: Q %.3f -> %.3f (human %.3f), polish %.3f -> %.3f, %d moves, %s, %.0fs" % (
        q0, q1, rpt["Q_human"], score0, score1, len(kept_all), S.line(j1), time.time() - t_start))
    return rpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("route"); ap.add_argument("setup"); ap.add_argument("out")
    ap.add_argument("--routed"); ap.add_argument("--drc")
    ap.add_argument("--passes", default="local,reroute,local")
    ap.add_argument("--modes", default="raster:3,raster:12,gridless:3,gridless:12")
    ap.add_argument("--budget-min", type=float, default=120.0)
    ap.add_argument("--no-kicad", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--eq-cap", help="eqspace pass (I067): slack target above clearance, mm, or '<k>x' = k x clearance "
                                     "(default 0.5x)")
    ap.add_argument("--zone-guard", action="store_true", help="I067: per-pass KiCad gate also requires every zone's "
                    "filled island count unchanged and area loss <= 5 mm2 (zone fill seen by KiCad, not only DRC)")
    ap.add_argument("--zone-merge", action="store_true", help="with --zone-guard: a zone may end with fewer islands "
                    "(pieces joined) when its filled area did not shrink")
    ap.add_argument("--lns-min", type=float, default=20.0, help="I070 lns pass: minutes per epoch (pass)")
    ap.add_argument("--lns-seed", type=int, default=0)
    ap.add_argument("--lns-pour-pen", type=float, default=0.0, help="I070 lns: pour-aware repair, raster cost per mm "
                    "inside zone fills (0 = off; gridless repairs then become raster)")
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        import subprocess
        sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))
    modes = [(m.split(":")[0], float(m.split(":")[1])) for m in a.modes.split(",") if m]
    os.makedirs(a.out, exist_ok=True)
    lf = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        lf.write(s + "\n"); lf.flush()
    run(a.board, a.route, a.setup, a.out, routed=a.routed, drc_fn=a.drc, passes=a.passes.split(","), modes=modes,
        budget_min=a.budget_min, kicad=not a.no_kicad, name=a.name, log=log, eq_cap=a.eq_cap, zone_guard=a.zone_guard, zone_merge=a.zone_merge,
        lns_min=a.lns_min, lns_seed=a.lns_seed, lns_pour_pen=a.lns_pour_pen)


if __name__ == "__main__":
    main()
