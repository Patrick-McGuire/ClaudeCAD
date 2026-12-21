"""I094: "agent tactics" rip-up router (WindowBench solver) = I027 simple_ripup + the I083 agent-router's tactics.

simple_ripup (solvers/simple_ripup.py) is unchanged; this module re-runs its loop with a richer `route` step and a
blocker swap.  Every tactic places only copper that an exact checker (`Exact`, the judge's geomcheck rules
replicated per item: clearances incl. local overrides, the fp_exit_base_clr pin-exit rule, diff-pair gap, hole
clearance, hole-to-hole, edge, keepouts, mask openings, region) accepts, and each placed net is re-checked with
geomcheck itself before it is kept, so violations stay 0 by construction.

route(n) stages (the first that joins all of n's islands wins):
  T1  exact shortcuts: between the nearest terminal points of two islands (pad centres, port / track ends, vias) the
      straight leg and the two 45-degree doglegs, then the 3-leg "exit + dogleg" patterns (a straight exit of length
      s in one of 8 directions, then the two doglegs to the other end; s scanned upward, the first legal one is
      taken: the tightest, so consecutive nets of a bus stack into a parallel 45-degree staircase at exact pitch).
  T4b diff pair: if n's partner (name ending +/- or P/N) is routed, its window copper offset by w + gap on either
      side, joined to n's terminals by T1 legs.
  T0  the gridless engine (= simple_ripup's route).
  T2  exact pin exits: for every own pad, straight stubs from the pad centre in 8 directions up to the first point
      that lies in the engine's free space, kept if the judge's rules accept them (the engine's free space misses
      exits the judge accepts, e.g. the fp_exit_base_clr pin exits on test board S); the engine then starts from the
      stub ends; unused stubs are pruned.
  T5  via-in-own-pad: a via at (or near) the centre of each own SMD pad where the judge accepts it (the engine's
      via region forbids own pads), seeded as island copper; unused seeds are dropped.
Ordering:
  T3  bus fan-out: nets with one pad each on the same part and one port each are a bus; they are routed
      consecutively, innermost (the end of the row the bus turns towards) first, so the T1 staircase stacks outward.
  T4a corridor / pair: a diff pair is routed consecutively (the T4b offset applies to the second).
Rip-up:
  T6  blocker swap: a net that fails is tried with one routed neighbour removed at a time (nearest first); if it then
      routes and the removed net re-routes around it, both are kept (the blocker moves, the failing net is not the
      one that detours).  Then simple_ripup's soft blocker search / history / tabu as before.
"""
import collections, math, os, sys, time

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wb  # noqa: E402
from solvers import baseline  # noqa: E402
from solvers.baseline import _net_span  # noqa: E402
from solvers.simple_ripup import _Confined, _trim_out, _conflict, _conflict_items  # noqa: E402

SOFT, HIST, SEED_STEP, RIP_MAX, STEPS_MAX = 4.0, 2.0, 0.3, 6, 400      # = simple_ripup
SWAP_K = 2          # T6: routed neighbours tried as the single blocker
S_STEP = 0.05       # T1: exit-length coarse scan step (mm); a hit is refined at S_FINE
S_FINE = 0.005
PAT_S = 2.0         # T1: time cap (s) per patterns() call
S_MAX = 2.5         # T1: longest exit (mm)
STUB_MAX = 1.2      # T2: longest pin-exit stub (mm)
STUB_STEP = 0.005
PAIRS_MAX = 3       # T1: terminal pairs tried per join
LOG = print if os.environ.get("I094_LOG") else None
# I094 follow-up switches (module globals; solve_followup sets them, the I094 entry points keep the old behaviour)
ALL_PAIRS = False   # T7: partial joins between any two islands, not only from the largest one
BUS_MIN = 2         # T3: smallest bus group (follow-up: 3)
KEEP_BEST = False   # per net: the better (length + VIA_MM per via) of the engine path and the pattern / offset path
VIA_MM = 1.0
PAIR_PEN = 4.0      # T8: soft-cost factor of a routed pair net in another net's blocker search (pairs are ripped last)
T7_CAP = 10.0       # follow-up: time cap (s) per partial-join call (all-pairs joins can try many hopeless pairs)
SEED_PAIR = 0.15    # T8: seed-node step for pair nets (the zero-slack via spot needs seed nodes, I012 follow-up)
DIRS = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
DIRS = [(round(x, 12), round(y, 12)) for x, y in DIRS]


# ------------------------------------------------------------------------------------------------ exact checker
class Exact:
    """judge-exact legality of new copper of `net` (track width w, the router's via) against `others` (all other
    nets' copper), the board's pads / holes / edge / keepouts / mask openings, and the window region.
    Per item two required centre distances are precomputed: req_t (from a track centreline of ours on a shared
    layer) and req_v (from a via centre of ours)."""

    def __init__(self, win, others, net, strict=False):
        import geomcheck
        R = win.R; g = R.g
        self.win, self.R, self.net = win, R, net
        self.w = w = win.widths[net]
        self.eps = float(R.su.get("drc_epsilon", 2e-4)) * 0.5
        self.L = list(g.layers)
        NL = len(self.L)
        ALL = (1 << NL) - 1
        VD, VDR, HC, H2H = R.VIA_D, R.VIA_DRILL, R.HOLE_CLR, R.H2H
        cn = R.clr(net)
        pc = {} if strict else geomcheck.pair_clearances(R)
        tr = bool(getattr(R, "TRUE", False))
        self.fpx = bool(R.su.get("fp_exit_base_clr")) and not strict
        marg = 1e-3 if strict else 0.0
        box = shapely.box(*win.region_box).buffer(2.0)
        G, LM, RT, RV, ALT, REF = [], [], [], [], [], []

        def add(geom, lm, rt, rv, alt=None, ref=None):
            G.append(geom); LM.append(lm); RT.append(rt + marg); RV.append(rv + marg)
            ALT.append(alt if alt is None else alt + marg); REF.append(ref)
        for s in others["segments"]:
            if s["net"] == net:
                continue
            Gs = wb.seg_geom(s)
            if not box.intersects(Gs):
                continue
            lim = max(cn, R.clr(s["net"]))
            pv = pc.get(frozenset((net, s["net"])))
            if pv is not None:
                lim = min(lim, pv)
            r2 = s["w"] / 2
            add(Gs, 1 << self.L.index(s["layer"]), r2 + lim + w / 2, r2 + max(VD / 2 + lim, VDR / 2 + HC))
        for v in others["vias"]:
            if v["net"] == net:
                continue
            P_ = Point(v["x"], v["y"])
            if not box.intersects(P_):
                continue
            lim = max(cn, R.clr(v["net"]))
            pv = pc.get(frozenset((net, v["net"])))
            if pv is not None:
                lim = min(lim, pv)
            d2, h2 = v["d"] / 2, v["drill"] / 2
            add(P_, ALL, w / 2 + max(d2 + lim, h2 + HC),
                max(VD / 2 + d2 + lim, VDR / 2 + d2 + HC, VD / 2 + h2 + HC, VDR / 2 + h2 + H2H))
        self.own_pads = []
        for p in g.pads:
            if p["kind"] == "npth" or not p["layers"] or not box.intersects(p["poly"]):
                continue
            if p["net"] == net:
                self.own_pads.append(p)
                if p["kind"] == "pth" and p.get("drill", 0) > 0:      # our via drill keeps hole-to-hole to it
                    add(Point(p["X"], p["Y"]), 0, -1.0, VDR / 2 + p["drill"] / 2 + H2H)
                continue
            if "core" in p:
                pg, r2 = p["core"], p["core_r"]
                ae = geomcheck.PAD_ARC_ERR if p.get("arc_err") is None else p["arc_err"]
            else:
                pg, r2, ae = p["poly"], 0.0, geomcheck.PAD_ARC_ERR
            cl2 = max(R.clr(p["net"]), p.get("cfl") or 0.0, p.get("mask_exp") or 0.0) + ae
            lim = max(cn, cl2)
            alt = None
            ovr = tr and p.get("ovr") is not None
            if ovr:
                lim = max(p["ovr"], p.get("mask_exp") or 0.0) + geomcheck._ae(p)
            elif self.fpx:
                alt = max(R.CLR, p.get("cfl") or 0.0, p.get("mask_exp") or 0.0) + geomcheck._ae(p)
            if pc and not ovr:
                pv = pc.get(frozenset((net, p["net"])))
                if pv is not None:
                    lim = min(lim, max(pv, p.get("mask_exp") or 0.0) + geomcheck._ae(p))
                    alt = None if alt is None else min(alt, lim)
            lm = 0
            for l in p["layers"]:
                if l < NL:
                    lm |= 1 << l
            add(pg, lm, r2 + lim + w / 2, r2 + max(VD / 2 + lim, VDR / 2 + HC),
                None if alt is None else r2 + alt + w / 2, p["ref"])
            if p["kind"] == "pth" and p.get("drill", 0) > 0:
                add(Point(p["X"], p["Y"]), 0, -1.0, VDR / 2 + p["drill"] / 2 + H2H)
        for h in g.holes:
            H = g.hole_geom(h)
            if not box.intersects(H.buffer(h[2])):
                continue
            add(H, ALL, h[2] + w / 2 + HC, h[2] + VD / 2 + HC)
        # mask openings / keepouts (track: layer; via: all)
        nid = R.netid.get(net)
        for poly, l, allowed in getattr(R, "mask_keep", []):
            if nid != allowed and box.intersects(poly):
                add(poly, 1 << l, w / 2, VD / 2)
        self.rules = []
        from grid import mkpoly
        for z in g.bd["zones"]:
            if not z.get("rule_area"):
                continue
            poly = mkpoly(z["outline"])
            if poly is None or not box.intersects(poly):
                continue
            lm = 0
            for Ln in z["layers"]:
                if Ln in self.L:
                    lm |= 1 << self.L.index(Ln)
            add(poly, lm if z.get("no_tracks") else 0, w / 2 if z.get("no_tracks") else -1.0,
                VD / 2 if z.get("no_vias") else -1.0)
        self.G = np.array(G, dtype=object)
        self.LM = np.array(LM, dtype=np.int64)
        self.RT = np.array(RT); self.RV = np.array(RV)
        self.ALT = np.array([np.nan if a is None else a for a in ALT])
        self.REF = REF
        self.tree = shapely.STRtree(self.G) if len(G) else None
        self.rt_max = float(max([0.0] + list(self.RT))) + 1e-3
        self.rv_max = float(max([0.0] + list(self.RV))) + 1e-3
        self.reg = win.region.buffer(1e-7)
        shapely.prepare(self.reg)
        self.outline = g.outline
        self.bnd = g.outline.boundary
        self.E = (R.edge_net.get(net, R.EDGE) if getattr(R, "edge_net", None) else R.EDGE)
        self.own_by_ref = collections.defaultdict(list)
        for p in self.own_pads:
            self.own_by_ref[p["ref"]].append(p["poly"])
        self.VD = VD

    def track(self, layer, pts):
        """polyline pts on layer (name or index) legal?"""
        li = layer if isinstance(layer, int) else self.L.index(layer)
        for a, b in zip(pts, pts[1:]):
            if not self.seg(li, a, b):
                return False
        return True

    def seg(self, li, a, b):
        Gs = LineString([a, b]) if (a[0], a[1]) != (b[0], b[1]) else Point(a)
        if not self.reg.covers(Gs):
            return False
        if self.bnd.distance(Gs) < self.E + self.w / 2 - self.eps or not self.outline.contains(Gs.centroid):
            return False
        if self.tree is None:
            return True
        idx = self.tree.query(Gs, predicate="dwithin", distance=self.rt_max)
        if not len(idx):
            return True
        idx = idx[(self.LM[idx] >> li) & 1 == 1]
        if not len(idx):
            return True
        d = shapely.distance(Gs, self.G[idx])
        bad = d < self.RT[idx] - self.eps
        if not bad.any():
            return True
        if not self.fpx:
            return False
        for k in np.nonzero(bad)[0]:
            j = idx[k]
            alt = self.ALT[j]
            if np.isnan(alt) or d[k] < alt - self.eps:
                return False
            if not any(P.intersects(Gs) for P in self.own_by_ref.get(self.REF[j], ())):
                return False
        return True

    def via(self, p):
        P_ = Point(p)
        if not self.reg.covers(P_):
            return False
        if self.bnd.distance(P_) < self.E + self.VD / 2 - self.eps or not self.outline.contains(P_):
            return False
        if self.tree is None:
            return True
        idx = self.tree.query(P_, predicate="dwithin", distance=self.rv_max)
        if not len(idx):
            return True
        d = shapely.distance(P_, self.G[idx])
        return not (d < self.RV[idx] - self.eps).any()


def judge_new_ok(win, others, n, segs, vias):
    """geomcheck itself on (others without n) + the new copper of n: no violation involving n."""
    import geomcheck
    if not segs and not vias:
        return True
    gs = [wb.seg_geom(s) for s in segs] + [Point(v["x"], v["y"]) for v in vias]
    bx = shapely.union_all(gs).envelope.buffer(win.R.CLR_MAX + 2.0)
    sub = dict(segments=[s for s in others["segments"] if s["net"] != n and bx.intersects(wb.seg_geom(s))] + list(segs),
               vias=[v for v in others["vias"] if v["net"] != n and bx.intersects(Point(v["x"], v["y"]))] + list(vias))
    return not any(n in (q[0], q[1]) for q in geomcheck.check(win.R, sub))


# ------------------------------------------------------------------------------------------------ geometry helpers
def _dogs(a, b):
    """the straight leg and both octilinear doglegs a -> b (polylines)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    m = min(abs(dx), abs(dy))
    out = [[a, b]]
    if m > 1e-9 and abs(abs(dx) - abs(dy)) > 1e-9:
        c1 = (a[0] + math.copysign(m, dx), a[1] + math.copysign(m, dy))
        c2 = (b[0] - math.copysign(m, dx), b[1] - math.copysign(m, dy))
        out += [[a, c1, b], [a, c2, b]]
    elif m <= 1e-9 or abs(abs(dx) - abs(dy)) <= 1e-9:
        pass
    return out


def _straight_ok(a, b):
    """octilinear (or very short) straight leg."""
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    return dx < 1e-6 or dy < 1e-6 or abs(dx - dy) < 1e-6 or math.hypot(dx, dy) < 0.05


def _r6(p):
    return (round(p[0], 6), round(p[1], 6))


def _mk_segs(n, w, layer, pts):
    out = []
    pts = [_r6(p) for p in pts]
    # drop collinear middle points
    q = [pts[0]]
    for p in pts[1:]:
        if p == q[-1]:
            continue
        if len(q) >= 2:
            a, b = q[-2], q[-1]
            if abs((b[0] - a[0]) * (p[1] - b[1]) - (b[1] - a[1]) * (p[0] - b[0])) < 1e-12 and \
                    (b[0] - a[0]) * (p[0] - b[0]) + (b[1] - a[1]) * (p[1] - b[1]) > 0:
                q[-1] = p; continue
        q.append(p)
    for a, b in zip(q, q[1:]):
        out.append(dict(net=n, layer=layer, w=w, a=list(a), b=list(b)))
    return out


# ------------------------------------------------------------------------------------------------ the solver
class Tactics:
    def __init__(self, win):
        import exactroute as X
        self.X = X
        self.win = win
        self.R = win.R
        self.L = list(self.R.g.layers)
        self.stats = collections.Counter()
        self.pair = {}
        self.bus_from = {}          # T3: bus net -> its start-row point (the exit scan starts on that side)
        import geomcheck
        nets = set(win.nets)
        for n in win.nets:
            base, pol = geomcheck._dp_suffix(n)
            if base is None:
                continue
            other = {"+": "-", "-": "+", "P": "N", "N": "P"}[pol]
            if base + other in nets:
                self.pair[n] = base + other

    # ---- terminals
    def islands(self, n, cur):
        """n's islands that touch the region, with their terminal points [(layer index set, (x, y))]."""
        X = self.X
        win = self.win
        reg = win.region
        segs = [s for s in cur["segments"] if s["net"] == n]
        vias = [v for v in cur["vias"] if v["net"] == n]
        out = []
        for I in X.islands(self.R, n, segs, vias):
            T = []
            for p in I.pads:
                if not p["poly"].intersects(reg):
                    continue
                c = (p["X"], p["Y"])
                if not reg.covers(Point(c)):
                    Q = p["poly"].buffer(-1e-4).intersection(reg.buffer(-1e-4))
                    if Q.is_empty:
                        continue
                    q = shapely.ops.nearest_points(Q, Point(c))[0]
                    c = (q.x, q.y)
                T.append((frozenset(p["layers"]), c, "pad"))
            for v in I.vias:
                if reg.covers(Point(v["x"], v["y"])):
                    T.append((frozenset(range(len(self.L))), (v["x"], v["y"]), "via"))
            for s in I.segs:
                for e in (s["a"], s["b"]):
                    if reg.covers(Point(e)):
                        T.append((frozenset([self.L.index(s["layer"])]), (e[0], e[1]), "end"))
            if T:
                # dedupe
                seen, TT = set(), []
                for t in T:
                    k = (t[0], _r6(t[1]))
                    if k not in seen:
                        seen.add(k); TT.append(t)
                out.append(TT)
        return out

    # ---- T1 patterns
    def _pattern(self, ex, la, pa, pb):
        """legal polyline pa -> pb on layer index la: straight / doglegs, then exit + dogleg from either end."""
        for poly in _dogs(pa, pb):
            if len(poly) == 2 and not _straight_ok(pa, pb):
                continue
            if ex.track(la, poly):
                return poly, "dog"
        dist = math.dist(pa, pb)
        smax = min(S_MAX, dist + 0.5)
        for (a, b, rev) in ((pa, pb, False), (pb, pa, True)):
            vx, vy = b[0] - a[0], b[1] - a[1]
            dirs = sorted(DIRS, key=lambda d: -(d[0] * vx + d[1] * vy))
            best = None
            def at(d, s):
                e = (a[0] + d[0] * s, a[1] + d[1] * s)
                for poly in _dogs(e, b):
                    if len(poly) == 2 and not _straight_ok(e, b):
                        continue
                    if ex.track(la, poly):
                        return [a] + poly
                return None
            for d in dirs:
                if d[0] * vx + d[1] * vy < -1e-9:
                    continue
                s = S_STEP
                s_ok = 0.0
                while s <= smax:
                    e = (a[0] + d[0] * s, a[1] + d[1] * s)
                    if not ex.seg(la, a, e):
                        break                     # a longer exit hits the same obstacle
                    hit = at(d, s)
                    if hit is not None:
                        # refine: the shortest legal exit in (s - S_STEP, s] (the tight staircase position)
                        f = max(S_FINE, s_ok + S_FINE)
                        while f < s - 1e-9:
                            h2 = at(d, f)
                            if h2 is not None:
                                hit, s = h2, f; break
                            f += S_FINE
                        L_ = sum(math.dist(p, q) for p, q in zip(hit, hit[1:]))
                        if best is None or (s, L_) < best[0]:
                            best = ((s, L_), hit)
                        break
                    s_ok = s
                    s += S_STEP
            if best is not None:
                poly = best[1]
                return (poly[::-1] if rev else poly), "exit"
        return None, None

    def patterns(self, n, cur):
        """T1: join n's islands with exact pattern legs while possible.  Returns the new copper (may be partial)."""
        win = self.win
        w = win.widths[n]
        others = dict(segments=[s for s in cur["segments"] if s["net"] != n],
                      vias=[v for v in cur["vias"] if v["net"] != n])
        ex = Exact(win, others, n)
        new_s = []
        work = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
        tp = time.time()
        for _ in range(8):
            if time.time() - tp > PAT_S:
                self.stats["pat_timeout"] += 1
                break
            isl = self.islands(n, work)
            if len(isl) <= 1:
                break
            cands = []
            for i in range(len(isl)):
                for j in range(i + 1, len(isl)):
                    for ta in isl[i]:
                        for tb in isl[j]:
                            ls = ta[0] & tb[0]
                            if ls:
                                pa, pb = ta[1], tb[1]
                                bf = self.bus_from.get(n)
                                if bf is not None and math.dist(pb, bf) < math.dist(pa, bf):
                                    pa, pb = pb, pa
                                cands.append((math.dist(ta[1], tb[1]), i, j, sorted(ls), pa, pb))
            cands.sort(key=lambda c: c[0])
            done = False
            seen_pairs = collections.Counter()
            for c in cands:
                if seen_pairs[(c[1], c[2])] >= PAIRS_MAX:
                    continue
                if time.time() - tp > PAT_S:
                    break
                seen_pairs[(c[1], c[2])] += 1
                for li in c[3]:
                    poly, kind = self._pattern(ex, li, c[4], c[5])
                    if poly is not None:
                        segs = _mk_segs(n, w, self.L[li], poly)
                        if not judge_new_ok(win, others, n, new_s + segs, []):
                            self.stats["pattern_judge_reject"] += 1
                            continue
                        new_s += segs
                        work["segments"] += segs
                        self.stats["t1_" + kind] += 1
                        done = True
                        break
                if done:
                    break
            if not done:
                break
        return new_s

    # ---- T4b diff pair offset
    def pair_offset(self, n, cur, paths):
        m = self.pair.get(n)
        if m is None or m not in paths or not paths[m][0]:
            return None
        win = self.win; R = self.R
        import geomcheck
        pv = geomcheck.pair_clearances(R).get(frozenset((n, m)))
        gap = pv if pv is not None else max(R.clr(n), R.clr(m))
        off = win.widths[n] / 2 + win.widths[m] / 2 + gap + 2e-4
        others = dict(segments=[s for s in cur["segments"] if s["net"] != n],
                      vias=[v for v in cur["vias"] if v["net"] != n])
        ex = Exact(win, others, n)
        w = win.widths[n]
        if paths[m][1]:
            return None                     # partner changes layer: not attempted
        by = collections.defaultdict(list)
        for s in paths[m][0]:
            by[s["layer"]].append(LineString([s["a"], s["b"]]))
        if len(by) != 1:
            return None
        layer, ls = next(iter(by.items()))
        li = self.L.index(layer)
        merged = shapely.line_merge(shapely.MultiLineString(ls)) if len(ls) > 1 else ls[0]
        if merged.geom_type != "LineString":
            return None
        for side in (1, -1):
            oc = merged.offset_curve(side * off, join_style=2, mitre_limit=3.0)
            if oc.is_empty or oc.geom_type != "LineString":
                continue
            pts = [tuple(p) for p in oc.coords]
            if not ex.track(li, pts):
                continue
            segs = _mk_segs(n, w, layer, pts)
            work = dict(segments=list(cur["segments"]) + segs, vias=list(cur["vias"]))
            # join the two ends to n's islands with T1 legs
            add = []
            ok = True
            for e in (pts[0], pts[-1]):
                isl = self.islands(n, dict(segments=[s for s in work["segments"] if s["net"] != n or s not in segs],
                                           vias=work["vias"]))
                best = None
                for I in isl:
                    for t in I:
                        if li in t[0]:
                            dd = math.dist(t[1], e)
                            if best is None or dd < best[0]:
                                best = (dd, t[1])
                if best is None:
                    ok = False; break
                if best[0] < 1e-6:
                    continue
                poly, _ = self._pattern(ex, li, e, best[1])
                if poly is None:
                    ok = False; break
                add += _mk_segs(n, w, layer, poly)
            if not ok:
                continue
            allseg = segs + add
            if not judge_new_ok(win, others, n, allseg, []):
                continue
            self.stats["t4_pair"] += 1
            return allseg
        return None

    # ---- T2 pin exits / T5 via-in-pad
    def stubs(self, n, cur, ex):
        """exact pin-exit stubs of n's pads in the region: straight from the pad centre to the first point of the
        engine's free space (gridless.Space of n), legal under the judge's rules."""
        import gridless
        win = self.win; R = self.R
        w = win.widths[n]
        others = dict(segments=[s for s in cur["segments"] if s["net"] != n],
                      vias=[v for v in cur["vias"] if v["net"] != n])
        cw = _Confined(win)
        sp = gridless.Space(R, others, n, w, tuple(round(v, 4) for v in win.region_box), list(cw.hard_confine(w, n)))
        out = []
        reg = win.region
        for p in ex.own_pads:
            if not p["poly"].intersects(reg):
                continue
            c = (p["X"], p["Y"])
            if not reg.covers(Point(c)):
                continue
            Pin = p["poly"]
            for li in sorted(p["layers"]):
                if li >= len(self.L):
                    continue
                Fp = sp.Fp[li]
                for d in DIRS:
                    # leave the pad first
                    t = STUB_STEP
                    while t < 3.0 and Pin.covers(Point(c[0] + d[0] * t, c[1] + d[1] * t)):
                        t += STUB_STEP
                    t0 = t
                    # the engine already exits here: no stub needed in this direction
                    if shapely.contains_xy(Fp, c[0] + d[0] * (t0 + w / 2), c[1] + d[1] * (t0 + w / 2)):
                        continue
                    got = None
                    while t <= t0 + STUB_MAX:
                        e = (c[0] + d[0] * t, c[1] + d[1] * t)
                        if not ex.seg(li, c, e):
                            break
                        if shapely.contains_xy(Fp, e[0], e[1]):
                            got = e; break
                        t += STUB_STEP
                    if got is not None:
                        out += _mk_segs(n, w, self.L[li], [c, got])
        if out and not judge_new_ok(win, others, n, out, []):
            # keep only the stubs that pass the judge one by one
            out = [s for s in out if judge_new_ok(win, others, n, [s], [])]
        return out

    def pad_vias(self, n, ex):
        """T5: judge-legal via sites inside n's own SMD pads (centre first, else the nearest legal point inside)."""
        R = self.R
        out = []
        reg = self.win.region
        for p in ex.own_pads:
            if p["kind"] == "pth" or not p["poly"].intersects(reg):
                continue
            c = (p["X"], p["Y"])
            pts = [c]
            x0, y0, x1, y1 = p["poly"].bounds
            for x in np.arange(x0, x1 + 1e-9, 0.05):
                for y in np.arange(y0, y1 + 1e-9, 0.05):
                    pts.append((round(float(x), 4), round(float(y), 4)))
            Pin = p["poly"].buffer(-1e-4)
            pts = sorted(set(pts), key=lambda q: (math.dist(q, c), q))
            for q in pts:
                if Pin.covers(Point(q)) and ex.via(q):
                    out.append(dict(net=n, x=q[0], y=q[1], d=R.VIA_D, drill=R.VIA_DRILL))
                    break
        return out


def _prune_new(R, n, base_s, base_v, new_s, new_v, keep_v=()):
    """drop new segments with a dangling end (repeatedly) and new vias no new track end reaches (other than keep_v)."""
    from shapely.geometry import Point as P
    pads = [p for p in R.g.pads if p["net"] == n and p["kind"] != "npth" and p["layers"]]
    L = list(R.g.layers)
    allv = list(base_v) + list(new_v)
    segs = list(new_s)
    bsg = [s for s in base_s if s["net"] == n]
    if segs:
        env = shapely.union_all([wb.seg_geom(s) for s in segs]).envelope.buffer(1.0)
        bsg = [s for s in bsg if env.intersects(wb.seg_geom(s))]
        pads = [p for p in pads if env.intersects(p["poly"])]
    while True:
        keep = []
        changed = False
        for k, s in enumerate(segs):
            r = s["w"] / 2
            ok_all = True
            for e in (s["a"], s["b"]):
                E = P(e)
                ok = any(s["layer"] in {L[l] for l in p["layers"]} and p["poly"].distance(E) <= r + 1e-6 for p in pads)
                ok = ok or any(math.hypot(v["x"] - e[0], v["y"] - e[1]) <= v["d"] / 2 + r + 1e-6 for v in allv)
                if not ok:
                    for s2 in bsg + segs:
                        if s2 is not s and s2["layer"] == s["layer"] and wb.seg_geom(s2).distance(E) <= s2["w"] / 2 + r + 1e-6:
                            ok = True; break
                if not ok:
                    ok_all = False; break
            if ok_all or math.dist(s["a"], s["b"]) == 0:
                keep.append(s)
            else:
                changed = True
        segs = keep
        if not changed:
            break
    vk = []
    for v in new_v:
        if any(v is kv for kv in keep_v):
            vk.append(v); continue
        Pv = P(v["x"], v["y"])
        ls = {s["layer"] for s in segs if wb.seg_geom(s).distance(Pv) <= v["d"] / 2 + s["w"] / 2 + 1e-6}
        if len(ls) >= 1:
            vk.append(v)
    return segs, vk


def connect_partial(win, cur, n, work, soft=(), tcap=None):
    """T7 (partial joins): gridless.connect, but a join that fails does not discard the others: the unreachable
    target island is set aside and the remaining islands are still joined (the judge counts every island, so a
    many-pad net that cannot reach one pad keeps all its other joins).  Returns (segs, vias) of the new copper."""
    import exactroute as X
    import gridless as GL
    R = win.R
    w = win.widths[n]
    hard = win.hard_confine(w, n)
    isl0 = X.islands

    def islands(R_, net, segs, vias):
        out = isl0(R_, net, segs, vias)
        if net == n:
            for I in out:
                if not I.pads and (I.segs or I.vias):
                    gs = [wb.seg_geom(s_) for s_ in I.segs] + [Point(v["x"], v["y"]) for v in I.vias]
                    if any(G.intersects(win.region) for G in gs):
                        G0 = gs[0].representative_point() if not gs[0].is_empty else gs[0]
                        I.pads = [dict(poly=G0, X=G0.x, Y=G0.y, layers=[], net=net, kind="sentinel")]
        return out
    own_s = [s_ for s_ in cur["segments"] if s_["net"] == n]
    own_v = [v for v in cur["vias"] if v["net"] == n]
    X.islands = islands
    try:
        isl = [I for I in X.islands(R, n, own_s, own_v) if I.pads]
    finally:
        X.islands = isl0
    # only islands that touch the region can be joined here
    isl = [I for I in isl if any((p.get("poly") is not None and p["poly"].intersects(win.region)) for p in I.pads)
           or any(win.region.intersects(wb.seg_geom(s_)) for s_ in I.segs)]
    if len(isl) <= 1:
        return [], []
    others = dict(segments=[s_ for s_ in cur["segments"] if s_["net"] != n],
                  vias=[v for v in cur["vias"] if v["net"] != n])
    work_isl = list(isl)
    new_s, new_v = [], []
    failed = set()
    tc0 = time.time()
    while len(work_isl) > 1:
        if tcap is not None and time.time() - tc0 > tcap:
            break
        if not ALL_PAIRS:
            si = max(range(len(work_isl)), key=lambda k: (len(work_isl[k].pads), -k))
            S = work_isl[si]
            Tt = [I for k, I in enumerate(work_isl) if k != si and id(I) not in failed]
            if not Tt:
                break
            Sg = shapely.union_all(GL._igeoms(S))
            dT = [Sg.distance(shapely.union_all(GL._igeoms(I))) for I in Tt]
            Tn = Tt[int(np.argmin(dT))]
        else:
            # follow-up: every island pair is a candidate join (not only joins from the largest island), so two
            # islands that cannot reach the main group (a BGA ball + its decoupling pad) are still joined to each
            # other; nearest untried pair first, the island with more pads as the source
            ug = [shapely.union_all(GL._igeoms(I)) for I in work_isl]
            best = None
            for i in range(len(work_isl)):
                for j in range(i + 1, len(work_isl)):
                    if (id(work_isl[i]), id(work_isl[j])) in failed:
                        continue
                    d = ug[i].distance(ug[j])
                    a, b = (i, j) if (len(work_isl[i].pads), -i) >= (len(work_isl[j].pads), -j) else (j, i)
                    if best is None or (d, a, b) < best:
                        best = (d, a, b)
            if best is None:
                break
            S, Tn = work_isl[best[1]], work_isl[best[2]]
            Sg = ug[best[1]]
        qs = shapely.ops.nearest_points(Sg, shapely.union_all(GL._igeoms(Tn)))[0]
        res = None
        for bx in GL._boxes(R, GL._igeoms(Tn) + [qs], win.rect):
            sp = GL.Space(R, others, n, w, bx, hard)
            src = [GL._island_points(sp, S, li) for li in range(sp.NL)]
            tgt = [GL._island_points(sp, Tn, li) for li in range(sp.NL)]
            tsg = [GL._island_segs(sp, Tn, li) for li in range(sp.NL)]
            if not any(len(q) for q in src) or not (any(len(q) for q in tgt) or any(tsg)):
                continue
            if not GL._reachable(sp, src, tgt, tsg):
                continue
            sf = GL.Soft(sp, soft)
            work.searches += 1
            path = GL.search(sp, sf, src, tgt, tsg, 3.0, work)
            if path is None:
                if GL.LAST.get("nexp", 0) >= GL.MAXEXP:
                    break
                continue
            if not GL._on_island(sp, Tn, path[-1][0], path[-1][1]):
                continue
            res = GL._copper(R, sp, sf, n, w, path)
            break
        if res is None:
            if ALL_PAIRS:
                failed.add((id(S), id(Tn))); failed.add((id(Tn), id(S)))
            else:
                failed.add(id(Tn))
            continue
        segs, vias = res
        segs = _trim_out(win, n, segs)
        new_s += segs; new_v += vias
        others_s = None
        M = X.Island()
        M.pads = S.pads + Tn.pads; M.segs = S.segs + Tn.segs + segs; M.vias = S.vias + Tn.vias + vias
        work_isl = [M] + [I for I in work_isl if I is not S and I is not Tn]
    return new_s, new_v


PORT_SPLIT = 0.6     # portfolio: share of the budget for the full-tactic run


def solve(win, budget_s):
    """I094 solver (registry tactic_ripup): a two-member portfolio in one budget, keep-best by the judge's
    unconnected count (both members place only legal copper).
      1. every tactic (T1-T7), PORT_SPLIT of the budget;
      2. if (1) did not solve the window: the bus / pattern ordering off (T1, T3 off; T2, T4-T7 on), the rest of
         the budget - simple_ripup's own small-first order, which packs some windows better (see the note)."""
    t0 = time.time()
    r1, i1 = solve_one(win, budget_s * PORT_SPLIT)
    s1 = wb.judge(win, r1)
    info = dict(i1, member="all")
    if s1["solved"]:
        return r1, info
    rest = budget_s - (time.time() - t0)
    if rest < 5:
        return r1, info
    r2, i2 = solve_one(win, rest, tactics=("t2", "t4", "t5", "t6", "t7"))
    s2 = wb.judge(win, r2)
    k1 = (s1["viol"] > 0 or s1["out_mm"] > 0, s1["unconn"])
    k2 = (s2["viol"] > 0 or s2["out_mm"] > 0, s2["unconn"])
    info["second"] = {k: v for k, v in i2.items() if not isinstance(v, (list, dict))}
    info["second_unconn"] = s2["unconn"]; info["first_unconn"] = s1["unconn"]
    if k2 < k1:
        info["member"] = "no_t1_t3"
        return r2, info
    return r1, info


def solve_one(win, budget_s, order="small", tactics=("t1", "t2", "t3", "t4", "t5", "t6", "t7")):
    import exactroute as X
    import pull
    t0 = time.time()
    R = win.R
    work = X.Work()
    base = win.fixed_copy()
    cwin = _Confined(win)
    T = Tactics(win)
    self_L = T.L
    tac = set(tactics)
    span = {n: _net_span(win, n) for n in win.nets}
    nets = sorted(win.nets, key=lambda n: ((span[n] if order == "small" else -span[n]), n))
    # T3 bus groups / T4 pairs: consecutive in the queue, innermost first
    groups = []
    if "t3" in tac:
        groups = bus_groups(win, T)
        for G in groups:
            pos = min(nets.index(m) for m in G)
            rest = [m for m in nets if m not in G]
            nets = rest[:pos] + list(G) + rest[pos:]
    if "t4" in tac:
        for a, b in sorted(T.pair.items()):
            if a < b and abs(nets.index(a) - nets.index(b)) > 1:
                i = min(nets.index(a), nets.index(b))
                first = nets[i]; second = b if first == a else a
                nets.remove(second); nets.insert(i + 1, second)
    paths = {}
    rips = collections.Counter()
    dead = set()
    q = collections.deque(nets)
    tg = win.target()
    fs = {n: [x for x in base["segments"] if x["net"] == n] for n in nets}
    fv = {n: [x for x in base["vias"] if x["net"] == n] for n in nets}
    unc_cache = {}

    part = {}                        # T7: partial copper of nets that do not join fully (kept, counted, rippable)

    def cop(m):
        return paths.get(m) or part.get(m)

    def unconn(n):
        p = cop(n)
        c = unc_cache.get(n)
        if c is None or c[0] is not p:
            sg, vs = (fs[n] + p[0], fv[n] + p[1]) if p else (fs[n], fv[n])
            c = unc_cache[n] = (p, max(0, pull.net_islands(R, n, sg, vs) - tg[n]))
        return c[1]
    stats = T.stats

    def cur_with(excl=()):
        c = dict(segments=list(base["segments"]), vias=list(base["vias"]))
        for m in nets:
            if m not in excl and cop(m):
                c["segments"] += cop(m)[0]; c["vias"] += cop(m)[1]
        return c

    def done_route(n, p):
        pp = part.pop(n, None)
        paths[n] = (pp[0] + p[0], pp[1] + p[1]) if pp else p

    def try_partial(n):
        if "t7" not in tac or n in paths or time.time() - t0 > budget_s:
            return
        tq = time.time()
        u0 = unconn(n)
        if u0 == 0:
            return
        c0 = cur_with()
        old = part.get(n)
        cands = []
        cap = (T7_CAP if ALL_PAIRS else None)
        ns, nv = connect_partial(cwin, c0, n, work, tcap=cap)
        if ns or nv:
            cands.append((ns, nv, "t7_partial"))
        if "t5" in tac and time.time() - t0 < budget_s:
            # with judge-legal vias in the net's own pads as extra island copper (BGA balls, fine-pitch pads)
            others = dict(segments=[x for x in c0["segments"] if x["net"] != n], vias=[x for x in c0["vias"] if x["net"] != n])
            pv = T.pad_vias(n, Exact(win, others, n))
            if pv:
                c2 = dict(segments=list(c0["segments"]), vias=list(c0["vias"]) + pv)
                ns2, nv2 = connect_partial(cwin, c2, n, work, tcap=cap)
                if ns2 or nv2:
                    ns2, nv2 = _prune_new(R, n, c0["segments"], c0["vias"], ns2, pv + nv2)
                    if judge_new_ok(win, others, n, ns2, nv2):
                        cands.append((ns2, nv2, "t7_partial_padvia"))
        stats["time_t7"] += time.time() - tq
        best_c = None
        for ns, nv, tag in cands:
            part[n] = ((old[0] if old else []) + ns, (old[1] if old else []) + nv)
            u = unconn(n)
            if u < u0 and (best_c is None or u < best_c[0]):
                best_c = (u, part[n], tag)
        if best_c is not None:
            part[n] = best_c[1]; stats[best_c[2]] += 1
        elif old:
            part[n] = old
        else:
            part.pop(n, None)

    hist = []
    wmax = max(win.widths.values())
    x0, y0, x1, y1 = win.region.bounds
    seeds = [(None, (round(x, 4), round(y, 4)), (round(x, 4), round(y, 4)), 0.01, 1e-3)
             for x in np.arange(x0, x1, SEED_STEP) for y in np.arange(y0, y1, SEED_STEP)]
    seeded = set()

    def engine(n, cur, soft, seed=False):
        k0, v0 = len(cur["segments"]), len(cur["vias"])
        if baseline._connect(cwin, cur, n, work, soft=list(soft) + hist + (seeds if (seed or n in seeded) else [])) is True:
            return _trim_out(win, n, cur["segments"][k0:]), cur["vias"][v0:]
        return None

    def ccopy(cur, extra_s=(), extra_v=()):
        return dict(segments=list(cur["segments"]) + list(extra_s), vias=list(cur["vias"]) + list(extra_v))

    def cost(p):
        return sum(math.dist(s["a"], s["b"]) for s in p[0]) + VIA_MM * len(p[1])

    def keep_best(n, cur, cand, tag):
        """follow-up: the better of a pattern / offset path `cand` and the plain engine path for n in cur."""
        if not KEEP_BEST:
            return cand
        tq = time.time()
        e = engine(n, ccopy(cur), ())
        if e is not None and cost(e) < cost(cand) - 0.05 and tag == "bus":
            # a bus net: "better" first means more of the rest of its group still joins after it (each routed in
            # turn by its pattern legs, else the engine); only then the shorter path (the engine's hugging path is
            # shorter but can take the staircase slots of the nets after it)
            G = next((G for G in groups if n in G), [])
            rest = [x for x in G[G.index(n) + 1:] if x not in paths] if G else []
            if rest:
                def joined_after(p):
                    c = ccopy(cur, *p)
                    k = 0
                    for x in rest:
                        ps = T.patterns(x, c)
                        if ps and islands_left(x, c, ps) == 0:
                            c = ccopy(c, ps); k += 1
                            continue
                        pe = engine(x, ccopy(c), ())
                        if pe is None:
                            continue
                        c = ccopy(c, *pe); k += 1
                    return k
                if joined_after(e) < joined_after(cand):
                    e = None
                    stats["kb_lookahead"] += 1
        stats["time_kb"] += time.time() - tq
        if e is not None and cost(e) < cost(cand) - 0.05:
            stats["kb_engine_" + tag] += 1
            return e
        stats["kb_keep_" + tag] += 1
        return cand

    # ---- T8 (follow-up): a differential pair routed together, the second net as an exact offset of the first
    def offset_runs(n, lead, ex):
        """per piece of the leader's copper (each layer's merged polyline), per side: the legal stretches of its
        offset curve at w + gap (stepped at 0.05 mm), as n's segments.  -> [(piece, {side: (legal_len, segs)})]"""
        import geomcheck
        m = T.pair[n]
        pv = geomcheck.pair_clearances(R).get(frozenset((n, m)))
        gap = pv if pv is not None else max(R.clr(n), R.clr(m))
        off = win.widths[n] / 2 + win.widths[m] / 2 + gap + 2e-4
        w = win.widths[n]
        by = collections.defaultdict(list)
        for s in lead[0]:
            if tuple(s["a"]) != tuple(s["b"]):
                by[s["layer"]].append(LineString([s["a"], s["b"]]))
        out = []
        for layer in sorted(by):
            li = self_L.index(layer)
            mg = shapely.line_merge(shapely.MultiLineString(by[layer])) if len(by[layer]) > 1 else by[layer][0]
            pieces = list(mg.geoms) if hasattr(mg, "geoms") else [mg]
            for pc in pieces:
                if pc.length < 0.3:
                    continue
                sides = {}
                for side in (1, -1):
                    oc = pc.offset_curve(side * off, join_style=2, mitre_limit=3.0)
                    if oc.is_empty:
                        continue
                    ocs = list(oc.geoms) if hasattr(oc, "geoms") else [oc]
                    runs, tot = [], 0.0
                    for o in ocs:
                        cs = [tuple(c) for c in o.coords]
                        run = []
                        for a, b in zip(cs, cs[1:]):
                            L_ = math.dist(a, b)
                            k = max(1, int(math.ceil(L_ / 0.05)))
                            for t in range(k):
                                p0 = (a[0] + (b[0] - a[0]) * t / k, a[1] + (b[1] - a[1]) * t / k)
                                p1 = (a[0] + (b[0] - a[0]) * (t + 1) / k, a[1] + (b[1] - a[1]) * (t + 1) / k)
                                if ex.seg(li, p0, p1):
                                    if not run:
                                        run = [p0]
                                    run.append(p1)
                                else:
                                    if len(run) >= 2:
                                        runs.append(run)
                                    run = []
                        if len(run) >= 2:
                            runs.append(run)
                    segs = []
                    for r_ in runs:
                        lr = sum(math.dist(p, q_) for p, q_ in zip(r_, r_[1:]))
                        if lr >= 0.3:
                            tot += lr
                            segs += _mk_segs(n, w, layer, r_)
                    if segs:
                        sides[side] = (tot, segs)
                if sides:
                    out.append((pc, sides))
        return out

    follow_fail = set()

    def follow(n, lead, cur, soft=()):
        """T8: n beside its routed partner (copper `lead`): the legal offset stretches are placed as n's copper and
        the engine joins n's islands through them (vias where the leader changes layer are the engine's: two vias
        cannot sit at the pair pitch); unused stretches are pruned.  Compared (keep-best) with n's plain engine path."""
        key = (n, tuple(sorted((x, id(cop(x))) for x in nets if cop(x) and x != n)), len(cur["segments"]))
        if not soft and key in follow_fail:
            return None
        r = _follow(n, lead, cur, soft)
        if r is None and not soft:
            follow_fail.add(key)
        return r

    def _follow(n, lead, cur, soft=()):
        others = dict(segments=[s for s in cur["segments"] if s["net"] != n],
                      vias=[v for v in cur["vias"] if v["net"] != n])
        ex = Exact(win, others, n)
        pcs = offset_runs(n, lead, ex)
        combos = []
        if pcs:
            base_c = [max(sd, key=lambda k: (sd[k][0], k)) for _, sd in pcs]
            combos.append(base_c)
            for i, (_, sd) in enumerate(pcs):
                o = -base_c[i]
                if o in sd and sd[o][0] >= 0.5 * sd[base_c[i]][0] and len(combos) < 4:
                    c2 = list(base_c); c2[i] = o; combos.append(c2)
        cands = []
        for cb in combos:
            runs = [s for (_, sd), sd_k in zip(pcs, cb) for s in sd[sd_k][1]]
            for sd_ in (False, True):
                p = engine(n, ccopy(cur, runs), soft, seed=sd_)
                if p is not None:
                    break
            if p is None:
                continue
            ns, nv = _prune_new(R, n, cur["segments"], cur["vias"], runs + p[0], p[1])
            if islands_left(n, cur, ns, nv) != 0 or not judge_new_ok(win, others, n, ns, nv):
                continue
            cands.append((cost((ns, nv)), "t8_offset", (ns, nv)))
        p = engine(n, ccopy(cur), soft)
        if p is None:
            p = engine(n, ccopy(cur), soft, seed=True)
        if p is not None:
            cands.append((cost(p), "t8_engine", p))
        if not cands:
            return None
        cands.sort(key=lambda c: (c[0], c[1] != "t8_offset"))
        stats[cands[0][1]] += 1
        return cands[0][2]

    pair_fail = set()

    def route_pair(a, b, cur, soft=()):
        """T8: the pair routed together: the leader by the engine (seed nodes if the plain graph fails), the other
        net by follow(); the second leader order only if the first fails.  -> {a: path, b: path} or None."""
        key = (tuple(sorted((a, b))), bool(soft), tuple(sorted((x, id(cop(x))) for x in nets if cop(x))))
        if not soft and key in pair_fail:
            return None
        tq = time.time()
        try:
            for lead, fol in sorted(((a, b), (b, a))):
                if time.time() - t0 > budget_s:
                    break
                lp = engine(lead, ccopy(cur), soft)
                if lp is None:
                    lp = engine(lead, ccopy(cur), soft, seed=True)
                if lp is None:
                    continue
                fp = follow(fol, lp, ccopy(cur, *lp), soft)
                if fp is None:
                    continue
                stats["t8_pair"] += 1
                return {lead: lp, fol: fp}
            pair_fail.add(key)
            return None
        finally:
            stats["time_t8"] += time.time() - tq

    def islands_left(n, cur, extra_s=(), extra_v=()):
        sg = [s for s in cur["segments"] if s["net"] == n] + list(extra_s)
        vs = [v for v in cur["vias"] if v["net"] == n] + list(extra_v)
        return max(0, pull.net_islands(R, n, sg, vs) - tg[n])

    t25_fail = set()

    def route(n, cur, soft=(), cheap=False):
        """the tactic stages; returns (segs, vias) joining all of n's islands, or None."""
        pre_s = []
        pre_tag = None
        if not soft:
            if "t4" in tac and n in T.pair:
                ps = T.pair_offset(n, cur, paths)
                if ps:
                    if islands_left(n, cur, ps) == 0:
                        return keep_best(n, cur, (ps, []), "pair")
                    pre_s, pre_tag = ps, "pair"
            if "t1" in tac and not pre_s and n in T.bus_from:
                tq = time.time()
                pre_s = T.patterns(n, cur)
                stats["time_t1"] += time.time() - tq
                if pre_s and islands_left(n, cur, pre_s) == 0:
                    return keep_best(n, cur, (pre_s, []), "bus")
                pre_tag = "bus" if pre_s else None
        if "t8" in tac and n in T.pair and T.pair[n] in paths and paths[T.pair[n]][0] and not cheap:
            # T8: the partner is routed: follow it (multi-layer offset, engine joins, keep-best vs plain engine)
            tq = time.time()
            fp = follow(n, paths[T.pair[n]], cur, soft)
            stats["time_t8"] += time.time() - tq
            if fp is not None:
                return fp
            if soft:
                return None
        c1 = dict(segments=list(cur["segments"]) + pre_s, vias=list(cur["vias"]))
        tq = time.time()
        p = engine(n, c1, soft)
        stats["time_t0"] += time.time() - tq
        if p is not None:
            stats["t0_engine"] += 1
            if pre_s:
                return keep_best(n, cur, (pre_s + p[0], p[1]), pre_tag)
            return pre_s + p[0], p[1]
        if soft or cheap:
            return None
        key = (n, tuple(sorted((m, id(cop(m))) for m in nets if cop(m))))
        if "t1" in tac and not pre_s and n not in T.bus_from and key not in t25_fail:
            # T1 as the fallback for every other net: exact straight / dogleg / exit legs where the engine failed
            tq = time.time()
            pre2 = T.patterns(n, cur)
            stats["time_t1"] += time.time() - tq
            if pre2 and islands_left(n, cur, pre2) == 0:
                return pre2, []
        if not ("t2" in tac or "t5" in tac):
            return None
        if key in t25_fail:
            return None
        tq = time.time()
        try:
            r = stub_stages(n, c1, soft, pre_s)
            if r is None:
                t25_fail.add(key)
            return r
        finally:
            stats["time_t25"] += time.time() - tq

    def stub_stages(n, c1, soft, pre_s):
        others = dict(segments=[s for s in c1["segments"] if s["net"] != n],
                      vias=[v for v in c1["vias"] if v["net"] != n])
        ex = Exact(win, others, n)
        stubs = T.stubs(n, c1, ex) if "t2" in tac else []
        stages = []
        if stubs:
            stages.append((stubs, []))
        if "t5" in tac:
            pv = T.pad_vias(n, ex)
            if pv:
                stages.append((stubs, pv))
        for st_s, st_v in stages:
            c2 = dict(segments=list(c1["segments"]) + st_s, vias=list(c1["vias"]) + st_v)
            p = engine(n, c2, soft)
            if p is None:
                continue
            ns, nv = _prune_new(R, n, c1["segments"], c1["vias"], list(st_s) + p[0], list(st_v) + p[1])
            allv = nv
            if islands_left(n, c1, ns, allv) != 0:
                continue
            if not judge_new_ok(win, others, n, ns, allv):
                stats["stub_judge_reject"] += 1
                continue
            stats["t5_padvia" if st_v else "t2_stub"] += 1
            return pre_s + ns, allv
        return None

    def near(n, m):
        """distance between n's terminals and m's window copper (T6 order)."""
        if m not in paths:
            return 1e9
        gs = [wb.seg_geom(s) for s in paths[m][0]] + [Point(v["x"], v["y"]) for v in paths[m][1]]
        if not gs:
            return 1e9
        pts = [(p["X"], p["Y"]) for p in X.net_pads(R, n) if win.region.intersects(p["poly"])]
        pts += [(qq["x"], qq["y"]) for qq in win.ports if qq["net"] == n]
        if not pts:
            return 1e9
        Gm = shapely.union_all(gs)
        L_ = LineString(pts) if len(pts) > 1 else Point(pts[0])
        return Gm.distance(L_.envelope)

    def soft_of(n, soft_nets):
        soft = []
        wn = win.widths[n]
        for m in soft_nets:
            cl = max(R.clr(n), R.clr(m)) + wn / 2 + win.widths[m] / 2
            pen = SOFT * (1 + rips[m]) * (PAIR_PEN if ("t8" in tac and m in T.pair) else 1.0)
            soft += [(s["layer"], s["a"], s["b"], cl, pen) for s in cop(m)[0]]
            soft += [(None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + cl - win.widths[m] / 2, pen)
                     for v in cop(m)[1]]
        return soft

    def pair_soft(n, m):
        """T8 in the rip-up phase: the pair routed together through the other nets' copper as soft cost, the
        blockers ripped, the pair re-routed hard (or the soft route kept if it no longer conflicts).
        Returns the ripped blockers (the caller requeues them first)."""
        soft_nets = [x for x in nets if x not in (n, m) and cop(x) and rips[x] < RIP_MAX]
        pr = route_pair(n, m, cur_with(excl=soft_nets), soft_of(n, soft_nets))
        if pr is None:
            dead.add(n); stats["n_dead"] += 1
            try_partial(n)
            return []
        blockers = []
        for x in soft_nets:
            ci = _conflict_items(R, n, pr[n], x, cop(x)) + _conflict_items(R, m, pr[m], x, cop(x))
            if ci:
                blockers.append(x)
                for la, G, ra in ci:
                    c = list(G.coords)
                    hist.append((la, c[0], c[-1], ra + R.CLR_MAX + wmax / 2, HIST))
        for x in blockers:
            paths.pop(x, None); part.pop(x, None); rips[x] += 1
        stats["ripped"] += len(blockers)
        pr2 = route_pair(n, m, cur_with())
        if pr2 is None and all(not _conflict(R, y, pr[y], x, cop(x)) for y in (n, m) for x in nets
                               if x not in (n, m) and cop(x)):
            pr2 = pr; stats["soft_kept"] += 1
        if pr2 is not None:
            for y in (n, m):
                done_route(y, pr2[y])
        else:
            q.append(n); stats["requeue_self"] += 1
        return blockers

    steps = 0
    retried = False
    best = ((sum(unconn(m) for m in nets), 0), {}, {})
    phase1, later = True, []
    swapped = set()
    while True:
        if not q and phase1:
            phase1 = False
            q.extend(later)
            continue
        if not q:
            if dead and not retried:
                retried = True
                q.extend(sorted(dead, key=lambda n: nets.index(n))); dead.clear()
                continue
            break
        if time.time() - t0 > budget_s or steps >= STEPS_MAX:
            stats["stopped"] += 1
            break
        steps += 1
        n = q.popleft()
        if n in paths:
            continue
        m8 = T.pair.get(n) if "t8" in tac else None
        handled = m8 is not None and m8 not in paths
        if handled:
            # T8: both nets of the pair in one step
            pr = route_pair(n, m8, cur_with())
            if pr is not None:
                for x in (n, m8):
                    done_route(x, pr[x])
                stats["direct"] += 1
            elif phase1:
                later.append(n)
                try_partial(n)
            else:
                blockers = pair_soft(n, m8)
                for m in sorted(blockers, key=lambda m: nets.index(m), reverse=True):
                    q.appendleft(m)
                if blockers:
                    retried = False
        p = None if handled else route(n, cur_with())
        if handled:
            pass
        elif p is not None:
            done_route(n, p); stats["direct"] += 1
        elif phase1:
            later.append(n)
            try_partial(n)
        else:
            # T6: blocker swap (one routed neighbour removed at a time; both must route)
            done = False
            tq = time.time()
            if "t6" in tac:
                cand = sorted([m for m in nets if m in paths and rips[m] < RIP_MAX and (n, m) not in swapped],
                              key=lambda m: (near(n, m), nets.index(m)))[:SWAP_K]
                for m in cand:
                    if time.time() - t0 > budget_s:
                        break
                    swapped.add((n, m))
                    pm_old = paths.pop(m)
                    saved = part.get(n)
                    pn = route(n, cur_with(), cheap=True)
                    if pn is not None:
                        done_route(n, pn)
                        pm = route(m, cur_with(), cheap=True)
                        if pm is not None:
                            paths[m] = pm
                            stats["t6_swap"] += 1
                            done = True
                            break
                        del paths[n]
                        if saved:
                            part[n] = saved
                    paths[m] = pm_old
            stats["time_t6"] += time.time() - tq
            if not done:
                soft_nets = [m for m in nets if m != n and cop(m) and rips[m] < RIP_MAX]
                cur = cur_with(excl=soft_nets)
                soft = soft_of(n, soft_nets)
                ps = route(n, cur, soft=soft)
                if ps is None and n not in seeded:
                    seeded.add(n); stats["seeded"] += 1
                    ps = route(n, cur, soft=soft)
                if ps is None:
                    dead.add(n); stats["n_dead"] += 1
                    try_partial(n)
                else:
                    blockers = []
                    for m in soft_nets:
                        ci = _conflict_items(R, n, ps, m, cop(m))
                        if ci:
                            blockers.append(m)
                            for la, G, ra in ci:
                                c = list(G.coords)
                                hist.append((la, c[0], c[-1], ra + R.CLR_MAX + wmax / 2, HIST))
                    for m in blockers:
                        paths.pop(m, None); part.pop(m, None); rips[m] += 1
                    stats["ripped"] += len(blockers)
                    p = route(n, cur_with())
                    if p is None and all(not _conflict(R, n, ps, m, cop(m)) for m in nets if m != n and cop(m)):
                        p = ps; stats["soft_kept"] += 1
                    if p is not None:
                        done_route(n, p)
                    else:
                        q.append(n)
                        stats["requeue_self"] += 1
                    for m in sorted(blockers, key=lambda m: nets.index(m), reverse=True):
                        q.appendleft(m)
                    if blockers:
                        retried = False
        LOG and LOG("%6.1fs %-24s %s routed %d/%d rips %s q %s %s" % (time.time() - t0, n[:24], "ok" if n in paths else
                    ("dead" if n in dead else "fail"), len(paths), len(nets), dict(rips), list(q), dict(stats)))
        key = (sum(unconn(m) for m in nets), -len(paths))
        if key < best[0]:
            best = (key, dict(paths), dict(part))
    for k in list(stats):
        if k.startswith("time_"):
            stats[k] = round(stats[k], 1)
    P = dict(best[2]); P.update(best[1])
    out = dict(segments=[s for m in nets if m in P for s in P[m][0]],
               vias=[v for m in nets if m in P for v in P[m][1]])
    return out, dict(unconn=best[0][0], routed=len(P), nets=len(nets), steps=steps, rips=dict(rips),
                     dead=sorted(set(nets) - set(P)), groups=[list(G) for G in groups], pairs=sorted(T.pair),
                     searches=work.searches, exp=work.exp, **stats)


# ------------------------------------------------------------------------------------------------ T3 bus detection
def bus_groups(win, T=None):
    """bus = nets with exactly two islands touching the region whose join ends (the nearest terminal pair between the
    two islands, on a shared layer) form two rows: start points within 1.5 mm of each other and nearly collinear,
    end points within 1.5 mm, join vectors parallel within 30 degrees.  Ordered innermost first: the end of the start
    row towards which the start -> end shift points (its net turns first; the next ones stack outward)."""
    T = T or Tactics(win)
    base = win.fixed_copy()
    ends = {}
    for n in win.nets:
        isl = T.islands(n, base)
        if len(isl) != 2:
            continue
        best = None
        # the start row = the island with a pad (the pin row the bus leaves); else island 0
        haspad = [any(t[2] == "pad" for t in I) for I in isl]
        if haspad[1] and not haspad[0]:
            isl = isl[::-1]
        for ta in isl[0]:
            for tb in isl[1]:
                if ta[0] & tb[0]:
                    d = math.dist(ta[1], tb[1])
                    if best is None or d < best[0]:
                        best = (d, ta[1], tb[1], min(ta[0] & tb[0]))
        if best is None or best[0] < 0.3:
            continue
        a, b = np.array(best[1]), np.array(best[2])
        ends[n] = (a, b, best[3])
    ns = sorted(ends)
    par = {n: n for n in ns}

    def f(x):
        while par[x] != x:
            x = par[x]
        return x
    for i, n in enumerate(ns):
        for m in ns[i + 1:]:
            (a1, b1, l1), (a2, b2, l2) = ends[n], ends[m]
            if l1 != l2:
                continue
            # the same orientation: either a1~a2 and b1~b2, or a1~b2 and b1~a2 (flip m)
            if np.linalg.norm(a1 - a2) > 1.5 or np.linalg.norm(b1 - b2) > 1.5:
                continue
            v1, v2 = b1 - a1, b2 - a2
            if float(v1 @ v2) < math.cos(math.radians(30)) * np.linalg.norm(v1) * np.linalg.norm(v2):
                continue
            par[f(m)] = f(n)
    comps = collections.defaultdict(list)
    for n in ns:
        comps[f(n)].append(n)
    out = []
    for G in sorted(comps.values()):
        if len(G) < max(2, BUS_MIN):
            continue
        A = [(ends[n][0], ends[n][1]) for n in G]
        P = np.array([a for a, _ in A]); Tt = np.array([b for _, b in A])
        c = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c)
        ax = vt[0]
        if np.abs((P - c) @ vt[1]).max() > 0.15:
            continue
        shift = (Tt - P).mean(axis=0)
        sgn = 1.0 if float(shift @ ax) >= 0 else -1.0
        order = sorted(range(len(G)), key=lambda k: (-sgn * float(P[k] @ ax), G[k]))
        out.append([G[k] for k in order])
        for k in range(len(G)):
            T.bus_from[G[k]] = tuple(P[k])
    return out


def solve_no_tactics(win, budget_s):
    """control: the same loop with every tactic off (should match simple_ripup)."""
    return solve_one(win, budget_s, tactics=())


def solve_no_t1(win, budget_s):
    """ablation: no exact pattern legs (T1)."""
    return solve_one(win, budget_s, tactics=("t2", "t3", "t4", "t5", "t6", "t7"))


def solve_all_tactics(win, budget_s):
    """the full-tactic member alone (v3 of the note)."""
    return solve_one(win, budget_s)


FOLLOWUP_TACTICS = ("t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8")


def solve_followup(win, budget_s):
    """I094 follow-up (registry tactic_fu): tactic_all with the named changes - T3 / T1-first only for bus groups of
    >= 3 nets, per-net keep-best between the engine path and the pattern / offset path, T7 partial joins between any
    two islands (with T5's judge-legal vias in own pads: BGA power islands), T8 differential pair routed together
    (leader with seed nodes, the partner as an exact multi-layer offset joined by the engine)."""
    global ALL_PAIRS, BUS_MIN, KEEP_BEST
    old = ALL_PAIRS, BUS_MIN, KEEP_BEST
    ALL_PAIRS, BUS_MIN, KEEP_BEST = True, 3, True
    try:
        return solve_one(win, budget_s, tactics=FOLLOWUP_TACTICS)
    finally:
        ALL_PAIRS, BUS_MIN, KEEP_BEST = old
