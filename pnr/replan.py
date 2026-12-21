"""replan.py - local re-plan (research round 4, idea R4-3; research notes).

pourfix.py closes stranded pour groups with own-net copper only; what it leaves is, by construction, the groups that
have no exact own-net path with every other item fixed.  This stage moves signal nets for them:

  1. ORACLE (minimum-blocker corridor).  For a stranded group G of pour net P, on a raster of P's exact free space
     (exactroute.free_space rules, every routing layer, joined through via sites), the fixed items (pads, holes, edge,
     rule areas, mask openings, other nets' thermal reservations, P's own vias' hole-to-hole) are walls and every
     other net X's routed copper is a LABELLED obstacle (its keep-out mask).  The search finds the smallest sets B of
     nets (|B| <= MAX_B) whose removal joins G's anchor cells to the main group's: exact by enumeration over growing
     sets, where a set is extended only by nets bordering the free regions reachable from G or from the main group
     (any corridor must leave those regions through such a net).  For each set the corridor itself is an octilinear
     A* in the opened space with the blockers' cells penalised (crossings kept short).
  2. MOVE ("yield", cheapest first): P's join is laid in the corridor as an own-net track (PGN width, vias where the
     via disk is clear of fixed items), then every blocker loses the chains the join now violates (local rip; then
     full rip for nets with few pads) and is reconnected by exactroute.connect with the join fixed.  A* chooses
     the move: a via moved to another site, a run flipped to another layer, a sideways detour (shove) or a new
     path.  The spent thermal reservations of the blockers are lifted as in tangle.py.
  3. ACCEPT only when exact geomcheck stays clean (no violation involving P or a moved net near the change, and the
     board total is not higher), no moved net gets more islands (KiCad joining rules), the widths stay one per net
     (connect routes at the net's existing width; the join at the PGN width), and the fill model predicts fewer pour
     unconnected items + starved thermals.  Then pourfix runs again on the new copper (end joins, own-net joins that
     the moves opened).

Deterministic: no wall-clock budget, every iteration sorted; work is charged to determ's virtual clock by the
exactroute calls.  Opt-in hook: setup "replan": true runs replan.run after pour_fix in flow.py's PGN path (when the
hook is installed); offline: an offline test script (not included).
"""
import collections, itertools, math, time
import numpy as np
from scipy import ndimage
import shapely
from shapely.geometry import LineString, Point

import determ
import exactroute as xr
import fillmodel as fm
import geomcheck
import pull
import pourfix as pf
import tangle as tg

MAX_B = 3               # blocker nets per set
OR_CELLS = 160000       # oracle raster cells per layer
OR_HMIN = 0.025         # finest oracle step (mm)
FRONTIER = 40           # failing sets kept per size level (largest reach first)
MAX_SETS = 6            # blocker sets tried by the moves per group
MAX_TRIES = 14          # (set, blockers-of-blockers) combinations tried per group
MAX_MOVE = 4            # nets moved together
NEAR = 1.5              # mm: candidate blockers-of-blockers have copper this close to the failing net's box
BOXES = (2.0, 5.0, 10.0)
VCOSTS = (xr.VIA_MM, tg.VIA_LOW, 15.0, None)   # corridor variants: via cost (None: no via, one layer)
CROSS_PEN = 6.0         # extra cost per mm inside a blocker's keep-out (short crossings)
STRICT_KW = dict(tip_tol=0.0, erode_tol=0.0)   # the AT-RISK fill model (no raster leniency at spoke ends and
                        # necks; None: off): groups it strands are joined too, and no move may add one
ANCHOR_DEPTH = 0.1      # mm: a pour track end anchored shallower than this in its fill is extended (0: off)
ANCHOR_EXT = 0.4        # mm: longest anchor extension
MAX_BAN = 4             # retries of a corridor that validated but did not lower the pour score
BAN_R = 0.6             # mm: radius of a banned via site / corridor end around the failed one


# ---------------------------------------------------------------------------------------------- oracle
class Oracle:
    """P's exact free space in a box with every other net's copper as a separate labelled mask."""

    def __init__(self, R, route, net, w, box, h):
        g = R.g
        L = list(g.layers)
        NL = len(L)
        own = dict(segments=[s for s in route["segments"] if s["net"] == net],
                   vias=[v for v in route["vias"] if v["net"] == net])
        self.ras, f0, v0 = xr.free_space(R, own, net, w, box, h)
        ras = self.ras
        self.free0 = f0.astype(bool)
        self.vfree0 = v0.astype(bool)       # (already & free0.all(0) of the fixed items)
        m = 0.72 * h + xr.EPS
        VD = R.VIA_D
        cn = R.clr(net)
        bx = shapely.box(*box).buffer(max(R.CLR_MAX, R.HOLE_CLR) + VD + 1.0).bounds
        by = collections.defaultdict(lambda: ([], []))
        for s in route["segments"]:
            if s["net"] == net:
                continue
            a, b = s["a"], s["b"]
            if max(a[0], b[0]) < bx[0] or min(a[0], b[0]) > bx[2] or max(a[1], b[1]) < bx[1] or min(a[1], b[1]) > bx[3]:
                continue
            by[s["net"]][0].append(s)
        for v in route["vias"]:
            if v["net"] == net or not (bx[0] <= v["x"] <= bx[2] and bx[1] <= v["y"] <= bx[3]):
                continue
            by[v["net"]][1].append(v)
        self.nets = sorted(by)
        self.blk = {}
        self.vblk = {}
        cnt = np.zeros((NL, ras.H, ras.W), np.int16)
        vcnt = np.zeros((ras.H, ras.W), np.int16)
        for n in self.nets:
            segs, vias = by[n]
            B = np.zeros((NL, ras.H, ras.W), np.uint8)
            VB = np.zeros((ras.H, ras.W), np.uint8)
            c = max(cn, R.clr(n))
            for s in segs:
                li = L.index(s["layer"])
                ras.stamp_seg(B[li], s["a"], s["b"], s["w"] / 2 + c + w / 2 + m)
                ras.stamp_seg(VB, s["a"], s["b"], s["w"] / 2 + max(c + VD / 2, R.VIA_DRILL / 2 + R.HOLE_CLR) + m)
            for v in vias:
                P_ = (v["x"], v["y"])
                Dt = max(v["d"] / 2 + c, v["drill"] / 2 + R.HOLE_CLR) + w / 2 + m
                for li in range(NL):
                    ras.stamp_seg(B[li], P_, P_, Dt)
                ras.stamp_seg(VB, P_, P_, max(v["d"] / 2 + c + VD / 2, v["drill"] / 2 + R.HOLE_CLR + VD / 2,
                                              v["drill"] / 2 + R.H2H + R.VIA_DRILL / 2,
                                              R.VIA_DRILL / 2 + R.HOLE_CLR + v["d"] / 2) + m)
            B = B.astype(bool) & self.free0          # only cells the fixed items leave free matter
            VB = VB.astype(bool) & self.vfree0
            if not B.any() and not VB.any():
                continue
            self.blk[n] = B
            self.vblk[n] = VB
            cnt += B
            vcnt += VB
        self.nets = sorted(self.blk)
        self.cnt = cnt
        self.vcnt = vcnt
        if determ.ON:
            determ.charge(xr.CELL_S * NL * ras.H * ras.W * (1 + 0.1 * len(self.nets)))

    def space(self, drop=()):
        b = self.cnt.copy()
        vb = self.vcnt.copy()
        for n in drop:
            if n in self.blk:
                b -= self.blk[n]
                vb -= self.vblk[n]
        free = self.free0 & (b == 0)
        vfree = self.vfree0 & (vb == 0) & free.all(axis=0)
        return free, vfree

    def regions(self, free, vfree, src, tgt):
        """(reachable region from src, from tgt, joined?) as bool (NL, H, W) masks."""
        labs, f = tg._labels(free.astype(np.uint8), vfree.astype(np.uint8))
        mx = max(int(l.max()) for l in labs) if labs else 0
        root = np.array([f(x) for x in range(mx + 1)], np.int64)
        R_ = np.stack([np.where(l > 0, root[l], 0) for l in labs])
        rs = set(np.unique(R_[src & free])) - {0}
        rt = set(np.unique(R_[tgt & free])) - {0}
        ms = np.isin(R_, list(rs)) if rs else np.zeros(R_.shape, bool)
        mt = np.isin(R_, list(rt)) if rt else np.zeros(R_.shape, bool)
        return ms, mt, bool(rs & rt)

    def border(self, region, drop):
        """nets (not in drop) whose keep-out touches the region: a corridor out of it must cross one of them."""
        if not region.any():
            return set()
        dil = np.stack([ndimage.binary_dilation(region[l], structure=np.ones((3, 3), bool)) for l in range(region.shape[0])])
        vreg = region.any(axis=0)
        out = set()
        for n in self.nets:
            if n in drop:
                continue
            if (self.blk[n] & dil).any() or (self.vblk[n] & vreg).any():
                out.add(n)
        return out

    def blocker_sets(self, src, tgt, max_b=MAX_B, movable=lambda n: True, log=None):
        """minimum blocker sets: [(set tuple, reach)] of the smallest size that joins src and tgt (all sets of that
        size found from the frontier), plus, if every one of them holds a net that cannot move, the next size's sets
        of movable nets only.  [()] when src and tgt are already joined."""
        free, vfree = self.space()
        ms, mt, ok = self.regions(free, vfree, src, tgt)
        if ok:
            return [((), 0)]
        frontier = [((), ms, mt)]
        found = []
        seen = set()
        for size in range(1, max_b + 1):
            cands = set()
            for S, ms_, mt_ in frontier:
                for x in self.border(ms_, S) | self.border(mt_, S):
                    T = tuple(sorted(set(S) | {x}))
                    if T not in seen:
                        seen.add(T)
                        cands.add(T)
            nxt = []
            for T in sorted(cands):
                free, vfree = self.space(T)
                ms_, mt_, ok = self.regions(free, vfree, src, tgt)
                if ok:
                    found.append((T, size))
                else:
                    nxt.append((int(ms_.sum() + mt_.sum()), T, ms_, mt_))
            if found and any(all(movable(n) for n in T) for T, _ in found):
                break
            nxt.sort(key=lambda t: (-t[0], t[1]))
            frontier = [(T, a, b) for _, T, a, b in nxt[:FRONTIER]]
            if log:
                log("    oracle size %d: %d sets tested, %d joining" % (size, len(cands), len(found)))
            if not frontier:
                break
        return found

    def corridor(self, S, src, tgt, w, vcost=xr.VIA_MM, ban=(), ban_end=()):
        """A* in the space with S removed, the blockers' cells penalised: (states, length mm, via count, nets the
        path crosses) or None."""
        free, vfree = self.space(S)
        if vcost is None:
            vfree = np.zeros_like(vfree)
            vcost = xr.VIA_MM
        if ban:
            vfree = vfree.copy()
            tmp = np.zeros(vfree.shape, np.uint8)
            for (x, y) in ban:
                self.ras.stamp_seg(tmp, (x, y), (x, y), BAN_R)
            vfree &= tmp == 0
        if ban_end:
            tmp = np.zeros(vfree.shape, np.uint8)
            for (x, y) in ban_end:
                self.ras.stamp_seg(tmp, (x, y), (x, y), BAN_R)
            src = src & (tmp == 0)[None]
            tgt = tgt & (tmp == 0)[None]
        pen = np.zeros(free.shape, np.float32)
        for n in S:
            pen[self.blk[n]] += CROSS_PEN
        src_ = (src & free).astype(np.uint8)
        tgt_ = (tgt & free).astype(np.uint8)
        if not src_.any() or not tgt_.any():
            return None
        ii, jj = np.nonzero(tgt_.any(axis=0))
        tb = np.array([ii.min(), ii.max(), jj.min(), jj.max()], np.int64)
        states, nexp = xr._astar(free.astype(np.uint8), vfree.astype(np.uint8), src_, tgt_, tb, self.ras.h,
                                 xr.BEND45, xr.BEND90, vcost, xr.MAXEXP, pen)
        if determ.ON:
            determ.charge(xr.EXP_S * nexp)
        if len(states) == 0:
            return None
        ras = self.ras
        ND = 9
        cells = []
        for st in states.tolist():
            c = st // ND
            j = c % ras.W; c2 = c // ras.W; i = c2 % ras.H; l = c2 // ras.H
            cells.append((l, i, j))
        L = 0.0
        nv = 0
        crossed = set()
        for k, (l, i, j) in enumerate(cells):
            if k:
                l0, i0, j0 = cells[k - 1]
                if l0 != l:
                    nv += 1
                    for n in S:
                        if self.vblk[n][i, j]:
                            crossed.add(n)
                else:
                    L += math.hypot(i - i0, j - j0) * ras.h
            for n in S:
                if self.blk[n][l, i, j]:
                    crossed.add(n)
        return states, L, nv, sorted(crossed)


def own_copper(R, route, net, fr, gm, ras):
    """(NL, H, W) bool: centrelines of own-net tracks that an END POINT anchors in the group, and own vias in it.
    (pourfix.own_copper takes a track by its midpoint: a main-group track that only crosses the group's fill is not
    joined to it by KiCad, and must not be a corridor end.)"""
    M = np.zeros((ras.NL, ras.H, ras.W), np.uint8)
    L = list(R.g.layers)
    s_ = fr.raster.step
    tol = 0.75 * ras.h

    def ing(layer, x, y):
        if layer not in gm:
            return False
        i0, j0, m, _ = gm[layer]
        i = int(math.floor((y - fr.raster.y0) / s_)) - i0; j = int(math.floor((x - fr.raster.x0) / s_)) - j0
        return 0 <= i < m.shape[0] and 0 <= j < m.shape[1] and bool(m[i, j])
    x0, y0 = ras.x0, ras.y0
    x1, y1 = ras.x0 + ras.W * ras.h, ras.y0 + ras.H * ras.h
    for sg in route["segments"]:
        if sg["net"] != net:
            continue
        a, b = sg["a"], sg["b"]
        if max(a[0], b[0]) < x0 or min(a[0], b[0]) > x1 or max(a[1], b[1]) < y0 or min(a[1], b[1]) > y1:
            continue
        if ing(sg["layer"], a[0], a[1]) or ing(sg["layer"], b[0], b[1]):
            ras.stamp_seg(M[L.index(sg["layer"])], a, b, tol)
    for v in route["vias"]:
        if v["net"] != net or not (x0 <= v["x"] <= x1 and y0 <= v["y"] <= y1):
            continue
        if any(ing(l, v["x"], v["y"]) for l in L):
            for li in range(ras.NL):
                ras.stamp_seg(M[li], (v["x"], v["y"]), (v["x"], v["y"]), tol)
    return M.astype(bool)


def oracle_box(R, fr, G, main, gs, gm, P, w, route, layers, grows=BOXES):
    """the smallest box (group box grown by BOXES) that holds main-group anchor cells; returns (Oracle, src, tgt)."""
    gb = pf.group_bbox(fr, gs)
    ob = R.g.outline.bounds
    for grow in grows:
        bx = xr._grow(gb, grow)
        bx = (max(bx[0], ob[0]), max(bx[1], ob[1]), min(bx[2], ob[2]), min(bx[3], ob[3]))
        area = (bx[2] - bx[0]) * (bx[3] - bx[1])
        h = math.ceil(max(OR_HMIN, math.sqrt(area / OR_CELLS)) / 0.005) * 0.005
        O = Oracle(R, route, P, w, bx, h)
        ras = O.ras
        scu = (pf.pad_centres(R, ras, P, G, layers, fr, gs).astype(bool) | own_copper(R, route, P, fr, gs, ras)) & O.free0
        tcu = (pf.pad_centres(R, ras, P, main, layers, fr, gm).astype(bool) | own_copper(R, route, P, fr, gm, ras)) & O.free0
        src = (pf.sample(fr, gs, ras, layers).astype(bool) & O.free0) | scu
        tgt = (pf.sample(fr, gm, ras, layers).astype(bool) & O.free0) | tcu

        def apart(a, b):
            # the raster puts a cell in both (an own track of the main group crossing the group's fill without an
            # end point in it: KiCad does not join them): the join must be a real piece between distinct cells
            if (a & b).any():
                a2 = a & ~b
                if a2.any():
                    return a2
            return a
        src = apart(src, tgt)
        scu = apart(scu, tcu)
        # corridor ends on own COPPER first (pads, anchored tracks, vias: KiCad's item joins are exact), then
        # anywhere in the groups' predicted fill (an end point at least END_DEPTH inside it)
        O.ends = [(scu, tcu)] if scu.any() and tcu.any() else []
        O.ends.append((src, tgt))
        if tgt.any() and src.any():
            return O, src, tgt, bx
    return None


# ---------------------------------------------------------------------------------------------- moves
def _lay_join(R, O, P, w, states):
    """the corridor path as P's copper (pourfix's run / via conversion)."""
    return pf.path_to_copper(R, O.ras, P, w, states)


def _validate(R, route0, new, nets, P, viol0_n, pour_nets, model, su, sc0, strict=None, keys0=None):
    """strict = (strict fill model, its score of route0): the move must not do worse under the strict model (fill
    necks a little wider than min_w required) than under the default one: a moved signal can leave a pour joined
    only through a neck at min_w, which the default model fills and KiCad may not."""
    box = xr.changed_box(route0, new, nets | {P})
    vloc = xr.local_check(R, new, nets | {P}, box)
    if vloc and su.get("pour_movable"):
        # R5-1 (c): violations that were already there (a moved net in a tangle the move did not cause) do not
        # block the move; only net pairs whose local violation count rises do (pnr/pourmove.py)
        import pourmove
        vloc = pourmove.new_violations(R, route0, nets | {P}, box, vloc)
    if vloc:
        return False, "%d violations, e.g. %s" % (len(vloc), vloc[:2]), None
    for n in sorted(nets):
        b0 = pull.net_islands(R, n, [s for s in route0["segments"] if s["net"] == n],
                              [v for v in route0["vias"] if v["net"] == n])
        b1 = pull.net_islands(R, n, [s for s in new["segments"] if s["net"] == n],
                              [v for v in new["vias"] if v["net"] == n])
        if b1 > max(b0, 1):
            return False, "islands %s %d > %d" % (n, b1, b0), None
    vall = geomcheck.check(R, new)
    if len(vall) > viol0_n:
        return False, "board violations %d > %d" % (len(vall), viol0_n), None
    fr1 = pf.predict(R, su, new, model)
    sc1 = pf.score(fr1, pour_nets)
    chained = 0
    if sc1 >= sc0 and keys0 is not None:
        # the move joined its group but stranded another one (a moved signal walls a pad or a fill piece):
        # one own-net join for each NEW stranded group (pourfix's exact join, nothing else moves), then judge
        for n in sorted(pour_nets):
            if n not in fr1.nets:
                continue
            for G in sorted(fr1.nets[n].stranded, key=lambda G: (G.area, pf.gkey(n, G))):
                if pf.gkey(n, G) in keys0 or n not in fr1.nets:
                    continue
                r = pf.try_group(R, su, new, fr1, n, G, fr1.nets[n].main, xr.Work(), lambda s_: None)
                if r is None:
                    continue
                f2 = pf.predict(R, su, r[0], model)
                if pf.score(f2, pour_nets) < sc1:
                    new, fr1, sc1 = r[0], f2, pf.score(f2, pour_nets)
                    chained += 1
                break
        if chained:
            vall = geomcheck.check(R, new)
            if len(vall) > viol0_n:
                return False, "board violations %d > %d after chained joins" % (len(vall), viol0_n), None
    frs1, ss0, ss1 = None, 0, 0
    if strict is not None:
        sm, ss0 = strict
        frs1 = pf.predict(R, su, new, sm)
        ss1 = pf.score(frs1, pour_nets)
    if sc1 > sc0 or sc1 + ss1 >= sc0 + ss0:
        left = ["%s:%s" % (n, "/".join(G.pads[:2]) or "(%.1f,%.1f)" % G.pt[:2]) for n in sorted(pour_nets)
                if n in fr1.nets for G in fr1.nets[n].stranded]
        return False, "pour score %d -> %d, at-risk %d -> %d (stranded %s, starved %d)" % (
            sc0, sc1, ss0, ss1, left, len(fr1.starved)), None
    return True, "ok, pour score %d -> %d, at-risk %d -> %d%s" % (
        sc0, sc1, ss0, ss1, ", %d chained joins" % chained if chained else ""), (fr1, sc1, len(vall), frs1, ss1, new)


def near_nets(R, route, box, d, exclude, is_sig):
    """signal nets with copper within d of box (sorted by distance, then name)."""
    B = shapely.box(*box)
    best = {}
    for s in route["segments"]:
        n = s["net"]
        if n in exclude or not is_sig(n):
            continue
        dd = B.distance(xr._geom(s)) - s["w"] / 2
        if dd <= d and dd < best.get(n, 1e9):
            best[n] = dd
    for v in route["vias"]:
        n = v["net"]
        if n in exclude or not is_sig(n):
            continue
        dd = B.distance(Point(v["x"], v["y"])) - v["d"] / 2
        if dd <= d and dd < best.get(n, 1e9):
            best[n] = dd
    return [n for n in sorted(best, key=lambda n: (round(best[n], 4), n))]


def _strip_extra(R, cur, n, hint, fullbig=False):
    """a blocker of a blocker: full rip for a net with few pads (or any net with fullbig), else its chains nearest
    the hint box."""
    if fullbig or len(xr.net_pads(R, n)) <= xr.FULL_MAX_PADS:
        return xr.strip_net(R, cur, n, "full", [])
    L0 = R.g.layers[0]
    pts = [(n, n, L0, x, y, 0.0) for x in (hint[0], (hint[0] + hint[2]) / 2, hint[2])
           for y in (hint[1], (hint[1] + hint[3]) / 2, hint[3])]
    return tg._strip(R, cur, n, dict(pts=pts), [], False)


def try_set(R, su, route, O, src, tgt, P, S, widths_P, work, log, check, extra=(), fullbig=False):
    """yield move: P's join in the corridor of S, then every net of S (and the blockers-of-blockers in extra)
    reconnected around it.  Returns ((new route, record, check result) or None, fails [(net, state, hint)])."""
    fails = []
    seen = set()
    for w in widths_P:
        variants = [(e, vc, (), ()) for e in range(len(O.ends)) for vc in VCOSTS]
        while variants:
            e, vcost, ban, bane = variants.pop(0)
            cor = O.corridor(S, O.ends[e][0], O.ends[e][1], w, vcost, ban=ban, ban_end=bane)
            if cor is None:
                continue
            states, Lc, nv, crossed = cor
            cu = _lay_join(R, O, P, w, states)
            if cu is None:
                continue
            jsegs, jvias = cu
            pk = tuple(sorted((s["layer"], tuple(s["a"]), tuple(s["b"])) for s in jsegs)) + \
                tuple(sorted((v["x"], v["y"]) for v in jvias))
            if pk in seen:
                continue
            seen.add(pk)
            is_sig = xr.signal_nets(R)
            crossed = [n for n in S if n in crossed]
            ex = [n for n in extra if n not in crossed]
            moved = crossed + ex
            box = xr._bbox([xr._geom(s) for s in jsegs] + [Point(v["x"], v["y"]) for v in jvias])
            cur0 = dict(segments=route["segments"] + jsegs, vias=route["vias"] + jvias)
            viol = xr.local_check(R, cur0, {P}, box)
            bad = sorted({str(v[1] if v[0] == P else v[0]) for v in viol} - set(crossed) - {P})
            if bad and (len(moved) + len(set(bad) - set(ex)) > MAX_MOVE or not all(is_sig(n) for n in bad)):
                # the join also hits a fixed item or too many nets outside the set (the oracle raster is coarser
                # than the exact check): not this corridor
                VERB(log, "      join %s w %.3f: also violates %s" % (P, w, bad[:3]))
                continue
            if bad:
                # ... a signal net next to the corridor: it moves too
                crossed = crossed + [n for n in bad if n not in crossed]
                ex = [n for n in ex if n not in crossed]
                moved = crossed + ex
            orders = [moved]
            if len(moved) > 1:
                orders += [list(reversed(moved))]
                if ex:
                    orders += [ex + crossed]
            for mode in ("local", "full"):
                if mode == "full" and not fullbig and all(len(xr.net_pads(R, n)) > xr.FULL_MAX_PADS for n in crossed):
                    continue
                for order in orders:
                    cur = dict(segments=list(cur0["segments"]), vias=list(cur0["vias"]))
                    hints = {}
                    for n in crossed:
                        m = mode if (fullbig or len(xr.net_pads(R, n)) <= xr.FULL_MAX_PADS) else "local"
                        vn = [v for v in viol if n in v[:2]]
                        hints[n] = xr.strip_net(R, cur, n, m, vn)
                    for n in ex:
                        hints[n] = _strip_extra(R, cur, n, box, fullbig)
                    ok = True
                    bad_n = None
                    with tg.lifted(R, route, moved, log):
                        for n in order:
                            st = dict(segments=list(cur["segments"]), vias=list(cur["vias"]))
                            if not xr.connect(R, cur, n, xr.net_width(R, route, n), hints.get(n), work, log):
                                ok = False
                                bad_n = n
                                fails.append((n, st, hints.get(n) or box))
                                break
                    if not ok:
                        VERB(log, "      %s %s/%s: %s does not reconnect" % (P, "+".join(order), mode, bad_n))
                        continue
                    good, why, res = check(cur, set(moved))
                    VERB(log, "      %s %s/%s w %.3f via %s: %s; join %s" % (
                        P, "+".join(order) or "-", mode, w, vcost, why,
                        ["%s %s-%s" % (s_["layer"], s_["a"], s_["b"]) for s_ in jsegs[:4]] +
                        ["via %.3f,%.3f" % (v_["x"], v_["y"]) for v_ in jvias[:2]]))
                    if not good and why.startswith("pour") and len(ban) + len(bane) < MAX_BAN and                             not any(v_[:2] == (e, vcost) and (v_[2] or v_[3]) for v_ in variants):
                        # legal, but the pour score did not drop: a join via that cuts a fill (another pour net's
                        # plane), or a join whose end does not anchor (a pad joined only through its anchor shape):
                        # the same variant with that via site / those ends banned
                        if jvias:
                            variants.insert(0, (e, vcost, tuple(ban) + tuple((v_["x"], v_["y"]) for v_ in jvias), bane))
                        else:
                            ends = [jsegs[0]["a"], jsegs[-1]["b"]]
                            variants.insert(0, (e, vcost, ban, tuple(bane) + tuple(tuple(p_) for p_ in ends)))
                    if good:
                        rec = dict(net=P, blockers=list(crossed), extra=list(ex), mode=mode, order=order, w=w,
                                   join_mm=round(Lc, 2), join_vias=nv, why=why)
                        return (cur, rec, res), fails
                    if not moved:
                        break
    return None, fails


def VERB(log, s):
    log(s)


def tangent_joins(R, route, nets, log=print):
    """pour-net tracks that pass a pad of their own net with a gap or a bare touch (no overlap of TOUCH): the fill
    model's raster calls them joined, KiCad (overlap rule) does not, and no fill reaches a pad walled in by tracks.
    pourfix.end_joins covers free track ENDS; this covers tracks whose corner / side only grazes the pad.  Each pad
    with no solid own-net track, via or end on it gets a short stub from the nearest track centreline point into the
    pad (shrunk), when that stub is exactly legal.  Returns the added segments (route updated in place)."""
    from shapely.ops import nearest_points
    g = R.g
    O = pull.Obstacles(R, route)
    added = []
    for net in sorted(nets):
        segs = [s for s in route["segments"] if s["net"] == net]
        vias = [v for v in route["vias"] if v["net"] == net]
        for p in sorted(xr.net_pads(R, net), key=lambda p: (p["ref"], p["num"])):
            P_ = p["poly"]
            pls = {g.layers[l] for l in p["layers"]}
            if any(P_.distance(Point(v["x"], v["y"])) <= v["d"] / 2 - pf.TOUCH for v in vias):
                continue
            solid = False
            near = []
            for k, sg in enumerate(segs):
                if sg["layer"] not in pls:
                    continue
                d = P_.distance(xr._geom(sg))
                r = sg["w"] / 2
                if d <= r - pf.TOUCH:
                    solid = True
                    break
                if d <= r + pf.JOIN_GAP:
                    near.append((round(d, 6), k, sg))
            if solid or not near:
                continue
            near.sort(key=lambda t: (t[0], t[1]))
            for d, k, sg in near:
                G = xr._geom(sg)
                Pin = P_.buffer(-min(0.03, 0.25 * min(p["W"], p["H"])))
                if Pin.is_empty:
                    continue
                a, b = nearest_points(G, Pin)
                q0 = pull.R5((a.x, a.y)); q1 = pull.R5((b.x, b.y))
                if math.dist(q0, q1) < 1e-4 or not O.ok(net, sg["layer"], [q0, q1], sg["w"]):
                    continue
                st = dict(net=net, layer=sg["layer"], w=sg["w"], a=list(q0), b=list(q1))
                added.append(st)
                log("  replan: tangent join %s %s.%s %s gap %.3f" % (net, p["ref"], p["num"], sg["layer"], d - sg["w"] / 2))
                break
    if added:
        box = xr._bbox([xr._geom(s) for s in added])
        v0 = {tuple(v[:3]) + (round(v[3], 3), round(v[4], 3)) for v in xr.local_check(R, route, nets, box)}
        route["segments"] += added
        v1 = [v for v in xr.local_check(R, route, nets, box)
              if tuple(v[:3]) + (round(v[3], 3), round(v[4], 3)) not in v0]
        if v1:
            keep = [s for s in added if not any(xr._geom(s).distance(Point(v[3], v[4])) < 0.3 for v in v1)]
            ids = {id(s) for s in added} - {id(s) for s in keep}
            route["segments"] = [s for s in route["segments"] if id(s) not in ids]
            log("  replan: %d tangent joins dropped (exact violations)" % len(ids))
            added = keep
    return added


def harden_anchors(R, su, route, nets, model, log=print):
    """pour-net track ends that join a fill piece only through a SHALLOW anchor: a free end (no other own segment
    end, via or pad there) whose point lies in the net's predicted fill less than ANCHOR_DEPTH from the fill edge.
    The model's anchor test is lenient by a raster cell; KiCad tests the end point against its exact fill polygon,
    which can stop just short of it.  Such an end is extended along its own direction (same width) until it lies
    ANCHOR_DEPTH deep, when the extension is exactly legal.  Returns the number of extended ends (route updated in
    place)."""
    fr = pf.predict(R, su, route, model)
    ras = fr.raster
    s_ = ras.step
    O = pull.Obstacles(R, route)
    g = R.g
    ext = 0
    depth = {}
    for net in sorted(nets):
        segs = [sg for sg in route["segments"] if sg["net"] == net]
        if not segs:
            continue
        vias = [(v["x"], v["y"]) for v in route["vias"] if v["net"] == net]
        pads = [p for p in xr.net_pads(R, net)]
        cnt = collections.Counter()
        for sg in segs:
            cnt[(sg["layer"], pull.R5(sg["a"]))] += 1; cnt[(sg["layer"], pull.R5(sg["b"]))] += 1
        for sg in segs:
            L = sg["layer"]
            if (net, L) not in depth:
                F = fr.fill(net, L)
                depth[(net, L)] = ndimage.distance_transform_edt(F) * s_ if F.any() else None
            D = depth[(net, L)]
            if D is None:
                continue
            for e, o in ((pull.R5(sg["a"]), sg["b"]), (pull.R5(sg["b"]), sg["a"])):
                if cnt[(L, e)] != 1 or any(math.hypot(e[0] - x, e[1] - y) < 1e-3 for x, y in vias):
                    continue
                E = Point(e)
                if any(L in [g.layers[l] for l in p["layers"]] and p["poly"].distance(E) < 1e-6 for p in pads):
                    continue
                i = int(math.floor((e[1] - ras.y0) / s_)); j = int(math.floor((e[0] - ras.x0) / s_))
                if not (0 <= i < D.shape[0] and 0 <= j < D.shape[1]):
                    continue
                d0 = D[i, j]
                if d0 <= 0 or d0 >= ANCHOR_DEPTH:
                    continue            # not in the fill (not an anchor) / deep enough
                L_ = math.dist(e, o)
                if L_ < 1e-6:
                    continue
                ux, uy = (e[0] - o[0]) / L_, (e[1] - o[1]) / L_
                best = None
                for k in range(1, int(ANCHOR_EXT / 0.025) + 1):
                    q = pull.R5((e[0] + ux * 0.025 * k, e[1] + uy * 0.025 * k))
                    i2 = int(math.floor((q[1] - ras.y0) / s_)); j2 = int(math.floor((q[0] - ras.x0) / s_))
                    if not (0 <= i2 < D.shape[0] and 0 <= j2 < D.shape[1]) or D[i2, j2] <= 0:
                        break
                    if D[i2, j2] >= ANCHOR_DEPTH + s_:
                        best = q
                        break
                if best is None or not O.ok(net, L, [e, best], sg["w"]):
                    continue
                new = dict(net=net, layer=L, w=sg["w"], a=list(e), b=list(best))
                route["segments"].append(new)
                ext += 1
                log("  replan: anchor %s %s (%.3f, %.3f) depth %.3f -> extended %.3f mm" % (
                    net, L, e[0], e[1], d0, math.dist(e, best)))
    return ext


def diagnose(R, su, route, log=print, model=None, max_b=MAX_B):
    """oracle only: per stranded group, the blocker sets and corridors.  Returns a list of dicts."""
    nets = pf.zone_nets(su)
    is_sig = xr.signal_nets(R)
    model = model or pf.make_model(R, su)
    fr = pf.predict(R, su, route, model)
    layers = list(R.g.layers)
    out = []
    for P in sorted(nets):
        nr = fr.nets.get(P)
        if nr is None:
            continue
        for G in nr.stranded:
            rec = dict(net=P, pads=list(G.pads), area=round(G.area, 3),
                       pt=None if G.pt is None else [round(G.pt[0], 3), round(G.pt[1], 3), G.pt[2]])
            gs = pf.group_masks(fr, P, G)
            gm = pf.group_masks(fr, P, nr.main)
            if not gs:
                rec["why"] = "group has no raster cells"
                out.append(rec); continue
            w = pf.widths(R, su, P)[-1]
            ob = oracle_box(R, fr, G, nr.main, gs, gm, P, w, route, layers)
            if ob is None:
                rec["why"] = "main group not within %.0f mm" % BOXES[-1]
                out.append(rec); continue
            O, src, tgt, bx = ob
            sets = O.blocker_sets(src, tgt, max_b=max_b, movable=is_sig, log=log)
            rec["box"] = [round(x, 2) for x in bx]
            rec["h"] = O.ras.h
            rec["sets"] = []
            for T, size in sets[:12]:
                cor = O.corridor(T, src, tgt, w)
                d = dict(blockers=list(T), movable=all(is_sig(n) for n in T))
                if cor is not None:
                    d.update(corridor_mm=round(cor[1], 2), vias=cor[2], crossed=cor[3])
                rec["sets"].append(d)
            log("  %s %s (%.2f mm2 at %s): %d blocker sets, e.g. %s" % (
                P, "/".join(G.pads[:4]) or "-", G.area, rec["pt"], len(sets), rec["sets"][:3]))
            out.append(rec)
    return out, fr


def run(R, route, su, log=print, budget_min=None, max_b=None):
    """returns (new route, info).  route is not modified."""
    t_wall = time.time()
    v0 = determ.now()
    budget = 60.0 * float(budget_min if budget_min is not None else su.get("replan_min", 30.0))
    max_b = MAX_B if max_b is None else max_b
    nets = pf.zone_nets(su)
    is_sig = xr.signal_nets(R)
    route = dict(segments=[dict(s) for s in route["segments"]], vias=[dict(v) for v in route["vias"]])
    info = dict(moves=[], failed=[])
    if not nets:
        return route, info
    model = pf.make_model(R, su)
    smodel = pf.make_model(R, su, **STRICT_KW) if STRICT_KW is not None else None
    tj = tangent_joins(R, route, nets, log)
    info["tangent_joins"] = len(tj)
    if ANCHOR_DEPTH:
        base = dict(segments=list(route["segments"]), vias=list(route["vias"]))
        sc_b = pf.score(pf.predict(R, su, base, model), nets)
        nv_b = len(geomcheck.check(R, base))
        n_ext = harden_anchors(R, su, route, nets, model, log)
        if n_ext and (pf.score(pf.predict(R, su, route, model), nets) > sc_b or
                      len(geomcheck.check(R, route)) > nv_b):
            log("  replan: anchor extensions dropped (pour score / exact violations)")
            route = base
            n_ext = 0
        info["anchor_ext"] = n_ext
    fr = pf.predict(R, su, route, model)
    sc = pf.score(fr, nets)
    nviol = len(geomcheck.check(R, route))
    frs = pf.predict(R, su, route, smodel) if smodel is not None else None
    ss = pf.score(frs, nets) if smodel is not None else 0
    info["before"] = dict(score=sc, at_risk=ss, violations=nviol,
                          predicted={n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets})
    log("replan: pour score %d, at-risk %d, %d exact violations" % (sc, ss, nviol))
    layers = list(R.g.layers)
    work = xr.Work()
    tried = set()
    while sc + ss > 0 and determ.now() - v0 < budget:
        cand = []
        for t, F_ in ((0, fr), (1, frs)):
            if F_ is None:
                continue
            for P in sorted(nets):
                nr = F_.nets.get(P)
                if nr is None:
                    continue
                for G in nr.stranded:
                    k = (t,) + pf.gkey(P, G)
                    if k not in tried:
                        cand.append((t, G.area, len(G.pads), k, P, G))
        if not cand:
            break
        # groups the default model strands first, then the at-risk model's (smallest first)
        cand.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
        progress = False
        for t, area, npad, k, P, G in cand:
            F_ = fr if t == 0 else frs
            if determ.now() - v0 > budget:
                log("replan: budget used")
                break
            tried.add(k)
            nr = F_.nets[P]
            gs = pf.group_masks(F_, P, G)
            gm = pf.group_masks(F_, P, nr.main)
            name = ("at-risk " if t else "") + ("/".join(G.pads[:3]) or ("(%.2f, %.2f)" % G.pt[:2] if G.pt else "-"))
            if not gs or not gm:
                continue
            wP = pf.widths(R, su, P)
            keys0 = {pf.gkey(n_, G_) for n_ in sorted(nets) if n_ in fr.nets for G_ in fr.nets[n_].stranded}
            done = None
            msets = []
            for grow in BOXES:
                if done is not None:
                    break
                ob = oracle_box(R, F_, G, nr.main, gs, gm, P, wP[-1], route, layers, grows=(grow,))
                if ob is None:
                    continue
                O, src, tgt, bx = ob
                sets = O.blocker_sets(src, tgt, max_b=max_b, movable=is_sig, log=log)
                msets = [T for T, _ in sets if all(is_sig(n) for n in T)]
                log("  replan %s %s (box +%.0f mm): blocker sets %s" % (P, name, grow, [list(T) for T, _ in sets[:8]]))
                if not msets:
                    log("  replan %s %s: no movable blocker set in the %.0f mm box" % (P, name, grow))
                    continue

                def ranked(T):
                    cor = O.corridor(T, src, tgt, wP[-1])
                    Lc = cor[1] if cor else 1e9
                    copper = sum(math.dist(s["a"], s["b"]) for s in route["segments"] if s["net"] in T)
                    return (len(T), round(Lc, 3), round(copper, 3), T)
                msets = sorted(msets, key=ranked)[:MAX_SETS]

                def check(new, S):
                    return _validate(R, route, new, S, P, nviol, nets, model, su, sc,
                                     strict=(smodel, ss) if smodel is not None else None, keys0=keys0)
                queue = [(T, (), False) for T in msets]
                qseen = set(queue)
                ntry = 0
                while queue and ntry < MAX_TRIES and determ.now() - v0 < budget:
                    T, ex, fb = queue.pop(0)
                    ntry += 1
                    if ex or fb:
                        log("    set %s + blockers of blockers %s%s" % (list(T), list(ex),
                                                                     " (many-pad nets fully ripped)" if fb else ""))
                    r, fails = try_set(R, su, route, O, src, tgt, P, T, wP, work, log, check, extra=ex, fullbig=fb)
                    if r is not None:
                        done = r
                        break
                    if not fb and any(len(xr.net_pads(R, n)) > xr.FULL_MAX_PADS for n in set(T) | set(ex)):
                        # a many-pad net kept its far copper: the same set once more with it fully ripped (tangle's
                        # fullbig)
                        k3 = (T, ex, True)
                        if k3 not in qseen:
                            qseen.add(k3)
                            queue.append(k3)
                    if len(T) + len(ex) >= MAX_MOVE:
                        continue
                    # blockers of the blockers: nets whose single removal makes the failing net connectable
                    ev = collections.Counter()
                    rank = {}
                    done_n = set()
                    for (n, st, hint) in fails:
                        if n in done_n or len(done_n) >= 2:
                            continue
                        done_n.add(n)
                        cands = near_nets(R, st, hint, NEAR, set(T) | set(ex) | {P, n}, is_sig)
                        for o in tg.blockers(R, st, n, xr.net_width(R, route, n), hint, cands, log):
                            ev[o] += 1
                            rank.setdefault(o, len(rank))
                    if ev:
                        log("    blockers of %s: %s" % (sorted(done_n), dict(ev)))
                    add = []
                    for o in sorted(ev, key=lambda o: (-ev[o], rank[o]))[:3]:
                        k2 = (T, tuple(sorted(set(ex) | {o})), fb)
                        if k2 not in qseen:
                            qseen.add(k2)
                            add.append(k2)
                    queue = add + queue
            if done is None:
                info["failed"].append(dict(net=P, group=name, why="no move validated", sets=[list(T) for T in msets]))
                log("  replan %s %s: no move validated" % (P, name))
                continue
            _, rec, (fr1, sc1, nv1, frs1, ss1, new) = done
            rec["group"] = name
            log("  replan %s %s: moved %s (%s), join %.2f mm %d vias; %s" % (
                P, name, "+".join(rec["blockers"]), rec["mode"], rec["join_mm"], rec["join_vias"], rec["why"]))
            info["moves"].append(rec)
            route, fr, sc, nviol, frs, ss = new, fr1, sc1, nv1, frs1, ss1
            rec["at_risk"] = bool(t)
            progress = True
            break
        if not progress:
            break
    info["after"] = dict(score=sc, at_risk=ss, violations=nviol,
                         predicted={n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets})
    info.update(searches=work.searches, expansions=work.exp, t_wall=round(time.time() - t_wall, 1),
                virtual_s=round(determ.now() - v0, 1) if determ.ON else None)
    log("replan: pour score %d -> %d, at-risk %d -> %d, %d moves, %d exact violations, %.0fs" % (
        info["before"]["score"], sc, info["before"]["at_risk"], ss, len(info["moves"]), nviol, time.time() - t_wall))
    return route, info


def stage(R, route, su, log=print, out=None):
    """the flow stage (setup "replan": true, after pour_fix): replan.run, then pourfix again on the moved copper
    (end joins, own-net joins the moves opened).  Writes out/route_pre_replan.json.  Returns (route, info)."""
    import json, os
    if out:
        json.dump(route, open(os.path.join(out, "route_pre_replan.json"), "w"))
    route, info = run(R, route, su, log=log)
    if info.get("moves") or info.get("tangent_joins") or info.get("anchor_ext"):
        route, info["pour_fix"] = pf.run(R, route, su, log=log)
    return route, info
