"""octigraph.py - exact-offset octilinear routing graph (ideas100 A12 / C16 / G01 + G02; prototype, standalone).

Not used by the flow.  The research notes (not included) have the measurements.

The uniform lattice samples track positions every 0.1 mm and loses about half a sample per passage; the gridless
tangent graph (gridless.py) has the exact positions but is any-angle and its negotiation diverges.  Here the
candidate track lines come from the obstacles themselves, in the 4 octilinear families (0, 90, 45, 135 degrees):

  * for every obstacle of the net's exact free space (gridless.Space: other copper, exact pad cores, holes, rule
    areas, thermals, ...; core geometry + distance D = clearance + half widths) the two support lines per family at
    exactly D from the core (the zero-slack position of a track packed against it), plus K repeats at the track
    pitch w + clr further out (the 2nd, 3rd ... track of a bundle);
  * lines parallel to every octilinear edge of a polygon obstacle (board edge, rule areas, rectangular pads);
  * via lines: support lines of the via obstacles at the via distance (zero-slack via centres);
  * "lanes" (G02): support lines of extra geometries, e.g. the copper of the other nets of a negotiation, at the
    exact pitch next to them (not obstacles);
  * the four lines through every source / target join point, the target tracks' own lines.

Each line is kept only near its origin (its obstacle's extent + EXT along the line), so the graph is dense where
the obstacles are and sparse in the open.  The graph is lazy: a node is a point; its successors are the next
crossing with a line of another family along each of the 8 octilinear rays (Hightower's escape lines, 8
directions; a ray need not run on a line, so a 45-degree jog can leave any node), validated with the exact
free-space covers test of gridless.Space.  Vias: at any node inside the exact via region.  Every path is exactly
octilinear and touches obstacles at zero slack where it has to.

connect() has exactroute.connect's contract (joins the net's islands in cur, soft = [(layer, a, b, D, pen)],
returns True / False / "unreachable"); lanes = [(layer or None, geometry, D)] adds G02 lines.
"""
import heapq, math

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point
from numba import njit

import gridless as GL

EPSL = 5e-5          # lines sit this much (mm) outside the exact offset (float safety; geomcheck tolerates 0.2 um)
K_PITCH = 0          # repeats at the track pitch beyond the zero-slack line (2: 17x expansions on AUX_1; G02 lanes do it)
EXT = 0.1            # a line extends this far (mm) beyond its obstacle's extent
EXT_PT = 1e9         # lines through target join points: the whole box
EXT_SRC = 0.3        # ... through source join points
MAXEXP = 60000       # A* expansions per search
HW = 1.3             # heuristic weight
TURN = GL.TURN       # cost per radian of bend
ACUTE = GL.ACUTE     # extra for a bend over 90 degrees
QKEY = 1e7           # node identity: coordinates rounded to 0.1 nm
LMERGE = 2e-5        # lines closer than this (mm) are one line (the first kept; within geomcheck's 0.2 um)
VIA_LINES = False    # support lines of the via obstacles (zero-slack via centres; 8x the lines, floods)
XLAYER = True        # each layer's line set includes the other layers' lines
OFFLINE_LIMIT = True # off-line rays only from line intersections (else the node set closes under rays: explodes)
PRUNE = True         # drop support lines whose foot point is buried (not in the free region)
VIA_PT_EXT = 0.3     # extent (mm) of the lines through those via points
VIA_REFL = False     # lines through the reflex vertices of the via region (zero-slack via spots)

# families: c = a x + b y (line offset), t = p x + q y (position along the line)
FA = np.array([0.0, 1.0, -1.0, 1.0]); FB = np.array([1.0, 0.0, 1.0, 1.0])
FP = np.array([1.0, 0.0, 1.0, 1.0]); FQ = np.array([0.0, 1.0, 1.0, -1.0])
FN = np.array([1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0)])        # |(a, b)|: offsets in c units = mm * FN
DIRS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], float)
DLEN = np.hypot(DIRS[:, 0], DIRS[:, 1])


def _fam_of_dir(k):
    """family a ray of direction k runs parallel to."""
    dx, dy = DIRS[k]
    for f in range(4):
        if abs(FA[f] * dx + FB[f] * dy) < 1e-12:
            return f
    return -1


DFAM = np.array([_fam_of_dir(k) for k in range(8)])


class LineSet:
    """candidate lines of one layer: per family sorted arrays (c, t0, t1)."""

    def __init__(self):
        self.raw = [[] for _ in range(4)]
        self.cand = [[] for _ in range(4)]      # lines kept only when their foot point is free: (c, t0, t1, fx, fy)

    def add(self, f, c, t0, t1):
        self.raw[f].append((c, t0, t1))

    def add_arr(self, f, c, t0, t1):
        if len(c):
            self.raw[f].append(np.stack([c, t0, t1], axis=1))

    def add_cand(self, f, c, t0, t1, feet):
        """feet: (n, 3, 2) points; the line is kept when any of them is free."""
        if len(c):
            self.cand[f].append(np.concatenate([np.stack([c, t0, t1], axis=1), np.asarray(feet, float).reshape(len(c), 6)], axis=1))

    def build(self, free=None):
        """free(points) -> bool array: candidate lines whose foot point (where the line touches its obstacle)
        is not in the free region are dropped (the obstacle is buried in other copper there)."""
        self.ncand = self.nkept = 0
        for f in range(4):
            if self.cand[f]:
                A = np.concatenate(self.cand[f])
                if free is not None and PRUNE:
                    ok = free(A[:, 3:5]) | free(A[:, 5:7]) | free(A[:, 7:9])
                else:
                    ok = np.ones(len(A), bool)
                self.ncand += len(A); self.nkept += int(ok.sum())
                if ok.any():
                    self.raw[f].append(A[ok, :3])
        self.cand = None
        C, T0, T1, off = [], [], [], [0]
        for f in range(4):
            parts = []
            for r in self.raw[f]:
                parts.append(np.asarray(r, float).reshape(-1, 3))
            A = np.concatenate(parts) if parts else np.zeros((0, 3))
            if len(A):
                # merge overlapping intervals of (nearly) the same line
                A = A[np.lexsort((A[:, 1], np.floor(A[:, 0] / (LMERGE * FN[f]))))]
                out = []
                for c, t0, t1 in A.tolist():
                    if out and abs(out[-1][0] - c) < LMERGE * FN[f] and t0 <= out[-1][2]:
                        if t1 > out[-1][2]:
                            out[-1][2] = t1
                        continue
                    out.append([c, t0, t1])
                A = np.asarray(out, float)
                A = A[np.lexsort((A[:, 1], A[:, 0]))]
            C.append(A[:, 0] if len(A) else np.zeros(0)); T0.append(A[:, 1] if len(A) else np.zeros(0))
            T1.append(A[:, 2] if len(A) else np.zeros(0))
            off.append(off[-1] + len(A))
        self.C = np.ascontiguousarray(np.concatenate(C)); self.T0 = np.ascontiguousarray(np.concatenate(T0))
        self.T1 = np.ascontiguousarray(np.concatenate(T1)); self.off = np.asarray(off, np.int64)
        self.n = int(off[-1])
        self.raw = None
        return self


@njit(cache=True)
def _next_cross(px, py, dx, dy, C, T0, T1, off, FA, FB, FP, FQ, smax, tol):
    """smallest s > tol (<= smax) with p + s d on a line of a family not parallel to d; -1 if none."""
    best = smax + 1.0
    for f in range(4):
        den = FA[f] * dx + FB[f] * dy
        if abs(den) < 1e-12:
            continue
        cp = FA[f] * px + FB[f] * py
        lo, hi = off[f], off[f + 1]
        if hi <= lo:
            continue
        if den > 0:
            # first index with C > cp + tol * den
            target = cp + tol * den
            a, b = lo, hi
            while a < b:
                m = (a + b) >> 1
                if C[m] <= target:
                    a = m + 1
                else:
                    b = m
            k = a
            while k < hi:
                s = (C[k] - cp) / den
                if s >= best:
                    break
                tx = px + s * dx; ty = py + s * dy
                t = FP[f] * tx + FQ[f] * ty
                if T0[k] - 1e-9 <= t <= T1[k] + 1e-9:
                    best = s
                    break
                k += 1
        else:
            target = cp + tol * den        # (den < 0: below cp)
            a, b = lo, hi
            while a < b:
                m = (a + b) >> 1
                if C[m] < target:
                    a = m + 1
                else:
                    b = m
            k = a - 1
            while k >= lo:
                s = (C[k] - cp) / den
                if s >= best:
                    break
                tx = px + s * dx; ty = py + s * dy
                t = FP[f] * tx + FQ[f] * ty
                if T0[k] - 1e-9 <= t <= T1[k] + 1e-9:
                    best = s
                    break
                k -= 1
    if best > smax:
        return -1.0
    return best


@njit(cache=True)
def _fams_at(px, py, C, T0, T1, off, FA, FB, FP, FQ, tol):
    """bitmask of the families with a line through (px, py)."""
    m = 0
    for f in range(4):
        lo, hi = off[f], off[f + 1]
        if hi <= lo:
            continue
        cp = FA[f] * px + FB[f] * py
        t = FP[f] * px + FQ[f] * py
        a, b = lo, hi
        while a < b:
            q = (a + b) >> 1
            if C[q] < cp - tol:
                a = q + 1
            else:
                b = q
        k = a
        while k < hi and C[k] <= cp + tol:
            if T0[k] - 1e-9 <= t <= T1[k] + 1e-9:
                m |= 1 << f
                break
            k += 1
    return m


def _coords(G):
    return shapely.get_coordinates(G)


def _support_lines(LS, G, D, ext, k_rep=0, pitch=0.0, edges=True):
    """support lines of core geometry G at distance D (both sides, 4 families), with k_rep repeats at pitch."""
    V = _coords(G)
    if not len(V):
        return
    for f in range(4):
        c = FA[f] * V[:, 0] + FB[f] * V[:, 1]
        t = FP[f] * V[:, 0] + FQ[f] * V[:, 1]
        n = FN[f]
        t0, t1 = t.min() - (D + ext) * n, t.max() + (D + ext) * n
        cs, fp = [], []
        nv = np.array([FA[f] / n, FB[f] / n])
        cmax, cmin = c.max(), c.min()
        # the contact points: both ends of the extreme edge (a side parallel to the family) and its middle
        km = np.nonzero(c >= cmax - 1e-9)[0]; kn = np.nonzero(c <= cmin + 1e-9)[0]
        Pm = [V[km[np.argmin(t[km])]], V[km[np.argmax(t[km])]]]; Pm.append((Pm[0] + Pm[1]) / 2)
        Pn = [V[kn[np.argmin(t[kn])]], V[kn[np.argmax(t[kn])]]]; Pn.append((Pn[0] + Pn[1]) / 2)
        for k in range(k_rep + 1):
            dm = D + EPSL + k * pitch
            d = dm * n
            cs += [cmax + d, cmin - d]
            fp.append([q + dm * nv for q in Pm]); fp.append([q - dm * nv for q in Pn])
        LS.add_cand(f, np.asarray(cs), np.full(len(cs), t0), np.full(len(cs), t1), np.asarray(fp))
    # octilinear edges of polygons (non-convex shapes: the support lines miss their inner edges)
    if edges and G.geom_type in ("Polygon", "MultiPolygon") and len(V) > 4:
        for poly in GL._polys(G):
            for ring in [poly.exterior] + list(poly.interiors):
                c_ = np.asarray(ring.coords)
                if len(c_) > 64:
                    continue
                for a, b in zip(c_[:-1], c_[1:]):
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
                        continue
                    for f in range(4):
                        if abs(FA[f] * dx + FB[f] * dy) < 1e-9:
                            c0 = FA[f] * a[0] + FB[f] * a[1]
                            ta, tb = FP[f] * a[0] + FQ[f] * a[1], FP[f] * b[0] + FQ[f] * b[1]
                            n = FN[f]
                            d = (D + EPSL) * n
                            LS.add(f, c0 + d, min(ta, tb) - (D + ext) * n, max(ta, tb) + (D + ext) * n)
                            LS.add(f, c0 - d, min(ta, tb) - (D + ext) * n, max(ta, tb) + (D + ext) * n)


def _point_lines(LS, P, ext):
    for f in range(4):
        if not len(P):
            continue
        c = FA[f] * P[:, 0] + FB[f] * P[:, 1]
        t = FP[f] * P[:, 0] + FQ[f] * P[:, 1]
        LS.add_arr(f, c, t - ext * FN[f], t + ext * FN[f])


class Graph:
    """the lazy exact-offset graph of one net in one gridless.Space."""

    def __init__(self, sp, net, w, src, tgt, tsg, lanes=()):
        R = sp.R
        self.sp = sp
        NL = sp.NL
        pitch = w + R.clr(net)
        bx0, by0, bx1, by1 = sp.box
        self.smax = math.hypot(bx1 - bx0, by1 - by0) + 1.0
        self.lines = []
        E = R.edge_net.get(net, R.EDGE) if getattr(R, "edge_net", None) else R.EDGE
        Bx = shapely.box(*sp.box)
        outl = R.g.outline.intersection(Bx.buffer(1.0))
        vrefl = np.zeros((0, 2))
        if NL > 1 and not sp.V.is_empty:
            vrefl = GL._reflex(GL._orient(sp.V))[0] if VIA_REFL else np.zeros((0, 2))
            # zero-slack via slivers (often no reflex vertex): an interior point and every vertex (as gridless.Space)
            sl = [vrefl]
            for poly in GL._polys(sp.V):
                q = poly.point_on_surface()
                sl.append(np.array([[q.x, q.y]]))     # every via region component gets a via node
                if poly.area < GL.SLIVER_A:
                    sl.append(np.asarray(poly.exterior.coords)[:-1])
            vrefl = np.concatenate(sl)
            if len(vrefl):
                vrefl = vrefl[_via_ok(sp, vrefl)]
        for li in range(NL):
            LS = LineSet()
            for G, D in zip(sp._tg[li], sp._td[li]):
                k = K_PITCH if G.geom_type != "Polygon" or len(_coords(G)) <= 6 else 0
                _support_lines(LS, G, D, EXT, k, pitch)
            # board edge: lines parallel to its octilinear edges, inside
            if not outl.is_empty:
                for poly in GL._polys(outl):
                    for ring in [poly.exterior] + list(poly.interiors):
                        c_ = np.asarray(ring.coords)
                        for a, b in zip(c_[:-1], c_[1:]):
                            dx, dy = b[0] - a[0], b[1] - a[1]
                            for f in range(4):
                                if abs(FA[f] * dx + FB[f] * dy) < 1e-9 and (abs(dx) > 1e-9 or abs(dy) > 1e-9):
                                    c0 = FA[f] * a[0] + FB[f] * a[1]
                                    ta, tb = FP[f] * a[0] + FQ[f] * a[1], FP[f] * b[0] + FQ[f] * b[1]
                                    for k in range(K_PITCH + 1):
                                        d = (E + w / 2 + EPSL + k * pitch) * FN[f]
                                        LS.add(f, c0 + d, min(ta, tb), max(ta, tb))
                                        LS.add(f, c0 - d, min(ta, tb), max(ta, tb))
            # via lines (zero-slack via centres)
            if NL > 1 and VIA_LINES:
                for G, D in zip(sp._vg, sp._vd):
                    _support_lines(LS, G, D, EXT, 0, 0.0, edges=False)
            if NL > 1 and len(vrefl):
                _point_lines(LS, vrefl, VIA_PT_EXT)
            for (ly, G, D) in lanes:
                if ly is None or ly == li:
                    _support_lines(LS, G, D, EXT, 1, pitch, edges=False)
            _point_lines(LS, src[li], EXT_SRC)
            _point_lines(LS, tgt[li], EXT_PT)
            for a, b in tsg[li]:
                dx, dy = b[0] - a[0], b[1] - a[1]
                for f in range(4):
                    if abs(FA[f] * dx + FB[f] * dy) < 1e-9:
                        c0 = FA[f] * a[0] + FB[f] * a[1]
                        ta, tb = FP[f] * a[0] + FQ[f] * a[1], FP[f] * b[0] + FQ[f] * b[1]
                        LS.add(f, c0, min(ta, tb), max(ta, tb))
            Fg = sp.Fp[li]
            if NL > 1:
                # via lines are kept where a via could stand or a track can run
                def free(P, Fg=Fg):
                    return shapely.contains_xy(Fg, P[:, 0], P[:, 1]) | _via_free(sp, P)
            else:
                def free(P, Fg=Fg):
                    return shapely.contains_xy(Fg, P[:, 0], P[:, 1])
            self.lines.append(LS.build(free))
        if XLAYER and NL > 1:
            # every layer gets the other layers' lines too: a via then stands on a line crossing of both layers
            # (a via landing off the other layer's lines cannot enter its zero-slack corridors)
            own = self.lines
            self.lines = []
            for li in range(NL):
                LS = LineSet()
                for L_ in own:
                    for f in range(4):
                        a_, b_ = L_.off[f], L_.off[f + 1]
                        LS.add_arr(f, L_.C[a_:b_], L_.T0[a_:b_], L_.T1[a_:b_])
                self.lines.append(LS.build())
        self._via = {}

    def nlines(self):
        return sum(L.n for L in self.lines)

    def rays(self, li, x, y, skip=-1, din=-1):
        """successors along the 8 rays.  A point on lines of two families or more (an intersection; also a point on
        no line: a source / via landing) may leave in every direction; a point on one family only (where an
        off-line ray hit a line) may only follow that line or continue its ray: the node set stays finite (line
        intersections + one ray hit from each)."""
        L = self.lines[li]
        out = []
        m = _fams_at(x, y, L.C, L.T0, L.T1, L.off, FA, FB, FP, FQ, 2e-7) if OFFLINE_LIMIT else 0
        nf = (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)
        for k in range(8):
            if k == skip:
                continue
            if nf == 1 and k != din and not (m >> DFAM[k]) & 1:
                continue
            dx, dy = DIRS[k]
            s = _next_cross(x, y, dx, dy, L.C, L.T0, L.T1, L.off, FA, FB, FP, FQ, self.smax, 1e-7)
            if s > 0:
                out.append((k, x + s * dx, y + s * dy, s * DLEN[k]))
        return out

    def via_ok(self, x, y):
        key = (round(x * QKEY), round(y * QKEY))
        r = self._via.get(key)
        if r is None:
            r = bool(_via_ok(self.sp, np.array([[x, y]]))[0])
            self._via[key] = r
        return r


def _via_free(sp, pts):
    if sp.V.is_empty:
        return np.zeros(len(pts), bool)
    if not hasattr(sp, "_Vp"):
        Vp = sp.V.buffer(GL.COVER_TOL, quad_segs=2)
        shapely.prepare(Vp)
        sp._Vp = Vp
    return shapely.contains_xy(sp._Vp, pts[:, 0], pts[:, 1])


def _via_ok(sp, pts):
    R = sp.R
    g = R.g
    if sp.NL < 2 or sp.V.is_empty:
        return np.zeros(len(pts), bool)
    if not hasattr(sp, "_Vp"):
        Vp = sp.V.buffer(GL.COVER_TOL, quad_segs=2)
        shapely.prepare(Vp)
        sp._Vp = Vp
    ok = shapely.contains_xy(sp._Vp, pts[:, 0], pts[:, 1])
    for Fg in sp.Fp:
        ok &= shapely.contains_xy(Fg, pts[:, 0], pts[:, 1])
    if ok.any():
        gi = np.clip(np.rint((pts[:, 1] - g.y0) / g.step - 0.5).astype(np.int64), 0, R.ni - 1)
        gj = np.clip(np.rint((pts[:, 0] - g.x0) / g.step - 0.5).astype(np.int64), 0, R.nj - 1)
        bad = R.novia[gi, gj].copy()
        vf = R.via_forbid.get(sp.net)
        if vf is not None:
            bad |= vf[gi, gj]
        nid = R.netid.get(sp.net)
        vt = R.vtherm[gi, gj]; bad |= (vt != -1) & (vt != nid)
        vm = R.vmask[gi, gj]; bad |= (vm != -1) & (vm != nid)
        ok &= ~bad
    return ok


LAST = {}
FIELD = True         # heuristic: octile distance to the targets on a relaxed raster of the free space (vias included)
FIELD_SOFT = True    # the field includes the soft penalties (negotiation partners, history)
FIELD_H = 0.05       # its cell (mm); the free space is grown by one cell so every exact corridor stays open
FIELD_MAXC = 1500000


@njit(cache=True)
def _dijkstra(free, via, sl, si, sj, h, vcost, W):
    NL, ny, nx = free.shape
    D = np.full(free.shape, np.inf)
    hp = [(0.0, 0, 0, 0)]
    hp.pop()
    for k in range(len(sl)):
        if D[sl[k], si[k], sj[k]] > 0.0:
            D[sl[k], si[k], sj[k]] = 0.0
            heapq.heappush(hp, (0.0, sl[k], si[k], sj[k]))
    r2 = math.sqrt(2.0) * h
    while hp:
        d, l, i, j = heapq.heappop(hp)
        if d > D[l, i, j]:
            continue
        for di in range(-1, 2):
            for dj in range(-1, 2):
                if di == 0 and dj == 0:
                    continue
                i2 = i + di; j2 = j + dj
                if i2 < 0 or j2 < 0 or i2 >= ny or j2 >= nx or not free[l, i2, j2]:
                    continue
                d2 = d + (r2 if (di != 0 and dj != 0) else h) * 0.5 * (W[l, i, j] + W[l, i2, j2])
                if d2 < D[l, i2, j2]:
                    D[l, i2, j2] = d2
                    heapq.heappush(hp, (d2, l, i2, j2))
        if via[i, j]:
            for l2 in range(NL):
                if l2 != l and free[l2, i, j]:
                    d2 = d + vcost
                    if d2 < D[l2, i, j]:
                        D[l2, i, j] = d2
                        heapq.heappush(hp, (d2, l2, i, j))
    return D


def _field(sp, tpts, vcost, soft=None):
    """distance-to-target field on a raster of the free space grown by one cell (per layer, via cells join layers)."""
    x0, y0, x1, y1 = sp.box
    h = FIELD_H
    while ((x1 - x0) / h + 2) * ((y1 - y0) / h + 2) * sp.NL > FIELD_MAXC:
        h *= 1.25
    nx = int((x1 - x0) / h) + 2; ny = int((y1 - y0) / h) + 2
    XX, YY = np.meshgrid(x0 + h * np.arange(nx), y0 + h * np.arange(ny))
    key = round(h, 6)
    if getattr(sp, "_fkey", None) != key:
        free = np.zeros((sp.NL, ny, nx), bool)
        for li in range(sp.NL):
            if not sp.F[li].is_empty:
                Fd = sp.F[li].buffer(h, quad_segs=2)
                shapely.prepare(Fd)
                free[li] = shapely.contains_xy(Fd, XX, YY)
        via = np.zeros((ny, nx), bool)
        if sp.NL > 1 and not sp.V.is_empty:
            Vd = sp.V.buffer(h, quad_segs=2)
            shapely.prepare(Vd)
            via = shapely.contains_xy(Vd, XX, YY) & free.all(axis=0)
        sp._fkey, sp._ffree, sp._fvia = key, free, via
    free, via = sp._ffree.copy(), sp._fvia
    sl, si, sj = [], [], []
    for li, P in enumerate(tpts):
        if len(P):
            I = np.clip(np.rint((P[:, 1] - y0) / h).astype(np.int64), 0, ny - 1)
            J = np.clip(np.rint((P[:, 0] - x0) / h).astype(np.int64), 0, nx - 1)
            free[li, I, J] = True
            sl += [li] * len(I); si += I.tolist(); sj += J.tolist()
    W = np.ones(free.shape)
    if soft is not None and FIELD_SOFT and soft.any:
        # soft penalties (eroded by one cell: the field stays an underestimate next to a partner's lane)
        for li in range(sp.NL):
            for U, pv, _ in soft.g[li]:
                Ue = U.buffer(-h, quad_segs=2)
                if not Ue.is_empty:
                    shapely.prepare(Ue)
                    W[li][shapely.contains_xy(Ue, XX, YY)] += pv
    D = _dijkstra(free, via, np.asarray(sl, np.int64), np.asarray(si, np.int64), np.asarray(sj, np.int64), h, float(vcost), W)
    return x0, y0, h, nx, ny, D


def search(G, soft, src, tgt, tgt_segs, vcost, work, epen=None, vpen=None, maxexp=None, fsoft=None):
    """weighted A* over the lazy graph.  Returns [(layer, (x, y))] or None.
    epen(li, A, B) -> extra cost per edge A[k] -> B[k]; vpen(x, y) -> extra cost of a via there (discrete
    PathFinder costs, octipf.py); maxexp overrides MAXEXP; fsoft: soft regions for the heuristic field only
    (instead of soft).  All None: unchanged behaviour."""
    MX = MAXEXP if maxexp is None else maxexp
    sp = G.sp
    NL = sp.NL
    TPL = []
    for li in range(NL):
        q = [np.asarray(tgt[li], float).reshape(-1, 2)]
        for a, b in tgt_segs[li]:
            n = max(1, int(math.dist(a, b) / 0.02))
            q.append(np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * (np.arange(n + 1) / n)[:, None])
        TPL.append(np.concatenate(q))
    TP = np.concatenate(TPL)
    if not len(TP):
        return None
    FLD = _field(sp, TPL, vcost, soft if fsoft is None else fsoft) if FIELD else None
    tkeys = [set((round(x * QKEY), round(y * QKEY)) for x, y in tgt[li]) for li in range(NL)]
    tsA = []
    for li in range(NL):
        if tgt_segs[li]:
            tsA.append((np.array([a for a, b in tgt_segs[li]], float), np.array([b for a, b in tgt_segs[li]], float)))
        else:
            tsA.append(None)

    def h(li, x, y):
        if FLD is not None:
            fx0, fy0, fh, fnx, fny, D = FLD
            i = min(max(int(round((y - fy0) / fh)), 0), fny - 1); j = min(max(int(round((x - fx0) / fh)), 0), fnx - 1)
            v = D[li, i, j]
            if v == np.inf:
                return np.inf
            return HW * max(0.0, v - 1.5 * fh)
        dx = np.abs(TP[:, 0] - x); dy = np.abs(TP[:, 1] - y)
        return HW * float(np.min(np.maximum(dx, dy) + (math.sqrt(2) - 1) * np.minimum(dx, dy)))

    def is_goal(li, x, y):
        if (round(x * QKEY), round(y * QKEY)) in tkeys[li]:
            return True
        ts = tsA[li]
        if ts is not None:
            A_, B_ = ts
            d = B_ - A_
            L2 = (d * d).sum(axis=1)
            t = np.clip(((np.array([x, y]) - A_) * d).sum(axis=1) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
            Q = A_ + d * t[:, None]
            if np.min(np.hypot(Q[:, 0] - x, Q[:, 1] - y)) <= 1e-6:
                return True
        return False

    dist = {}
    pred = {}
    heap = []
    cnt = 0
    for li in range(NL):
        for x, y in src[li]:
            k = (li, round(x * QKEY), round(y * QKEY))
            dist[k] = 0.0
            pred[k] = None
            heapq.heappush(heap, (h(li, x, y), cnt, 0.0, li, float(x), float(y), -1)); cnt += 1
    done = set()
    nexp = 0
    goal = None
    best_h = [1e18, None]
    xmin, ymin, xmax, ymax = sp.box
    while heap and nexp < MX:
        f, _, gu, li, x, y, din = heapq.heappop(heap)
        ku = (li, round(x * QKEY), round(y * QKEY))
        if ku in done:
            continue
        done.add(ku)
        nexp += 1
        if is_goal(li, x, y):
            goal = ku
            break
        hb = f - gu
        if hb < best_h[0]:
            best_h[0] = hb; best_h[1] = (li, x, y)
        # vias
        if NL > 1 and G.via_ok(x, y):
            for l2 in range(NL):
                if l2 == li:
                    continue
                k2 = (l2, ku[1], ku[2])
                g2 = gu + vcost + (vpen(x, y) if vpen is not None else 0.0)
                if k2 not in done and g2 < dist.get(k2, 1e18):
                    dist[k2] = g2; pred[k2] = ku
                    hv = h(l2, x, y)
                    if hv < np.inf:
                        heapq.heappush(heap, (g2 + hv, cnt, g2, l2, x, y, -1)); cnt += 1
        skip = (din + 4) % 8 if din >= 0 else -1
        rs = G.rays(li, x, y, skip, din)
        rs = [r for r in rs if xmin - 1e-9 <= r[1] <= xmax + 1e-9 and ymin - 1e-9 <= r[2] <= ymax + 1e-9]
        if not rs:
            continue
        A = np.repeat(np.array([[x, y]]), len(rs), axis=0)
        Bq = np.array([[r[1], r[2]] for r in rs])
        vis = sp.covers(li, A, Bq)
        if not vis.any():
            continue
        pen = soft.pen(li, A, Bq) if soft.any else np.zeros(len(rs))
        if epen is not None:
            pen = pen + epen(li, A, Bq)
        for j, (k, qx, qy, ln) in enumerate(rs):
            if not vis[j]:
                continue
            c = gu + ln + pen[j]
            if din >= 0 and k != din:
                turn = min((k - din) % 8, (din - k) % 8)
                c += TURN * turn * math.pi / 4 + (ACUTE if turn > 2 else 0.0)
            kq = (li, round(qx * QKEY), round(qy * QKEY))
            if kq in done or c >= dist.get(kq, 1e18):
                continue
            hv = h(li, qx, qy)
            if hv == np.inf:
                continue
            dist[kq] = c; pred[kq] = ku
            heapq.heappush(heap, (c + hv, cnt, c, li, qx, qy, k)); cnt += 1
    LAST.clear(); LAST.update(nexp=nexp, best_h=best_h[0] / HW, best_at=best_h[1], done=done)
    work.exp += nexp
    if goal is None:
        return None
    path = []
    k = goal
    while k is not None:
        path.append((k[0], (k[1] / QKEY, k[2] / QKEY)))
        k = pred[k]
    return path[::-1]


def _copper(R, sp, net, w, path):
    """path [(layer, point)] -> (segments, vias); collinear points merged (every edge is octilinear already)."""
    L = sp.L
    segs, vias = [], []
    runs = []
    run = [path[0]]
    for lp in path[1:]:
        if lp[0] != run[-1][0]:
            runs.append(run)
            vias.append(lp[1])
            run = [lp]
        else:
            run.append(lp)
    runs.append(run)
    for run in runs:
        pts = [p for _, p in run]
        res = [pts[0]]
        for p in pts[1:]:
            if len(res) >= 2:
                a, b = res[-2], res[-1]
                cr = (b[0] - a[0]) * (p[1] - b[1]) - (b[1] - a[1]) * (p[0] - b[0])
                dt = (b[0] - a[0]) * (p[0] - b[0]) + (b[1] - a[1]) * (p[1] - b[1])
                if abs(cr) < 1e-12 and dt > 0:
                    res[-1] = p
                    continue
            res.append(p)
        res = [(round(x, 7), round(y, 7)) for x, y in res]
        for a, b in zip(res, res[1:]):
            if a != b:
                segs.append(dict(net=net, layer=L[run[0][0]], w=w, a=list(a), b=list(b)))
    vv = [dict(net=net, x=round(x, 7), y=round(y, 7), d=R.VIA_D, drill=R.VIA_DRILL) for (x, y) in vias]
    return segs, vv


STATS = dict(searches=0, lines=0, exp=0)


def connect(R, cur, net, w, box_hint, work, log, soft=(), cache=None, vcost=3.0, hard=(), lanes=()):
    """exactroute.connect contract on the exact-offset graph."""
    import exactroute as X
    own_s = [s for s in cur["segments"] if s["net"] == net]
    own_v = [v for v in cur["vias"] if v["net"] == net]
    isl = [I for I in X.islands(R, net, own_s, own_v) if I.pads]
    if len(isl) <= 1:
        return True
    others = dict(segments=[s for s in cur["segments"] if s["net"] != net],
                  vias=[v for v in cur["vias"] if v["net"] != net])
    isl_work = list(isl)
    new_s, new_v = [], []
    while len(isl_work) > 1:
        si = max(range(len(isl_work)), key=lambda k: (len(isl_work[k].pads), -k))
        S = isl_work[si]
        T = [I for k, I in enumerate(isl_work) if k != si]
        Sg = shapely.union_all(GL._igeoms(S))
        dT = [Sg.distance(shapely.union_all(GL._igeoms(I))) for I in T]
        Tn = T[int(np.argmin(dT))]
        qs = shapely.ops.nearest_points(Sg, shapely.union_all(GL._igeoms(Tn)))[0]
        res = None
        unreach = True
        for bx in GL._boxes(R, GL._igeoms(Tn) + [qs], box_hint):
            sp = GL._space(R, others, net, w, bx, hard, cache)
            src = [GL._island_points(sp, S, li) for li in range(sp.NL)]
            tgt = [np.concatenate([GL._island_points(sp, I, li) for I in T] or [np.zeros((0, 2))]) for li in range(sp.NL)]
            tsg = [[sg for I in T for sg in GL._island_segs(sp, I, li)] for li in range(sp.NL)]
            if not any(len(q) for q in src) or not (any(len(q) for q in tgt) or any(tsg)):
                unreach = False
                continue
            if not GL._reachable(sp, src, tgt, tsg):
                continue
            unreach = False
            sf = GL.Soft(sp, soft)
            G = Graph(sp, net, w, src, tgt, tsg, lanes)
            STATS["searches"] += 1; STATS["lines"] += G.nlines()
            work.searches += 1
            path = search(G, sf, src, tgt, tsg, vcost, work)
            STATS["exp"] += LAST.get("nexp", 0)
            if path is None:
                if LAST.get("nexp", 0) >= MAXEXP:
                    break
                continue
            end_l, end_p = path[-1]
            reached = None
            for t, I in enumerate(T):
                if GL._on_island(sp, I, end_l, end_p):
                    reached = t; break
            if reached is None:
                continue
            segs, vias = _copper(R, sp, net, w, path)
            res = (segs, vias, reached)
            break
        if res is None:
            return "unreachable" if unreach else False
        segs, vias, reached = res
        new_s += segs; new_v += vias
        M = X.Island()
        R_ = T[reached]
        M.pads = S.pads + R_.pads; M.segs = S.segs + R_.segs + segs; M.vias = S.vias + R_.vias + vias
        isl_work = [M] + [I for I in T if I is not R_]
    cur["segments"] += new_s
    cur["vias"] += new_v
    return True
