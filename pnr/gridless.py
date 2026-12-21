"""gridless.py - gridless tangent-graph search for the exact stages (idea R7-1, research notes).

Opt-in with setup "exact_engine": "gridless" (or "gridless_raster": the raster search of exactroute as a fallback when
the gridless search fails although the exact free space joins the islands).  exactroute.connect dispatches here, so exact_fix, negotiate, tangle, crossfix, replan,
unrouted and pourmove all use it.

Why: the human packs copper at zero slack (KiCad's router places it exactly at clearance); a search whose candidate
positions are sampled (lattice cells, raster cells + margin) cannot enter such a passage at any resolution
(research notes, not included).  Here the candidate positions come from the obstacles themselves:

  1. FREE SPACE per routing layer, exact: every other net's copper (tracks, vias), pads (exact shape with setup
     exact_space "kicad", pnr/kspace.py), holes, rule areas, mask openings, thermal reservations (hard, or a soft cost
     in kicad space) and the board edge, each inflated by its exact pair clearance + the net's half width (shapely
     buffers, QS segments per quarter circle, inscribed but grown by 1 / cos so they contain the true offset, then
     shrunk by SHRINK so a zero-slack corridor keeps a width
     of about 2 * SHRINK; the worst penetration, SHRINK, stays below geomcheck's 0.2 um EPS and KiCad's 0.5 um).
     The net's own pads, eroded by its half width, are added back (a track may run inside its own pad).
  2. NODES: the reflex vertices of the free region (the tangent points of the inflated obstacles), via candidates
     (the exact via free space - via disk clear on every layer, hole-to-hole, no-via areas, the router's via maps -
     sampled on a VIA_STEP grid plus its own reflex vertices), the vertices of soft regions, and the join points of
     the islands (pad centres, via centres, track points; a path may also end on the projection onto a target track).
  3. SEARCH: lazy A* over (layer, node): an edge u -> v exists when the segment lies in the free region (prepared
     shapely covers) and is tangent at the reflex vertices it touches (both ring neighbours on one side: the only
     edges a shortest path uses, which prunes most candidates before the visibility test).  Cost = length x (1 +
     soft penalties: corridors of nets routed later, negotiation history, soft thermals) + TURN per radian of bend
     (+ ACUTE for a turn over 90 degrees) + via cost.
  4. STYLE: each layer run is octilinearised greedily (the longest sub-path replaced by one octilinear segment or a
     two-segment octilinear dog-leg that the free region covers and that adds no soft penalty); where no
     octilinear form fits (a zero-slack wrap around an arc), the exact tangent / any-angle piece is kept (KiCad
     accepts any angle; STYLE's 45-degree preference is a preference).

The result is the same contract as exactroute.connect: the new copper is appended to cur only when every island
of the net is joined; callers validate with geomcheck, islands and the fill model as before.
"""
import heapq, math, os

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point, Polygon, MultiPolygon

from numba import njit

import determ
import geomcheck
from grid import mkpoly

QS = 64                 # buffer segments per quarter circle (grown by 1 / cos: at most D (1 / cos(pi / 4 QS) - 1) ~ 0.04 um conservative)
SHRINK = 1.5e-4         # obstacles shrunk by 0.15 um so zero-slack corridors keep a width
COSQ = math.cos(math.pi / (4 * QS))   # buffer distances are divided by this: the inscribed polygon then contains the true offset
COVER_TOL = 1e-7        # covers test on the free region grown by this
VIA_STEP = 0.1          # via candidate sampling step (mm)
VIA_MAX = 6000          # via candidates per search box (the step grows beyond this)
PT_STEP = 0.2           # join points sampled along island tracks
TURN = 0.08             # mm-equivalent cost per radian of bend
ACUTE = 1.0             # ... extra for a bend of more than 90 degrees
MAXEXP = 25000          # node expansions per search
BOX_BIG = 12.0          # growth (mm) of the last search box
THERM_VIA = 2.0         # extra via cost (mm) inside another net's soft thermal reservation (kicad space)
HW = 1.5                # weighted A*: heuristic weight (paths within HW of the cheapest; far fewer expansions)
VERB = bool(os.environ.get("PNR_GRIDLESS_VERBOSE"))
LAST = {}               # debug: the last search state
RMAX = 12.0             # edges to tangent nodes only this far in x and y (mm; target nodes are always candidates)
R_LOCAL = 0.6           # edges to non-tangent nodes (via candidates, soft-region vertices) only this far (mm)
WALL_STEP = 0.3         # spacing of the wall points on long straight free-region edges (mm)
SLIVER_A = 0.02         # via-region polygons smaller than this (mm2) get all their vertices as candidates
MAXJ = 40               # octilinearisation look-ahead (path vertices)
VIS_S = 2.5e-5          # virtual seconds per segment visibility test (deterministic budget; calibrated to wall time)
EXP_S = 3.0e-4          # ... per expansion (numba candidate filter + heap)
BUILD_S = 4.0e-4         # ... per obstacle buffered and unioned


# ---------------------------------------------------------------------------------------------- free space
def _orient(F):
    if F.is_empty:
        return F
    if F.geom_type == "Polygon":
        return shapely.geometry.polygon.orient(F, 1.0)
    ps = [p for p in getattr(F, "geoms", []) if p.geom_type == "Polygon" and not p.is_empty]
    return MultiPolygon([shapely.geometry.polygon.orient(p, 1.0) for p in ps])


def _polys(F):
    if F.is_empty:
        return []
    if F.geom_type == "Polygon":
        return [F]
    return [p for p in getattr(F, "geoms", []) if p.geom_type == "Polygon" and not p.is_empty]


def _reflex(F):
    """reflex vertices of the free region (right turns on CCW exteriors / CW holes): (P, prev, next) arrays."""
    P, A, B = [], [], []
    for poly in _polys(F):
        for ring in [poly.exterior] + list(poly.interiors):
            c = np.asarray(ring.coords)[:-1]
            # drop (near-)duplicate consecutive vertices (GEOS leaves 1e-14 pairs; their zero turn hides the vertex)
            if len(c) >= 3:
                d = np.hypot(*(c - np.roll(c, 1, axis=0)).T)
                c = c[d > 1e-9]
            m = len(c)
            if m < 3:
                continue
            p0 = np.roll(c, 1, axis=0)
            p2 = np.roll(c, -1, axis=0)
            cr = (c[:, 0] - p0[:, 0]) * (p2[:, 1] - c[:, 1]) - (c[:, 1] - p0[:, 1]) * (p2[:, 0] - c[:, 0])
            k = cr < -1e-14
            P.append(c[k]); A.append(p0[k]); B.append(p2[k])
    if not P:
        z = np.zeros((0, 2))
        return z, z, z
    return np.concatenate(P), np.concatenate(A), np.concatenate(B)


def _wall_points(F):
    """points along the long straight boundary edges of the free region (every WALL_STEP): local nodes, so a path
    can reach a via site or join point in the middle of a long corridor whose walls have no vertex."""
    out = []
    for poly in _polys(F):
        for ring in [poly.exterior] + list(poly.interiors):
            c = np.asarray(ring.coords)
            d = c[1:] - c[:-1]
            L = np.hypot(d[:, 0], d[:, 1])
            for k in np.nonzero(L > 2 * WALL_STEP)[0]:
                n = int(L[k] // WALL_STEP)
                t = np.arange(1, n + 1) / (n + 1)
                out.append(c[k] + d[k] * t[:, None])
    return np.concatenate(out) if out else np.zeros((0, 2))


GRID_H = 0.05           # covers(): smallest bucket cell of the boundary-edge grid (mm)
GRID_M = 1e-6           # ... cells grown by this: every pair that can matter (a crossing, or an edge vertex within
                        # the 1e-9 tolerance of the segment) is found; a pair is then tested only if the bounding
                        # boxes intersect (the STRtree candidate rule), with the same formulas, so the result is equal


@njit(cache=True)
def _grid_build(bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, m):
    """CSR bucket grid: cell (i, j) = j * nx + i holds every edge whose bbox grown by m overlaps it."""
    ne = bx0.shape[0]
    cnt = np.zeros(nx * ny + 1, np.int64)
    for e in range(ne):
        i0 = max(0, int(math.floor((bx0[e] - m - gx0) / h))); i1 = min(nx - 1, int(math.floor((bx1[e] + m - gx0) / h)))
        j0 = max(0, int(math.floor((by0[e] - m - gy0) / h))); j1 = min(ny - 1, int(math.floor((by1[e] + m - gy0) / h)))
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                cnt[j * nx + i + 1] += 1
    for c in range(nx * ny):
        cnt[c + 1] += cnt[c]
    idx = np.empty(cnt[nx * ny], np.int64)
    pos = cnt[:-1].copy()
    for e in range(ne):
        i0 = max(0, int(math.floor((bx0[e] - m - gx0) / h))); i1 = min(nx - 1, int(math.floor((bx1[e] + m - gx0) / h)))
        j0 = max(0, int(math.floor((by0[e] - m - gy0) / h))); j1 = min(ny - 1, int(math.floor((by1[e] + m - gy0) / h)))
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                c = j * nx + i
                idx[pos[c]] = e
                pos[c] += 1
    return cnt, idx


@njit(cache=True)
def _cover_kernel(A, B, LS, E0, E1, EP, LE, bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, cs, ci, m):
    """per segment A[k] -> B[k]: (bad, amb) of Space._covers_tree's boundary-edge test (proper crossing / entry
    through a vertex = bad; a vertex on the segment next to a collinear edge = ambiguous), over the edges in the grid
    cells along the segment whose bbox intersects the segment's."""
    n = A.shape[0]
    bad = np.zeros(n, np.bool_)
    amb = np.zeros(n, np.bool_)
    tol = 1e-9
    for s in range(n):
        ax = A[s, 0]; ay = A[s, 1]; bx = B[s, 0]; by = B[s, 1]
        sx0 = min(ax, bx); sx1 = max(ax, bx); sy0 = min(ay, by); sy1 = max(ay, by)
        abx = bx - ax; aby = by - ay
        L = LS[s]
        j0 = max(0, int(math.floor((sy0 - m - gy0) / h))); j1 = min(ny - 1, int(math.floor((sy1 + m - gy0) / h)))
        found = False
        for j in range(j0, j1 + 1):
            if found:
                break
            if aby == 0.0:
                xlo = sx0; xhi = sx1
            else:
                yl = gy0 + j * h - m; yh = gy0 + (j + 1) * h + m
                ta = (yl - ay) / aby; tb = (yh - ay) / aby
                tlo = max(0.0, min(ta, tb)); thi = min(1.0, max(ta, tb))
                if tlo > thi:
                    continue
                xa = ax + abx * tlo; xb = ax + abx * thi
                xlo = min(xa, xb); xhi = max(xa, xb)
            i0 = max(0, int(math.floor((xlo - m - gx0) / h))); i1 = min(nx - 1, int(math.floor((xhi + m - gx0) / h)))
            for i in range(i0, i1 + 1):
                if found:
                    break
                c = j * nx + i
                for q in range(cs[c], cs[c + 1]):
                    e = ci[q]
                    if bx0[e] > sx1 or bx1[e] < sx0 or by0[e] > sy1 or by1[e] < sy0:
                        continue
                    cx = E0[e, 0]; cy = E0[e, 1]; dx_ = E1[e, 0]; dy_ = E1[e, 1]; px = EP[e, 0]; py = EP[e, 1]
                    dc = (abx * (cy - ay) - aby * (cx - ax)) / L
                    dd = (abx * (dy_ - ay) - aby * (dx_ - ax)) / L
                    dp = (abx * (py - ay) - aby * (px - ax)) / L
                    cdx = dx_ - cx; cdy = dy_ - cy
                    Le = LE[e]
                    ea = (cdx * (ay - cy) - cdy * (ax - cx)) / Le
                    eb = (cdx * (by - cy) - cdy * (bx - cx)) / Le
                    proper = (dc * dd < 0) and (abs(dc) > tol) and (abs(dd) > tol) and (ea * eb < 0) and \
                        (abs(ea) > tol) and (abs(eb) > tol)
                    t = ((cx - ax) * abx + (cy - ay) * aby) / (L * L)
                    onl = (abs(dc) <= tol) and (t * L > tol) and ((1 - t) * L > tol)
                    vx = onl and (dp * dd < 0) and (abs(dp) > tol) and (abs(dd) > tol)
                    if proper or vx:
                        bad[s] = True
                        found = True
                        break
                    if onl and ((abs(dp) <= tol) or (abs(dd) <= tol)):
                        amb[s] = True
    return bad, amb


@njit(cache=True)
def _cell_status(E0, E1, gx0, gy0, h, nx, ny, cs, ci):
    """per grid cell: 1 / 0 = an empty cell (no edge) inside / outside the region (even-odd along the row's centre
    line from the grid's left border, which is outside), -1 = a cell with edges."""
    st = np.full(nx * ny, -1, np.int8)
    for j in range(ny):
        y = gy0 + (j + 0.5) * h
        cnt = 0
        for ii in range(nx):
            c = j * nx + ii
            if cs[c] == cs[c + 1]:
                st[c] = cnt % 2
                continue
            for q in range(cs[c], cs[c + 1]):
                e = ci[q]
                cy = E0[e, 1]; dy_ = E1[e, 1]
                if (cy > y) == (dy_ > y):
                    continue
                cx = E0[e, 0]; dx_ = E1[e, 0]
                xi = cx + (y - cy) * (dx_ - cx) / (dy_ - cy)
                ci_ = int(math.floor((xi - gx0) / h))
                if ci_ < 0:
                    ci_ = 0
                elif ci_ >= nx:
                    ci_ = nx - 1
                if ci_ == ii:
                    cnt += 1
    return st


@njit(cache=True)
def _ray(mx, my, i, j, E0, E1, gx0, h, nx, cs, ci, st):
    """even-odd of (mx, my) in cell (i, j): crossings of the ray to the right up to the first empty cell, plus that
    cell's status (an edge is counted in the cell holding its crossing only; no edge crosses an empty cell)."""
    n = 0
    for ii in range(i, nx):
        c = j * nx + ii
        if ii > i and st[c] >= 0:
            return ((n + st[c]) % 2) == 1
        for q in range(cs[c], cs[c + 1]):
            e = ci[q]
            cy = E0[e, 1]; dy_ = E1[e, 1]
            if (cy > my) == (dy_ > my):
                continue
            cx = E0[e, 0]; dx_ = E1[e, 0]
            xi = cx + (my - cy) * (dx_ - cx) / (dy_ - cy)
            if xi <= mx:
                continue
            ci_ = int(math.floor((xi - gx0) / h))
            if ci_ < 0:
                ci_ = 0
            elif ci_ >= nx:
                ci_ = nx - 1
            if ci_ == ii:
                n += 1
    return (n % 2) == 1


@njit(cache=True)
def _inside(mx, my, E0, E1, gx0, gy0, h, nx, ny, cs, ci, st):
    """even-odd point in region (rings E0 -> E1 in the bucket grid); a point within 1e-9 of an edge is inside (the
    region is closed: GEOS counts a run along its boundary as intersection)."""
    i = int(math.floor((mx - gx0) / h)); j = int(math.floor((my - gy0) / h))
    if i < 0 or j < 0 or i >= nx or j >= ny:
        return False
    c = j * nx + i
    if st[c] >= 0:
        return st[c] == 1
    for q in range(cs[c], cs[c + 1]):
        e = ci[q]
        cx = E0[e, 0]; cy = E0[e, 1]; dx = E1[e, 0] - cx; dy = E1[e, 1] - cy
        l2 = dx * dx + dy * dy
        t = 0.0
        if l2 > 0:
            t = ((mx - cx) * dx + (my - cy) * dy) / l2
            t = min(1.0, max(0.0, t))
        ex = cx + t * dx - mx; ey = cy + t * dy - my
        if ex * ex + ey * ey <= 1e-18:
            return True
    return _ray(mx, my, i, j, E0, E1, gx0, h, nx, cs, ci, st)


@njit(cache=True)
def _pen_kernel(A, B, LS, E0, E1, bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, cs, ci, st, m):
    """length of each segment A[k] -> B[k] inside the closed region bounded by the rings E0 -> E1: the segment is
    cut at every edge crossing / touch / collinear overlap end found through the bucket grid, each piece's midpoint
    tested (even-odd, boundary inside)."""
    n = A.shape[0]
    out = np.zeros(n)
    for s in range(n):
        ax = A[s, 0]; ay = A[s, 1]; bx = B[s, 0]; by = B[s, 1]
        sx0 = min(ax, bx); sx1 = max(ax, bx); sy0 = min(ay, by); sy1 = max(ay, by)
        abx = bx - ax; aby = by - ay
        L = LS[s]
        ts = [0.0, 1.0]
        j0 = max(0, int(math.floor((sy0 - m - gy0) / h))); j1 = min(ny - 1, int(math.floor((sy1 + m - gy0) / h)))
        for j in range(j0, j1 + 1):
            if aby == 0.0:
                xlo = sx0; xhi = sx1
            else:
                yl = gy0 + j * h - m; yh = gy0 + (j + 1) * h + m
                ta = (yl - ay) / aby; tb = (yh - ay) / aby
                tlo = max(0.0, min(ta, tb)); thi = min(1.0, max(ta, tb))
                if tlo > thi:
                    continue
                xa = ax + abx * tlo; xb = ax + abx * thi
                xlo = min(xa, xb); xhi = max(xa, xb)
            i0 = max(0, int(math.floor((xlo - m - gx0) / h))); i1 = min(nx - 1, int(math.floor((xhi + m - gx0) / h)))
            for i in range(i0, i1 + 1):
                c = j * nx + i
                for q in range(cs[c], cs[c + 1]):
                    e = ci[q]
                    if bx0[e] > sx1 + m or bx1[e] < sx0 - m or by0[e] > sy1 + m or by1[e] < sy0 - m:
                        continue
                    cx = E0[e, 0]; cy = E0[e, 1]; cdx = E1[e, 0] - cx; cdy = E1[e, 1] - cy
                    acx = cx - ax; acy = cy - ay
                    den = abx * cdy - aby * cdx
                    Le = math.sqrt(cdx * cdx + cdy * cdy)
                    if abs(den) > 1e-12 * L * Le:
                        t = (acx * cdy - acy * cdx) / den
                        u = (acx * aby - acy * abx) / den
                        if -1e-12 <= u <= 1.0 + 1e-12 and 0.0 < t < 1.0:
                            ts.append(t)
                    elif abs(acx * aby - acy * abx) <= 1e-9 * L:
                        # collinear overlap: the edge's end points projected on the segment
                        tc = (acx * abx + acy * aby) / (L * L)
                        td = ((cx + cdx - ax) * abx + (cy + cdy - ay) * aby) / (L * L)
                        if 0.0 < tc < 1.0:
                            ts.append(tc)
                        if 0.0 < td < 1.0:
                            ts.append(td)
        ta_ = np.array(ts)
        ta_.sort()
        tot = 0.0
        for k in range(ta_.shape[0] - 1):
            t0 = ta_[k]; t1 = ta_[k + 1]
            if t1 - t0 <= 1e-15:
                continue
            tm = 0.5 * (t0 + t1)
            if _inside(ax + abx * tm, ay + aby * tm, E0, E1, gx0, gy0, h, nx, ny, cs, ci, st):
                tot += t1 - t0
        out[s] = tot * L
    return out


@njit(cache=True)
def _inside_open(mx, my, E0, E1, gx0, gy0, h, nx, ny, cs, ci, st):
    """even-odd point in region (rings E0 -> E1 in the bucket grid), boundary undecided (contains_xy semantics on
    the COVER_TOL-grown region, whose boundary no sample point lies on in practice)."""
    i = int(math.floor((mx - gx0) / h)); j = int(math.floor((my - gy0) / h))
    if i < 0 or j < 0 or i >= nx or j >= ny:
        return False
    c = j * nx + i
    if st[c] >= 0:
        return st[c] == 1
    return _ray(mx, my, i, j, E0, E1, gx0, h, nx, cs, ci, st)


@njit(cache=True)
def _mid_kernel(A, B, idx, E0, E1, bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, cs, ci, st):
    """the three interior samples (t = 0.5, 0.25, 0.75, as covers' reference) of segments idx inside the region."""
    out = np.zeros(idx.shape[0], np.bool_)
    for r in range(idx.shape[0]):
        k = idx[r]
        ax = A[k, 0]; ay = A[k, 1]
        dx = B[k, 0] - ax; dy = B[k, 1] - ay
        ok = True
        for t in (0.5, 0.25, 0.75):
            if not _inside_open(ax + dx * t, ay + dy * t, E0, E1, gx0, gy0, h, nx, ny, cs, ci, st):
                ok = False
                break
        out[r] = ok
    return out


def _arr(gs):
    a = np.empty(len(gs), dtype=object)
    a[:] = gs
    return a


def _pad_geom(R, p):
    if getattr(R, "KSPACE", False):
        import kspace
        return kspace.pad_geom(p)
    return p["poly"], 0.0, geomcheck.PAD_ARC_ERR


class Space:
    """the exact free space of one net (width w) in box, other nets' copper = others."""

    def __init__(self, R, others, net, w, box, hard=()):
        g = R.g
        L = list(g.layers)
        NL = len(L)
        self.R, self.net, self.w, self.box, self.NL, self.L = R, net, w, box, NL, L
        ks = getattr(R, "KSPACE", False)
        VD, VDR = R.VIA_D, R.VIA_DRILL
        cn = R.clr(net)
        nid = R.netid.get(net)
        B = shapely.box(*box)
        sel = B.buffer(max(R.CLR_MAX, R.HOLE_CLR) + VD + 1.0)
        sx0, sy0, sx1, sy1 = sel.bounds
        tg = [[] for _ in range(NL)]; td = [[] for _ in range(NL)]       # track obstacles (geometry, distance)
        vg, vd = [], []                                                   # via-centre obstacles
        self.soft_therm = [[] for _ in range(NL)]
        soft_v = []                                                       # soft thermal regions for via centres
        for s in others["segments"]:
            a, b = s["a"], s["b"]
            if max(a[0], b[0]) < sx0 or min(a[0], b[0]) > sx1 or max(a[1], b[1]) < sy0 or min(a[1], b[1]) > sy1:
                continue
            G = LineString([a, b]) if (a[0], a[1]) != (b[0], b[1]) else Point(a)
            c = max(cn, R.clr(s["net"]))
            li = L.index(s["layer"])
            tg[li].append(G); td[li].append(s["w"] / 2 + c + w / 2)
            vg.append(G); vd.append(s["w"] / 2 + max(c + VD / 2, VDR / 2 + R.HOLE_CLR))
        for v in others["vias"]:
            if not (sx0 <= v["x"] <= sx1 and sy0 <= v["y"] <= sy1):
                continue
            P_ = Point(v["x"], v["y"])
            c = max(cn, R.clr(v["net"]))
            Dt = max(v["d"] / 2 + c, v["drill"] / 2 + R.HOLE_CLR) + w / 2
            for li in range(NL):
                tg[li].append(P_); td[li].append(Dt)
            vg.append(P_); vd.append(max(v["d"] / 2 + c + VD / 2, v["drill"] / 2 + R.HOLE_CLR + VD / 2,
                                         v["drill"] / 2 + R.H2H + VDR / 2, VDR / 2 + R.HOLE_CLR + v["d"] / 2))
        own_add = [[] for _ in range(NL)]
        self.own_pads = []
        for p in g.pads:
            if p["kind"] == "npth" or not p["poly"].intersects(sel):
                continue
            if p["net"] == net:
                self.own_pads.append(p)
                if getattr(R, "TRUE", False):
                    if p["kind"] != "pth":
                        vg.append(p["poly"]); vd.append(0.0)
                else:
                    vg.append(p["poly"]); vd.append(VD / 2)
                E_ = p["poly"].buffer(-w / 2 + 1e-6)
                for li in p["layers"]:
                    if li < NL and not E_.is_empty:
                        own_add[li].append(E_)
                continue
            pg, pr, ae = _pad_geom(R, p)
            if getattr(R, "TRUE", False) and p.get("ovr") is not None:
                c = max(p["ovr"], p.get("mask_exp") or 0.0) + ae
            else:
                c = max(cn, max(R.clr(p["net"]), p.get("cfl") or 0.0, p.get("mask_exp") or 0.0) + ae)
            for li in p["layers"]:
                if li < NL:
                    tg[li].append(pg); td[li].append(pr + c + w / 2)
            vg.append(pg); vd.append(pr + max(c + VD / 2, VDR / 2 + R.HOLE_CLR))
        for h in g.holes:
            x, y, r, hp = h
            e3 = 3 + (hp.get("hole_e") or 0.0)       # a hole grown by a local clearance override reaches further
            if not (sx0 - e3 <= x <= sx1 + e3 and sy0 - e3 <= y <= sy1 + e3):
                continue
            H = g.hole_geom(h)
            for li in range(NL):
                tg[li].append(H); td[li].append(r + R.HOLE_CLR + w / 2)
            vg.append(H); vd.append(max(r + R.HOLE_CLR + VD / 2, r + R.H2H + VDR / 2))
        for (x, y, r) in g.drills:
            if sx0 <= x <= sx1 and sy0 <= y <= sy1:
                vg.append(Point(x, y)); vd.append(r + R.H2H + VDR / 2)
        for poly, ls in R.rule_keep:
            if sel.intersects(poly):
                for li in ls:
                    tg[li].append(poly); td[li].append(w / 2)
        for z in g.bd["zones"]:
            if z.get("rule_area") and z.get("no_vias") and set(z["layers"]) & set(g.layers):
                poly = mkpoly(z["outline"])    # (a rule area on no copper layer forbids no via: I136)
                if poly is not None and sel.intersects(poly):
                    vg.append(poly); vd.append(VD / 2)
        for poly, l, allowed in getattr(R, "mask_keep", []):
            if allowed != nid and sel.intersects(poly):
                tg[l].append(poly); td[l].append(w / 2)
                vg.append(poly); vd.append(VD / 2)
        thard = getattr(R, "therm_hard", set())
        for (poly, tnid, ls, zclr, pk) in getattr(R, "thermals", []):
            if tnid != nid and sel.intersects(poly):
                c = max(zclr, cn)
                if ks and pk not in thard:
                    for li in ls:
                        self.soft_therm[li].append(poly.buffer(c + w / 2, quad_segs=4))
                    soft_v.append(poly.buffer(c + VD / 2, quad_segs=4))
                else:
                    for li in ls:
                        tg[li].append(poly); td[li].append(c + w / 2)
                    vg.append(poly); vd.append(c + VD / 2)
        for (G, D, lis) in hard:
            for li in lis:
                if li < NL:
                    tg[li].append(G); td[li].append(D)
        E = R.edge_net.get(net, R.EDGE) if getattr(R, "edge_net", None) else R.EDGE
        inner_t = g.outline.buffer(-((E + w / 2) / COSQ - SHRINK), quad_segs=QS)
        inner_v = g.outline.buffer(-((E + VD / 2) / COSQ - SHRINK), quad_segs=QS)
        nb = 0
        self.F = []
        for li in range(NL):
            Fl = B.intersection(inner_t)
            if tg[li]:
                obs = shapely.buffer(_arr(tg[li]), np.maximum(np.array(td[li]) / COSQ - SHRINK, 1e-6), quad_segs=QS)
                nb += len(obs)
                Fl = Fl.difference(shapely.union_all(obs))
            if own_add[li]:
                Fl = Fl.union(shapely.union_all(own_add[li]).intersection(B))
            self.F.append(_orient(Fl))
        self._vg, self._vd, self._tg, self._td = vg, vd, tg, td
        Vf = B.intersection(inner_v)
        if vg:
            obs = shapely.buffer(_arr(vg), np.maximum(np.array(vd) / COSQ - SHRINK, 1e-6), quad_segs=QS)
            nb += len(obs)
            Vf = Vf.difference(shapely.union_all(obs))
        self.V = Vf
        self.Fp = []
        self._E = [None] * NL
        for Fl in self.F:
            Fg = Fl.buffer(COVER_TOL, quad_segs=2) if not Fl.is_empty else Fl
            shapely.prepare(Fg)
            self.Fp.append(Fg)
        # reflex nodes per layer
        self.refl = [_reflex(Fl) for Fl in self.F]
        self.wall = [_wall_points(Fl) for Fl in self.F]
        # via candidates: grid samples + reflex vertices of the via region, inside every layer's free region, not on
        # the router's via maps (no-via areas, plane via forbid, thermal / mask reservations)
        self.vias = np.zeros((0, 2))
        if NL > 1 and not Vf.is_empty:
            x0, y0, x1, y1 = Vf.bounds
            step = VIA_STEP
            while ((x1 - x0) / step + 1) * ((y1 - y0) / step + 1) > 4 * VIA_MAX:
                step *= 1.5
            xs = np.arange(math.floor(x0 / step) * step, x1 + step, step)
            ys = np.arange(math.floor(y0 / step) * step, y1 + step, step)
            XX, YY = np.meshgrid(xs, ys)
            pts = np.stack([XX.ravel(), YY.ravel()], axis=1)
            vr, _, _ = _reflex(_orient(Vf))
            # small via regions (zero-slack slivers between items, often with no reflex vertex and no grid sample):
            # an interior point and every vertex
            sl = []
            for poly in _polys(Vf):
                if poly.area < SLIVER_A:
                    q = poly.point_on_surface()
                    sl.append([[q.x, q.y]])
                    sl.append(np.asarray(poly.exterior.coords)[:-1])
            if sl:
                vr = np.concatenate([np.concatenate(sl)] + ([vr] if len(vr) else []))
            pts = np.concatenate([vr, pts]) if len(vr) else pts
            Vp = Vf.buffer(COVER_TOL, quad_segs=2)
            shapely.prepare(Vp)
            ok = shapely.contains_xy(Vp, pts[:, 0], pts[:, 1])
            for Fg in self.Fp:
                ok &= shapely.contains_xy(Fg, pts[:, 0], pts[:, 1])
            pts = pts[ok]
            if len(pts):
                gi = np.clip(np.rint((pts[:, 1] - g.y0) / g.step - 0.5).astype(np.int64), 0, R.ni - 1)
                gj = np.clip(np.rint((pts[:, 0] - g.x0) / g.step - 0.5).astype(np.int64), 0, R.nj - 1)
                bad = R.novia[gi, gj].copy()
                vf = R.via_forbid.get(net)
                if vf is not None:
                    bad |= vf[gi, gj]
                vt = R.vtherm[gi, gj]; bad |= (vt != -1) & (vt != nid)
                vm = R.vmask[gi, gj]; bad |= (vm != -1) & (vm != nid)
                pts = pts[~bad]
            if len(pts) > VIA_MAX:
                # keep the reflex (tangent) ones first, then an even subsample of the rest (deterministic)
                nr = min(int(ok[:len(vr)].sum()) if len(vr) else 0, VIA_MAX // 2)
                rest = pts[nr:]
                k = max(1, int(math.ceil(len(rest) / (VIA_MAX - nr))))
                pts = np.concatenate([pts[:nr], rest[::k]])
            self.vias = pts
        # extra via cost: a via centre in another net's soft thermal reservation (kicad space)
        self.vpen = np.zeros(len(self.vias))
        if soft_v and len(self.vias):
            U = shapely.union_all(soft_v)
            self.vpen[shapely.contains_xy(U, self.vias[:, 0], self.vias[:, 1])] = THERM_VIA
        self.nobs = nb
        if determ.ON:
            determ.charge(BUILD_S * nb)

    def _edges(self, li):
        if self._E[li] is None:
            E0, E1, EP = [], [], []
            for poly in _polys(self.F[li]):
                for ring in [poly.exterior] + list(poly.interiors):
                    c = np.asarray(ring.coords)[:-1]
                    if len(c) < 2:
                        continue
                    E0.append(c); E1.append(np.roll(c, -1, axis=0)); EP.append(np.roll(c, 1, axis=0))
            if E0:
                E0, E1, EP = np.concatenate(E0), np.concatenate(E1), np.concatenate(EP)
            else:
                E0 = E1 = EP = np.zeros((0, 2))
            tree = shapely.STRtree(shapely.linestrings(np.stack([E0, E1], axis=1))) if len(E0) else None
            self._E[li] = (E0, E1, EP, tree)
        return self._E[li]

    def _egrid(self, li):
        """uniform bucket grid over layer li's boundary edges (each edge in every cell its bounding box, grown by
        GRID_M, overlaps): the candidate filter of covers() (replaces the STRtree query, same result)."""
        if not hasattr(self, "_G"):
            self._G = [None] * self.NL
        if self._G[li] is None:
            E0, E1, EP, tree = self._edges(li)
            if not len(E0):
                self._G[li] = ()
                return self._G[li]
            bx0 = np.minimum(E0[:, 0], E1[:, 0]); bx1 = np.maximum(E0[:, 0], E1[:, 0])
            by0 = np.minimum(E0[:, 1], E1[:, 1]); by1 = np.maximum(E0[:, 1], E1[:, 1])
            gx0, gy0 = float(bx0.min()) - 1.0, float(by0.min()) - 1.0
            W, H = float(bx1.max()) + 1.0 - gx0, float(by1.max()) + 1.0 - gy0
            h = max(GRID_H, math.sqrt(W * H / max(1, len(E0))))
            nx, ny = int(W / h) + 1, int(H / h) + 1
            cs, ci = _grid_build(bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, GRID_M)
            cd = E1 - E0
            LE = np.maximum(np.hypot(cd[:, 0], cd[:, 1]), 1e-15)     # (numpy's hypot, as the reference)
            self._G[li] = (LE, bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, cs, ci)
        return self._G[li]

    def _fgrid(self, li):
        """boundary-edge bucket grid of the COVER_TOL-grown free region (covers' interior samples in numba)."""
        if not hasattr(self, "_FG"):
            self._FG = [None] * self.NL
        if self._FG[li] is None:
            Fg = self.Fp[li]
            self._FG[li] = (_ring_grid(Fg) if not Fg.is_empty else None) or ()
        return self._FG[li] or None

    def covers(self, li, A, Bp):
        """bool array: segments A[k] -> B[k] lie in layer li's free region (same contract and result as
        _covers_tree; the edge candidates come from a bucket grid walked along each segment in numba)."""
        n = len(A)
        if n == 0:
            return np.zeros(0, bool)
        A = np.ascontiguousarray(A, dtype=float); Bp = np.ascontiguousarray(Bp, dtype=float)
        E0, E1, EP, tree = self._edges(li)
        if tree is None:
            ok = np.ones(n, bool)
            for t in (0.5, 0.25, 0.75):
                M = A + (Bp - A) * t
                ok &= shapely.contains_xy(self.Fp[li], M[:, 0], M[:, 1])
            return ok
        # the edge test first (numba, early exit; most candidates cross a wall), then the three interior samples
        # (one contains_xy call) only for the segments it passed: the same conjunction as _covers_tree
        LE, bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, cs, ci = self._egrid(li)
        ab = Bp - A
        LS = np.maximum(np.hypot(ab[:, 0], ab[:, 1]), 1e-15)
        bad, amb = _cover_kernel(A, Bp, LS, E0, E1, EP, LE, bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, cs, ci, GRID_M)
        ok = ~bad
        idx = np.nonzero(ok)[0]
        if len(idx):
            fg = self._fgrid(li)
            if fg is not None:
                ok[idx] = _mid_kernel(A, Bp, idx, *fg)
            else:
                Ai, Bi = A[idx], Bp[idx]
                M = np.concatenate([Ai + (Bi - Ai) * t for t in (0.5, 0.25, 0.75)])
                ok[idx] = shapely.contains_xy(self.Fp[li], M[:, 0], M[:, 1]).reshape(3, len(idx)).all(axis=0)
        amb &= ok
        if amb.any():
            for g in np.nonzero(amb)[0].tolist():
                ok[g] = bool(self.Fp[li].covers(shapely.LineString([A[g], Bp[g]])))
        return ok

    def _covers_tree(self, li, A, Bp):
        """(reference implementation of covers(), STRtree candidates; kept for the equivalence test)
        bool array: segments A[k] -> B[k] lie in layer li's free region.  Exact test on the boundary edges (no
        proper crossing, no entry through a vertex in the segment's interior; touching and running along the
        boundary are allowed) plus interior samples inside the region."""
        n = len(A)
        if n == 0:
            return np.zeros(0, bool)
        A = np.asarray(A, float); Bp = np.asarray(Bp, float)
        E0, E1, EP, tree = self._edges(li)
        ok = np.ones(n, bool)
        for t in (0.5, 0.25, 0.75):
            M = A + (Bp - A) * t
            ok &= shapely.contains_xy(self.Fp[li], M[:, 0], M[:, 1])
        if tree is None or not ok.any():
            return ok
        idx = np.nonzero(ok)[0]
        lines = shapely.linestrings(np.stack([A[idx], Bp[idx]], axis=1))
        q = tree.query(lines)
        if q.shape[1] == 0:
            return ok
        k, e = q[0], q[1]
        a = A[idx][k]; b = Bp[idx][k]; c = E0[e]; d = E1[e]; p = EP[e]
        ab = b - a
        L = np.maximum(np.hypot(ab[:, 0], ab[:, 1]), 1e-15)
        def side(P_):
            return (ab[:, 0] * (P_[:, 1] - a[:, 1]) - ab[:, 1] * (P_[:, 0] - a[:, 0])) / L
        dc, dd, dp = side(c), side(d), side(p)
        cd = d - c
        Le = np.maximum(np.hypot(cd[:, 0], cd[:, 1]), 1e-15)
        ea = (cd[:, 0] * (a[:, 1] - c[:, 1]) - cd[:, 1] * (a[:, 0] - c[:, 0])) / Le
        eb = (cd[:, 0] * (b[:, 1] - c[:, 1]) - cd[:, 1] * (b[:, 0] - c[:, 0])) / Le
        tol = 1e-9
        proper = (dc * dd < 0) & (np.abs(dc) > tol) & (np.abs(dd) > tol) & (ea * eb < 0) & (np.abs(ea) > tol) & (np.abs(eb) > tol)
        t = ((c[:, 0] - a[:, 0]) * ab[:, 0] + (c[:, 1] - a[:, 1]) * ab[:, 1]) / (L * L)
        onl = (np.abs(dc) <= tol) & (t * L > tol) & ((1 - t) * L > tol)
        vx = onl & (dp * dd < 0) & (np.abs(dp) > tol) & (np.abs(dd) > tol)
        bad = proper | vx
        if bad.any():
            ok[idx[np.unique(k[bad])]] = False
        # a boundary vertex on the segment's interior next to a collinear edge (the segment runs along a wall and
        # may leave it where the wall turns): decided by shapely's exact covers on the tolerance-grown region
        amb = onl & ~vx & ((np.abs(dp) <= tol) | (np.abs(dd) <= tol))
        if amb.any():
            for j in np.unique(k[amb]).tolist():
                g = idx[j]
                if ok[g]:
                    ok[g] = bool(self.Fp[li].covers(shapely.LineString([A[g], Bp[g]])))
        return ok

    def comp_of(self, li, pts):
        """index of the free-region polygon of layer li holding each point (-1: none)."""
        out = np.full(len(pts), -1, np.int64)
        if len(pts) == 0:
            return out
        if not hasattr(self, "_cp"):
            self._cp = [None] * self.NL
        if self._cp[li] is None:
            ps = [p.buffer(COVER_TOL, quad_segs=2) for p in _polys(self.F[li])]
            for p in ps:
                shapely.prepare(p)
            self._cp[li] = (ps, shapely.STRtree(ps) if ps else None)
        ps, tree = self._cp[li]
        if tree is None:
            return out
        q = tree.query(shapely.points(np.asarray(pts, float)), predicate="intersects")
        if q.shape[1]:
            # (lowest polygon index per point, as the per-polygon loop gave)
            order = np.lexsort((q[1], q[0]))
            pi, ki = q[0][order], q[1][order]
            first = np.ones(len(pi), bool)
            first[1:] = pi[1:] != pi[:-1]
            out[pi[first]] = ki[first]
        return out


# ---------------------------------------------------------------------------------------------- soft costs
class Soft:
    """soft penalty regions per layer, grouped by penalty value: [(union geometry, pen)]."""

    def __init__(self, sp, soft):
        NL = sp.NL
        L = sp.L
        B = shapely.box(*sp.box).buffer(0.5)
        groups = [dict() for _ in range(NL)]
        for it in soft:
            ly, a, b, D = it[:4]
            pv = float(it[4]) if len(it) > 4 else 4.0
            G = LineString([a, b]) if (a[0], a[1]) != (b[0], b[1]) else Point(a)
            if G.distance(B) > D:
                continue
            for li in (range(NL) if ly is None else [L.index(ly)]):
                groups[li].setdefault(round(pv, 6), []).append(G.buffer(D, quad_segs=4))
        if getattr(sp.R, "KSPACE", False):
            import kspace
            for li in range(NL):
                if sp.soft_therm[li]:
                    groups[li].setdefault(round(kspace.THERM_PEN, 6), []).extend(sp.soft_therm[li])
        self.g = []
        self.verts = []
        for li in range(NL):
            gl = []
            vs = []
            for pv in sorted(groups[li]):
                U = shapely.union_all(groups[li][pv]).intersection(B)
                if U.is_empty:
                    continue
                shapely.prepare(U)
                gl.append((U, pv, _ring_grid(U)))
                for poly in _polys(U):
                    for ring in [poly.exterior] + list(poly.interiors):
                        vs.append(np.asarray(ring.simplify(0.01).coords)[:-1])
            self.g.append(gl)
            v = np.concatenate(vs) if vs else np.zeros((0, 2))
            if len(v):
                v = v[shapely.contains_xy(sp.Fp[li], v[:, 0], v[:, 1])]
            self.verts.append(v)
        self.any = any(self.g)

    def pen(self, li, A, Bp):
        """extra cost (mm) of segments A[k] -> B[k] on layer li: sum of pen x length inside each region.  The length
        inside comes from a numba kernel over the region's boundary edges (bucket grid); it equals GEOS's
        length(intersection) up to rounding (pen_geos, the reference: about 1 ms per line on a dense board)."""
        out = np.zeros(len(A))
        if not self.g[li] or not len(A):
            return out
        A = np.ascontiguousarray(A, dtype=float); Bp = np.ascontiguousarray(Bp, dtype=float)
        ab = Bp - A
        LS = np.maximum(np.hypot(ab[:, 0], ab[:, 1]), 1e-15)
        lines = None
        for U, pv, kg in self.g[li]:
            if kg is None:
                if lines is None:
                    lines = shapely.linestrings(np.stack([A, Bp], axis=1))
                hit = shapely.intersects(U, lines)
                if hit.any():
                    out[hit] += pv * shapely.length(shapely.intersection(lines[hit], U))
                continue
            # (a segment that misses the region gets exactly 0: no cut, every piece's midpoint outside)
            out += pv * _pen_kernel(A, Bp, LS, *kg, GRID_M)
        return out

    def pen_geos(self, li, A, Bp):
        """reference of pen(): GEOS intersection lengths."""
        out = np.zeros(len(A))
        if not self.g[li] or not len(A):
            return out
        lines = shapely.linestrings(np.stack([A, Bp], axis=1))
        for U, pv, kg in self.g[li]:
            hit = shapely.intersects(U, lines)
            if hit.any():
                out[hit] += pv * shapely.length(shapely.intersection(lines[hit], U))
        return out


def _ring_grid(U):
    """boundary edges of a (multi)polygon region in a bucket grid, for _pen_kernel; None: not polygonal (GEOS)."""
    if U.geom_type not in ("Polygon", "MultiPolygon"):
        return None
    E0, E1 = [], []
    for poly in _polys(U):
        for ring in [poly.exterior] + list(poly.interiors):
            c = np.asarray(ring.coords)
            if len(c) >= 2:
                E0.append(c[:-1]); E1.append(c[1:])
    if not E0:
        return None
    E0 = np.ascontiguousarray(np.concatenate(E0)); E1 = np.ascontiguousarray(np.concatenate(E1))
    bx0 = np.minimum(E0[:, 0], E1[:, 0]); bx1 = np.maximum(E0[:, 0], E1[:, 0])
    by0 = np.minimum(E0[:, 1], E1[:, 1]); by1 = np.maximum(E0[:, 1], E1[:, 1])
    gx0, gy0 = float(bx0.min()) - 1.0, float(by0.min()) - 1.0
    W, H = float(bx1.max()) + 1.0 - gx0, float(by1.max()) + 1.0 - gy0
    h = max(GRID_H, math.sqrt(W * H / max(1, len(E0))))
    nx, ny = int(W / h) + 1, int(H / h) + 1
    cs, ci = _grid_build(bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, GRID_M)
    st = _cell_status(E0, E1, gx0, gy0, h, nx, ny, cs, ci)
    return (E0, E1, bx0, by0, bx1, by1, gx0, gy0, h, nx, ny, cs, ci, st)


# ---------------------------------------------------------------------------------------------- islands -> points
def _island_points(sp, I, li):
    """join points of island I on layer li that lie in the free region: [(x, y)]."""
    g = sp.R.g
    pts = []
    for p in I.pads:
        if li in p["layers"]:
            pts.append((p["X"], p["Y"]))
    for v in I.vias:
        pts.append((v["x"], v["y"]))
    for s in I.segs:
        if sp.L.index(s["layer"]) != li:
            continue
        a, b = np.asarray(s["a"], float), np.asarray(s["b"], float)
        n = max(1, int(math.ceil(math.dist(a, b) / PT_STEP)))
        for k in range(n + 1):
            q = a + (b - a) * (k / n)
            pts.append((float(q[0]), float(q[1])))
    if not pts:
        return np.zeros((0, 2))
    P = np.unique(np.round(np.asarray(pts, float), 6), axis=0)
    ok = shapely.contains_xy(sp.Fp[li], P[:, 0], P[:, 1])
    out = P[ok]
    # pads whose centre is not in the free region (track wider than the pad's free core): nearest free point in the pad
    for p in I.pads:
        if li not in p["layers"]:
            continue
        c = (p["X"], p["Y"])
        if shapely.contains_xy(sp.Fp[li], c[0], c[1]):
            continue
        Q = sp.F[li].intersection(p["poly"].buffer(-1e-4))
        if not Q.is_empty:
            q = shapely.ops.nearest_points(Q, Point(c))[0]
            out = np.concatenate([out, np.array([[q.x, q.y]])])
    return out


def _island_segs(sp, I, li):
    return [(tuple(s["a"]), tuple(s["b"])) for s in I.segs if sp.L.index(s["layer"]) == li and
            tuple(s["a"]) != tuple(s["b"])]


# ---------------------------------------------------------------------------------------------- search
def _cross(dx, dy, ex, ey):
    return dx * ey - dy * ex


@njit(cache=True)
def _cands(P, prv, nxt, refl, far, tgt, done, dist, hs, px, py, gu, dix, diy, hd, urefl, a1x, a1y, a2x, a2y, goal_g, rmax,
           rloc, turn, acute):
    """candidate edges from node u at (px, py): indices and costs (length + bend) of the nodes v that are not done,
    within rmax in x and y (targets always), local (rloc) unless tangent nodes, tangent at a reflex v (both ring
    neighbours on one side of the line) and, for a reflex v, at a reflex u; cheaper than dist[v]; f < goal."""
    n = P.shape[0]
    out = np.empty(n, np.int64)
    cost = np.empty(n, np.float64)
    m = 0
    for k in range(n):
        if done[k]:
            continue
        dx = P[k, 0] - px
        dy = P[k, 1] - py
        if not tgt[k] and (abs(dx) > rmax or abs(dy) > rmax):
            continue
        L = math.sqrt(dx * dx + dy * dy)
        if L <= 1e-9:
            continue
        r = refl[k]
        if not (far[k] or tgt[k] or L <= rloc):
            continue
        if r:
            s1 = dx * (prv[k, 1] - P[k, 1]) - dy * (prv[k, 0] - P[k, 0])
            s2 = dx * (nxt[k, 1] - P[k, 1]) - dy * (nxt[k, 0] - P[k, 0])
            if s1 * s2 < -1e-15:
                continue
            if urefl:
                # (edges to non-tangent nodes - vias, join points - are not filtered at u: in zero-slack slivers
                # the last bend's tangency is numerically fragile, and those edges are local anyway)
                t1 = dx * a1y - dy * a1x
                t2 = dx * a2y - dy * a2x
                if t1 * t2 < -1e-15:
                    continue
        b = gu + L
        if hd:
            cs = (dx * dix + dy * diy) / L
            if cs > 1.0:
                cs = 1.0
            elif cs < -1.0:
                cs = -1.0
            ang = math.acos(cs)
            b += turn * ang
            if ang > math.pi / 2 + 1e-6:
                b += acute
        if b >= dist[k] or b + hs[k] >= goal_g:
            continue
        out[m] = k
        cost[m] = b
        m += 1
    return out[:m], cost[:m]


def search(sp, soft, src, tgt, tgt_segs, vcost, work):
    """lazy A* over (layer, node).  src / tgt: per layer arrays of points; tgt_segs: per layer [(a, b)] target track
    centrelines (a path may end on the projection).  Returns [(layer, (x, y))] or None."""
    NL = sp.NL
    nodes = []          # per layer: dict(P, prv, nxt, refl mask, via mask, tgt mask)
    for li in range(NL):
        rP, rA, rB = sp.refl[li]
        parts = [rP, sp.vias, sp.wall[li], soft.verts[li], src[li], tgt[li]]
        P = np.concatenate([q for q in parts if len(q)] or [np.zeros((0, 2))])
        n = len(P)
        prv = np.full((n, 2), np.nan); nxt = np.full((n, 2), np.nan)
        nr = len(rP)
        prv[:nr] = rA; nxt[:nr] = rB
        isvia = np.zeros(n, bool); isvia[nr:nr + len(sp.vias)] = True
        far = np.arange(n) < nr                     # long-range nodes: reflex vertices and soft-region vertices
        o = nr + len(sp.vias) + len(sp.wall[li])
        far[o:o + len(soft.verts[li])] = True
        istgt = np.zeros(n, bool)
        if len(tgt[li]):
            istgt[n - len(tgt[li]):] = True
        nodes.append(dict(P=P, prv=prv, nxt=nxt, refl=np.arange(n) < nr, far=far, via=isvia, tgt=istgt, n=n,
                          vbase=nr))
    # heuristic: Euclidean distance to the nearest target point / track, any layer
    tg = [Point(q) for li in range(NL) for q in tgt[li]] + [LineString([a, b]) for li in range(NL) for a, b in tgt_segs[li]]
    if not tg:
        return None
    T = shapely.union_all(tg)
    # nearest part of the union through an STRtree: the same GEOS distances as distance(T, points), ~4x faster
    Ttree = shapely.STRtree(shapely.get_parts(T))
    hs = []
    for li in range(NL):
        P = nodes[li]["P"]
        if len(P):
            _, dT = Ttree.query_nearest(shapely.points(P), return_distance=True, all_matches=False)
            hs.append(HW * dT)
        else:
            hs.append(np.zeros(0))
    INF = float("inf")
    dist = [np.full(nodes[li]["n"], INF) for li in range(NL)]
    done = [np.zeros(nodes[li]["n"], bool) for li in range(NL)]
    pred = [np.full((nodes[li]["n"], 2), -1, np.int64) for li in range(NL)]
    heap = []
    cnt = 0
    for li in range(NL):
        n = nodes[li]["n"]
        k0 = n - len(tgt[li]) - len(src[li])
        for k in range(k0, k0 + len(src[li])):
            dist[li][k] = 0.0
            heapq.heappush(heap, (hs[li][k], cnt, li, k)); cnt += 1
    tsegs = []
    for li in range(NL):
        if tgt_segs[li]:
            A = np.array([a for a, b in tgt_segs[li]], float); Bq = np.array([b for a, b in tgt_segs[li]], float)
            tsegs.append((A, Bq))
        else:
            tsegs.append(None)
    goal = None
    goal_g = INF
    nexp = 0
    nvis = 0
    while heap and nexp < MAXEXP:
        f, _, li, u = heapq.heappop(heap)
        if f >= goal_g:
            break
        if done[li][u]:
            continue
        done[li][u] = True
        nexp += 1
        N = nodes[li]
        gu = dist[li][u]
        pu = N["P"][u]
        if N["tgt"][u]:
            goal, goal_g = ("node", li, u, None), gu
            break
        # incoming direction (same layer predecessor)
        pl, pk = pred[li][u]
        din = None
        if pl == li and pk >= 0:
            d0 = pu - nodes[pl]["P"][pk]
            nn = math.hypot(d0[0], d0[1])
            if nn > 1e-12:
                din = d0 / nn
        # via transitions
        if N["via"][u]:
            vk = u - N["vbase"]
            for l2 in range(NL):
                if l2 == li:
                    continue
                k2 = nodes[l2]["vbase"] + vk
                g2 = gu + vcost + sp.vpen[vk]
                if g2 < dist[l2][k2] and not done[l2][k2]:
                    dist[l2][k2] = g2
                    pred[l2][k2] = (li, u)
                    heapq.heappush(heap, (g2 + hs[l2][k2], cnt, l2, k2)); cnt += 1
        # candidate edges u -> v (nodes within RMAX, and every target node): not done, tangent at reflex v (and
        # at u if u is reflex), cheaper than v's current cost (numba kernel)
        if din is not None:
            dix, diy, hd = din[0], din[1], True
        else:
            dix, diy, hd = 0.0, 0.0, False
        ur = bool(N["refl"][u])
        a1 = N["prv"][u] - pu if ur else np.zeros(2)
        a2 = N["nxt"][u] - pu if ur else np.zeros(2)
        J, base = _cands(N["P"], N["prv"], N["nxt"], N["refl"], N["far"], N["tgt"], done[li], dist[li], hs[li], pu[0], pu[1],
                         gu, dix, diy, hd, ur, a1[0], a1[1], a2[0], a2[1], goal_g, RMAX, R_LOCAL, TURN, ACUTE)
        P = N["P"][J]
        cand = np.ones(len(J), bool)
        idx = np.nonzero(cand)[0]
        if len(idx):
            A = np.repeat(pu[None, :], len(idx), axis=0)
            vis = sp.covers(li, A, P[idx])
            nvis += len(idx)
            idx = idx[vis]
            if len(idx):
                cost = base[idx]
                if soft.any:
                    cost = cost + soft.pen(li, A[:len(idx)], P[idx])
                for k, c in zip(J[idx].tolist(), cost.tolist()):
                    if c < dist[li][k]:
                        dist[li][k] = c
                        pred[li][k] = (li, u)
                        heapq.heappush(heap, (c + hs[li][k], cnt, li, k)); cnt += 1
        # projections onto target tracks of this layer
        ts = tsegs[li]
        if ts is not None:
            A_, B_ = ts
            d = B_ - A_
            L2 = (d * d).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                t = np.clip(((pu - A_) * d).sum(axis=1) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
            Q = A_ + d * t[:, None]
            dq = np.hypot(Q[:, 0] - pu[0], Q[:, 1] - pu[1])
            ok = (gu + dq < goal_g) & (dq > 1e-9)
            if ok.any():
                Qk = Q[ok]
                vis = sp.covers(li, np.repeat(pu[None, :], len(Qk), axis=0), Qk)
                nvis += len(Qk)
                if vis.any():
                    Qv = Qk[vis]
                    c = gu + np.hypot(Qv[:, 0] - pu[0], Qv[:, 1] - pu[1])
                    if soft.any:
                        c = c + soft.pen(li, np.repeat(pu[None, :], len(Qv), axis=0), Qv)
                    j = int(np.argmin(c))
                    if c[j] < goal_g:
                        goal, goal_g = ("proj", li, u, (float(Qv[j][0]), float(Qv[j][1]))), float(c[j])
                        heapq.heappush(heap, (goal_g, cnt, -1, -1)); cnt += 1
        if heap and heap[0][2] == -1:
            # the best open entry is the projection goal: done
            break
    LAST.clear(); LAST.update(dist=dist, done=done, nodes=nodes, nexp=nexp, nvis=nvis)
    work.exp += nexp
    if determ.ON:
        # an expansion scans every node of its layer (numba): its cost grows with the node count
        nn = max(nodes[k]["n"] for k in range(NL)) if NL else 0
        determ.charge(EXP_S * nexp * max(1.0, nn / 20000.0) + VIS_S * nvis)
    if goal is None:
        return None
    kind, li, u, q = goal
    path = []
    if kind == "proj":
        path.append((li, q))
    while u >= 0:
        path.append((li, tuple(float(x) for x in nodes[li]["P"][u])))
        li, u = pred[li][u]
        li = int(li); u = int(u)
    return path[::-1]


# ---------------------------------------------------------------------------------------------- style
def _octi(a, b):
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    return dx < 1e-9 or dy < 1e-9 or abs(dx - dy) < 1e-9


def _corners(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    ax_, ay_ = abs(dx), abs(dy)
    sx, sy = math.copysign(1, dx), math.copysign(1, dy)
    if ax_ >= ay_:
        return [(a[0] + sx * (ax_ - ay_), a[1]), (a[0] + sx * ay_, b[1])]
    return [(a[0], a[1] + sy * (ay_ - ax_)), (a[0] + sx * ax_, a[1] + sy * ax_)]


def octilinearise(sp, soft, li, pts):
    """greedy: from each vertex, the farthest later vertex reachable by one octilinear segment or an octilinear
    dog-leg in the free region (no more soft penalty than the original sub-path); else the farthest one reachable
    by a straight any-angle segment; else the next vertex."""
    pts = [tuple(p) for p in pts]
    n = len(pts)
    if n <= 2 and (n < 2 or _octi(pts[0], pts[1])):
        return pts
    P = np.asarray(pts, float)
    seg_pen = soft.pen(li, P[:-1], P[1:]) if soft.any else np.zeros(n - 1)
    cum = np.concatenate([[0.0], np.cumsum(seg_pen)])
    out = [pts[0]]
    i = 0
    while i < n - 1:
        a = pts[i]
        js = list(range(min(n - 1, i + MAXJ), i, -1))
        cand = []           # (j, [points after a])
        for j in js:
            b = pts[j]
            if _octi(a, b):
                cand.append((j, [b]))
            else:
                for c in _corners(a, b):
                    cand.append((j, [c, b]))
        A, Bq, owner = [], [], []
        for k, (j, rest) in enumerate(cand):
            q = a
            for r_ in rest:
                A.append(q); Bq.append(r_); owner.append(k); q = r_
        A = np.asarray(A, float); Bq = np.asarray(Bq, float); owner = np.asarray(owner)
        vis = sp.covers(li, A, Bq)
        pen = soft.pen(li, A, Bq) if soft.any else np.zeros(len(A))
        okc = np.ones(len(cand), bool)
        pc = np.zeros(len(cand))
        np.logical_and.at(okc, owner, vis)
        np.add.at(pc, owner, pen)
        pick = None
        for k, (j, rest) in enumerate(cand):
            if okc[k] and pc[k] <= cum[j] - cum[i] + 1e-6:
                pick = (j, rest); break
        if pick is None:
            # any-angle string pulling
            Bs = np.asarray([pts[j] for j in js], float)
            vis = sp.covers(li, np.repeat(np.asarray(a, float)[None, :], len(Bs), axis=0), Bs)
            pen = soft.pen(li, np.repeat(np.asarray(a, float)[None, :], len(Bs), axis=0), Bs) if soft.any else np.zeros(len(Bs))
            for k, j in enumerate(js):
                if j == i + 1 or (vis[k] and pen[k] <= cum[j] - cum[i] + 1e-6):
                    pick = (j, [pts[j]]); break
        j, rest = pick
        for r_ in rest:
            if r_ != out[-1]:
                out.append(r_)
        i = j
    # drop collinear interior points
    res = [out[0]]
    for p in out[1:]:
        if len(res) >= 2:
            a, b = res[-2], res[-1]
            cr = (b[0] - a[0]) * (p[1] - b[1]) - (b[1] - a[1]) * (p[0] - b[0])
            dt = (b[0] - a[0]) * (p[0] - b[0]) + (b[1] - a[1]) * (p[1] - b[1])
            if abs(cr) < 1e-12 and dt > 0:
                # merged chord: still in the free region?
                if sp.covers(li, np.array([a], float), np.array([p], float))[0]:
                    res[-1] = p
                    continue
        res.append(p)
    return res


# ---------------------------------------------------------------------------------------------- connect
def _space(R, others, net, w, bx, hard, cache):
    ck = ("gl", net, bx, round(w, 6))
    if cache is not None and not hard and ck in cache:
        return cache[ck]
    sp = Space(R, others, net, w, bx, hard)
    if cache is not None and not hard:
        cache[ck] = sp
    return sp


def _igeoms(I):
    import exactroute as X
    return [p["poly"] for p in I.pads] + [X._geom(s) for s in I.segs] + [Point(v["x"], v["y"]) for v in I.vias]


def _boxes(R, geoms, box_hint):
    import exactroute as X
    g = R.g
    ib = X._bbox(geoms)
    boxes = []
    if box_hint is not None:
        boxes.append(X._grow(box_hint, 2.5))
        boxes.append(X._grow(X._union(box_hint, ib), 5.0))
    else:
        boxes.append(X._grow(ib, 5.0))
    # a bigger box is cheap here (no raster): the detour may leave the raster stage's boxes
    boxes.append(X._grow(ib if box_hint is None else X._union(box_hint, ib), BOX_BIG))
    gb = g.outline.bounds
    out = []
    for bx in boxes:
        bx = (max(bx[0], gb[0]), max(bx[1], gb[1]), min(bx[2], gb[2]), min(bx[3], gb[3]))
        bx = tuple(round(v, 4) for v in bx)
        if bx not in out:
            out.append(bx)
    return out


def connect(R, cur, net, w, box_hint, work, log, soft=(), cache=None, vcost=3.0, hard=()):
    """exactroute.connect with the tangent-graph search (same contract)."""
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
    sf_cache = {}
    while len(isl_work) > 1:
        # source: the island with most pads (ties: first), targets: all others; the search boxes are those of the
        # nearest target island and the source's nearest point to it (spread nets get small boxes per join)
        si = max(range(len(isl_work)), key=lambda k: (len(isl_work[k].pads), -k))
        S = isl_work[si]
        T = [I for k, I in enumerate(isl_work) if k != si]
        Sg = shapely.union_all(_igeoms(S))
        dT = [Sg.distance(shapely.union_all(_igeoms(I))) for I in T]
        Tn = T[int(np.argmin(dT))]
        Tg = shapely.union_all(_igeoms(Tn))
        qs = shapely.ops.nearest_points(Sg, Tg)[0]
        res = None
        unreach = True
        for bx in _boxes(R, _igeoms(Tn) + [qs], box_hint):
            sp = _space(R, others, net, w, bx, hard, cache)
            src = [_island_points(sp, S, li) for li in range(sp.NL)]
            tgt = [np.concatenate([_island_points(sp, I, li) for I in T] or [np.zeros((0, 2))]) for li in range(sp.NL)]
            tsg = [[sg for I in T for sg in _island_segs(sp, I, li)] for li in range(sp.NL)]
            if not any(len(q) for q in src) or not (any(len(q) for q in tgt) or any(tsg)):
                unreach = False
                continue
            if not _reachable(sp, src, tgt, tsg):
                VERB and log("    gridless %s: box %s islands %d: not joined in the exact free space" % (net, bx, len(isl_work)))
                continue
            unreach = False
            # the soft regions depend only on the space (box, layers, thermals) and soft: built once per space and
            # call (a many-island net reuses its cached space for every join)
            sk = id(sp)
            if sk in sf_cache and sf_cache[sk][0] is sp:
                sf = sf_cache[sk][1]
            else:
                sf = Soft(sp, soft)
                sf_cache[sk] = (sp, sf)
            work.searches += 1
            path = search(sp, sf, src, tgt, tsg, vcost, work)
            if path is None:
                VERB and log("    gridless %s: box %s: no path (%d expansions)" % (net, bx, LAST.get("nexp", -1)))
                if LAST.get("nexp", 0) >= MAXEXP:
                    break           # the search limit, not the box, stopped it: a bigger box only costs more
                continue
            end_l, end_p = path[-1]
            reached = None
            for t, I in enumerate(T):
                if _on_island(sp, I, end_l, end_p):
                    reached = t; break
            if reached is None:
                continue
            segs, vias = _copper(R, sp, sf, net, w, path)
            res = (segs, vias, reached)
            break
        if res is None:
            # "unreachable": no box's exact free space joins the islands (the raster's free space is a subset)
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


def _on_island(sp, I, li, p):
    tol = 1e-6
    for q in I.pads:
        if li in q["layers"] and (math.dist(p, (q["X"], q["Y"])) <= tol or q["poly"].buffer(-1e-5).covers(Point(p))):
            return True
    for v in I.vias:
        if math.dist(p, (v["x"], v["y"])) <= tol:
            return True
    for s in I.segs:
        if sp.L.index(s["layer"]) == li:
            a, b = tuple(s["a"]), tuple(s["b"])
            G = LineString([a, b]) if a != b else Point(a)
            if G.distance(Point(p)) <= 1e-6:
                return True
    return False


def _copper(R, sp, sf, net, w, path):
    """path [(layer, point)] -> (segments, vias): layer runs octilinearised, a via at every layer change."""
    L = sp.L
    segs, vias = [], []
    run = [path[0]]
    runs = []
    for lp in path[1:]:
        if lp[0] != run[-1][0]:
            runs.append(run)
            if lp[1] != run[-1][1]:
                raise ValueError("layer change away from a via node")
            vias.append(lp[1])
            run = [lp]
        else:
            run.append(lp)
    runs.append(run)
    for run in runs:
        li = run[0][0]
        pts = [p for _, p in run]
        if len(pts) < 2:
            continue
        pts = octilinearise(sp, sf, li, pts)
        pts = [(round(x, 6), round(y, 6)) for x, y in pts]
        for a, b in zip(pts, pts[1:]):
            if a != b:
                segs.append(dict(net=net, layer=L[li], w=w, a=list(a), b=list(b)))
    vv = [dict(net=net, x=round(x, 6), y=round(y, 6), d=R.VIA_D, drill=R.VIA_DRILL) for (x, y) in vias]
    return segs, vv


# ---------------------------------------------------------------------------------------------- reachability
def _components(sp):
    """union-find over (layer, free polygon) joined through via candidates."""
    offs = []
    n = 0
    comp_pts = []
    for li in range(sp.NL):
        offs.append(n)
        n += len(_polys(sp.F[li]))
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    if sp.NL > 1 and len(sp.vias):
        cs = [sp.comp_of(li, sp.vias) for li in range(sp.NL)]
        for k in range(len(sp.vias)):
            r0 = None
            for li in range(sp.NL):
                c = cs[li][k]
                if c < 0:
                    continue
                x = f(offs[li] + c)
                if r0 is None:
                    r0 = x
                else:
                    par[x] = r0
    return offs, f


def _reachable(sp, src, tgt, tsg):
    if not hasattr(sp, "_cc"):
        sp._cc = _components(sp)
    offs, f = sp._cc
    rs, rt = set(), set()
    for li in range(sp.NL):
        if len(src[li]):
            for c in sp.comp_of(li, src[li]):
                if c >= 0:
                    rs.add(f(offs[li] + c))
        tp = [tgt[li]] if len(tgt[li]) else []
        if tsg[li]:
            tp.append(np.array([[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] for a, b in tsg[li]], float))
        for q in tp:
            for c in sp.comp_of(li, q):
                if c >= 0:
                    rt.add(f(offs[li] + c))
    return bool(rs & rt)


def connectable(R, cur, net, w, box_hint, drop=()):
    """tangle.connectable on the gridless free space: are all of net's islands in one free component (via
    candidates join layers), with the copper of the nets in drop removed too?"""
    import exactroute as X
    own_s = [s for s in cur["segments"] if s["net"] == net]
    own_v = [v for v in cur["vias"] if v["net"] == net]
    isl = [I for I in X.islands(R, net, own_s, own_v) if I.pads]
    if len(isl) <= 1:
        return True
    drop = set(drop)
    others = dict(segments=[s for s in cur["segments"] if s["net"] != net and s["net"] not in drop],
                  vias=[v for v in cur["vias"] if v["net"] != net and v["net"] not in drop])
    g = R.g
    geoms = [p["poly"] for I in isl for p in I.pads] + [X._geom(s) for I in isl for s in I.segs]
    ib = X._bbox(geoms)
    bx = X._grow(X._union(box_hint, ib) if box_hint is not None else ib, 3.0)
    gb = g.outline.bounds
    bx = (max(bx[0], gb[0]), max(bx[1], gb[1]), min(bx[2], gb[2]), min(bx[3], gb[3]))
    sp = Space(R, others, net, w, bx)
    offs, f = _components(sp)
    roots = []
    for I in isl:
        rr = set()
        for li in range(sp.NL):
            q = _island_points(sp, I, li)
            if len(q):
                for c in sp.comp_of(li, q):
                    if c >= 0:
                        rr.add(f(offs[li] + c))
        roots.append(rr)
    par = list(range(len(isl)))

    def fi(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a in range(len(isl)):
        for b in range(a + 1, len(isl)):
            if roots[a] & roots[b]:
                par[fi(b)] = fi(a)
    return len({fi(a) for a in range(len(isl))}) == 1
