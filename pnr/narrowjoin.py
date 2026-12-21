"""narrowjoin.py - exact own-net pour joins through gaps narrower than the exact raster can see
(research 2026-11-22_test board B.md).

pourfix.try_group / replan / tangle search on exactroute's free-space raster: a cell centre is free when it keeps the
exact clearance PLUS a raster margin m = 0.72 h + EPS (h >= 0.02 mm: m >= 0.016 mm per side), so a segment between
two free centres is exactly legal.  A corridor whose exact slack is below 2 m is therefore closed to every search,
although an exactly legal track fits.  test board B s0 GND U6.54: the only way out of the QFN pad runs
north between C15.2 and L2.2, a 0.515 mm gap for a 0.1 mm track at 0.2 mm clearance (+0.002 pad arc margin): 0.011
mm of slack for the centreline.  The human board routes exactly there (x 148.292, 0.214 / 0.201 mm).

This fallback:
  1. searches on a RELAXED raster: exactroute.free_space for a track narrower by 2 (m + RELAX), so a cell centre is
     free when the exact track there would violate by at most RELAX (vias keep the full margin: their keep-outs do
     not depend on the track width);
  2. lays the path as copper (pourfix.path_to_copper, the real width) and SNAPS it: every straight run that is not
     exactly legal (pull.Obstacles, KiCad clearances) is slid perpendicular to itself by the smallest offset that
     makes it and its re-intersected neighbours legal (directions kept: octilinear stays octilinear); end runs move
     their end point with them (an end deep in a pad or the fill stays inside it);
  3. returns the copper only when every run is exactly legal; pourfix then checks it with geomcheck (local_check)
     and the fill model, as any other join.

Opt-in: setup "narrow_join": true (pourfix.run, after try_group found no route).  Deterministic (no randomness, sorted
loops); the A* work is charged to determ's virtual clock as in pourfix.
"""
import math
import numpy as np

import determ
import exactroute as xr
import pourfix as pf
import pull

RELAX = 0.012           # mm: how far a free cell centre may violate the exact clearance on the relaxed raster
H = 0.01                # mm: raster step of the relaxed search (coarser when the box is large)
MAX_CELLS = 250000      # cells per layer
BOXES = (1.0, 2.0, 4.0)  # mm: group box grown by these
SNAP_MAX = 0.04         # mm: largest perpendicular slide of a run
SNAP_STEP = 0.0005      # mm
END_SLIDE = 0.03        # mm: an end run may move its end point this far


def _isect(A, u, B, v):
    den = u[0] * v[1] - u[1] * v[0]
    if abs(den) < 1e-12:
        return None
    s = ((B[0] - A[0]) * v[1] - (B[1] - A[1]) * v[0]) / den
    return (A[0] + s * u[0], A[1] + s * u[1])


def _chains(segs):
    """segments of one layer (path order) -> point chains (consecutive segments share end points)."""
    out = []
    for s in segs:
        a, b = tuple(s["a"]), tuple(s["b"])
        if out and out[-1][0] == s["layer"] and math.dist(out[-1][1][-1], a) < 1e-6:
            out[-1][1].append(b)
        else:
            out.append((s["layer"], [a, b]))
    return out


def snap_chain(O, net, layer, w, pts, fixed_ends=(False, False)):
    """slide runs of pts sideways until every segment is exactly legal.  Returns the new points or None."""
    pts = [tuple(p) for p in pts]
    offs = sorted({round(k * SNAP_STEP, 6) for k in range(1, int(SNAP_MAX / SNAP_STEP) + 1)})
    offs = [o for x in offs for o in (x, -x)]
    for _ in range(4 * len(pts) + 4):
        bad = [k for k in range(len(pts) - 1) if not O.ok(net, layer, [pts[k], pts[k + 1]], w)]
        if not bad:
            return pts
        k = bad[0]
        A, B = pts[k], pts[k + 1]
        d = (B[0] - A[0], B[1] - A[1]); L = math.hypot(*d)
        if L < 1e-9:
            return None
        u = (d[0] / L, d[1] / L); nrm = (-u[1], u[0])
        first, last = k == 0, k == len(pts) - 2
        if (first and fixed_ends[0]) or (last and fixed_ends[1]):
            return None
        best = None
        for o in offs:
            if (first or last) and abs(o) > END_SLIDE:
                continue
            A2 = (A[0] + nrm[0] * o, A[1] + nrm[1] * o)
            B2 = (B[0] + nrm[0] * o, B[1] + nrm[1] * o)
            nA, nB = A2, B2
            if not first:
                P0 = pts[k - 1]
                u0 = (A[0] - P0[0], A[1] - P0[1])
                nA = _isect(P0, u0, A2, u)
                if nA is None or (nA[0] - P0[0]) * u0[0] + (nA[1] - P0[1]) * u0[1] <= 1e-9:
                    continue
            if not last:
                P3 = pts[k + 2]
                u2 = (P3[0] - B[0], P3[1] - B[1])
                nB = _isect(A2, u, P3, u2)
                if nB is None or (P3[0] - nB[0]) * u2[0] + (P3[1] - nB[1]) * u2[1] <= 1e-9:
                    continue
            nA, nB = pull.R5(nA), pull.R5(nB)
            cand = pts[:k] + [nA, nB] + pts[k + 2:]
            lo, hi = max(k - 1, 0), min(k + 3, len(cand))
            if O.ok(net, layer, cand[lo:hi], w):
                best = cand
                break
        if best is None:
            return None
        pts = best
    return None


def snap(R, route, net, w, segs, vias):
    """snap the path copper (segments in path order, vias) to exact legality; returns (segs, vias) or None."""
    O = pull.Obstacles(R, route)
    vset = [(v["x"], v["y"]) for v in vias]
    out = []
    for layer, pts in _chains(segs):
        # an end at a via stays put (the via site is exactly legal on the strict via raster)
        fe = (any(math.dist(pts[0], q) < 1e-6 for q in vset), any(math.dist(pts[-1], q) < 1e-6 for q in vset))
        p2 = snap_chain(O, net, layer, w, pts, fe)
        if p2 is None:
            return None
        p2 = pull.simplify(p2)
        out += [dict(net=net, layer=layer, w=w, a=list(a), b=list(b)) for a, b in zip(p2, p2[1:]) if a != b]
    return out, vias


def join(R, su, route, fr, net, G, main, work, log):
    """pourfix.try_group on a relaxed raster + exact snap.  Returns (new route, segs, vias, w) or None."""
    layers = list(R.g.layers)
    gs = pf.group_masks(fr, net, G)
    gm = pf.group_masks(fr, net, main)
    if not gs or not gm:
        return None
    gb = pf.group_bbox(fr, gs)
    if gb is None:
        return None
    ob = R.g.outline.bounds
    for w in pf.widths(R, su, net):
        for grow in BOXES:
            bx = xr._grow(gb, grow)
            bx = (max(bx[0], ob[0]), max(bx[1], ob[1]), min(bx[2], ob[2]), min(bx[3], ob[3]))
            area = (bx[2] - bx[0]) * (bx[3] - bx[1])
            h = math.ceil(max(H, math.sqrt(area / MAX_CELLS)) / 0.0025) * 0.0025
            m = 0.72 * h + xr.EPS
            wr = w - 2 * (m + RELAX)
            if wr <= 0.01:
                continue
            ras, free, vfree = xr.free_space(R, route, net, wr, bx, h)
            work.cells += free.size
            if determ.ON:
                determ.charge(xr.CELL_S * free.size)
            src = (pf.sample(fr, gs, ras, layers) | pf.pad_centres(R, ras, net, G, layers, fr, gs) |
                   pf.own_copper(R, route, net, fr, gs, ras)) & free
            tgt = (pf.sample(fr, gm, ras, layers) | pf.pad_centres(R, ras, net, main, layers, fr, gm) |
                   pf.own_copper(R, route, net, fr, gm, ras)) & free
            if not tgt.any():
                continue
            if not src.any():
                break
            if not xr.reachable(free, vfree, src, tgt):
                continue
            ii, jj = np.nonzero(tgt.any(axis=0))
            tb = np.array([ii.min(), ii.max(), jj.min(), jj.max()], np.int64)
            pen = np.zeros(free.shape, np.float32)
            states, nexp = xr._astar(free, vfree, src, tgt, tb, ras.h, xr.BEND45, xr.BEND90, xr.VIA_MM, xr.MAXEXP, pen)
            work.exp += nexp; work.searches += 1
            if determ.ON:
                determ.charge(xr.EXP_S * nexp)
            if len(states) == 0:
                continue
            cu = pf.path_to_copper(R, ras, net, w, states)
            if cu is None:
                break
            sn = snap(R, route, net, w, cu[0], cu[1])
            if sn is None:
                log("    narrow join %s %s: relaxed path found (w %.3f, h %.4f), no exact snap" % (
                    net, "/".join(G.pads[:3]), w, h))
                continue
            segs, vias = sn
            new = dict(segments=route["segments"] + segs, vias=route["vias"] + vias)
            box = xr._bbox([xr._geom(s) for s in segs] + [xr.Point(v["x"], v["y"]) for v in vias])
            viol = xr.local_check(R, new, {net}, box)
            if viol:
                log("    narrow join %s: %d exact violations (w %.3f), e.g. %s" % (net, len(viol), w, viol[:2]))
                continue
            return new, segs, vias, w
    return None
