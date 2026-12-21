"""elastic.py - ideas100 I022: elastic-band legaliser (A15).

Standalone research code: nothing in the flow imports it.

Input: a legalgeom.Model.  Every movable track becomes a bead chain (beads every `bead` mm; the model's pins and
junctions are kept, vias never move).  Position-based dynamics, numba:

  tension     each free bead moves towards the mean of its chain neighbours (alpha, decaying to 0 over the first 70 %
              of the iterations): bands pull taut within their homotopy
  repulsion   every pair (bead segment - obstacle capsule, bead segment - other-net bead segment) closer than
              D + margin is projected apart along the closest-point normal (Jacobi average, weights by the closest-point
              parameter); the last 30 % of the iterations are pure projection
  collision   each bead moves at most `cap` mm per iteration and the pair lists are rebuilt every `every` iterations
              with a reach that covers the motion in between, so no two centrelines can pass through each other: the
              homotopy is preserved; a pair whose centrelines already cross has no side and is left alone

Output: the chains simplified (Douglas-Peucker, `simplify` mm) between pins / junctions.  Keep-best on
(violating pairs, total deficit) at every rebuild.  `legalise(M, ...)` returns (copper, info).
"""
import math
import time

import numba
import numpy as np
from shapely.geometry import LineString

import legalgeom as LG


@numba.njit(cache=True)
def _relax(V, free, E, nptr, nidx, OP, OQ, PE, PO, PD, ME1, ME2, MD, iters, it0, itot, alpha0, cap, omega, margin,
           bx0, by0, bx1, by1, RV, RN, RH):
    nv = V.shape[0]
    acc = np.zeros((nv, 2)); cnt = np.zeros(nv)
    for it in range(it0, it0 + iters):
        frac = it / (0.7 * itot)
        alpha = alpha0 * max(0.0, 1.0 - frac)
        acc[:, :] = 0.0; cnt[:] = 0.0
        for k in range(PE.shape[0]):
            e = PE[k]; o = PO[k]
            a = E[e, 0]; b = E[e, 1]
            d, s, t = LG.segseg(V[a, 0], V[a, 1], V[b, 0], V[b, 1], OP[o, 0], OP[o, 1], OQ[o, 0], OQ[o, 1])
            D = PD[k] + margin
            if d >= D or d < 1e-9:
                continue
            pex = V[a, 0] + (V[b, 0] - V[a, 0]) * s; pey = V[a, 1] + (V[b, 1] - V[a, 1]) * s
            pox = OP[o, 0] + (OQ[o, 0] - OP[o, 0]) * t; poy = OP[o, 1] + (OQ[o, 1] - OP[o, 1]) * t
            nx = (pex - pox) / d; ny = (pey - poy) / d
            wa = (1.0 - s) if free[a] else 0.0
            wb = s if free[b] else 0.0
            den = wa * wa + wb * wb
            if den < 1e-12:
                continue
            c = (D - d) / den
            acc[a, 0] += nx * c * wa; acc[a, 1] += ny * c * wa; cnt[a] += 1.0
            acc[b, 0] += nx * c * wb; acc[b, 1] += ny * c * wb; cnt[b] += 1.0
        for k in range(ME1.shape[0]):
            e = ME1[k]; f = ME2[k]
            a = E[e, 0]; b = E[e, 1]; c0 = E[f, 0]; c1 = E[f, 1]
            d, s, t = LG.segseg(V[a, 0], V[a, 1], V[b, 0], V[b, 1], V[c0, 0], V[c0, 1], V[c1, 0], V[c1, 1])
            D = MD[k] + margin
            if d >= D or d < 1e-9:
                continue
            pex = V[a, 0] + (V[b, 0] - V[a, 0]) * s; pey = V[a, 1] + (V[b, 1] - V[a, 1]) * s
            pfx = V[c0, 0] + (V[c1, 0] - V[c0, 0]) * t; pfy = V[c0, 1] + (V[c1, 1] - V[c0, 1]) * t
            nx = (pex - pfx) / d; ny = (pey - pfy) / d
            wa = (1.0 - s) if free[a] else 0.0
            wb = s if free[b] else 0.0
            wc = (1.0 - t) if free[c0] else 0.0
            wd = t if free[c1] else 0.0
            den = wa * wa + wb * wb + wc * wc + wd * wd
            if den < 1e-12:
                continue
            c = (D - d) / den
            acc[a, 0] += nx * c * wa; acc[a, 1] += ny * c * wa; cnt[a] += 1.0
            acc[b, 0] += nx * c * wb; acc[b, 1] += ny * c * wb; cnt[b] += 1.0
            acc[c0, 0] -= nx * c * wc; acc[c0, 1] -= ny * c * wc; cnt[c0] += 1.0
            acc[c1, 0] -= nx * c * wd; acc[c1, 1] -= ny * c * wd; cnt[c1] += 1.0
        for v in range(nv):
            if not free[v]:
                continue
            dx = 0.0; dy = 0.0
            if cnt[v] > 0:
                dx = omega * acc[v, 0] / cnt[v]; dy = omega * acc[v, 1] / cnt[v]
            deg = nptr[v + 1] - nptr[v]
            if alpha > 0.0 and deg >= 2:
                mx = 0.0; my = 0.0
                for j in range(nptr[v], nptr[v + 1]):
                    mx += V[nidx[j], 0]; my += V[nidx[j], 1]
                dx += alpha * (mx / deg - V[v, 0]); dy += alpha * (my / deg - V[v, 1])
            L = math.sqrt(dx * dx + dy * dy)
            if L > cap:
                dx *= cap / L; dy *= cap / L
            V[v, 0] = min(bx1, max(bx0, V[v, 0] + dx))
            V[v, 1] = min(by1, max(by0, V[v, 1] + dy))
        # pad-slide regions (half-planes; a few cyclic projections)
        for rep in range(3):
            for j in range(RV.shape[0]):
                v = RV[j]
                o = RN[j, 0] * V[v, 0] + RN[j, 1] * V[v, 1] - RH[j]
                if o > 0.0:
                    V[v, 0] -= o * RN[j, 0]; V[v, 1] -= o * RN[j, 1]
    return V


def densify(M, bead):
    """split every model edge into pieces of at most `bead` mm (new free beads)."""
    e = 0
    while e < len(M.E):
        a, b = M.E[e]
        L = float(np.hypot(*(M.V[b] - M.V[a])))
        if L > bead * 1.0001:
            k = int(math.ceil(L / bead))
            p = M.V[a] + (M.V[b] - M.V[a]) / k
            v = M.add_vertex(p, M.enet[e], M.elay[e], True)
            M.split_edge(e, v)
            continue                    # e is now (a, v); the rest (v, b) is appended and handled later
        e += 1


def _adj(M):
    nv = len(M.V)
    nb = [[] for _ in range(nv)]
    for a, b in M.E:
        if a != b:                      # via pseudo-edges are not chain links
            nb[a].append(b); nb[b].append(a)
    ptr = np.zeros(nv + 1, dtype=np.int64)
    for v in range(nv):
        ptr[v + 1] = ptr[v] + len(nb[v])
    idx = np.array([u for l in nb for u in l], dtype=np.int64)
    return ptr, idx, nb


def simplified_copper(M, tol):
    """chains between pins / junctions / ends, Douglas-Peucker at tol (endpoints kept)."""
    ptr, idx, nb = _adj(M)
    nv = len(M.V)
    brk = [(not M.free[v]) or len(nb[v]) != 2 or M.vlay[v] == "*" for v in range(nv)]
    seen = set()
    out = []

    def emit(chain, e_like):
        pts = [tuple(M.V[v]) for v in chain]
        if tol > 0 and len(pts) > 2:
            pts = list(LineString(pts).simplify(tol, preserve_topology=False).coords)
        net, lay, w = M.enet[e_like], M.elay[e_like], float(M.ew[e_like])
        for p, q in zip(pts, pts[1:]):
            if math.dist(p, q) > 1e-7:
                out.append(dict(net=net, layer=lay, w=w, a=[round(p[0], 6), round(p[1], 6)],
                                b=[round(q[0], 6), round(q[1], 6)]))
    eid = {}
    for e, (a, b) in enumerate(M.E):
        if a != b:
            eid[(a, b)] = e; eid[(b, a)] = e
    for s in range(nv):
        if not brk[s]:
            continue
        for u in nb[s]:
            if (s, u) in seen:
                continue
            chain = [s, u]
            seen.add((s, u)); seen.add((u, s))
            prev, cur = s, u
            while not brk[cur]:
                nx = nb[cur][0] if nb[cur][0] != prev else nb[cur][1]
                seen.add((cur, nx)); seen.add((nx, cur))
                chain.append(nx)
                prev, cur = cur, nx
            emit(chain, eid[(s, u)])
    # loops without a break vertex
    for e, (a, b) in enumerate(M.E):
        if a != b and (a, b) not in seen:
            seen.add((a, b)); seen.add((b, a))
            emit([a, b], e)
    return dict(segments=out, vias=M.vias_out())


def legalise(M, bead=0.05, iters=4000, every=20, alpha0=0.02, cap=0.004, omega=0.8, margin=None, simplify=0.0005,
             budget_s=60.0, log=None, score=None, score_every=10):
    """score: optional callable(copper) -> comparable key for keep-best, evaluated every score_every pair rebuilds
    (default: the bead model's (pairs, deficit) at every rebuild)."""
    t0 = time.time()
    margin = 2 * M.margin + simplify if margin is None else margin
    reach = every * cap * 2 + 0.05
    pr0 = M.pairs(reach=reach)
    ev0 = M.evaluate(pr0)
    densify(M, bead)
    ptr, idx, _ = _adj(M)
    RV, RN, RH = M.region_arrays()
    best = None
    if score:
        best = score(simplified_copper(M, simplify)), M.V.copy(), ev0
    nreb = 0
    x0, y0, x1, y1 = M.box
    it = 0
    status = "ok"
    while it < iters:
        if time.time() - t0 > budget_s:
            status = "budget"; break
        pr = M.pairs(reach=reach)
        ev = M.evaluate(pr)
        if score:
            if nreb % score_every == 0 or ev[0] == 0:
                k = score(simplified_copper(M, simplify))
                if k < best[0]:
                    best = k, M.V.copy(), ev
        elif best is None or (ev[0], ev[1]) < best[0]:
            best = (ev[0], ev[1]), M.V.copy(), ev
        nreb += 1
        if ev[0] == 0 and it == 0:
            break                       # legal input: nothing to do
        if ev[0] == 0 and it >= 0.7 * iters:
            break
        PE, PO, PD, ME1, ME2, MD = pr
        _relax(M.V, M.free, M.E, ptr, idx, M.OP, M.OQ, PE, PO, PD, ME1, ME2, MD, every, it, iters, alpha0, cap,
               omega, margin, x0, y0, x1, y1, RV, RN, RH)
        it += every
        if log and (it // every) % 10 == 0:
            log("elastic it %d: viol pairs %d deficit %.4f cross %d worst %.4f" % (it, ev[0], ev[1], ev[2], ev[3]))
    pr = M.pairs(reach=reach)
    ev = M.evaluate(pr)
    k = score(simplified_copper(M, simplify)) if score else (ev[0], ev[1])
    if k < best[0]:
        best = k, M.V.copy(), ev
    M.V = best[1]
    cu = simplified_copper(M, simplify)
    info = dict(model_before=list(ev0[:3]), model_after=list(best[2][:3]), score=best[0] if score else None, iters=it, beads=len(M.V), status=status,
                time_s=round(time.time() - t0, 2))
    return cu, info
