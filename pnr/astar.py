"""astar.py - compiled (numba) direction-aware A* for the grid router.

State = (layer, heading, i, j); heading 0..7 = k * 45 degrees (MOVES), 8 = fresh (start, or just after a via).
  * a straight step costs only its length times the mean cell cost; a 45-degree bend adds bend45, 90 adds bend90;
    turns sharper than 90 degrees do not exist, so routes have no hooks, U-turns or acute corners
  * a via (any heading in, fresh out) costs vcost[i, j] at sites with via_ok
  * a source may restrict its first move (bit mask of allowed headings): branches leaving an existing track at
    < 90 degrees to it (acid traps) are not generated
  * targets are (layer, heading, i, j) states (tmask), so a pad can demand an arrival heading (axis entries)
Heuristic: octile distance (min cell cost 1) to the targets' bounding box: admissible, so the result is optimal.
With bend45 = bend90 = 0 this is a plain 8-neighbour A* (negotiation speed mode).
"""
import math
import numpy as np
from numba import njit

MOVES = np.array([(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)], np.int64)   # (di, dj)
FRESH = 8
SQ2 = math.sqrt(2.0)


@njit(cache=True)
def _push(hk, hv, n, key, val):
    i = n
    hk[i] = key; hv[i] = val
    while i > 0:
        p = (i - 1) >> 1
        if hk[p] <= hk[i]:
            break
        hk[p], hk[i] = hk[i], hk[p]
        hv[p], hv[i] = hv[i], hv[p]
        i = p
    return n + 1


@njit(cache=True)
def _pop(hk, hv, n):
    key = hk[0]; val = hv[0]
    n -= 1
    hk[0] = hk[n]; hv[0] = hv[n]
    i = 0
    while True:
        l = 2 * i + 1
        if l >= n:
            break
        r = l + 1
        c = l if (r >= n or hk[l] <= hk[r]) else r
        if hk[i] <= hk[c]:
            break
        hk[c], hk[i] = hk[i], hk[c]
        hv[c], hv[i] = hv[i], hv[c]
        i = c
    return key, val, n


@njit(cache=True)
def _run(cost, blocked, via_ok, vcost, dpen, dscale, src_l, src_i, src_j, src_d, src_mask, tmask, tb, bend45, bend90, maxexp,
         g, pred, closed, touched):
    """g / pred / closed are persistent buffers (>= N states, g = inf, pred = -1, closed = False on entry); every
    state written is recorded in touched and reset before returning, so a search costs O(states visited)."""
    NL, H, W = cost.shape
    D = 9
    nt = 0
    cap = 1 << 16
    hk = np.empty(cap, np.float64); hv = np.empty(cap, np.int64); n = 0
    ti0, ti1, tj0, tj1 = tb[0], tb[1], tb[2], tb[3]
    for s in range(len(src_l)):
        st = ((src_l[s] * D + src_d[s]) * H + src_i[s]) * W + src_j[s]
        if g[st] > 0.0:
            if g[st] == np.inf:
                if nt >= len(touched):
                    t2 = np.empty(2 * len(touched), np.int64); t2[:nt] = touched[:nt]; touched = t2
                touched[nt] = st; nt += 1
            g[st] = 0.0
            pred[st] = -2 - s
            di = max(ti0 - src_i[s], 0, src_i[s] - ti1); dj = max(tj0 - src_j[s], 0, src_j[s] - tj1)
            h = max(di, dj) + (SQ2 - 1.0) * min(di, dj)
            if n >= cap:
                cap *= 2
                hk2 = np.empty(cap, np.float64); hv2 = np.empty(cap, np.int64)
                hk2[:n] = hk[:n]; hv2[:n] = hv[:n]; hk = hk2; hv = hv2
            n = _push(hk, hv, n, h, st)
    best = -1
    exp = 0
    while n > 0:
        f, st, n = _pop(hk, hv, n)
        if closed[st]:
            continue
        closed[st] = True
        exp += 1
        if exp > maxexp:
            break
        j = st % W; r = st // W; i = r % H; r //= H; d = r % D; l = r // D
        if tmask[l, d, i, j]:
            best = st
            break
        gs = g[st]
        c0 = cost[l, i, j]
        smask = -1
        if pred[st] <= -2:
            smask = src_mask[-2 - pred[st]]
        for m in range(8):
            if smask >= 0 and not (smask >> m) & 1:
                continue
            tp = 0.0
            if d != FRESH:
                t = abs(d - m)
                if t > 4:
                    t = 8 - t
                if t == 1:
                    tp = bend45
                elif t == 2:
                    tp = bend90
                elif t > 2:
                    continue
            ni = i + MOVES[m, 0]; nj = j + MOVES[m, 1]
            if ni < 0 or ni >= H or nj < 0 or nj >= W or blocked[l, ni, nj]:
                continue
            L = SQ2 if (m & 1) else 1.0
            ng = gs + L * 0.5 * (c0 + cost[l, ni, nj]) + tp + dpen[l, m] * dscale[ni, nj] + (0.3 if (m & 1) else 0.0)
            ns = ((l * D + m) * H + ni) * W + nj
            if ng < g[ns] - 1e-9:
                if g[ns] == np.inf:
                    if nt >= len(touched):
                        t2 = np.empty(2 * len(touched), np.int64); t2[:nt] = touched[:nt]; touched = t2
                    touched[nt] = ns; nt += 1
                g[ns] = ng; pred[ns] = st
                di = max(ti0 - ni, 0, ni - ti1); dj = max(tj0 - nj, 0, nj - tj1)
                h = max(di, dj) + (SQ2 - 1.0) * min(di, dj)
                if n >= cap:
                    cap *= 2
                    hk2 = np.empty(cap, np.float64); hv2 = np.empty(cap, np.int64)
                    hk2[:n] = hk[:n]; hv2[:n] = hv[:n]; hk = hk2; hv = hv2
                n = _push(hk, hv, n, ng + h, ns)
        if via_ok[i, j]:
            vc = vcost[i, j]
            for lb in range(NL):
                if lb == l or blocked[lb, i, j]:
                    continue
                ns = ((lb * D + FRESH) * H + i) * W + j
                ng = gs + vc
                if ng < g[ns] - 1e-9:
                    if g[ns] == np.inf:
                        if nt >= len(touched):
                            t2 = np.empty(2 * len(touched), np.int64); t2[:nt] = touched[:nt]; touched = t2
                        touched[nt] = ns; nt += 1
                    g[ns] = ng; pred[ns] = st
                    di = max(ti0 - i, 0, i - ti1); dj = max(tj0 - j, 0, j - tj1)
                    h = max(di, dj) + (SQ2 - 1.0) * min(di, dj)
                    if n >= cap:
                        cap *= 2
                        hk2 = np.empty(cap, np.float64); hv2 = np.empty(cap, np.int64)
                        hk2[:n] = hk[:n]; hv2[:n] = hv[:n]; hk = hk2; hv = hv2
                    n = _push(hk, hv, n, ng + h, ns)
    if best < 0:
        for t in range(nt):
            s_ = touched[t]; g[s_] = np.inf; pred[s_] = -1; closed[s_] = False
        return np.empty(0, np.int64), -1, np.inf, touched
    # path of states back to the source
    k = 0; cur = best
    while cur >= 0:
        k += 1; cur = pred[cur]
    out = np.empty(k, np.int64)
    cur = best; q = k - 1
    src = -1
    while cur >= 0:
        out[q] = cur; q -= 1
        nxt = pred[cur]
        if nxt <= -2:
            src = -2 - nxt
        cur = nxt
    gb = g[best]
    for t in range(nt):
        s_ = touched[t]; g[s_] = np.inf; pred[s_] = -1; closed[s_] = False
    return out, src, gb, touched


def _branch_table():
    t = np.zeros(256, np.int64)
    for arms in range(256):
        mask = 0
        for m in range(8):
            ok = True
            for a_ in range(8):
                if (arms >> a_) & 1:
                    d = abs(m - (a_ + 4) % 8)
                    if min(d, 8 - d) < 2:
                        ok = False
            if ok:
                mask |= 1 << m
        t[arms] = mask
    return t


BRANCH = _branch_table()       # arm bit mask (arm k: the run arrives heading k) -> allowed branch moves
_BUF = {}


def _buffers(N):
    b = _BUF.get("b")
    if b is None or len(b[0]) < N:
        n2 = max(N, int(1.5 * (len(b[0]) if b else 0)))
        b = (np.full(n2, np.inf, np.float64), np.full(n2, -1, np.int64), np.zeros(n2, np.bool_), np.empty(1 << 16, np.int64))
        _BUF["b"] = b
    return b


def search(cost, blocked, via_ok, vcost, dpen, sources, tmask, bend45=2.0, bend90=6.0, maxexp=50_000_000, dscale=None):
    """sources: list of (l, i, j, heading, move_mask) in window coordinates; tmask (NL, 9, H, W) bool.
    dpen (NL, 8): extra cost of a move with heading m on layer l (preferred-direction cost), scaled per cell by
    dscale (H, W) at the cell entered (None = 1 everywhere; dpen 0 = no effect, bit-for-bit).
    Returns (path [(l, i, j)], source index, cost) or None."""
    if not sources:
        return None
    S = np.array([s[:4] for s in sources], np.int64)
    M = np.array([s[4] for s in sources], np.int64)
    ti, tj = np.nonzero(tmask.any(axis=(0, 1)))
    if len(ti) == 0:
        return None
    tb = np.array([ti.min(), ti.max(), tj.min(), tj.max()], np.int64)
    NL, H, W = cost.shape
    if dscale is None:
        dscale = np.ones((H, W), np.float64)
    g, pred, closed, touched = _buffers(NL * 9 * H * W)
    states, src, gc, touched = _run(cost.astype(np.float64), blocked, via_ok, vcost.astype(np.float64), dpen.astype(np.float64), np.ascontiguousarray(dscale, np.float64),
                                    S[:, 0], S[:, 1], S[:, 2], S[:, 3], M, tmask, tb, float(bend45), float(bend90),
                                    int(maxexp), g, pred, closed, touched)
    _BUF["b"] = (g, pred, closed, touched)
    if src < 0:
        return None
    path = []
    for st in states.tolist():
        j = st % W; r = st // W; i = r % H; r //= H; l = r // 9
        c = (l, i, j)
        if not path or path[-1] != c:
            path.append(c)
    return path, src, gc
