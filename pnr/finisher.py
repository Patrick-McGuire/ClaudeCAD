"""finisher.py - windowed negotiation finisher with CUT sub-nets (generic port of v6's winneg2).

Every net with copper in a small window around a conflict is cut at the window boundary: its copper outside stays,
the outside fragments plus the net's pads inside become terminal groups, and only the inside is renegotiated
(PathFinder, all cut nets together, random order, rising present cost, local history).  A round is accepted when
the exact conflict count drops (plateau moves with probability P_EQ) and every touched net stays connected.

Conflicts are cached per net and only re-evaluated for nets whose copper bbox lies within reach of the window, so
the decision is exact but costs O(local) per round.
"""
import time, random, math
import numpy as np
import determ
from scipy import ndimage

P_EQ = 0.25


def snap(R, nets):
    return {n: (list(R.paths.get(n, [])), list(R.vias.get(n, []))) for n in nets}


def restore(R, s):
    for n, (p, v) in s.items():
        if n in R.foot:
            R.rip(n)
        R.paths[n], R.vias[n] = p, v
        if p or v:
            R.add_foot(n, R.footprint_cells(p, R.width[n], v, n))


def inbox(c, box):
    return box[0] <= c[1] <= box[1] and box[2] <= c[2] <= box[3]


def pad_cells(R, net):
    out = set()
    for L, I, J, _ in R.full_term.get(net, []):
        out.update(zip(L.tolist(), I.tolist(), J.tolist()))
    return out


def components(R, cells, vias):
    """connected components: 8-neighbour on a layer, a via joins all layers at (i, j); cells of one pad are one."""
    cells = set(cells); vset = set(vias); NL = R.NL
    comp = {}; k = 0
    for c in cells:
        if c in comp:
            continue
        stack = [c]; comp[c] = k
        while stack:
            l, i, j = stack.pop()
            nb = [(l, i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
            if (i, j) in vset:
                nb += [(m, i, j) for m in range(NL) if m != l]
            for q in nb:
                if q in cells and q not in comp:
                    comp[q] = k; stack.append(q)
        k += 1
    groups = {}
    for c, gi in comp.items():
        groups.setdefault(gi, []).append(c)
    return list(groups.values())


def connected(R, net):
    """the net's copper + pads form one island touching every pad (a plane stub: it has a via)."""
    if net in R.viaterm:
        return bool(R.vias.get(net))
    if net in getattr(R, "spokestub", {}):
        return bool(R.paths.get(net))
    ft = R.full_term.get(net, [])
    if len(ft) < 2:
        return True
    cells = set(map(tuple, R.paths.get(net, [])))
    padsets = [set(zip(L.tolist(), I.tolist(), J.tolist())) for L, I, J, _ in ft]
    allc = cells.union(*padsets)
    if FAST_CONNECTED:
        return _connected_fast(R, allc, padsets, R.vias.get(net, []))
    comps = components(R, allc, R.vias.get(net, []))
    cid = {}
    for k, g in enumerate(comps):
        for c in g:
            cid[c] = k
    # cells of one pad are electrically one: union pad-component ids, then require a single class
    par = list(range(len(comps)))
    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for ps in padsets:
        ids = {cid[c] for c in ps}
        ids = list(ids)
        for a in ids[1:]:
            par[f(a)] = f(ids[0])
    roots = {f(cid[next(iter(ps))]) for ps in padsets}
    return len(roots) == 1


FAST_CONNECTED = True
_S8 = np.ones((3, 3), bool)


def _connected_fast(R, allc, padsets, vias):
    """the answer of connected()'s component pass: per-layer 8-neighbour labels (scipy), joined across layers at
    the vias and across the cells of each pad (union-find over labels); every pad in one class.  The same graph
    as components(), so the same answer."""
    for ps in padsets:
        next(iter(ps))                  # (an empty pad set raises, as the original does)
    A = np.array(list(allc), np.int64)
    L, I, J = A[:, 0], A[:, 1], A[:, 2]
    i0, j0 = int(I.min()), int(J.min())
    H, W = int(I.max()) - i0 + 1, int(J.max()) - j0 + 1
    NL = R.NL
    grid = np.zeros((NL, H, W), bool)
    grid[L, I - i0, J - j0] = True
    lab = np.zeros((NL, H, W), np.int64)
    off = 0
    for l in range(NL):
        if grid[l].any():
            lb, n = ndimage.label(grid[l], structure=_S8)
            lab[l] = np.where(lb > 0, lb + off, 0)
            off += n
    par = list(range(off + 1))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a

    def union(ids):
        r0 = f(ids[0])
        for b_ in ids[1:]:
            rb = f(b_)
            if rb != r0:
                par[rb] = r0
    for (vi, vj) in set(vias):
        a_, b_ = vi - i0, vj - j0
        if 0 <= a_ < H and 0 <= b_ < W:
            ids = [int(x) for x in lab[:, a_, b_] if x > 0]
            if len(ids) > 1:
                union(ids)
    roots = set()
    for ps in padsets:
        P = np.array(list(ps), np.int64)
        ids = np.unique(lab[P[:, 0], P[:, 1] - i0, P[:, 2] - j0]).tolist()
        union(ids)
    for ps in padsets:
        c = next(iter(ps))
        roots.add(f(int(lab[c[0], c[1] - i0, c[2] - j0])))
    return len(roots) == 1


def cut(R, net, box):
    cells = R.paths.get(net, []); vias = R.vias.get(net, [])
    kept = [c for c in cells if not inbox(c, box)]
    kv = [v for v in vias if not (box[0] <= v[0] <= box[1] and box[2] <= v[1] <= box[3])]
    groups = components(R, set(kept) | pad_cells(R, net), kv)
    if net in getattr(R, "pgn", {}) and len(groups) > 1:
        # a pour-group connection net's terminal is a fill region (pnr/pgn.py), electrically one although its cells
        # can be scattered: pieces holding cells of the same terminal are one group
        tsets = [set(zip(L.tolist(), I.tolist(), J.tolist())) for L, I, J, _ in R.full_term.get(net, [])]
        par = list(range(len(groups)))

        def f(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        for ts in tsets:
            hit = [k for k, g in enumerate(groups) if any(c in ts for c in g)]
            for k in hit[1:]:
                par[f(k)] = f(hit[0])
        merged = {}
        for k, g in enumerate(groups):
            merged.setdefault(f(k), []).extend(g)
        groups = list(merged.values())
    return kept, kv, groups


FAST_PRUNE = True


def prune(R, net, cells, vias):
    """drop dangling stub cells (degree <= 1 on their layer, not a pad cell, not at a via)."""
    if net in getattr(R, "spokestub", {}):
        return list(cells), list(vias)          # a spoke stub is a dangling track by design
    pads = pad_cells(R, net)
    cs = list(dict.fromkeys(map(tuple, cells))); vs = set(vias)
    if FAST_PRUNE:
        # queue peeling instead of full passes: removing cells of degree <= 1 (unprotected) in any order ends in the
        # same set (the unique largest subset where every unprotected cell has degree >= 2), and the list order is
        # kept, so the result is the original one
        S = set(cs)
        prot = lambda c: c in pads or (c[1], c[2]) in vs
        nbs = lambda c: [(c[0], c[1] + di, c[2] + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)
                         if (di or dj) and (c[0], c[1] + di, c[2] + dj) in S]
        deg = {}; q = []
        for c in cs:
            if not prot(c):
                d = len(nbs(c)); deg[c] = d
                if d <= 1:
                    q.append(c)
        while q:
            c = q.pop()
            if c not in S:
                continue
            S.discard(c)
            for n_ in nbs(c):
                if n_ in deg:
                    deg[n_] -= 1
                    if deg[n_] <= 1:
                        q.append(n_)
        cs = [c for c in cs if c in S]
    changed = not FAST_PRUNE
    while changed:
        changed = False
        S = set(cs); keep = []
        for c in cs:
            l, i, j = c
            if c in pads or (i, j) in vs:
                keep.append(c); continue
            deg = sum(1 for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di or dj) and (l, i + di, j + dj) in S)
            if deg <= 1:
                changed = True; continue
            keep.append(c)
        cs = keep
    on = {(i, j) for _, i, j in cs}
    vv = [v for v in vias if v in on]
    if net in R.viaterm and not vv:
        return list(cells), list(vias)
    return cs, vv


def reconnect(R, net, kept, kv, groups, box, pf, margin, hard=False):
    b2 = (box[0] - 1, box[1] + 1, box[2] - 1, box[3] + 1)
    if net in getattr(R, "spokestub", {}):
        R._cur_vias = []
        L, I, J, _ = R.term[net][0]
        res = R._search(net, list(zip(L.tolist(), I.tolist(), J.tolist())), R.spoke_target(net), pf, 2.0, hard=hard)
        if res is None or res[1]:
            return [], [], False
        return res[0], [], True
    if net in R.viaterm and not kv:
        src = [c for g in groups for c in g]
        R._cur_vias = []
        res = R._search(net, src, None, pf, margin, box=b2, hard=hard)
        for mg in (2.0, 4.0):
            if res is not None:
                break
            res = R._search(net, src, None, pf, mg, hard=hard)
        if res is None:
            return list(kept), list(kv), False
        path, v = res
        return list(kept) + path, v, True
    if len(groups) <= 1:
        return list(kept), list(kv), True
    near = lambda g: [c for c in g if b2[0] <= c[1] <= b2[1] and b2[2] <= c[2] <= b2[3]]
    tree = list(near(groups[0])) or list(groups[0])
    rest = groups[1:]
    cells = list(kept); vias = list(kv)
    ok = True
    R._cur_vias = list(kv)
    while rest:
        A = np.array([[c[1], c[2]] for c in tree])
        def dmin(g):
            G = np.array([[c[1], c[2]] for c in (near(g) or g)])
            return np.min(np.abs(A[:, None, 0] - G[None, :, 0]) + np.abs(A[:, None, 1] - G[None, :, 1]))
        rest.sort(key=dmin)
        g = rest.pop(0)
        tg = near(g) or g
        tgt = (np.array([c[0] for c in tg]), np.array([c[1] for c in tg]), np.array([c[2] for c in tg]))
        res = R._search(net, tree, tgt, pf, margin, box=b2, hard=hard)
        if res is None:
            ok = False
            tree += tg
            continue
        path, v = res
        cells += path; vias += v
        R._cur_vias = list(vias)
        tree += path + tg
    return cells, vias, ok


class ConflictCache:
    """per-net conflict cells, recomputed only for nets near a changed window."""
    def __init__(self, R):
        self.R = R
        self.c = {}
        self.bb = {}
        for n in R.nets:
            self.update(n)

    def bbox(self, n):
        R = self.R
        pts = [(i, j) for _, i, j in R.paths.get(n, [])] + list(R.vias.get(n, []))
        if not pts:
            return None
        I = [p[0] for p in pts]; J = [p[1] for p in pts]
        return (min(I), max(I), min(J), max(J))

    def update(self, n):
        R = self.R
        self.bb[n] = self.bbox(n)
        cc = list(R.net_conflicts(n)) if n in R.foot else []
        miss = ((n in R.viaterm and not R.vias.get(n)) or (n not in R.viaterm and len(R.term.get(n, [])) >= 2 and not R.paths.get(n))) \
            and n not in getattr(R, "spokestub", {})        # spoke stubs are best effort (KiCad decides)
        self.c[n] = (cc, 10 if miss else 0)

    def near(self, box):
        R = self.R
        reach = int(math.ceil((R.VIA_D + R.CLR + 2 * max(R.WCLS)) / R.step)) + 2
        out = []
        for n, b in self.bb.items():
            if b is None:
                continue
            if b[0] <= box[1] + reach and b[1] >= box[0] - reach and b[2] <= box[3] + reach and b[3] >= box[2] - reach:
                out.append(n)
        return out

    def total(self):
        bad = {n for n, (cc, m) in self.c.items() if cc or m}
        return bad, sum(len(cc) + m for cc, m in self.c.values())


def window_round(R, box, rnd, iters):
    nets = set()
    for n, cells in R.paths.items():
        if n not in R.foot or n in getattr(R, "fixed", {}):
            continue
        if any(inbox(c, box) for c in cells) or any(box[0] <= i <= box[1] and box[2] <= j <= box[3] for i, j in R.vias.get(n, [])):
            nets.add(n)
    if not nets:
        return None
    b2 = (box[0] - 1, box[1] + 1, box[2] - 1, box[3] + 1)
    cuts = {}
    for n in list(nets):
        kept, kv, groups = cut(R, n, box)
        if len(groups) > 1 and any(not any(b2[0] <= c[1] <= b2[1] and b2[2] <= c[2] <= b2[3] for c in g) for g in groups):
            nets.discard(n)
            continue
        cuts[n] = (kept, kv, groups)
    if not nets:
        return None
    base = snap(R, nets)
    order = sorted(nets) if determ.ON else list(nets)     # set order is per-process (str hash) otherwise
    pf = rnd.choice((2.0, 8.0, 30.0))
    best = None
    for it in range(iters):
        rnd.shuffle(order)
        for n in order:
            if n in R.foot:
                R.rip(n)
        for n in order:
            kept, kv, groups = cuts[n]
            cells, vias, ok = reconnect(R, n, kept, kv, [list(g) for g in groups], box, pf, 1.0)
            cells, vias = prune(R, n, cells, vias)
            R.paths[n] = cells; R.vias[n] = vias
            if cells or vias:
                R.add_foot(n, R.footprint_cells(cells, R.width[n], vias, n))
        c = 0; hot = []
        for n in order:
            cc = R.net_conflicts(n) if n in R.foot else []
            c += len(cc) + (0 if connected(R, n) else 10); hot += cc
        if best is None or c < best[0]:
            best = (c, snap(R, nets))
        if c == 0:
            break
        for l, i, j in hot:
            if box[0] - 2 <= i <= box[1] + 2 and box[2] - 2 <= j <= box[3] + 2:
                if l >= 0:
                    R.hist[l, i, j] += 1.0
                else:
                    R.hist[:, i, j] += 1.0
        pf *= 1.6
    restore(R, best[1])
    return nets, base


def finish(R, minutes=30.0, seed=1, log=print, save=None, stall_s=None, on_stall=None):
    """windowed rip-up until no conflict or `minutes` of the budget clock.  stall_s (exact-first pipeline, flow.py
    setup "pipeline": "exact_first"): also stop once the best cell count has not improved for stall_s seconds of
    the budget clock (the virtual work clock in deterministic mode) - the hand-off to the exact stages.  on_stall(R,
    best_cells) -> bool, if given, decides at each stall whether to hand off (True) or go on for another stall_s
    (the search state - random stream, window growth - is kept)."""
    if stall_s is None and getattr(R, "big", False):
        # I134 big board (pnr/bigboard.py): stop when the best stops improving (flow's main call passes the
        # exact-first hand-off check as on_stall even with the hand-off off; it would veto this stop: test board R)
        stall_s, on_stall = R.big_stall_s, None
    rnd = random.Random(seed)
    t0 = time.time(); c0 = time.process_time(); ns0, nc0 = determ.n_search, determ.n_cells
    v0 = determ.now()           # the budget clock (virtual work clock in deterministic mode)
    for n in R.missing():
        R.rip(n)
        R.route_net(n, 30.0)
    C = ConflictCache(R)
    bad, cells = C.total()
    best_cells = cells
    log("finisher start: %d nets %d cells" % (len(bad), cells))
    k = 0
    stall = 0
    v_best = v0                 # budget clock at the last new best (stall hand-off)
    while cells and determ.now() - v0 < minutes * 60:
        if stall_s is not None and determ.now() - v_best > stall_s:
            if on_stall is None or on_stall(R, best_cells):
                log("finisher: no new best for %.0fs (stall hand-off at %d cells)" % (determ.now() - v_best,
                                                                                   best_cells))
                break
            v_best = determ.now()           # not yet: another stall_s
        k += 1
        if determ.ON:
            determ.charge(determ.ROUND_S)
        cc = [(n, l, i, j) for n in sorted(bad) for (l, i, j) in C.c[n][0]]
        for n in sorted(bad):
            if C.c[n][1]:                      # missing net: aim at one of its pads
                L, I, J, _ = R.term[n][0]
                cc.append((n, int(L[0]), int(I[0]), int(J[0])))
        if not cc:
            break
        n0, l, ci, cj = rnd.choice(cc)
        grow = min(1.0 + stall / 15.0, 4.0)      # escalate the window while no round improves
        r = max(3, int(rnd.uniform(0.6, 3.0) * grow / R.step))
        box = (ci - r, ci + r, cj - r, cj + r)
        hist0 = R.hist.copy()
        res = window_round(R, box, rnd, iters=rnd.choice((6, 10, 16)))
        if res is None:
            continue
        nets, base = res
        if not all(connected(R, n) for n in nets):
            restore(R, base); R.hist = hist0
            continue
        old = {n: C.c[n] for n in C.c}
        oldbb = dict(C.bb)
        touched = set(nets) | set(C.near(box))
        for n in touched:
            C.update(n)
        for n in nets:                           # a net that moved can affect nets near its new copper too
            b = C.bb.get(n)
            if b:
                for m in C.near(b):
                    if m not in touched:
                        C.update(m); touched.add(m)
        nb, nc = C.total()
        stall = 0 if nc < cells else stall + 1
        keep = nc < cells or (nc == cells and rnd.random() < P_EQ)
        if keep:
            if nc < cells:
                R.hist = np.maximum(hist0, R.hist * 0.7)
            bad, cells = nb, nc
            if cells < best_cells:
                best_cells = cells
                v_best = determ.now()
                if save:
                    save(R, cells)
            tag = "keep"
        else:
            restore(R, base); R.hist = hist0
            for n in touched:
                C.c[n] = old.get(n, ([], 0)); C.bb[n] = oldbb.get(n)
            tag = "undo"
        if k % 20 == 0 or tag == "keep":
            log("round %4d box %.1fmm %2d nets -> %d %s | now %d (best %d) %.0fs" % (
                k, (2 * r + 1) * R.step, len(nets), nc, tag, cells, best_cells, time.time() - t0))
            if determ.ON:
                log("   work: %d searches, %.4g cells, virtual %.1fs, cpu %.1fs" % (
                    determ.n_search - ns0, determ.n_cells - nc0, determ.now() - v0, time.process_time() - c0))
    bad, cells = R.conflicts()
    if determ.ON:
        log("finisher end: %d rounds, %d searches, %.3g cells, virtual %.0fs (budget %.0fs), cpu %.0fs, wall %.0fs" % (
            k, determ.n_search - ns0, determ.n_cells - nc0, determ.now() - v0, minutes * 60, time.process_time() - c0,
            time.time() - t0))
    if cells and getattr(R, "big", False) and R.su.get("big_hard_fix", True):
        # I138 big board (pnr/qfix.py): sequential hard rip-up and reroute of what the negotiated windows left
        # (test board R LQFP-100 fan-out: 174 -> 46 cells where the finisher had stalled)
        import qfix
        k_hf = R.__dict__.get("_hf_calls", 0)
        R._hf_calls = k_hf + 1
        # the first call (main finisher) gets the full budget, later ones (PGN rounds, spoke rounds) half of it
        qfix.hard_fix(R, log=log, budget_s=float(R.su.get("big_hard_fix_s", 2000.0)) / (1 if k_hf == 0 else 2))
        bad, cells = R.conflicts()
        if save and cells < best_cells:
            save(R, cells)
    return bad, cells
