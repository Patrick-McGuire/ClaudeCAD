"""qfix.py - I138 lattice rip-up and reroute with HARD blocking (sequential, not negotiated).

The windowed finisher and the negotiation share cells at a congestion cost; on test board R's LQFP-100 fan-out both stall
at ~170-210 conflict cells although many of the conflicts are simple X crossings with free room nearby: every
negotiated reroute of one net sees the others' copper only as a cost and lands on another shared cell.  This stage
does the classic sequential repair instead:
  * victim: a conflicting net (most conflict cells first); it is rerouted with every foreign cell blocked
    (Router.route_net hard=True; a path found that way crosses nobody), first only its part inside the box of its
    conflict cells + WIN_MM (finisher.cut / reconnect(hard=True)), then as a whole net;
  * if that fails: the victim plus 1, 2 or 3 of the nets whose copper is nearest its conflict cells are ripped and
    rerouted hard one after another (victim first, then the blockers; then the blockers first); LEVELS widen the
    moves only when a whole round over all victims found no fix;
  * a move is kept only when every moved net is connected and clean and the conflict cells of the victim's
    neighbourhood drop (exact router check, net_conflicts); otherwise the copper is restored;
  * a state already searched in full without a fix is skipped when the stage is called again on it.
Deterministic (sorted orders, no randomness)."""
import itertools
import time
import numpy as np
import determ
import finisher


def _bbox(R, n):
    P = R.paths.get(n, [])
    V = R.vias.get(n, [])
    if not P and not V:
        return None
    I = [c[1] for c in P] + [v[0] for v in V]
    J = [c[2] for c in P] + [v[1] for v in V]
    return min(I), max(I), min(J), max(J)


class _Box:
    """per-net copper bounding boxes (kept up to date for the moved nets)"""

    def __init__(self, R):
        self.R = R
        self.bb = {n: _bbox(R, n) for n in R.paths if n in R.foot and n not in R.fixed}

    def update(self, nets):
        for n in nets:
            self.bb[n] = _bbox(self.R, n) if n in self.R.foot else None

    def near(self, box, pad=0):
        i0, i1, j0, j1 = box[0] - pad, box[1] + pad, box[2] - pad, box[3] + pad
        return sorted(n for n, b in self.bb.items() if b is not None and b[0] <= i1 and b[1] >= i0 and b[2] <= j1 and
                      b[3] >= j0)


def _local(R, nets):
    s = 0
    for n in nets:
        if n in R.foot and n not in R.fixed:
            s += len(R.net_conflicts(n))
        if not finisher.connected(R, n):
            s += 10
    return s


def _blockers(R, B, victim, cells, r):
    """nets with copper within r cells of the victim's conflict cells, most such cells first"""
    if not cells:
        return []
    I = np.array([c[1] for c in cells]); J = np.array([c[2] for c in cells])
    box = (int(I.min()) - r, int(I.max()) + r, int(J.min()) - r, int(J.max()) + r)
    out = []
    for n in B.near(box):
        if n == victim or n in R.fixed:
            continue
        pts = [(c[1], c[2]) for c in R.paths.get(n, [])] + list(R.vias.get(n, []))
        if not pts:
            continue
        P = np.array(pts)
        d = np.abs(P[:, 0, None] - I[None]).clip(0)
        d = np.maximum(d, np.abs(P[:, 1, None] - J[None]))
        k = int((d.min(axis=1) <= r).sum())
        if k:
            out.append((-k, n))
    return [n for _, n in sorted(out)]


def _try(R, B, order, ref, before, box=None):
    """rip `order`, reroute each hard in that order (box: only the part inside the box, the rest of the net kept,
    as the finisher's windows do); keep when every moved net is clean and connected and the conflict count of the
    reference nets drops"""
    cuts = {}
    if box is not None:
        b2 = (box[0] - 1, box[1] + 1, box[2] - 1, box[3] + 1)
        for n in order:
            kept, kv, groups = finisher.cut(R, n, box)
            if len(groups) > 1 and any(not any(b2[0] <= c[1] <= b2[1] and b2[2] <= c[2] <= b2[3] for c in g)
                                       for g in groups):
                FAIL["cut"] += 1
                return False, 0          # a piece of the net does not reach the window: not a local move
            cuts[n] = (kept, kv, groups)
    base = finisher.snap(R, order)
    for n in order:
        if n in R.foot:
            R.rip(n)
        R.paths[n], R.vias[n] = [], []
    ok = True
    for n in order:
        if box is None:
            if not R.route_net(n, 50.0, hard=True):
                ok = False; FAIL["route"] += 1
                break
        else:
            kept, kv, groups = cuts[n]
            cells, vias, good = finisher.reconnect(R, n, kept, kv, [list(g) for g in groups], box, 50.0, 1.0,
                                                   hard=True)
            cells, vias = finisher.prune(R, n, cells, vias)
            R.paths[n] = cells; R.vias[n] = vias
            if cells or vias:
                R.add_foot(n, R.footprint_cells(cells, R.width[n], vias, n))
            if not good:
                ok = False; FAIL["route"] += 1
                break
    if ok and all(finisher.connected(R, n) and len(R.net_conflicts(n)) == 0 for n in order):
        B.update(order)
        after = _local(R, sorted(set(ref) | set(order)))
        if after < before:
            return True, before - after
        FAIL["worse"] += 1
    elif ok:
        FAIL["dirty"] += 1
    finisher.restore(R, base)
    B.update(order)
    return False, 0


FAIL = {"cut": 0, "route": 0, "dirty": 0, "worse": 0}     # why moves were rejected (log)
WIN_MM = 2.0     # window moves: the box of the victim's conflict cells + this margin
LEVELS = ((1.0, 6, 0, 0), (1.0, 8, 5, 0), (2.0, 12, 8, 5))
# (blocker reach mm, blockers, pairs from the first k, triples from the first k): cheap moves on every victim first


def hard_fix(R, log=print, budget_s=1800.0, rounds=8, box=None, levels=LEVELS):
    """sequential hard rip-up and reroute of the conflicting nets (optionally only those with conflict cells inside
    box = (i0, i1, j0, j1)).  Returns (cells before, cells after)."""
    v0 = determ.now(); t0 = time.time()
    bad, c0 = R.conflicts()
    # a state this stage already searched in full without a fix (a later finisher left it unchanged): skip
    key = (c0, tuple(sorted((n, len(R.paths.get(n, [])), len(R.vias.get(n, [])), tuple(R.paths.get(n, [])[:1]))
                            for n in bad)))
    dead = R.__dict__.setdefault("_hf_dead", set())
    if key in dead:
        log("hard fix: %d cells, state already searched without a fix: skipped" % c0)
        return c0, c0
    B = _Box(R)
    for k in FAIL:
        FAIL[k] = 0
    fixes = 0; tries = 0
    lev = 0
    seen = set()            # (level, victim, local copper signature) already tried without a fix: skipped
    for rnd in range(rounds):
        reach_mm, max_block, kp, kt = levels[lev]
        r = max(2, int(round(reach_mm / R.step)))
        rw = int(round(WIN_MM / R.step))
        bad, cells = R.conflicts()
        if not cells:
            break
        vict = []
        for n in sorted(bad):
            if n in R.fixed or n not in R.nets:
                continue
            cc = R.net_conflicts(n)
            if box is not None and not any(box[0] <= c[1] <= box[1] and box[2] <= c[2] <= box[3] for c in cc):
                continue
            vict.append((-len(cc), n, cc))
        vict.sort(key=lambda t: (t[0], t[1]))
        nfix = 0
        for _, v, _cc in vict:
            if determ.now() - v0 > budget_s:
                break
            cc = R.net_conflicts(v)
            if not cc:
                continue
            blk = _blockers(R, B, v, cc, r)[:max_block]
            ref = sorted(set([v] + blk))
            sig = (lev, v, tuple((n, len(R.paths.get(n, [])), len(R.vias.get(n, [])), B.bb.get(n)) for n in ref))
            if sig in seen:
                continue
            before = _local(R, ref)
            done = False
            cands = [[v]] + [[v, b] for b in blk] + [[b, v] for b in blk]
            pairs = [list(p) for p in itertools.combinations(blk[:kp], 2)]
            pairs += [list(p) for p in itertools.combinations(blk[:kt], 3)]
            cands += [[v] + p for p in pairs] + [p + [v] for p in pairs]
            I = [c[1] for c in cc]; J = [c[2] for c in cc]
            wb = (min(I) - rw, max(I) + rw, min(J) - rw, max(J) + rw)
            for order, bx in [(o, wb) for o in cands] + [(o, None) for o in cands]:
                tries += 1
                ok, gain = _try(R, B, order, ref, before, box=bx)
                if ok:
                    fixes += 1; nfix += 1; done = True
                    log("  hard fix%s: %s -> -%d" % (" (window)" if bx else "",
                                                    " + ".join(n.replace("\t", "|")[:28] for n in order), gain))
                    break
                if determ.now() - v0 > budget_s:
                    break
            if not done:
                seen.add(sig)
        bad, cells = R.conflicts()
        log("hard fix round %d (level %d): %d fixes, %d nets %d cells (%.0fs, virtual %.0fs)" % (
            rnd, lev, nfix, len(bad), cells, time.time() - t0, determ.now() - v0))
        if not nfix:
            if lev + 1 >= len(levels) or determ.now() - v0 > budget_s:
                break
            lev += 1
    bad, c1 = R.conflicts()
    if not fixes and lev + 1 >= len(levels):
        dead.add(key)
    log("hard fix: rejected moves %s" % sorted(FAIL.items()))
    log("hard fix: %d -> %d cells, %d fixes, %d tries, %.0fs (virtual %.0fs)" % (c0, c1, fixes, tries, time.time() - t0,
                                                                              determ.now() - v0))
    return c0, c1
