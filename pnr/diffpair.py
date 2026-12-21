"""diffpair.py - differential pairs routed as one object during negotiation, split into two coupled tracks after it
(setup "pair_mode": "merged"; research notes R5-4, report 2026-11-21_diffpairs.md).

Pairs: two signal nets whose names differ only in the last character, +/- or P/N (KiCad's diff-pair naming), with
the same number of pads, every P pad matched to an N pad within MATCH_MAX mm on a common routing layer (a "couple").
setup "pair_nets": [P names] restricts the set.

Negotiation (Router(..., pairs=True)): the pair is ONE net "P<TAB>dp" whose
  * width is the envelope of both tracks: 2 * half_cc + w, where half_cc is the lattice offset of each track from the
    centreline (orthogonal runs: K cells, diagonal runs: M half-diagonals; c-c >= w + max(gap, clr + CLR_M));
  * pads are both nets' pads (N's net id is merged into P's while the pair exists, so the partner's pads are own copper);
  * terminals are the couples' midpoints (nearest free lattice cell), visited as a chain (couple order minimises the
    chain length; a middle couple is passed through, its leg continues the arrival heading);
  * vias are a pair-via footprint: a layer change at centre c places two real vias c +- o (o across the pair, >= the
    via-to-via rule apart).  The A* only takes a via where both sites of some axis are legal; the footprint (and the
    conflict check) uses both real sites, i.e. one keep-out for the two vias.
Split (split(R), flow.py right after negotiation): each pair becomes P and N again, each on its own side of the
centreline at the lattice offset of the run's direction, with short own-pad stubs (lattice walks) from the couples'
pads, P / N vias at their pair-via sites; one width per net (no necking).  The normal pipeline (finisher, exact loop,
exact stages) then sees two ordinary nets; any P / N or foreign conflict left by the split is theirs to repair.
A pair whose merged route is incomplete or whose couples need the halves to swap sides falls back to separate
routing (both nets rerouted alone).
The gap: the net class's diff-pair gap when the class is not Default (an explicit board rule), else the human's
dominant gap between the two nets' parallel tracks, never below the pair clearance (+ the lattice margin).
"""
import math, collections, itertools
import numpy as np

SUB = "\t"
TAG = "dp"
MATCH_MAX = 3.0            # mm: a P pad and its N partner pad (a couple)
TERM_R = 1.0               # mm: the couple terminal is the free cell nearest the couple midpoint within this radius
AXES = ((0, 1), (1, 0), (1, 1), (1, -1))    # pair-via axes (di, dj)


def partner(n, nets):
    for a, b in (("+", "-"), ("P", "N")):
        if len(n) > 1 and n.endswith(a) and n[:-1] + b in nets:
            return n[:-1] + b
    return None


def _seglen(t):
    return math.hypot(t["b"][0] - t["a"][0], t["b"][1] - t["a"][1])


def human_gap(bd, P, N):
    """length-weighted dominant edge gap between parallel P / N tracks on one layer of the human board (None)."""
    sp = [t for t in bd.get("tracks", []) if t["net"] == P]
    sn = [t for t in bd.get("tracks", []) if t["net"] == N]
    hist = collections.Counter()
    for t in sp:
        a, b = t["a"], t["b"]; L = _seglen(t)
        if L < 1e-6:
            continue
        ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        for u in sn:
            L2 = _seglen(u)
            if u["layer"] != t["layer"] or L2 < 1e-6:
                continue
            vx, vy = (u["b"][0] - u["a"][0]) / L2, (u["b"][1] - u["a"][1]) / L2
            if abs(ux * vy - uy * vx) > 0.03:
                continue
            dist = abs((u["a"][0] - a[0]) * uy - (u["a"][1] - a[1]) * ux)
            if dist > 1.5:
                continue
            s0 = (u["a"][0] - a[0]) * ux + (u["a"][1] - a[1]) * uy
            s1 = (u["b"][0] - a[0]) * ux + (u["b"][1] - a[1]) * uy
            ov = min(L, max(s0, s1)) - max(0.0, min(s0, s1))
            if ov > 0.05:
                hist[round(round((dist - t["w"] / 2 - u["w"] / 2) / 0.005) * 0.005, 3)] += ov
    return max(sorted(hist), key=lambda k: hist[k]) if hist else None


def pair_gap(R, P, N):
    """(gap, source): explicit net-class diff-pair gap, else the human's dominant gap; >= the pair clearance."""
    bd = R.g.bd
    clr = max(R.clr(P), R.clr(N))
    nc = bd["rules"]["netclasses"]
    cls = (bd["nets"].get(P, {}).get("cls") or "Default").split(",")[0]
    if cls != "Default" and cls in nc and (nc[cls].get("dp_gap") or 0) > 0:
        return max(float(nc[cls]["dp_gap"]), clr), "rule"
    h = human_gap(bd, P, N)
    if h is not None and h > 0:
        return max(clr, min(h, 2 * clr)), "human"
    return clr, "clearance"


# ------------------------------------------------------------------ setup (Router.__init__)
def pre(R):
    """before the width classes are fixed: find the pairs, their couples and lattice geometry, and register the
    merged width.  Fills R.pairs {PN: info}."""
    from router import CLR_M
    g = R.g; s = R.step
    want = R.su.get("pair_nets")
    nets = {n for n in R.nets if SUB not in n and n not in R.viaterm}
    for P in sorted(nets):
        N = partner(P, nets)
        if N is None or (want is not None and P not in want):
            continue
        pp, pn = list(R.nets[P]), list(R.nets[N])
        if len(pp) != len(pn) or len(pp) < 2:
            R.log("  pair %s / %s: pad counts %d / %d, routed separately" % (P, N, len(pp), len(pn)))
            continue
        cand = sorted((math.hypot(g.pads[a]["X"] - g.pads[b]["X"], g.pads[a]["Y"] - g.pads[b]["Y"]), a, b)
                      for a in pp for b in pn if set(g.pads[a]["layers"]) & set(g.pads[b]["layers"]))
        used_a, used_b, couples = set(), set(), []
        for d, a, b in cand:
            if a in used_a or b in used_b or d > float(R.su.get("pair_match_mm", MATCH_MAX)):
                continue
            used_a.add(a); used_b.add(b); couples.append((a, b))
        if len(couples) != len(pp):
            R.log("  pair %s / %s: pads do not form couples within %.1f mm, routed separately" % (
                P, N, float(R.su.get("pair_match_mm", MATCH_MAX))))
            continue
        mid = [((g.pads[a]["X"] + g.pads[b]["X"]) / 2, (g.pads[a]["Y"] + g.pads[b]["Y"]) / 2) for a, b in couples]
        # chain order: the couple sequence of least total length (a pair is a daisy chain, never a tree)
        idx = list(range(len(couples)))
        perms = itertools.permutations(idx) if len(idx) <= 6 else [tuple(idx)]
        best = min(perms, key=lambda o: (sum(math.hypot(mid[o[k]][0] - mid[o[k + 1]][0], mid[o[k]][1] - mid[o[k + 1]][1])
                                             for k in range(len(o) - 1)), o))
        if best[0] > best[-1]:
            best = tuple(reversed(best))
        couples = [couples[k] for k in best]
        # I144: setup "pair_min_mm": only pairs whose couple chain is at least this long are merged (short pairs are
        # left to the post-legal ribbon, pnr/ribbon.py)
        chain = sum(math.dist(mid[best[k]], mid[best[k + 1]]) for k in range(len(best) - 1))
        if chain < float(R.su.get("pair_min_mm", 0.0)):
            R.log("  pair %s / %s: couple chain %.1f mm < pair_min_mm, routed separately" % (P, N, chain))
            continue
        w = max(R.width[P] - 2 * R.xc(P), R.width[N] - 2 * R.xc(N))
        G, src = pair_gap(R, P, N)
        clr = max(R.clr(P), R.clr(N))
        # each track's centreline from the pair centreline: the lattice offset nearest the target gap, never below
        # the clearance (+ the router's lattice margin)
        hmin = (w + clr + CLR_M + 1e-4) / 2; half = (w + G) / 2
        K = max(int(math.ceil(hmin / s - 1e-9)), int(round(half / s)))                     # orthogonal runs: K cells
        M = max(int(math.ceil(hmin * math.sqrt(2) / s - 1e-9)), int(round(half * math.sqrt(2) / s)))  # diagonal: M s/sqrt2
        hc = max(K * s, M * s / math.sqrt(2))
        hv = R.VIA_VIA / 2                                    # pair vias: P and N are different nets
        kv = int(math.ceil(hv / s - 1e-9)); mv = int(math.ceil(hv / (s * math.sqrt(2)) - 1e-9))
        PN = P + SUB + TAG
        xc = max(R.xc(P), R.xc(N))
        R.width[PN] = round(2 * hc + w + 2 * xc, 4)
        R.pairs[PN] = dict(P=P, N=N, couples=couples, w=w, gap=G, gap_src=src, K=K, M=M, kv=kv, mv=mv,
                           cc=(round(2 * K * s, 4), round(2 * M * s / math.sqrt(2), 4)))
        R.log("  pair %s / %s: %d couples, w %.4f gap %.3f (%s) -> lattice c-c %.3f / %.3f (orth / diag), merged "
              "width %.3f, pair vias %.3f apart" % (P, N, len(couples), w, G, src, 2 * K * s, 2 * M * s / math.sqrt(2),
                                                    R.width[PN], min(2 * kv * s, 2 * mv * s * math.sqrt(2))))


def post(R):
    """end of Router.__init__: couple terminals, the merged net id, and the pair nets replace their halves."""
    g = R.g
    R._pair_saved = {}
    for PN in sorted(R.pairs):
        info = R.pairs[PN]; P, N = info["P"], info["N"]
        R.netid[PN] = R.netid[P]
        R.corr[PN] = {}
        info["nid_N"] = R.netid[N]
        R.netid[N] = R.netid[P]
        R.owner_cache.clear(); R._mask_cache.clear()
        terms, fts, ok = [], [], True
        for (a, b) in info["couples"]:
            pa, pb = g.pads[a], g.pads[b]
            ls = sorted(set(R.pad_route_layers[a]) & set(R.pad_route_layers[b]))
            mx, my = (pa["X"] + pb["X"]) / 2, (pa["Y"] + pb["Y"]) / 2
            ci, cj = g.ij(mx, my)
            r = int(math.ceil(TERM_R / R.step))
            i0, i1, j0, j1 = max(ci - r, 0), min(ci + r, R.ni - 1), max(cj - r, 0), min(cj + r, R.nj - 1)
            blk = R.blocked_map(PN, i0, i1, j0, j1) if ls else None
            best = None
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    d = math.hypot(g.xs[j] - mx, g.ys[i] - my)
                    if d > TERM_R:
                        continue
                    fl = [l for l in ls if not blk[l, i - i0, j - j0]]
                    if fl and (best is None or (d, i, j) < best[0]):
                        best = ((d, i, j), fl)
            if best is None:
                ok = False
                R.log("  pair %s: no free terminal cell at couple %s.%s / %s.%s, routed separately" % (
                    P, pa["ref"], pa["num"], pb["ref"], pb["num"]))
                break
            (_, i, j), fl = best
            T = (np.array(fl), np.full(len(fl), i), np.full(len(fl), j), -1)
            terms.append(T)
            fts.append(T)
            for pid in (a, b):
                for e in R.full_term[P] + R.full_term[N]:
                    if e[3] == pid:
                        fts.append(e)
        if not ok:
            R.netid[N] = info["nid_N"]
            R.owner_cache.clear(); R._mask_cache.clear()
            del R.pairs[PN], R.width[PN], R.netid[PN], R.corr[PN]
            continue
        info["terms"] = terms
        R.term[PN] = terms
        R.full_term[PN] = fts
        R.term_flat[PN] = set(int(v) for L, I, J, _ in fts for v in (L * R.ni * R.nj + I * R.nj + J))
        R._pair_saved[PN] = {P: R.nets.pop(P), N: R.nets.pop(N)}
        R.nets[PN] = sorted(R._pair_saved[PN][P] + R._pair_saved[PN][N])
    if R.pairs:
        R.log("pairs merged for negotiation: %s" % ", ".join("%s/%s" % (v["P"], v["N"]) for k, v in sorted(R.pairs.items())))


# ------------------------------------------------------------------ negotiation (Router.route_net / _window)
def _shift(A, oi, oj, fill):
    """out[i, j] = A[i + oi, j + oj] (fill outside)."""
    H, W = A.shape
    out = np.full_like(A, fill)
    a0, a1 = max(0, -oi), min(H, H - oi); b0, b1 = max(0, -oj), min(W, W - oj)
    if a0 < a1 and b0 < b1:
        out[a0:a1, b0:b1] = A[a0 + oi:a1 + oi, b0 + oj:b1 + oj]
    return out


def via_offsets(info):
    out = []
    for (ai, aj) in AXES:
        k = info["kv"] if (ai == 0 or aj == 0) else info["mv"]
        out.append((ai * k, aj * k))
    return out


def via_maps(R, net, vo, vcost, blocked):
    """pair-via legality / cost at each centre cell: both real sites of some axis legal; cost = their sum (cheapest
    axis).  The centre itself carries the merged track on both layers."""
    info = R.pairs[net]
    vo2 = np.zeros_like(vo); vc2 = np.full(vcost.shape, np.inf, np.float64)
    for (oi, oj) in via_offsets(info):
        a = _shift(vo, oi, oj, False) & _shift(vo, -oi, -oj, False)
        c = _shift(vcost.astype(np.float64), oi, oj, np.inf) + _shift(vcost.astype(np.float64), -oi, -oj, np.inf)
        better = a & (c < vc2)
        vc2 = np.where(better, c, vc2); vo2 |= a
    vo2 &= ~blocked.any(axis=0)
    vc2[~vo2] = 0.0
    return vo2, vc2.astype(np.float32)


def site_ok(R, net, i, j):
    if not (0 <= i < R.ni and 0 <= j < R.nj) or not R.via_ok[i, j]:
        return False
    vf = R.via_forbid.get(net.split(SUB)[0])
    if vf is not None and vf[i, j]:
        return False
    nid = R.netid[net]
    if R.vtherm[i, j] not in (-1, nid) or R.vmask[i, j] not in (-1, nid) or not R.vsite(net, i, j):
        return False
    return not R._via_blocked(net, i, j)


def _unit(u):
    n = math.hypot(u[0], u[1])
    return (u[0] / n, u[1] / n) if n else (0.0, 0.0)


def perp(u):
    return (-u[1], u[0])


def _seq(cells):
    seq = []
    for c in cells:
        c = (int(c[0]), int(c[1]), int(c[2]))
        if not seq or c != seq[-1]:
            seq.append(c)
    return seq


def _u_at(seq, t):
    if t + 1 < len(seq) and seq[t + 1][0] == seq[t][0]:
        return (seq[t + 1][1] - seq[t][1], seq[t + 1][2] - seq[t][2])
    if t > 0 and seq[t - 1][0] == seq[t][0]:
        return (seq[t][1] - seq[t - 1][1], seq[t][2] - seq[t - 1][2])
    return None


def _u_near(seq, t):
    for d in range(len(seq)):
        for q in (t - d, t + d):
            if 0 <= q < len(seq) and _u_at(seq, q) is not None:
                return _u_at(seq, q)
    return None


def _visits(info, seq):
    """path index of each couple's terminal cell, in chain order (None: not reached in order)."""
    tsets = [set(zip(L.tolist(), I.tolist(), J.tolist())) for (L, I, J, _) in info["terms"]]
    idx, t0 = [], 0
    for ts in tsets:
        hit = next((t for t in range(t0, len(seq)) if seq[t] in ts), None)
        if hit is None:
            return None
        idx.append(hit); t0 = hit
    return idx


def _centres(seq):
    """[(t, (i, j))]: layer changes of the path (cell t on the old layer, t + 1 on the new one)."""
    return [(t, (seq[t][1], seq[t][2])) for t in range(len(seq) - 1)
            if seq[t][0] != seq[t + 1][0] and (seq[t][1], seq[t][2]) == (seq[t + 1][1], seq[t + 1][2])]


def _pad_rel(R, pid, c):
    p = R.g.pads[pid]
    x, y = R.g.xy(c[1], c[2])
    return ((p["Y"] - y) / R.step, (p["X"] - x) / R.step)


def _side_raw(R, info, seq, idx, k):
    """> 0: couple k's P pad lies on the +perp side of its N pad, relative to the local run direction."""
    a, b = info["couples"][k]
    c = seq[idx[k]]; u = _u_near(seq, idx[k])
    pu = perp(u)
    dp = _pad_rel(R, a, c); dn = _pad_rel(R, b, c)
    return dp[0] * pu[0] + dp[1] * pu[1] - (dn[0] * pu[0] + dn[1] * pu[1])


def swap_plan(R, info, seq):
    """centre-via path indices where the halves must change sides (one per leg whose couples disagree), or None if
    a leg needs a swap but has no via (the pair then falls back to separate routing at the split)."""
    idx = _visits(info, seq)
    if idx is None or _u_near(seq, 0) is None:
        return None
    sides = [1 if _side_raw(R, info, seq, idx, k) >= 0 else -1 for k in range(len(idx))]
    cen = _centres(seq)
    out = []
    for k in range(len(idx) - 1):
        cand = [t for t, _ in cen if idx[k] <= t < idx[k + 1]]
        # a U-turn at a via (the run comes back on the other layer) keeps each half where it is, i.e. on the other
        # side of the returning run
        nat = sides[k] * (-1) ** sum(1 for t in cand if _uturn(seq, t))
        if nat == sides[k + 1]:
            continue
        cand = [t for t in cand if not _uturn(seq, t)] or cand
        if not cand:
            return None
        out.append(cand[0])
    return out


def _uturn(seq, t):
    uin, uout = _dirs(seq, t)
    return uin != (0, 0) and uout != (0, 0) and _dot(_unit(uin), _unit(uout)) < -0.99


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _axis_of(u):
    for k, (ai, aj) in enumerate(AXES):
        if (u[0], u[1]) in ((ai, aj), (-ai, -aj)):
            return k
    return None


def _dirs(seq, t):
    """(incoming direction on the old layer, outgoing direction on the new layer) at the layer change t."""
    uin = (seq[t][1] - seq[t - 1][1], seq[t][2] - seq[t - 1][2]) if t > 0 and seq[t - 1][0] == seq[t][0] else (0, 0)
    uout = (seq[t + 2][1] - seq[t + 1][1], seq[t + 2][2] - seq[t + 1][2]) \
        if t + 2 < len(seq) and seq[t + 2][0] == seq[t + 1][0] else (0, 0)
    return uin, uout


def choose_vias(R, net, seq, swaps=()):
    """[(site_a, site_b)] per layer change of the path: the axis most nearly square to the bisector of the incoming and
    outgoing directions, among the axes whose two sites are legal (else the squarest axis); a swap via takes the
    axis along the run (in line)."""
    info = R.pairs[net]
    offs = via_offsets(info)
    out = []
    for t, (i, j) in _centres(seq):
        uin, uout = _dirs(seq, t)
        if t in swaps:
            # a swap: an axis strictly inside the turn puts each site on one side of the incoming run and on the
            # other side of the outgoing run (no half passes the other's via); else in line with a run
            cand = []
            if uin != (0, 0) and uout != (0, 0):
                for k, o in enumerate(offs):
                    a = _dot(o, perp(uin)) / math.hypot(*o); b = _dot(o, perp(uout)) / math.hypot(*o)
                    if a * b < -1e-9:
                        cand.append((-round(min(abs(a) / math.hypot(*uin), abs(b) / math.hypot(*uout)), 6), k))
            ranked = [k for _, k in sorted(cand)]
            for u in (uin, uout, _u_near(seq, t)):
                if u and u != (0, 0) and _axis_of(u) is not None and _axis_of(u) not in ranked:
                    ranked.append(_axis_of(u))
        else:
            bi = _unit((_unit(uin)[0] + _unit(uout)[0], _unit(uin)[1] + _unit(uout)[1]))
            if bi == (0.0, 0.0):
                bi = _unit(uin) if uin != (0, 0) else _unit(uout)
            ranked = sorted(range(len(offs)), key=lambda k: (round(abs(_unit(offs[k])[0] * bi[0] + _unit(offs[k])[1] * bi[1]), 6), k))
        pick = None
        for k in ranked:
            oi, oj = offs[k]
            if site_ok(R, net, i + oi, j + oj) and site_ok(R, net, i - oi, j - oj):
                pick = k; break
        if pick is None:
            pick = ranked[0]
        oi, oj = offs[pick]
        out.append(((i + oi, j + oj), (i - oi, j - oj)))
    return out


def route(R, net, pf, margin=2.5, hard=False):
    """Router.route_net for a pair net: the chain of couples, leg by leg (a middle couple is passed through: the next
    leg continues the arrival heading), then the pair-via footprint at each layer change (in line with the run where
    the couples need the halves to change sides: a swap via)."""
    from astar import MOVES
    mv = {tuple(m): k for k, m in enumerate(MOVES.tolist())}
    w = R.width[net]
    terms = R.term[net]
    R._cur_vias = []
    cells = []
    ok = True
    for k in range(len(terms) - 1):
        L, I, J, _ = terms[k]
        tL, tI, tJ, _ = terms[k + 1]
        head = None
        if cells and cells[-1] in set(zip(L.tolist(), I.tolist(), J.tolist())):
            src = [cells[-1]]
            if len(cells) >= 2 and cells[-2][0] == cells[-1][0]:
                head = mv.get((cells[-1][1] - cells[-2][1], cells[-1][2] - cells[-2][2]))
        else:
            src = list(zip(L.tolist(), I.tolist(), J.tolist()))
        R._src_head = {src[0]: head} if head is not None else None
        res = None
        try:
            for mg in (margin, margin * 3, 30.0):
                res = R._search(net, src, (tL, tI, tJ), pf, mg, hard=hard)
                if res is not None:
                    break
        finally:
            R._src_head = None
        if res is None:
            ok = False
            continue
        cells += [(int(c[0]), int(c[1]), int(c[2])) for c in res[0]]
        R._cur_vias = [s for pr in choose_vias(R, net, _seq(cells)) for s in pr]
    seq = _seq(cells)
    sw = swap_plan(R, R.pairs[net], seq) if ok else None
    sites = choose_vias(R, net, seq, set(sw or ()))
    vias = [(int(a[0]), int(a[1])) for pr in sites for a in pr]
    R.paths[net] = cells
    R.vias[net] = vias
    R.add_foot(net, R.footprint_cells(cells, w, vias, net))
    return ok


# ------------------------------------------------------------------ split (flow.py, after negotiation)
def _walk(a, b, straight_first):
    """octilinear lattice cells from a (exclusive) to b (inclusive), same layer."""
    l, i, j = a
    out = []
    while (i, j) != (b[1], b[2]):
        di, dj = b[1] - i, b[2] - j
        if straight_first and abs(di) != abs(dj):
            if abs(di) > abs(dj):
                i += 1 if di > 0 else -1
            else:
                j += 1 if dj > 0 else -1
        else:
            if di:
                i += 1 if di > 0 else -1
            if dj:
                j += 1 if dj > 0 else -1
        out.append((l, i, j))
    return out


def _clean(cells, window=16):
    """remove loops (a repeated cell cuts back to its first visit) and spikes (a later cell 8-adjacent on the same
    layer, within `window`, is joined directly)."""
    out, pos = [], {}
    for c in cells:
        if c in pos:
            k = pos[c]
            for d in out[k + 1:]:
                pos.pop(d, None)
            out = out[:k + 1]
        else:
            pos[c] = len(out); out.append(c)
    res = []
    t = 0
    while t < len(out):
        res.append(out[t])
        nxt = t + 1
        for u in range(min(len(out) - 1, t + window), t + 1, -1):
            a, b = out[t], out[u]
            if a[0] == b[0] and max(abs(a[1] - b[1]), abs(a[2] - b[2])) <= 1 and (a[1], a[2]) != (b[1], b[2]):
                nxt = u; break
        t = nxt
    return res


def _lat(u, n_orth, n_diag, side):
    """lattice vector to the side `side` of a run of direction u: n_orth cells (orthogonal runs) or n_diag
    half-diagonals (diagonal runs)."""
    pu = perp(u)
    if u[0] == 0 or u[1] == 0:
        return (side * n_orth * pu[0], side * n_orth * pu[1])
    p = (n_diag + 1) // 2; q = n_diag // 2
    return (side * p * pu[0], side * q * pu[1])


def _track_off(info, u, side):
    """lattice offset of one half from the centreline cell, for a run of direction u (di, dj)."""
    return _lat(u, info["K"], info["M"], side)


def _offset_points(info, cells, side):
    """lattice points of one half along a same-layer stretch of the centreline: the offset of the first and last cell
    and, at each change of direction, the meeting point of the two offset lines (a mitre; rounded to the lattice)."""
    if len(cells) < 2:
        return []
    runs = []
    for k in range(len(cells) - 1):
        u = (cells[k + 1][1] - cells[k][1], cells[k + 1][2] - cells[k][2])
        if runs and runs[-1][1] == u:
            runs[-1][2] = k + 1
        else:
            runs.append([k, u, k + 1])
    o0 = _track_off(info, runs[0][1], side)
    pts = [(cells[0][1] + o0[0], cells[0][2] + o0[1])]
    for r, r2 in zip(runs, runs[1:]):
        V = (cells[r[2]][1], cells[r[2]][2])
        ua, ub = r[1], r2[1]
        oa = _track_off(info, ua, side); ob = _track_off(info, ub, side)
        det = ua[0] * ub[1] - ua[1] * ub[0]
        if det == 0:
            pts.append((V[0] + oa[0], V[1] + oa[1])); pts.append((V[0] + ob[0], V[1] + ob[1]))
            continue
        # V + oa + lam * ua = V + ob + mu * ub
        rx, ry = ob[0] - oa[0], ob[1] - oa[1]
        lam = (rx * ub[1] - ry * ub[0]) / det
        X = (V[0] + oa[0] + lam * ua[0], V[1] + oa[1] + lam * ua[1])
        pts.append((int(round(X[0])), int(round(X[1]))))
    oe = _track_off(info, runs[-1][1], side)
    pts.append((cells[-1][1] + oe[0], cells[-1][2] + oe[1]))
    return pts


def _pad_cell(R, net, pid, l):
    for (L, I, J, q) in R.term[net]:
        if q == pid:
            if l in L.tolist():
                return (l, int(I[0]), int(J[0]))
            return None
    return None


def _add(main, c):
    main += _walk(main[-1], c, False)


def split_one(R, PN):
    """(ok, reason, {P: (cells, vias), N: (cells, vias)})."""
    info = R.pairs[PN]; P, N = info["P"], info["N"]
    seq = _seq(R.paths.get(PN) or [])
    V = R.vias.get(PN) or []
    if not seq:
        return False, "no merged route", None
    for a, b in zip(seq, seq[1:]):
        if a[0] == b[0]:
            if max(abs(a[1] - b[1]), abs(a[2] - b[2])) > 1:
                return False, "merged route broken", None
        elif (a[1], a[2]) != (b[1], b[2]):
            return False, "merged route broken", None
    idx = _visits(info, seq)
    if idx is None:
        return False, "a couple not reached", None
    if idx[0] != 0 or idx[-1] != len(seq) - 1:
        return False, "merged route does not end at its couples", None
    if _u_near(seq, 0) is None:
        return False, "no run on any layer", None
    # centre vias -> their two sites (consecutive entries of R.vias, in path order)
    cen = _centres(seq)
    if len(V) != 2 * len(cen):
        return False, "pair via sites", None
    sites = {}
    for (t, c), a, b in zip(cen, V[0::2], V[1::2]):
        if (a[0] + b[0], a[1] + b[1]) != (2 * c[0], 2 * c[1]):
            return False, "pair via sites", None
        sites[t] = (tuple(a), tuple(b))
    sw = swap_plan(R, info, seq)
    if sw is None:
        return False, "halves swap sides on a leg without a via", None
    sP = 1 if _side_raw(R, info, seq, idx, 0) >= 0 else -1
    stretches, a = [], 0
    for t in range(len(seq) - 1):
        if seq[t + 1][0] != seq[t][0]:
            stretches.append((a, t)); a = t + 1
    stretches.append((a, len(seq) - 1))
    # swing-out of a half passing the other half's via at a swap (cells / half-diagonals)
    dsw = R.VIA_RC + info["w"] / 2 + 1e-4
    hs_o = int(math.ceil(dsw / R.step - 1e-9)); hs_d = int(math.ceil(dsw * math.sqrt(2) / R.step - 1e-9))
    out = {}
    for net, side0, ci in ((P, sP, 0), (N, -sP, 1)):
        pid0 = info["couples"][0][ci]; pidE = info["couples"][-1][ci]
        st = _pad_cell(R, net, pid0, seq[0][0]); en = _pad_cell(R, net, pidE, seq[-1][0])
        if st is None or en is None:
            return False, "pad terminal layer", None
        main = [st]; vv = []
        side = side0
        avoid = [None]               # (layer, other half's via site, run direction, side) after a via

        def go(main, tgt, av):
            """walk to tgt; a walk passing within dsw of the other half's via site detours beside it on this half's
            side."""
            cells = _walk(main[-1], tgt, False)
            if av is not None:
                Y, u_, sd = av
                if any(math.hypot(q[1] - Y[0], q[2] - Y[1]) * R.step < dsw for q in cells):
                    lo = _lat(u_, hs_o + 1, hs_d + 1, sd)
                    wp = (tgt[0], Y[0] + lo[0], Y[1] + lo[1])
                    cells = _walk(main[-1], wp, False) + _walk(wp, tgt, False)
            main += cells
        for (a, b) in stretches:
            l = seq[a][0]
            pts = _offset_points(info, seq[a:b + 1], side)
            for p in pts:
                tgt = (l, p[0], p[1])
                av = avoid[0]
                if av is not None and av[0] == l and \
                        math.hypot(main[-1][1] - av[1][0], main[-1][2] - av[1][1]) * R.step < 2 * dsw + 3 * R.step:
                    go(main, tgt, av[1:])
                else:
                    avoid[0] = None
                    _add(main, tgt)
            if b + 1 >= len(seq):
                break
            # layer change after this stretch: this half's site of the pair via
            t = b
            c = seq[t]
            pr = sites[t]
            u = _u_near(seq, t)
            if main[-1][0] != c[0]:
                return False, "via after via", None
            l2 = seq[t + 1][0]
            u2 = _u_near(seq, t + 1)
            sg = [_dot((q[0] - c[1], q[1] - c[2]), perp(u)) for q in pr]
            if sg[0] * sg[1] < 0:
                mine = 0 if sg[0] * side > 0 else 1
            elif t in sw:
                # in line with the incoming run: the + half takes the far site
                ahead = _dot((pr[0][0] - c[1], pr[0][1] - c[2]), u)
                mine = (0 if ahead > 0 else 1) if side > 0 else (1 if ahead > 0 else 0)
            else:
                sg2 = [_dot((q[0] - c[1], q[1] - c[2]), perp(u2)) for q in pr]
                mine = 0 if sg2[0] * side > 0 else 1
            sv, other = pr[mine], pr[1 - mine]
            go(main, (c[0], sv[0], sv[1]), (other, u, side))
            main.append((l2, sv[0], sv[1])); vv.append(sv)
            if t in sw:
                side = -side
            if _uturn(seq, t):
                side = -side
            avoid[0] = (l2, other, u2, side)
        if main[-1][0] != en[0]:
            return False, "end layer", None
        av = avoid[0]
        if av is not None and av[0] == en[0]:
            go(main, en, av[1:])
        else:
            main += _walk(main[-1], en, True)
        main = _clean(main)
        pieces = list(main)
        # middle couples: a short own-pad stub from this half's run to its pad
        for k in range(1, len(idx) - 1):
            c = seq[idx[k]]
            pc = _pad_cell(R, net, info["couples"][k][ci], c[0])
            if pc is None:
                return False, "middle pad layer", None
            on_l = [m for m in main if m[0] == c[0]]
            if not on_l:
                return False, "middle couple layer", None
            j0 = min(on_l, key=lambda m: (max(abs(m[1] - pc[1]), abs(m[2] - pc[2])), m))
            pieces += [j0] + _walk(j0, pc, True)
        out[net] = (pieces, vv)
    for net in (P, N):
        ii = [c[1] for c in out[net][0]]; jj = [c[2] for c in out[net][0]]
        if min(ii) < 0 or min(jj) < 0 or max(ii) >= R.ni or max(jj) >= R.nj:
            return False, "off the board", None
    return True, "", out


def _adj(a, b):
    if a[0] == b[0]:
        return max(abs(a[1] - b[1]), abs(a[2] - b[2])) == 1
    return (a[1], a[2]) == (b[1], b[2])


def _near(cells, pts, r_cells):
    """bool per cell: within r_cells (lattice units, strict) of any (i, j) in pts (on any layer)."""
    if not cells or not pts:
        return np.zeros(len(cells), bool)
    A = np.array([[c[1], c[2]] for c in cells], float); B = np.array(pts, float)
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return (d2 < r_cells ** 2 - 1e-9).any(axis=1)


def _near_track(cells, other, r_cells):
    """bool per cell: within r_cells of a cell of `other` on the same layer."""
    out = np.zeros(len(cells), bool)
    byl = {}
    for c in other:
        byl.setdefault(c[0], []).append((c[1], c[2]))
    for l, pts in byl.items():
        k = [n for n, c in enumerate(cells) if c[0] == l]
        if k:
            out[k] = _near([cells[n] for n in k], pts, r_cells)
    return out


def repair_partner(R, P, N, geo, pf):
    """the split halves keep the router's clearance to each other: a half's cells too close to the other half's vias
    (both ways), then N's cells too close to P's copper, are cut out (never via or pad cells) and the gaps rerouted by
    the A* with the other half in place (own-pad stubs and via fan-outs become real searches).  A gap with no path
    keeps its cells (the finisher repairs it).  Returns the number of gaps rerouted / kept."""
    from astar import MOVES
    from router import CLR_M
    mv = {tuple(m): k for k, m in enumerate(MOVES.tolist())}
    s = R.step
    prot = {}
    for n in (P, N):
        cells, vv = geo[n]
        pc = set()
        for (L, I, J, _) in R.term[n]:
            pc.update(zip(L.tolist(), I.tolist(), J.tolist()))
        for (i, j) in vv:
            for l in range(R.NL):
                pc.add((l, i, j))
        prot[n] = pc
    wP, wN = R.width[P], R.width[N]
    r_tt = (wP / 2 + wN / 2 + R.CLR + CLR_M) / s
    r_tv = {P: (R.VIA_RC + wP / 2) / s, N: (R.VIA_RC + wN / 2) / s}
    cut = {}
    for n, o in ((P, N), (N, P)):
        cells = geo[n][0]
        cut[n] = _near(cells, geo[o][1], r_tv[n])
    cellsN = geo[N][0]
    keepP = [c for c, b in zip(geo[P][0], cut[P]) if not b]
    cut[N] |= _near_track(cellsN, keepP, r_tt)
    stats = [0, 0]
    for n, o in ((P, N), (N, P)):
        cells, vv = geo[n]
        bad = [bool(b) and c not in prot[n] for c, b in zip(cells, cut[n])]
        if not any(bad):
            continue
        # widen each cut by one cell either side (room to turn), never into protected cells
        b2 = list(bad)
        for k, b in enumerate(bad):
            if b:
                for q in (k - 1, k + 1):
                    if 0 <= q < len(cells) and cells[q] not in prot[n] and _adj(cells[q], cells[k]):
                        b2[q] = True
        bad = b2
        # the other half in place, this half without the cut cells
        R.rip(o); R.rip(n)
        R.paths[o], R.vias[o] = geo[o][0], geo[o][1]
        R.add_foot(o, R.footprint_cells(geo[o][0], R.width[o], geo[o][1], o))
        kept = [c for c, b in zip(cells, bad) if not b]
        R.paths[n], R.vias[n] = kept, vv
        R.add_foot(n, R.footprint_cells(kept, R.width[n], vv, n))
        out = []
        k = 0
        while k < len(cells):
            if not bad[k]:
                out.append(cells[k]); k += 1
                continue
            e = k
            while e < len(cells) and bad[e]:
                e += 1
            # cells[k - 1] (kept) .. cells[e] (kept): reconnect if the original ran through
            if k == 0 or e >= len(cells) or not all(_adj(cells[q], cells[q + 1]) for q in range(k - 1, e)) or                     cells[k - 1][0] != cells[e][0]:
                out += cells[k:e]; k = e
                stats[1] += 1
                continue
            a, b = cells[k - 1], cells[e]
            head = None
            if len(out) >= 2 and out[-2][0] == a[0] and _adj(out[-2], a):
                head = mv.get((a[1] - out[-2][1], a[2] - out[-2][2]))
            R._src_head = {a: head} if head is not None else None
            res = None
            try:
                for mg, hard in ((1.0, True), (2.5, True), (2.5, False)):
                    res = R._search(n, [a], (np.array([b[0]]), np.array([b[1]]), np.array([b[2]])),
                                    pf if hard else 200.0, mg, hard=hard)
                    if res is not None and not res[1]:
                        break
                    res = None
            finally:
                R._src_head = None
            if res is None:
                out += cells[k:e]; stats[1] += 1
            else:
                path = [(int(c[0]), int(c[1]), int(c[2])) for c in res[0]]
                out += [c for c in path if c != a and c != b]
                stats[0] += 1
            k = e
        geo[n] = (out, vv)
        R.rip(n); R.rip(o)
    return stats


def coupled_len(R, cellsP, cellsN, cc):
    """lattice length of P run within the pair c-c (+1 cell) of N on the same layer (a coupling indicator)."""
    S = set(cellsN)
    r = int(math.ceil(max(cc) / R.step)) + 1
    n = 0
    for (l, i, j) in cellsP:
        if any((l, i + a, j + b) in S for a in range(-r, r + 1) for b in range(-r, r + 1)):
            n += 1
    return n * R.step


def split(R, log=print, pf=20.0):
    """every merged pair back to its two nets (see the module doc).  Returns {PN: outcome}."""
    import determ
    res = {}
    done = []
    for PN in sorted(R.pairs):
        info = R.pairs[PN]; P, N = info["P"], info["N"]
        ok, why, geo = split_one(R, PN)
        R.rip(PN)
        for d in (R.nets, R.width, R.term, R.full_term, R.term_flat, R.corr, R.paths, R.vias):
            d.pop(PN, None)
        R.netid[N] = info["nid_N"]
        R.netid.pop(PN, None)
        for n in (P, N):
            R.nets[n] = R._pair_saved[PN][n]
        done.append((PN, ok, why, geo))
    R.owner_cache.clear(); R._mask_cache.clear()
    R._padhit.clear() if hasattr(R, "_padhit") else None
    for PN, ok, why, geo in done:
        info = R.pairs[PN]; P, N = info["P"], info["N"]
        if ok:
            rep = repair_partner(R, P, N, geo, pf)
            for n in (P, N):
                cells, vv = geo[n]
                R.paths[n] = cells; R.vias[n] = vv
                R.add_foot(n, R.footprint_cells(cells, R.width[n], vv, n))
            cp = R.net_conflicts(P); cn = R.net_conflicts(N)
            lp = coupled_len(R, geo[P][0], geo[N][0], info["cc"])
            res[PN] = dict(split=True, conflicts=[len(cp), len(cn)], vias=len(geo[P][1]), coupled_mm=round(lp, 2),
                           partner_gaps=rep)
            log("pair split %s / %s: %d pair vias, coupled ~%.1f mm, partner gaps rerouted %d / kept %d, lattice "
                "conflicts after split %d / %d" % (P, N, len(geo[P][1]), lp, rep[0], rep[1], len(cp), len(cn)))
        else:
            ok2 = True
            for n in (P, N):
                R.rip(n)
                ok2 &= bool(R.route_net(n, pf))
            res[PN] = dict(split=False, reason=why, rerouted=ok2)
            log("pair %s / %s: %s -> routed separately (%s)" % (P, N, why, "ok" if ok2 else "incomplete"))
    R.pair_result = res
    R.pairs = {}
    return res
