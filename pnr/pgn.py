"""pgn.py - pour-group connection nets (PGN): the pour as a first-class object inside negotiation (strategy 2.3, E3).

Opt-in: setup "pour_mode": "pgn".  Without it nothing here runs and the router behaves exactly as before.

The fill model (pnr/fillmodel.py, predict_router) runs on the router's own grid state and gives, per pour / plane
net, its groups: fill components joined by same-net copper, vias and PTH pads.  Every group other than the main one
(the one with the most pads) is "stranded": KiCad would report it unconnected.  For each stranded group a sub-net
"<net>\\tpgn<k>" is added to the live Router (no rebuild):

  terminal 0: the group's cells on the routing layers (fill, own pads, own tracks / vias), the part facing the main
              group (within FACE_MM of the shortest gap), minus cells blocked for the net (edge, holes, foreign pads)
  terminal 1: the main group's cells facing the stranded group, the same way
  width     : the net's width capped at pgn_max_w (setup, default 0.3) and at least the board default, snapped to an
              existing width class (no necking: a separate sub-net, as plane / pour stubs)

A PGN is an ordinary PathFinder net: it is routed with real copper and vias, competes with the signals through the
present / history costs, and the finisher moves it like any other net.  Crossing a wall is a via pair (cost) or
pushing the wall net aside (negotiation).

Loop (run_loop): fill model -> stranded groups -> drop PGNs whose copper did not end in the main group, add PGNs for
the stranded groups -> local negotiation (Router.run with the new and conflicting nets) -> finisher; until no group
is stranded or the count stops falling.  prune() then removes every PGN the fill model says is not needed.
"""
import math
import time

import numpy as np
from scipy import ndimage

import fillmodel as fm
import determ
import finisher
from router import SUB

FACE_MM = 3.0           # terminal cells: within this much of the shortest group-to-main gap
TERM_CAP = 2500         # at most this many cells per terminal (the nearest ones)


def zone_nets(R):
    """the nets whose connectivity the pour decides: setup pour nets and plane nets."""
    return set(R.su.get("pour_nets", {})) | set(R.su.get("planes", {}))


def predict(R):
    if determ.ON:
        determ.charge(determ.FILL_S)
    return fm.predict_router(R)


def stranded_count(res, nets):
    return sum(res.nets[n].unconnected for n in nets if n in res.nets)


def pgn_width(R, net):
    """the PGN's track width (router spacing width, class extra included): an existing width class."""
    xc = R.xc(net)
    want = max(min(float(R.su["widths"].get(net, R.DEFAULT_W)), float(R.su.get("pgn_max_w", 0.3))), R.DEFAULT_W) + 2 * xc
    lo = R.DEFAULT_W + 2 * xc - 1e-6
    ok = [w for w in R.WCLS if lo <= w <= want + 1e-6]
    if ok:
        return max(ok)
    up = [w for w in R.WCLS if w >= lo]
    return min(up) if up else R.DEFAULT_W


def group_mask(R, res, net, G):
    """(NL, ni, nj) bool: the group's cells on the routing layers.  The fill model raster is the router lattice
    (predict_router), or any other raster (predict_route on the exported copper, 0.05 mm): then every router cell
    holding the centre of a group raster cell is in the mask."""
    M = np.zeros((R.NL, R.ni, R.nj), bool)
    ras = res.raster
    same = abs(ras.step - R.step) < 1e-9 and abs(ras.x0 - R.g.x0) < 1e-6 and abs(ras.y0 - R.g.y0) < 1e-6
    for lname, cs in G.cells.items():
        l = R.g.lidx.get(lname)
        if l is None or (net, lname) not in res.labels:
            continue
        i0, j0, lab = res.labels[(net, lname)]
        if same:
            M[l, i0:i0 + lab.shape[0], j0:j0 + lab.shape[1]] |= np.isin(lab, cs)
            continue
        ii, jj = np.nonzero(np.isin(lab, cs))
        x = ras.x0 + (jj + j0 + 0.5) * ras.step
        y = ras.y0 + (ii + i0 + 0.5) * ras.step
        I = np.floor((y - R.g.y0) / R.step).astype(np.int64)
        J = np.floor((x - R.g.x0) / R.step).astype(np.int64)
        k = (I >= 0) & (I < R.ni) & (J >= 0) & (J < R.nj)
        M[l, I[k], J[k]] = True
    return M


def _cells(M, key, cap):
    L, I, J = np.nonzero(M)
    if len(L) > cap:
        k = np.argsort(key[I, J], kind="stable")[:cap]
        L, I, J = L[k], I[k], J[k]
    return L.astype(np.int64), I.astype(np.int64), J.astype(np.int64)


def pad_terms(R, pid):
    """a pad as a router terminal, built as Router.__init__ does: (full: every cell inside the pad, centre: the pad
    centre cell), each (L, I, J, pid) on the pad's routing layers."""
    g = R.g
    p = g.pads[pid]
    i0, j0, m = g.sub(p["poly"], -min(0.03, 0.25 * min(p["W"], p["H"])))
    ii, jj = np.nonzero(m) if m.size else (np.zeros(0, int), np.zeros(0, int))
    ii = ii + i0; jj = jj + j0
    if len(ii) == 0:
        i, j = g.ij(p["X"], p["Y"]); ii, jj = np.array([i]), np.array([j])
    ls = sorted(R.pad_route_layers.get(pid) or p["layers"])
    L = np.repeat(ls, len(ii)).astype(np.int64)
    I = np.tile(ii, len(ls)).astype(np.int64); J = np.tile(jj, len(ls)).astype(np.int64)
    k = int(np.argmin((g.xs[jj] - p["X"]) ** 2 + (g.ys[ii] - p["Y"]) ** 2))
    C = (np.array(ls, np.int64), np.repeat(ii[k], len(ls)).astype(np.int64), np.repeat(jj[k], len(ls)).astype(np.int64))
    return (L, I, J, pid), C + (pid,)


def group_pids(R, net, G):
    """the router pad ids of the net's pads in fill-model group G (G.pads: "ref.num")."""
    want = set(G.pads)
    return [k for k, p in enumerate(R.g.pads) if p["net"] == net and "%s.%s" % (p["ref"], p["num"]) in want
            and R.pad_route_layers.get(k)]


def _pad_source(R, name, pids):
    """terminal 0 of a PGN made of the stranded group's pads.  Case: a pad-only group (a fine-pitch pin with no fill
    around it) where every lattice cell beside the pin is inside a neighbour's clearance zone for the PGN, so the
    group has no usable cell.  The PGN then leaves the pin like any normal net: the pad as terminal with its pad id
    (axis exit of a mid-row pin) and the exact exit corridors of each pad (Router._corridors).
    Returns (full T0, routing T0, corridors) or None."""
    if not pids:
        return None
    pt = [pad_terms(R, q) for q in pids]
    ctx = getattr(R, "_corr_ctx", None)
    corr = R._net_corridors(name, *ctx, ts=[f for f, _ in pt]) if ctx else {}
    pid0 = pids[0] if len(pids) == 1 else -1
    cat = lambda xs, q: np.concatenate([x[q] for x in xs]).astype(np.int64)
    F = tuple(cat([f for f, _ in pt], q) for q in range(3)) + (pid0,)
    T = tuple(cat([c for _, c in pt], q) for q in range(3)) + (pid0,)
    return F, T, corr


def _set_pad_source(R, name, padsrc, T1):
    F0, T0, corr = padsrc
    R.term[name] = [T0, T1]
    R.full_term[name] = [F0, T1]
    R.term_flat[name] = set(int(v) for v in (F0[0] * R.ni * R.nj + F0[1] * R.nj + F0[2]))    # the pads' own copper
    R.corr[name] = corr
    getattr(R, "_corr_arr", {}).pop(name, None)


def add_pgn(R, net, Ms, Mm, log=print, pids=()):
    """register a PGN joining the stranded group mask Ms to the main group mask Mm; returns its name or None.
    pids: router pad ids of the stranded group's pads; the source terminal when no other group cell is usable."""
    a = Ms.any(0); b = Mm.any(0)
    if not a.any() or not b.any():
        return None
    s = R.step
    dm = ndimage.distance_transform_edt(~b) * s           # distance to the main group
    dg = ndimage.distance_transform_edt(~a) * s           # distance to the stranded group
    d0 = float(dm[a].min())
    k = getattr(R, "_pgn_k", 0); R._pgn_k = k + 1
    name = SUB.join([net, "pgn%d" % k])
    R.nets[name] = []
    R.width[name] = pgn_width(R, net)
    R.netid[name] = R.netid[net]
    blk = R.blocked_map(name, 0, R.ni - 1, 0, R.nj - 1)
    src = Ms & ~blk & (dm <= d0 + FACE_MM)[None]
    tgt = Mm & ~blk & (dg <= d0 + FACE_MM)[None]
    if not src.any():
        src = Ms & ~blk
    if not tgt.any():
        tgt = Mm & ~blk
    padsrc = None
    if not src.any() and pids:
        padsrc = _pad_source(R, name, list(pids))
    if (not src.any() and padsrc is None) or not tgt.any():
        del R.nets[name], R.width[name], R.netid[name]
        log("  pgn: %s group without a usable cell (src %d, tgt %d): skipped" % (net, int(src.sum()), int(tgt.sum())))
        return None
    T1 = _cells(tgt, dg, TERM_CAP) + (-1,)
    if padsrc is not None:
        _set_pad_source(R, name, padsrc, T1)
        log("  pgn: %s group %s: pad terminal, %d exit-corridor cells" % (
            net, "/".join("%s.%s" % (R.g.pads[q]["ref"], R.g.pads[q]["num"]) for q in pids), len(R.corr[name])))
    else:
        T0 = _cells(src, dm, TERM_CAP) + (-1,)
        R.term[name] = [T0, T1]
        R.full_term[name] = [T0, T1]
        R.term_flat[name] = set()          # every cell of a PGN is real copper: all of it is occupancy
        R.corr[name] = {}
    R.pgn[name] = dict(net=net, gap=d0, pids=list(pids) if padsrc is not None else [])
    return name


def remove_pgn(R, name):
    R.rip(name)
    for d in (R.nets, R.width, R.term, R.full_term, R.term_flat, R.corr, R.pgn, R.netid, R.paths, R.vias):
        d.pop(name, None)
    R.dropped.discard(name)
    getattr(R, "_corr_arr", {}).pop(name, None)


def pgn_len(R, names=None):
    L = 0.0
    for n in (R.pgn if names is None else names):
        cells = R.paths.get(n, [])
        for a, b in zip(cells, cells[1:]):
            if a[0] == b[0] and abs(a[1] - b[1]) <= 1 and abs(a[2] - b[2]) <= 1:
                L += R.step * math.hypot(a[1] - b[1], a[2] - b[2])
    return L


def describe(res, nets):
    out = []
    for n in sorted(nets):
        if n in res.nets and res.nets[n].unconnected:
            out.append("%s %d (%s)" % (n, res.nets[n].unconnected, ", ".join(
                "%.1fmm2 %s" % (G.area, "/".join(G.pads[:3]) or "-") for G in res.nets[n].stranded[:5])))
    return "; ".join(out) or "none"


def update(R, res, log=print):
    """drop the PGNs whose copper is not in its net's main group (they did not connect), add one PGN per stranded
    group.  Returns the new PGN names."""
    nets = zone_nets(R)
    mains = {}
    for n in nets:
        if n in res.nets and res.nets[n].groups:
            mains[n] = group_mask(R, res, n, res.nets[n].main)
    for name in list(R.pgn):
        net = R.pgn[name]["net"]
        P = R.paths.get(name)
        ok = bool(P) and net in mains and mains[net][P[0][0], P[0][1], P[0][2]]
        if not ok:
            remove_pgn(R, name)
    new = []
    for n in sorted(nets):
        nr = res.nets.get(n)
        if nr is None or not nr.stranded:
            continue
        for G in nr.stranded:
            Ms = group_mask(R, res, n, G)
            if not Ms.any():
                log("  pgn: %s group %s has no cell on a routing layer: skipped" % (n, G))
                continue
            name = add_pgn(R, n, Ms, mains[n], log=log, pids=group_pids(R, n, G))
            if name:
                new.append(name)
    return new


def route_new(R, new, log=print):
    """first route of new PGNs: conflict-free if possible, else through other nets (negotiation resolves it)."""
    nh = ns = nf = 0
    for n in new:
        R.rip(n)
        if R.route_net(n, 5.0, hard=True):
            nh += 1; continue
        R.rip(n)
        if R.route_net(n, 20.0):
            ns += 1
        else:
            nf += 1
    log("  pgn: %d new nets routed: %d legal, %d through other copper, %d no route" % (len(new), nh, ns, nf))


def run_loop(R, rounds=6, minutes=5.0, neg_iters=12, seed=0, log=print, t_budget=None, res0=None):
    """the PGN loop on a routed Router (in place).  minutes: finisher budget per round.  res0: the fill result of
    round 0 instead of the grid model (flow.pgn_route passes the model on the exported copper, which can see a
    stranded group the grid state does not).  Returns the last fill result and a per-round record."""
    t0 = time.time()
    v0 = determ.now()           # the budget clock (virtual work clock in deterministic mode)
    nets = zone_nets(R)
    hist = []
    rec = []
    res = None
    # I137 big board (pnr/bigboard.py, R.big: still conflicting after the negotiation): no renegotiation inside a
    # round (test board R: each R.run from pf 2.0 threw the finisher's 116 cells back to 250-370, and the 240 s finisher
    # never got back below its start: 116 -> 165 -> 213 -> 284 over 4 rounds, ~30 min), and the loop ends on its
    # best round (fewest stranded + router cells), PGN nets included
    big = getattr(R, "big", False)
    kbest = None
    for k in range(rounds + 1):
        tf = time.time()
        res = res0 if (k == 0 and res0 is not None) else predict(R)
        nst = stranded_count(res, nets)
        bad, cells = R.conflicts()
        rec.append(dict(round=k, stranded=nst, router=cells, pgn=len(R.pgn), pgn_mm=round(pgn_len(R), 1),
                        t=round(time.time() - t0, 1)))
        log("pgn round %d: predicted unconnected %d [%s], router %d cells, %d PGNs %.1f mm (fill %.1fs)" % (
            k, nst, describe(res, nets), cells, len(R.pgn), pgn_len(R), time.time() - tf))
        if big and (kbest is None or nst + cells < kbest[0]):
            kbest = (nst + cells, k, R.state(), save_terms(R), res, {n for n in R.pgn if R.pgn[n].get("exact")})
        hist.append((nst, cells))
        if nst == 0 and cells == 0:
            break
        if k == rounds:
            break
        if len(hist) >= 3 and min(hist[-2:]) >= min(hist[:-2]):
            log("pgn: no progress for 2 rounds: stop")
            break
        if t_budget and determ.now() - v0 > t_budget:
            log("pgn: time budget spent: stop")
            break
        new = update(R, res, log=log) if nst else []
        if k == 0 and res0 is not None:
            for n in new:
                R.pgn[n]["exact"] = True        # seen on the exported copper only: prune() (grid model) keeps it
        route_new(R, new, log=log)
        bad, cells = R.conflicts()
        if cells and not big:
            todo = set(new) | set(bad)
            R.run(iters=neg_iters, pf0=2.0, hist_inc=0.5, todo=todo, time_limit=minutes * 60 / 2)
            bad, cells = R.conflicts()
        if cells:
            bad, cells = finisher.finish(R, minutes, seed=seed + 101 + k, log=log)
    if big and kbest is not None:
        nst = stranded_count(res, nets) if res is not None else None
        bad, cells = R.conflicts()
        if nst is None or nst + cells > kbest[0]:
            for name in list(R.pgn):
                remove_pgn(R, name)
            load_terms(R, kbest[3])
            R.load_state(kbest[2])
            for n in kbest[5] & set(R.pgn):
                R.pgn[n]["exact"] = True
            res = kbest[4]
            log("pgn: big board, back to the best round %d (stranded + router %d)" % (kbest[1], kbest[0]))
    return res, rec


def negotiate(R, iters=40, every=5, first=10, hist_inc=0.5, pf0=0.5, pf_mult=1.4, log=print, time_limit=None,
              stop=None):
    """negotiation with the pour inside it (strategy 2.3): signals alone for `first` iterations, then every `every`
    iterations the fill model runs on the current copper and the PGNs are updated (new ones for stranded groups,
    failed ones replaced); negotiation goes on with the present cost where it was.  Ends when nothing is stranded
    and nothing conflicts, or after `iters` iterations in all.  stop: Router.run's per-iteration stop callback
    (I134 big-board budget, pnr/bigboard.py); once it has fired (stop.stopped) the negotiation ends."""
    t0 = determ.now()
    nets = zone_nets(R)
    R.run(iters=first, pf0=pf0, pf_mult=pf_mult, hist_inc=hist_inc, time_limit=time_limit, stop=stop)
    done = first
    pf = min(pf0 * pf_mult ** first, 200.0)
    while done < iters:
        if stop is not None and stop.stopped:
            break
        res = predict(R)
        nst = stranded_count(res, nets)
        bad, cells = R.conflicts()
        log("pgn negotiate @%d: predicted unconnected %d [%s], router %d cells, %d PGNs" % (
            done, nst, describe(res, nets), cells, len(R.pgn)))
        new = update(R, res, log=log) if nst else []
        route_new(R, new, log=log)
        bad, cells = R.conflicts()
        if not nst and not cells:
            break
        if time_limit and determ.now() - t0 > time_limit:
            break
        k = min(every, iters - done)
        R.run(iters=k, pf0=pf, pf_mult=pf_mult, hist_inc=hist_inc, todo=set(bad) | set(new),
              time_limit=None if not time_limit else max(1.0, time_limit - (determ.now() - t0)), stop=stop)
        done += k
        pf = min(pf * pf_mult ** k, 200.0)
    return R.conflicts()


def prune(R, log=print):
    """drop every PGN whose copper the fill model says is not needed (the count does not rise without it)."""
    nets = zone_nets(R)
    base = stranded_count(predict(R), nets)
    drop = 0
    for name in sorted(R.pgn, key=lambda n: -len(R.paths.get(n, []))):
        if R.pgn[name].get("exact") and R.paths.get(name):
            continue
        P, V = list(R.paths.get(name, [])), list(R.vias.get(name, []))
        R.rip(name)
        u = stranded_count(predict(R), nets)
        if u <= base:
            remove_pgn(R, name); drop += 1; base = u
        else:
            R.paths[name], R.vias[name] = P, V
            if P or V:
                R.add_foot(name, R.footprint_cells(P, R.width[name], V, name))
    log("pgn prune: %d of %d PGNs not needed, removed (predicted unconnected %d)" % (drop, drop + len(R.pgn), base))
    return base


def save_terms(R):
    """the PGN definitions (terminals, widths) so a saved state can be replayed: {name: (net, width, T0, T1)}."""
    return {n: (R.pgn[n]["net"], R.width[n], [a.tolist() for a in R.term[n][0][:3]], [a.tolist() for a in R.term[n][1][:3]],
                list(R.pgn[n].get("pids", [])))
            for n in R.pgn}


def load_terms(R, d):
    for name, v in d.items():
        net, w, t0, t1 = v[:4]
        pids = list(v[4]) if len(v) > 4 else []
        R.nets[name] = []; R.width[name] = w; R.netid[name] = R.netid[net]
        T0 = tuple(np.array(a, np.int64) for a in t0) + (-1,)
        T1 = tuple(np.array(a, np.int64) for a in t1) + (-1,)
        R.term[name] = [T0, T1]; R.full_term[name] = [T0, T1]; R.term_flat[name] = set(); R.corr[name] = {}
        ps = _pad_source(R, name, pids) if pids else None
        if ps is not None:
            _set_pad_source(R, name, ps, T1)
        R.pgn[name] = dict(net=net, gap=None, pids=pids if ps is not None else [])
        k = int(name.split("pgn")[-1]) + 1
        R._pgn_k = max(getattr(R, "_pgn_k", 0), k)
