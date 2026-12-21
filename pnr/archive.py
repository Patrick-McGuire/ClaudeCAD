"""archive.py - one objective, one keep-best archive and an adaptive local search after negotiation (PGN flow).

Opt-in: setup "pour_mode": "pgn" plus "post_mode": "archive".  flow.pgn_route() then hands the whole post-negotiation
phase to run() below instead of its fixed sequence (PGN loop -> exact loop -> PGN again -> spokes -> exact loop),
whose stages each kept only their own best on their own proxy and undid each other (research notes, not included,
section 0.2: 27 / 71 PGN jobs ended worse than their own minimum).

Objective J, always on the EXPORTED copper (grid export + pull-tight, the copper KiCad will get), in units of about
one predicted KiCad item, lower is better:

    J = W_ROUTER * router conflict cells            (grid; a conflict of n cells is about n / 2 KiCad errors)
      + W_VIOL   * exact geomcheck violations       (pnr/geomcheck.py on the exported copper)
      + W_UNCON  * predicted unconnected pour items (pnr/fillmodel.py on the exported copper, 0.05 mm)
      + W_STARV  * predicted starved thermals
      + W_RISK   * pads only "at risk" of starving (strict spoke-end test)
      + W_MM * length_mm + W_VIA * vias             (tie-break: quality)

One evaluation is export + pull + geomcheck + fill model, a few seconds.

Archive: every evaluated state (router copper + the run-time net definitions: PGNs, spoke stubs, fixed straight stubs)
is compared with the best seen; the best is kept as a snapshot together with its exported route.  The job always
ends on the best state, and the caller exports exactly the archived route (the copper that was judged).

Search: the old stages are moves, each applied to the current state:
    finish  windowed finisher (pnr/finisher.py)                  when router cells > 0
    neg     local negotiation of the conflicting nets + finisher when router cells > 0
    pgn     2 PGN rounds seeded with the exported-copper fill model, then prune   when pour items are predicted
    spokes  one spoke-stub round (pnr/spokefix.py)               when starved / at-risk thermals are predicted
    geom    one exact-geometry repair step (history at the violations, reroute the nets there, short finisher)
A move is accepted when J does not rise above the best by more than "archive_tol" (default 0: better or equal);
otherwise the current state is restored.  The move type is picked bandit-style: every move type is tried once, then
the one with the best recent improvement rate (EMA of J drop per minute), with a small seeded random exploration.
Stops when J has no defect term left, the budget is spent, or "archive_stall" moves in a row did not improve.

Setup keys: "post_mode": "archive"; "archive_budget_min" (default 1.5 x pgn_budget_min = 30); "archive_tol" (0);
"archive_stall" (8); "archive_w": {term: weight} to override weights; "pgn_finish_min" (4, finisher minutes per move).
"""
import math
import random
import time

import numpy as np

import finisher
import fillmodel
import geomcheck
import pgn
import spokefix

WEIGHTS = dict(router=0.5, viol=1.0, uncon=1.0, starved=1.0, at_risk=0.3, mm=0.001, vias=0.005)
DEFECTS = ("router", "viol", "uncon", "starved", "at_risk")

_DICTS = ("nets", "width", "netid", "term", "full_term", "term_flat", "corr", "spokestub", "fixed")


# ------------------------------------------------------------------ snapshot / restore of the whole run-time state
def snapshot(R):
    """copper and every run-time net definition (PGNs, spoke stubs, fixed stubs).  Terminal arrays are shared (never
    changed in place); the containers are copied."""
    s = {k: dict(getattr(R, k)) for k in _DICTS}
    s["nets"] = {n: list(v) for n, v in R.nets.items()}
    s["pgn"] = {n: dict(v) for n, v in R.pgn.items()}
    s["paths"] = {n: list(p) for n, p in R.paths.items()}
    s["vias"] = {n: list(v) for n, v in R.vias.items()}
    s["dropped"] = set(R.dropped)
    s["viaterm"] = set(R.viaterm)
    s["_pgn_k"] = getattr(R, "_pgn_k", 0)
    return s


def restore(R, s):
    """back to snapshot s.  Only nets whose copper or definition differs are ripped and re-added (fixed copper too)."""
    fixed = R.fixed
    R.fixed = {}                    # Router.rip() never rips fixed copper; a fixed stub may have to go here
    for n in list(R.foot):
        same = (n in s["paths"] or n in s["vias"]) and R.paths.get(n) == s["paths"].get(n) and \
            R.vias.get(n) == s["vias"].get(n) and R.width.get(n) == s["width"].get(n) and \
            (n in fixed) == (n in s["fixed"])
        if not same:
            R.rip(n)
    R.fixed = fixed
    for k in _DICTS + ("pgn", "dropped", "viaterm"):
        d = getattr(R, k)
        d.clear()
        d.update(s[k])
    R.pgn.update({n: dict(v) for n, v in s["pgn"].items()})
    R.nets.update({n: list(v) for n, v in s["nets"].items()})
    R.paths.clear(); R.vias.clear()
    R.paths.update({n: list(p) for n, p in s["paths"].items()})
    R.vias.update({n: list(v) for n, v in s["vias"].items()})
    for n in set(R.paths) | set(R.vias):
        p, v = R.paths.get(n, []), R.vias.get(n, [])
        if n not in R.foot and (p or v) and n in R.width:
            R.add_foot(n, R.footprint_cells(p, R.width[n], v, n))
    getattr(R, "_corr_arr", {}).clear()
    R._pgn_k = max(getattr(R, "_pgn_k", 0), s["_pgn_k"])     # new run-time net names stay unique


# ------------------------------------------------------------------ objective
class Entry:
    """one evaluated state: J, its terms, the exported route, fill result, exact violations and the snapshot."""

    def __init__(self, J, terms, route, fr, viol, snap):
        self.J, self.terms, self.route, self.fr, self.viol, self.snap = J, terms, route, fr, viol, snap

    def defects(self):
        return sum(self.terms[k] for k in DEFECTS)

    def short(self):
        t = self.terms
        return "J %.2f (router %d, viol %d, uncon %d, starved %d, at_risk %d, %.0f mm, %d vias)" % (
            self.J, t["router"], t["viol"], t["uncon"], t["starved"], t["at_risk"], t["mm"], t["vias"])


def evaluate(R, ctx):
    """export the current state (as flow.export_route: broken stubs rerouted, grid export, pull-tight), judge it."""
    t0 = time.time()
    route = ctx["export"](R, ctx["no_pull"], ctx["log_q"])
    viol = geomcheck.check(R, route)
    fr = fillmodel.predict_route(R.g.bd, route, ctx["su"], res=0.05, model=ctx["fm"])
    nets = pgn.zone_nets(R)
    bad, cells = R.conflicts()
    st = R.stats()
    starved = {(a, b, c) for a, b, c, _, _ in fr.starved}
    risk = {(a, b, c) for a, b, c, _, _ in fr.at_risk} - starved if ctx["strict"] else set()
    terms = dict(router=cells, viol=len(viol), uncon=sum(fr.nets[n].unconnected for n in nets if n in fr.nets),
                 starved=len(starved), at_risk=len(risk), mm=st["length_mm"], vias=st["vias"])
    w = ctx["w"]
    J = sum(w[k] * terms[k] for k in terms)
    e = Entry(J, terms, route, fr, viol, snapshot(R))
    ctx["t_eval"] += time.time() - t0
    return e


# ------------------------------------------------------------------ moves
def mv_finish(R, ctx, cur, seed):
    finisher.finish(R, ctx["step_min"], seed=seed, log=ctx["log_q"])


def mv_neg(R, ctx, cur, seed):
    bad, cells = R.conflicts()
    R.run(iters=12, pf0=2.0, hist_inc=0.5, todo=set(bad), time_limit=ctx["step_min"] * 30)
    if R.conflicts()[1]:
        finisher.finish(R, ctx["step_min"] / 2, seed=seed, log=ctx["log_q"])


def mv_pgn(R, ctx, cur, seed):
    res, rec = pgn.run_loop(R, rounds=2, minutes=ctx["step_min"], seed=seed, log=ctx["log"],
                            t_budget=ctx["step_min"] * 60 * 2, res0=cur.fr)
    ctx["pgn_rec"] += rec
    pgn.prune(R, ctx["log"])


def mv_spokes(R, ctx, cur, seed):
    def exact(R_, seed_, finish_min, no_pull, log):      # the archive judges the exact geometry, not spokefix
        route = ctx["export"](R_, no_pull, ctx["log_q"])
        bad, cells = R_.conflicts()
        return route, cells, bad
    su = dict(ctx["su"], pgn_spoke_rounds=1)
    _, _, _, _, info = spokefix.run(R, su, cur.route, cur.fr, seed, ctx["finish_min"], ctx["no_pull"], ctx["log"], exact)
    ctx["spokes"] = info


def mv_geom(R, ctx, cur, seed):
    """one round of flow.exact_loop: history cost at each exact violation, reroute the nets there, short finisher."""
    touched = set()
    for (na, nb, layer, x, y, gap) in cur.viol:
        l = R.g.lidx.get(layer, -1)
        i, j = R.g.ij(x, y)
        rr = 3
        for ll in ([l] if l >= 0 else list(range(R.NL))):
            R.hist[ll, max(i - rr, 0):i + rr + 1, max(j - rr, 0):j + rr + 1] += 8.0
        for nn in (na, nb):
            if not nn or nn.startswith("<"):
                continue
            for sub in sorted(k for k in R.nets if k.split("\t")[0] == nn):
                if any(abs(c[1] - i) <= 6 and abs(c[2] - j) <= 6 for c in R.paths.get(sub, [])) or \
                        any(abs(v[0] - i) <= 6 and abs(v[1] - j) <= 6 for v in R.vias.get(sub, [])):
                    touched.add(sub)
    for sub in sorted(touched):
        if sub in R.fixed:
            continue
        R.rip(sub); R.route_net(sub, 20.0)
    if R.conflicts()[1]:
        finisher.finish(R, max(1.0, ctx["step_min"] / 2), seed=seed, log=ctx["log_q"])


MOVES = dict(pgn=mv_pgn, spokes=mv_spokes, geom=mv_geom, finish=mv_finish, neg=mv_neg)


def applicable(e):
    t = e.terms
    out = []
    if t["uncon"]:
        out.append("pgn")
    if t["starved"] or t["at_risk"]:
        out.append("spokes")
    if t["viol"]:
        out.append("geom")
    if t["router"]:
        out += ["finish", "neg"]
    return out


# ------------------------------------------------------------------ search
def run(R, su, seed, finish_min, no_pull, log, export_route):
    """the post-negotiation phase.  Returns (route, router cells, bad nets, info) like flow.pgn_route()."""
    t0 = time.time()
    quiet = []

    def log_q(s):                   # inner chatter of moves (finisher rounds, pull) kept short in the job log
        quiet.append(s)
    w = dict(WEIGHTS); w.update(su.get("archive_w", {}))
    budget = 60 * float(su.get("archive_budget_min", 1.5 * float(su.get("pgn_budget_min", 20.0))))
    tol = float(su.get("archive_tol", 0.0))
    stall_max = int(su.get("archive_stall", 8))
    ctx = dict(su=su, w=w, export=export_route, no_pull=no_pull, log=log, log_q=log_q, finish_min=finish_min,
               step_min=float(su.get("pgn_finish_min", 4.0)), strict=bool(su.get("pgn_spoke_strict", True)),
               t_eval=0.0, pgn_rec=[], spokes=None, fm=fillmodel.FillModel(R.g.bd))
    rng = random.Random(1000003 * seed + 17)
    cur = best = evaluate(R, ctx)
    log("archive: start %s (eval %.1fs)" % (best.short(), ctx["t_eval"]))
    trace = [dict(k=0, move="start", J=round(best.J, 3), terms=dict(best.terms), dt=0.0, acc=True, best=True)]
    rate = {}                       # move -> EMA of J drop per minute (None = untried)
    stall = 0
    k = 0
    while True:
        k += 1
        if not best.defects():
            log("archive: no defect left: stop")
            break
        el = time.time() - t0
        if el > budget:
            log("archive: budget spent (%.0f s): stop" % el)
            break
        if stall >= stall_max:
            log("archive: %d moves without improvement: stop" % stall)
            break
        ms = applicable(cur)
        if not ms:
            break
        untried = [m for m in ms if m not in rate]
        if untried:
            m = untried[0]
        elif rng.random() < 0.15:
            m = rng.choice(ms)
        else:
            m = max(ms, key=lambda q: (rate[q], -ms.index(q)))
        tm = time.time()
        nq = len(quiet)
        try:
            MOVES[m](R, ctx, cur, seed + 7919 * k)
            e = evaluate(R, ctx)
        except Exception as ex:                     # a failing move must never lose the archived state
            log("archive %d: move %s failed: %r" % (k, m, ex))
            e = None
        dt = time.time() - tm
        gain = (cur.J - e.J) if e is not None else -1.0
        r = gain / max(dt / 60.0, 0.05)
        rate[m] = r if m not in rate else 0.5 * rate[m] + 0.5 * r
        nb = e is not None and e.J < best.J - 1e-9
        acc = e is not None and e.J <= best.J + tol + 1e-9
        if nb:
            best = e; stall = 0
        else:
            stall += 1
        if acc:
            cur = e
        else:
            restore(R, cur.snap)
        trace.append(dict(k=k, move=m, J=round(e.J, 3) if e else None, terms=dict(e.terms) if e else None,
                          dt=round(dt, 1), acc=acc, best=nb))
        log("archive %d: %-6s %s %s %.0fs [%s]%s" % (
            k, m, e.short() if e else "failed", "BEST" if nb else ("accepted" if acc else "rejected"), dt,
            ", ".join("%s %.2f" % (q, v) for q, v in sorted(rate.items())),
            "" if len(quiet) == nq else " (%d inner log lines)" % (len(quiet) - nq)))
    if cur is not best:
        restore(R, best.snap)
    bad, cells = R.conflicts()
    nets = pgn.zone_nets(R)
    pred = {n: best.fr.nets[n].unconnected for n in sorted(nets) if n in best.fr.nets}
    log("archive: end on best %s, %d moves, %.0f s (eval %.0f s)" % (best.short(), k - 1, time.time() - t0,
                                                                   ctx["t_eval"]))
    info = dict(pgn_rounds=ctx["pgn_rec"], pgn_nets=len(R.pgn), pgn_mm=round(pgn.pgn_len(R), 1), predicted=pred,
                t_pgn=round(time.time() - t0, 1), pgn_terms=pgn.save_terms(R),
                archive=dict(trace=trace, start=trace[0], best=dict(J=round(best.J, 3), terms=best.terms),
                             weights=w, budget_s=budget, t_eval=round(ctx["t_eval"], 1)))
    if ctx["spokes"] is not None:
        info["spokes"] = ctx["spokes"]
    return best.route, cells, bad, info
