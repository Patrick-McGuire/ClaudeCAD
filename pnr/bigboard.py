"""bigboard.py - I134 stall-aware budgets for big boards.

The negotiation (pgn.negotiate / Router.run from flow.py) had no budget at all (40 iterations, however long each
takes) and every finisher ran its whole budget even when the best count had not moved for most of it.  On the two
biggest batch-3 boards that used the whole hour before the later stages (pour, cleanup, KiCad) were reached:
test board R (negotiation 1504 s, then 1000 s of a 1200 s finisher without a new best) and test board V (~320 s per
negotiation iteration).

A board is "big" when the FIRST negotiation iteration costs >= big_iter_s on the budget clock (the virtual work
clock in deterministic mode, so the decision is repeatable; measured: test board X 430, test board R 120, test board V 80,
test board Y 54, test board AD 36, test board N 26, test board J 17).  On a big board the negotiation stops
  * after big_neg_stall iterations without a new best (fewest fails or fewest cells so far), or
  * once it has used big_neg_s of the budget clock AND the last big_neg_recent iterations set no new best (a board
    that still converges is not cut: test board X drops 8785 -> 0 cells in 20 iterations, ~1700 s, never more than
    3 iterations between new bests).
When a big board still has conflicts after the negotiation, every later finisher.finish without its own stall_s
also stops after big_finish_stall_s without a new best, and flow.exact_loop stops after two repair steps in a row
worse than its best step (Router.big / big_stall_s, set by NegBudget.done).
Setup keys: "big_board": "auto" (default) | true | false, "big_iter_s" (60), "big_neg_s" (1500),
"big_neg_stall" (8), "big_neg_recent" (5), "big_finish_stall_s" (300).  A board whose first iteration is cheaper,
or a big board that negotiates to 0 cells, runs exactly the old code path.

I137 (test board R: 50 iterations, 1561 s, ending at 336 cells although iteration 45 had 209; the windowed finisher
then took 336 -> 116 cells in 200 s, ~30x the negotiation's late rate):
  * slow-progress stop: from iteration big_slow_from (20) on, stop when the best cell count of the last
    big_slow_window (10) iterations is not below big_slow_frac (0.5) of the best before them (test board R: iteration 21,
    best 595 -> 302; test board X is at 0 cells by iteration 20 and never reaches the test);
  * keep-best: the negotiation ends on its best iteration (fewest fails, then fewest cells), PGN nets included
    (snapshot of state + PGN terms, restored in done()).  Setup "big_neg_keep_best" (true).
"""
import determ


class NegBudget:
    """stop(it, fails, cells) callback for Router.run (called after every negotiation iteration)."""

    def __init__(self, R, su, log=print):
        self.R = R
        self.log = log
        mode = su.get("big_board", "auto")
        self.big = None if mode == "auto" else bool(mode)
        self.iter_s = float(su.get("big_iter_s", 60.0))
        self.budget = float(su.get("big_neg_s", 1500.0))
        self.stall_n = int(su.get("big_neg_stall", 8))
        self.recent = int(su.get("big_neg_recent", 5))
        self.finish_stall_s = float(su.get("big_finish_stall_s", 300.0))
        self.t0 = determ.now()
        self.best = None
        self.best_k = 0
        self.k = 0
        self.stopped = False
        self.slow_from = int(su.get("big_slow_from", 20))
        self.slow_win = int(su.get("big_slow_window", 10))
        self.slow_frac = float(su.get("big_slow_frac", 0.5))
        self.keep_best = bool(su.get("big_neg_keep_best", True))
        self.trace = []             # best cell count after each iteration
        self.snap = None            # (fails, cells, state, pgn terms) of the best iteration (keep-best)
        self.last = (0, 0)

    def __call__(self, it, fails, cells):
        now = determ.now()
        if self.big is None:
            v = now - self.t0
            self.big = v >= self.iter_s
            if self.big:
                self.log("big board: first negotiation iteration %.0fs >= %.0fs: stall-aware negotiation budget "
                         "(%.0fs, stall %d iterations)" % (v, self.iter_s, self.budget, self.stall_n))
        if not self.big:
            return False
        # a new best: fewer cells or fewer fails than ever (each on its own: the PGN updates of pgn.negotiate add
        # nets, so fails can rise while the conflicts keep falling - test board V 21 -> 27 fails at the first update)
        if self.best is None or cells < self.best[1] or fails < self.best[0]:
            self.best = (fails, cells) if self.best is None else (min(fails, self.best[0]), min(cells, self.best[1]))
            self.best_k = self.k
        since = self.k - self.best_k        # iterations since the last new best
        self.k += 1
        self.trace.append(self.best[1])
        self.last = (fails, cells)
        if self.keep_best and (self.snap is None or (fails, cells) < self.snap[:2]):
            import pgn
            self.snap = (fails, cells, self.R.state(), pgn.save_terms(self.R))
        why = None
        if since >= self.stall_n:
            why = "no new best for %d iterations" % since
        elif now - self.t0 > self.budget and since >= self.recent:
            why = "budget %.0fs spent and no new best for %d iterations" % (now - self.t0, since)
        elif self.k > self.slow_from and len(self.trace) > self.slow_win and \
                self.trace[-1] >= self.slow_frac * self.trace[-1 - self.slow_win]:
            why = "slow progress: best %d cells, %d iterations ago %d" % (self.trace[-1], self.slow_win,
                                                                        self.trace[-1 - self.slow_win])
        if why:
            self.stopped = True
            self.log("   big board: stop negotiation (%s; best %d fails / %d cells)" % (why, self.best[0], self.best[1]))
        return self.stopped

    def done(self, cells):
        """after the negotiation (flow.py): a big board that still has conflicts gets the finisher stall stop for
        the rest of the flow (a big board that negotiated to 0 cells, e.g. test board X, is left alone)."""
        if self.big and cells and self.snap is not None and self.snap[0] <= self.last[0] and self.snap[1] < cells:
            # keep-best (I137): back to the best iteration, its PGN nets included
            import pgn
            for name in list(self.R.pgn):
                pgn.remove_pgn(self.R, name)
            pgn.load_terms(self.R, self.snap[3])
            self.R.load_state(self.snap[2])
            cells = self.R.conflicts()[1]
            self.log("big board: keep-best, back to the best negotiation iteration (%d fails / %d cells -> %d cells)"
                     % (self.snap[0], self.snap[1], cells))
        if self.big and cells:
            self.R.big = True
            self.R.big_stall_s = self.finish_stall_s
            self.log("big board: %d cells left after negotiation: finisher stall stop %.0fs from here on"
                     % (cells, self.finish_stall_s))


# post-negotiation stage budgets (setup minutes / seconds, virtual clock in deterministic mode) and their caps on a
# big board that still had conflicts after the negotiation (I137).  The defaults add up to ~4 h of budget clock
# (tangle 40 min, compact 30, replan 30, pour move / cross fix / unrouted 20 each, ...): every stage spends its whole
# budget when the residue is large, so test board R never reached its route.json in 90 min.  "big_post_caps" overrides.
POST_CAPS = dict(tangle_min=10.0, compact_post_s=600.0, exact_fix_min=10.0, replan_min=8.0, cross_fix_min=6.0,
                 unrouted_min=6.0, pour_move_min=6.0, pour_fix_min=6.0, pair_ribbon_min=5.0, cleanup_min=4.0,
                 pgn_rounds=2, pgn_spoke_rounds=1, pgn_outer=2)
POST_DEFAULTS = dict(tangle_min=20.0, compact_post_s=1800.0, exact_fix_min=15.0, replan_min=30.0, cross_fix_min=20.0,
                     unrouted_min=20.0, pour_move_min=20.0, pour_fix_min=10.0, pair_ribbon_min=10.0, cleanup_min=5.0,
                     pgn_rounds=6, pgn_spoke_rounds=3, pgn_outer=3)


def post_budgets(su, log=print, R=None):
    """a copy of the setup with the post-negotiation budgets capped (big board with conflicts left, Router.big)."""
    caps = dict(POST_CAPS, **su.get("big_post_caps", {}))
    out = dict(su)
    ch = []
    for k, cap in sorted(caps.items()):
        v = su.get(k, POST_DEFAULTS.get(k))
        if v is not None and v > cap:
            out[k] = type(v)(cap) if isinstance(v, int) else cap
            ch.append("%s %g -> %g" % (k, v, cap))
    if R is not None:
        R.big_worse = 1
        R.big_norepair = bool(su.get("big_no_exact_repair", True))
    if ch:
        log("big board: post-stage budgets capped: %s" % ", ".join(ch))
    return out
