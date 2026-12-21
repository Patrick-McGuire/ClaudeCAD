"""evict.py - I005: cut-driven eviction on a topology signature (ideas100 C28, on INF-B / INF-E).

Standalone: nothing in the flow imports it.  Input: a topology signature (pnr/rubber.py INF-E: paths with their crossed
triangle edges and orders, e.g. the relaxed copper's) that is NOT capacity-feasible (over-full gaps) or not planar
(topological crossings).  Output: a capacity-feasible, crossing-free signature on the same paths and terminals, for
rubber.realise.

1. Import.  The signature is loaded into pnr/toporoute.py's planar sketch path by path, each path restricted to the
   links (corridors) its own crossings use (`extra` = INF elsewhere) and its slots ordered as in the input
   (`slot_pen`: a small cost per order inversion against the input positions on the link's end edge).  Capacity is
   neither priced nor closed here.  A path that cannot be inserted without crossing the paths already in the sketch is
   a *topological crossing*.
2. Conflicts.  Over-capacity links (toporoute.over: exact topo.required against the link's cut d0) and the crossings.
3. Eviction (C28's knapsack, jointly for interacting cuts, as a HiGHS MILP).  For every path through an over-full link
   its cheapest alternative (A* in the sketch, every other path fixed) with the over-full links it uses closed:
     tier "cap":   every other link held at capacity (a link it would push over d0 is closed);
     tier "price": if no such route exists, links may be over-filled at a price per track pitch of excess; the paths
                   through a link it over-fills become candidates too (depth 2: the chain of evictions).
   detour = alternative - current centreline length.  On every link touched (the over-full ones and every link an
   alternative enters), with exact topo.required loads:  sum added load * x - sum saving * x <= slack (+ a penalised
   slack variable, so the MILP is always feasible and reports what it cannot clear).  min sum detour * x.
   Crossings: three options are tried (re-route the blocked path at capacity; evict the paths it crosses, insert it in
   its own homotopy, re-route those; re-route it with capacity priced) and the cheapest that routes everything is kept.
4. The chosen paths are ripped together and re-routed in order of their detour (closed links forbidden, cuts at
   capacity, then priced); a path with no way round goes back to its input homotopy.  The loop repeats until there are
   no conflicts or no progress in 3 rounds (keep-best).  Last resort (`finish`): a local PathFinder over the evicted
   and conflicting paths only (toporoute.negotiate restricted to them, everything else fixed).

API
---
    E = evict.Evictor(T, paths, terms, log=log)           # paths with .cr from rubber.extract (the input signature)
    E.import_sig()                                         # -> list of paths not insertable (crossings)
    stats = E.repair(rounds=12)
    sig = E.signature()                                    # rubber.Sig for rubber.realise
"""
import collections
import math
import time

import numpy as np

import rubber
import toporoute

INF = float("inf")
STEPS = ("startlink", "link", "goallink")


class Evictor:
    def __init__(self, T, paths, terms, log=None, eps=1e-3, price=20.0, depth=2):
        self.T, self.paths = T, paths
        self.log = log or (lambda s: None)
        self.TR = toporoute.TopoRouter(T, paths, terms, log=self.log)
        self.TR.pres = 0.0
        self.eps = eps
        self.price = price          # mm per track pitch of excess a "price" tier route pays
        self.depth = depth
        self.max_priced = 15.0      # mm: a priced re-route longer than this over the old route is not taken
        self.debug = False
        self.forced = set()         # pids inserted with crossings (force_insert)
        self.deviated = set()       # pids imported off their input homotopy (soft import)
        self.soft = 2.0             # mm per link off the input homotopy (import of paths the sketch cannot hold as given)
        # the input signature: per path {edge: s} and the links its crossings use
        self.orig = {}
        self.olinks = {}
        for p in paths:
            G = self.TR.G[p.layer]
            self.orig[p.pid] = {int(e): float(s) for e, s, la in p.cr}
            self.olinks[p.pid] = {G.edge_link[int(e)][0] for e, s, la in p.cr if int(e) in G.edge_link}
        self.orig_cr = {p.pid: (list(p.cr), p.x0, p.x1) for p in paths}
        self.mode = None            # None | "guide" | "cap" | "price"
        self.forbid = {}            # pid -> {(L, lid)} closed for that path
        self.evicted = set()        # pids moved off their input homotopy
        self.stats = []

    # ------------------------------------------------------------------ search hooks
    def _extra(self, p, G, ln):
        if self.mode == "guide":
            return 0.0 if ln.lid in self.olinks[p.pid] else INF
        if (G.L, ln.lid) in self.forbid.get(p.pid, ()):
            return INF
        if self.mode == "free":
            return 0.0
        if self.mode == "soft":
            if ln.lid in self.olinks[p.pid]:
                return 0.0           # its input links: as given (capacity not priced)
            pen = self.soft          # off its input homotopy: a penalty, and every cut at capacity
        else:
            pen = 0.0
        if p.net in self.TR.link_nets(G, ln):
            return pen               # its net already passes there (counted once by the cut model)
        ex, closed = self.TR.excess(G, ln, p.net, p.w)
        if closed:
            return INF
        if ex > self.TR.tol:
            if self.mode in ("cap", "soft"):
                return INF
            # price: the excess this path adds (not the excess already there)
            ex0, _ = self.TR.excess(G, ln)
            add = ex - max(ex0, 0.0)
            pitch = p.w + self.T.R.clr(p.net)
            return self.price * max(add / pitch, 0.25)
        return pen

    def _slot_pen(self, p, G, ln, end, j):
        if self.mode not in ("guide", "soft"):
            return 0.0
        e = ln.edges[0] if end == 0 else ln.edges[-1]
        s = self.orig[p.pid].get(e)
        if s is None:
            return 0.0
        fwd = int(G.E.fa[e]) == ln.fa
        bad = 0
        for i, key in enumerate(ln.present(end)):
            sq = self.orig[key[0]].get(e)
            if sq is None or key[0] == p.pid:
                continue
            before = (sq < s) if fwd else (sq > s)
            if before != (i < j):
                bad += 1
        return self.eps * bad

    def _search(self, p, mode, xpen=None):
        TR = self.TR
        self.mode = mode
        TR.extra, TR.slot_pen = self._extra, self._slot_pen
        if mode == "guide":
            TR.link_cost = lambda G, ln, net, w: 0.0     # import as given: capacity is not priced or closed
        elif mode == "soft":
            lc, ol = type(TR).link_cost, self.olinks[p.pid]
            TR.link_cost = lambda G, ln, net, w: 0.0 if ln.lid in ol else lc(TR, G, ln, net, w)
        TR._req_cache.clear()
        try:
            r = TR.search(p, xpen=xpen)
        finally:
            self.mode = None
            TR.extra = TR.slot_pen = None
            TR.__dict__.pop("link_cost", None)
            TR._req_cache.clear()
        return r, TR.last_cost

    # ------------------------------------------------------------------ import
    def import_sig(self, order=None):
        """insert every path in its input homotopy; returns the pids that could not be inserted (they would cross)"""
        failed = []
        for i in (order if order is not None else range(len(self.paths))):
            p = self.paths[i]
            if None in self.TR.term[p.pid]:
                failed.append(p.pid)
                continue
            st, c = self._search(p, "guide")
            if st is None:
                failed.append(p.pid)
                continue
            self.TR.insert(p, st)
        self.log("evict import: %d / %d paths in their input homotopy, %d blocked (topological crossings); "
                 "chord crossings %d" % (len(self.paths) - len(failed), len(self.paths), len(failed),
                                         self.TR.check_planar()))
        return failed

    # ------------------------------------------------------------------ measures
    def over(self):
        return self.TR.over()

    def unrouted(self):
        return [p.pid for p in self.paths if p.pid not in self.TR.route and None not in self.TR.term[p.pid]]

    def length(self, pid):
        st = self.TR.route.get(pid)
        return self._route_cost(self.paths[pid], st) if st else INF

    def path_links(self, pid, steps=None):
        p = self.paths[pid]
        steps = self.TR.route.get(pid, ()) if steps is None else steps
        return [(p.layer, s[1]) for s in steps if s[0] in STEPS]

    def _through_pids(self, L, lid):
        return sorted({k[0] for k in self.TR.G[L].links[lid].through})

    def _route_cost(self, p, steps):
        """centreline length of a step list, as the A* measures it (hops between edge midpoints + link lengths)"""
        G = self.TR.G[p.layer]
        pts = []
        tot = 0.0
        for s in steps:
            k = s[0]
            if k in ("startvert", "goalvert"):
                pts.append(tuple(G.P[G.tri[s[1], s[2]]]))
            elif k in ("startlink", "goallink"):
                ln = G.links[s[1]]
                pts.append(tuple(G.emid[ln.edges[0] if s[2] == 0 else ln.edges[-1]]))
            elif k == "link":
                ln = G.links[s[1]]
                pts.append(tuple(G.emid[ln.edges[0] if s[2] == 0 else ln.edges[-1]]))
                pts.append(None)
                tot += ln.length
                pts.append(tuple(G.emid[ln.edges[-1] if s[2] == 0 else ln.edges[0]]))
        for a, b in zip(pts[:-1], pts[1:]):
            if a is not None and b is not None:
                tot += math.hypot(b[0] - a[0], b[1] - a[1])
        return tot

    # ------------------------------------------------------------------ alternatives
    def alternative(self, pid, close):
        """(detour, steps, tier) of the cheapest route of pid avoiding links `close`, every other path fixed: tier
        "cap" (all cuts at capacity) else "price".  The sketch is restored afterwards."""
        TR = self.TR
        p = self.paths[pid]
        snap = TR.snapshot()
        c_now = self.length(pid)
        TR.ripup(p)
        out = (INF, None, None)
        try:
            self.forbid[pid] = set(close)
            for tier in ("cap", "price"):
                st, c = self._search(p, tier)
                if st is not None:
                    out = (self._route_cost(p, st) - (c_now if c_now < INF else 0.0), st, tier)
                    break
        finally:
            self.forbid.pop(pid, None)
            TR.restore(snap)
        return out

    # ------------------------------------------------------------------ knapsack
    def knapsack(self, ov):
        """choose the paths to evict for the over-full links `ov` [(L, lid, excess, nets)]: MILP (HiGHS) over the
        through paths of the over-full links and (depth 2) of the links their priced alternatives over-fill.
        Returns (chosen pids by detour, {pid: (detour, steps, tier, close)}, info)"""
        from scipy.optimize import milp, LinearConstraint, Bounds
        TR = self.TR
        overset = {(L, lid) for L, lid, _, _ in ov}
        alts = {}
        frontier = {}
        for L, lid, ex, nets in ov:
            for q in self._through_pids(L, lid):
                frontier.setdefault(q, set()).add((L, lid))
        for d in range(self.depth):
            nxt = {}
            for q, why in sorted(frontier.items()):
                if q in alts:
                    continue
                close = {x for x in self.path_links(q) if x in overset} | why
                det, st, tier = self.alternative(q, close)
                alts[q] = (det, st, tier, close)
                if st is None or tier != "price" or d == self.depth - 1:
                    continue
                p = self.paths[q]
                G = TR.G[p.layer]
                for x in set(self.path_links(q, st)):
                    ln = G.links[x[1]]
                    if p.net in TR.link_nets(G, ln):
                        continue
                    ex, _ = TR.excess(G, ln, p.net, p.w)
                    if ex > TR.tol:
                        for r in self._through_pids(*x):
                            if r not in alts:
                                nxt.setdefault(r, set()).add(x)
            frontier = nxt
        qs = [q for q in sorted(alts) if alts[q][1] is not None]
        info = dict(cands=len(alts), no_alt=len(alts) - len(qs), priced=sum(1 for q in qs if alts[q][2] == "price"))
        if not qs:
            return [], alts, info
        ix = {q: i for i, q in enumerate(qs)}
        touched = set(overset)
        for q in qs:
            touched |= set(self.path_links(q, alts[q][1]))
        rows, hi = [], []
        for (L, lid) in sorted(touched):
            G = TR.G[L]
            ln = G.links[lid]
            cur = TR.link_nets(G, ln)
            base = TR.required(ln, cur) if cur else 0.0
            slack = ln.d0 - base
            row = np.zeros(len(qs))
            thr = self._through_pids(L, lid)
            alt_in = {q for q in qs if (L, lid) in set(self.path_links(q, alts[q][1]))}
            for q in alt_in:
                n, w = self.paths[q].net, self.paths[q].w
                if n in cur:
                    continue
                row[ix[q]] += TR.required(ln, dict(cur, **{n: w})) - base
            for q in thr:
                if q not in ix or q in alt_in:
                    continue
                n = self.paths[q].net
                if sum(1 for r in thr if self.paths[r].net == n) > 1:
                    continue
                rest = {k: v for k, v in cur.items() if k != n}
                row[ix[q]] -= base - (TR.required(ln, rest) if rest else 0.0)
            if not row.any() and slack >= -TR.tol:
                continue
            rows.append(row)
            hi.append(slack + TR.tol)
        m = len(rows)
        A = np.hstack([np.array(rows), -np.eye(m)])        # row . x - s <= slack, s >= 0 penalised
        cost = np.array([max(alts[q][0], 0.0) + 1e-3 + (5.0 if alts[q][2] == "price" else 0.0) for q in qs] + [1e4] * m)
        res = milp(cost, constraints=LinearConstraint(A, -INF, np.array(hi)),
                   integrality=np.array([1] * len(qs) + [0] * m), bounds=Bounds(0, [1] * len(qs) + [INF] * m),
                   options=dict(time_limit=60))
        if res.x is None:
            info["milp"] = str(res.message)
            return [], alts, info
        x = res.x
        chosen = [q for q in qs if x[ix[q]] > 0.5]
        chosen.sort(key=lambda q: (alts[q][2] == "price", alts[q][0]))
        info.update(milp=int(res.status), rows=m, chosen=len(chosen),
                    detour=round(sum(alts[q][0] for q in chosen), 3), slack_used=round(float(x[len(qs):].sum()), 4))
        return chosen, alts, info

    # ------------------------------------------------------------------ apply
    def reroute(self, pids, close, tiers=("cap", "price"), max_priced=None):
        """rip pids, re-route them one by one; a path with no way round (or a priced route longer than its old one +
        max_priced mm) goes back to its input homotopy (if it can).  Returns the pids that moved."""
        TR = self.TR
        old = {q: self.length(q) for q in pids}
        for q in pids:
            if old[q] == INF:        # not in the sketch: its input homotopy's length (crossings free)
                r, _ = self._search(self.paths[q], "guide", xpen=0.0)
                old[q] = self._route_cost(self.paths[q], r[0]) if r is not None else INF
        for q in pids:
            if q in TR.route:
                TR.ripup(self.paths[q])
        moved = []
        back = []
        for q in pids:
            p = self.paths[q]
            self.forbid[q] = set(close.get(q, ()))
            st = None
            for tier in tiers:
                st, c = self._search(p, tier)
                if (st is not None and tier == "price" and max_priced is not None and old[q] < INF
                        and self._route_cost(p, st) - old[q] > max_priced):
                    st = None
                if st is not None:
                    break
            self.forbid.pop(q, None)
            if st is None:
                back.append(q)
                continue
            TR.insert(p, st)
            moved.append(q)
            self.evicted.add(q)
        for q in back:
            st, c = self._search(self.paths[q], "guide")
            if st is not None:
                TR.insert(self.paths[q], st)
        return moved

    def force_insert(self, pid, xpen=5.0):
        """last resort for a path nothing else could place: its cheapest route through the other paths (fewest
        crossings, capacity priced) is inserted with those crossings (they stay topological crossings)"""
        p = self.paths[pid]
        for mode in ("price", "free"):
            r, c = self._search(p, mode, xpen=xpen)
            if r is not None:
                self.TR.insert(p, r[0])
                self.forced.add(pid)
                return len(set(k[0] for k in r[1]) - {pid})
        return None

    def chain_insert(self, pid, depth=3, xpen=5.0, _seen=None):
        """insert a path the sketch cannot hold without crossings: route it in crossing mode (cuts at capacity, then
        priced), evict the paths it crosses, insert it, then insert each evicted path the same way (depth-limited
        chain of evictions).  All or nothing: returns True, or restores the sketch and returns False."""
        TR = self.TR
        p = self.paths[pid]
        seen = set() if _seen is None else _seen
        seen.add(pid)
        for tier in ("cap", "price"):
            st, c = self._search(p, tier)
            if st is not None and (tier == "cap" or self._priced_ok(p, st)):
                TR.insert(p, st)
                self.evicted.add(pid)
                return True
        if depth <= 0:
            return False
        snap, ev0 = TR.snapshot(), set(self.evicted)
        for tier in ("cap", "price"):
            r, c = self._search(p, tier, xpen=xpen)
            if r is None:
                continue
            Y = sorted({k[0] for k in r[1]} - {pid})
            if self.debug:
                self.log("   chain %d d%d %s: crosses %s" % (pid, depth, tier, [(y, self.paths[y].net, y in seen) for y in Y]))
            if any(y in seen for y in Y):
                continue
            for y in Y:
                TR.ripup(self.paths[y])
            st, c = self._search(p, tier)
            if st is None:
                TR.restore(snap)
                continue
            TR.insert(p, st)
            self.evicted.add(pid)
            ok = True
            for y in Y:
                if not self.chain_insert(y, depth - 1, xpen, seen):
                    ok = False
                    break
            if ok:
                return True
            TR.restore(snap)
            self.evicted = set(ev0)
        return False

    def _priced_ok(self, p, st):
        base = self.length(p.pid)
        if base == INF:
            r, _ = self._search(p, "guide", xpen=0.0)
            base = self._route_cost(p, r[0]) if r is not None else INF
        return base == INF or self._route_cost(p, st) - base <= self.max_priced

    def resolve_crossings(self, blocked):
        """the paths the import could not hold.  Unrepresentable ones (no route in their input links even through other
        paths: an own-net hop across a corridor, a gap edge outside every link) are imported with a soft guide (2 mm
        per link off their input homotopy, capacity ignored).  Crossing ones: path p crosses the set X_p.  Either p
        leaves its homotopy or every q in X_p leaves: a weighted vertex cover (x_p + x_q >= 1 per pair, HiGHS MILP),
        weights = the detour of the re-route (p: with everything else in place; q: with the paths it blocks inserted).
        Returns info."""
        from scipy.optimize import milp, LinearConstraint, Bounds
        TR = self.TR
        cross, unrep = {}, []
        for pid in blocked:
            r, _ = self._search(self.paths[pid], "guide", xpen=5.0)
            if r is None:
                unrep.append(pid)
            else:
                cross[pid] = sorted({k[0] for k in r[1]} - {pid})
        soft = 0
        for pid in unrep:
            st, c = self._search(self.paths[pid], "soft")
            if st is not None:
                TR.insert(self.paths[pid], st)
                self.deviated.add(pid)
                soft += 1
        info = dict(unrepresentable=len(unrep), soft_imported=soft, crossing=len(cross))
        if not cross:
            return info
        V = sorted(set(cross) | {q for X in cross.values() for q in X})
        w = {}
        for v in V:
            snap = TR.snapshot()
            p = self.paths[v]
            if v in cross:
                r, _ = self._search(p, "guide", xpen=0.0)
                c_now = self._route_cost(p, r[0]) if r is not None else 0.0
            else:
                c_now = self.length(v)
                TR.ripup(p)
                for b in cross:
                    if v in cross[b]:
                        st, _ = self._search(self.paths[b], "guide")
                        if st is not None:
                            TR.insert(self.paths[b], st)
            w[v] = INF
            for tier, pen in (("cap", 0.0), ("price", 5.0)):
                st, c = self._search(p, tier)
                if st is not None:
                    w[v] = max(self._route_cost(p, st) - c_now, 0.0) + pen
                    break
            TR.restore(snap)
        ix = {v: i for i, v in enumerate(V)}
        rows = []
        for b, X in cross.items():
            for q in X:
                r = np.zeros(len(V))
                r[ix[b]] = 1
                r[ix[q]] = 1
                rows.append(r)
        snap0, ev0 = TR.snapshot(), set(self.evicted)
        stuck = set()                 # members that failed to re-route: must stay (x = 0) in the next cover
        best = None
        for it in range(6):
            cost = np.array([min(w[v], 1e3) + 1e-3 for v in V])
            ub = np.array([0.0 if v in stuck else 1.0 for v in V])
            res = milp(cost, constraints=LinearConstraint(np.array(rows), 1, INF), integrality=np.ones(len(V)),
                       bounds=Bounds(0, ub), options=dict(time_limit=60))
            if res.x is None:
                break
            S = [v for v in V if res.x[ix[v]] > 0.5]
            S.sort(key=lambda v: w[v])
            self.log("evict crossings: cover %d %s" % (it, [(v, self.paths[v].net, round(w[v], 2)) for v in S]))
            for v in S:
                if v in TR.route:
                    TR.ripup(self.paths[v])
            for b in cross:
                if b not in S:
                    st, _ = self._search(self.paths[b], "guide")
                    if st is not None:
                        TR.insert(self.paths[b], st)
                    else:
                        S.append(b)
            moved = self.reroute(S, {}, max_priced=self.max_priced)
            un = [v for v in V if v not in TR.route]
            score = (len(un), len(self.over()))
            if best is None or score < best[0]:
                best = (score, TR.snapshot(), set(self.evicted), S, moved)
            if not un:
                break
            stuck |= set(un) & set(S)
            TR.restore(snap0)
            self.evicted = set(ev0)
        if best is not None:
            TR.restore(best[1])
            self.evicted = best[2]
            S, moved = best[3], best[4]
            chained = 0
            for v in V:
                if v not in TR.route and self.chain_insert(v):
                    chained += 1
            info["chained"] = chained
            info.update(cover=len(S), cover_nets=sorted({self.paths[v].net for v in S}), moved=len(moved),
                        cover_unrouted=best[0][0])
        return info

    def place_blocked(self, pid):
        """a path that cannot be inserted in its input homotopy (a topological crossing).  A: route it elsewhere with
        cuts at capacity.  B: evict the paths its input homotopy crosses, insert it, re-route those.  C: route it with
        capacity priced.  Keeps the cheapest option that leaves everything routed; returns its name or None."""
        TR = self.TR
        p = self.paths[pid]
        snap = TR.snapshot()
        ev0 = set(self.evicted)
        r, gc = self._search(p, "guide", xpen=0.0)
        base = self._route_cost(p, r[0]) if r is not None else 0.0
        opts = []
        for kind, tier in (("reroute", "cap"), ("reroute_priced", "price")):
            st, c = self._search(p, tier)
            if st is not None and tier == "price" and self._route_cost(p, st) - base > self.max_priced:
                st = None
            if st is not None:
                opts.append((c - base + (0.0 if tier == "cap" else 1.0), kind, st))
        r, gc = self._search(p, "guide", xpen=5.0)
        if r is not None:
            X = sorted({k[0] for k in r[1]} - {pid})
            before = sum(self.length(q) for q in X)
            for q in X:
                TR.ripup(self.paths[q])
            st2, c2 = self._search(p, "guide")
            if st2 is not None:
                TR.insert(p, st2)
                self.reroute(X, {}, tiers=("cap",))
                if all(q in TR.route for q in X):
                    after = sum(self.length(q) for q in X)
                    opts.append((after - before, "evict_crossed", (TR.snapshot(), set(self.evicted) | set(X))))
            TR.restore(snap)
            self.evicted = set(ev0)
        if not opts:
            self.log("evict crossing pid %d %s %s: no option" % (pid, p.net, p.layer))
            return None
        opts.sort(key=lambda o: o[0])
        d, kind, data = opts[0]
        if kind == "evict_crossed":
            TR.restore(data[0])
            self.evicted = data[1]
        else:
            TR.insert(p, data)
            self.evicted.add(pid)
        self.log("evict crossing pid %d %s %s: %s (%+.3f mm)" % (pid, p.net, p.layer, kind, d))
        return kind

    def repair(self, rounds=12, t0=None, stall=3, crossings=True):
        t0 = t0 or time.time()
        TR = self.TR
        best = None
        for rnd in range(rounds):
            for pid in (self.unrouted() if crossings else ()):
                if not self.chain_insert(pid):
                    self.place_blocked(pid)
            ov = self.over()
            un = self.unrouted()
            exc = sum(x[2] for x in ov)
            self.stats.append(dict(round=rnd, over=len(ov), excess=round(exc, 4), unrouted=len(un),
                                   evicted=len(self.evicted), secs=round(time.time() - t0)))
            self.log("evict round %d: %d over-capacity links (excess %.4f mm), %d blocked, %d evicted so far, "
                     "chord crossings %d" % (rnd, len(ov), exc, len(un), len(self.evicted), TR.check_planar()))
            score = (len(un), len(ov), round(exc, 4))
            if best is None or score < best[0]:
                best = (score, TR.snapshot(), set(self.evicted), rnd)
            if not ov and not un:
                break
            if rnd - best[3] >= stall:
                break
            if not ov:
                continue
            chosen, alts, info = self.knapsack(ov)
            self.stats[-1].update(knapsack=info)
            self.log("evict knapsack: %s" % info)
            for L, lid, ex, nets in ov:
                ln = TR.G[L].links[lid]
                self.log("   over %s link %d %s / %s d0 %.4f excess %.4f nets %s"
                         % (L, lid, self.T.describe(ln.fa), self.T.describe(ln.fb), ln.d0, ex, nets))
            for q in chosen:
                self.log("   evict pid %d %s %s detour %.3f mm (%s)" % (q, self.paths[q].net, self.paths[q].layer,
                                                                       alts[q][0], alts[q][2]))
            if not chosen:
                break
            self.reroute(chosen, {q: alts[q][3] for q in chosen}, max_priced=self.max_priced)
        if best is not None and best[3] != self.stats[-1]["round"]:
            TR.restore(best[1])
            self.evicted = best[2]
            self.log("evict: keep round %d" % best[3])
        return self.stats

    def finish(self, rounds=40, t0=None, ring=0, conflicts_only=True):
        """last resort: local PathFinder (toporoute.negotiate, crossings negotiated too) over the blocked paths, the
        paths their crossing-mode routes cross and the through paths of the over-full links (+ `ring` levels of paths
        sharing a link with them; conflicts_only=False adds every evicted path), everything else fixed.  Kept only if
        (blocked, over-full links, excess) improves."""
        TR = self.TR
        sub = set(self.unrouted())
        if not conflicts_only:
            sub |= set(self.evicted)
        for q in list(sub):
            for mode in ("price", "free"):
                r, c = self._search(self.paths[q], mode, xpen=5.0)
                if r is not None:
                    sub |= {k[0] for k in r[1]}
                    break
        for L, lid, ex, nets in self.over():
            sub |= set(self._through_pids(L, lid))
        for _ in range(ring):
            add = set()
            for q in sub:
                for x in self.path_links(q):
                    add |= set(self._through_pids(*x))
            sub |= add
        sub = sorted(sub)
        ov = self.over()
        before = (len(self.unrouted()), len(ov), round(sum(x[2] for x in ov), 4))
        snap, ev0 = TR.snapshot(), set(self.evicted)
        self.log("evict finish: local negotiation over %d paths, before %s" % (len(sub), before))
        TR.hist = {}
        TR._req_cache.clear()
        st = TR.negotiate(rounds=rounds, order=sub, t0=t0)
        TR.pres = 0.0
        TR.hist = {}
        TR._req_cache.clear()
        ov = self.over()
        after = (len(self.unrouted()), len(ov), round(sum(x[2] for x in ov), 4))
        if after < before:
            self.evicted |= set(sub)
            self.log("evict finish: kept %s" % (after,))
        else:
            TR.restore(snap)
            self.evicted = ev0
            self.log("evict finish: not kept %s" % (after,))
        return dict(paths=len(sub), before=before, after=after, kept=after < before, rounds=len(st))

    def signature(self):
        """rubber.Sig of the repaired sketch; a path the sketch could not hold (no terminal feature, or still blocked)
        keeps its input crossings"""
        sig = self.TR.signature()
        kept = 0
        for p in self.paths:
            if p.pid not in self.TR.route:
                p.cr, p.x0, p.x1 = self.orig_cr[p.pid]
                kept += 1
        if kept:
            sig = rubber.Sig(self.T, self.paths, sig.edges)
        return sig

    def changed(self):
        return set(self.evicted) | set(self.deviated) | set(self.forced)

    def signature_hybrid(self):
        """the input signature for every path the repair did not move (its exact input crossings, all fine edges, input
        positions), the sketch's crossings for the moved ones, each placed on its edges between its unmoved neighbours'
        input positions in the sketch order (so the orders on every edge stay consistent)"""
        TR = self.TR
        TR.signature()                                   # p.cr of every routed path from the sketch
        moved = {q for q in self.changed() if q in TR.route}
        for p in self.paths:
            if p.pid not in moved:
                p.cr, p.x0, p.x1 = self.orig_cr[p.pid]
        for q in sorted(moved):
            p = self.paths[q]
            G = TR.G[p.layer]
            E = G.E
            out = []
            for e, s, la in p.cr:
                li = G.edge_link.get(int(e))
                if li is None:
                    out.append((e, s, la))
                    continue
                ln = G.links[li[0]]
                lst = ln.edge_list(li[1])
                fwd = int(E.fa[e]) == ln.fa
                le = float(E.len[e])
                # positions along the link order (A side -> B side), in edge coordinates s
                known = []
                for i, key in enumerate(lst):
                    if key[0] in moved:
                        continue
                    so = self.orig[key[0]].get(int(e))
                    if so is not None:
                        known.append((i, so if fwd else le - so))
                mine = [i for i, key in enumerate(lst) if key[0] == q]
                c = mine[0] if mine else None
                if c is None:
                    out.append((e, s, la))
                    continue
                lo = max([(i, t) for i, t in known if i < c], default=(-1, 0.0))
                hi = min([(i, t) for i, t in known if i > c], default=(len(lst), le))
                t = lo[1] + (hi[1] - lo[1]) * (c - lo[0]) / float(hi[0] - lo[0])
                out.append((e, float(t if fwd else le - t), la))
            p.cr = out
        return rubber.Sig(self.T, self.paths, TR.edges)




# ---------------------------------------------------------------------------------------------- checks
def inversions(sig):
    """topological crossings of a signature: pairs of paths (different nets) that swap sides between consecutive
    crossed edges (i003_scripts/sigdiag.py's measure)"""
    paths = sig.paths
    inv = 0
    pairs = collections.Counter()
    for L, od in sig.order.items():
        idx = {}
        for e, lst in od.items():
            for i, (p, k) in enumerate(lst):
                idx[(p, k)] = i
        for p in [P for P in paths if P.layer == L]:
            for k in range(len(p.cr) - 1):
                e1, e2 = p.cr[k][0], p.cr[k + 1][0]
                a1 = {q: (j, i) for i, (q, j) in enumerate(od[e1])}
                for i2, (q, j2) in enumerate(od[e2]):
                    if q == p.pid or q not in a1 or paths[q].net == p.net:
                        continue
                    j1, i1 = a1[q]
                    if j2 != j1 + 1 and j2 != j1 - 1:
                        continue
                    s1 = (i1 < idx[(p.pid, k)]) == p.cr[k][2]
                    s2 = (i2 < idx[(p.pid, k + 1)]) == p.cr[k + 1][2]
                    if s1 != s2:
                        inv += 1
                        pairs[(p.net, paths[q].net)] += 1
    return inv, pairs
