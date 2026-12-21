"""plns.py - Pareto large-neighbourhood search on legal copper (ideas100 I070).  Opt-in qpolish pass `lns`.

  python pnr/qpolish.py <board> <route.json> <setup.json> <out_dir> --passes lns,lns --zone-guard [--lns-min m]
                        [--lns-seed k]

qpolish's reroute / conn / via passes are single-net greedy moves: a net is re-routed only where the other nets leave
room, so a via hop over a blocker, or a detour around one, stays.  This pass destroys a *set* of related nets and
repairs them together, keeps every result that is not Pareto-dominated, and walks the front with annealing.

One `lns` pass = one epoch of at most --lns-min minutes (the remaining qpolish budget caps it):

Destroy operators (the target is drawn with weight = its share of the quality score; the ALNS weights of the three
operators adapt to their success):
  viakill  a net that holds vias (hops first): every movable signal net near it is lifted, the target is routed at
           via cost 60 alone in that space, and the nets its new copper then collides with are the blockers
           (at most MAX_BLOCK); destroy set = target + blockers; repair = the target's via-free path first, then the
           blockers re-routed around it (exact raster / gridless engines, random mode and order)
  window   a box (radius 1 / 2 / 3 mm) around a defect of the target (a via, a bad corner / jog / entry, a squeezed
           segment); every movable net with copper in it (nearest first, at most MAX_WIN) is ripped whole and
           re-routed in a random order
  related  the target plus up to 3 movable nets that join the same footprints, ripped and re-routed together
Movable = qpolish's reroutable signal nets (not pour / zone nets, not diff pairs, one width) with at most MAX_PADS
pads.  Every repaired net is tidied (dangling trim), pulled tight and given qpolish's local window polish.

Acceptance: legality is hard - qpolish's per-move gate (geomcheck: no new violation near the change, no net gets
more islands, fill-model pour score does not grow) on every candidate that is kept.  The quality vector is qpolish's
polish score split into components (`COMPS`: via = hops + signal vias, length, shape = jogs / corners / bends /
non-octilinear, entry = side entries + badly aimed, squeeze, pair = uncoupled pair length), summed over nets.  A
candidate enters the archive when no member dominates it (eps 1e-3 per component); the walk moves to it when its
scalar sum drops, or by annealing (T from T0 to T1 over the epoch); with probability P_JUMP an iteration restarts
from a random archive member.  At the end of the epoch the front members are judged by the board's real Q
(compute.quality_score) and the best one with a polish score no worse than the start is returned as a move list, so
qpolish's per-pass gate (exact judge, pour guard, KiCad DRC with parity, --zone-guard) bisects it like any pass.
Widths never change.
"""
import collections, math, random, time

import shapely
from shapely.geometry import Point

import compute
import exactroute as X
import pull
import qpolish as QP

COMPS = ("via", "length", "shape", "entry", "squeeze", "pair")
MAX_BLOCK = 4
MAX_WIN = 5
MAX_PADS = 8
P_JUMP = 0.15
T0, T1 = 0.02, 0.002       # annealing temperature (score units), geometric over the epoch (test board Q ran at 0.08 -> 0.005)
EPS_DOM = 0.02          # per component (score units; one signal via is 1 / human vias): smaller changes are ties
ARCHIVE_MAX = 40
VIA_KILL_VC = 60.0
ZONE_LOSS_MM2 = 3.0     # per-move fill-model area loss allowed per zone fill (KiCad gate allows 5 mm2)
GATE_TRIES = 6          # front members (best Q first) checked by the board gate before the pick


def _w(Q, t, k):
    return compute.Q_WEIGHTS[k] * t.get(k, 0) / max(Q.HT.get(k, 0), 1.0) if k in Q.HT else 0.0


def comps_of(Q, t):
    """qpolish score_t split into the Pareto components (their sum is score_t)."""
    return dict(
        via=_w(Q, t, "hops") + _w(Q, t, "signal_vias"),
        length=_w(Q, t, "length"),
        shape=_w(Q, t, "jogs") + _w(Q, t, "c90") + _w(Q, t, "odd") + _w(Q, t, "acute")
        + QP.W_EXTRA["bends"] * t["bends"] / max(Q.Hbends, 1) + QP.W_NONOCTO_MM * t["nonocto_mm"],
        entry=_w(Q, t, "side_entries") + QP.W_EXTRA["bad_aim"] * t["bad_aim"] / max(Q.Hbad, 1),
        squeeze=QP.W_SQUEEZE * 2 * t.get("squeezed_mm", 0.0) / Q.Hsq,
        pair=_w(Q, t, "uncoupled_mm"))


class State:
    __slots__ = ("route", "moves", "units", "vec", "sid")

    def __init__(self, route, moves, units, vec, sid):
        self.route, self.moves, self.units, self.vec, self.sid = route, moves, units, vec, sid

    @property
    def total(self):
        return sum(self.vec.values())


def dominates(a, b, eps=EPS_DOM):
    """a dominates b (lower is better): no component worse by more than eps, at least one better by more than eps"""
    return all(a[k] <= b[k] + eps for k in COMPS) and any(a[k] < b[k] - eps for k in COMPS)


def same(a, b, eps=1e-4):
    return all(abs(a[k] - b[k]) <= eps for k in COMPS)


class LNS:
    def __init__(self, P, route, nets, modes, log, seed=0, zone_guard=True, pour_pen=0.0):
        self.P, self.Q, self.R, self.S, self.log = P, P.Q, P.R, P.S, log
        self.modes = list(modes)
        self.rng = random.Random(seed)
        self.allnets = sorted({s["net"] for s in route["segments"] if s["net"]})
        self.movable = []
        for n in nets:
            ws = {round(s["w"], 6) for s in route["segments"] if s["net"] == n}
            if len(ws) == 1 and n not in self.Q.partner and len(self.S.pads_of.get(n, [])) <= MAX_PADS:
                self.movable.append(n)
        self.mset = set(self.movable)
        self.fps = {n: {p.get("ref") or p.get("fp") or "" for p in self.S.pads_of.get(n, [])} for n in self.movable}
        # units: a net and its diff-pair partner score together (as qpolish's Quality.group)
        self.unit_of = {}
        for n in self.allnets:
            self.unit_of[n] = tuple(sorted(self.Q.group([n])))
        self.ops = dict(viakill=1.0, window=1.0, related=1.0)
        self.stat = collections.Counter()
        self.sid = 0
        self.pour_pen = pour_pen
        self.zsig0 = self.zone_sig(route) if zone_guard else None

    # ------------------------------------------------------------------ fill-model zone guard (per move)
    def zone_sig(self, route):
        """{(zone, layer): (fill pieces, mm2)} of the fill model's zone fills (the per-move proxy of qpolish's KiCad
        --zone-guard: a move may not split / drop / join a pour piece or lose > ZONE_LOSS_MM2 of a zone)."""
        import pourfix
        from scipy import ndimage
        if getattr(self, "_fmodel", None) is None:
            self._fmodel = pourfix.make_model(self.R, self.S.su)
        fr = pourfix.predict(self.R, self.S.su, route, self._fmodel)
        a1 = fr.raster.step ** 2
        out = {}
        for (k, l), (i0, j0, w) in sorted(fr.zone_fill.items()):
            n = ndimage.label(w)[1] if w.any() else 0
            out[(k, l)] = (n, float(w.sum()) * a1)
        return out

    def zone_ok(self, route):
        if self.zsig0 is None:
            return True, "ok"
        z = self.zone_sig(route)
        bad = [k for k in sorted(set(z) | set(self.zsig0))
               if z.get(k, (0, 0.0))[0] != self.zsig0.get(k, (0, 0.0))[0]
               or z.get(k, (0, 0.0))[1] < self.zsig0.get(k, (0, 0.0))[1] - ZONE_LOSS_MM2]
        if bad:
            return False, "fill-model zone pieces/area changed %s" % [
                (k, self.zsig0.get(k), tuple(round(x, 1) for x in z.get(k, (0, 0.0)))) for k in bad[:3]]
        return True, "ok"

    # ------------------------------------------------------------------ scoring
    def unit_vec(self, route, u):
        t = dict(self.Q.terms(route, list(u)), squeezed_mm=self.Q.squeezed_mm(route, set(u)))
        return comps_of(self.Q, t)

    def full_state(self, route, moves):
        units = {}
        for u in sorted(set(self.unit_of.values())):
            units[u] = self.unit_vec(route, u)
        vec = {k: sum(v[k] for v in units.values()) for k in COMPS}
        self.sid += 1
        return State(route, moves, units, vec, self.sid)

    def child(self, st, cand, nets, move):
        units = dict(st.units)
        # moved units, plus every unit with copper near the change (their squeeze term sees the moved copper)
        touch = {self.unit_of[n] for n in nets if n in self.unit_of}
        bx = X.changed_box(st.route, cand, nets)
        if bx is not None:
            B = shapely.box(*bx).buffer(1.2 * self.Q.clr + 0.5)
            for s in cand["segments"]:
                if s["net"] in self.unit_of and self.unit_of[s["net"]] not in touch and B.intersects(QP._geom(s)):
                    touch.add(self.unit_of[s["net"]])
        for u in touch:
            if u in units:
                units[u] = self.unit_vec(cand, u)
        vec = {k: sum(v[k] for v in units.values()) for k in COMPS}
        self.sid += 1
        return State(cand, st.moves + [move], units, vec, self.sid)

    # ------------------------------------------------------------------ geometry helpers
    def net_geoms(self, route, n):
        g = [QP._geom(s) for s in route["segments"] if s["net"] == n]
        g += [Point(v["x"], v["y"]) for v in route["vias"] if v["net"] == n]
        return g

    def near_nets(self, route, box, exclude=()):
        """movable nets with copper in box, nearest (to the box centre) first."""
        B = shapely.box(*box)
        c = B.centroid
        d = {}
        for s in route["segments"]:
            n = s["net"]
            if n in self.mset and n not in exclude:
                g = QP._geom(s)
                if B.intersects(g):
                    d[n] = min(d.get(n, 1e9), g.distance(c))
        for v in route["vias"]:
            n = v["net"]
            if n in self.mset and n not in exclude and B.contains(Point(v["x"], v["y"])):
                d[n] = min(d.get(n, 1e9), Point(v["x"], v["y"]).distance(c))
        return [n for _, n in sorted((v, n) for n, v in d.items())]

    def pad_box(self, n, grow):
        ps = self.S.pads_of[n]
        xs = [p["X"] for p in ps]; ys = [p["Y"] for p in ps]
        return (min(xs) - grow, min(ys) - grow, max(xs) + grow, max(ys) + grow)

    # ------------------------------------------------------------------ repair
    def route_net(self, t, n, w, mode, vc, penfn=None):
        """join net n (no copper of n in t, or kept pieces) on t -> new route or None.  penfn (pour_pen > 0): the
        raster engine with an extra cost per mm on cells inside a zone fill (pour-aware repair)."""
        if penfn is None:
            return self.P._reconnect(t, n, w, self.pad_box(n, 2.0), mode, vc)
        tg = QP.routable(self.R, t)       # I142 guard: no copper on non-grid layers (plane stubs)
        tt = dict(segments=list(tg["segments"]), vias=list(tg["vias"]))
        k0, v0 = len(tt["segments"]), len(tt["vias"])
        try:
            if X._connect_raster(self.R, tt, n, w, self.pad_box(n, 2.0), X.Work(), lambda s: None, vcost=vc,
                                 penfn=penfn) is not True:
                return None
        except MemoryError:
            return None
        cand = dict(segments=t["segments"] + [dict(s, w=w) for s in tt["segments"][k0:]], vias=t["vias"] + list(tt["vias"][v0:]))
        cand = self.P.tidy(cand, n)
        pull.pull(self.R, cand, log=lambda s: None, nets={n})
        return self.P.tidy(cand, n)

    def pour_penfn(self, base):
        """I070 opt-in pour-aware repair: cost pour_pen per mm on every cell that the fill model fills (any zone) on
        that layer for the copper before the destroy (`old`: its channels are not filled), so repairs prefer the
        channels the old copper used and pay for every new cut through a pour."""
        import numpy as np
        import pourfix
        if getattr(self, "_fmodel", None) is None:
            self._fmodel = pourfix.make_model(self.R, self.S.su)
        fr = pourfix.predict(self.R, self.S.su, base, self._fmodel)
        r = fr.raster
        layers = list(self.R.g.layers)
        U = {}
        for (k, l), (i0, j0, w) in fr.zone_fill.items():
            m = U.setdefault(l, np.zeros((r.ni, r.nj), bool))
            m[i0:i0 + w.shape[0], j0:j0 + w.shape[1]] |= w
        P = self.pour_pen

        def f(ras, G=None):
            out = np.zeros((ras.NL, ras.H, ras.W), np.float32)
            Xg, Yg = np.meshgrid(ras.xs, ras.ys)
            I = np.clip(np.floor((Yg - r.y0) / r.step).astype(np.int64), 0, r.ni - 1)
            J = np.clip(np.floor((Xg - r.x0) / r.step).astype(np.int64), 0, r.nj - 1)
            for li, l in enumerate(layers[:ras.NL]):
                if l in U:
                    out[li][U[l][I, J]] = P
            return out
        return f

    def repair(self, base, D, ws, order, first=None, old=None):
        """base: copper without D's nets (first: (net, segs, vias) already laid); route the rest of D in order."""
        t = base
        if first is not None:
            n0, ss, vv = first
            t = QP.replace_nets(t, {n0: (ss, vv)})
        penfn = self.pour_penfn(old if old is not None else t) if self.pour_pen > 0 else None
        for n in order:
            if first is not None and n == first[0]:
                continue
            ms = list(self.modes)
            self.rng.shuffle(ms)
            r = None
            for mode, vc in ms[:2]:
                r = self.route_net(t, n, ws[n], mode, vc, penfn=penfn)
                if r is not None:
                    break
            if r is None:
                self.stat["repair fail"] += 1
                return None
            t = r
        for n in sorted(D):
            t = self.P.tidy(t, n)
        pull.pull(self.R, t, log=lambda s: None, nets=set(D))
        for n in sorted(D):
            t = self.P.tidy(t, n)
        t, _ = self.P.pass_local(t, sorted(D), time.time() + 20)
        if any(len({round(s["w"], 6) for s in QP.net_items(t, n)[0]}) > 1 for n in D):
            return None
        return t

    def widths(self, route, D):
        ws = {}
        for n in D:
            ss = [s for s in route["segments"] if s["net"] == n]
            if not ss or len({round(s["w"], 6) for s in ss}) != 1:
                return None
            ws[n] = ss[0]["w"]
        return ws

    # ------------------------------------------------------------------ destroy operators
    def pick_target(self, st, key):
        """a movable net drawn with weight = its unit's component `key` (or total)"""
        cands = []
        for n in self.movable:
            v = st.units.get(self.unit_of[n])
            if v is None:
                continue
            s = v[key] if key else sum(v.values())
            if s > 1e-6:
                cands.append((n, s))
        if not cands:
            return None
        tot = sum(s for _, s in cands)
        x = self.rng.random() * tot
        for n, s in cands:
            x -= s
            if x <= 0:
                return n
        return cands[-1][0]

    def op_viakill(self, st):
        route = st.route
        n = self.pick_target(st, "via")
        if n is None:
            return None
        segs, vias = QP.net_items(route, n)
        if not vias:
            return None
        ws = self.widths(route, [n])
        if ws is None:
            return None
        box = self.pad_box(n, 1.0)
        lift = set(self.near_nets(route, box, exclude=(n,)))
        t_free = dict(segments=[s for s in route["segments"] if s["net"] != n and s["net"] not in lift],
                      vias=[v for v in route["vias"] if v["net"] != n and v["net"] not in lift])
        mode = self.rng.choice(("raster", "gridless"))
        r = self.route_net(t_free, n, ws[n], mode, VIA_KILL_VC)
        if r is None:
            self.stat["viakill no path"] += 1
            return None
        ns, nv = QP.net_items(r, n)
        if len(nv) >= len(vias):
            self.stat["viakill via kept"] += 1
            return None
        probe = QP.replace_nets(route, {n: (ns, nv)})
        bx = X.changed_box(route, probe, [n])
        blk = set()
        for v in X.local_check(self.R, probe, [n], bx):
            for m in v[:2]:
                if m and m != n:
                    blk.add(m)
        if not blk <= self.mset or len(blk) > MAX_BLOCK:
            self.stat["viakill blockers %s" % ("fixed" if not blk <= self.mset else "many")] += 1
            return None
        D = [n] + sorted(blk)
        ws = self.widths(route, D)
        if ws is None:
            return None
        base = dict(segments=[s for s in route["segments"] if s["net"] not in D],
                    vias=[v for v in route["vias"] if v["net"] not in D])
        order = sorted(blk)
        self.rng.shuffle(order)
        cand = self.repair(base, D, ws, order, first=(n, ns, nv), old=route)
        return cand, D, "viakill %s (%s) %s" % (n, ",".join(order), mode)

    def op_window(self, st):
        route = st.route
        n = self.pick_target(st, None)
        if n is None:
            return None
        pts = [(v["x"], v["y"]) for v in route["vias"] if v["net"] == n]
        for (L, a, b) in self.P.defects(route, n):
            pts.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        if not pts:
            ss = [s for s in route["segments"] if s["net"] == n]
            if not ss:
                return None
            s = self.rng.choice(ss)
            pts = [((s["a"][0] + s["b"][0]) / 2, (s["a"][1] + s["b"][1]) / 2)]
        c = self.rng.choice(sorted(pts))
        r = self.rng.choice((1.0, 2.0, 3.0))
        box = (c[0] - r, c[1] - r, c[0] + r, c[1] + r)
        D = self.near_nets(route, box)[:MAX_WIN]
        if n not in D:
            D = [n] + D[:MAX_WIN - 1]
        if len(D) < 2:
            self.stat["window single"] += 1
            return None
        ws = self.widths(route, D)
        if ws is None:
            return None
        base = dict(segments=[s for s in route["segments"] if s["net"] not in D],
                    vias=[v for v in route["vias"] if v["net"] not in D])
        order = list(D)
        self.rng.shuffle(order)
        cand = self.repair(base, D, ws, order, old=route)
        return cand, D, "window r%g (%s)" % (r, ",".join(order))

    def op_related(self, st):
        route = st.route
        n = self.pick_target(st, None)
        if n is None:
            return None
        rel = [m for m in self.movable if m != n and self.fps[m] & self.fps[n]]
        if not rel:
            self.stat["related none"] += 1
            return None
        self.rng.shuffle(rel)
        D = [n] + sorted(rel[:self.rng.choice((1, 2, 3))])
        ws = self.widths(route, D)
        if ws is None:
            return None
        base = dict(segments=[s for s in route["segments"] if s["net"] not in D],
                    vias=[v for v in route["vias"] if v["net"] not in D])
        order = list(D)
        self.rng.shuffle(order)
        cand = self.repair(base, D, ws, order, old=route)
        return cand, D, "related (%s)" % ",".join(order)

    # ------------------------------------------------------------------ the search
    def pick_op(self):
        tot = sum(self.ops.values())
        x = self.rng.random() * tot
        for k in sorted(self.ops):
            x -= self.ops[k]
            if x <= 0:
                return k
        return sorted(self.ops)[-1]

    def run(self, route, deadline, max_iter=100000):
        t_start = time.time()
        span = max(deadline - t_start, 1.0)
        start = self.full_state(route, [])
        archive = [start]
        cur = start
        best_tot = start.total
        it = 0
        self.log("  lns: %d movable nets, start vector %s (sum %.3f)" % (
            len(self.movable), {k: round(v, 3) for k, v in start.vec.items()}, start.total))
        seen = set()
        while time.time() < deadline and it < max_iter:
            it += 1
            frac = min((time.time() - t_start) / span, 1.0)
            T = T0 * (T1 / T0) ** frac
            if len(archive) > 1 and self.rng.random() < P_JUMP:
                cur = self.rng.choice(archive)
            op = self.pick_op()
            t0 = time.time()
            try:
                res = getattr(self, "op_" + op)(cur)
            except MemoryError:
                res = None
            self.stat[op + " tried"] += 1
            if res is None or res[0] is None:
                self.stat[op + " no candidate"] += 1
                self.ops[op] = max(0.2, self.ops[op] * 0.97)
                continue
            cand, D, why = res
            key = (cur.sid, why)
            if key in seen:
                continue
            seen.add(key)
            delta = {n: QP.net_items(cand, n) for n in D}
            move = dict(kind="lns-" + op, nets=list(D), why=why, delta=delta)
            ch = self.child(cur, cand, D, move)
            dtot = ch.total - cur.total
            if same(ch.vec, cur.vec):
                self.stat[op + " no change"] += 1
                continue
            dom_arch = any(dominates(a.vec, ch.vec) or same(a.vec, ch.vec) for a in archive)
            anneal = dtot < -1e-4 or self.rng.random() < math.exp(-max(dtot, 0.0) / T)
            if dom_arch and not anneal:
                self.stat[op + " dominated"] += 1
                self.ops[op] = max(0.2, self.ops[op] * 0.97)
                continue
            ok, lw = self.P.legal_delta(cur.route, cand, D)
            if ok:
                ok, lw = self.zone_ok(cand)
            if not ok:
                self.stat[op + " illegal"] += 1
                self.log("    %s: %+.4f but %s" % (why, dtot, lw))
                continue
            move["gain"] = round(-dtot, 5)
            if not dom_arch:
                archive = [a for a in archive if not dominates(ch.vec, a.vec)] + [ch]
                if len(archive) > ARCHIVE_MAX:
                    archive.remove(max((a for a in archive if a is not start), key=lambda a: a.total))
                self.stat[op + " front"] += 1
            parent = cur
            if anneal:
                cur = ch
                self.stat[op + " walk"] += 1
            if ch.total < best_tot - 1e-4:
                best_tot = ch.total
                self.ops[op] += 1.0
                self.stat[op + " best"] += 1
            self.log("    it %d %s: sum %.4f -> %.4f (%s) front %d %s%s (%.0fs)" % (
                it, why, parent.total, ch.total, vec_delta(ch, parent), len(archive),
                "F" if not dom_arch else "", "W" if anneal else "", time.time() - t0))
        self.archive, self.start, self.iters = archive, start, it
        return archive


def vec_delta(ch, parent):
    return " ".join("%s %+.3f" % (k, ch.vec[k] - parent.vec[k]) for k in COMPS if abs(ch.vec[k] - parent.vec[k]) > 1e-4)


def pick_front(L, archive, start, board_q, log, gate_fn=None):
    """the front member with the lowest real Q (+ squeeze component) whose polish sum is no worse than the start's (and, with gate_fn, that
    passes the board gate: exact judge, pour guard, KiCad DRC with parity, zone guard)."""
    rows = []
    for a in archive:               # exact vectors (every unit re-scored) before the pick
        ex = L.full_state(a.route, a.moves)
        a.units, a.vec = ex.units, ex.vec
        q = board_q(a.route)
        rows.append((q, a.total, a.sid, a))
        log("  front member %d: %d moves, Q %.3f, polish %.3f %s" % (
            a.sid, len(a.moves), q, a.total, {k: round(v, 3) for k, v in a.vec.items()}))
    ok = [r for r in rows if r[1] <= start.total + 1e-6]
    if not any(r[3] is start for r in ok):          # the start copper (no move) is always a candidate
        ok.append((board_q(start.route), start.total, start.sid, start))
    # rank by real Q plus the squeeze component (Q has no clearance term; without it the pick trades a little Q for
    # a lot of squeezed copper - test board Q, first run)
    ok.sort(key=lambda r: (r[0] + r[3].vec["squeeze"], r[1], r[2]))
    if gate_fn is not None:
        for r in ok[:GATE_TRIES]:
            if r[3] is start:
                break
            g, why = gate_fn(r[3].route)
            log("  front member %d (Q %.3f): gate %s %s" % (r[2], r[0], "OK" if g else "FAIL", why))
            if g:
                return r[3], r[0], rows
        st = [r for r in ok if r[3] is start][0]
        return start, st[0], rows
    return ok[0][3], ok[0][0], rows


def pass_lns(P, route, nets, modes, deadline, log, board_q, seed=0, gate_fn=None, zone_guard=True, pour_pen=0.0):
    L = LNS(P, route, nets, modes, log, seed=seed, zone_guard=zone_guard, pour_pen=pour_pen)
    tee0, P.tee_split = P.tee_split, True       # I070b: repairs' tidy never splits a net at a T joint
    k0 = (P.stat["tidy tee split"], P.stat["tidy tee split failed"])
    try:
        archive = L.run(route, deadline)
    finally:
        P.tee_split = tee0
    log("  lns tidy tee splits: %d fixed, %d failed" % (
        P.stat["tidy tee split"] - k0[0], P.stat["tidy tee split failed"] - k0[1]))
    best, q, rows = pick_front(L, archive, L.start, board_q, log, gate_fn=gate_fn)
    log("  lns: %d iterations, front %d, picked member %d (Q %.3f, polish %.3f -> %.3f), ops %s" % (
        L.iters, len(archive), best.sid, q, L.start.total, best.total, {k: round(v, 2) for k, v in L.ops.items()}))
    log("  lns stats %s" % dict(sorted(L.stat.items())))
    P.lns_info = getattr(P, "lns_info", []) + [dict(
        iters=L.iters, front=len(archive), picked=best.sid, picked_Q=q, start_sum=round(L.start.total, 4),
        picked_sum=round(best.total, 4), front_rows=[dict(sid=r[2], Q=r[0], polish=round(r[1], 4), moves=len(r[3].moves),
                                                         vec={k: round(v, 4) for k, v in r[3].vec.items()}) for r in rows],
        ops=dict(L.ops), stat=dict(L.stat), kinds=[m["why"] for m in best.moves])]
    return best.route, list(best.moves)
