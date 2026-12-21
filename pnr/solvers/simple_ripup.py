"""I027 / A25: radically simple gridless rip-up-and-reroute (WindowBench solver).

No lattice, no negotiation, no repair stages; copper is never placed illegally:

  1. queue = the window nets, small span first (A25's order).
  2. pass 1 routes every net once without rip-up (= gridless_seq in this order); then the failed nets are queued
     and step 3 applies.  Pop a net, route it with the gridless engine (exactroute.connect, hard against the fixed copper and every window
     net already routed, confined to the region).  Success: keep it.
  3. failure: BLOCKER SEARCH (trick 1) - route it again with the routed window nets *soft* (a corridor cost
     SOFT * (1 + rips of that net), fixed copper still hard).  The nets whose copper that path would hit are the
     cheapest blocker set the engine finds; rip them, route the failed net hard (or keep the soft path if it is
     legal against what remains), and put the ripped nets at the queue's front (they re-route around it next).
  3b. NODE SEEDING: a net that fails even then gets tiny soft disks (cost ~0) on a SEED_STEP grid over the region
     for all its later routes - their vertices become graph nodes (the tangent graph can miss a zero-slack via
     spot, e.g. test board L /mag/INT; gridless_neg finds it only through its history regions' vertices).
  4. HISTORY + TABU (trick 2): every rip stamps a history cost HIST around the contested spot that all later
     routes pay (PathFinder's history: without it A-rips-B-rips-A cycles until the tabu stops it); a net ripped
     RIP_MAX times is frozen (hard, never ripped again); a net that fails with every rippable net soft is
     unroutable here and is dropped (re-queued once at the end if something changed).
  5. keep-best by the judge's unconnected count (pull.net_islands per net; all placements are legal, so violations
     stay 0 by construction).

Window plumbing (not part of the idea): the region confinement carves the net's own border pads only inside the
region, and a path end at an own pad centre outside the region is cut back to the region border inside that pad.
"""
import collections, math, os, sys, time

import numpy as np

import shapely
from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wb  # noqa: E402
from solvers import baseline  # noqa: E402
from solvers.baseline import _net_span  # noqa: E402

SOFT = 4.0          # corridor penalty per mm of another routed window net (times 1 + its rip count)
HIST = 2.0          # history cost per mm added at each rip's contested spot, for every later route (PathFinder history)
SEED_STEP = 0.3     # node seeding grid (mm) for a net the tangent graph cannot route even with every net soft
RIP_MAX = 6         # rips per net before it is frozen (tabu on rip-up cycles)
STEPS_MAX = 400     # queue pops
LOG = print if os.environ.get("I027_LOG") else None


class _Confined:
    """win proxy whose hard_confine carves the net's own border pads only where a track centreline stays inside
    the region (wb.Window.hard_confine carves pad + w + 0.05 mm, which lets a path run outside the region through
    its own pad: out_mm > 0)."""

    def __init__(self, win):
        self._w = win
        self._c = {}

    def __getattr__(self, k):
        return getattr(self._w, k)

    def hard_confine(self, w, net=None):
        key = (round(w, 6), net)
        if key not in self._c:
            win = self._w
            g = win.R.g
            G = shapely.box(*g.outline.bounds).buffer(5.0, join_style=2).difference(win.region)
            if net is not None:
                own = [p["poly"].buffer(w + 0.05) for p in g.pads if p["net"] == net and p["kind"] != "npth"
                       and p["poly"].intersects(win.region)]
                if own:
                    G = G.difference(shapely.union_all(own).intersection(win.region.buffer(w / 2 + 1e-6)))
            self._c[key] = [(G, w / 2, [li]) for li in range(len(g.layers))]
        return self._c[key]


def _trim_out(win, n, segs):
    """a path may end at an own pad centre outside the region (the engine adds the net's own pads back to the free
    space): cut the part outside the region where it lies inside that pad (the cut end stays in the pad, so the
    joint is unchanged)."""
    reg = win.region
    pads = None
    out = []
    for s in segs:
        G = wb.seg_geom(s)
        if reg.buffer(1e-6).covers(G):
            out.append(s); continue
        if pads is None:
            pads = [p["poly"].buffer(-1e-4) for p in win.R.g.pads if p["net"] == n and p["poly"].intersects(reg)]
        a, b = Point(s["a"]), Point(s["b"])
        ina, inb = reg.covers(a), reg.covers(b)
        if not ina and not inb:
            if any(P.covers(a) and P.covers(b) for P in pads):
                continue                      # wholly outside, inside the pad: drop
            out.append(s); continue
        o, i = (a, b) if not ina else (b, a)
        part = G.intersection(reg)
        if part.geom_type != "LineString" or part.is_empty:
            out.append(s); continue
        e = min((Point(q) for q in part.coords), key=lambda q: q.distance(o))
        P = [P for P in pads if P.covers(o) and P.covers(e)]
        if not P:
            out.append(s); continue
        t = dict(s)
        if not ina:
            t["a"] = [round(e.x, 6), round(e.y, 6)]
        else:
            t["b"] = [round(e.x, 6), round(e.y, 6)]
        out.append(t)
    return out


def _geoms(segs, vias):
    out = []
    for s in segs:
        a, b = tuple(s["a"]), tuple(s["b"])
        out.append((s["layer"], LineString([a, b]) if a != b else Point(a), s["w"] / 2, None))
    for v in vias:
        out.append((None, Point(v["x"], v["y"]), v["d"] / 2, v["drill"] / 2))
    return out


def _conflict_items(R, n, cn, m, cm):
    """the items of copper cn (net n) that violate clearance (or hole-to-hole) against copper cm (net m)."""
    cl = max(R.clr(n), R.clr(m))
    gm = _geoms(*cm)
    out = []
    if not gm:
        return out
    for la, Ga, ra, ha in _geoms(*cn):
        for lb, Gb, rb, hb in gm:
            if la is not None and lb is not None and la != lb:
                continue
            d = Ga.distance(Gb)
            if d < ra + rb + cl - 1e-6 or (ha is not None and hb is not None and d < ha + hb + R.H2H - 1e-6):
                out.append((la, Ga, ra)); break
    return out


def _conflict(R, n, cn, m, cm):
    return bool(_conflict_items(R, n, cn, m, cm))


def solve(win, budget_s, order="small", record=None, init=None, hist0=None):
    """record(net, path, paths): optional callback after every placement (I012 follow-up: legal states as MILP
    columns); init: {net: (segs, vias)} mutually legal routes placed first (pass 1 skips them); hist0: a history
    list shared with the caller (extended in place)."""
    import exactroute as X
    t0 = time.time()
    R = win.R
    work = X.Work()
    base = win.fixed_copy()
    cwin = _Confined(win)
    span = {n: _net_span(win, n) for n in win.nets}
    nets = sorted(win.nets, key=lambda n: ((span[n] if order == "small" else -span[n]), n))
    paths = dict(init or {})         # routed window nets: (segs, vias)
    rips = collections.Counter()
    dead = set()
    q = collections.deque(nets)
    import pull
    tg = win.target()
    fs = {n: [x for x in base["segments"] if x["net"] == n] for n in nets}
    fv = {n: [x for x in base["vias"] if x["net"] == n] for n in nets}
    unc_cache = {}

    def unconn(n):
        """the judge's unconnected count of net n in its current state (cached per path object)."""
        p = paths.get(n)
        c = unc_cache.get(n)
        if c is None or c[0] is not p:
            sg, vs = (fs[n] + p[0], fv[n] + p[1]) if p else (fs[n], fv[n])
            c = unc_cache[n] = (p, max(0, pull.net_islands(R, n, sg, vs) - tg[n]))
        return c[1]
    stats = collections.Counter()

    def cur_with(excl=()):
        c = dict(segments=list(base["segments"]), vias=list(base["vias"]))
        for m in nets:
            if m in paths and m not in excl:
                c["segments"] += paths[m][0]; c["vias"] += paths[m][1]
        return c

    hist = hist0 if hist0 is not None else []   # (layer | None, a, b, D, pen) around contested spots
    wmax = max(win.widths.values())

    x0, y0, x1, y1 = win.region.bounds
    seeds = [(None, (round(x, 4), round(y, 4)), (round(x, 4), round(y, 4)), 0.01, 1e-3)
             for x in np.arange(x0, x1, SEED_STEP) for y in np.arange(y0, y1, SEED_STEP)]
    seeded = set()

    def route(n, cur, soft=()):
        k0, v0 = len(cur["segments"]), len(cur["vias"])
        if baseline._connect(cwin, cur, n, work, soft=list(soft) + hist + (seeds if n in seeded else [])) is True:
            return _trim_out(win, n, cur["segments"][k0:]), cur["vias"][v0:]
        return None

    steps = 0
    retried = False
    best = ((sum(unconn(m) for m in nets), -len(paths)), dict(paths))
    phase1, later = True, []         # pass 1: plain sequential (no rip-up), so keep-best never starts below it
    while True:
        if not q and phase1:
            phase1 = False
            q.extend(later)
            continue
        if not q:
            # one more pass over the dropped nets if the board changed since they were dropped
            if dead and not retried:
                retried = True
                q.extend(sorted(dead, key=lambda n: nets.index(n))); dead.clear()
                continue
            break
        if time.time() - t0 > budget_s or steps >= STEPS_MAX:
            stats["stopped"] += 1
            break
        steps += 1
        n = q.popleft()
        if n in paths:
            continue
        ts = time.time()
        p = route(n, cur_with())
        if p is not None:
            paths[n] = p; stats["direct"] += 1
            record and record(n, p, paths)
        elif phase1:
            later.append(n)
        else:
            # blocker search: rippable routed nets soft, frozen ones hard
            soft_nets = [m for m in nets if m in paths and rips[m] < RIP_MAX]
            cur = cur_with(excl=soft_nets)
            soft = []
            wn = win.widths[n]
            for m in soft_nets:
                cl = max(R.clr(n), R.clr(m)) + wn / 2 + win.widths[m] / 2
                pen = SOFT * (1 + rips[m])
                soft += [(s["layer"], s["a"], s["b"], cl, pen) for s in paths[m][0]]
                soft += [(None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + cl - win.widths[m] / 2, pen)
                         for v in paths[m][1]]
            ps = route(n, cur, soft=soft)
            if ps is None and n not in seeded:
                seeded.add(n); stats["seeded"] += 1
                ps = route(n, cur, soft=soft)
            if ps is None:
                dead.add(n); stats["n_dead"] += 1
            else:
                blockers = []
                for m in soft_nets:
                    ci = _conflict_items(R, n, ps, m, paths[m])
                    if ci:
                        blockers.append(m)
                        for la, G, ra in ci:
                            c = list(G.coords)
                            hist.append((la, c[0], c[-1], ra + R.CLR_MAX + wmax / 2, HIST))
                for m in blockers:
                    del paths[m]; rips[m] += 1
                stats["ripped"] += len(blockers)
                p = route(n, cur_with())
                if p is None and all(not _conflict(R, n, ps, m, paths[m]) for m in paths):
                    p = ps; stats["soft_kept"] += 1
                if p is not None:
                    paths[n] = p
                    record and record(n, p, paths)
                else:
                    q.append(n)          # should not happen; try again later
                    stats["requeue_self"] += 1
                for m in sorted(blockers, key=lambda m: nets.index(m), reverse=True):
                    q.appendleft(m)
                if blockers:
                    retried = False
        LOG and LOG("%6.1fs %-24s %s routed %d/%d rips %s q %s" % (time.time() - t0, n[:24], "ok" if n in paths else
                    ("dead" if n in dead else "fail"), len(paths), len(nets), dict(rips), list(q)))
        key = (sum(unconn(m) for m in nets), -len(paths))
        if key < best[0]:
            best = (key, dict(paths))
    P = best[1]
    out = dict(segments=[s for m in nets if m in P for s in P[m][0]],
               vias=[v for m in nets if m in P for v in P[m][1]])
    return out, dict(unconn=best[0][0], routed=len(P), nets=len(nets), steps=steps, rips=dict(rips), dead=sorted(set(nets) - set(P)),
                     searches=work.searches, exp=work.exp, **stats)


def solve_big(win, budget_s):
    """variant: longest span first (gridless_seq's order)."""
    return solve(win, budget_s, order="big")
