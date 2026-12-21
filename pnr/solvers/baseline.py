"""Baseline WindowBench solvers (ideas100 A32): thin adapters over the existing engines.

  solve_ref           the window's ripped copper (what the source board had there)
  solve_empty         no copper
  solve_gridless_seq  pnr/gridless.py via exactroute.connect (exact_engine gridless, exact_space kicad): window nets
                      one by one (longest span first), every other copper item hard, confined to the region
  solve_gridless_neg  gridless_seq, then exact PathFinder rounds among the window nets in violation (other window
                      nets soft with a growing present cost + history at violation points; the
                      exactroute.negotiate / relaxed pass-2 scheme), keep-best by (unconnected, violations)
  solve_lattice       the lattice router (pnr/router.py, the window setup's lattice and knobs): R.nets = the window
                      nets, terminals = their pads in the region + one terminal per fixed-copper island at the ports,
                      every fixed item a hard lattice block (lko.py's stamps), cells outside the region blocked;
                      PathFinder negotiation (Router.run), export.export, short joins to the exact port points
"""
import collections, math, os, sys, time
import numpy as np
import shapely
from shapely.geometry import Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wb  # noqa: E402


def _net_span(win, n):
    import exactroute as X
    pts = [(p["X"], p["Y"]) for p in X.net_pads(win.R, n) if win.region.intersects(p["poly"])]
    pts += [(q["x"], q["y"]) for q in win.ports if q["net"] == n]
    if len(pts) < 2:
        return 0.0
    xs, ys = zip(*pts)
    return (max(xs) - min(xs)) + (max(ys) - min(ys))


def order_nets(win):
    return sorted(win.nets, key=lambda n: (-_net_span(win, n), n))


def _new(cur, n0s, n0v):
    return dict(segments=cur["segments"][n0s:], vias=cur["vias"][n0v:])


def solve_ref(win, budget_s):
    return win.ref


def solve_empty(win, budget_s):
    return dict(segments=[], vias=[])


# ---------------------------------------------------------------------------------------------- gridless
def _connect(win, cur, n, work, soft=(), cache=None):
    """exactroute.connect (gridless) of net n in cur, confined to the region.  gridless.connect only joins islands
    that hold a pad; a window cut can leave pad-less pieces (a track that leaves the window and comes back, with a
    via) that the judge counts: those touching the region get a sentinel pad (no layers: no join point of its own,
    the piece's own track / via points are used)."""
    import exactroute as X
    w = win.widths[n]
    isl0 = X.islands

    def islands(R, net, segs, vias):
        out = isl0(R, net, segs, vias)
        if net == n:
            for I in out:
                if not I.pads and (I.segs or I.vias):
                    gs = [wb.seg_geom(s) for s in I.segs] + [Point(v["x"], v["y"]) for v in I.vias]
                    if any(G.intersects(win.region) for G in gs):
                        G0 = gs[0].representative_point() if not gs[0].is_empty else gs[0]
                        I.pads = [dict(poly=G0, X=G0.x, Y=G0.y, layers=[], net=net, kind="sentinel")]
        return out
    X.islands = islands
    try:
        return X.connect(win.R, cur, n, w, win.rect, work, lambda s: None, soft=soft, cache=cache,
                         hard=win.hard_confine(w, n))
    finally:
        X.islands = isl0


def solve_gridless_seq(win, budget_s):
    import exactroute as X
    t0 = time.time()
    cur = win.fixed_copy()
    n0s, n0v = len(cur["segments"]), len(cur["vias"])
    work = X.Work()
    failed, skipped = [], []
    for n in order_nets(win):
        if time.time() - t0 > budget_s:
            skipped.append(n); continue
        if _connect(win, cur, n, work) is not True:
            failed.append(n)
    return _new(cur, n0s, n0v), dict(failed=failed, skipped=skipped, searches=work.searches, exp=work.exp)


NEG_PRES0, NEG_PRES_MUL, NEG_HIST, NEG_ROUNDS, NEG_STALL = 1.0, 1.8, 1.5, 12, 3


def solve_gridless_neg(win, budget_s):
    import exactroute as X
    t0 = time.time()
    R = win.R
    work = X.Work()
    paths = {}
    failed = set()
    base = win.fixed_copy()
    # round 0: sequential, each net against the fixed copper and the nets already routed (hard)
    cur = win.fixed_copy()
    for n in order_nets(win):
        k0, v0 = len(cur["segments"]), len(cur["vias"])
        if _connect(win, cur, n, work) is True:
            paths[n] = (cur["segments"][k0:], cur["vias"][v0:])
        else:
            failed.add(n); paths[n] = ([], [])

    def copper():
        return dict(segments=[s for n in win.nets for s in paths[n][0]], vias=[v for n in win.nets for v in paths[n][1]])
    sc = wb.judge(win, copper())
    best = ((sc["unconn"], sc["viol"]), copper(), 0)
    hist = []
    pres = NEG_PRES0
    wmax = max(win.widths.values())
    rounds = 0
    for it in range(1, NEG_ROUNDS + 1):
        if (sc["viol"] == 0 and not failed) or time.time() - t0 > budget_s or it - best[2] > NEG_STALL:
            break
        rounds = it
        bad = sorted({n for n, r in sc["nets"].items() if r["viol"] or r["islands"] > r["target"]} | failed)
        for v in sc["viol_pts"]:
            hist.append((v[2], (v[3], v[4]), (v[3], v[4]), wmax + R.CLR_MAX, NEG_HIST * it))
        for n in bad:
            if time.time() - t0 > budget_s:
                break
            soft = list(hist)
            for m in win.nets:
                if m == n:
                    continue
                cl = max(R.clr(n), R.clr(m)) + win.widths[n] / 2 + win.widths[m] / 2
                soft += [(s["layer"], s["a"], s["b"], cl, pres) for s in paths[m][0]]
                soft += [(None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + cl - win.widths[m] / 2, pres)
                         for v in paths[m][1]]
            tmp = dict(segments=list(base["segments"]), vias=list(base["vias"]))
            k0, v0 = len(tmp["segments"]), len(tmp["vias"])
            if _connect(win, tmp, n, work, soft=soft) is True:
                paths[n] = (tmp["segments"][k0:], tmp["vias"][v0:]); failed.discard(n)
            else:
                failed.add(n)
        sc = wb.judge(win, copper())
        key = (sc["unconn"], sc["viol"])
        if key < best[0]:
            best = (key, copper(), it)
        pres *= NEG_PRES_MUL
    return best[1], dict(rounds=rounds, best_round=best[2], searches=work.searches, exp=work.exp)


# ---------------------------------------------------------------------------------------------- lattice
_LAT = {}


def _lattice_router(win):
    k = (win.board, wb.setup_key(win.setup))
    if k not in _LAT:
        _LAT.clear()
        R = wb.build_router(win.board, win.setup)
        # router-made fixed copper (exposed-pad / in-ring vias, escapes) is replaced by the window's fixed copper
        for f in list(R.fixed):
            del R.fixed[f]
            R.rip(f)
            R.nets.pop(f, None)
        for n in list(R.foot):
            R.rip(n)
        R._wb_pid = {id(p): k for k, p in enumerate(R.g.pads)}
        R._wb0 = dict(nets=dict(R.nets), term=dict(R.term), full=dict(R.full_term), width=dict(R.width),
                      tflat=dict(R.term_flat))
        _LAT.clear(); _LAT[k] = R
    return _LAT[k]


def _stamps(R, items, wn, cn, margin):
    """per fixed item: (net, layers, track sub, via sub) - lko.py's lattice obstacle stamps."""
    g = R.g
    L = {n: k for k, n in enumerate(g.layers)}
    VD, VDR = R.VIA_D, R.VIA_DRILL
    out = []
    for s in items["segments"]:
        if s["layer"] not in L:
            continue
        G = wb.seg_geom(s)
        c = max(cn, R.clr(s["net"]) if s["net"] else R.CLR)
        t = g.sub(G, s["w"] / 2 + c + wn / 2 + margin)
        v = g.sub(G, s["w"] / 2 + max(c + VD / 2, VDR / 2 + R.HOLE_CLR) + margin)
        out.append((s["net"], [L[s["layer"]]], t, v))
    for h in items["vias"]:
        G = Point(h["x"], h["y"])
        c = max(cn, R.clr(h["net"]) if h["net"] else R.CLR)
        t = g.sub(G, max(h["d"] / 2 + c, h["drill"] / 2 + R.HOLE_CLR) + wn / 2 + margin)
        v = g.sub(G, max(h["d"] / 2 + c + VD / 2, h["drill"] / 2 + R.HOLE_CLR + VD / 2,
                         h["drill"] / 2 + R.H2H + VDR / 2, VDR / 2 + R.HOLE_CLR + h["d"] / 2) + margin)
        out.append((h["net"], list(range(R.NL)), t, v))
    return out


def _cells_of_point(R, layer, x, y):
    i, j = R.g.ij(x, y)
    out = []
    for di in (0, 1, -1):
        for dj in (0, 1, -1):
            a, b = i + di, j + dj
            if 0 <= a < R.ni and 0 <= b < R.nj and math.hypot(*np.subtract(R.g.xy(a, b), (x, y))) <= R.step * 0.75:
                out.append((layer, a, b))
    return out or [(layer, min(max(i, 0), R.ni - 1), min(max(j, 0), R.nj - 1))]


def _terminals(win, R, n):
    """lattice terminals of net n: per fixed-copper island touching the region, its pad cells in the region and its
    port cells (one terminal per island: the island already joins them)."""
    import exactroute as X
    g = R.g
    L = {nm: k for k, nm in enumerate(g.layers)}
    t0 = R._wb0["term"].get(n, [])
    by_pid = collections.defaultdict(list)
    for (Ls, Is, Js, pid) in t0:
        by_pid[pid].append((Ls, Is, Js))
    segs = [s for s in win.fixed["segments"] if s["net"] == n]
    vias = [v for v in win.fixed["vias"] if v["net"] == n]
    isl = X.islands(R, n, segs, vias)
    ports = [q for q in win.ports if q["net"] == n]
    reg = win.region
    terms = []
    for I in isl:
        cells, pids = [], []
        for p in I.pads:
            if not reg.intersects(p["poly"]):
                continue
            pid = R._wb_pid[id(p)]
            for (Ls, Is, Js) in by_pid.get(pid, []):
                cs = list(zip(Ls.tolist(), Is.tolist(), Js.tolist()))
                inr = [c for c in cs if reg.contains(Point(*g.xy(c[1], c[2])))]
                cells += inr or cs
            pids.append(pid)
        nport = 0
        for q in ports:
            if any(math.dist(q_, (q["x"], q["y"])) < 1e-6 for s in I.segs for q_ in (s["a"], s["b"])):
                cells += _cells_of_point(R, L[q["layer"]], q["x"], q["y"]); nport += 1
        if not cells:
            continue
        cells = sorted(set(cells))
        pid = pids[0] if (len(pids) == 1 and not nport) else -1
        A = np.array(cells, dtype=np.int64)
        terms.append((A[:, 0], A[:, 1], A[:, 2], pid))
    return terms


def solve_lattice(win, budget_s, iters=30):
    import export
    t0 = time.time()
    R = _lattice_router(win)
    W0 = R._wb0
    g = R.g
    nets = [n for n in win.nets if n in W0["nets"]]
    missing = [n for n in win.nets if n not in W0["nets"]]
    for n in list(R.foot):
        R.rip(n)
    R.nets = {n: W0["nets"][n] for n in nets}
    R.hist[:] = 0
    R.dropped = set()
    # region mask (cell centres inside the region)
    inside = shapely.contains_xy(win.region, g.X, g.Y)
    near = win.region.buffer(2.5)
    items = dict(segments=[s for s in win.fixed["segments"] if near.intersects(wb.seg_geom(s))],
                 vias=[v for v in win.fixed["vias"] if near.intersects(Point(v["x"], v["y"]))])
    margin = R.CLR_MT
    trial = {}
    cache = {}
    for n in nets:
        R.width[n] = round(win.widths[n] + 2 * R.xc(n), 4)
        terms = _terminals(win, R, n)
        R.term[n] = terms; R.full_term[n] = terms
        R.term_flat[n] = set(int(v) for L_, I_, J_, _ in terms for v in (L_ * R.ni * R.nj + I_ * R.nj + J_))
        key = (round(win.widths[n], 6), round(R.clr(n), 4))
        if key not in cache:
            cache[key] = _stamps(R, items, key[0], key[1], margin)
        T = np.zeros((R.NL, R.ni, R.nj), bool); V = np.zeros((R.ni, R.nj), bool)
        for net2, ls, (i0, j0, m), (vi0, vj0, vm) in cache[key]:
            if net2 == n:
                continue
            if m.size:
                for l in ls:
                    T[l, i0:i0 + m.shape[0], j0:j0 + m.shape[1]] |= m
            if vm.size:
                V[vi0:vi0 + vm.shape[0], vj0:vj0 + vm.shape[1]] |= vm
        T |= ~inside[None]
        V |= ~inside
        for (L_, I_, J_, _) in terms:
            T[L_, I_, J_] = False
        trial[n] = (T, V)
    cls = type(R)

    def blocked_map(net, i0, i1, j0, j1):
        b = cls.blocked_map(R, net, i0, i1, j0, j1)
        t = trial.get(net)
        if t is not None:
            b = b | t[0][:, i0:i1 + 1, j0:j1 + 1]
        return b

    def _window(net, sources, tgt_cells, pf, margin_, box, hard):
        (i0, i1, j0, j1), cost, blocked, vo, vcost = cls._window(R, net, sources, tgt_cells, pf, margin_, box, hard)
        t = trial.get(net)
        if t is not None and R.NL > 1:
            vo = vo & ~t[1][i0:i1 + 1, j0:j1 + 1]
        return (i0, i1, j0, j1), cost, blocked, vo, vcost
    R.blocked_map = blocked_map
    R._window = _window
    try:
        ok = R.run(iters=iters, hist_inc=0.5, time_limit=max(1.0, budget_s - (time.time() - t0)))
        bad, cells = R.conflicts()
        miss = sorted(R.missing())
        rt = export.export(R)
    finally:
        del R.blocked_map, R._window
        for n in nets:
            R.rip(n)
            R.width[n] = W0["width"][n]
            if n in W0["term"]:
                R.term[n] = W0["term"][n]; R.full_term[n] = W0["full"][n]; R.term_flat[n] = W0["tflat"][n]
        R.nets = dict(W0["nets"])
    Sn = set(nets)
    segs = [s for s in rt["segments"] if s["net"] in Sn]
    vias = [v for v in rt["vias"] if v["net"] in Sn]
    for s in segs:
        s["w"] = win.widths[s["net"]]
    # join each port to the nearest exported end of its net on its layer (lattice cell centre -> exact port point)
    joins = 0
    for q in win.ports:
        if q["net"] not in Sn:
            continue
        P = (q["x"], q["y"])
        ends = [tuple(e) for s in segs if s["net"] == q["net"] and s["layer"] == q["layer"] for e in (s["a"], s["b"])]
        if not ends or min(math.dist(e, P) for e in ends) < 1e-6:
            continue
        e = min(ends, key=lambda e: math.dist(e, P))
        if math.dist(e, P) <= 1.5 * R.step:
            segs.append(dict(net=q["net"], layer=q["layer"], w=win.widths[q["net"]], a=list(e), b=[P[0], P[1]]))
            joins += 1
    return dict(segments=segs, vias=vias), dict(converged=bool(ok), cells=int(cells), bad=sorted(bad),
                                                unrouted=miss, not_in_router=missing,
                                                port_joins=joins)
