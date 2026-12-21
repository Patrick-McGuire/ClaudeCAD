"""winrepair.py - I096 window-repair post-stage (opt-in; nothing in the flow imports it).

On a finished board (or a late-stage snapshot), the remaining exact residue - geomcheck violations that involve a
signal net, and the missing joins of signal nets (pull.net_islands > 1) - is clustered.  For each cluster a window is
cut exactly as WindowBench cuts residue windows (extract_windows.py `clip`): the involved
signal nets' copper inside the rectangle is ripped, everything else stays fixed, ports where their copper crosses the
border.  The window is solved by the strictly legal tactic rip-up router (I094 follow-up, registry `tactic_fu`), and
the result is accepted only if, judged on the window (wb.judge at the true rules), it has no violation, no copper
outside the region, and its violations + missing joins are fewer than the ripped copper's (the board's exact
violations + unconnected drop; a new violation is never accepted).  A failed window is retried grown (more room,
then also the other signal nets that run through it, so blockers can move).  Passes repeat over a fresh residue scan
until a pass accepts nothing or the time budget is spent.

    repair(board, setup, route, budget_s, log) -> (route, info)
"""
import collections, json, math, os, sys, time

import shapely
from shapely.geometry import LineString, Point
import shapely.ops

HERE = os.path.dirname(os.path.abspath(__file__))
IDEAS = HERE           # the window helpers (wb, extract_windows, solvers) sit next to this module

# knobs (defaults are the I096 test's)
WIN_BUDGET = 45.0       # s per tactic_fu call
LINK = 1.0              # mm: residue items whose boxes come this close share a window
PAD = 0.6               # mm around the items (= extract_windows residue rect)
MIN_SIDE = 2.0          # mm
MAX_SIDE = 7.0          # mm: larger clusters are tiled
UNC_MAX = 12.0          # mm: a missing join longer than this gets no window
STRICT = False          # I100 toolbox --strict: a window may not leave more missing joins than it had
MAXNETS = 10
GROW = 1.0              # mm per growth step
# base: the cluster's signal nets; power: + its pour / plane nets (their tracks only: stubs); drop: as power, but the
# nets with an inner-layer zone first get zone escapes (zone_drops); grow: rect + GROW; grow_nets: + the other nets
# (signal and stub) with the most copper in the grown rect
LEVELS = ("base", "power", "drop", "grow", "grow_nets")


def _ideas():
    if IDEAS not in sys.path:
        sys.path.insert(0, IDEAS)


def _seg_geom(s):
    a, b = tuple(s["a"]), tuple(s["b"])
    return LineString([a, b]) if a != b else Point(a)


# ---------------------------------------------------------------------------------------------- zones
ZONE_SHRINK = 0.3       # mm: a via counts as reaching its net's inner-layer zone this far inside the zone outline
_ZP = {}


def zone_polys(R):
    """{net: shapely area} of the board's inner-layer zones (KiCad joins every via inside them): per net the union of
    its zone outlines minus the outlines of other nets' higher-priority zones on the same layer, shrunk by
    ZONE_SHRINK.  Outer-layer pours are left out (their fill is shaped by the routed copper)."""
    key = id(R.g)
    if key in _ZP:
        return _ZP[key]
    from shapely.geometry import Polygon
    inner = [L for L in R.g.layers if L.startswith("In")]
    zs = []
    for z in R.g.bd.get("zones", []):
        n = z.get("net")
        if not n or z.get("rule_area") or not z.get("outline"):
            continue
        for L in z.get("layers", []):
            if not L.startswith("In"):
                continue
            for part in z["outline"]:
                try:
                    P = Polygon(part["outer"], part.get("holes") or [])
                except Exception:
                    continue
                if P.is_valid and P.area > 0:
                    zs.append((n, L, int(z.get("priority") or 0), P))
    out = collections.defaultdict(list)
    for n, L, pr, P in zs:
        cut = [Q for m, L2, pr2, Q in zs if L2 == L and m != n and pr2 > pr and Q.intersects(P)]
        A = P.difference(shapely.union_all(cut)) if cut else P
        out[n].append(A)
    res = {n: shapely.union_all(v).buffer(-ZONE_SHRINK) for n, v in out.items()}
    _ZP[key] = {n: A for n, A in res.items() if not A.is_empty}
    _ZP[key]["__inner__"] = inner
    return _ZP[key]


def zislands(R, n, segs, vias):
    """the anchored islands of net n (exactroute.islands: KiCad's joining rule; an island holds a pad or a via) with
    every island that reaches n's inner-layer zone (a via, or a through-hole pad, inside it) merged into one.
    -> list of islands, each a list of exactroute.Island."""
    import exactroute as X
    isl = [I for I in X.islands(R, n, segs, vias) if I.pads or I.vias]
    Z = zone_polys(R).get(n)
    if Z is None or len(isl) < 2:
        return [[I] for I in isl]
    inz, rest = [], []
    for I in isl:
        hit = any(Z.contains(Point(v["x"], v["y"])) for v in I.vias) or \
            any(p["kind"] == "pth" and Z.contains(Point(p["X"], p["Y"])) for p in I.pads)
        (inz if hit else rest).append(I)
    return ([inz] if inz else []) + [[I] for I in rest]


def own_h2h(R, route, nets=None, box=None):
    """hole-to-hole shortfalls between two vias of the SAME net (KiCad flags them, geomcheck skips them).
    -> [(net, net, "h2h", x, y, gap)]"""
    vs = [v for v in route["vias"] if (nets is None or v["net"] in nets)]
    if box is not None:
        bx = shapely.box(*box).buffer(1.0)
        vs = [v for v in vs if bx.contains(Point(v["x"], v["y"]))]
    if len(vs) < 2:
        return []
    eps = float(R.su.get("drc_epsilon", 2e-4))
    P = [Point(v["x"], v["y"]) for v in vs]
    tree = shapely.STRtree(P)
    out = []
    for a, v in enumerate(vs):
        for b in tree.query(P[a], predicate="dwithin", distance=1.0):
            if b <= a or vs[b]["net"] != v["net"]:
                continue
            d = P[a].distance(P[b]) - (v["drill"] + vs[b]["drill"]) / 2
            if d < R.H2H - eps:
                out.append((v["net"], v["net"], "h2h", round((v["x"] + vs[b]["x"]) / 2, 3),
                            round((v["y"] + vs[b]["y"]) / 2, 3), round(d, 4)))
    return out


def dedup_vias(R, route, log=lambda s: None):
    """same-net vias closer than hole-to-hole: drop one of the two when the net's zone-aware island count does not
    grow (removing copper adds no violation).  -> (route, removed)."""
    removed = 0
    while True:
        bad = own_h2h(R, route)
        if not bad:
            break
        progress = False
        for n, _, _, x, y, _ in bad:
            vs = sorted([v for v in route["vias"] if v["net"] == n and math.hypot(v["x"] - x, v["y"] - y) < 1.0],
                        key=lambda v: (math.hypot(v["x"] - x, v["y"] - y), v["x"], v["y"]))
            segs = [x_ for x_ in route["segments"] if x_["net"] == n]
            allv = [v for v in route["vias"] if v["net"] == n]
            k0 = len(zislands(R, n, segs, allv))
            for v in vs:
                rest = [u for u in allv if u is not v]
                if len(zislands(R, n, segs, rest)) <= k0:
                    route = dict(route); route["vias"] = [u for u in route["vias"] if u is not v]
                    removed += 1; progress = True
                    break
            if progress:
                break
        if not progress:
            break
    if removed:
        log("winrepair: removed %d same-net vias closer than hole-to-hole" % removed)
    return route, removed


def board_score(R, route, nets, box):
    """the board's exact residue restricted to `nets`: (violation keys near box involving them, zone-aware island
    count summed over them)."""
    import exactroute as X
    V = X.local_check(R, route, set(nets), box) + own_h2h(R, route, set(nets), box)
    by_s = collections.defaultdict(list); by_v = collections.defaultdict(list)
    for x in route["segments"]:
        if x["net"] in nets:
            by_s[x["net"]].append(x)
    for x in route["vias"]:
        if x["net"] in nets:
            by_v[x["net"]].append(x)
    U = sum(max(0, len(zislands(R, n, by_s[n], by_v[n])) - 1) for n in nets)
    return [(v[0], v[1], v[2], round(v[3], 3), round(v[4], 3)) for v in V], U


# ---------------------------------------------------------------------------------------------- residue
def residue(R, route, log=lambda s: None):
    """-> (items, stats).  item = dict(kind 'viol'|'unc', box [x0,y0,x1,y1], nets [signal nets], key)."""
    import geomcheck, exactroute as X
    t = time.time()
    sig = X.signal_nets(R)

    def ok(n):
        return sig(n) and "\t" not in n
    V = geomcheck.check(R, route) + own_h2h(R, route)
    items = []
    nsig = 0
    for v in V:
        ns = sorted({n for n in v[:2] if ok(n)})
        if not ns:
            continue
        nsig += 1
        oth = sorted({n for n in v[:2] if n and not ok(n) and "\t" not in n and not n.startswith("<")})
        items.append(dict(kind="viol", box=[v[3], v[4], v[3], v[4]], nets=ns, others=oth, key=("v",) + tuple(v[:3])))
    by_s = collections.defaultdict(list); by_v = collections.defaultdict(list)
    for s in route["segments"]:
        by_s[s["net"]].append(s)
    for v in route["vias"]:
        by_v[v["net"]].append(v)
    nets = sorted({p["net"] for p in R.g.pads if p["net"]} | set(by_s))
    unc = 0; skipped_long = 0
    for n in nets:
        if not ok(n) or len(X.net_pads(R, n)) < 2:
            continue
        isl = zislands(R, n, by_s[n], by_v[n])
        if len(isl) < 2:
            continue
        geo = []
        for grp in isl:
            gs = [_seg_geom(s).buffer(s["w"] / 2) for I in grp for s in I.segs] + \
                 [Point(v["x"], v["y"]).buffer(v["d"] / 2) for I in grp for v in I.vias] + \
                 [p["poly"] for I in grp for p in I.pads]
            geo.append(shapely.union_all(gs))
        # the missing joins = the minimum spanning tree over island distances (KiCad's ratsnest)
        inT = {0}
        while len(inT) < len(geo):
            best = None
            for i in sorted(inT):
                for j in range(len(geo)):
                    if j in inT:
                        continue
                    d = geo[i].distance(geo[j])
                    if best is None or d < best[0]:
                        best = (d, i, j)
            d, i, j = best
            inT.add(j)
            unc += 1
            if d > UNC_MAX:
                skipped_long += 1
                continue
            a, b = shapely.ops.nearest_points(geo[i], geo[j])
            items.append(dict(kind="unc", box=[min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y)], nets=[n],
                              key=("u", n, round(a.x, 2), round(a.y, 2))))
    st = dict(viol=len(V), viol_sig=nsig, unconn=unc, unconn_long=skipped_long, scan_s=round(time.time() - t, 1))
    log("winrepair: residue %d violations (%d with a signal net), %d missing joins (%d too long) [%.0fs]" % (
        len(V), nsig, unc, skipped_long, time.time() - t))
    return items, st


def clusters(items):
    """single-linkage clusters of item boxes (LINK); rect = their box + PAD, at least MIN_SIDE; clusters wider than
    MAX_SIDE are tiled.  -> [dict(rect, nets, n_viol, n_unc)], most items first."""
    par = list(range(len(items)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    if items:
        boxes = [shapely.box(*it["box"]).buffer(LINK / 2, join_style=2) if it["box"][0] != it["box"][2] or
                 it["box"][1] != it["box"][3] else Point(it["box"][:2]).buffer(LINK / 2) for it in items]
        tree = shapely.STRtree(boxes)
        for k, B in enumerate(boxes):
            for j in tree.query(B, predicate="intersects"):
                if j != k:
                    par[f(j)] = f(k)
    grp = collections.defaultdict(list)
    for k in range(len(items)):
        grp[f(k)].append(items[k])
    out = []
    for its in grp.values():
        x0 = min(i["box"][0] for i in its); y0 = min(i["box"][1] for i in its)
        x1 = max(i["box"][2] for i in its); y1 = max(i["box"][3] for i in its)
        tiles = [its]
        only_unc = all(i["kind"] == "unc" for i in its)
        if not only_unc and (x1 - x0 > MAX_SIDE or y1 - y0 > MAX_SIDE):
            nx = max(1, int(math.ceil((x1 - x0) / MAX_SIDE))); ny = max(1, int(math.ceil((y1 - y0) / MAX_SIDE)))
            cell = collections.defaultdict(list)
            for i in its:
                cx = (i["box"][0] + i["box"][2]) / 2; cy = (i["box"][1] + i["box"][3]) / 2
                cell[(min(nx - 1, int((cx - x0) / (x1 - x0 + 1e-9) * nx)),
                      min(ny - 1, int((cy - y0) / (y1 - y0 + 1e-9) * ny)))].append(i)
            tiles = [cell[k] for k in sorted(cell)]
        # a tile with more than MAXNETS signal nets is halved along its longer side (median item) until it fits
        stack, fit = list(tiles), []
        while stack:
            t = stack.pop()
            if len({n for i in t for n in i["nets"]}) <= MAXNETS or len(t) < 2:
                fit.append(t); continue
            xs = [(i["box"][0] + i["box"][2]) / 2 for i in t]; ys = [(i["box"][1] + i["box"][3]) / 2 for i in t]
            ax = 0 if max(xs) - min(xs) >= max(ys) - min(ys) else 1
            t = sorted(t, key=lambda i: ((i["box"][ax] + i["box"][ax + 2]) / 2, i["key"]))
            stack += [t[:len(t) // 2], t[len(t) // 2:]]
        for t in fit:
            r = [min(i["box"][0] for i in t) - PAD, min(i["box"][1] for i in t) - PAD,
                 max(i["box"][2] for i in t) + PAD, max(i["box"][3] for i in t) + PAD]
            for a in (0, 1):
                if r[a + 2] - r[a] < MIN_SIDE:
                    c = (r[a] + r[a + 2]) / 2; r[a] = c - MIN_SIDE / 2; r[a + 2] = c + MIN_SIDE / 2
            nets = sorted({n for i in t for n in i["nets"]})
            others = sorted({n for i in t for n in i.get("others", ())})
            out.append(dict(rect=[round(v, 4) for v in r], nets=nets, others=others,
                            n_viol=sum(1 for i in t if i["kind"] == "viol"), n_unc=sum(1 for i in t if i["kind"] == "unc")))
    out.sort(key=lambda c: (-(c["n_viol"] + c["n_unc"]), c["rect"]))
    return out


# ---------------------------------------------------------------------------------------------- one window
def nets_through(R, route, rect, have, k, stubs=False):
    """the other signal nets with the most copper inside rect (up to k): the possible blockers.  stubs: also the
    pour / plane nets' tracks (their stubs; their vias stay fixed, see make_window)."""
    import exactroute as X
    sig = X.signal_nets(R)
    B = shapely.box(*rect)
    L = collections.Counter()
    for s in route["segments"]:
        n = s["net"]
        if n in have or not n or n.startswith("<") or "\t" in n or len(X.net_pads(R, n)) < 2:
            continue
        if not sig(n) and not stubs:
            continue
        G = _seg_geom(s)
        if G.intersects(B):
            L[n] += G.intersection(B).length
    for v in route["vias"]:
        n = v["net"]
        if n not in have and sig(n) and "\t" not in n and B.contains(Point(v["x"], v["y"])):
            L[n] += 0.5
    return [n for n, _ in sorted(L.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def clip(route, nets, rect, pad, keep_vias=()):
    """extract_windows.clip, but the vias of the keep_vias nets (pour / plane stub nets: their vias reach the plane)
    stay fixed: only their tracks inside rect are ripped."""
    _ideas()
    import extract_windows as EW
    fixed, ref, ports = EW.clip(route, nets, rect, pad)
    if keep_vias:
        kv = set(keep_vias)
        fixed["vias"] += [v for v in ref["vias"] if v["net"] in kv]
        ref["vias"] = [v for v in ref["vias"] if v["net"] not in kv]
    return fixed, ref, ports


def make_window(board, su, route, rect, nets, wid):
    """an in-memory WindowBench window (extract_windows.build without the file)."""
    _ideas()
    import wb
    import exactroute as X
    R = wb.context(board, su)
    sig = X.signal_nets(R)
    fixed, ref, ports = clip(route, nets, rect, wb.FIXED_PAD, [n for n in nets if not sig(n)])
    widths = {}
    for n in nets:
        ws = [s["w"] for s in route["segments"] if s["net"] == n]
        widths[n] = round(min(ws), 6) if ws else round(R.real_w(n) if n in R.width else X.net_width(R, route, n), 6)
    d = dict(id=wid, board=board, kind="repair", source=dict(type="board"), rect=rect, margin_mm=wb.MARGIN, nets=nets,
             widths=widths, ports=ports, setup=su, fixed=fixed, ref=ref)
    return wb.Window(d)


def sub_window(win, nets, extra=None, wid=None):
    """win restricted to `nets` (ports / widths filtered), with `extra` copper (other nets' new copper, drops) added
    to its fixed copper."""
    _ideas()
    import wb
    d = dict(win.meta)
    d["id"] = wid or win.id
    d["nets"] = list(nets)
    d["widths"] = {n: win.widths[n] for n in nets}
    d["ports"] = [q for q in win.ports if q["net"] in set(nets)]
    f = dict(segments=list(win.fixed["segments"]), vias=list(win.fixed["vias"]))
    if extra:
        f["segments"] += list(extra["segments"]); f["vias"] += list(extra["vias"])
    d["fixed"] = f
    d["ref"] = dict(segments=[s for s in win.ref["segments"] if s["net"] in set(nets)],
                    vias=[v for v in win.ref["vias"] if v["net"] in set(nets)])
    return wb.Window(d)


def zone_drops(win, nets, extra):
    """plane / zone escapes: for each net of `nets` with an inner-layer zone, every own SMD pad in the window rect
    gets the shortest legal straight stub (pad centre -> via, or a via inside the pad) to a via inside the net's zone
    (zone_polys), checked by the tactic router's exact checker and then by geomcheck.  -> (copper, nets fully
    dropped)."""
    _ideas()
    import exactroute as X
    from solvers import tactic_ripup as TR
    R = win.R
    ZP = zone_polys(R)
    B = shapely.box(*win.rect)
    cop = dict(segments=[], vias=[])
    done = []
    for n in nets:
        Z = ZP.get(n)
        if Z is None:
            continue
        pads = [p for p in X.net_pads(R, n) if p["kind"] not in ("pth", "npth") and B.contains(Point(p["X"], p["Y"]))
                and len(p["layers"]) == 1]
        if not pads:
            continue
        w1 = sub_window(win, [n])
        others = dict(segments=[s for s in w1.fixed["segments"] if s["net"] != n] + extra["segments"] + cop["segments"],
                      vias=[v for v in w1.fixed["vias"] if v["net"] != n] + extra["vias"] + cop["vias"])
        ex = TR.Exact(w1, others, n)
        w = w1.widths[n]
        ok_all = True
        # KiCad checks hole-to-hole between all vias, own net included (geomcheck / Exact do not for the own net)
        holes = [(v["x"], v["y"], v["drill"]) for v in w1.fixed["vias"] + extra["vias"] + cop["vias"]]
        dropped = []
        for p in pads:
            if any(p["poly"].intersects(P) for P in dropped):
                continue                # a pad overlapping an escaped one (duplicate / stacked pads) is joined already
            c = (round(p["X"], 4), round(p["Y"], 4))
            li = min(p["layers"])
            L = R.g.layers[li]
            hit = _escape(R, ex, TR, w1, others, n, p, c, li, L, w, Z, holes)
            if hit is None:
                ok_all = False
                continue
            cop["segments"] += hit[0]; cop["vias"] += hit[1]
            holes += [(v["x"], v["y"], v["drill"]) for v in hit[1]]
            dropped.append(p["poly"])
        if ok_all:
            done.append(n)
    return cop, done


ESC_R = 1.2            # mm: zone escape via within this distance of the pad centre
ESC_TESTS = 4000


def _escape(R, ex, TR, w1, others, n, p, c, li, L, w, Z, holes):
    """the shortest legal zone escape of pad p: a via inside the pad, or a stub to a via - straight from the pad
    centre, or first straight out of the pad along an axis (to 0.05-0.35 mm past its edge) then straight to the via.
    Candidates on a 0.05 mm grid inside Z within ESC_R, shortest path first.  -> (segs, vias) or None."""
    x0, y0, x1, y1 = p["poly"].bounds
    exits = [None]
    for dx, dy, ext in ((1, 0, x1 - c[0]), (-1, 0, c[0] - x0), (0, 1, y1 - c[1]), (0, -1, c[1] - y0)):
        for k in range(7):
            e = round(c[0] + dx * (ext + 0.05 * k), 4), round(c[1] + dy * (ext + 0.05 * k), 4)
            exits.append(e)
    vq = []
    for i in range(-24, 25):
        for j in range(-24, 25):
            q = (round(c[0] + 0.05 * i, 4), round(c[1] + 0.05 * j, 4))
            if math.dist(q, c) <= ESC_R and Z.contains(Point(q)):
                vq.append(q)
    inpad = p["poly"].buffer(-1e-4)
    cand = []
    for q in vq:
        if inpad.covers(Point(q)):
            cand.append((0.0, q, None, True))
            continue
        for e in exits:
            Ln = math.dist(c, q) if e is None else math.dist(c, e) + math.dist(e, q)
            cand.append((round(Ln, 6), q, e, False))
    cand.sort(key=lambda t: (t[0], t[1], t[2] or (0, 0)))
    via_ok = {}
    seg_ok = {}

    def sok(a, b_):
        k = (a, b_)
        if k not in seg_ok:
            seg_ok[k] = bool(ex.seg(li, a, b_))
        return seg_ok[k]
    for Ln, q, e, inside in cand[:ESC_TESTS]:
        if q not in via_ok:
            via_ok[q] = not any(math.hypot(q[0] - hx, q[1] - hy) < (R.VIA_DRILL + hd) / 2 + R.H2H + 1e-3
                                for hx, hy, hd in holes) and bool(ex.via(q))
        if not via_ok[q]:
            continue
        if inside:
            segs = []
        elif e is None:
            if not sok(c, q):
                continue
            segs = [dict(net=n, layer=L, w=w, a=list(c), b=list(q))]
        else:
            if not sok(c, e) or not sok(e, q):
                continue
            segs = [dict(net=n, layer=L, w=w, a=list(c), b=list(e)), dict(net=n, layer=L, w=w, a=list(e), b=list(q))]
        vias = [dict(net=n, x=q[0], y=q[1], d=R.VIA_D, drill=R.VIA_DRILL)]
        if TR.judge_new_ok(w1, others, n, segs, vias):
            return segs, vias
    return None


def _out_mm(win, cop):
    reg = win.region.buffer(1e-6)
    out = 0.0
    for s in cop["segments"]:
        G = _seg_geom(s)
        if not reg.covers(G):
            out += G.difference(reg).length if G.length > 0 else 0.0
    return out + sum(1.0 for v in cop["vias"] if not reg.covers(Point(v["x"], v["y"])))


def attempt(board, su, route, rect, nets, wid, budget, log, mode="joint", order=None, solver=None):
    """one repair window: rip `nets` inside rect, re-route them (mode joint: one tactic_fu window; seq: one net at a
    time in `order`; drop: zone escapes first (zone_drops), the rest joint), judge on the board.
    Accepted iff no violation key that was not there before and (violations + zone-aware missing joins of the nets)
    drop.  -> (accepted, new_route, rec)."""
    _ideas()
    import wb
    import exactroute as X
    if solver is None:
        from solvers import tactic_ripup
        solver = tactic_ripup.solve_followup
    t = time.time()
    nets = sorted(set(nets))
    win = make_window(board, su, route, rect, nets, wid)
    R = win.R
    sig = X.signal_nets(R)
    box = win.region_box
    V0, U0 = board_score(R, route, nets, box)
    rec = dict(id=wid, rect=rect, nets=nets, mode=mode, before=[len(V0), U0], accepted=False)
    if not V0 and U0 == 0:
        log("  %s skip: nothing to repair" % wid)
        rec.update(after=None, time_s=0, gain=0, left=0)
        return False, route, rec
    extra = dict(segments=[], vias=[])
    todo = list(nets)
    if mode == "drop":
        extra, done = zone_drops(win, nets, extra)
        todo = [n for n in nets if n not in done]
        rec["dropped"] = done
        if not done and not extra["vias"]:
            log("  %s skip: no zone escape" % wid)
            rec.update(after=None, time_s=round(time.time() - t, 1), gain=0, left=len(V0) + U0)
            return False, route, rec
    cop = dict(segments=[], vias=[])
    if todo:
        seqs = [[n] for n in (order or todo)] if mode == "seq" else [todo]
        for k, grp in enumerate(seqs):
            have = dict(segments=extra["segments"] + cop["segments"], vias=extra["vias"] + cop["vias"])
            w1 = sub_window(win, grp, have, "%s_%d" % (wid, k))
            r = solver(w1, budget / len(seqs))
            c = r[0] if isinstance(r, tuple) else r
            cop["segments"] += [x for x in c["segments"] if x["net"] in grp]
            cop["vias"] += [x for x in c["vias"] if x["net"] in grp]
    out = _out_mm(win, cop)
    rest, _, _ = clip(route, nets, rect, 1e6, [n for n in nets if not sig(n)])
    new = dict(route)
    new["segments"] = rest["segments"] + extra["segments"] + cop["segments"]
    new["vias"] = rest["vias"] + extra["vias"] + cop["vias"]
    V1, U1 = board_score(R, new, nets, box)
    fresh = set(V1) - set(V0)
    ok = not fresh and out == 0 and len(V1) + U1 < len(V0) + U0
    if STRICT and U1 > U0:
        ok = False
    rec.update(after=[len(V1), U1], new_viol=len(fresh), out_mm=round(out, 3), time_s=round(time.time() - t, 1),
               accepted=ok, gain=len(V0) + U0 - len(V1) - U1, left=len(V1) + U1)
    log("  %s %s %s nets %d rect %.1fx%.1f: %d/%d -> %d/%d new %d out %.2f (%.0fs)" % (
        wid, "ok" if ok else "reject", mode, len(nets), rect[2] - rect[0], rect[3] - rect[1], len(V0), U0,
        len(V1), U1, len(fresh), out, time.time() - t))
    return ok, (new if ok else route), rec


def try_window(board, su, route, rect, nets, wid, budget, log, solver=None):
    return attempt(board, su, route, rect, nets, wid, budget, log, solver=solver)


def seq_window(board, su, route, rect, order, wid, budget, log, solver=None):
    return attempt(board, su, route, rect, order, wid, budget, log, mode="seq", order=order, solver=solver)


# ---------------------------------------------------------------------------------------------- driver
def repair(board, su, route, budget_s, log=print, win_budget=None, max_passes=30):
    """the post-stage: passes of residue scan -> clusters -> windows (growth ladder) until a pass accepts nothing or
    budget_s is spent.  -> (route, info)."""
    _ideas()
    import wb
    win_budget = win_budget or WIN_BUDGET
    t0 = time.time()
    R = wb.context(board, su)
    info = dict(passes=[], windows=[])
    tried = set()
    _, info["start"] = residue(R, route, log)
    route, info["dedup_vias"] = dedup_vias(R, route, log)
    for p in range(max_passes):
        items, st = residue(R, route, log)
        cl = clusters(items)
        log("winrepair pass %d: %d clusters" % (p, len(cl)))
        acc = 0
        done_rects = []
        for ci, c in enumerate(cl):
            if any(shapely.box(*c["rect"]).intersects(D) for D in done_rects):
                continue            # rescanned next pass
            sig0 = (tuple(c["nets"]), tuple(round(v, 1) for v in c["rect"]))
            if sig0 in tried:
                continue
            tried.add(sig0)
            best = None                 # (gain, -k, new route, rec): the levels are tried until one leaves 0
            for k, lev in enumerate(LEVELS):
                if time.time() - t0 > budget_s - 5:
                    break
                rect = list(c["rect"]); nets = list(c["nets"])
                if lev == "power":
                    if not c["others"]:
                        continue
                    nets = sorted(nets + c["others"])
                if lev == "drop":
                    nets = sorted(set(nets + c["others"]))
                    zp = zone_polys(R)
                    if not any(n in zp for n in nets):
                        continue
                if lev in ("grow", "grow_nets"):
                    rect = [rect[0] - GROW, rect[1] - GROW, rect[2] + GROW, rect[3] + GROW]
                if lev == "grow_nets":
                    nets = sorted(set(nets + c["others"]))
                    extra = nets_through(R, route, rect, set(nets), MAXNETS - len(nets), stubs=True)
                    if not extra:
                        continue
                    nets = sorted(nets + extra)
                if len(nets) > MAXNETS + 4:
                    break
                rest_budget = min(win_budget, budget_s - (time.time() - t0))
                ok, new, rec = attempt(board, su, route, rect, nets, "p%dc%d_%s" % (p, ci, lev), rest_budget, log,
                                       mode="drop" if lev == "drop" else "joint")
                rec["level"] = lev; rec["pass"] = p; rec["accepted"] = False
                info["windows"].append(rec)
                if ok and (best is None or rec["gain"] > best[0]):
                    best = (rec["gain"], -k, new, rec)
                if ok and rec["left"] == 0:
                    break
            if best is not None:
                route = best[2]
                best[3]["accepted"] = True
                acc += 1
                log("  -> ACCEPT %s (gain %d, left %d)" % (best[3]["id"], best[0], best[3]["left"]))
                # copper around this rect changed: its neighbours may be worth a retry next pass
                R_ = shapely.box(*best[3]["rect"]).buffer(2.0)
                tried = {s for s in tried if not shapely.box(*s[1]).intersects(R_)}
                tried.add(sig0)
                done_rects.append(R_)
            if time.time() - t0 > budget_s - 5:
                break
        info["passes"].append(dict(pass_=p, clusters=len(cl), accepted=acc, residue=st))
        if acc == 0 or time.time() - t0 > budget_s - 5:
            break
    items, st = residue(R, route, log)
    info["end"] = st
    info["time_s"] = round(time.time() - t0, 1)
    info["accepted"] = sum(1 for w in info["windows"] if w["accepted"])
    return route, info
