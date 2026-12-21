"""closeopens.py - I098: close the opens a finished (window-repaired) board still has, without adding errors.

Opt-in, standalone (nothing in the flow imports it).  Input: final copper (route.json) + the KiCad DRC of that copper
(drc.json); a `judge(route) -> summary` callback (KiCad apply + zone refill + DRC with parity) gates every change:
a stage's result is kept only when KiCad items (errors + unconnected, human-identical errors excused) DROP.

1. DIAGNOSE every KiCad unconnected item (diagnose()):
     nc        the net is an "unconnected-*" net with several pads: pnr/grid.py drops these names, so no stage ever
               routed it (the human board joins them: ESP32 module NC pads)
     pour      a pour / plane net: zone fill island (zone-zone), or copper / a pad the fill does not reach
     signal    a signal net; one gridless search per open, each with less copper in the way:
                 budget       a legal own-net path exists now (no stage tried / the budget ran out)
                 signal       only with the other SIGNAL nets' copper removed (a rip-and-reroute can make it)
                 fixed        only with all other routed copper removed (pour / plane stubs and vias block it)
                 via          no path even then, and the islands share no copper layer (a via site is missing)
                 pin          no path even then (pads / keep-outs / board edge: pin access)
2. CLOSE, stages in order, each gated by KiCad:
     nc        gridless own-net routes for the NC nets (pad names restored on the judge router for the search)
     unrouted  pnr/unrouted.py: direct exact join, else the minimum blocker sets of other signal nets are ripped and
               re-routed around the join (replan oracle; strictly legal accept)
     windows   winrepair windows around each remaining signal open (and merged windows over nearby opens), larger
               than I096's (grown 1.5 / 3 mm, the nets with most copper in them movable), zone escapes first
     pour      pnr/pourfix.py (own-net joins of stranded fill groups, narrow joins) + spokefix.exact_stage (starved
               thermal stubs)
     kstitch   a stitching via where two of KiCad's own fill pieces overlap on different layers
     kbridge   kstitch v2 (I101): a short octilinear track with a via at one, both or no end, for pieces (and copper
               islands the fill does not reach) that no single via joins
   A rejected multi-net stage is retried net by net.

    run(board, su, route, drc, judge, human, log, budget_s) -> (route, info)
"""
import collections, json, math, re, time

import shapely
from shapely.geometry import Point

import exactroute as X


def kitems(sd):
    return sd["errors"] + sd["unconnected"]


_NET = re.compile(r"\[(.*)\]")


def _net(desc):
    m = _NET.search(desc)
    return m.group(1) if m else None


def kicad_opens(drc):
    """[dict(net, items=[(desc, x, y)])] of the DRC's unconnected items."""
    out = []
    for u in drc.get("unconnected_items", []):
        its = [(i["description"], i["pos"]["x"], i["pos"]["y"]) for i in u["items"]]
        out.append(dict(net=_net(its[0][0]), items=its))
    return out


# ---------------------------------------------------------------------------------------------- NC nets
def nc_nets(R, single=False):
    """{net name: [pad dict]} of the 'unconnected-*' nets with >= 2 copper pads (pnr/grid.py sets their net None);
    single: also the one-pad ones (named during a run so every check sees their pads as foreign-net copper)."""
    by = collections.defaultdict(list)
    for ref, f in R.g.bd["fps"].items():
        for p in f["pads"]:
            n = p.get("net")
            if n and n.startswith("unconnected-") and p["kind"] != "npth":
                by[n].append((ref, p["num"], p["x"], p["y"]))
    out = {}
    for n, ps in by.items():
        if len(ps) < (1 if single else 2):
            continue
        gp = [q for q in R.g.pads if any(q["ref"] == r and q["num"] == m and abs(q["X"] - x) < 1e-6
                                          and abs(q["Y"] - y) < 1e-6 for r, m, x, y in ps)]
        if len(gp) >= (1 if single else 2):
            out[n] = gp
    return out


class _named:
    """context: the NC nets' pads carry their KiCad names on the judge router (restored on exit)."""

    def __init__(self, R, nets):
        self.R = R; self.nets = nets

    def __enter__(self):
        self._old = [(p, p["net"]) for ps in self.nets.values() for p in ps]
        for n, ps in self.nets.items():
            for p in ps:
                p["net"] = n
        return self

    def __exit__(self, *a):
        for p, v in self._old:
            p["net"] = v


def close_nc(R, su, route, log, nets=None):
    """own-net gridless routes for the NC nets (board default width).  -> (route, fixed nets)."""
    import geomcheck
    nc = nc_nets(R)
    if nets is not None:
        nc = {n: v for n, v in nc.items() if n in nets}
    if not nc:
        return route, []
    route = dict(segments=list(route["segments"]), vias=list(route["vias"]))
    fixed = []
    with _named(R, nc):
        w = float(R.DEFAULT_W) if hasattr(R, "DEFAULT_W") else 0.2
        v0 = len(geomcheck.check(R, route))
        for n in sorted(nc):
            isl = [I for I in X.islands(R, n, [s for s in route["segments"] if s["net"] == n],
                                         [v for v in route["vias"] if v["net"] == n]) if I.pads]
            if len(isl) < 2:
                continue
            cur = dict(segments=list(route["segments"]), vias=list(route["vias"]))
            ok = X.connect(R, cur, n, w, None, X.Work(), log)
            if not ok:
                log("  nc %s: no exact path" % n)
                continue
            box = X.changed_box(route, cur, {n})
            loc = X.local_check(R, cur, {n}, box) if box is not None else []
            v1 = len(geomcheck.check(R, cur))
            if loc or v1 > v0:
                log("  nc %s: path rejected (%d local, board %d -> %d)" % (n, len(loc), v0, v1))
                continue
            route, v0 = cur, v1
            fixed.append(n)
            log("  nc %s: joined (w %.3f)" % (n, w))
    return route, fixed


# ---------------------------------------------------------------------------------------------- diagnosis
def _islands(R, route, n):
    import unrouted
    return unrouted._isl(R, route, n)


def _try(R, cur, n, w, log):
    try:
        return bool(X.connect(R, cur, n, w, None, X.Work(), lambda s: None))
    except Exception as e:      # noqa: BLE001  (a diagnosis must not stop the stage)
        log("  diag %s: search error %r" % (n, e))
        return False


def diagnose(R, su, route, drc, log=print):
    """-> [dict(net, kind, cls, items, detail)], one per KiCad unconnected item (signal nets: the class of the net's
    open joins, from the searches in the module doc)."""
    sig = X.signal_nets(R)
    nc = nc_nets(R)
    out = []
    cache = {}
    for o in kicad_opens(drc):
        n = o["net"]
        rec = dict(net=n, items=o["items"])
        if n in nc:
            rec.update(kind="nc", cls="nc", detail="'unconnected-*' net with %d pads: not in the router's model"
                       % len(nc[n]))
        elif n is None or not sig(n):
            zz = sum(1 for d, _, _ in o["items"] if d.startswith("Zone"))
            rec.update(kind="pour", cls="pour_island" if zz == 2 else ("pour_reach" if zz == 1 else "pour_copper"),
                       detail="%d zone items" % zz)
        else:
            if n not in cache:
                cache[n] = _diag_signal(R, route, n, sig, log)
            rec.update(kind="signal", cls=cache[n][0], detail=cache[n][1])
        out.append(rec)
    return out


def _diag_signal(R, route, n, sig, log):
    isl = _islands(R, route, n)
    if len(isl) < 2:
        return "zone_or_kicad", "exact model: one island (inner zone joins it, or KiCad's join rule differs)"
    w = X.net_width(R, route, n)
    own = dict(segments=[s for s in route["segments"] if s["net"] == n], vias=[v for v in route["vias"] if v["net"] == n])
    cur = dict(segments=list(route["segments"]), vias=list(route["vias"]))
    if _try(R, cur, n, w, log):
        return "budget", "legal own-net path exists with everything fixed"
    cur = dict(segments=[s for s in route["segments"] if s["net"] == n or not sig(s["net"])],
               vias=[v for v in route["vias"] if v["net"] == n or not sig(v["net"])])
    if _try(R, cur, n, w, log):
        new = [s for s in cur["segments"] if s["net"] == n and s not in own["segments"]]
        G = shapely.union_all([X._geom(s).buffer(s["w"] / 2 + 0.2) for s in new]) if new else None
        bl = sorted({s["net"] for s in route["segments"] if G is not None and s["net"] != n and sig(s["net"])
                     and X._geom(s).intersects(G)})
        return "signal", "blocked by signal copper: %s" % bl[:6]
    cur = dict(segments=list(own["segments"]), vias=list(own["vias"]))
    if _try(R, cur, n, w, log):
        return "fixed", "blocked by pour / plane copper (stubs, vias)"
    lay = [{li for p in I.pads for li in p["layers"]} | {R.g.lidx[s["layer"]] for s in I.segs if s["layer"] in R.g.lidx}
           | (set(range(len(R.g.layers))) if I.vias else set()) for I in isl]
    share = set.intersection(*lay) if lay else set()
    if not share:
        return "via", "islands share no copper layer and no via site joins them"
    return "pin", "no path even on an empty board (pads / keep-outs / edge: pin access)"


# ---------------------------------------------------------------------------------------------- windows
def open_rects(R, route, nets, g):
    """{net: rect} around each signal net's nearest pair of islands, grown by g."""
    out = {}
    for n in nets:
        isl = _islands(R, route, n)
        if len(isl) < 2:
            continue
        geo = [shapely.union_all([p["poly"] for p in I.pads] + [X._geom(s).buffer(s["w"] / 2) for s in I.segs] +
                                 [Point(v["x"], v["y"]).buffer(v["d"] / 2) for v in I.vias]) for I in isl]
        best = None
        for i in range(len(geo)):
            for j in range(i + 1, len(geo)):
                d = geo[i].distance(geo[j])
                if best is None or d < best[0]:
                    best = (d, i, j)
        a, b = shapely.ops.nearest_points(geo[best[1]], geo[best[2]])
        out[n] = [min(a.x, b.x) - g, min(a.y, b.y) - g, max(a.x, b.x) + g, max(a.y, b.y) + g]
    return out


def close_windows(board, su, route, nets, log, budget_s, win_budget=60.0, keep=None):
    """winrepair windows on the open nets.  Per growth g (1.5 / 3 / 5 mm): first one window per open net, then merged
    windows over opens whose rects touch (opens that sit between clusters).  Levels per window: base (the open nets),
    blk (+ the signal nets with most copper in the rect), stub (+ pour / plane stubs too), drop (zone escapes first,
    only with an inner-layer zone).  keep(wid, route) -> (kept, current route): a per-window gate (KiCad).
    -> (route, accepted window ids)."""
    import winrepair as W
    import wb
    R = wb.context(board, su)
    zp = W.zone_polys(R)
    t0 = time.time()
    acc = []
    tried = set()
    for g in (1.5, 3.0, 5.0):
        rects = open_rects(R, route, nets, g)
        groups = [(shapely.box(*r), [n]) for n, r in sorted(rects.items())]
        merged = []
        for n, r in sorted(rects.items()):
            B = shapely.box(*r)
            hit = [G for G in merged if G[0].intersects(B)]
            for G in hit:
                merged.remove(G)
            merged.append((shapely.union_all([B] + [G[0] for G in hit]).envelope,
                           sorted({n} | {m for G in hit for m in G[1]})))
        groups += [G for G in merged if len(G[1]) > 1]
        for Bx, gn in groups:
            if time.time() - t0 > budget_s:
                break
            gn = [n for n in gn if len(_islands(R, route, n)) > 1]
            if not gn:
                continue
            rect = [round(v, 3) for v in Bx.bounds]
            if rect[2] - rect[0] > 20 or rect[3] - rect[1] > 20:
                continue
            for lev in ("base", "blk", "stub", "drop"):
                if time.time() - t0 > budget_s:
                    break
                ns = list(gn)
                if lev in ("blk", "stub", "drop"):
                    ns = sorted(set(ns) | set(W.nets_through(R, route, rect, set(ns), max(2, 12 - len(ns)),
                                                             stubs=(lev != "blk"))))
                if lev == "drop" and not any(n in zp for n in ns):
                    continue
                key = (lev, tuple(ns), tuple(rect))
                if key in tried:
                    continue
                tried.add(key)
                wid = "co_g%.1f_%s_%s" % (g, lev, "+".join(n[-12:] for n in gn)[:40])
                try:
                    ok, new, rec = W.attempt(board, su, route, rect, ns, wid, win_budget, log,
                                             mode="drop" if lev == "drop" else "joint")
                except Exception as e:     # noqa: BLE001
                    log("  %s error %r" % (wid, e)); ok = False
                if ok:
                    if keep is not None:
                        kept, route = keep(wid, new)
                        if not kept:
                            continue
                    else:
                        route = new
                    acc.append(wid)
                    break
        nets = [n for n in nets if len(_islands(R, route, n)) > 1]
        if not nets:
            break
    return route, acc


# ---------------------------------------------------------------------------------------------- prune
def prune(R, su, route, log, pour=False):
    """drop copper islands that hold no pad (KiCad counts a floating track / via as an unconnected item, and nothing
    needs it).  Signal nets: an island that reaches the net's inner-layer zone (winrepair.zislands) is kept.  Pour
    nets (pour=True): an island is dropped only when the fill model's pour score (unconnected + starved) does not
    rise.  -> (route, [(net, n segs, n vias)])."""
    import winrepair as W
    sig = X.signal_nets(R)
    zp = W.zone_polys(R)
    by_s = collections.defaultdict(list); by_v = collections.defaultdict(list)
    for s in route["segments"]:
        by_s[s["net"]].append(s)
    for v in route["vias"]:
        by_v[v["net"]].append(v)
    drop_s, drop_v, rec = set(), set(), []
    pour_sc = X.Pour(R, su) if pour else None
    cur = route
    p0 = pour_sc.score(route) if pour else None
    for n in sorted(set(by_s) | set(by_v)):
        if not n or n.startswith("<") or "\t" in n or (sig(n) == pour):
            continue
        Z = zp.get(n)
        for I in X.islands(R, n, by_s[n], by_v[n]):
            if I.pads:
                continue
            if Z is not None and any(Z.contains(Point(v["x"], v["y"])) for v in I.vias):
                continue
            ids_s = {id(s) for s in I.segs}; ids_v = {id(v) for v in I.vias}
            if pour:
                cand = dict(segments=[s for s in cur["segments"] if id(s) not in ids_s],
                            vias=[v for v in cur["vias"] if id(v) not in ids_v])
                p1 = pour_sc.score(cand)
                if p1 > p0:
                    continue
                cur, p0 = cand, p1
            drop_s |= ids_s; drop_v |= ids_v
            rec.append((n, len(I.segs), len(I.vias)))
    if not rec:
        return route, rec
    log("  prune%s: %d padless islands %s" % (" pour" if pour else "", len(rec), rec[:8]))
    return dict(route, segments=[s for s in route["segments"] if id(s) not in drop_s],
                vias=[v for v in route["vias"] if id(v) not in drop_v]), rec


# ---------------------------------------------------------------------------------------------- KiCad starved thermals
_PAD = re.compile(r"[Pp]ad (\S+) \[.*\] of (\S+)")
_ZL = re.compile(r"^Zone \[.*\] on ([^,]+)")


def starved_items(drc, human):
    """[(ref, num, x, y, zone layer)] of the KiCad starved_thermal errors the human board does not excuse."""
    import flow
    allow = collections.Counter(flow.human_starved(human))
    out = []
    for v in drc.get("violations", []):
        if v["severity"] != "error" or v["type"] != "starved_thermal":
            continue
        pad = zl = None
        for it in v["items"]:
            m = _PAD.search(it["description"])
            if m:
                pad = (m.group(2), m.group(1), it["pos"]["x"], it["pos"]["y"])
            m = _ZL.search(it["description"])
            if m:
                zl = m.group(1).strip()
        # a zone on several layers ("Zone [GND] on F.Cu and B.Cu"): the starved layer is in the description
        m = re.search(r"\(layer ([^;)]+)", v.get("description", ""))
        if m and (zl is None or " " in zl):
            zl = m.group(1).strip()
        if pad is None or zl is None:
            continue
        if allow[pad[:2]] > 0:
            allow[pad[:2]] -= 1
            continue
        out.append(pad + (zl,))
    return out


def spoke_cands(R, su, route, item, model, k=6):
    """straight own-net stubs (spokefix._stub_cands on the fill model, `pair_len` kicad) for one KiCad starved pad on
    its zone layer; only those that add no exact violation.  -> [route]."""
    import fillmodel, geomcheck, pourfix, spokefix
    ref, num, x, y, zl = item
    pads = [p for p in model.B.pads if p["ref"] == ref and p["num"] == num]
    if not pads:
        return []
    p = min(pads, key=lambda q: math.hypot(q["x"] - x, q["y"] - y))
    net = p["net"]
    fr = fillmodel.predict_route(R.g.bd, route, su, res=0.05, model=model)
    try:
        cands = spokefix._stub_cands(fr, p, net, zl)
    except Exception:       # noqa: BLE001  (no fill of that net / layer in the model)
        return []
    w = pourfix.widths(R, su, net)[0] if net in pourfix.zone_nets(su) else float(R.DEFAULT_W)
    v0 = len(geomcheck.check(R, route))
    out = []
    for L, (bx, by) in cands:
        seg = dict(net=net, layer=zl, a=[round(p["x"], 4), round(p["y"], 4)], b=[bx, by], w=w)
        rt = dict(route, segments=route["segments"] + [seg])
        if len(geomcheck.check(R, rt)) > v0:
            continue
        out.append(rt)
        if len(out) >= k:
            break
    return out


# ---------------------------------------------------------------------------------------------- copper text
def obstacle_errors(R, drc):
    """KiCad errors between routed copper and a fixed object the board model gets wrong: a copper-layer text (the
    extract keeps no text copper) or a pad of a one-pad 'unconnected-*' net (pnr/grid.py reads it as no-net).
    -> [(net, [(x, y) of the copper items], obstacle polygon, [layer indices], label)], one per copper item."""
    out = []
    for v in drc.get("violations", []):
        if v["severity"] != "error":
            continue
        cop = [i for i in v["items"] if i["description"].startswith(("Via [", "Track ["))]
        oth = [i for i in v["items"] if not i["description"].startswith(("Via [", "Track ["))]
        if len(cop) != 1 or len(oth) != 1:
            continue
        d = oth[0]["description"]
        x, y = oth[0]["pos"]["x"], oth[0]["pos"]["y"]
        T = None
        if d.startswith("PCB text"):
            m = re.search(r" on (\S+)$", d)
            tl = m.group(1) if m else None
            T = shapely.box(x - 0.55, y - 0.6, x + 0.55, y + 0.6)
            lis = [R.g.lidx[tl]] if tl in R.g.lidx else list(range(len(R.g.layers)))
        else:
            m = _PAD.search(d)
            if m and "[unconnected-" in d:
                ps = [p for p in R.g.pads if p["ref"] == m.group(2) and p["num"] == m.group(1)]
                if ps:
                    p = min(ps, key=lambda q: math.hypot(q["X"] - x, q["Y"] - y))
                    T, lis = p["poly"], sorted(p["layers"])
        if T is None:
            continue
        out.append((_net(cop[0]["description"]), (cop[0]["pos"]["x"], cop[0]["pos"]["y"]), T, lis, d[:40]))
    # one record per (net, copper position)
    seen, res = set(), []
    for e in out:
        k = (e[0], round(e[1][0], 2), round(e[1][1], 2))
        if k not in seen:
            seen.add(k); res.append(e)
    return res


def fix_obstacle(R, su, route, err, log, extra=0.0):
    """rip err's copper item (the via, or the track, at the error and the tracks ending on that via) and, for a
    signal net, reconnect the net with the obstacle as a hard keep-out (tracks on its layers; vias through a
    temporary no-via rule area).  A pour / plane net is not reconnected (its fill or pourfix joins it).
    -> route or None."""
    net, (ox, oy), T, lis, lab = err
    P = Point(ox, oy)
    rip_v = [v for v in route["vias"] if v["net"] == net and P.distance(Point(v["x"], v["y"])) < 0.05]
    if not rip_v:
        segs = [s for s in route["segments"] if s["net"] == net]
        rip_s = sorted(segs, key=lambda s: X._geom(s).distance(P))[:1] if segs else []
        rip_s = [s for s in rip_s if X._geom(s).distance(P) < 0.05]
    else:
        rip_s = [s for s in route["segments"] if s["net"] == net and any(
            math.hypot(e[0] - v["x"], e[1] - v["y"]) < 0.02 for v in rip_v for e in (s["a"], s["b"]))]
    if not rip_v and not rip_s:
        return None
    ids = {id(x) for x in rip_v + rip_s}
    cur = dict(segments=[s for s in route["segments"] if id(s) not in ids],
               vias=[v for v in route["vias"] if id(v) not in ids])
    # the padless pieces the rip leaves (near it only: a pour net has padless islands elsewhere that its fill joins)
    near = P.buffer(1.5)
    own = [I for I in X.islands(R, net, [s for s in cur["segments"] if s["net"] == net],
                                [v for v in cur["vias"] if v["net"] == net]) if not I.pads and
           any(near.intersects(X._geom(s)) for s in I.segs) or (not I.pads and any(
               near.contains(Point(v["x"], v["y"])) for v in I.vias))]
    gone = {id(x) for I in own for x in I.segs + I.vias}
    cur = dict(segments=[s for s in cur["segments"] if id(s) not in gone],
               vias=[v for v in cur["vias"] if id(v) not in gone])
    if not X.signal_nets(R)(net):
        # a pour / plane stub: pourfix re-joins what the rip strands (the one-pad 'unconnected-*' pads are named
        # during the run, so the searches see them as foreign-net copper)
        import pourfix
        log("  obstacle %s (%s): pour copper ripped (%d vias, %d tracks), pourfix rejoins" % (
            net, lab, len(rip_v), len(rip_s) + len(gone)))
        cur, _ = pourfix.run(R, cur, su, log, budget_min=4.0)
        return cur
    w = X.net_width(R, route, net)
    Tg = T.buffer(extra) if extra else T
    hard = [(Tg, w / 2 + R.clr(net), lis)]
    z = dict(rule_area=True, no_vias=True, net=None, layers=list(R.g.layers),
             outline=[dict(outer=list(Tg.buffer(R.clr(net)).envelope.exterior.coords), holes=[])])
    R.g.bd["zones"].append(z)
    try:
        ok = X.connect(R, cur, net, w, None, X.Work(), log, hard=hard)
    finally:
        R.g.bd["zones"].remove(z)
    if not ok:
        log("  obstacle %s (%s): no reconnection around it" % (net, lab))
        return None
    log("  obstacle %s (%s): ripped %d vias / %d tracks at (%.2f, %.2f), reconnected around it" % (
        net, lab, len(rip_v), len(rip_s) + len(gone), ox, oy))
    return cur


# ---------------------------------------------------------------------------------------------- pad vias
PV_R = 1.0          # mm: via sites within this distance of the stranded pad's centre
PV_STEP = 0.05


def pad_via_cands(R, su, route, log, k=2):
    """pour / plane pads and the fill groups of their net (fill model): a stub from an SMD pad's centre (on its
    layer) to a via whose disk lies inside the predicted fill of ANOTHER group of the net on another layer (a via in
    the pad when it fits): the via joins the two groups.  (Any pair counts: KiCad's count is groups - 1, and the
    model's first group is not always the largest.)  Only exactly legal candidates (no exact violation of the net
    near them, hole-to-hole to every via and drill).
    -> [(pad label, rank, added segments, added vias, (net, group, other group))], at most k per pad."""
    import pourfix
    nets = pourfix.zone_nets(su)
    if not nets:
        return []
    model = pourfix.make_model(R, su)
    fr = pourfix.predict(R, su, route, model)
    ras = fr.raster
    out = []
    VD, VR = R.VIA_D, R.VIA_DRILL
    holes = [(v["x"], v["y"], v["drill"]) for v in route["vias"]] + [(x, y, 2 * r) for x, y, r in R.g.drills]
    rr = VD / 2 + 0.05
    ring = [(rr * math.cos(a), rr * math.sin(a)) for a in [t * math.pi / 4 for t in range(8)]]
    for net in sorted(nets):
        NR = fr.nets.get(net)
        if NR is None or len(NR.groups) < 2:
            continue
        lab2g = collections.defaultdict(dict)
        for gi, G in enumerate(NR.groups):
            for lay, cs in G.cells.items():
                for c in cs:
                    lab2g[lay][int(c)] = gi

        def group_at(lay, x, y):
            if (net, lay) not in fr.labels:
                return None
            i0, j0, lab = fr.labels[(net, lay)]
            ii, jj = ras.ij(x, y)
            ii -= i0; jj -= j0
            if not (0 <= ii < lab.shape[0] and 0 <= jj < lab.shape[1]):
                return None
            return lab2g[lay].get(int(lab[ii, jj]))
        w = pourfix.widths(R, su, net)[-1]
        for gi, G in enumerate(NR.groups):
            for pn in G.pads:
                ref, num = pn.rsplit(".", 1)
                ps = [p for p in R.g.pads if p["ref"] == ref and p["num"] == num and p["net"] == net
                      and p["kind"] != "pth" and len(p["layers"]) == 1]
                for p in ps:
                    li = min(p["layers"]); L = R.g.layers[li]
                    c = (round(p["X"], 4), round(p["Y"], 4))
                    qs = []
                    n_ = int(PV_R / PV_STEP)
                    for i in range(-n_, n_ + 1):
                        for j in range(-n_, n_ + 1):
                            q = (round(c[0] + PV_STEP * i, 4), round(c[1] + PV_STEP * j, 4))
                            d = math.dist(q, c)
                            if d > PV_R:
                                continue
                            for lay in R.g.layers:
                                if lay == L:
                                    continue
                                g0 = group_at(lay, *q)
                                if g0 is None or g0 == gi:
                                    continue
                                if all(group_at(lay, q[0] + dx, q[1] + dy) == g0 for dx, dy in ring):
                                    qs.append((d, q, g0))
                                    break
                    qs.sort()
                    got = 0
                    for d, q, g0 in qs[:400]:
                        if any(math.hypot(q[0] - hx, q[1] - hy) < (VR + hd) / 2 + R.H2H + 1e-3 for hx, hy, hd in holes):
                            continue
                        segs = [] if p["poly"].buffer(-VD / 2).covers(Point(q)) else [
                            dict(net=net, layer=L, w=w, a=list(c), b=list(q))]
                        rt = dict(route, segments=route["segments"] + segs,
                                  vias=route["vias"] + [dict(net=net, x=q[0], y=q[1], d=VD, drill=VR)])
                        box = (min(c[0], q[0]) - 0.5, min(c[1], q[1]) - 0.5, max(c[0], q[0]) + 0.5, max(c[1], q[1]) + 0.5)
                        if X.local_check(R, rt, {net}, box):
                            continue
                        out.append(("%s.%s" % (ref, num), got, segs, rt["vias"][-1:], (net, gi, g0)))
                        got += 1
                        if got >= k:
                            break
    log("  padvia: %d candidates over %s" % (len(out), sorted({o[0] for o in out})[:20]))
    return out


def stitch_cands(R, su, route, log, per_pair=3, step=0.2):
    """stitching vias between two fill groups of a pour / plane net (fill model) that overlap on different layers:
    a via whose disk lies inside group A's fill on one layer and group B's on another joins them.  Only exactly
    legal vias (hole-to-hole, no exact violation near them).  -> [(label, [], [via], (net, A, B))]."""
    import numpy as np
    import pourfix
    nets = pourfix.zone_nets(su)
    model = pourfix.make_model(R, su)
    fr = pourfix.predict(R, su, route, model)
    ras = fr.raster
    VD, VR = R.VIA_D, R.VIA_DRILL
    holes = [(v["x"], v["y"], v["drill"]) for v in route["vias"]] + [(x, y, 2 * r) for x, y, r in R.g.drills]
    rr = VD / 2 + 0.05
    ring = [(rr * math.cos(a), rr * math.sin(a)) for a in [t * math.pi / 4 for t in range(8)]]
    out = []
    for net in sorted(nets):
        NR = fr.nets.get(net)
        # fill-only islands too: the model leaves them out of its count (island modes 1 / 2), but KiCad 9 reports
        # a kept island as an unconnected Zone / Zone item (test board AC)
        groups = list(NR.groups) + list(NR.islands) if NR is not None else []
        if len(groups) < 2:
            continue
        GR = {}
        for lay in R.g.layers:
            if (net, lay) not in fr.labels:
                continue
            i0, j0, lab = fr.labels[(net, lay)]
            m = np.full(lab.shape, -1, np.int32)
            for gi, G in enumerate(groups):
                cs = G.cells.get(lay)
                if cs is not None and len(cs):
                    m[np.isin(lab, list(cs))] = gi
            GR[lay] = (i0, j0, m)

        def gat(lay, x, y):
            i0, j0, m = GR[lay]
            ii, jj = ras.ij(x, y)
            ii -= i0; jj -= j0
            return int(m[ii, jj]) if 0 <= ii < m.shape[0] and 0 <= jj < m.shape[1] else -1
        got = collections.Counter()
        lays = sorted(GR)
        k = max(1, int(round(step / ras.step)))
        for a_ in range(len(lays)):
            for b_ in range(a_ + 1, len(lays)):
                L1, L2 = lays[a_], lays[b_]
                (i1, j1, m1), (i2, j2, m2) = GR[L1], GR[L2]
                # cells (global) where both layers have a group and they differ
                gi0, gj0 = max(i1, i2), max(j1, j2)
                gi1, gj1 = min(i1 + m1.shape[0], i2 + m2.shape[0]), min(j1 + m1.shape[1], j2 + m2.shape[1])
                if gi1 <= gi0 or gj1 <= gj0:
                    continue
                A = m1[gi0 - i1:gi1 - i1:k, gj0 - j1:gj1 - j1:k]
                B = m2[gi0 - i2:gi1 - i2:k, gj0 - j2:gj1 - j2:k]
                ii, jj = np.nonzero((A >= 0) & (B >= 0) & (A != B))
                for i_, j_ in zip(ii.tolist(), jj.tolist()):
                    ga, gb = int(A[i_, j_]), int(B[i_, j_])
                    pk = (min(ga, gb), max(ga, gb))
                    if got[pk] >= per_pair:
                        continue
                    x, y = ras.xy(gi0 + i_ * k, gj0 + j_ * k)
                    q = (round(x, 4), round(y, 4))
                    if not all(gat(L1, q[0] + dx, q[1] + dy) == ga and gat(L2, q[0] + dx, q[1] + dy) == gb
                               for dx, dy in ring):
                        continue
                    if any(math.hypot(q[0] - hx, q[1] - hy) < (VR + hd) / 2 + R.H2H + 1e-3 for hx, hy, hd in holes):
                        continue
                    v = dict(net=net, x=q[0], y=q[1], d=VD, drill=VR)
                    rt = dict(route, vias=route["vias"] + [v])
                    if X.local_check(R, rt, {net}, (q[0] - 0.5, q[1] - 0.5, q[0] + 0.5, q[1] + 0.5)):
                        continue
                    got[pk] += 1
                    out.append(("%s_g%d-g%d" % (net[-8:], pk[0], pk[1]), [], [v], (net, ga, gb)))
    log("  stitch: %d candidate vias over %d group pairs" % (len(out), len(got)))
    return out


def kfill_cands(R, su, route, fills, log, per_pair=3):
    """KiCad's own zone fill (fills: {net: [[layer, rings]]}, kicad/kfills_nets.py) -> the net's connected
    components (fill pieces joined through own-net vias, PTH pads and copper islands: exactroute.islands) and, for
    each pair of components whose fill pieces overlap on different layers, stitching vias whose disk lies inside
    both pieces (exactly legal: hole-to-hole, no exact violation near).  -> [(label, [], [via], (net, A, B))]."""
    from shapely.geometry import Polygon
    VD, VR = R.VIA_D, R.VIA_DRILL
    holes = [(v["x"], v["y"], v["drill"]) for v in route["vias"]] + [(x, y, 2 * r) for x, y, r in R.g.drills]
    out = []
    for net, pieces in sorted(fills.items()):
        P = []
        for lay, rings in pieces:
            try:
                A = Polygon(rings[0], rings[1:]).buffer(0)
            except Exception:       # noqa: BLE001
                continue
            if not A.is_empty:
                P.append((lay, A))
        if len(P) < 2:
            continue
        par = list(range(len(P)))

        def f(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        tree = shapely.STRtree([A for _, A in P])
        segs = [s for s in route["segments"] if s["net"] == net]
        vias = [v for v in route["vias"] if v["net"] == net]
        for I in X.islands(R, net, segs, vias):
            hit = set()
            for v in I.vias:
                for k in tree.query(Point(v["x"], v["y"]), predicate="intersects"):
                    hit.add(int(k))
            for s in I.segs:
                for k in tree.query(X._geom(s), predicate="intersects"):
                    if P[int(k)][0] == s["layer"]:
                        hit.add(int(k))
            for p in I.pads:
                lays = {R.g.layers[li] for li in p["layers"] if li < len(R.g.layers)}
                for k in tree.query(p["poly"], predicate="intersects"):
                    if P[int(k)][0] in lays:
                        hit.add(int(k))
            hit = sorted(hit)
            for k in hit[1:]:
                par[f(hit[0])] = f(k)
        comps = sorted({f(k) for k in range(len(P))})
        if len(comps) < 2:
            continue
        log("  kstitch %s: %d KiCad fill pieces in %d components" % (net, len(P), len(comps)))
        got = collections.Counter()
        inner = [A.buffer(-(VD / 2 + 0.02)) for _, A in P]
        for a in range(len(P)):
            for b in range(a + 1, len(P)):
                ca, cb = f(a), f(b)
                if ca == cb or P[a][0] == P[b][0] or inner[a].is_empty or inner[b].is_empty:
                    continue
                pk = (min(ca, cb), max(ca, cb))
                if got[pk] >= per_pair or not inner[a].intersects(inner[b]):
                    continue
                Z = inner[a].intersection(inner[b])
                pts = [Z.representative_point()]
                for g in list(getattr(Z, "geoms", [Z]))[:6]:
                    if hasattr(g, "exterior"):
                        pts += [g.representative_point(), g.centroid]
                for q in pts:
                    if got[pk] >= per_pair or not Z.buffer(1e-6).contains(q):
                        continue
                    x, y = round(q.x, 4), round(q.y, 4)
                    if any(math.hypot(x - hx, y - hy) < (VR + hd) / 2 + R.H2H + 1e-3 for hx, hy, hd in holes):
                        continue
                    v = dict(net=net, x=x, y=y, d=VD, drill=VR)
                    rt = dict(route, vias=route["vias"] + [v])
                    if X.local_check(R, rt, {net}, (x - 0.5, y - 0.5, x + 0.5, y + 0.5)):
                        continue
                    got[pk] += 1
                    out.append(("%s_c%d-c%d" % (net[-8:], pk[0], pk[1]), [], [v], (net, ca, cb)))
    log("  kstitch: %d candidate vias" % len(out))
    return out


BR_MAX = 5.0        # mm: longest bridge track (kbridge)
BR_PER_PAIR = 4     # legal candidates kept per pair of components


def _octi(p, q):
    """[[p, q]] and the two 45-degree doglegs from p to q (octilinear 2-segment paths)."""
    (x0, y0), (x1, y1) = p, q
    dx, dy = x1 - x0, y1 - y0
    out = [[p, q]]
    adx, ady = abs(dx), abs(dy)
    if adx > 1e-3 and ady > 1e-3 and abs(adx - ady) > 1e-3:
        m = min(adx, ady)
        sx, sy = math.copysign(1, dx), math.copysign(1, dy)
        out.append([p, (x0 + sx * m, y0 + sy * m), q])                 # diagonal first
        out.append([p, (x1 - sx * m, y1 - sy * m), q])                 # straight first
    return out


def _pairs(A, B, max_len, k=8, step=0.4):
    """[(p, q)]: point pairs p in A, q the nearest point of B, for the nearest pair and up to k points of A's boundary
    within max_len of B (spread along it), shortest first."""
    from shapely.ops import nearest_points
    p, q = nearest_points(A, B)
    out = [(p.coords[0], q.coords[0])]
    try:
        near = A.boundary.intersection(B.buffer(max_len, 8))
    except Exception:       # noqa: BLE001
        return out
    pts = []
    for g in getattr(near, "geoms", [near]):
        if g.is_empty or g.length <= 0:
            continue
        n = max(1, int(g.length / step))
        pts += [g.interpolate(t * g.length / n) for t in range(n + 1)]
    if not pts:
        return out
    pts.sort(key=lambda P_: B.distance(P_))
    pick = []
    for P_ in pts:
        if all(P_.distance(Q) > 1.0 for Q in pick):
            pick.append(P_)
        if len(pick) >= k:
            break
    for P_ in pick:
        q = nearest_points(P_, B)[1]
        out.append((P_.coords[0], q.coords[0]))
    return out


def kbridge_cands(R, su, route, fills, log, max_len=BR_MAX, per_pair=BR_PER_PAIR, push=0, push_tries=4, only_box=None):
    """kstitch v2 (I101): join KiCad fill pieces / stranded copper islands of a pour net that one stitching via
    cannot reach (no overlap on two layers): a short octilinear track, with a via at one or both ends.
    Components as in kfill_cands (fill pieces joined through own-net copper); copper islands of the net that touch no
    fill piece (a pad the fill does not reach) are components too.  For each piece x of a non-main component and each
    piece y of another component within max_len:
      same layer:      track x -> y on that layer;
      via in y:        a via inside y (its disk inside y's fill), track on x's layer from the via into x;
      via in x:        the mirror;
      via in both:     a via in each, track on any routing layer between them.
    Track ends lie inside the fill piece (by half the track width) or on the island's copper.  Every candidate is
    exactly legal on the board (local_check, via hole-to-hole).  -> [(label, [seg], [via], (net, ca, cb))], the
    shortest first.
    push=k (stage kpush): a bridge blocked only by 1..k signal nets is taken with those nets cut where it crosses
    them and re-joined by a direct exact join (pnr/toolbox/netplan.py); such a candidate's segs is None and its
    vias slot carries the whole new route.
    only_box (x0, y0, x1, y1): bridges only from pieces that meet the box (clusterplan's pour member, I102f)."""
    from shapely.geometry import Polygon, LineString
    from shapely.ops import nearest_points
    VD, VR = R.VIA_D, R.VIA_DRILL
    holes = [(v["x"], v["y"], v["drill"]) for v in route["vias"]] + [(x, y, 2 * r) for x, y, r in R.g.drills]
    layers = list(R.g.layers)
    out = []
    for net, pieces in sorted(fills.items()):
        w = X.net_width(R, route, net)
        P = []          # (layer, area, kind) kind: fill | cu
        for lay, rings in pieces:
            try:
                A = Polygon(rings[0], rings[1:]).buffer(0)
            except Exception:       # noqa: BLE001
                continue
            if not A.is_empty and lay in layers:
                P.append((lay, A, "fill"))
        if not P:
            continue
        nf = len(P)
        par = list(range(nf))

        def f(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        tree = shapely.STRtree([A for _, A, _ in P])
        segs = [s for s in route["segments"] if s["net"] == net]
        vias = [v for v in route["vias"] if v["net"] == net]
        for I in X.islands(R, net, segs, vias):
            hit = set()
            for v in I.vias:
                for k in tree.query(Point(v["x"], v["y"]), predicate="intersects"):
                    hit.add(int(k))
            for s in I.segs:
                for k in tree.query(X._geom(s), predicate="intersects"):
                    if P[int(k)][0] == s["layer"]:
                        hit.add(int(k))
            for p in I.pads:
                lays = {R.g.layers[li] for li in p["layers"] if li < len(R.g.layers)}
                for k in tree.query(p["poly"], predicate="intersects"):
                    if P[int(k)][0] in lays:
                        hit.add(int(k))
            hit = sorted(hit)
            if hit:
                for k in hit[1:]:
                    par[f(hit[0])] = f(k)
            elif I.pads:
                # a stranded copper island (a pad the fill does not reach): its own component
                c0 = len(P)
                for p in I.pads:
                    for li in sorted(p["layers"]):
                        if li < len(layers):
                            P.append((layers[li], p["poly"], "cu"))
                for s in I.segs:
                    P.append((s["layer"], X._geom(s).buffer(s["w"] / 2), "cu"))
                par += [c0] * (len(P) - c0)
        comp = [f(k) if k < nf else par[k] for k in range(len(P))]
        cs = collections.defaultdict(float)
        for k, (_, A, _) in enumerate(P):
            cs[comp[k]] += A.area
        if len(cs) < 2:
            continue
        main = max(cs, key=cs.get)
        log("  kbridge %s: %d pieces (%d fill) in %d components, main %.1f mm2" % (net, len(P), nf, len(cs), cs[main]))
        trk_in = [A.buffer(-(w / 2 + 0.02)) if kd == "fill" else A for _, A, kd in P]
        via_in = [A.buffer(-(VD / 2 + 0.02)) if kd == "fill" else None for _, A, kd in P]
        allt = shapely.STRtree([A for _, A, _ in P])
        cands = collections.defaultdict(list)
        sig = X.signal_nets(R)
        blocked = []        # push: (segs, vias, blocker signal nets) of bridges blocked only by signal copper
        import geomcheck
        seg_tree = shapely.STRtree([X._geom(s) for s in route["segments"]])
        via_tree = shapely.STRtree([Point(v["x"], v["y"]) for v in route["vias"]])

        def viols(sg, vs):
            """exact violations of the new items against the copper near them (None: a via hole-to-hole clash)."""
            for v in vs:
                if any(math.hypot(v["x"] - hx, v["y"] - hy) < (VR + hd) / 2 + R.H2H + 1e-3 for hx, hy, hd in holes):
                    return None
            if len(vs) == 2 and math.hypot(vs[0]["x"] - vs[1]["x"], vs[0]["y"] - vs[1]["y"]) < VR + R.H2H + 1e-3:
                return None
            pts = [s["a"] for s in sg] + [s["b"] for s in sg] + [(v["x"], v["y"]) for v in vs]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            bx = shapely.box(min(xs), min(ys), max(xs), max(ys)).buffer(R.CLR_MAX + 2.0)
            # only the copper near the new items (a pour net has thousands of segments; own-net copper never
            # conflicts, other-net copper further away cannot)
            sub = dict(segments=[route["segments"][int(k)] for k in seg_tree.query(bx)] + sg,
                       vias=[route["vias"][int(k)] for k in via_tree.query(bx)] + vs)
            near = bx.buffer(-1.5)
            return [e for e in geomcheck.check(R, sub) if (e[0] == net or e[1] == net)
                    and near.contains(Point(e[3], e[4]))]

        def legal(sg, vs):
            e = viols(sg, vs)
            if e is None:
                return False
            if e and push:
                blk = {(a if a != net else b) for a, b, *_ in e}
                if len(blk) <= push and all(m and not m.startswith("<") and sig(m) for m in blk):
                    blocked.append((sg, vs, sorted(blk)))
            return not e

        def mk(path, lay):
            return [dict(net=net, layer=lay, w=w, a=[round(a[0], 4), round(a[1], 4)], b=[round(b[0], 4), round(b[1], 4)])
                    for a, b in zip(path[:-1], path[1:]) if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4]

        def via(q):
            return dict(net=net, x=round(q.x, 4), y=round(q.y, 4), d=VD, drill=VR)

        for x in range(len(P)):
            cx = comp[x]
            if cx == main:
                continue
            Lx, Ax, kx = P[x]
            if only_box is not None and not Ax.intersects(shapely.box(*only_box)):
                continue
            for y in allt.query(Ax, predicate="dwithin", distance=max_len):
                y = int(y); cy = comp[y]
                if cy == cx:
                    continue
                pk = (min(cx, cy), max(cx, cy))
                Ly, Ay, ky = P[y]
                if len(cands[pk]) >= 3 * per_pair:
                    continue
                tries = []
                Ex, Ey = trk_in[x], trk_in[y]
                if Lx == Ly and not Ex.is_empty and not Ey.is_empty:
                    for p, q in _pairs(Ex, Ey, max_len):
                        tries.append(("t", [(p, q, Lx)], []))
                Vy = via_in[y]
                if Vy is not None and not Vy.is_empty and not Ex.is_empty and Lx != Ly:
                    for q, p in _pairs(Vy, Ex, max_len):
                        tries.append(("vt", [(q, p, Lx)], [Point(q)]))
                Vx = via_in[x]
                if Vx is not None and not Vx.is_empty and not Ey.is_empty and Lx != Ly:
                    for p, q in _pairs(Vx, Ey, max_len):
                        tries.append(("tv", [(p, q, Ly)], [Point(p)]))
                if Vx is not None and Vy is not None and not Vx.is_empty and not Vy.is_empty:
                    for p, q in _pairs(Vx, Vy, max_len, k=4):
                        for Lc in layers:
                            tries.append(("vv" + Lc[:2], [(p, q, Lc)], [Point(p), Point(q)]))
                if Lx != Ly and not Ex.is_empty and not Ey.is_empty and (Vx is None or Vy is None):
                    # a pad / copper island on another layer than its target (no via inside a pad): track on x's
                    # layer to a via beside the gap, track on y's layer from it (via at the gap's midpoint, shifted
                    # across it)
                    for p, q in _pairs(Ex, Ey, max_len, k=3):
                        dx, dy = q[0] - p[0], q[1] - p[1]
                        d = math.hypot(dx, dy) or 1.0
                        nx, ny = -dy / d, dx / d
                        for off in (0.0, 0.6, -0.6, 1.2, -1.2):
                            for t_ in (0.5, 0.25, 0.75):
                                m = (p[0] + dx * t_ + nx * off, p[1] + dy * t_ + ny * off)
                                tries.append(("tvt", [(p, m, Lx), (m, q, Ly)], [Point(m)]))
                for kind, legs, vq in tries:
                    if len(legs) > 1:
                        if sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b, _ in legs) > max_len:
                            continue
                        paths = [None]
                    else:
                        (a, b, lay), = legs
                        L = math.hypot(b[0] - a[0], b[1] - a[1])
                        if L > max_len:
                            continue
                        paths = _octi(a, b)
                    for path in paths:
                        sg = mk(path, lay) if path is not None else [x for a_, b_, l_ in legs for x in mk([a_, b_], l_)]
                        vs = [via(q) for q in vq]
                        if not sg and not vs:
                            continue
                        nb = len(blocked)
                        if legal(sg, vs):
                            cost = sum(math.hypot(s["b"][0] - s["a"][0], s["b"][1] - s["a"][1]) for s in sg) + 1.0 * len(vs)
                            cands[pk].append((cost, "%s_%s_c%d-c%d" % (net[-8:], kind, pk[0], pk[1]), sg, vs,
                                              (net, cx, cy)))
                            break
                        if len(blocked) > nb:
                            cost = sum(math.hypot(s["b"][0] - s["a"][0], s["b"][1] - s["a"][1]) for s in sg) + 1.0 * len(vs)
                            blocked[-1] = (cost, kind, pk, (net, cx, cy)) + blocked[-1]
        if push and blocked:
            # bridges blocked only by 1..push signal nets: cut the blockers where the bridge crosses them
            # (netplan.strip_cut) and re-join each with a direct exact join (everything else hard, the bridge too)
            import os, sys
            tbd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toolbox")
            if tbd not in sys.path:
                sys.path.append(tbd)
            import netplan as NP

            class _S:
                pass
            S_ = _S(); S_.R = R; S_.pourguard = True
            tried = collections.Counter()
            for cost, kind, pk, gg, sg, vs, blk in sorted(blocked, key=lambda t: (len(t[6]), t[0])):
                if cands.get(pk) or tried[pk] >= push_tries:
                    continue
                tried[pk] += 1
                cur = dict(segments=list(route["segments"]) + sg, vias=list(route["vias"]) + vs)
                ok = True
                for m in blk:
                    n0 = NP.n_islands(R, m, route)
                    NP.strip_cut(S_, cur, m, net, sg, vs)
                    NP.prune_net(R, cur, m)
                    try:
                        r = NP.direct(S_, cur, m, X.net_width(R, route, m), 150.0, lambda *a: None)
                    except Exception:       # noqa: BLE001
                        r = None
                    if r is None:
                        ok = False; break
                    cur["segments"] += r[0]; cur["vias"] += r[1]
                    if NP.n_islands(R, m, cur) > n0:
                        ok = False; break
                if not ok:
                    continue
                # the whole change, judged near it: no violation of the pour net or of a moved blocker
                chg = [s_ for s_ in cur["segments"] if s_["net"] in blk] + sg
                bxs = [X._geom(s_).bounds for s_ in chg] + [(v["x"], v["y"], v["x"], v["y"]) for v in vs]
                box = (min(b[0] for b in bxs), min(b[1] for b in bxs), max(b[2] for b in bxs), max(b[3] for b in bxs))
                if X.local_check(R, cur, set(blk) | {net}, box):
                    continue
                full = dict(segments=[s_ for s_ in route["segments"] if s_["net"] not in blk] +
                            [s_ for s_ in cur["segments"] if s_["net"] in blk] + sg,
                            vias=[v_ for v_ in route["vias"] if v_["net"] not in blk] +
                            [v_ for v_ in cur["vias"] if v_["net"] in blk] + vs)
                cands[pk].append((cost + 5.0, "%s_push%s_c%d-c%d" % (net[-8:], kind, pk[0], pk[1]), None, full, gg))
                log("    push %s: bridge %s through %s, blockers re-joined" % (pk, kind, ",".join(blk)))
        for c in sorted(cs, key=cs.get):
            if c == main:
                continue
            ks = [k for k in range(len(P)) if comp[k] == c]
            bb = shapely.union_all([P[k][1] for k in ks]).bounds
            nc_ = sum(len(v) for pk, v in cands.items() if c in pk)
            log("    comp %d: %.2f mm2 %s (%.1f,%.1f)-(%.1f,%.1f) %s: %d legal bridges" % (
                c, cs[c], ",".join(sorted({P[k][0] for k in ks})), bb[0], bb[1], bb[2], bb[3],
                "cu" if P[ks[0]][2] == "cu" else "fill", nc_))
        for pk, lst in cands.items():
            lst.sort(key=lambda t: t[0])
            seen = set()
            k = 0
            for cost, lab, sg, vs, g in lst:
                if sg is None:
                    out.append((cost, lab, sg, vs, g)); k += 1      # a push candidate: vs is the whole route
                    if k >= per_pair:
                        break
                    continue
                key = (tuple(tuple(s["a"]) + tuple(s["b"]) for s in sg), tuple((v["x"], v["y"]) for v in vs))
                if key in seen:
                    continue
                seen.add(key)
                out.append((cost, lab, sg, vs, g)); k += 1
                if k >= per_pair:
                    break
    out.sort(key=lambda t: t[0])
    log("  kbridge: %d candidates" % len(out))
    return [(lab, sg, vs, g) for _, lab, sg, vs, g in out]


# ---------------------------------------------------------------------------------------------- baseline
def _vk(v):
    return (v[0], v[1], v[2], round(v[3], 3), round(v[4], 3))


class _ignore_base:
    """context: geomcheck.check (and so exactroute.local_check and every stage's accept test) leaves out the exact
    violations the current copper already has.  The reused stages reject any change near a pre-existing violation
    of the same net (test board A: one GND track / via at a no-net pad blocks every GND join); KiCad gates the result."""

    def __init__(self):
        import geomcheck
        self.G = geomcheck
        self.orig = geomcheck.check
        self.base = set()

    def set(self, R, route):
        self.base = {_vk(v) for v in self.orig(R, route)}

    def __enter__(self):
        orig, me = self.orig, self

        def check(R, route, eps=None):
            return [v for v in orig(R, route, eps) if _vk(v) not in me.base]
        self.G.check = check
        return self

    def __exit__(self, *a):
        self.G.check = self.orig


# ---------------------------------------------------------------------------------------------- driver
def run(board, su, route, drc, judge, human=None, log=print, budget_s=3600.0, stages=("nc", "unrouted", "windows", "pour", "prune"), on_keep=None,
        diag=None, fills=None):
    """the gated stages of the module doc.  judge(route, tag) -> KiCad summary dict.  -> (route, info)."""
    import wb, determ
    import unrouted, pourfix, spokefix, flow
    # budgets are wall clock here (determ off): the virtual clock under-charges the replan oracle's full re-routes
    determ.ON = False
    t0 = time.time()
    R = wb.context(board, su)
    sd0 = flow.summarize_drc(drc, human)
    best = kitems(sd0)
    info = dict(before=dict(errors=sd0["errors"], unconnected=sd0["unconnected"], by_type=sd0["errors_by_type"]),
                stages=[])
    # diag: None/True = diagnose here; False = skip (three gridless searches per signal open: minutes on a big
    # board, I101); a list = a diagnosis of this copper already made by the caller (I104 recipe picks stages from it)
    if diag is None or diag is True:
        info["diagnosis"] = diagnose(R, su, route, drc, log)
    elif diag is False:
        info["diagnosis"] = []
    else:
        info["diagnosis"] = diag
    log("closeopens: KiCad %d / %d; open classes %s" % (sd0["errors"], sd0["unconnected"],
                                                      dict(collections.Counter(d["cls"] for d in info["diagnosis"]))))
    k = [0]
    ign = _ignore_base()
    last = dict(drc=drc, fills=fills)

    def gate(name, new, parts=None):
        """keep `new` iff KiCad items drop; parts: [(label, fn(route) -> route)] for the net-by-net retry."""
        nonlocal route, best
        if new is route or new == route:
            info["stages"].append(dict(stage=name, kept=False, why="no change")); return
        k[0] += 1
        sd = judge(new, "%02d_%s" % (k[0], name))
        it = kitems(sd)
        keep = it < best
        log("closeopens %s: KiCad %d / %d (items %d -> %d): %s" % (name, sd["errors"], sd["unconnected"], best, it,
                                                                   "KEEP" if keep else "reject"))
        info["stages"].append(dict(stage=name, kept=keep, errors=sd["errors"], unconnected=sd["unconnected"],
                                   by_type=sd["errors_by_type"]))
        if keep:
            route, best = new, it
            ign.set(R, route)
            if sd.get("_drc") is not None:
                last["drc"] = sd["_drc"]
            last["fills"] = sd.get("_fills")
            if on_keep is not None:
                on_keep(route, "%02d_%s" % (k[0], name))
            info["after"] = dict(errors=sd["errors"], unconnected=sd["unconnected"], by_type=sd["errors_by_type"])
        elif parts:
            for lab, fn in parts:
                if time.time() - t0 > budget_s:
                    break
                try:
                    n2 = fn(route)
                except Exception as e:     # noqa: BLE001
                    log("  %s/%s error %r" % (name, lab, e)); continue
                if n2 is not route and n2 != route:
                    gate("%s_%s" % (name, lab[:24].replace("/", "_")), n2)

    # the NC nets carry their KiCad names on the judge router for the whole run (every stage sees them as nets)
    named = _named(R, nc_nets(R, single=True))
    named.__enter__()
    ign.__enter__()
    ign.set(R, route)
    try:
        for st in stages:
            if time.time() - t0 > budget_s:
                break
            if st == "nc":
                new, fixed = close_nc(R, su, route, log)
                gate("nc", new, [(n, lambda rt, n=n: close_nc(R, su, rt, log, {n})[0]) for n in fixed])
            elif st == "unrouted3":
                # the replan oracle with wider limits (4 blocker nets per set, 6 moved together, more sets / tries)
                import replan as rp
                old = (rp.MAX_B, rp.MAX_SETS, rp.MAX_TRIES, rp.MAX_MOVE)
                rp.MAX_B, rp.MAX_SETS, rp.MAX_TRIES, rp.MAX_MOVE = 4, 10, 24, 6
                try:
                    todo = [n for n, _, _ in unrouted.items(R, route)]
                    new = route
                    for n in todo:
                        if time.time() - t0 > budget_s * 0.8:
                            break
                        b0 = best
                        n2 = _unrouted_one(R, su, route, n, log, UNROUTED_MIN * 4)
                        if n2 is not route:
                            gate("unrouted3_%s" % n[-16:], n2)
                finally:
                    rp.MAX_B, rp.MAX_SETS, rp.MAX_TRIES, rp.MAX_MOVE = old
            elif st in ("unrouted", "unrouted2"):
                # one net at a time, a small budget each (one hard net must not eat the stage); unrouted2: a second
                # round over what is left, 3x the budget per net
                bud = UNROUTED_MIN * (3 if st == "unrouted2" else 1)
                todo = [n for n, _, _ in unrouted.items(R, route)]
                # nets an earlier phase already tried go last
                todo = [n for n in todo if n not in UNROUTED_LAST] + [n for n in todo if n in UNROUTED_LAST]
                new, fixed = route, []
                for n in todo:
                    if time.time() - t0 > budget_s * 0.7:
                        break
                    n2 = _unrouted_one(R, su, new, n, log, bud)
                    if n2 is not new:
                        new = n2; fixed.append(n)
                info[st] = dict(todo=todo, fixed=fixed)
                gate(st, new, [(n, lambda rt, n=n, bud=bud: _unrouted_one(R, su, rt, n, log, bud))
                                       for n in fixed] if len(fixed) > 1 else None)
            elif st == "windows":
                nets = [n for n, _, _ in unrouted.items(R, route)]
                if nets:
                    def keep(wid, new):
                        b0 = best
                        gate(wid, new)
                        return best < b0, route
                    _, acc = close_windows(board, su, route, nets, log, min(1800.0, budget_s - (time.time() - t0)),
                                           keep=keep)
                    info["windows"] = acc
            elif st == "kspoke":
                # KiCad's own starved_thermal reports (the fill model misses some, e.g. zones of non-pour nets):
                # straight stubs into the zone's fill, each KiCad-gated
                import fillmodel
                model = fillmodel.FillModel(R.g.bd, pair_len="kicad")
                for item in starved_items(last["drc"], human):
                    if time.time() - t0 > budget_s:
                        break
                    for j, rt in enumerate(spoke_cands(R, su, route, item, model)[:3]):
                        b0 = best
                        gate("kspoke_%s.%s_%s_%d" % (item[0], item[1], item[4], j), rt)
                        if best < b0:
                            break
            elif st == "winrepair":
                # the I096 stage again on the current copper (its remaining errors: crossings), KiCad-gated
                import winrepair as W
                ign.__exit__()          # winrepair must see the existing violations: they are its residue
                try:
                    new, wi = W.repair(board, su, route, min(1200.0, budget_s - (time.time() - t0)), log)
                finally:
                    ign.__enter__()
                gate("winrepair", new)
            elif st == "h2h":
                # same-net vias closer than hole-to-hole (KiCad error; geomcheck skips the own net): drop one when
                # the net's zone-aware island count does not grow (winrepair.dedup_vias)
                import winrepair as W
                new, nrem = W.dedup_vias(R, route, log)
                gate("h2h", new)
            elif st in ("padvia", "stitch", "kstitch", "kbridge", "kbridge2", "kbridge3", "kpush", "kpush2"):
                par, ntry = {}, {}
                if st != "padvia" and st != "stitch" and last.get("fills") is None:
                    sd_ = judge(route, "%02d_kfills" % k[0])
                    last["fills"] = sd_.get("_fills")

                def f(x):
                    while par.get(x, x) != x:
                        x = par[x]
                    return x
                if st == "padvia":
                    cands = pad_via_cands(R, su, route, log)
                elif st == "stitch":
                    cands = [(lab, 0, segs, vias, g) for lab, segs, vias, g in stitch_cands(R, su, route, log)]
                elif st == "kstitch":
                    cands = [(lab, 0, segs, vias, g) for lab, segs, vias, g in
                             kfill_cands(R, su, route, last.get("fills") or {}, log)]
                else:
                    # kbridge2 / kbridge3: another round on the refilled copper, longer bridges allowed
                    ml = {"kbridge": BR_MAX, "kbridge2": BR_MAX * 1.6, "kbridge3": BR_MAX * 2.4,
                          "kpush": BR_MAX, "kpush2": BR_MAX * 1.6}[st]
                    cands = [(lab, 0, segs, vias, g) for lab, segs, vias, g in
                             kbridge_cands(R, su, route, last.get("fills") or {}, log, max_len=ml,
                                           push=2 if st.startswith("kpush") else 0)]
                for lab, rank, segs, vias, (net, ga, gb) in cands:
                    if time.time() - t0 > budget_s:
                        break
                    if f((net, ga)) == f((net, gb)):
                        continue            # these two fill groups were joined already
                    pk = tuple(sorted([f((net, ga)), f((net, gb))]))
                    ntry[pk] = ntry.get(pk, 0) + 1
                    if ntry[pk] > 3:
                        continue            # at most 3 KiCad tries per pair of groups
                    b0 = best
                    gate("%s_%s_%d" % (st, lab, rank), vias if segs is None else
                         dict(route, segments=route["segments"] + segs, vias=route["vias"] + vias))
                    if best < b0:
                        par[f((net, ga))] = f((net, gb))
            elif st == "obstacle":
                for err in obstacle_errors(R, last["drc"]):
                    for ex in (0.0, 0.2):
                        b0 = best
                        try:
                            rt = fix_obstacle(R, su, route, err, log, extra=ex)
                        except Exception as e:     # noqa: BLE001
                            log("  obstacle error %r" % (e,)); rt = None
                        if rt is not None:
                            gate("obst_%s_%.1f" % (err[0][-12:], ex), rt)
                        if best < b0 or not X.signal_nets(R)(err[0]):
                            break
            elif st == "prune":
                new, rec = prune(R, su, route, log)
                gate("prune", new)
                new, rec = prune(R, su, route, log, pour=True)
                gate("prune_pour", new)
            elif st == "pour":
                if pourfix.zone_nets(su):
                    new, pi = pourfix.run(R, route, su, log, budget_min=10.0)
                    gate("pourfix", new)
                    new, si = spokefix.exact_stage(R, route, su, log, allow=flow.human_starved(human))
                    gate("spoke", new)
    finally:
        ign.__exit__()
        named.__exit__()
    info["time_s"] = round(time.time() - t0, 1)
    info["final_items"] = best
    return route, info


UNROUTED_MIN = 3.0      # wall minutes per open net in the unrouted stage
UNROUTED_LAST = set()   # nets tried by an earlier phase (driver --tried): they go last


def _unrouted_one(R, su, route, net, log, budget_min=UNROUTED_MIN):
    """unrouted.run restricted to one net.  -> route (the same object when nothing was fixed)."""
    import unrouted
    orig = unrouted.items
    try:
        unrouted.items = lambda R_, rt: [x for x in orig(R_, rt) if x[0] == net]
        new, ui = unrouted.run(R, route, su, log=log, budget_min=budget_min)
    finally:
        unrouted.items = orig
    return new if ui.get("fixed") else route
