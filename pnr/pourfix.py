"""pourfix.py - exact pour-group repair on the exported copper (research 2026-11-21_pour_residuals.md).

The PGN loop (pnr/pgn.py) works on the router lattice.  What reaches KiCad is the exported copper after pull-tight,
the exact geometry loop, spoke stubs and (optionally) the exact fix stage, and that copper still has stranded pour
groups: groups the PGN loop ended with (its stop rules / budgets), and groups opened by export / pull / exact moves.
This stage works on that final copper with every other item fixed:

  1. the fill model (pnr/fillmodel.py, 0.05 mm) on the copper gives each pour / plane net's groups;
  2. for each stranded group (smallest first) an own-net track is routed in EXACT free space (exactroute's free-space
     raster and octilinear A*, KiCad clearances, vias where the via disk is clear) from the group to the net's main
     group.  Both path ends must lie on copper the fill model puts in the group: inside an own pad / via / track, or
     at least END_DEPTH deep inside the group's predicted fill (KiCad joins a track to a fill only through its end
     points);
  3. a repair is kept only when geomcheck finds no violation involving the net near it and the fill model on the
     new copper predicts fewer pour unconnected items + starved thermals in total than before (a new track can cut
     another pour net's fill: that is caught here).

Nothing is ripped up: signal copper never moves, so the stage cannot add router conflicts.  Width: the PGN width
(the net's width capped at pgn_max_w, at least the board default), then the board default width if that does not
route.  Each repair is a separate own-net piece (like plane / pour stubs).

Opt-in: setup "pour_fix": true (only in the PGN path of flow.py, after the optional exact fix stage, before the
single KiCad round).  Budget "pour_fix_min" (default 10) on determ.now() (virtual work clock in deterministic mode);
every order is sorted, so the result is repeatable.

CLI (offline, on a finished run):
  python pnr/pourfix.py <board> <route.json> <setup.json> <out_route.json> [--deterministic] [--budget-min M]
"""
import math, json, os, sys, time
import numpy as np
from scipy import ndimage

import collections
from shapely.geometry import Point
from shapely.ops import nearest_points

import determ
import exactroute as xr
import fillmodel as fm
import geomcheck
import pull

END_DEPTH = 0.1         # mm: a path end in fill must be this deep inside the predicted fill (anchor margin)
BOXES = (2.0, 5.0, 10.0)  # mm: search boxes = group box grown by these, until the main group is inside
TOUCH = 0.005           # mm: a track end joins other copper only when its round cap overlaps it by this much
JOIN_GAP = 0.1          # mm: free ends at most this far from own copper (cap to copper) get a join segment


def zone_nets(su):
    return set(su.get("pour_nets", {})) | set(su.get("planes", {}))


def make_model(R, su, **kw):
    """the fill model of the pour stages.  Setup "fill_kicad": true adds KiCad's spoke-pair length (pair_len 'kicad')
    and same-net zone rules (same_net_zones 'kicad'): research 2026-11-22_test board B.md."""
    if su.get("fill_kicad"):
        kw = dict(dict(pair_len="kicad", same_net_zones="kicad"), **kw)
    return fm.FillModel(R.g.bd, **kw)


def predict(R, su, route, model):
    if determ.ON:
        determ.charge(determ.FILL_S)
    return fm.predict_route(R.g.bd, route, su, res=0.05, model=model)


def score(fr, nets):
    return sum(r.unconnected for n, r in fr.nets.items() if n in nets) + len(fr.starved)


def widths(R, su, net):
    """track widths to try (exported widths): the PGN width, then the board default."""
    want = max(min(float(su.get("widths", {}).get(net, R.DEFAULT_W)), float(su.get("pgn_max_w", 0.3))), R.DEFAULT_W)
    out = [round(want, 4)]
    if R.DEFAULT_W < want - 1e-6:
        out.append(round(R.DEFAULT_W, 4))
    return out


def group_masks(fr, net, G):
    """{layer: (i0, j0, bool crop)} the group's cells on the fill model raster, and the same eroded by END_DEPTH."""
    out = {}
    s = fr.raster.step
    k = max(1, int(round(END_DEPTH / s)))
    for layer, cs in G.cells.items():
        if (net, layer) not in fr.labels or not len(cs):
            continue
        i0, j0, lab = fr.labels[(net, layer)]
        m = np.isin(lab, list(cs))
        if not m.any():
            continue
        deep = ndimage.binary_erosion(m, iterations=k, border_value=0)
        out[layer] = (i0, j0, m, deep)
    return out


def group_bbox(fr, gm):
    s = fr.raster.step
    bb = None
    for layer, (i0, j0, m, deep) in gm.items():
        ii, jj = np.nonzero(m)
        if not len(ii):
            continue
        b = (fr.raster.x0 + (j0 + jj.min()) * s, fr.raster.y0 + (i0 + ii.min()) * s,
             fr.raster.x0 + (j0 + jj.max() + 1) * s, fr.raster.y0 + (i0 + ii.max() + 1) * s)
        bb = b if bb is None else xr._union(bb, b)
    return bb


def sample(fr, gm, ras, layers):
    """(NL, H, W) uint8 on the exact raster: cell centre on the group's deep cells (fill / copper eroded by
    END_DEPTH)."""
    M = np.zeros((ras.NL, ras.H, ras.W), np.uint8)
    s = fr.raster.step
    J = np.floor((ras.xs - fr.raster.x0) / s).astype(np.int64)
    I = np.floor((ras.ys - fr.raster.y0) / s).astype(np.int64)
    for layer, (i0, j0, m, deep) in gm.items():
        if layer not in layers:
            continue            # a plane layer (not routed): the group reaches it through its vias / PTH pads
        li = layers.index(layer)
        ii = I - i0; jj = J - j0
        oki = (ii >= 0) & (ii < deep.shape[0]); okj = (jj >= 0) & (jj < deep.shape[1])
        if not oki.any() or not okj.any():
            continue
        sub = np.zeros((ras.H, ras.W), bool)
        sub[np.ix_(oki, okj)] = deep[np.ix_(ii[oki], jj[okj])]
        M[li] |= sub
    return M


def own_copper(R, route, net, fr, gm, ras):
    """(NL, H, W) uint8: centrelines of own-net segments and via centres lying in the group (a path end there joins
    them by KiCad's end-point rule; a thin track has no deep cell after the erosion)."""
    M = np.zeros((ras.NL, ras.H, ras.W), np.uint8)
    L = list(R.g.layers)
    s = fr.raster.step
    tol = 0.75 * ras.h

    def ing(layer, x, y):
        if layer not in gm:
            return False
        i0, j0, m, _ = gm[layer]
        i = int(math.floor((y - fr.raster.y0) / s)) - i0; j = int(math.floor((x - fr.raster.x0) / s)) - j0
        return 0 <= i < m.shape[0] and 0 <= j < m.shape[1] and bool(m[i, j])
    x0, y0 = ras.x0, ras.y0
    x1, y1 = ras.x0 + ras.W * ras.h, ras.y0 + ras.H * ras.h
    for sg in route["segments"]:
        if sg["net"] != net:
            continue
        a, b = sg["a"], sg["b"]
        if max(a[0], b[0]) < x0 or min(a[0], b[0]) > x1 or max(a[1], b[1]) < y0 or min(a[1], b[1]) > y1:
            continue
        if ing(sg["layer"], (a[0] + b[0]) / 2, (a[1] + b[1]) / 2):
            ras.stamp_seg(M[L.index(sg["layer"])], a, b, tol)
    for v in route["vias"]:
        if v["net"] != net or not (x0 <= v["x"] <= x1 and y0 <= v["y"] <= y1):
            continue
        if any(ing(l, v["x"], v["y"]) for l in L):
            for li in range(ras.NL):
                ras.stamp_seg(M[li], (v["x"], v["y"]), (v["x"], v["y"]), tol)
    return M


def path_to_copper(R, ras, net, w, states):
    """A* states -> (segments, vias): straight runs per layer, a via at each layer change."""
    L = list(R.g.layers)
    ND = 9
    cells = []
    for st in states.tolist():
        c = st // ND
        j = c % ras.W; c2 = c // ras.W; i = c2 % ras.H; l = c2 // ras.H
        cells.append((l, i, j))
    pts, vias = [], []
    for k, (l, i, j) in enumerate(cells):
        p = ras.xy(i, j)
        if k and cells[k - 1][0] != l:
            vias.append(p)
        pts.append((l, p))
    segs = []
    run = [pts[0]]
    for lp in pts[1:]:
        if lp[0] != run[-1][0]:
            segs += xr._runs(run, net, L, w)
            run = [lp]
        else:
            run.append(lp)
    segs += xr._runs(run, net, L, w)
    vv = [dict(net=net, x=x, y=y, d=R.VIA_D, drill=R.VIA_DRILL) for (x, y) in vias]
    if not segs and not vv:
        # source and target touch: a zero-length piece joins nothing new
        return None
    return segs, vv


def pad_centres(R, ras, net, G, layers, fr=None, gm=None):
    """(NL, H, W) uint8: cells at the centres of the group's own pads (a pad-only group without fill).
    Groups name their pads "ref.num"; when several pads of the net share that name (a connector's shield / mounting
    pads all numbered 9: test board W J7.9) and the group's masks gm (group_masks, on fr's raster) are given, such a pad
    is the group's only when its centre lies on the group's cells (I136: otherwise the stranded group's source and the
    main group's target both held every J7.9 pad, the search started on its target and found no path)."""
    M = np.zeros((ras.NL, ras.H, ras.W), np.uint8)
    want = set(G.pads)
    cnt = collections.Counter("%s.%s" % (p["ref"], p["num"]) for p in R.g.pads if p["net"] == net and p["kind"] != "npth")
    for p in R.g.pads:
        if p["net"] != net or "%s.%s" % (p["ref"], p["num"]) not in want or p["kind"] == "npth":
            continue
        if gm is not None and cnt["%s.%s" % (p["ref"], p["num"])] > 1 and not _on_group(fr, gm, p, R.g.layers):
            continue
        for li in p["layers"]:
            if li < ras.NL:
                ras.stamp_seg(M[li], (p["X"], p["Y"]), (p["X"], p["Y"]), max(0.75 * ras.h, 0.02))
    return M


def _on_group(fr, gm, p, names):
    """pad p's centre lies on the group's cells (gm from group_masks) on one of the pad's layers."""
    s = fr.raster.step
    for li in p["layers"]:
        e = gm.get(names[li]) if li < len(names) else None
        if e is None:
            continue
        i0, j0, m, deep = e
        i = int(math.floor((p["Y"] - fr.raster.y0) / s)) - i0
        j = int(math.floor((p["X"] - fr.raster.x0) / s)) - j0
        if 0 <= i < m.shape[0] and 0 <= j < m.shape[1] and m[i, j]:
            return True
    return False


def try_group(R, su, route, fr, net, G, main, work, log, fr_t=None):
    """one exact own-net connection from stranded group G to the main group.  Returns a new route or None.
    fr_t: the prediction the main group (the target) comes from (default fr; the strict-spoke retry passes its own)."""
    layers = list(R.g.layers)
    fr_t = fr_t or fr
    gs = group_masks(fr, net, G)
    gm = group_masks(fr_t, net, main)
    if not gs or not gm:
        return None
    gb = group_bbox(fr, gs)
    if gb is None:
        return None
    ob = R.g.outline.bounds
    for w in widths(R, su, net):
        for grow in BOXES:
            bx = xr._grow(gb, grow)
            bx = (max(bx[0], ob[0]), max(bx[1], ob[1]), min(bx[2], ob[2]), min(bx[3], ob[3]))
            area = (bx[2] - bx[0]) * (bx[3] - bx[1])
            h = max(xr.H_MIN, math.sqrt(area / xr.MAX_CELLS))
            h = math.ceil(h / 0.005) * 0.005
            ras, free, vfree = xr.free_space(R, route, net, w, bx, h)
            work.cells += free.size
            src = (sample(fr, gs, ras, layers) | pad_centres(R, ras, net, G, layers, fr, gs) | own_copper(R, route, net, fr, gs, ras)) & free
            tgt = (sample(fr_t, gm, ras, layers) | pad_centres(R, ras, net, main, layers, fr_t, gm) |
                   own_copper(R, route, net, fr_t, gm, ras)) & free
            if not tgt.any():
                continue            # the main group is not in this box: grow
            if not src.any():
                break               # the group has no free deep cell at this width
            if not xr.reachable(free, vfree, src, tgt):
                continue
            ii, jj = np.nonzero(tgt.any(axis=0))
            tb = np.array([ii.min(), ii.max(), jj.min(), jj.max()], np.int64)
            pen = np.zeros(free.shape, np.float32)
            states, nexp = xr._astar(free, vfree, src, tgt, tb, ras.h, xr.BEND45, xr.BEND90, xr.VIA_MM, xr.MAXEXP, pen)
            work.exp += nexp; work.searches += 1
            if determ.ON:
                determ.charge(xr.EXP_S * nexp)
            if len(states) == 0:
                continue
            cu = path_to_copper(R, ras, net, w, states)
            if cu is None:
                break
            segs, vias = cu
            new = dict(segments=route["segments"] + segs, vias=route["vias"] + vias)
            box = xr._bbox([xr._geom(s) for s in segs] + [xr.Point(v["x"], v["y"]) for v in vias])
            viol = xr.local_check(R, new, {net}, box)
            if viol:
                log("    pour fix %s: %d exact violations (w %.3f), e.g. %s" % (net, len(viol), w, viol[:2]))
                continue
            return new, segs, vias, w
    return None


STITCH_MAX = 300        # I143: exact checks per group in stitch_via (deepest candidate sites first)
STITCH_ERODE = 0.2      # mm: candidate via centres lie this deep in both fills (a via needs radius + clearance)


def stitch_via(R, su, route, fr, net, G, main, work, log, fr_t=None):
    """I143: a single own-net via where the stranded group's fill on one layer lies over the main group's fill on
    another (no track).  The exact raster of try_group keeps a margin of 0.72 cell around every obstacle, so a via
    site that is exactly legal by a few hundredths of a mm is invisible to it (test board U: the GND island D9.1 / C15.2 /
    J2.4 had one legal site, 151.15 / 103.55, between J2.4, U1.24 and the /XO and +1V8 tracks).  Candidate centres:
    fill-model cells inside both groups' fill eroded by STITCH_ERODE, outside own SMD pads (the router's rule),
    deepest first; each is checked with geomcheck near it (local_check) until one is clean.  Returns as try_group
    (the fill model judges it in run())."""
    fr_t = fr_t or fr
    gs = group_masks(fr, net, G)
    gm = group_masks(fr_t, net, main)
    if not gs or not gm or len(R.g.layers) < 2:
        return None
    ras = fr.raster
    s = ras.step

    def full(gmask, layer):
        i0, j0, m, _ = gmask[layer]
        out = np.zeros((ras.ni, ras.nj), bool)
        out[i0:i0 + m.shape[0], j0:j0 + m.shape[1]] = m
        return out
    k = max(1, int(round(STITCH_ERODE / s)))
    cand = np.zeros((ras.ni, ras.nj), np.float32)
    for la in sorted(gs):
        A = full(gs, la)
        dA = ndimage.distance_transform_edt(A)
        for lb in sorted(gm):
            if lb == la:
                continue
            B = full(gm, lb)
            dB = ndimage.distance_transform_edt(B)
            d = np.minimum(dA, dB)
            cand = np.maximum(cand, np.where(d >= k, d, 0).astype(np.float32))
    ii, jj = np.nonzero(cand)
    if not len(ii):
        return None
    order = sorted(zip((-cand[ii, jj]).tolist(), ii.tolist(), jj.tolist()))
    smd = [p for p in R.g.pads if p["net"] == net and p["kind"] not in ("pth", "npth")]
    VD, VDR = R.VIA_D, R.VIA_DRILL
    n = 0
    seen = set()
    # each candidate cell: its centre, then the 8 points half a cell away (the legal window of a tight site can be a
    # few hundredths of a mm wide: test board U's lies on a cell corner)
    offs = [(0.0, 0.0)] + [(dx, dy) for dy in (-0.5, 0.0, 0.5) for dx in (-0.5, 0.0, 0.5) if dx or dy]
    pts = []
    for _, i, j in order:
        for dx, dy in offs:
            q = (round(ras.x0 + (j + 0.5 + dx) * s, 4), round(ras.y0 + (i + 0.5 + dy) * s, 4))
            if q not in seen:
                seen.add(q)
                pts.append(q)
    for x, y in pts:
        P = Point(x, y)
        if any(p["poly"].contains(P) for p in smd):
            continue
        n += 1
        if n > STITCH_MAX:
            break
        v = dict(net=net, x=x, y=y, d=VD, drill=VDR)
        new = dict(segments=route["segments"], vias=route["vias"] + [v])
        work.searches += 1
        if determ.ON:
            determ.charge(determ.SEARCH_S)
        if xr.local_check(R, new, {net}, (x - 0.3, y - 0.3, x + 0.3, y + 0.3)):
            continue
        log("    pour fix %s: stitch via at (%.3f, %.3f), %d sites checked" % (net, x, y, n))
        return new, [], [v], 0.0
    return None


def end_joins(R, route, nets, log=print):
    """pour-net track ends that the grid model calls joined but KiCad does not: a free end (no other segment end,
    via or pad there) whose round cap only touches an own pad (EP edge tangent) or ends diagonally next to another
    own-net piece (two PGN / stub sub-nets on 8-adjacent lattice cells; export joins ends within one sub-net only).
    Each gets a short segment onto the other copper (into the pad, or onto the track centreline) when that is
    exactly legal.  Returns the added segments (route is updated in place)."""
    g = R.g
    O = pull.Obstacles(R, route)
    added = []
    for net in sorted(nets):
        segs = [s for s in route["segments"] if s["net"] == net]
        if not segs:
            continue
        vias = [(v["x"], v["y"]) for v in route["vias"] if v["net"] == net]
        pads = [p for p in g.pads if p["net"] == net and p["kind"] != "npth" and p["layers"]]
        cnt = collections.Counter()
        for sg in segs:
            cnt[(sg["layer"], pull.R5(sg["a"]))] += 1; cnt[(sg["layer"], pull.R5(sg["b"]))] += 1
        for k, sg in enumerate(segs):
            for e in (pull.R5(sg["a"]), pull.R5(sg["b"])):
                if cnt[(sg["layer"], e)] != 1 or any(math.hypot(e[0] - x, e[1] - y) < 1e-3 for x, y in vias):
                    continue
                r = sg["w"] / 2
                E = Point(e)
                solid = False
                cand = []
                for p in pads:
                    if sg["layer"] not in [g.layers[l] for l in p["layers"]]:
                        continue
                    d = p["poly"].distance(E)
                    if d <= r - TOUCH:
                        solid = True; break
                    if d <= r + JOIN_GAP:
                        cand.append((d - r, 0, id(p), p))
                if solid:
                    continue
                for k2, s2 in enumerate(segs):
                    if k2 == k or s2["layer"] != sg["layer"]:
                        continue
                    d = xr._geom(s2).distance(E)
                    if d <= r + s2["w"] / 2 - TOUCH:
                        solid = True; break
                    if d <= r + s2["w"] / 2 + JOIN_GAP:
                        cand.append((d - r - s2["w"] / 2, 1, k2, s2))
                if solid or not cand:
                    continue
                cand.sort(key=lambda c: (round(c[0], 6), c[1], c[2] if c[1] else 0))
                for gap, kind, _, obj in cand:
                    if kind == 0:
                        P = obj["poly"].buffer(-min(0.03, 0.25 * min(obj["W"], obj["H"])))
                        q = nearest_points(P, E)[0] if not P.is_empty else Point(obj["X"], obj["Y"])
                    else:
                        q = nearest_points(xr._geom(obj), E)[0]
                    q = pull.R5((q.x, q.y))
                    if math.dist(q, e) < 1e-4 or not O.ok(net, sg["layer"], [e, q], sg["w"]):
                        continue
                    new = dict(net=net, layer=sg["layer"], w=sg["w"], a=list(e), b=list(q))
                    added.append(new)
                    what = ("pad %s.%s" % (obj["ref"], obj["num"])) if kind == 0 else "track"
                    log("  pour fix: end join %s %s (%.3f, %.3f) -> %s (%.3f, %.3f), gap %.3f" % (
                        net, sg["layer"], float(e[0]), float(e[1]), what, float(q[0]), float(q[1]), float(gap)))
                    break
    if added:
        box = xr._bbox([xr._geom(s) for s in added])
        v0 = {tuple(v[:3]) + (round(v[3], 3), round(v[4], 3)) for v in xr.local_check(R, route, nets, box)}
        route["segments"] += added
        v1 = [v for v in xr.local_check(R, route, nets, box)
              if tuple(v[:3]) + (round(v[3], 3), round(v[4], 3)) not in v0]
        if v1:
            # keep only the joins with no new exact violation next to them
            keep = [s for s in added if not any(xr._geom(s).distance(Point(v[3], v[4])) < 0.3 for v in v1)]
            ids = {id(s) for s in added} - {id(s) for s in keep}
            route["segments"] = [s for s in route["segments"] if id(s) not in ids]
            log("  pour fix: %d end joins dropped (exact violations)" % len(ids))
            added = keep
    return added


def gkey(net, G):
    pt = G.pt or (0, 0, "")
    return (net, tuple(sorted(G.pads)), round(pt[0], 1), round(pt[1], 1))


def run(R, route, su, log=print, budget_min=None):
    """returns (new route, info).  route is not modified."""
    t_wall = time.time()
    v0 = determ.now()
    budget = 60.0 * float(budget_min if budget_min is not None else su.get("pour_fix_min", 10.0))
    nets = zone_nets(su)
    route = dict(segments=[dict(s) for s in route["segments"]], vias=[dict(v) for v in route["vias"]])
    info = dict(before=None, after=None, repairs=[], tried=0)
    if not nets:
        return route, info
    model = make_model(R, su)
    fr = predict(R, su, route, model)
    sc = score(fr, nets)
    if su.get("pour_fix_joins", True):
        base = dict(segments=list(route["segments"]), vias=list(route["vias"]))
        added = end_joins(R, route, nets, log)
        if added:
            fr1 = predict(R, su, route, model)
            if score(fr1, nets) <= sc:
                fr, sc = fr1, score(fr1, nets)
                info["joins"] = len(added)
            else:
                log("pour fix: end joins raise the pour score: dropped")
                route = base
    pred0 = {n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets}
    info["before"] = dict(predicted=pred0, starved=len(fr.starved))
    log("pour fix: predicted unconnected %s, starved %d" % (pred0, len(fr.starved)))
    work = xr.Work()
    tries = {}
    # strict-spoke check (default on, setup "pour_fix_strict": false = off): KiCad makes a thermal spoke only when its
    # end lands in the fill; the model passes ends within tip_tol of it.  A repair that joins its group to the main one
    # only through such an at-risk spoke (or any other piece the lenient test alone makes) is not trusted: it must also
    # lower the score of the model with the strict spoke-end test, else the group is searched again with the strict
    # model's main group as the target (I136: test board W J7.9 was joined to U1.2's at-risk top spoke, KiCad made no
    # spoke there).  Repairs that pass both are unchanged; the strict model is not charged to the virtual clock.
    model_s = make_model(R, su, tip_tol=float(su.get("pour_fix_strict_tol", 0.0)))         if su.get("pour_fix_strict", True) else None
    frs_cache = {}

    def strict(rt):
        k = (id(rt), len(rt["segments"]), len(rt["vias"]))
        if k not in frs_cache:
            frs_cache.clear()
            frs_cache[k] = fm.predict_route(R.g.bd, rt, su, res=0.05, model=model_s)
        return frs_cache[k]
    while determ.now() - v0 < budget:
        cand = []
        for n in sorted(nets):
            nr = fr.nets.get(n)
            if nr is None or not nr.stranded:
                continue
            for G in nr.stranded:
                k = gkey(n, G)
                if tries.get(k, 0) < 1:
                    cand.append((G.area, len(G.pads), k, n, G))
        if not cand:
            break
        cand.sort(key=lambda c: (c[0], c[1], c[2]))
        done = False
        for area, npad, k, n, G in cand:
            if determ.now() - v0 > budget:
                log("pour fix: budget used")
                break
            tries[k] = tries.get(k, 0) + 1
            info["tried"] += 1
            r = try_group(R, su, route, fr, n, G, fr.nets[n].main, work, log)
            if r is None and su.get("narrow_join"):
                import narrowjoin       # opt-in: the relaxed search + exact snap (gaps below the raster margin)
                r = narrowjoin.join(R, su, route, fr, n, G, fr.nets[n].main, work, log)
            if r is None and su.get("pour_fix_stitch", True):
                r = stitch_via(R, su, route, fr, n, G, fr.nets[n].main, work, log)
            if r is None:
                log("  pour fix %s %s: no exact route" % (n, "/".join(G.pads[:3]) or "(%.2f, %.2f)" % G.pt[:2]))
                continue
            new, segs, vias, w = r
            fr1 = predict(R, su, new, model)
            sc1 = score(fr1, nets)
            L = sum(math.dist(s["a"], s["b"]) for s in segs)
            if sc1 >= sc:
                log("  pour fix %s %s: routed %.2f mm, %d vias, but score %d -> %d: rejected" % (
                    n, "/".join(G.pads[:3]), L, len(vias), sc, sc1))
                continue
            if model_s is not None:
                frs0 = strict(route)
                ss0 = score(frs0, nets)
                frs1 = fm.predict_route(R.g.bd, new, su, res=0.05, model=model_s)
                if score(frs1, nets) >= ss0:
                    log("  pour fix %s %s: joins only through at-risk fill / spokes (strict score %d -> %d): retry "
                        "to the strict main group" % (n, "/".join(G.pads[:3]), ss0, score(frs1, nets)))
                    ms = frs0.nets.get(n).main if frs0.nets.get(n) else None
                    r = try_group(R, su, route, fr, n, G, ms, work, log, fr_t=frs0) if ms is not None else None
                    if r is None:
                        log("  pour fix %s %s: no strict route" % (n, "/".join(G.pads[:3])))
                        continue
                    new, segs, vias, w = r
                    fr1 = predict(R, su, new, model)
                    sc1 = score(fr1, nets)
                    L = sum(math.dist(s["a"], s["b"]) for s in segs)
                    frs1 = fm.predict_route(R.g.bd, new, su, res=0.05, model=model_s)
                    if sc1 >= sc or score(frs1, nets) >= ss0:
                        log("  pour fix %s %s: strict route %.2f mm, score %d -> %d, strict %d -> %d: rejected" % (
                            n, "/".join(G.pads[:3]), L, sc, sc1, ss0, score(frs1, nets)))
                        continue
            log("  pour fix %s %s: %.2f mm w %.3f, %d vias, score %d -> %d" % (
                n, "/".join(G.pads[:3]) or "-", L, w, len(vias), sc, sc1))
            info["repairs"].append(dict(net=n, pads=G.pads[:4], mm=round(L, 2), vias=len(vias), w=w))
            route, fr, sc = new, fr1, sc1
            done = True
            break
        if not done:
            break
    pred1 = {n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets}
    info["after"] = dict(predicted=pred1, starved=len(fr.starved))
    info.update(searches=work.searches, expansions=work.exp, t_wall=round(time.time() - t_wall, 1),
                virtual_s=round(determ.now() - v0, 1) if determ.ON else None)
    log("pour fix: predicted unconnected %s -> %s, starved %d -> %d, %d repairs, %.0fs" % (
        pred0, pred1, info["before"]["starved"], len(fr.starved), len(info["repairs"]), time.time() - t_wall))
    return route, info


def main():
    import argparse
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from router import Router
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("route"); ap.add_argument("setup"); ap.add_argument("out")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--budget-min", type=float, default=None)
    a = ap.parse_args()
    if a.deterministic:
        determ.enable()
    bd = json.load(open(_paths().extract_json(a.board)))
    su = json.load(open(a.setup))
    R = Router(bd, su, log=lambda s: None, seed=0)
    rt = json.load(open(a.route))
    new, info = run(R, rt, su, log=print, budget_min=a.budget_min)
    json.dump(new, open(a.out, "w"))
    json.dump(info, open(a.out + ".info.json", "w"), indent=1)


def _paths():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths
    return paths


if __name__ == "__main__":
    main()
