"""WindowBench solver for the I028 follow-up (ideas100 A12 proper): discrete PathFinder on one shared exact-offset
window graph (pnr/octipf.py), with the optional MILP close over every iteration's candidate routes.

  solve_octipf   all window nets negotiate on the shared graph (fixed copper and other nets' pads hard, confined to
                 the region); returns the best of three copper sets by (unconnected, violations), the gridless_neg
                 convention:
                   pf         the PathFinder iteration with the most conflict-free nets (its conflicting nets included)
                   milp       the MILP's conflict-free selection only (unselected nets left open)
                   milp_fill  the MILP selection + for each unselected net its candidate with the fewest conflicts
"""
import math, os, sys, time

import shapely
from shapely.geometry import Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wb  # noqa: E402
from solvers.baseline import order_nets  # noqa: E402


def _copper(routes, nets):
    return dict(segments=[s for n in nets if routes.get(n) is not None for s in routes[n].segs],
                vias=[v for n in nets if routes.get(n) is not None for v in routes[n].vias])


def solve_octipf(win, budget_s, milp=True):
    import exactroute as X
    import octipf as PFM
    import json
    t0 = time.time()
    for k, v in json.loads(os.environ.get("PNR_OCTIPF", "{}")).items():
        setattr(PFM, k, v)
    R = win.R
    nets = set(win.nets)
    isl0 = X.islands

    def islands(R_, net, segs, vias):
        # pad-less pieces of a window net touching the region get a sentinel pad (as baseline._connect)
        out = isl0(R_, net, segs, vias)
        if net in nets:
            for I in out:
                if not I.pads and (I.segs or I.vias):
                    gs = [wb.seg_geom(s) for s in I.segs] + [Point(v["x"], v["y"]) for v in I.vias]
                    if any(G.intersects(win.region) for G in gs):
                        G0 = gs[0].representative_point() if not gs[0].is_empty else gs[0]
                        I.pads = [dict(poly=G0, X=G0.x, Y=G0.y, layers=[], net=net, kind="sentinel")]
        return out

    def isl_filter(n, isl):
        keep = []
        for I in isl:
            gs = [p["poly"] for p in I.pads] + [wb.seg_geom(s) for s in I.segs] + [Point(v["x"], v["y"]) for v in I.vias]
            if any(G.intersects(win.region) for G in gs):
                keep.append(I)
        return keep

    hard = {n: win.hard_confine(win.widths[n], n) for n in win.nets}
    X.islands = islands
    try:
        P = PFM.PF(R, win.fixed_copy(), win.nets, win.widths, win.region_box, hard=hard, isl_filter=isl_filter,
                   log=(lambda s: print(s, flush=True)) if os.environ.get("PNR_OCTIPF_LOG") else (lambda s: None),
                   islands_fn=islands)
        if not P.todo:
            return dict(segments=[], vias=[]), dict(todo=0)
        best, sel = P.run(max(1.0, 0.85 * budget_s - (time.time() - t0)), iters=200, t_start=time.time(),
                          order=order_nets(win), milp=milp)
    finally:
        X.islands = isl0
    variants = {}
    if best is not None:
        variants["pf"] = best[2]
    if sel is not None:
        variants["milp"] = dict(sel)
        fill = dict(sel)
        for n in P.todo:
            if n in fill:
                continue
            cs = list(P.cands[n].values())
            if not cs:
                continue
            fill[n] = min(cs, key=lambda r: (sum(1 for m, q in sel.items() if PFM.routes_conflict(r, q, P.rules)),
                                             r.length))
        variants["milp_fill"] = fill
    scores = {}
    bestk = None
    for k, routes in variants.items():
        sc = wb.judge(win, _copper(routes, win.nets))
        scores[k] = dict(viol=sc["viol"], unconn=sc["unconn"], solved=sc["solved"])
        key = (sc["unconn"], sc["viol"])
        if bestk is None or key < bestk[0]:
            bestk = (key, k)
    out = _copper(variants[bestk[1]], win.nets) if bestk else dict(segments=[], vias=[])
    info = dict(variant=bestk[1] if bestk else None, variants=scores, iters=len(P.iters),
                best_clean=best[0] if best else 0, todo=len(P.todo), lines=P.nlines,
                t_space=round(P.t_space, 1), t_lines=round(P.t_lines, 1), milp=getattr(P, "milp_info", None),
                searches=P.work.searches, exp=P.work.exp, cands=sum(len(d) for d in P.cands.values()),
                per_iter=[(r["clean"], r["pairs"]) for r in P.iters])
    return out, info
