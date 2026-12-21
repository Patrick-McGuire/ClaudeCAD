"""rpath.py - return-path-aware quality pass on legal copper (ideas100 I064).  Opt-in; flow.py does not import it.

  python pnr/rpath.py <board> <route.json> <setup.json> <out_dir> [--routed routed.json] [--drc drc.json]
                      [--passes stitch,group,stitch] [--budget-min m] [--human-rp rp.json]

Input: KiCad-legal copper.  Output (out_dir): route.json, moves.json, report.json (return-path metric before / after
measured on real KiCad fills, Q before / after, KiCad results), log.txt.

The return-path metric (rpmetric.py) is measured on the fills KiCad makes
for the copper (the judged board of checkpoint.kicad_judge, dumped by kfills.py), never on assumed planes.

Passes:
  stitch   for every layer change of a fast net whose reference plane changes layer without a return via of the
           reference net within 1 mm (rpmetric "missing stitch"), add a through via of the reference net at the
           nearest exactly legal site (viasites slack >= margin) within the stitch distance that lies inside the
           reference net's KiCad fill on every reference layer, so the via joins those fills
  group    fast nets grouped by the parts they join (diff pairs and buses move together) are ripped and re-routed
           by the exact raster engine with a per-cell cost off the reference plane (from the fill model of the
           copper without the group, eroded by 1.5 w on the layers adjacent to each routing layer); a candidate is
           scored with qpolish's quality score plus the return-path terms of every fast net on the fill model of
           the candidate copper (so a move that cuts another net's plane pays for it); kept when the total drops
Gates as qpolish: per move geomcheck (no new violation near the change), islands, fill-model pour guard; per pass
the exact judge, pour guard and KiCad DRC with parity (0 errors, 0 unconnected, parity_new 0, dangling no higher),
with bisection of failing passes.  Widths never change.
"""
import argparse, collections, json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "toolbox")):
    if p not in sys.path:
        sys.path.insert(0, p)
import paths  # noqa: E402

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import Point  # noqa: E402

import compute  # noqa: E402
import rpmetric  # noqa: E402
import qpolish as QP  # noqa: E402
import exactroute as X  # noqa: E402
import pull  # noqa: E402

STITCH_MARGIN = 0.005
W_OFF = 2.0          # x off-reference mm / max(human off-reference mm, 10)
W_GAP = 2.0          # x gaps / max(human gaps, 1)
W_MISS = 1.0         # x missing stitches / max(human missing, 1)
PENS = (1.0, 4.0)    # raster cost per mm off the reference (group pass)
VCOSTS = (3.0, 12.0)
MAX_GROUP = 8
LEN_SLACK = 1.3


# ------------------------------------------------------------------------------------------------ KiCad fills
def kicad_fills(board, out):
    """FG of the board KiCad judged last into out/kicad (checkpoint.kicad_judge leaves it filled in out/kicad/board)."""
    man = paths.manifest_entry(board)
    pcb = os.path.join(out, "kicad", "board", man["pcb"])
    ff = os.path.join(out, "kicad", "fills.json")
    r = subprocess.run([paths.kicad_python(), os.path.join(HERE, "kicad", "kfills_all.py"), pcb, ff], capture_output=True, text=True)
    if r.returncode or not os.path.exists(ff):
        raise RuntimeError("kfills failed: %s" % r.stderr[-500:])
    fills = json.load(open(ff))
    os.remove(ff)
    return rpmetric.fill_geoms(fills)


def filter_moves(gate, base, moves, log):
    """keep the longest legal prefix sequence of moves (each move: dict with 'apply': route -> route), bisecting
    failures (qpolish.Gate.filter with move functions)."""
    def apply(ms):
        r = base
        for m in ms:
            r = m["apply"](r)
        return r
    kept, rest = [], list(moves)
    while rest:
        ok, why = gate.ok(apply(kept + rest))
        log("  gate %d+%d moves: %s %s" % (len(kept), len(rest), "OK" if ok else "FAIL", why))
        if ok:
            kept += rest
            break
        lo, hi = 0, len(rest)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ok2, why2 = gate.ok(apply(kept + rest[:mid]))
            log("    bisect %d: %s %s" % (len(kept) + mid, "OK" if ok2 else "FAIL", why2))
            if ok2:
                lo = mid
            else:
                hi = mid
        kept += rest[:lo]
        log("  gate: dropped move %s %s" % (rest[lo]["nets"], rest[lo]["why"]))
        rest = rest[lo + 1:]
    return apply(kept), kept


# ------------------------------------------------------------------------------------------------ stitch pass
class Stitcher:
    def __init__(self, S, log=print):
        import viasites
        self.S, self.R, self.log = S, S.R, log
        self.F = viasites.Fixed(S.R.g.bd, S.su)

    def site(self, route, need, FG):
        """nearest exactly legal reference-net via site for one missing stitch, or None."""
        R, F = self.R, self.F
        ref, x, y = need["ref"], need["x"], need["y"]
        d, dr = R.VIA_D, R.VIA_DRILL
        rmax = rpmetric.STITCH_GAP + need["d"] / 2 + d / 2
        B = shapely.box(x - rmax - 1, y - rmax - 1, x + rmax + 1, y + rmax + 1)
        F.extra = []
        items = []
        for s in route["segments"]:
            g = QP._geom(s)
            if B.intersects(g):
                F.add_track([tuple(s["a"]), tuple(s["b"])], s["w"], s["layer"], s["net"])
        for v in route["vias"]:
            if B.contains(Point(v["x"], v["y"])):
                F.add_via(v["x"], v["y"], v["d"], v["drill"], v["net"])
        # candidate centres: rings around the signal via, 0.025 mm radial / ~0.05 mm tangential steps
        pts = []
        r0 = need["d"] / 2 + d / 2 + 0.05
        for r in np.arange(r0, rmax + 1e-9, 0.025):
            k = max(12, int(2 * math.pi * r / 0.05))
            for t in range(k):
                a = 2 * math.pi * t / k
                pts.append((x + r * math.cos(a), y + r * math.sin(a), r))
        P = np.array(pts)
        # inside the reference fill (eroded by the via radius) on every reference layer
        ok = np.ones(len(P), bool)
        for l in need["layers"]:
            g = FG.get(l, {}).get(ref)
            if g is None:
                return None
            ge = g.buffer(-d / 2)
            if ge.is_empty:
                return None
            ok &= shapely.contains_xy(ge, P[:, 0], P[:, 1])
        P = P[ok]
        if not len(P):
            F.extra = []
            return None
        sl = F.slack(P[:, 0], P[:, 1], F.probe_via(d, dr), net=ref)
        F.extra = []
        good = P[sl >= STITCH_MARGIN]
        if not len(good):
            return None
        k = int(np.argmin(good[:, 2]))
        return dict(net=ref, x=round(float(good[k, 0]), 4), y=round(float(good[k, 1]), 4), d=d, drill=dr)

    def run(self, route, m, FG, P):
        moves = []
        cur = route
        for need in m["needs"]:
            # another stitch added in this pass may already serve this via
            if any(v["net"] == need["ref"] and math.dist((v["x"], v["y"]), (need["x"], need["y"])) <=
                   rpmetric.STITCH_GAP + need["d"] / 2 + v["d"] / 2 for v in cur["vias"]):
                continue
            v = self.site(cur, need, FG)
            if v is None:
                self.log("  stitch %s at %.2f,%.2f: no legal site" % (need["net"], need["x"], need["y"]))
                continue
            cand = dict(segments=cur["segments"], vias=cur["vias"] + [v])
            box = (v["x"] - 1.5, v["y"] - 1.5, v["x"] + 1.5, v["y"] + 1.5)
            bad = X.local_check(self.R, cand, {v["net"]}, box)
            if bad:
                self.log("  stitch %s at %.2f,%.2f: site %s,%s fails the exact check (%d)" % (
                    need["net"], need["x"], need["y"], v["x"], v["y"], len(bad)))
                continue
            if P.pour0 is not None:
                p1 = self.S.pour_score(cand)
                if p1 > P.pour0:
                    self.log("  stitch %s: pour guard %d -> %d" % (need["net"], P.pour0, p1))
                    continue
            self.log("  stitch %s via at %.2f,%.2f -> %s via at %.3f,%.3f (%.2f mm)" % (
                need["net"], need["x"], need["y"], v["net"], v["x"], v["y"], math.dist((v["x"], v["y"]), (need["x"], need["y"]))))
            moves.append(dict(kind="stitch", nets=[v["net"]], why="for %s" % need["net"], via=v,
                              apply=(lambda r, v=v: dict(segments=r["segments"], vias=r["vias"] + [v]))))
            cur = cand
        return cur, moves


# ------------------------------------------------------------------------------------------------ driver
def measure(B, route, FG, nets=None):
    return rpmetric.measure(B, route["segments"], route["vias"], FG, nets=nets, detail=True)


def rp_score(m, H):
    return (W_OFF * m["off_ref_mm"] / max(H["off_ref_mm"], 10.0) + W_GAP * m["gaps"] / max(H["gaps"], 1)
            + W_MISS * m["missing_stitch"] / max(H["missing_stitch"], 1))


def rp_line(m):
    return "fast %d nets %.0f mm, ref cover %s, off-ref %.1f mm, gaps %d, layer changes %d, missing stitch %d, ref switch %d" % (
        m["nets"], m["hs_len"], m["ref_cover"], m["off_ref_mm"], m["gaps"], m["layer_changes"], m["missing_stitch"], m["ref_switch"])


def run(board, route_fn, setup_fn, out, routed=None, drc_fn=None, passes=("stitch",), budget_min=90.0,
        human_rp=None, log=print):
    import session as SS
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    deadline = t_start + 60 * budget_min
    S = SS.Session()
    log(S.load(route_fn, name="rp_" + board, board=board, setup=setup_fn).splitlines()[0])
    S.strict = True
    rd = os.path.dirname(os.path.abspath(route_fn))
    routed = routed or os.path.join(rd, "routed.json")
    bdx = json.load(open(paths.extract_json(board)))
    bd = json.load(open(routed)) if os.path.exists(routed) else bdx
    hd = S.human
    drc_fn = drc_fn or os.path.join(rd, "drc.json")
    drc0 = json.load(open(drc_fn)) if os.path.exists(drc_fn) else None
    H = compute.compute(bdx, hd, hd, S.su)
    Q = QP.Quality(bd, H, S.su)
    P = QP.Polish(S, Q, log)
    B = rpmetric.Board(bdx)
    human_rp = human_rp or paths.runs("rpmetric", "human", board + ".json")
    HR = json.load(open(human_rp))
    start = dict(segments=S.cur["segments"], vias=S.cur["vias"])
    gate = QP.Gate(S, start, out, kicad=True, log=log)
    P.pour0 = gate.p0
    ok, why = gate.ok(start)
    log("start KiCad: %s %s" % (ok, why))
    if not ok:
        raise SystemExit("input copper is not KiCad-legal: %s" % why)
    FG = kicad_fills(board, out)
    m0 = measure(B, start, FG)
    m_start = m0
    log("start return path (KiCad fills): %s | human: %s" % (rp_line(m0), rp_line(HR)))
    mq0 = QP.board_metrics(bd, start, drc0, hd, S.su)
    q0 = compute.quality_score(mq0, H)[0]
    route = start
    rep, kept_all = [], []
    for ps in passes:
        if time.time() > deadline:
            break
        t = time.time()
        if ps == "stitch":
            new, acc = Stitcher(S, log).run(route, m0, FG, P)
        elif ps == "group":
            import rpgroup
            new, acc = rpgroup.pass_group(S, P, Q, B, route, m0, FG, HR, deadline, log)
        else:
            raise ValueError(ps)
        log("pass %s: %d moves proposed (%.0fs)" % (ps, len(acc), time.time() - t))
        if acc:
            route2, kept = filter_moves(gate, route, acc, log)
        else:
            route2, kept = route, []
        if kept:
            ok, why = gate.ok(route2)          # the judged board of the kept copper -> its real fills
            FG = kicad_fills(board, out)
        m1 = measure(B, route2, FG)
        log("pass %s gated: %d of %d moves kept | return path (KiCad fills): %s" % (ps, len(kept), len(acc), rp_line(m1)))
        rep.append(dict(pass_=ps, proposed=len(acc), kept=len(kept), rp=rp_line(m1), t=round(time.time() - t)))
        kept_all += [dict(pass_=ps, **{k: v for k, v in m.items() if k not in ("apply", "delta")}) for m in kept]
        route, m0 = route2, m1
    json.dump(dict(segments=route["segments"], vias=route["vias"]), open(os.path.join(out, "route.json"), "w"))
    ok, why = gate.ok(route)
    final = dict(gate.last, ok=ok, why=why)
    FG = kicad_fills(board, out)
    m1 = measure(B, route, FG)
    drc1 = json.load(open(os.path.join(out, "kicad", "drc.json")))
    mq1 = QP.board_metrics(bd, route, drc1, hd, S.su)
    q1 = compute.quality_score(mq1, H)[0]
    j1 = S.judge(route)
    strip = lambda m: {k: v for k, v in m.items() if k not in ("per_net", "examples", "needs")}
    rpt = dict(board=board, src=os.path.abspath(route_fn), rp_before=strip(m_start), rp_after=strip(m1), rp_human=strip(HR),
               Q_before=q0, Q_after=q1, Q_human=compute.quality_score(H, H)[0],
               Qparts_before=compute.quality_score(mq0, H)[1], Qparts_after=compute.quality_score(mq1, H)[1], sb_before=QP.sb_row(mq0), sb_after=QP.sb_row(mq1),
               sb_human=QP.sb_row(H), exact_after=S.line(j1), kicad_final=final, kicad_runs=gate.n_kicad, passes=rep,
               moves=len(kept_all), t_s=round(time.time() - t_start))
    json.dump(kept_all, open(os.path.join(out, "moves.json"), "w"), indent=1, default=str)
    json.dump(rpt, open(os.path.join(out, "report.json"), "w"), indent=1, default=str)
    import shutil
    shutil.rmtree(os.path.join(out, "kicad", "board"), ignore_errors=True)
    log("final KiCad: %s" % why)
    log("done: return path %s -> %s | Q %.3f -> %.3f | %d moves, %s, %.0fs" % (rp_line(m_start), rp_line(m1), q0, q1,
                                                                             len(kept_all), S.line(j1), time.time() - t_start))
    return rpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("route"); ap.add_argument("setup"); ap.add_argument("out")
    ap.add_argument("--routed"); ap.add_argument("--drc"); ap.add_argument("--human-rp")
    ap.add_argument("--passes", default="stitch")
    ap.add_argument("--budget-min", type=float, default=90.0)
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))
    os.makedirs(a.out, exist_ok=True)
    lf = open(os.path.join(a.out, "log.txt"), "a")

    def log(s):
        print(s, flush=True)
        lf.write(s + "\n"); lf.flush()
    run(a.board, a.route, a.setup, a.out, routed=a.routed, drc_fn=a.drc, passes=a.passes.split(","),
        budget_min=a.budget_min, human_rp=a.human_rp, log=log)


if __name__ == "__main__":
    main()
