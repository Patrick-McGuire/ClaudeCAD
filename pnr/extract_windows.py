"""extract_windows.py - build WindowBench windows (ideas100 A27) as JSON under windows/.

  python extract_windows.py [--only id1,id2] [--list]          the standard suite (SPECS below)
  python extract_windows.py --lko1 <board> --source human|run:<cfg>/<board>/s<seed>[:<file>] [--setup-run ...]
                            [--suite name] [--limit N]          one window per signal net, whole net ripped (A32 check)

Sources (read in place, never modified):
  run:<cfg>/<board>/s<seed>[:<file>]   <LIVE_RUNS>/det/<cfg>/<board>/s<seed>/<file> (default route.json; any stage
                                       snapshot route_pre_*.json / route_relaxed.json works: A29 checkpoints)
  human                                the human copper of <PNR_WORK>/extract/<board>.json (arcs as chords)
The setup is always a run's setup_used.json (setup_run, default the source run).

Selection:
  residue  the densest cluster of exact violations (true rules) of the source copper that involve a signal net;
           window nets = the signal nets in those violations inside rect (rank k skips the earlier ranks' rects)
  dense    the box of densest signal copper; window nets = the signal nets with the most copper inside it whose own
           source copper joins all their pads (zone-joined nets are not comparable), at most maxnets
Run with PYTHONHASHSEED=0 (the venv python), one board at a time.
"""
import argparse, collections, copy, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wb  # noqa: E402
import paths  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

# the standard suite: dict(id=, board=, src="human" | "run:<cfg>/<board>/s<seed>[:<file>]", setup_run=, sel="residue" |
# "dense", rank=, maxnets=) per window, e.g. residue clusters of failing runs and dense leave-k-out windows of legal
# boards.  Empty here: list your own boards' windows (or use --lko1).
SPECS = []

SIZE = 5.0          # selection box (mm)
MAXNETS = 10


def add_arcs(bd, n=6):
    """append each KiCad arc track (a, m, b) to bd['tracks'] as n chords of its circle (idempotent)."""
    import math
    if bd.get("_arcs_added"):
        return bd
    for c in bd.get("arcs", []):
        (ax, ay), (mx, my), (bx, by) = c["a"], c["m"], c["b"]
        d = 2 * (ax * (my - by) + mx * (by - ay) + bx * (ay - my))
        if abs(d) < 1e-12:
            pts = [(ax, ay), (bx, by)]
        else:
            ux = ((ax * ax + ay * ay) * (my - by) + (mx * mx + my * my) * (by - ay) + (bx * bx + by * by) * (ay - my)) / d
            uy = ((ax * ax + ay * ay) * (bx - mx) + (mx * mx + my * my) * (ax - bx) + (bx * bx + by * by) * (mx - ax)) / d
            r = math.hypot(ax - ux, ay - uy)
            t0 = math.atan2(ay - uy, ax - ux); tm = math.atan2(my - uy, mx - ux); t1 = math.atan2(by - uy, bx - ux)
            # sweep from t0 through tm to t1
            def norm(t):
                return (t - t0) % (2 * math.pi)
            sw = norm(t1)
            if norm(tm) > sw:
                sw = sw - 2 * math.pi
            pts = [(ux + r * math.cos(t0 + sw * k / n), uy + r * math.sin(t0 + sw * k / n)) for k in range(n + 1)]
            pts[0] = (ax, ay); pts[-1] = (bx, by)
        for p, q in zip(pts, pts[1:]):
            bd["tracks"].append(dict(net=c["net"], layer=c["layer"], w=c["w"], a=[p[0], p[1]], b=[q[0], q[1]], arc=True))
    bd["_arcs_added"] = True
    return bd


def run_dir(spec):
    cfg_b_s = spec.split(":")[0]
    return os.path.join(wb.LIVE_RUNS, "det", *cfg_b_s.split("/"))


def load_source(src, board, layers):
    if src == "human":
        bd = add_arcs(json.load(open(paths.extract_json(board))))
        segs = [dict(net=t.get("net") or "", layer=t["layer"], w=t["w"], a=list(t["a"]), b=list(t["b"]))
                for t in bd["tracks"] if t["layer"] in layers]
        vias = [dict(net=v.get("net") or "", x=v["x"], y=v["y"], d=v["d"], drill=v["drill"]) for v in bd["vias"]]
        return dict(segments=segs, vias=vias), dict(type="human")
    assert src.startswith("run:")
    body = src[4:]
    fn = "route.json"
    if ":" in body:
        body, fn = body.split(":", 1)
    p = os.path.join(wb.LIVE_RUNS, "det", *body.split("/"), fn)
    rt = json.load(open(p))
    return rt, dict(type="run", run="det/" + body, file=fn)


def sig_nets(R):
    import exactroute as X
    is_sig = X.signal_nets(R)
    return lambda n: is_sig(n) and "\t" not in n and len(X.net_pads(R, n)) >= 2


def densest_box(pts, size, exclude):
    """the point p (from pts) whose size x size box (centred) holds most points, skipping excluded rects."""
    P = np.array(pts)
    best = None
    for k, (x, y) in enumerate(P):
        if any(r[0] <= x <= r[2] and r[1] <= y <= r[3] for r in exclude):
            continue
        m = (np.abs(P[:, 0] - x) <= size / 2) & (np.abs(P[:, 1] - y) <= size / 2)
        for r in exclude:
            m &= ~((P[:, 0] >= r[0]) & (P[:, 0] <= r[2]) & (P[:, 1] >= r[1]) & (P[:, 1] <= r[3]))
        c = int(m.sum())
        if best is None or c > best[0]:
            best = (c, float(x), float(y))
    return best


def pick_residue(R, copper, rank, maxnets, log):
    import geomcheck
    is_sig = sig_nets(R)
    t = time.time()
    viol = geomcheck.check(R, copper)
    log("  full geomcheck: %d violations (%.0fs)" % (len(viol), time.time() - t))
    V = [v for v in viol if is_sig(v[0]) or is_sig(v[1])]
    pts = [(v[3], v[4]) for v in V]
    exclude = []
    rect = nets = None
    for r in range(rank + 1):
        size = SIZE
        while True:
            b = densest_box(pts, size, exclude)
            if b is None:
                raise SystemExit("no residue left")
            _, cx, cy = b
            inn = [v for v in V if abs(v[3] - cx) <= size / 2 and abs(v[4] - cy) <= size / 2 and
                   not any(e[0] <= v[3] <= e[2] and e[1] <= v[4] <= e[3] for e in exclude)]
            xs = [v[3] for v in inn]; ys = [v[4] for v in inn]
            rect = [min(xs) - 0.6, min(ys) - 0.6, max(xs) + 0.6, max(ys) + 0.6]
            # at least 2 mm wide / high
            for i in (0, 1):
                if rect[i + 2] - rect[i] < 2.0:
                    c = (rect[i] + rect[i + 2]) / 2; rect[i] = c - 1.0; rect[i + 2] = c + 1.0
            nets = sorted({n for v in inn for n in v[:2] if is_sig(n)})
            if len(nets) <= maxnets or size < 1.6:
                break
            size *= 0.75
        if r < rank:
            exclude.append([rect[0] - 1.0, rect[1] - 1.0, rect[2] + 1.0, rect[3] + 1.0])
    return [round(x, 4) for x in rect], nets, dict(violations_in_rect=len(inn), board_violations=len(viol))


def pick_dense(R, copper, rank, maxnets, log, joined_only):
    import pull
    is_sig = sig_nets(R)
    pts, own = [], []
    for s in copper["segments"]:
        if not is_sig(s["net"]):
            continue
        L = math.dist(s["a"], s["b"])
        n = max(1, int(L / 0.1))
        for k in range(n + 1):
            u = k / n
            pts.append((s["a"][0] + u * (s["b"][0] - s["a"][0]), s["a"][1] + u * (s["b"][1] - s["a"][1])))
    # density on a 0.25 mm grid, box sum over SIZE (summed area table)
    P = np.array(pts)
    h = 0.25
    x0, y0 = P.min(0) - SIZE
    nx = int((P[:, 0].max() + SIZE - x0) / h) + 1; ny = int((P[:, 1].max() + SIZE - y0) / h) + 1
    H = np.zeros((nx, ny))
    np.add.at(H, (((P[:, 0] - x0) / h).astype(int), ((P[:, 1] - y0) / h).astype(int)), 1)
    S = np.zeros((nx + 1, ny + 1)); S[1:, 1:] = H.cumsum(0).cumsum(1)
    k = int(SIZE / h)
    box = S[k:, k:] - S[:-k, k:] - S[k:, :-k] + S[:-k, :-k]
    order = np.argsort(-box, axis=None)
    chosen = []
    for idx in order:
        i, j = np.unravel_index(idx, box.shape)
        r = [x0 + i * h, y0 + j * h, x0 + i * h + SIZE, y0 + j * h + SIZE]
        if any(not (r[2] < c[0] - 1 or r[0] > c[2] + 1 or r[3] < c[1] - 1 or r[1] > c[3] + 1) for c in chosen):
            continue
        chosen.append(r)
        if len(chosen) > rank:
            break
    rect = [round(v, 4) for v in chosen[rank]]
    B = shapely.box(*rect)
    inlen = collections.Counter()
    for s in copper["segments"]:
        if is_sig(s["net"]):
            G = wb.seg_geom(s)
            if G.intersects(B):
                inlen[s["net"]] += G.intersection(B).length
    for v in copper["vias"]:
        if is_sig(v["net"]) and B.contains(Point(v["x"], v["y"])):
            inlen[v["net"]] += 0.5
    nets = []
    for n, L in sorted(inlen.items(), key=lambda kv: (-kv[1], kv[0])):
        if joined_only:
            ns = [s for s in copper["segments"] if s["net"] == n]; nv = [v for v in copper["vias"] if v["net"] == n]
            if pull.net_islands(R, n, ns, nv) != 1:
                continue
        nets.append(n)
        if len(nets) >= maxnets:
            break
    return rect, sorted(nets), dict(density=float(box.flat[order[0]]))


def clip(copper, nets, rect, pad):
    """split copper: (fixed, ref, ports).  Window nets' items inside rect -> ref (segments cut at the border);
    their outside parts and every other net's copper within rect + pad -> fixed."""
    B = shapely.box(*rect)
    near = B.buffer(pad, join_style=2)
    Sn = set(nets)
    fixed_s, fixed_v, ref_s, ref_v, ports = [], [], [], [], []

    def parts(G):
        if G.is_empty:
            return []
        if G.geom_type == "LineString":
            return [G]
        if G.geom_type == "Point":
            return []
        return [g for g in getattr(G, "geoms", []) if g.geom_type == "LineString" and g.length > 1e-9]
    for s in copper["segments"]:
        G = wb.seg_geom(s)
        if s["net"] not in Sn:
            if G.intersects(near):
                fixed_s.append(dict(s))
            continue
        if G.length == 0:
            (ref_s if B.covers(G) else fixed_s).append(dict(s))
            continue
        if B.covers(G):
            ref_s.append(dict(s)); continue
        if not G.intersects(B) or G.intersection(B).length < 1e-9:
            fixed_s.append(dict(s)); continue
        for g in parts(G.intersection(B)):
            for a, b in zip(list(g.coords), list(g.coords)[1:]):
                ref_s.append(dict(s, a=[round(a[0], 6), round(a[1], 6)], b=[round(b[0], 6), round(b[1], 6)]))
        for g in parts(G.difference(B)):
            cs = list(g.coords)
            for a, b in zip(cs, cs[1:]):
                fixed_s.append(dict(s, a=[round(a[0], 6), round(a[1], 6)], b=[round(b[0], 6), round(b[1], 6)]))
            for e in (cs[0], cs[-1]):
                if B.exterior.distance(Point(e)) < 1e-7 and Point(e).distance(Point(s["a"])) > 1e-7 and \
                        Point(e).distance(Point(s["b"])) > 1e-7:
                    ports.append(dict(net=s["net"], layer=s["layer"], x=round(e[0], 6), y=round(e[1], 6), w=s["w"]))
    for v in copper["vias"]:
        P_ = Point(v["x"], v["y"])
        if v["net"] in Sn:
            (ref_v if B.covers(P_) else fixed_v).append(dict(v))
        elif P_.distance(near) <= 0:
            fixed_v.append(dict(v))
    return dict(segments=fixed_s, vias=fixed_v), dict(segments=ref_s, vias=ref_v), ports


def build(spec, log=print, outdir=None, whole_net=False):
    board = spec["board"]
    setup_run = spec.get("setup_run") or spec["src"][4:].split(":")[0]
    su = json.load(open(os.path.join(wb.LIVE_RUNS, "det", *setup_run.split("/"), "setup_used.json")))
    R = wb.context(board, su)
    copper, source = load_source(spec["src"], board, set(R.g.layers))
    source["setup_run"] = "det/" + setup_run
    maxnets = spec.get("maxnets", MAXNETS)
    if whole_net:
        n = spec["net"]
        gs = [wb.seg_geom(s) for s in copper["segments"] if s["net"] == n] + \
             [Point(v["x"], v["y"]) for v in copper["vias"] if v["net"] == n]
        import exactroute as X
        gs += [p["poly"] for p in X.net_pads(R, n)]
        b = shapely.union_all(gs).bounds
        rect, nets, info = [round(b[0] - 1.0, 4), round(b[1] - 1.0, 4), round(b[2] + 1.0, 4), round(b[3] + 1.0, 4)], [n], {}
    elif spec["sel"] == "residue":
        rect, nets, info = pick_residue(R, copper, spec.get("rank", 0), maxnets, log)
    else:
        rect, nets, info = pick_dense(R, copper, spec.get("rank", 0), maxnets, log, joined_only=True)
    fixed, ref, ports = clip(copper, nets, rect, wb.FIXED_PAD)
    import exactroute as X
    widths = {}
    for n in nets:
        ws = [s["w"] for s in copper["segments"] if s["net"] == n]
        widths[n] = round(min(ws), 6) if ws else round(R.real_w(n) if n in R.width else X.net_width(R, copper, n), 6)
    d = dict(id=spec["id"], board=board, kind=("lko1" if whole_net else spec["sel"]), source=source, rect=rect,
             margin_mm=wb.MARGIN, nets=nets, widths=widths, ports=ports, setup=su, select=info,
             fixed=fixed, ref=ref, created="2026-11-28")
    win = wb.Window(d)
    t = time.time()
    d["ref_score"] = {k: v for k, v in wb.judge(win, ref).items() if k != "viol_pts"}
    d["ref_score"]["judge_s"] = round(time.time() - t, 1)
    d["stats"] = dict(nets=len(nets), ports=len(ports), ref_segments=len(ref["segments"]), ref_vias=len(ref["vias"]),
                      fixed_segments=len(fixed["segments"]), fixed_vias=len(fixed["vias"]),
                      w=round(rect[2] - rect[0], 2), h=round(rect[3] - rect[1], 2))
    outdir = outdir or wb.WINDIR
    os.makedirs(outdir, exist_ok=True)
    fn = os.path.join(outdir, spec["id"] + ".json")
    json.dump(d, open(fn, "w"), indent=None, separators=(",", ":"))
    rs = d["ref_score"]
    log("%-14s %-26s %-8s rect %5.1fx%-5.1f nets %2d ports %2d | ref: viol %d unconn %d len %.1f vias %d %s" % (
        spec["id"], board[:26], d["kind"], d["stats"]["w"], d["stats"]["h"], len(nets), len(ports), rs["viol"],
        rs["unconn"], rs["length"], rs["vias"], "SOLVED" if rs["solved"] else ""))
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--lko1", default=None, help="board: one whole-net window per signal net")
    ap.add_argument("--source", default="human")
    ap.add_argument("--setup-run", default=None)
    ap.add_argument("--suite", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"
    if a.list:
        for s in SPECS:
            print(s["id"], s["board"], s["src"], s["sel"], s.get("rank", 0))
        return
    if a.lko1:
        import pull
        board = a.lko1
        su = json.load(open(os.path.join(wb.LIVE_RUNS, "det", *a.setup_run.split("/"), "setup_used.json")))
        R = wb.context(board, su)
        copper, _ = load_source(a.source, board, set(R.g.layers))
        is_sig = sig_nets(R)
        nets = sorted({s["net"] for s in copper["segments"] if is_sig(s["net"])})
        nets = [n for n in nets if pull.net_islands(R, n, [s for s in copper["segments"] if s["net"] == n],
                                                    [v for v in copper["vias"] if v["net"] == n]) == 1]
        if a.limit:
            nets = nets[:a.limit]
        suite = a.suite or "lko1_" + board
        outdir = os.path.join(wb.WINDIR, suite)
        for k, n in enumerate(nets):
            sp = dict(id="%s_%03d" % (suite, k), board=board, src=a.source, setup_run=a.setup_run, net=n)
            build(sp, outdir=outdir, whole_net=True)
        return
    only = set(a.only.split(",")) if a.only else None
    for s in SPECS:
        if only and s["id"] not in only:
            continue
        t = time.time()
        try:
            build(s)
        except SystemExit as e:
            print("%s: %s" % (s["id"], e))
        print("   (%.0fs)" % (time.time() - t), flush=True)


if __name__ == "__main__":
    main()
