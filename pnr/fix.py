"""fix.py - the agent-router's tool kit (ideas100 I083 = S25 + A26).

An LLM agent drives this from the shell, one call per action, compact text out.  A background server holds the
window, the judge Router (built once: 9-30 s) and the current copper; the client sends one command and prints the
reply.

  python fix.py serve [--port 6083]                 # run in the background (one per agent)
  python fix.py load <window_id>                    # load a WindowBench window (starts from its saved state if any)
  python fix.py <command> [args]                    # see HELP below (python fix.py help)

Copper coordinates are mm, layers by name (F.Cu, B.Cu, In1.Cu, ...).  Window nets are shown as N0..Nk (the `info`
command maps them to names); every command accepts either the Nk alias or the full net name.

State: <PNR_WORK>/runs/fix/<window>/state.json (current copper of the window nets + undo stack depth) and actions.log (every
command with its one-line result) - the record of what the agent did.  The ref copper of a window (the human's or the
failing run's solution) is never shown or used by these tools.
"""
import collections, copy, json, math, os, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
IDEAS = HERE
sys.path.insert(0, HERE)
import paths  # noqa: E402
WORK = paths.runs("fix")
PORT = 6083
KEY = b"i083-fixer"

HELP = """commands (window nets: N0.. or full names; points x,y in mm; layers F.Cu / B.Cu / In1.Cu ...):
  load WIN                       load a window (resumes work/WIN/state.json)
  info                           rules, nets (ports, own pads), other-net pads in the region
  fixed [x0,y0,x1,y1]            other nets' copper (tracks / vias) in the region or a box
  show [x0,y0,x1,y1] [--out f] [--free NET]  PNG render (one panel per layer); prints the file path (Read it);
                                 --free: overlay NET's free space (green = legal track centres, pink hatch = via centres)
  check                          exact judge: violations, open connections per net (islands that must be joined)
  items NET                      the net's window copper with item ids (s3 = segment 3, v1 = via 1)
  rip NET [NET..]                remove the nets' window copper
  del NET ID [ID..]              delete items (s3 v1 ...) of a net;  prune NET: drop dangling copper
  route NET [--via x,y ..] [--layer L] [--soft NET..] [--vcost c] [--avoid x0,y0,x1,y1[@L]]
                                 gridless engine: join all of the net's islands (confined to the region, hard
                                 against all other copper; --soft NETs: cross them at a cost then list the hits).
                                 --via places vias first (snapped to the nearest legal spot) as waypoints
  path NET P0 P1 [P2 ..] [--soft NET..] [--search]  point-to-point legs: straight / 45-degree dogleg if free, else
                                 the gridless engine (--search: always the engine). Pk = L:x,y (on layer L),
                                 *:x,y (any layer), V:x,y (a via here, snapped), pad:REF-NUM, port:K (K-th port
                                 listed by info)
  seg NET L x0,y0 x1,y1          add a straight segment (reports clearance hits; --snap moves ends to free space)
  via NET x,y [--snap]           add a via (snap: nearest legal via spot)
  move NET vK x,y [--snap]       move a via and drag the net's track ends that sat on it
  vscan NET x0,y0,x1,y1 [step]  via spots that the exact judge accepts (scan; finds spots the engine misses)
  free NET L x,y                 is (x,y) free for NET's track centre on L / for a via? nearest free points
  cut L x0,y0 x1,y1 [NET]        free intervals for NET's track centre along that cut line (corridor capacity)
  solve NET.. [--budget s] [--solver simple_ripup|gridless_neg|gridless_seq] [--order a,b,..]
                                 run a solver on these nets only (all other copper fixed); keeps the result only
                                 if the window's (unconn, viol) does not get worse unless --force
  seq NET1 NET2 ..               rip the listed nets and route them in this order (hard, gridless)
  undo | save NAME | restore NAME | reset (no window copper)
  export FILE [--solver NAME]    write a harness-format results JSON (score + copper) - merges by (solver, window)
"""


# ------------------------------------------------------------------------------------------------ server state
class State:
    def __init__(self):
        self.win = None
        self.cop = None
        self.undo = []
        self.alias = {}
        self.t0 = time.time()

    # ---- helpers
    def wdir(self):
        d = os.path.join(WORK, self.win.id)
        os.makedirs(d, exist_ok=True)
        return d

    def persist(self):
        json.dump(dict(window=self.win.id, copper=self.cop, undo=len(self.undo)), open(os.path.join(self.wdir(), "state.json"), "w"))

    def log(self, cmd, res):
        line = res.strip().splitlines()[-1] if res.strip() else ""
        with open(os.path.join(self.wdir(), "actions.log"), "a") as f:
            f.write("%s | %s | %s\n" % (time.strftime("%H:%M:%S"), " ".join(cmd), line[:200]))

    def net(self, s):
        if s in self.alias:
            return self.alias[s]
        if s in self.win.nets:
            return s
        hits = [n for n in self.win.nets if n.endswith(s)]
        if len(hits) == 1:
            return hits[0]
        raise ValueError("unknown net %r (use N0.. or a full name)" % s)

    def nm(self, n):
        return self.rev.get(n, n)

    def push(self):
        self.undo.append(copy.deepcopy(self.cop))
        self.undo = self.undo[-50:]

    def full(self, excl_net=None):
        segs = list(self.win.fixed["segments"]) + list(self.cop["segments"])
        vias = list(self.win.fixed["vias"]) + list(self.cop["vias"])
        if excl_net is None:
            return dict(segments=segs, vias=vias)
        return dict(segments=[s for s in segs if s["net"] != excl_net], vias=[v for v in vias if v["net"] != excl_net])


ST = State()


def P(s):
    x, y = s.split(",")
    return (float(x), float(y))


def fmt(p):
    return "(%.3f,%.3f)" % (p[0], p[1])


def _confine(n, w):
    from solvers.simple_ripup import _Confined
    if not hasattr(ST, "_conf") or ST._conf._w is not ST.win:
        ST._conf = _Confined(ST.win)
    return ST._conf.hard_confine(w, n)


def space(n, extra_hard=(), box=None):
    import gridless
    R = ST.win.R
    w = ST.win.widths[n]
    bx = box or tuple(round(v, 4) for v in ST.win.region_box)
    return gridless.Space(R, ST.full(excl_net=n), n, w, bx, list(_confine(n, w)) + list(extra_hard))


# ------------------------------------------------------------------------------------------------ commands
def c_load(a):
    import wb
    wid = a[0]
    p = wb.list_windows(wid)[0]
    ST.win = wb.load_window(p)
    t = time.time()
    _ = ST.win.R
    ST.win.base_keys(); ST.win.target()
    ST.alias = {"N%d" % k: n for k, n in enumerate(ST.win.nets)}
    ST.rev = {n: "N%d" % k for k, n in enumerate(ST.win.nets)}
    ST.undo = []
    sp = os.path.join(WORK, ST.win.id, "state.json")
    ST.cop = dict(segments=[], vias=[])
    msg = "fresh (no window copper)"
    if os.path.exists(sp):
        ST.cop = json.load(open(sp))["copper"]
        msg = "resumed work/%s/state.json (%d segs, %d vias)" % (ST.win.id, len(ST.cop["segments"]), len(ST.cop["vias"]))
    ST.t0 = time.time()
    return "loaded %s (%s, %s, %d nets) router %.1fs; %s\n%s" % (ST.win.id, ST.win.board, ST.win.kind, len(ST.win.nets),
                                                                  time.time() - t, msg, c_check([]))


def c_info(a):
    w = ST.win; R = w.R; g = R.g
    out = ["window %s  kind %s  rect %s  region (+%.2f) %s" % (w.id, w.kind, [round(v, 3) for v in w.rect], w.margin,
                                                              [round(v, 3) for v in w.region_box])]
    out.append("layers %s  via d %.3f drill %.3f  hole-hole %.3f  hole clr %.3f  edge %.3f" % (
        g.layers, R.VIA_D, R.VIA_DRILL, R.H2H, R.HOLE_CLR, R.EDGE))
    out.append("nets (alias name width clearance; ports = where the net's outside copper is cut at the rect border):")
    k = 0
    ST.portlist = []
    for n in w.nets:
        out.append("  %s %s  w %.4f clr %.3f" % (ST.nm(n), n, w.widths[n], R.clr(n)))
        for q in w.ports:
            if q["net"] == n:
                out.append("     port:%d %s %s" % (k, q["layer"], fmt((q["x"], q["y"]))))
                ST.portlist.append(q); k += 1
        for p in g.pads:
            if p["net"] == n and p["kind"] != "npth" and p["poly"].intersects(w.region):
                out.append("     pad:%s-%s %s %s %s %.2fx%.2f" % (p["ref"], p["num"], p["kind"], "/".join(g.layers[l] for l in sorted(p["layers"])),
                                                              fmt((p["X"], p["Y"])), *_pad_wh(p)))
    out.append("other-net pads touching the region (ref-num net layers centre WxH):")
    for p in sorted(g.pads, key=lambda p: (p["ref"], p["num"])):
        if p["net"] not in w.nets and p["kind"] != "npth" and p["poly"].intersects(w.region):
            out.append("  %s-%s %s %s %s %.2fx%.2f" % (p["ref"], p["num"], p["net"] or "-", "/".join(g.layers[l] for l in sorted(p["layers"])) or "-",
                                                    fmt((p["X"], p["Y"])), *_pad_wh(p)))
    return "\n".join(out)


def _pad_wh(p):
    x0, y0, x1, y1 = p["poly"].bounds
    return (x1 - x0, y1 - y0)


def c_fixed(a):
    import shapely
    w = ST.win
    if a:
        v = [float(x) for x in a[0].split(",")]
        B = shapely.box(*v)
    else:
        B = w.region
    import wb
    out = ["other-net copper in %s (window nets' own fixed copper marked *):" % [round(x, 3) for x in B.bounds]]
    rows = collections.defaultdict(list)
    for s in w.fixed["segments"]:
        G = wb.seg_geom(s)
        if G.intersects(B):
            rows[(s["layer"], s["net"], s["w"])].append("%s-%s" % (fmt(s["a"]), fmt(s["b"])))
    for (L, n, sw), r in sorted(rows.items()):
        out.append("  %s %s%s w%.3f: %s" % (L, "*" + ST.nm(n) + " " if n in w.nets else "", n, sw, "; ".join(r[:12]) + (" ..+%d" % (len(r) - 12) if len(r) > 12 else "")))
    for v in w.fixed["vias"]:
        if B.contains(wb.Point(v["x"], v["y"])):
            out.append("  via %s%s %s d%.2f" % ("*" + ST.nm(v["net"]) + " " if v["net"] in w.nets else "", v["net"], fmt((v["x"], v["y"])), v["d"]))
    return "\n".join(out)


def score():
    import wb
    return wb.judge(ST.win, ST.cop)


def summary(sc):
    return "SCORE viol %d unconn %d out_mm %.3f len %.2f vias %d%s" % (sc["viol"], sc["unconn"], sc["out_mm"], sc["length"],
                                                                     sc["vias"], "  SOLVED" if sc["solved"] else "")


def c_check(a):
    import exactroute as X
    import wb
    sc = score()
    w = ST.win; R = w.R; g = R.g
    out = []
    if sc["viol"]:
        out.append("violations (net a, net b, layer, at, gap mm):")
        for v in sc["viol_pts"]:
            out.append("  %s x %s %s %s gap %.4f" % (ST.nm(v[0]), ST.nm(v[1]) if v[1] in w.nets else v[1], v[2], fmt(v[3:5]), v[5]))
    full = ST.full()
    for n in w.nets:
        r = sc["nets"][n]
        if r["islands"] <= r["target"]:
            continue
        isl = X.islands(R, n, [s for s in full["segments"] if s["net"] == n], [v for v in full["vias"] if v["net"] == n])
        desc = []
        for I in isl:
            if not I.pads and not I.vias:
                continue
            parts = ["%s-%s" % (p["ref"], p["num"]) for p in I.pads][:4]
            # entry points into the region: ports / window copper ends
            pts = []
            for s in I.segs:
                for e in (s["a"], s["b"]):
                    if w.region.buffer(1e-6).contains(wb.Point(e)):
                        pts.append("%s%s" % (s["layer"][0], fmt(e)))
            pts = sorted(set(pts))[:3]
            if not parts and not pts:
                continue
            desc.append("{%s}" % " ".join(parts + pts))
        out.append("OPEN %s %s: islands %d target %d -> %s" % (ST.nm(n), n, r["islands"], r["target"], " | ".join(desc)))
    out.append(summary(sc))
    return "\n".join(out)


def c_items(a):
    n = ST.net(a[0])
    out = []
    for k, s in enumerate(ST.cop["segments"]):
        if s["net"] == n:
            out.append("s%d %s %s-%s" % (k, s["layer"], fmt(s["a"]), fmt(s["b"])))
    for k, v in enumerate(ST.cop["vias"]):
        if v["net"] == n:
            out.append("v%d %s" % (k, fmt((v["x"], v["y"]))))
    return "\n".join(out) or "no window copper for %s" % n


def c_rip(a):
    ns = {ST.net(x) for x in a}
    ST.push()
    ST.cop = dict(segments=[s for s in ST.cop["segments"] if s["net"] not in ns], vias=[v for v in ST.cop["vias"] if v["net"] not in ns])
    return "ripped %s\n%s" % (" ".join(ST.nm(n) for n in sorted(ns)), summary(score()))


def c_del(a):
    n = ST.net(a[0])
    ids = set(a[1:])
    ST.push()
    ST.cop = dict(segments=[s for k, s in enumerate(ST.cop["segments"]) if not ("s%d" % k in ids and s["net"] == n)],
                  vias=[v for k, v in enumerate(ST.cop["vias"]) if not ("v%d" % k in ids and v["net"] == n)])
    return "deleted %s\n%s" % (" ".join(sorted(ids)), summary(score()))


def c_prune(a):
    import exactroute as X
    n = ST.net(a[0])
    fs = [s for s in ST.win.fixed["segments"] if s["net"] == n]
    fv = [v for v in ST.win.fixed["vias"] if v["net"] == n]
    ms = [s for s in ST.cop["segments"] if s["net"] == n]
    mv = [v for v in ST.cop["vias"] if v["net"] == n]
    ks, kv = X.prune(ST.win.R, n, fs + ms, fv + mv)
    ids = {id(s) for s in ks} | {id(v) for v in kv}
    ST.push()
    nb = len(ms) + len(mv)
    ST.cop = dict(segments=[s for s in ST.cop["segments"] if s["net"] != n or id(s) in ids],
                  vias=[v for v in ST.cop["vias"] if v["net"] != n or id(v) in ids])
    na = sum(1 for s in ST.cop["segments"] if s["net"] == n) + sum(1 for v in ST.cop["vias"] if v["net"] == n)
    return "pruned %d items\n%s" % (nb - na, summary(score()))


def _opts(a, keys_multi=("--via", "--soft", "--avoid", "--layer", "--order"), flags=("--snap", "--force", "--search")):
    pos, opt = [], collections.defaultdict(list)
    k = 0
    while k < len(a):
        x = a[k]
        if x.startswith("--"):
            if x in flags:
                opt[x].append(True); k += 1; continue
            # a multi option takes values until the next --option
            k += 1
            while k < len(a) and not a[k].startswith("--"):
                opt[x].append(a[k]); k += 1
                if x not in keys_multi:
                    break
            continue
        pos.append(x); k += 1
    return pos, opt


def _soft_items(n, soft_nets, pen=4.0):
    R = ST.win.R
    out = []
    for m in soft_nets:
        cl = max(R.clr(n), R.clr(m)) + ST.win.widths[n] / 2 + ST.win.widths[m] / 2
        out += [(s["layer"], s["a"], s["b"], cl, pen) for s in ST.cop["segments"] if s["net"] == m]
        out += [(None, (v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2 + cl - ST.win.widths[m] / 2, pen)
                for v in ST.cop["vias"] if v["net"] == m]
    return out


def _layer_hard(layers_ok, box=None):
    import shapely
    g = ST.win.R.g
    B = shapely.box(*(box or ST.win.region_box)).buffer(3.0)
    return [(B, 0.0, [li]) for li, L in enumerate(g.layers) if L not in layers_ok]


def _avoid_hard(av):
    import shapely
    g = ST.win.R.g
    out = []
    for s in av:
        L = None
        if "@" in s:
            s, L = s.split("@")
        v = [float(x) for x in s.split(",")]
        G = shapely.box(*v)
        out += [(G, 0.0, [li]) for li, Ln in enumerate(g.layers) if L is None or Ln == L]
    return out


def _snap_via(n, p, sp=None):
    import shapely
    from shapely.geometry import Point
    sp = sp or space(n)
    V = sp.V.intersection(ST.win.region.buffer(-ST.win.R.VIA_D / 2 * 0 - 1e-4))
    if V.is_empty:
        return None
    if V.buffer(-1e-5).contains(Point(p)):
        return p
    q = shapely.ops.nearest_points(V.buffer(-2e-4), Point(p))[0]
    return (round(q.x, 4), round(q.y, 4))


def _conflicts(n, segs, vias, soft_nets):
    """which soft nets the new copper of n hits (exact)."""
    from solvers.simple_ripup import _conflict
    R = ST.win.R
    hit = []
    for m in soft_nets:
        cm = ([s for s in ST.cop["segments"] if s["net"] == m], [v for v in ST.cop["vias"] if v["net"] == m])
        if _conflict(R, n, (segs, vias), m, cm):
            hit.append(m)
    return hit


def c_route(a):
    import exactroute as X
    from solvers import baseline
    pos, opt = _opts(a)
    n = ST.net(pos[0])
    w = ST.win.widths[n]
    soft_nets = [ST.net(x) for x in opt["--soft"]]
    extra = []
    if opt["--layer"]:
        extra += _layer_hard(opt["--layer"])
    extra += _avoid_hard(opt["--avoid"])
    isl0 = score()["nets"][n]["islands"]
    ST.push()
    cur = ST.full()
    if soft_nets:
        cur = dict(segments=[s for s in cur["segments"] if s["net"] not in soft_nets],
                   vias=[v for v in cur["vias"] if v["net"] not in soft_nets])
    added_v = []
    for s in opt["--via"]:
        q = _snap_via(n, P(s))
        if q is None:
            ST.undo.pop()
            return "no legal via spot near %s" % s
        v = dict(net=n, x=q[0], y=q[1], d=ST.win.R.VIA_D, drill=ST.win.R.VIA_DRILL)
        cur["vias"].append(v); added_v.append(v)
    k0, v0 = len(cur["segments"]), len(cur["vias"])

    class W:   # window proxy with the extra hard obstacles
        pass
    from solvers.simple_ripup import _Confined, _trim_out
    cw = _Confined(ST.win)
    base_conf = cw.hard_confine
    cw.hard_confine = lambda ww, net=None: list(base_conf(ww, net)) + extra
    vc = float(opt["--vcost"][0]) if opt["--vcost"] else 3.0
    work = X.Work()
    import gridless
    soft = _soft_items(n, soft_nets)
    # baseline._connect handles pad-less islands (sentinel pads); vcost through a wrapper
    c0 = X.connect
    X.connect = lambda R, cur_, net, ww, bh, wk, lg, soft=(), cache=None, hard=(): c0(R, cur_, net, ww, bh, wk, lg, soft=soft, cache=cache, vcost=vc, hard=hard)
    try:
        ok = baseline._connect(cw, cur, n, work, soft=soft)
    finally:
        X.connect = c0
    if ok is not True:
        ST.undo.pop()
        return "route %s FAILED (no path in the exact free space%s); copper unchanged\n%s" % (
            ST.nm(n), " with these constraints" if (extra or added_v) else "", summary(score()))
    ns = _trim_out(ST.win, n, cur["segments"][k0:])
    nv = cur["vias"][v0:]
    ST.cop["segments"] += ns
    ST.cop["vias"] += added_v + nv
    hit = _conflicts(n, ns, added_v + nv, soft_nets) if soft_nets else []
    c_prune([n]); ST.undo.pop()
    sc = score()
    if sc["nets"][n]["islands"] >= isl0 and not soft_nets:
        ST.cop = ST.undo.pop()
        return ("route %s: the engine's copper does not join the islands inside the region (it left the region or was "
                "trimmed); reverted\n%s") % (ST.nm(n), summary(score()))
    return "route %s ok: %d segs %d vias%s\n%s" % (ST.nm(n), len(ns), len(nv) + len(added_v),
                                                   ("  HITS soft nets " + " ".join(ST.nm(m) for m in hit)) if hit else "", summary(score()))


def _point(n, s, sp):
    """parse a path point -> (layers list, (x, y), via flag)"""
    g = ST.win.R.g
    if s.startswith("pad:"):
        ref, num = s[4:].rsplit("-", 1)
        p = [p for p in g.pads if p["ref"] == ref and p["num"] == num][0]
        return [g.layers[l] for l in sorted(p["layers"])], (p["X"], p["Y"]), False
    if s.startswith("port:"):
        if not hasattr(ST, "portlist"):
            c_info([])
        q = ST.portlist[int(s[5:])]
        return [q["layer"]], (q["x"], q["y"]), False
    L, xy = s.split(":")
    p = P(xy)
    if L == "V":
        return list(g.layers), p, True
    if L == "*":
        return list(g.layers), p, False
    return [L], p, False


def c_path(a):
    import numpy as np
    import shapely
    from shapely.geometry import Point
    import exactroute as X
    import gridless
    pos, opt = _opts(a)
    n = ST.net(pos[0])
    soft_nets = [ST.net(x) for x in opt["--soft"]]
    w = ST.win.widths[n]
    R = ST.win.R
    g = R.g
    extra = _avoid_hard(opt["--avoid"])
    vc = float(opt["--vcost"][0]) if opt["--vcost"] else 3.0
    ST.push()
    cur_others = ST.full(excl_net=n)
    if soft_nets:
        cur_others = dict(segments=[s for s in cur_others["segments"] if s["net"] not in soft_nets],
                          vias=[v for v in cur_others["vias"] if v["net"] not in soft_nets])
    bx = tuple(round(v, 4) for v in ST.win.region_box)
    sp = gridless.Space(R, cur_others, n, w, bx, list(_confine(n, w)) + extra)
    sf = gridless.Soft(sp, _soft_items(n, soft_nets))
    pts = [_point(n, s, sp) for s in pos[1:]]
    new_s, new_v = [], []
    # vias first
    for k, (ls, p, isv) in enumerate(pts):
        if isv:
            q = _snap_via(n, p, sp)
            if q is None:
                ST.undo.pop(); return "no legal via spot near %s" % fmt(p)
            pts[k] = (ls, q, True)
            new_v.append(dict(net=n, x=q[0], y=q[1], d=R.VIA_D, drill=R.VIA_DRILL))
    work = X.Work()
    msgs = []
    for k in range(len(pts) - 1):
        (la, pa, _), (lb, pb, _) = pts[k], pts[k + 1]
        src = [np.array([pa]) if g.layers[li] in la and sp.Fp[li].contains(Point(pa)) else np.zeros((0, 2)) for li in range(sp.NL)]
        tgt = [np.array([pb]) if g.layers[li] in lb and sp.Fp[li].contains(Point(pb)) else np.zeros((0, 2)) for li in range(sp.NL)]
        if not any(len(q) for q in src) or not any(len(q) for q in tgt):
            bad = pa if not any(len(q) for q in src) else pb
            near = []
            for li in range(sp.NL):
                if not sp.F[li].is_empty:
                    q = shapely.ops.nearest_points(sp.F[li], Point(bad))[0]
                    near.append("%s %s" % (g.layers[li], fmt((q.x, q.y))))
            ST.undo.pop()
            return "leg %d: point %s not in the free space for %s; nearest free: %s" % (k, fmt(bad), ST.nm(n), ", ".join(near))
        path = None
        if not opt["--search"]:
            # exact shortcuts first: the straight leg, then the two octilinear doglegs (45 then straight / straight
            # then 45), on a layer both ends share; the search only when none is free
            for li in range(sp.NL):
                if not (len(src[li]) and len(tgt[li])):
                    continue
                dx, dy = pb[0] - pa[0], pb[1] - pa[1]
                m = min(abs(dx), abs(dy))
                c1 = (pa[0] + math.copysign(m, dx), pa[1] + math.copysign(m, dy))
                c2 = (pb[0] - math.copysign(m, dx), pb[1] - math.copysign(m, dy))
                for poly in ([pa, pb], [pa, c1, pb], [pa, c2, pb]):
                    from shapely.geometry import LineString as LS
                    if sp.Fp[li].covers(LS(poly)):
                        path = [(li, tuple(q)) for q in poly]
                        break
                if path:
                    break
        if path is None:
            path = gridless.search(sp, sf, src, tgt, [[] for _ in range(sp.NL)], vc, work)
        if path is None:
            ST.undo.pop()
            return "leg %d %s -> %s: NO PATH (%d expansions); copper unchanged" % (k, fmt(pa), fmt(pb), gridless.LAST.get("nexp", -1))
        segs, vias = gridless._copper(R, sp, sf, n, w, path)
        new_s += segs; new_v += vias
        msgs.append("leg %d: %d segs %d vias" % (k, len(segs), len(vias)))
    ST.cop["segments"] += new_s
    ST.cop["vias"] += new_v
    hit = _conflicts(n, new_s, new_v, soft_nets) if soft_nets else []
    return "path %s ok: %s%s\n%s" % (ST.nm(n), "; ".join(msgs), ("  HITS " + " ".join(ST.nm(m) for m in hit)) if hit else "",
                                     summary(score()))


def _snap_pt(n, L, p, sp):
    import shapely
    from shapely.geometry import Point
    li = ST.win.R.g.layers.index(L)
    if sp.Fp[li].contains(Point(p)):
        return p
    q = shapely.ops.nearest_points(sp.F[li].buffer(-2e-4), Point(p))[0]
    return (round(q.x, 4), round(q.y, 4))


def c_seg(a):
    pos, opt = _opts(a)
    n = ST.net(pos[0]); L = pos[1]; pa, pb = P(pos[2]), P(pos[3])
    msg = ""
    if opt["--snap"]:
        sp = space(n)
        qa, qb = _snap_pt(n, L, pa, sp), _snap_pt(n, L, pb, sp)
        if (qa, qb) != (pa, pb):
            msg = "snapped to %s-%s; " % (fmt(qa), fmt(qb))
        pa, pb = qa, qb
    ST.push()
    s = dict(net=n, layer=L, w=ST.win.widths[n], a=[round(pa[0], 6), round(pa[1], 6)], b=[round(pb[0], 6), round(pb[1], 6)])
    ST.cop["segments"].append(s)
    return "%sadded s%d\n%s" % (msg, len(ST.cop["segments"]) - 1, c_check([]))


def c_via(a):
    pos, opt = _opts(a)
    n = ST.net(pos[0]); p = P(pos[1])
    msg = ""
    if opt["--snap"]:
        q = _snap_via(n, p)
        if q is None:
            return "no legal via spot"
        if q != p:
            msg = "snapped to %s; " % fmt(q)
        p = q
    ST.push()
    ST.cop["vias"].append(dict(net=n, x=p[0], y=p[1], d=ST.win.R.VIA_D, drill=ST.win.R.VIA_DRILL))
    return "%sadded v%d\n%s" % (msg, len(ST.cop["vias"]) - 1, c_check([]))


def c_move(a):
    pos, opt = _opts(a)
    n = ST.net(pos[0]); k = int(pos[1][1:]); p = P(pos[2])
    v = ST.cop["vias"][k]
    assert v["net"] == n
    old = (v["x"], v["y"])
    ST.push()
    ST.cop["vias"][k] = None
    msg = ""
    if opt["--snap"]:
        cop0 = ST.cop
        ST.cop = dict(segments=cop0["segments"], vias=[x for x in cop0["vias"] if x is not None])
        q = _snap_via(n, p)
        ST.cop = cop0
        if q is None:
            ST.cop = ST.undo.pop(); return "no legal via spot"
        if q != p:
            msg = "snapped to %s; " % fmt(q)
        p = q
    nv = dict(v, x=p[0], y=p[1])
    ST.cop["vias"][k] = nv
    dragged = 0
    for s in ST.cop["segments"]:
        if s["net"] != n:
            continue
        for e in ("a", "b"):
            if math.dist(s[e], old) < 1e-4:
                s[e] = [p[0], p[1]]; dragged += 1
    return "%smoved v%d %s -> %s, dragged %d track ends\n%s" % (msg, k, fmt(old), fmt(p), dragged, c_check([]))


def c_free(a):
    import shapely
    from shapely.geometry import Point
    n = ST.net(a[0]); L = a[1]; p = P(a[2])
    sp = space(n)
    li = ST.win.R.g.layers.index(L)
    out = []
    ok = sp.Fp[li].contains(Point(p))
    q = shapely.ops.nearest_points(sp.F[li], Point(p))[0]
    out.append("track centre on %s: %s (nearest free %s, %.4f away)" % (L, "FREE" if ok else "blocked", fmt((q.x, q.y)), q.distance(Point(p))))
    qv = _snap_via(n, p, sp)
    out.append("via: %s" % ("FREE" if qv == p else ("nearest legal via spot %s (%.4f away)" % (fmt(qv), math.dist(qv, p)) if qv else "none in region")))
    return "\n".join(out)


def c_cut(a):
    from shapely.geometry import LineString
    L = a[0]; pa, pb = P(a[1]), P(a[2])
    n = ST.net(a[3]) if len(a) > 3 else ST.win.nets[0]
    sp = space(n)
    li = ST.win.R.g.layers.index(L)
    line = LineString([pa, pb])
    I = line.intersection(sp.F[li])
    parts = [I] if I.geom_type == "LineString" else list(getattr(I, "geoms", []))
    w = ST.win.widths[n]; c = ST.win.R.clr(n)
    out = ["cut %s %s-%s for %s (w %.3f, clr %.3f; one extra track needs w+clr = %.3f of centre room):" % (L, fmt(pa), fmt(pb), ST.nm(n), w, c, w + c)]
    for G in parts:
        if G.is_empty or G.length == 0:
            continue
        cs = list(G.coords)
        out.append("  free %s-%s len %.4f -> tracks side by side: %d" % (fmt(cs[0]), fmt(cs[-1]), G.length, 1 + int((G.length + 1e-9) // (w + c))))
    if len(out) == 1:
        out.append("  no free point on this line")
    return "\n".join(out)


class SubWin:
    """the window restricted to some nets; every other window net's current copper becomes fixed."""

    def __init__(self, win, nets, cop):
        self._w = win
        self.nets = list(nets)
        keep = lambda x: x["net"] not in self.nets
        self.fixed = dict(segments=list(win.fixed["segments"]) + [s for s in cop["segments"] if keep(s)],
                          vias=list(win.fixed["vias"]) + [v for v in cop["vias"] if keep(v)])
        self.ports = [q for q in win.ports if q["net"] in self.nets]
        self.widths = {n: win.widths[n] for n in self.nets}

    def __getattr__(self, k):
        return getattr(self._w, k)

    def fixed_copy(self):
        return dict(segments=[dict(s) for s in self.fixed["segments"]], vias=[dict(v) for v in self.fixed["vias"]])

    def target(self):
        t = self._w.target()
        return {n: t[n] for n in self.nets}

    def hard_confine(self, w, net=None):
        return self._w.hard_confine(w, net)

    def base_keys(self):
        return self._w.base_keys()


def c_solve(a):
    from solvers import baseline, simple_ripup
    pos, opt = _opts(a)
    nets = [ST.net(x) for x in pos]
    budget = float(opt["--budget"][0]) if opt["--budget"] else 60.0
    which = opt["--solver"][0] if opt["--solver"] else "simple_ripup"
    sub = SubWin(ST.win, nets, ST.cop)
    before = score()
    t = time.time()
    if which == "simple_ripup":
        r = simple_ripup.solve(sub, budget)
    elif which == "gridless_neg":
        r = baseline.solve_gridless_neg(sub, budget)
    else:
        r = baseline.solve_gridless_seq(sub, budget)
    r = r[0] if isinstance(r, tuple) else r
    new = dict(segments=[s for s in ST.cop["segments"] if s["net"] not in nets] + r["segments"],
               vias=[v for v in ST.cop["vias"] if v["net"] not in nets] + r["vias"])
    import wb
    sc = wb.judge(ST.win, new)
    keep = (sc["unconn"], sc["viol"]) <= (before["unconn"], before["viol"]) or opt["--force"]
    if keep:
        ST.push(); ST.cop = new
    return "solve %s on %s (%.0fs): %s -> %s\n%s" % (which, " ".join(ST.nm(n) for n in nets), time.time() - t,
                                                      "KEPT" if keep else "discarded (worse)", summary(sc), summary(score()))


def c_seq(a):
    nets = [ST.net(x) for x in a]
    c_rip(a)
    out = []
    for n in nets:
        r = c_route([n])
        out.append(r.splitlines()[0])
    return "\n".join(out) + "\n" + summary(score())


def c_undo(a):
    if not ST.undo:
        return "nothing to undo"
    ST.cop = ST.undo.pop()
    return "undone\n" + summary(score())


def c_save(a):
    json.dump(ST.cop, open(os.path.join(ST.wdir(), "snap_%s.json" % a[0]), "w"))
    return "saved snap_%s\n%s" % (a[0], summary(score()))


def c_restore(a):
    ST.push()
    ST.cop = json.load(open(os.path.join(ST.wdir(), "snap_%s.json" % a[0])))
    return "restored %s\n%s" % (a[0], summary(score()))


def c_reset(a):
    ST.push()
    ST.cop = dict(segments=[], vias=[])
    return "reset\n" + summary(score())


def c_export(a):
    pos, opt = _opts(a)
    out = pos[0]
    sname = opt["--solver"][0] if opt["--solver"] else "llm_fixer"
    w = ST.win
    sc = score()
    sc["time_s"] = round(time.time() - ST.t0, 1)
    nact = 0
    lp = os.path.join(ST.wdir(), "actions.log")
    if os.path.exists(lp):
        nact = sum(1 for _ in open(lp))
    rec = dict(solver=sname, window=w.id, board=w.board, kind=w.kind, budget_s=None, score=sc, ref=w.ref_score,
               info=dict(actions=nact), error=None, file=os.path.relpath(w.path, IDEAS).replace("\\", "/"), copper=ST.cop)
    res = json.load(open(out)) if os.path.exists(out) else dict(results=[])
    res["results"] = [r for r in res["results"] if (r["solver"], r["window"]) != (sname, w.id)] + [rec]
    json.dump(res, open(out, "w"), separators=(",", ":"))
    return "exported %s / %s to %s\n%s" % (sname, w.id, out, summary(sc))


def c_show(a):
    import importlib, winrender as render
    importlib.reload(render)
    pos, opt = _opts(a)
    box = [float(x) for x in pos[0].split(",")] if pos else None
    out = opt["--out"][0] if opt["--out"] else os.path.join(ST.wdir(), "show.png")
    sc = score()
    sp = space(ST.net(opt["--free"][0])) if opt["--free"] else None
    render.render(ST, sc, out, box, free=sp)
    return "%s\n%s" % (os.path.abspath(out), summary(sc))



def c_vscan(a):
    """exact-judge via spots of NET in a box (geomcheck of the via against all copper; less conservative than the
    engine's via region, which also forbids via centres inside the net's own SMD pads)."""
    import numpy as np
    import geomcheck
    from shapely.geometry import Point
    n = ST.net(a[0])
    x0, y0, x1, y1 = [float(v) for v in a[1].split(",")]
    st = float(a[2]) if len(a) > 2 else 0.05
    R = ST.win.R
    full = ST.full()
    B = (x0 - 1.5, y0 - 1.5, x1 + 1.5, y1 + 1.5)
    import shapely
    bb = shapely.box(*B)
    sub = dict(segments=[s for s in full["segments"] if bb.intersects(__import__("wb").seg_geom(s))],
               vias=[v for v in full["vias"] if bb.contains(Point(v["x"], v["y"]))])
    ok = []
    reg = ST.win.region
    for x in np.arange(x0, x1 + 1e-9, st):
        for y in np.arange(y0, y1 + 1e-9, st):
            if not reg.contains(Point(x, y)):
                continue
            v = dict(net=n, x=round(float(x), 4), y=round(float(y), 4), d=R.VIA_D, drill=R.VIA_DRILL)
            r = dict(segments=sub["segments"], vias=sub["vias"] + [v])
            bad = [q for q in geomcheck.check(R, r) if n in (q[0], q[1]) and math.dist((q[3], q[4]), (v["x"], v["y"])) < R.VIA_D / 2 + 0.6]
            if not bad:
                ok.append((v["x"], v["y"]))
    if not ok:
        return "no judge-legal via spot for %s in the box" % ST.nm(n)
    return "%d judge-legal via spots for %s: %s" % (len(ok), ST.nm(n), " ".join(fmt(p) for p in ok[:60]))

CMDS = dict(load=c_load, info=c_info, fixed=c_fixed, check=c_check, items=c_items, rip=c_rip, route=c_route, path=c_path,
            seg=c_seg, via=c_via, move=c_move, free=c_free, cut=c_cut, solve=c_solve, seq=c_seq, undo=c_undo, save=c_save,
            restore=c_restore, reset=c_reset, vscan=c_vscan, export=c_export, show=c_show, prune=c_prune)
CMDS["del"] = c_del
MUTATE = {"rip", "route", "path", "seg", "via", "move", "solve", "seq", "undo", "restore", "reset", "del", "prune"}


def handle(argv):
    if not argv or argv[0] == "help":
        return HELP
    cmd = argv[0]
    if cmd not in CMDS:
        return "unknown command %r\n%s" % (cmd, HELP)
    if cmd != "load" and ST.win is None:
        return "no window loaded (load WIN)"
    try:
        res = CMDS[cmd](argv[1:])
    except Exception:
        res = "ERROR " + traceback.format_exc().strip().splitlines()[-1]
    if ST.win is not None:
        if cmd in MUTATE:
            ST.persist()
        ST.log(argv, res)
    return res


def serve(port):
    from multiprocessing.connection import Listener
    with Listener(("127.0.0.1", port), authkey=KEY) as L:
        print("fixer server on", port, flush=True)
        while True:
            with L.accept() as c:
                argv = c.recv()
                if argv == ["quit"]:
                    c.send("bye"); break
                c.send(handle(argv))


def client(argv, port):
    from multiprocessing.connection import Client
    with Client(("127.0.0.1", port), authkey=KEY) as c:
        c.send(argv)
        print(c.recv())


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        import subprocess
        sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))
    argv = sys.argv[1:]
    port = PORT
    if "--port" in argv:
        k = argv.index("--port"); port = int(argv[k + 1]); argv = argv[:k] + argv[k + 2:]
    if argv and argv[0] == "serve":
        serve(port)
    elif argv and argv[0] == "local":          # no server: one-shot (load + command), slow
        print(handle(["load", argv[1]])); print(handle(argv[2:]))
    else:
        client(argv, port)
