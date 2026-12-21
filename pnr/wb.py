"""wb.py - WindowBench core (ideas100 A27 / A32): window instances, the board context, and the judge.

A window is a self-contained routing sub-problem cut out of a board (see HARNESS.md):

  rect      [x0, y0, x1, y1] (mm).  Every copper item of the window nets that lies inside rect was ripped out.
  region    rect grown by margin_mm: the solver's copper must stay inside it.
  nets      the nets to route.  Their copper outside rect stays (fixed); where it crossed the rect border it now ends
            on the border: those ends are the ports.
  fixed     all other copper near the window (every net, within rect + FIXED_PAD mm) plus ALL the copper of the window
            nets outside rect (the connectivity judge needs the whole net).
  ref       the ripped copper (the source's own solution: the human's, or the failing run's) with its judged score.

The judge (true rules = the window's setup with the exact KiCad-true free space, never relaxed; geomcheck +
pull.net_islands) scores copper returned by a solver:

  viol      exact violations that involve a window net and are not already in the fixed copper alone
  unconn    sum over window nets of (islands of the whole net) - (target islands: the fixed copper with every island
            that touches the region merged), clamped at 0
  out_mm    copper length (+ 1 mm per via) outside the region;  foreign: items of nets that are not window nets
  solved    viol == 0 and unconn == 0 and out_mm == 0 and foreign == 0

Library only; harness.py runs solvers, extract_windows.py builds the windows.
"""
import collections, copy, glob, hashlib, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PNR = HERE
if PNR not in sys.path:
    sys.path.insert(0, PNR)
import paths  # noqa: E402
WINDIR = paths.runs("windows")
# saved runs are read in place (<PNR_WORK>/runs, or PNR_RUNS)
LIVE_RUNS = paths.runs()

import shapely                                          # noqa: E402
from shapely.geometry import LineString, Point          # noqa: E402

FIXED_PAD = 3.0         # fixed copper of other nets kept within rect + this (mm)
MARGIN = 0.5            # default region margin around rect (mm)


def seg_geom(s):
    a, b = tuple(s["a"]), tuple(s["b"])
    return LineString([a, b]) if a != b else Point(a)


def copper_len(c):
    return sum(math.dist(s["a"], s["b"]) for s in c["segments"])


# ---------------------------------------------------------------------------------------------- board context
_CTX = {}


def setup_key(su):
    return hashlib.sha1(json.dumps(su, sort_keys=True).encode()).hexdigest()[:12]


def load_board(board):
    """the board model as flow.py sees it (teardrop zones of the stripped human copper dropped)."""
    import setup as setup_mod
    bd = json.load(open(paths.extract_json(board)))
    setup_mod.drop_teardrops(bd)
    return bd


def judge_setup(su):
    """true rules: the setup without any relaxation, exact KiCad-true free space and the gridless engine."""
    import relaxed
    s = relaxed.true_setup(su)
    for k in ("realise", "realise_from"):
        s.pop(k, None)
    return s


def build_router(board, su, seed=0, log=None):
    """a fresh Router on the board (true-rule setup).  Solvers that mutate a router build their own with this."""
    from router import Router
    return Router(load_board(board), judge_setup(su), log=log or (lambda s: None), seed=seed)


def context(board, su):
    """shared, read-only judge router per (board, setup)."""
    k = (board, setup_key(su))
    if k not in _CTX:
        _CTX.clear()                    # one board at a time (memory)
        t = time.time()
        _CTX[k] = build_router(board, su)
        _CTX[k]._wb_init_s = time.time() - t
    return _CTX[k]


# ---------------------------------------------------------------------------------------------- windows
class Window:
    """a loaded window.  Attributes: id, board, kind, rect, region (shapely polygon), region_box, margin, nets,
    widths, ports, fixed, ref, ref_score, setup, R (shared judge router: treat as read-only), meta (the raw JSON)."""

    def __init__(self, d, path=None):
        self.meta = d
        self.path = path
        self.id = d["id"]; self.board = d["board"]; self.kind = d["kind"]
        self.rect = tuple(d["rect"])
        self.margin = float(d.get("margin_mm", MARGIN))
        self.region = shapely.box(*self.rect).buffer(self.margin, join_style=2)
        self.region_box = tuple(self.region.bounds)
        self.nets = list(d["nets"])
        self.widths = dict(d["widths"])
        self.ports = list(d.get("ports", []))
        self.fixed = d["fixed"]
        self.ref = d.get("ref")
        self.ref_score = d.get("ref_score")
        self.setup = d["setup"]
        self._R = None
        self._base = None
        self._target = None

    @property
    def R(self):
        if self._R is None:
            self._R = context(self.board, self.setup)
        return self._R

    def fixed_copy(self):
        return dict(segments=[dict(s) for s in self.fixed["segments"]], vias=[dict(v) for v in self.fixed["vias"]])

    def hard_confine(self, w, net=None):
        """gridless hard obstacles that keep a track of width w inside the region: per layer, (board box minus
        region) inflated by w / 2 (exactroute.connect / gridless.connect `hard`).  With net: that net's pads which
        touch the region are carved out (a pad on the region border stays reachable)."""
        g = self.R.g
        gb = shapely.box(*g.outline.bounds).buffer(5.0, join_style=2)
        G = gb.difference(self.region)
        if net is not None:
            own = [p["poly"].buffer(w + 0.05) for p in g.pads if p["net"] == net and p["kind"] != "npth"
                   and p["poly"].intersects(self.region)]
            if own:
                G = G.difference(shapely.union_all(own))
        return [(G, w / 2, [li]) for li in range(len(g.layers))]

    def base_keys(self):
        if self._base is None:
            import exactroute as X
            self._base = {vkey(v) for v in X.local_check(self.R, self.fixed, set(self.nets), self.region_box)}
        return self._base

    def target(self):
        """target island count per net: the fixed copper's islands, those touching the region merged."""
        if self._target is None:
            self._target = {n: islands_merged(self.R, n, [s for s in self.fixed["segments"] if s["net"] == n],
                                              [v for v in self.fixed["vias"] if v["net"] == n], self.region)
                            for n in self.nets}
        return self._target


def vkey(v):
    return (v[0], v[1], v[2], round(v[3], 3), round(v[4], 3))


def list_windows(spec="all", windir=WINDIR):
    """spec: 'all' (windows/*.json), a suite subfolder name ('lko1_boardA'), a comma list of ids or paths, or a glob."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if part == "all":
            out += sorted(glob.glob(os.path.join(windir, "*.json")))
        elif os.path.isdir(os.path.join(windir, part)):
            out += sorted(glob.glob(os.path.join(windir, part, "*.json")))
        elif os.path.exists(part):
            out.append(part)
        elif os.path.exists(os.path.join(windir, part + ".json")):
            out.append(os.path.join(windir, part + ".json"))
        else:
            hits = sorted(glob.glob(os.path.join(windir, part))) or sorted(glob.glob(os.path.join(windir, "*", part + ".json")))
            if not hits:
                raise SystemExit("no window matches %r" % part)
            out += hits
    return out


def load_window(path):
    return Window(json.load(open(path)), path)


# ---------------------------------------------------------------------------------------------- connectivity
def islands_merged(R, net, segs, vias, region=None):
    """pull.net_islands (KiCad joining rule; islands holding a pad or a via) with every item that intersects region
    joined into one (the solver may join all of them)."""
    g = R.g
    items = []
    for s in segs:
        a, b = tuple(s["a"]), tuple(s["b"])
        items.append(("t", seg_geom(s), s["w"] / 2, {s["layer"]}, (Point(a), Point(b))))
    for v in vias:
        P_ = Point(v["x"], v["y"])
        items.append(("v", P_, v["d"] / 2, set(g.layers), (P_,)))
    npad = 0
    for p in g.pads:
        if p["net"] == net and p["kind"] != "npth" and p["layers"]:
            items.append(("p", p["poly"], 0.0, {g.layers[l] for l in p["layers"]}, (Point(p["X"], p["Y"]),))); npad += 1
    if npad + len(vias) < 2:
        return 1
    par = list(range(len(items)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    tree = shapely.STRtree([it[1] for it in items])
    rmax = max(it[2] for it in items)
    for k, (kind, G, r, ls, ends) in enumerate(items):
        rc = r if kind == "t" else 0.0
        for e in ends:
            for j in tree.query(e, predicate="dwithin", distance=rmax + rc + 1e-6):
                if j == k:
                    continue
                kind2, G2, r2, ls2, _ = items[j]
                if ls & ls2 and G2.distance(e) <= r2 + rc + 1e-6:
                    par[f(j)] = f(k)
    if region is not None:
        touch = [k for k, it in enumerate(items) if it[1].buffer(it[2]).intersects(region)]
        for k in touch[1:]:
            par[f(k)] = f(touch[0])
    nv0 = len(items) - npad - len(vias)
    return len({f(k) for k in range(nv0, len(items))})


# ---------------------------------------------------------------------------------------------- judge
def judge(win, copper, t=None):
    """score solver copper (route dict of the window nets' new copper).  Returns a dict (see module doc)."""
    import exactroute as X
    import pull
    R = win.R
    nets = set(win.nets)
    segs = [s for s in copper.get("segments", []) if s.get("net") in nets]
    vias = [v for v in copper.get("vias", []) if v.get("net") in nets]
    foreign = len(copper.get("segments", [])) + len(copper.get("vias", [])) - len(segs) - len(vias)
    full = dict(segments=win.fixed["segments"] + segs, vias=win.fixed["vias"] + vias)
    base = win.base_keys()
    viol = [v for v in X.local_check(R, full, nets, win.region_box) if vkey(v) not in base]
    # copper outside the region
    reg = win.region.buffer(1e-6)
    out = 0.0
    for s in segs:
        G = seg_geom(s)
        if not reg.covers(G):
            out += G.difference(reg).length if G.length > 0 else 0.0
    out += sum(1.0 for v in vias if not reg.covers(Point(v["x"], v["y"])))
    tg = win.target()
    per = {}
    unc = 0
    for n in win.nets:
        ns = [s for s in full["segments"] if s["net"] == n]
        nv = [v for v in full["vias"] if v["net"] == n]
        isl = pull.net_islands(R, n, ns, nv)
        e = max(0, isl - tg[n])
        unc += e
        per[n] = dict(islands=isl, target=tg[n], viol=sum(1 for v in viol if n in (v[0], v[1])))
    res = dict(viol=len(viol), unconn=unc, out_mm=round(out, 3), foreign=foreign,
               length=round(sum(math.dist(s["a"], s["b"]) for s in segs), 3), vias=len(vias),
               min_gap=round(min([v[5] for v in viol], default=0.0), 4) if viol else None,
               viol_pts=[[v[0], v[1], v[2], round(v[3], 3), round(v[4], 3), round(v[5], 4)] for v in viol[:30]],
               nets=per)
    res["solved"] = bool(res["viol"] == 0 and unc == 0 and out == 0 and foreign == 0)
    if t is not None:
        res["time_s"] = round(t, 2)
    return res
