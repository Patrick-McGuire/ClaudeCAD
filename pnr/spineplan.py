"""spineplan.py - I124: coupled multi-net spine search (topology enumeration + lane-capacity spine search).

I122's lesson: every operator finish was a coupled move of 2-6 nets, and the auto spines of a single corridor ran
through congestion.  This module plans a *group* of nets jointly:

  * a topology = an ordered list of bundles; a bundle = nets (laid as parallel lanes at the exact minimum pitch, as
    in pnr/corridor.py), one copper layer, a start and an end point (where the spine begins / ends; the lanes' fans
    join the anchors: own copper, pads, or a via when the anchor is on the other layer) and optional waypoints that
    fix the homotopy (which side of an obstacle the spine passes);
  * enumeration: per bundle a list of layers and a list of waypoint alternatives, and (optionally) every lay order of
    the bundles -> the cartesian product (capped);
  * the coupled scratch board: the group's copper inside the region is ripped first; each bundle is searched on the
    board *plus the lanes of the bundles laid before it* (so later bundles see earlier spines exactly);
  * spine search: a lane-capacity map of the layer for this bundle (grid cells where the bundle's centre line is
    legal: every non-bundle obstacle of the corridor obstacle model - pads with class / local clearance and arc error,
    tracks, vias, holes, edge, keep-outs - grown by its clearance + the bundle half width), A* with octilinear moves,
    bend costs (45 deg cheap, 90 deg dearer, sharper refused) and a soft cost near the walls; the cell path is
    compressed and shortcut to a few octilinear segments;
  * scoring: corridor.py's exact dry run (lanes_of + fit + slack_report) on the coupled scratch board: per spine
    segment the slack of the outer lanes; any negative slack = infeasible.  score = length + 2 per layer change -
    10 x min slack (capped); infeasible topologies are reported with their worst segment;
  * realisation of the best few: rip the group in the region, lay the bundles with corridor (lanes + fans + vias,
    optionally the joint via-row solver), prune / re-join the touched nets by the exact engine, then small cplan
    boxes (pnr/clusterplan.py) for the fan-ins with the bundle nets fixed, then exact re-joins; the result is gated
    (exact violations / opens / multi-width nets never grow; KiCad errors never grow and KiCad items strictly drop).

Topology file (JSON):
  {"region": [x0,y0,x1,y1], "group": [nets ripped in the region], "targets": [opens to close],
   "search_grow": 1.0, "step": 0.05, "permute": false, "max_topologies": 64,
   "bundles": [{"name": "rp", "nets": ["A", "B"], "layer": ["B.Cu", "F.Cu"], "from": [x, y], "to": [x, y],
                "via": [[[x, y], ...], [...]]  (waypoint alternatives; [] = straight search),
                "start": "copper", "end": "copper", "via_start": false, ... (other corridor spec keys pass through)}],
   "edits": ["--rmseg ..", ...]  (gate2-style lines applied after the rip, before the bundles; optional),
   "boxes": [[x0,y0,x1,y1], ...]  (cplan fan-in boxes, bundle nets fixed), "cplan_budget": 300, "cplan_rounds": 4}

API
  free_map(R, route, nets, layer, box, step, half) -> (grid, x0, y0, step)
  search(R, route, nets, layer, pts, box, step) -> (spine or None, info)
  enumerate_topologies(T) -> [topology]
  plan(R, route, T, log) -> ranked [(score, feasible, topology, plans, report)]
  realise(S, topo, plans, T, log) -> (candidate route, report lines)
Toolbox command (pnr/toolbox/session.py): splan (see its help line).
"""
import copy
import heapq
import itertools
import math

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import box as sbox

import corridor as CO

DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
BEND = {0: 0.0, 1: 0.12, 2: 0.45}          # cost (mm) of a 0 / 45 / 90 degree turn; sharper turns are refused
WALL_K = 4                                  # cells over which the soft wall cost fades
WALL_C = 0.6                                # wall cost factor at the wall


def _r(p):
    return (round(p[0], 4), round(p[1], 4))


def bundle_half(R, route, nets):
    """half width of the bundle's copper measured from its centre line (outer lane centre + its half width)"""
    w = {n: CO.net_width(R, route, n) for n in nets}
    tot = sum(CO.pitch(R, nets[k], w[nets[k]], nets[k + 1], w[nets[k + 1]]) for k in range(len(nets) - 1))
    return tot / 2 + max(w.values()) / 2, w


def free_map(R, route, nets, layer, box, step, half):
    """bool grid [iy, ix]: True where the bundle centre line may run (all non-bundle obstacles grown by their
    clearance + half)"""
    obs = CO.obstacles(R, route, set(nets), layer)
    x0, y0, x1, y1 = box
    nx, ny = int(math.ceil((x1 - x0) / step)) + 1, int(math.ceil((y1 - y0) / step)) + 1
    env = sbox(x0 - 3, y0 - 3, x1 + 3, y1 + 3)
    tree = shapely.STRtree([o[0] for o in obs])
    polys = []
    for j in tree.query(env):
        G, r, lim, lab, onet = obs[j]
        L = max(lim(n) for n in nets)
        polys.append(G.buffer(r + L + half + CO.MARGIN, quad_segs=6))
    U = shapely.union_all(polys) if polys else shapely.Polygon()
    xs = x0 + step * np.arange(nx)
    ys = y0 + step * np.arange(ny)
    XX, YY = np.meshgrid(xs, ys)
    shapely.prepare(U)
    bad = shapely.contains_xy(U, XX.ravel(), YY.ravel()).reshape(ny, nx)
    inside = shapely.contains_xy(R.g.outline, XX.ravel(), YY.ravel()).reshape(ny, nx) if hasattr(R.g, "outline") else True
    return (~bad) & inside, x0, y0, step


def _wall_dist(free):
    """cells to the nearest blocked cell, capped at WALL_K (iterative 8-neighbour dilation)"""
    d = np.full(free.shape, WALL_K, dtype=np.int16)
    cur = ~free
    for k in range(WALL_K):
        d[cur & (d == WALL_K)] = k
        nb = cur.copy()
        nb[1:, :] |= cur[:-1, :]; nb[:-1, :] |= cur[1:, :]; nb[:, 1:] |= cur[:, :-1]; nb[:, :-1] |= cur[:, 1:]
        nb[1:, 1:] |= cur[:-1, :-1]; nb[:-1, :-1] |= cur[1:, 1:]; nb[1:, :-1] |= cur[:-1, 1:]; nb[:-1, 1:] |= cur[1:, :-1]
        cur = nb
    return d


def _cell(p, x0, y0, step):
    return int(round((p[1] - y0) / step)), int(round((p[0] - x0) / step))


def _snap_free(free, c, rmax):
    """nearest free cell to c within rmax cells (c itself when free)"""
    ny, nx = free.shape
    if 0 <= c[0] < ny and 0 <= c[1] < nx and free[c]:
        return c
    best = None
    for dy in range(-rmax, rmax + 1):
        for dx in range(-rmax, rmax + 1):
            q = (c[0] + dy, c[1] + dx)
            if 0 <= q[0] < ny and 0 <= q[1] < nx and free[q]:
                dd = dx * dx + dy * dy
                if best is None or dd < best[0]:
                    best = (dd, q)
    return best[1] if best else None


def _astar(free, wall, a, b, d0=None, step=0.05, budget_nodes=2_000_000, wall_c=WALL_C):
    """octilinear A* on the free grid from cell a to cell b; state = (cell, direction) -> list of cells or None"""
    ny, nx = free.shape
    SQ2 = math.sqrt(2.0)

    def h(c):
        dy, dx = abs(c[0] - b[0]), abs(c[1] - b[1])
        return step * (max(dx, dy) + (SQ2 - 1) * min(dx, dy))
    start = (a[0], a[1], -1 if d0 is None else d0)
    g = {start: 0.0}
    prev = {}
    pq = [(h(a), 0.0, start)]
    n = 0
    while pq:
        f, gc, s = heapq.heappop(pq)
        if gc > g.get(s, 1e18) + 1e-12:
            continue
        if (s[0], s[1]) == b:
            out = [(s[0], s[1])]
            while s in prev:
                s = prev[s]
                out.append((s[0], s[1]))
            return out[::-1]
        n += 1
        if n > budget_nodes:
            return None
        for k, (dx, dy) in enumerate(DIRS):
            if s[2] >= 0:
                t = min((k - s[2]) % 8, (s[2] - k) % 8)
                if t > 2:
                    continue
                tc = BEND[t]
            else:
                tc = 0.0
            q = (s[0] + dy, s[1] + dx)
            if not (0 <= q[0] < ny and 0 <= q[1] < nx) or not free[q]:
                continue
            if dx and dy and not (free[s[0] + dy, s[1]] and free[s[0], s[1] + dx]):
                continue
            L = step * (SQ2 if dx and dy else 1.0)
            wc = wall_c * (WALL_K - wall[q]) / WALL_K
            ng = gc + L * (1.0 + wc) + tc
            ns = (q[0], q[1], k)
            if ng < g.get(ns, 1e18) - 1e-12:
                g[ns] = ng
                prev[ns] = s
                heapq.heappush(pq, (ng + h(q), ng, ns))
    return None


def _seg_free(free, c1, c2):
    """an octilinear cell segment lies on free cells (and its diagonal corners)"""
    dy, dx = c2[0] - c1[0], c2[1] - c1[1]
    if not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
        return False
    n = max(abs(dx), abs(dy))
    if n == 0:
        return bool(free[c1])
    sy, sx = (dy > 0) - (dy < 0), (dx > 0) - (dx < 0)
    for i in range(n + 1):
        y, x = c1[0] + sy * i, c1[1] + sx * i
        if not free[y, x]:
            return False
        if sx and sy and i < n and not (free[y + sy, x] and free[y, x + sx]):
            return False
    return True


def _compress(cells, free):
    """cell path -> few octilinear corner cells (direction runs, then greedy shortcuts)"""
    if len(cells) < 3:
        return list(cells)
    pts = [cells[0]]
    for i in range(1, len(cells) - 1):
        d1 = (cells[i][0] - cells[i - 1][0], cells[i][1] - cells[i - 1][1])
        d2 = (cells[i + 1][0] - cells[i][0], cells[i + 1][1] - cells[i][1])
        if d1 != d2:
            pts.append(cells[i])
    pts.append(cells[-1])
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not _seg_free(free, pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    # drop turns sharper than 90 degrees produced by shortcuts (keep the original corner instead)
    return out


def via_site_map(R, route, nets, box, step, vd=None):
    """bool grid: True where a via of the bundle nets (diameter vd, default the session via) is legal on every copper
    layer against all non-bundle copper (the corridor obstacle model; hole rules are left to the exact judge)"""
    vd = vd or getattr(R, "VIA_D", None) or 0.65
    m = None
    for L in R.g.layers:
        if L not in ("F.Cu", "B.Cu"):
            continue            # inner GND planes: the pour clears itself round the via
        # I127 fix: the via centre needs clearance + via radius (I124 used vd/2 - w/2, ~0.09 mm too lax)
        f, x0, y0, st = free_map(R, route, nets, L, box, step, vd / 2)
        m = f if m is None else (m & f)
    return m


def search(R, route, nets, layer, pts, box, step=0.05, snap_mm=1.2, via_ends=(False, False), wall_c=WALL_C):
    """spine of the bundle `nets` on `layer` through the points pts (start, waypoints.., end) on route ->
    (spine [(x, y)] or None, info dict).  via_ends (start, end): that end must be a legal via site of the bundle
    (one-net bundles; the end is snapped to the nearest cell that is both lane-free and via-free)"""
    half, w = bundle_half(R, route, nets)
    free, x0, y0, st = free_map(R, route, nets, layer, box, step, half)
    if any(via_ends) and len(nets) == 1:
        vm = via_site_map(R, route, nets, box, step)
        for i, need in ((0, via_ends[0]), (len(pts) - 1, via_ends[1])):
            if need:
                c = _snap_free(free & vm, _cell(pts[i], x0, y0, st), int(snap_mm / st))
                if c is None:
                    return None, dict(half=half, free_frac=0, fail="no via site within %.1f mm of %s" % (snap_mm, pts[i]))
                pts = list(pts)
                pts[i] = (x0 + c[1] * st, y0 + c[0] * st)
    wall = _wall_dist(free)
    cells = []
    info = dict(half=round(half, 4), free_frac=round(float(free.mean()), 3))
    d0 = None
    for k in range(len(pts) - 1):
        a = _snap_free(free, _cell(pts[k], x0, y0, st), int(snap_mm / st))
        b = _snap_free(free, _cell(pts[k + 1], x0, y0, st), int(snap_mm / st))
        if a is None or b is None:
            info["fail"] = "no free cell within %.1f mm of %s" % (snap_mm, pts[k] if a is None else pts[k + 1])
            return None, info
        if cells and a != cells[-1]:
            a = cells[-1]
        path = _astar(free, wall, a, b, d0, st, wall_c=wall_c)
        if path is None:
            info["fail"] = "no free path %s -> %s on %s (bundle half width %.3f)" % (_r(pts[k]), _r(pts[k + 1]), layer, half)
            return None, info
        if len(path) >= 2:
            dd = (path[-1][0] - path[-2][0], path[-1][1] - path[-2][1])
            d0 = DIRS.index((dd[1], dd[0])) if (dd[1], dd[0]) in DIRS else None
        cells += path if not cells else path[1:]
    comp = _compress(cells, free)
    spine = [(x0 + c[1] * st, y0 + c[0] * st) for c in comp]
    spine = [_r(p) for p in spine]
    spine = CO.clean_spine(spine)
    info["cells"] = len(cells)
    return spine, info


def _lane_segments(P):
    out = []
    for k, n in enumerate(P.nets):
        out += CO._segs(n, P.layer, P.w[n], P.lanes[k])
    return out


def enumerate_topologies(T):
    """cartesian product of the bundles' layer / waypoint alternatives (x lay orders if permute) -> [topology]"""
    per = []
    for b in T["bundles"]:
        layers = b["layer"] if isinstance(b["layer"], list) else [b["layer"]]
        vias = b.get("via") or [[]]
        per.append([(L, k) for L in layers for k in range(len(vias))])
    orders = list(itertools.permutations(range(len(T["bundles"])))) if T.get("permute") else [tuple(range(len(T["bundles"])))]
    out = []
    for order in orders:
        for choice in itertools.product(*per):
            topo = []
            for i in order:
                b = T["bundles"][i]
                L, k = choice[i]
                vias = b.get("via") or [[]]
                topo.append(dict(b, layer=L, waypoints=vias[k], alt=k, name=b.get("name", "b%d" % i)))
            out.append(topo)
            if len(out) >= int(T.get("max_topologies", 64)):
                return out
    return out


# ---------------------------------------------------------------------------------------------------------------
# I127: displaced-net accounting.  The binding constraint on I124's T2 was not lane capacity but the via room the
# displaced nets need: every group net whose old copper crosses a planned lane on the same layer must change layer
# round it, i.e. needs a via on each side of the lane (one, when its old via on one side can simply move across).
# The vias of all displaced nets compete for the same legal via sites (pockets between the lanes).  `account`
# counts the demand, finds the legal sites per net on the coupled scratch board (lanes + bundle vias laid), packs
# them (via-via spacing), and reports per pocket sites / capacity / demand / deficit.  A deficit = infeasible,
# found before any realisation.

REACH = 1.6        # mm from the crossing within which a displaced net's layer-change via may sit
VV = 0.85          # via-via centre spacing of different nets (0.65 via + 0.2 clearance)
VV_SAME = 0.55     # same net (hole-to-hole 0.25 + drill 0.3)


def _side(G, p):
    (ax, ay), (bx, by) = G.coords[0], G.coords[-1]
    return (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)


def _label(mask):
    """8-connected components of a bool grid -> (labels, n)"""
    try:
        from scipy import ndimage
        return ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    except Exception:              # tiny fallback (BFS)
        lab = np.zeros(mask.shape, dtype=int)
        n = 0
        for c in zip(*np.nonzero(mask)):
            if lab[c]:
                continue
            n += 1
            st = [c]
            lab[c] = n
            while st:
                y, x = st.pop()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        q = (y + dy, x + dx)
                        if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and mask[q] and not lab[q]:
                            lab[q] = n
                            st.append(q)
        return lab, n


def _pack(cells, d):
    """greedy count of points of `cells` [(x, y)] placeable at mutual distance >= d (sorted scan)"""
    out = []
    for p in sorted(cells):
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= d * d for q in out):
            out.append(p)
    return len(out)


def crossings(R, orig, T, lanes, laid):
    """[(net, layer, point, lane geometry, bundle name, kind)] where a group net's old copper in the region meets a
    planned lane on the same layer (kind 'x' = centre lines cross, 'graze' = closer than the pitch, 'via' = its old
    via inside the lane's keep-out)"""
    region = sbox(*T["region"])
    shapely.prepare(region)
    out = []
    for n in [m for m in T.get("group", []) if m not in laid]:
        segs = [s for s in orig["segments"] if s["net"] == n and region.intersects(CO._geom(s))]
        vias = [v for v in orig["vias"] if v["net"] == n and region.contains(shapely.Point(v["x"], v["y"]))]
        seen = []
        for want in ("x", "graze"):          # true crossings first, so a graze at a lane corner never hides one
            for bn, L, G, w, bname in lanes:
                c = max(R.clr(n), R.clr(bn))
                for s in segs:
                    if s["layer"] != L:
                        continue
                    g = CO._geom(s)
                    q = None
                    if want == "x" and g.intersects(G):
                        I = g.intersection(G)
                        q = I if isinstance(I, shapely.Point) else I.centroid if not I.is_empty else None
                    elif want == "graze" and not g.intersects(G) and g.distance(G) < (w + s["w"]) / 2 + c - 1e-4:
                        q = shapely.ops.nearest_points(G, g)[1]
                    if q is None:
                        continue
                    q = (round(q.x, 3), round(q.y, 3))
                    if any(t[0] == bname and math.hypot(q[0] - t[1][0], q[1] - t[1][1]) < 0.5 for t in seen):
                        continue
                    seen.append((bname, q))
                    out.append((n, L, q, G, bname, want))
        for bn, L, G, w, bname in lanes:
            c = max(R.clr(n), R.clr(bn))
            for v in vias:
                if shapely.Point(v["x"], v["y"]).distance(G) < v["d"] / 2 + w / 2 + c - 1e-4:
                    q = (v["x"], v["y"])
                    if any(t[0] == bname and math.hypot(q[0] - t[1][0], q[1] - t[1][1]) < 0.5 for t in seen):
                        continue
                    seen.append((bname, q))
                    out.append((n, L, q, G, bname, "via"))
    return out


def account(R, orig, scratch, T, lanes, laid, box, step, reach=None):
    """displaced-net accounting on the coupled scratch board -> dict(lines, deficit, placed, demands)"""
    import shapely.ops  # noqa: F401  (crossings uses nearest_points)
    reach = float(T.get("reach", reach or REACH))
    xs = crossings(R, orig, T, lanes, laid)
    lines = []
    if not xs:
        return dict(lines=["  displaced: none (no group net crosses a lane)"], deficit=0, placed=[], demands=[])
    maps = {}
    union = None
    for n in sorted({x[0] for x in xs}):
        vm = via_site_map(R, scratch, [n], box, step)
        maps[n] = vm
        union = vm.copy() if union is None else (union | vm)
    x0, y0 = box[0], box[1]
    lab, npk = _label(union)
    ny, nx = union.shape
    XX = x0 + step * np.arange(nx)
    YY = y0 + step * np.arange(ny)
    demands = []
    for n, L, q, G, bname, kind in xs:
        own = [(v["x"], v["y"]) for v in orig["vias"] if v["net"] == n and
               math.hypot(v["x"] - q[0], v["y"] - q[1]) <= reach]
        sides = []
        if kind == "x":
            sa = [p for p in own if _side(G, p) > 0]
            sb = [p for p in own if _side(G, p) < 0]
            # an old layer change on one side can move across the lane: then only the far side needs a new via
            if sa and not sb:
                sides = [-1]
            elif sb and not sa:
                sides = [+1]
            elif sa and sb:
                sides = []
            else:
                sides = [+1, -1]
        elif kind == "via":
            sides = [0]
        else:
            sides = []            # graze: the net shifts sideways (re-join), no layer change counted
        lines.append("  displaced: %s %s %s lane %s at (%.3f,%.3f) -> %s" % (
            n, kind, L[0], bname, q[0], q[1], "no via" if not sides else
            "via %s" % " + ".join({1: "left", -1: "right", 0: "either side"}[s] for s in sides)))
        others = [g for (_, LL, g, _, bn) in lanes if LL == L and g is not G]
        cy0, cy1 = max(0, int((q[1] - reach - y0) / step)), min(ny, int((q[1] + reach - y0) / step) + 2)
        cx0, cx1 = max(0, int((q[0] - reach - x0) / step)), min(nx, int((q[0] + reach - x0) / step) + 2)
        vm = maps[n]
        for s in sides:
            cand = []
            for iy in range(cy0, cy1):
                for ix in range(cx0, cx1):
                    if not vm[iy, ix]:
                        continue
                    p = (float(XX[ix]), float(YY[iy]))
                    dq = math.hypot(p[0] - q[0], p[1] - q[1])
                    if dq > reach or (s and _side(G, p) * s <= 0):
                        continue
                    if others and any(shapely.LineString([q, p]).intersects(g) for g in others
                                      if g.distance(shapely.Point(q)) < reach):
                        continue
                    cand.append((dq, p, int(lab[iy, ix])))
            cand.sort()
            demands.append(dict(net=n, q=q, side=s, lane=bname, cand=cand))
    # joint packing: fewest candidates first, each placed at the candidate that kills the fewest other candidates
    best = None
    orders = [sorted(range(len(demands)), key=lambda i: len(demands[i]["cand"]))]
    orders.append(list(range(len(demands))))
    orders.append(sorted(range(len(demands)), key=lambda i: -len(demands[i]["cand"])))
    for order in orders:
        placed, miss = [], []
        for i in order:
            D = demands[i]
            ok = [c for c in D["cand"] if all(math.hypot(c[1][0] - p[0], c[1][1] - p[1]) >=
                                              (VV_SAME if pn == D["net"] else VV) - 1e-6 for pn, p, _, _ in placed)]
            if not ok:
                miss.append(i)
                continue

            def kills(c):
                k = 0
                for j in order:
                    if j == i or j in miss or any(pp[3] == j for pp in placed):
                        continue
                    k += sum(1 for cc in demands[j]["cand"] if math.hypot(cc[1][0] - c[1][0], cc[1][1] - c[1][1]) < VV)
                return k
            c = min(ok[:60], key=lambda c: (kills(c), c[0]))
            placed.append((D["net"], c[1], c[2], i))
        if best is None or len(miss) < len(best[1]):
            best = (placed, miss)
    placed, miss = best
    # per-pocket report
    pk = {}
    for i, D in enumerate(demands):
        for c in D["cand"]:
            pk.setdefault(c[2], set()).add(i)
    for pid in sorted(pk):
        cells = [(float(XX[ix]), float(YY[iy])) for iy, ix in zip(*np.nonzero(lab == pid))]
        bx = (min(c[0] for c in cells), min(c[1] for c in cells), max(c[0] for c in cells), max(c[1] for c in cells))
        dem = sorted(pk[pid])
        got = [p for p in placed if p[2] == pid]
        lines.append("  pocket P%d [%.2f..%.2f x %.2f..%.2f]: %d site cells, holds %d; reachable demand %d (%s); placed %d" % (
            pid, bx[0], bx[2], bx[1], bx[3], len(cells), _pack(cells, VV), len(dem),
            ", ".join("%s:%s" % (demands[i]["net"], {1: "L", -1: "R", 0: "*"}[demands[i]["side"]]) for i in dem), len(got)))
    for i in miss:
        D = demands[i]
        lines.append("  DEFICIT: %s needs a via %s of lane %s near (%.3f,%.3f): %s" % (
            D["net"], {1: "left", -1: "right", 0: "near"}[D["side"]], D["lane"], D["q"][0], D["q"][1],
            "no legal site within %.1f mm" % reach if not D["cand"] else "all %d sites taken by the other vias" % len(D["cand"])))
    for n, p, pid, i in placed:
        lines.append("  via plan: %s at (%.3f,%.3f) (P%d)" % (n, p[0], p[1], pid))
    lines.append("  displaced vias: demand %d, placed %d, deficit %d" % (len(demands), len(placed), len(miss)))
    return dict(lines=lines, deficit=len(miss), placed=[(n, p) for n, p, _, _ in placed], demands=demands)


def via_point_ok(R, route, n, p, vd=None):
    """exact: a via of net n at p clears every other-net obstacle on F and B (corridor obstacle model)"""
    vd = vd or R.VIA_D
    P_ = shapely.Point(p)
    env = P_.buffer(3.0)
    for L in ("F.Cu", "B.Cu"):
        for G, r, lim, lab, onet in CO.obstacles(R, route, {n}, L):
            if not G.intersects(env) and G.distance(P_) > 3.0:
                continue
            if G.distance(P_) < r + lim(n) + vd / 2 - 2e-3:      # existing copper sits at exact fit (1e-4 rounding)
                return False
    return True


def _anchors(R, orig, n, region):
    """where a ripped group net must be re-joined inside the region: its pads in the region and the points where its
    old copper leaves the region -> [(x, y, (layers,))]"""
    out = []
    shapely.prepare(region)
    for p in R.g.pads:
        if p["net"] == n and p["layers"] and region.contains(shapely.Point(p["X"], p["Y"])):
            out.append((p["X"], p["Y"], tuple(R.g.layers[l] for l in p["layers"] if R.g.layers[l] in ("F.Cu", "B.Cu"))))
    bd = region.boundary
    for s in orig["segments"]:
        if s["net"] != n:
            continue
        g = CO._geom(s)
        if not g.intersects(region):
            continue
        I = g.intersection(bd)
        for q in ([I] if isinstance(I, shapely.Point) else list(getattr(I, "geoms", []))):
            if isinstance(q, shapely.Point):
                if not any(math.hypot(q.x - a[0], q.y - a[1]) < 0.05 and s["layer"] in a[2] for a in out):
                    out.append((q.x, q.y, (s["layer"],)))
    return out


def _bfs01(free, vias, src, dst_mask, vcost=40.0, budget=3_000_000, old=None, pref=None, extra=None, vextra=None):
    """Dijkstra on (layer, iy, ix): 8-neighbour moves (diagonal corners free) cost their length in cells, a layer
    change (only on a via cell) costs vcost cells (the fewest layer changes first, then the shortest path).
    old: bool [iy, ix] old via spots of the net (a layer change there costs 0.3 vcost); pref: bool [l, iy, ix] cells
    on the net's old copper (moves cost half: an undisturbed net keeps its old path, so the nets it does not need to
    displace stay out of the way of the others).
    src: [(l, iy, ix)] -> (path [(l, iy, ix)], n vias) or (None, None)"""
    nl, ny, nx = free.shape
    SQ2 = math.sqrt(2.0)
    dist = np.full(free.shape, 1e18)
    prev = {}
    pq = []
    for s in src:
        dist[s] = 0.0
        pq.append((0.0, s))
    heapq.heapify(pq)
    n = 0
    while pq:
        d, s = heapq.heappop(pq)
        if d > dist[s] + 1e-9:
            continue
        n += 1
        if n > budget:
            return None, None
        l, y, x = s
        if dst_mask[s]:
            out = [s]
            while s in prev:
                s = prev[s]
                out.append(s)
            out = out[::-1]
            return out, sum(1 for i in range(len(out) - 1) if out[i][0] != out[i + 1][0])
        if vias[y, x]:
            t = (1 - l, y, x)
            vc = vcost * (0.3 if old is not None and old[y, x] else 1.0) + (vextra[y, x] if vextra is not None else 0.0)
            if free[t] and dist[t] > d + vc:
                dist[t] = d + vc
                prev[t] = s
                heapq.heappush(pq, (d + vc, t))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dx or dy):
                    continue
                yy, xx = y + dy, x + dx
                if not (0 <= yy < ny and 0 <= xx < nx) or not free[l, yy, xx]:
                    continue
                if dx and dy and not (free[l, y + dy, x] and free[l, y, x + dx]):
                    continue
                t = (l, yy, xx)
                nd = d + (SQ2 if dx and dy else 1.0) * (0.5 if pref is not None and pref[t] else 1.0) + \
                    (extra[t] if extra is not None else 0.0)
                if dist[t] > nd + 1e-9:
                    dist[t] = nd
                    prev[t] = s
                    heapq.heappush(pq, (nd, t))
    return None, None


def _path_copper(n, w, path, x0, y0, step, vd, vdr):
    """grid path -> (segments, vias) (runs of one layer compressed to straight pieces)"""
    segs, vias = [], []
    LN = ("F.Cu", "B.Cu")
    pt = lambda c: (round(x0 + c[2] * step, 4), round(y0 + c[1] * step, 4))
    i = 0
    while i < len(path) - 1:
        a = path[i]
        if path[i + 1][0] != a[0]:
            p = pt(a)
            vias.append(dict(net=n, x=p[0], y=p[1], d=vd, drill=vdr))
            i += 1
            continue
        j = i + 1
        d0 = (path[j][1] - a[1], path[j][2] - a[2])
        while j + 1 < len(path) and path[j + 1][0] == a[0] and (path[j + 1][1] - path[j][1], path[j + 1][2] - path[j][2]) == d0:
            j += 1
        segs.append(dict(net=n, layer=LN[a[0]], w=w, a=list(pt(a)), b=list(pt(path[j]))))
        i = j
    return segs, vias


def net_paths(R, orig, scratch, T, laid, box, step, order=None, log=None):
    """I127 joint displaced-net check: every ripped group net that is not laid by a bundle is re-joined on a coarse
    two-layer grid (track-centre free cells of its width, layer changes only on its legal via cells) with the
    fewest layer changes, one net after the other on the coupled scratch board (each found path is added as copper,
    so the nets compete for lanes and via sites) -> dict(lines, failed, vias, per)"""
    region = sbox(*T["region"])
    nets = [n for n in (order or T.get("group", [])) if n not in laid]
    cur = copy.deepcopy(scratch)
    lines, failed, per = [], [], {}
    for n in nets:
        anc = _anchors(R, orig, n, region)
        if len(anc) < 2:
            continue
        w = CO.net_width(R, cur, n)
        tol = float(T.get("grid_tol", 0.5 * step))     # a gap of exactly one pitch must keep a row of cells
        fF, x0, y0, st = free_map(R, cur, [n], "F.Cu", box, step, w / 2 - tol)
        fB, _, _, _ = free_map(R, cur, [n], "B.Cu", box, step, w / 2 - tol)
        free = np.stack([fF, fB])
        vm = via_site_map(R, cur, [n], box, step)
        # the net's old via spots stay usable when they are still exactly legal (the grid misses exact-fit sites)
        old = np.zeros(vm.shape, dtype=bool)
        for v in orig["vias"]:
            if v["net"] == n and box[0] <= v["x"] <= box[2] and box[1] <= v["y"] <= box[3] and \
                    via_point_ok(R, cur, n, (v["x"], v["y"])):
                c = _cell((v["x"], v["y"]), x0, y0, st)
                if 0 <= c[0] < vm.shape[0] and 0 <= c[1] < vm.shape[1]:
                    vm[c] = old[c] = True
                    free[0][c] = free[1][c] = True
        # cells on the net's old copper (preferred: cheap moves)
        pref = np.zeros(free.shape, dtype=bool)
        XX, YY = np.meshgrid(x0 + st * np.arange(free.shape[2]), y0 + st * np.arange(free.shape[1]))
        for l, L in enumerate(("F.Cu", "B.Cu")):
            gs = [CO._geom(s) for s in orig["segments"] if s["net"] == n and s["layer"] == L]
            if gs:
                U = shapely.union_all([g.buffer(st * 0.75) for g in gs])
                shapely.prepare(U)
                pref[l] = shapely.contains_xy(U, XX.ravel(), YY.ravel()).reshape(XX.shape) & free[l]
        cells = []
        for a in anc:
            cs = []
            for L in a[2]:
                l = 0 if L == "F.Cu" else 1
                c = _snap_free(free[l], _cell(a, x0, y0, st), int(0.4 / st))
                if c is not None:
                    cs.append((l, c[0], c[1]))
            cells.append(cs)
        if any(not cs for cs in cells):
            bad = [anc[k] for k, cs in enumerate(cells) if not cs]
            lines.append("  re-join %s: FAILED (anchor %s has no free cell)" % (n, " ".join("(%.2f,%.2f)" % a[:2] for a in bad)))
            failed.append(n)
            continue
        tree = set(cells[0])
        left = list(range(1, len(cells)))
        nv, segs, vias, ok = 0, [], [], True
        while left:
            dm = np.zeros(free.shape, dtype=bool)
            for k in left:
                for c in cells[k]:
                    dm[c] = True
            path, d = _bfs01(free, vm, list(tree), dm, old=old, pref=pref)
            if path is None:
                ok = False
                break
            end = path[-1]
            k = next(k for k in left if end in cells[k])
            left.remove(k)
            tree |= set(path)
            nv += d
            s2, v2 = _path_copper(n, w, path, x0, y0, st, R.VIA_D, R.VIA_DRILL)
            segs += s2
            vias += v2
        if not ok:
            lines.append("  re-join %s: FAILED (%d anchors, %d joined; no two-layer path with legal via cells)" % (
                n, len(cells), len(cells) - len(left)))
            failed.append(n)
            continue
        cur["segments"] += segs
        cur["vias"] += vias
        per[n] = (nv, [(v["x"], v["y"]) for v in vias])
        lines.append("  re-join %s: %d anchors, %d layer change(s)%s" % (
            n, len(cells), nv, (" at " + " ".join("(%.2f,%.2f)" % (v["x"], v["y"]) for v in vias)) if vias else ""))
    return dict(lines=lines, failed=failed, per=per, vias=sum(v[0] for v in per.values()), route=cur)


def _net_grid(R, orig, cur, n, region, box, step, T):
    """per-net coarse grid on `cur`: track-centre free cells per layer (width - tol), legal via cells (+ the net's old
    still-legal via spots), old-copper preference, anchor cells -> dict or None (fewer than two anchors) or str (fail)"""
    anc = _anchors(R, orig, n, region)
    if len(anc) < 2:
        return None
    w = CO.net_width(R, cur, n)
    tol = float(T.get("grid_tol", 0.5 * step))
    fF, x0, y0, st = free_map(R, cur, [n], "F.Cu", box, step, w / 2 - tol)
    fB, _, _, _ = free_map(R, cur, [n], "B.Cu", box, step, w / 2 - tol)
    free = np.stack([fF, fB])
    vm = via_site_map(R, cur, [n], box, step)
    old = np.zeros(vm.shape, dtype=bool)
    for v in orig["vias"]:
        if v["net"] == n and box[0] <= v["x"] <= box[2] and box[1] <= v["y"] <= box[3] and \
                via_point_ok(R, cur, n, (v["x"], v["y"])):
            c = _cell((v["x"], v["y"]), x0, y0, st)
            if 0 <= c[0] < vm.shape[0] and 0 <= c[1] < vm.shape[1]:
                vm[c] = old[c] = True
                free[0][c] = free[1][c] = True
    pref = np.zeros(free.shape, dtype=bool)
    XX, YY = np.meshgrid(x0 + st * np.arange(free.shape[2]), y0 + st * np.arange(free.shape[1]))
    for l, L in enumerate(("F.Cu", "B.Cu")):
        gs = [CO._geom(s) for s in orig["segments"] if s["net"] == n and s["layer"] == L]
        if gs:
            U = shapely.union_all([g.buffer(st * 0.75) for g in gs])
            shapely.prepare(U)
            pref[l] = shapely.contains_xy(U, XX.ravel(), YY.ravel()).reshape(XX.shape) & free[l]
    cells = []
    for a in anc:
        cs = []
        for L in a[2]:
            l = 0 if L == "F.Cu" else 1
            c = _snap_free(free[l], _cell(a, x0, y0, st), int(0.4 / st))
            if c is not None:
                cs.append((l, c[0], c[1]))
        cells.append(cs)
    if any(not cs for cs in cells):
        return "anchor %s has no free cell" % " ".join("(%.2f,%.2f)" % a[:2] for k, a in enumerate(anc) if not cells[k])
    return dict(free=free, vm=vm, old=old, pref=pref, cells=cells, w=w, x0=x0, y0=y0, st=st)


def _disk(r):
    r = max(0, int(r))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r + 1e-9


def negotiate(R, orig, scratch, T, laid, box, step, iters=None, log=None):
    """I127 negotiated joint re-join (PathFinder on the coarse two-layer grid): all ripped group nets not laid by a
    bundle are routed against the fixed copper; the nets' own paths only cost each other (present-sharing +
    history costs on the clearance footprints), rerouted until no footprint conflict is left or `iters` run out.
    -> dict(lines, ok, conflicts, per {net: (vias, [(x, y)])}, route (scratch + grid copper), paths)"""
    from scipy import ndimage
    region = sbox(*T["region"])
    iters = int(iters or T.get("neg_iters", 20))
    nets = [n for n in (T.get("order") or T.get("group", [])) if n not in laid]
    G, lines, failed = {}, [], []
    for n in nets:
        g = _net_grid(R, orig, scratch, n, region, box, step, T)
        if g is None:
            continue
        if isinstance(g, str):
            lines.append("  negotiate %s: FAILED (%s)" % (n, g))
            failed.append(n)
            continue
        G[n] = g
    if not G:
        return dict(lines=lines, ok=not failed, conflicts=0, per={}, route=scratch, paths={})
    shp = next(iter(G.values()))["free"].shape
    st = step
    wmax = max(g["w"] for g in G.values())
    vd = R.VIA_D
    clr = 0.2
    fp = {}                                   # net -> (track-probe footprint, via-probe footprint) [2, ny, nx]
    occT = np.zeros(shp, dtype=np.int16)
    occV = np.zeros(shp, dtype=np.int16)
    hist = np.zeros(shp, dtype=np.float32)
    paths = {}
    pres = 0.5

    def footprint(n, path):
        g = G[n]
        pc = np.zeros(shp, dtype=bool)
        vc = np.zeros(shp[1:], dtype=bool)
        for i, (l, y, x) in enumerate(path):
            pc[l, y, x] = True
            if i + 1 < len(path) and path[i + 1][0] != l:
                vc[y, x] = True
        c = max(clr, R.clr(n))
        fT = np.zeros(shp, dtype=bool)
        fV = np.zeros(shp, dtype=bool)
        kT = _disk((g["w"] / 2 + c + wmax / 2 - 0.5 * st) / st)
        kV = _disk((g["w"] / 2 + c + vd / 2 - 0.5 * st) / st)
        kvT = _disk((vd / 2 + c + wmax / 2 - 0.5 * st) / st)
        kvV = _disk((vd + c - 0.5 * st) / st)
        for l in (0, 1):
            fT[l] = ndimage.binary_dilation(pc[l], kT) | ndimage.binary_dilation(vc, kvT)
            fV[l] = ndimage.binary_dilation(pc[l], kV) | ndimage.binary_dilation(vc, kvV)
        return fT, fV, pc, vc

    state = dict(it=0)

    def route(n):
        g = G[n]
        exT = (pres * occT + hist).astype(np.float64)
        exV = (pres * occV.sum(axis=0) + hist.sum(axis=0)).astype(np.float64)
        tree = set(g["cells"][0])
        left = list(range(1, len(g["cells"])))
        full = []
        while left:
            dm = np.zeros(shp, dtype=bool)
            for k in left:
                for c in g["cells"][k]:
                    dm[c] = True
            p, d = _bfs01(g["free"], g["vm"], list(tree), dm, old=g["old"], pref=(g["pref"] if state["it"] < int(T.get("pref_iters", 3)) else None), extra=exT, vextra=exV)
            if p is None:
                return None
            k = next(k for k in left if p[-1] in g["cells"][k])
            left.remove(k)
            tree |= set(p)
            full.append(p)
        return full

    best = None
    for it in range(iters):
        state["it"] = it
        conf = 0
        for n in G:
            if n in fp:
                occT[:] -= fp[n][0]
                occV[:] -= fp[n][1]
            ps = route(n)
            if ps is None:
                fp.pop(n, None)
                paths[n] = None
                continue
            paths[n] = ps
            allc = [c for p in ps for c in p]
            fT = np.zeros(shp, dtype=bool); fV = np.zeros(shp, dtype=bool)
            for p in ps:
                a, b, _, _ = footprint(n, p)
                fT |= a; fV |= b
            fp[n] = (fT.astype(np.int16), fV.astype(np.int16))
            occT[:] += fp[n][0]
            occV[:] += fp[n][1]
        # conflicts: a net's path cells inside another net's footprint
        bad = np.zeros(shp, dtype=bool)
        conf = 0
        for n, ps in paths.items():
            if ps is None or n not in fp:
                continue
            other = occT - fp[n][0]
            otherV = occV - fp[n][1]
            for p in ps:
                for i, (l, y, x) in enumerate(p):
                    isv = i + 1 < len(p) and p[i + 1][0] != l
                    if other[l, y, x] > 0 or (isv and (otherV[0, y, x] > 0 or otherV[1, y, x] > 0)):
                        bad[l, y, x] = True
                        conf += 1
        unrouted = [n for n in G if paths.get(n) is None]
        if log:
            log("  negotiate iter %d: conflict cells %d, unroutable %s" % (it, conf, ",".join(unrouted) or "-"))
        key = (len(unrouted), conf)
        if best is None or key < best[0]:
            best = (key, {n: (list(p) if p else None) for n, p in paths.items()}, it)
        if conf == 0 and not unrouted:
            break
        hist += bad.astype(np.float32) * float(T.get("hist_fac", 2.0))
        pres = min(pres * float(T.get("pres_fac", 1.4)), 30.0)
    (nun, conf), bpaths, bit = best
    cur = copy.deepcopy(scratch)
    per = {}
    for n, ps in bpaths.items():
        if not ps:
            continue
        g = G[n]
        nv = 0
        vs = []
        for p in ps:
            s2, v2 = _path_copper(n, g["w"], p, g["x0"], g["y0"], st, R.VIA_D, R.VIA_DRILL)
            cur["segments"] += s2
            cur["vias"] += v2
            nv += len(v2)
            vs += [(v["x"], v["y"]) for v in v2]
        per[n] = (nv, vs)
        lines.append("  negotiate %s: %d layer change(s)%s" % (n, nv, (" at " + " ".join("(%.2f,%.2f)" % v for v in vs)) if vs else ""))
    for n, ps in bpaths.items():
        if not ps:
            lines.append("  negotiate %s: UNROUTABLE (no two-layer path even ignoring the other group nets)" % n)
    lines.append("  negotiation: best iteration %d: %d conflict cells, %d unroutable" % (bit, conf, nun))
    return dict(lines=lines, ok=(conf == 0 and nun == 0 and not failed), conflicts=conf, per=per, route=cur, paths=bpaths,
                failed=failed + [n for n, p in bpaths.items() if not p])


def realise_grid(R, base, res, order=None, log=None, shrink=0.02, budget_s=None):
    """exact realisation of a negotiated coarse solution: on `base` (group ripped), every net is re-joined by the
    exact engine in turn while the grid paths of the nets not yet realised stand as hard reservations (their track /
    via clearance footprint, shrunk by `shrink` for the grid's slack), so no net steals another's planned room.
    -> (candidate route, {net: ok})"""
    import exactroute as X
    import time as _t
    t0 = _t.time()
    cand = copy.deepcopy(base)
    LI = {L: i for i, L in enumerate(R.g.layers)}
    grid = res["route"]
    gs = {}
    for s in grid["segments"]:
        gs.setdefault(s["net"], []).append(s)
    gv = {}
    for v in grid["vias"]:
        gv.setdefault(v["net"], []).append(v)
    nets = [n for n in (order or list(res["paths"])) if res["paths"].get(n)]
    # only the grid copper the negotiation added (base copper of these nets outside the region stays real)
    base_ids = {(s["net"], tuple(s["a"]), tuple(s["b"]), s["layer"]) for s in base["segments"]}
    out = {}
    for k, n in enumerate(nets):
        if budget_s and _t.time() - t0 > budget_s:
            break
        w = CO.net_width(R, cand, n)
        c = max(0.2, R.clr(n))
        hard = []
        for m in nets[k + 1:]:
            wm = CO.net_width(R, cand, m)
            cm = max(c, R.clr(m))
            for s in gs.get(m, []):
                if (s["net"], tuple(s["a"]), tuple(s["b"]), s["layer"]) in base_ids:
                    continue
                hard.append((CO._geom(s), wm / 2 + cm + w / 2 - shrink, [LI[s["layer"]]]))
            for v in gv.get(m, []):
                if any(abs(v["x"] - b["x"]) < 1e-6 and abs(v["y"] - b["y"]) < 1e-6 for b in base["vias"] if b["net"] == m):
                    continue
                hard.append((shapely.Point(v["x"], v["y"]), R.VIA_D / 2 + cm + w / 2 - shrink, [LI["F.Cu"], LI["B.Cu"]]))
        ok = X.connect(R, cand, n, w, None, X.Work(), lambda s: None, hard=hard)
        if not ok:          # second chance without the reservations
            ok = X.connect(R, cand, n, w, None, X.Work(), lambda s: None)
            ok = "ok (no reservations)" if ok else False
        out[n] = ok
        if log:
            log("  realise %s: %s (%.0fs)" % (n, ok, _t.time() - t0))
    return cand, out


def best_paths(R, orig, scratch, T, laid, box):
    """net_paths over a few net orders (given, reversed, each failing net first) -> (best result, its order)"""
    ast = float(T.get("acct_step", 0.05))
    grp = [n for n in (T.get("order") or T.get("group", [])) if n not in laid]
    tried, best = [], None
    queue = [grp, grp[::-1]]
    while queue and len(tried) < int(T.get("max_orders", 6)):
        od = queue.pop(0)
        if od in tried:
            continue
        tried.append(od)
        res = net_paths(R, orig, scratch, T, laid, box, ast, order=od)
        k = (len(res["failed"]), res["vias"])
        if best is None or k < best[0]:
            best = (k, res, od)
        if not res["failed"]:
            break
        for f in res["failed"]:
            queue.append([f] + [m for m in od if m != f])
    return best[1], best[2]


def rip_group(R, route, T):
    """the group's copper inside the region cut out (corridor.rip: tracks split at the region border), then edits"""
    cur = copy.deepcopy(route)
    env = sbox(*T["region"])
    nc = nv = 0
    if T.get("group"):
        cur, nc, nv = CO.rip(R, cur, set(T["group"]), env, None)
    if T.get("edits"):
        cur = CO.apply_edits(cur, T["edits"])
    return cur, nc, nv


def search_box(T):
    g = float(T.get("search_grow", 1.0))
    if T.get("search_box"):
        return tuple(T["search_box"])
    x0, y0, x1, y1 = T["region"]
    return (x0 - g, y0 - g, x1 + g, y1 + g)


CORR_KEYS = ("start", "end", "order", "cross_at", "via_start", "via_end", "viarow", "lane_start", "lane_end",
             "lane_start_at", "lane_end_at", "fan_budget", "margin", "grow", "clear", "viarow_budget", "via_d",
             "via_drill")


def corridor_spec(b, spine):
    st = dict(kind="corridor", nets=list(b["nets"]), layer=b["layer"], spine=[list(p) for p in spine], fit=True,
              rip=b.get("rip", "none"))
    for k in CORR_KEYS:
        if k in b:
            st[k] = b[k]
    st.setdefault("order", "auto")
    return st


def _via_end(b):
    """the bundle's far end is a layer change (explicit via_end; default: an open section end 'none')"""
    return bool(b["via_end"]) if "via_end" in b else b.get("end") == "none"


def score_topology(R, base, topo, T, log=print, orig=None):
    """search + exact dry run of every bundle in order on the coupled scratch board, then (I127, when orig = the
    copper before the rip is given) displaced-net accounting -> (score, feasible, plans, rep)"""
    scratch = copy.deepcopy(base)
    box = search_box(T)
    step = float(T.get("step", 0.05))
    rep, plans = [], []
    length, nvia, mins = 0.0, 0, 9.99
    feasible = True
    prev_end = {}
    lanes, tot_slack = [], 0.0
    for b in topo:
        pts = [tuple(b["from"])] + [tuple(p) for p in b.get("waypoints", [])] + [tuple(b["to"])]
        key = (tuple(b["nets"]), _r(b["from"]))
        if key in prev_end:          # chained bundle: start exactly where the previous section's spine ended
            pts[0] = prev_end[key]
        spine, info = search(R, scratch, b["nets"], b["layer"], pts, box, step,
                             via_ends=(bool(b.get("via_start")) and key not in prev_end, _via_end(b)), wall_c=float(b.get("wall", WALL_C)))
        if spine is not None:
            prev_end[(tuple(b["nets"]), _r(b["to"]))] = tuple(spine[-1])
        if spine is None:
            rep.append("  %s %s on %s alt %d: %s" % (b["name"], ",".join(b["nets"]), b["layer"], b["alt"], info["fail"]))
            return 1e9, False, plans, rep
        spec = corridor_spec(b, spine)
        P = CO.lanes_of(R, scratch, spec)
        if b.get("fit", True):          # fit: false keeps the lane on the searched spine (hug a wall)
            CO.fit(R, scratch, P)
        srep, rows = CO.slack_report(R, scratch, P)
        ms = min(min(r["plus"][0], r["minus"][0]) for r in rows)
        worst = min(rows, key=lambda r: min(r["plus"][0], r["minus"][0]))
        wl = worst["plus"] if worst["plus"][0] <= worst["minus"][0] else worst["minus"]
        L = sum(CO._d(spine[i], spine[i + 1]) for i in range(len(spine) - 1))
        length += L * len(b["nets"])
        nvia += len(b["nets"]) * (int(bool(b.get("via_start"))) + int(bool(b.get("via_end"))))
        mins = min(mins, ms)
        ok = ms >= -1e-4
        feasible &= ok
        rep.append("  %s %s on %s alt %d: spine %s, %.2f mm, min slack %.3f (%s at %s)%s" % (
            b["name"], ",".join(P.nets), b["layer"], b["alt"], " ".join("%g,%g" % p for p in spine), L, ms, wl[1], wl[2],
            "" if ok else "  OVER CAPACITY"))
        spec["spine"] = [list(p) for p in spine]
        spec["shift"] = list(P.shifts)
        spec.pop("fit", None)
        plans.append((b, spec))
        ls = _lane_segments(P)
        scratch["segments"] += ls
        lanes += [(s["net"], s["layer"], CO._geom(s), s["w"], b["name"]) for s in ls]
        tot_slack += ms
        for k, n in enumerate(P.nets):          # the bundle's own layer-change vias occupy via sites too
            for end, flag in ((0, b.get("via_start") and key not in prev_end), (-1, _via_end(b))):
                if flag:
                    p = P.lanes[k][end]
                    scratch["vias"].append(dict(net=n, x=round(p[0], 4), y=round(p[1], 4), d=R.VIA_D, drill=R.VIA_DRILL))
    if orig is not None and T.get("account", True):
        laid = {n for b in topo for n in b["nets"]}
        acc = account(R, orig, scratch, T, lanes, laid, box, step)
        rep += acc["lines"]
        if acc["deficit"] > 0:
            feasible = False
        deficit = acc["deficit"]
        if T.get("negotiate"):
            res = negotiate(R, orig, scratch, T, laid, box, float(T.get("acct_step", 0.05)), log=log)
            rep.append("  negotiated joint re-join of the displaced nets:")
            rep += res["lines"]
            if not res["ok"]:
                feasible = False
                deficit += len(res["failed"]) + (1 if res["conflicts"] else 0)
            T["_last_negotiation"] = res
        elif T.get("paths", True):
            res, od = best_paths(R, orig, scratch, T, laid, box)
            rep.append("  joint re-join of the displaced nets (order %s):" % ",".join(od))
            rep += res["lines"]
            if res["failed"]:
                feasible = False
                deficit += len(res["failed"])
    else:
        deficit = 0
    score = length + 2.0 * nvia - 10.0 * min(mins, 0.5)
    if T.get("rank") == "slack":
        score = -tot_slack
    return (score if feasible else 1e6 + 100.0 * deficit - tot_slack), feasible, plans, rep


class via_size:
    """context: the topology's via size (T["via_d"] / T["via_drill"]; I127: the board's own smaller via 0.6 / 0.3,
    which the human board uses and the board rules allow) for planning and realisation; restored afterwards"""
    def __init__(self, R, T):
        self.R, self.T = R, T

    def __enter__(self):
        global VV
        self.old = (self.R.VIA_D, self.R.VIA_DRILL, VV)
        if self.T.get("via_d"):
            self.R.VIA_D = float(self.T["via_d"])
            self.R.VIA_DRILL = float(self.T.get("via_drill", self.R.VIA_DRILL))
        VV = self.R.VIA_D + 0.2
        return self

    def __exit__(self, *a):
        global VV
        self.R.VIA_D, self.R.VIA_DRILL, VV = self.old


def plan(R, route, T, log=print):
    with via_size(R, T):
        return _plan(R, route, T, log)


def _plan(R, route, T, log=print):
    base, nc, nv = rip_group(R, route, T)
    log("rip group %d nets in %s: %d segments cut, %d vias" % (len(T.get("group", [])), T["region"], nc, nv))
    res = []
    topos = enumerate_topologies(T)
    log("%d topologies" % len(topos))
    for i, topo in enumerate(topos):
        sc, ok, plans, rep = score_topology(R, base, topo, T, log, orig=route)
        tag = " | ".join("%s:%s/%d" % (b["name"], b["layer"][0], b["alt"]) for b in topo)
        log("topology %d [%s]: %s score %.2f" % (i, tag, "FEASIBLE" if ok else "infeasible", sc))
        for ln in rep:
            log(ln)
        res.append((sc, ok, topo, plans, rep, i))
    res.sort(key=lambda t: t[0])
    return res, base


def realise(S, plans, T, base=None, log=print):
    """lay a scored topology on S.cur (with the topology's via size) -> (candidate, report lines)"""
    with via_size(S.R, T):
        return _realise(S, plans, T, base, log)


def _realise(S, plans, T, base=None, log=print):
    """lay a scored topology on S.cur -> (candidate, report lines)"""
    import exactroute as X
    R = S.R
    if base is None:
        base, _, _ = rip_group(R, S.cur, T)
    steps = [spec for _, spec in plans]
    for st in steps:
        st["dry"] = False
    cand, rep, Ps = CO.run_plan(R, base, steps, log=lambda s: None)
    # the group nets that were ripped but not laid by a bundle are re-joined by run_plan only when touched
    laid = {n for b, _ in plans for n in b["nets"]}
    for n in T.get("group", []):
        if n in laid:
            continue
        isl = [I for I in X.islands(R, n, [s for s in cand["segments"] if s["net"] == n],
                                    [v for v in cand["vias"] if v["net"] == n]) if I.pads]
        if len(isl) > 1:
            ok = X.connect(R, cand, n, CO.net_width(R, cand, n), None, X.Work(), lambda s: None)
            rep.append("re-join %s: %s" % (n, "ok" if ok else "FAILED"))
    if T.get("boxes"):
        import clusterplan as CP
        keep = sorted(laid)
        old = S.cur
        try:
            for bx in T["boxes"]:
                S.cur = cand
                S._judge_cache = None
                c2, lines, info = CP.plan(S, tuple(bx), rounds=int(T.get("cplan_rounds", 4)),
                                          budget=float(T.get("cplan_budget", 300)), keep=keep, log=lambda s: None)
                j0, j1 = S.judge(cand), S.judge(c2)
                sc0 = len(j0["viol"]) + sum(j0["opens"].values())
                sc1 = len(j1["viol"]) + sum(j1["opens"].values())
                rep.append("cplan %s (keep %s): exact %d -> %d%s" % (bx, ",".join(keep), sc0, sc1,
                                                                   " taken" if sc1 < sc0 else ""))
                if sc1 < sc0:
                    cand = c2
        finally:
            S.cur = old
            S._judge_cache = None
    return cand, rep


def gate(S, cand, kicad=True):
    """I120 gate3 rule: exact violations / opens / multi-width nets never grow; KiCad errors never grow and KiCad items
    strictly drop -> (ok, why, (j1, k1))"""
    j0, j1 = S.judge(S.cur), S.judge(cand)
    v0, v1 = len(j0["viol"]), len(j1["viol"])
    u0, u1 = sum(j0["opens"].values()), sum(j1["opens"].values())
    m0, m1 = len(j0["neck"]), len(j1["neck"])
    why = "exact viol %d -> %d, opens %d -> %d, multi-width %d -> %d" % (v0, v1, u0, u1, m0, m1)
    if v1 > v0 or u1 > u0 or m1 > m0:
        return False, why, (j1, None)
    if not kicad:
        return True, why, (j1, None)
    k0, k1 = S.kicad_eval(S.cur), S.kicad_eval(cand)
    why += "; KiCad %d+%d -> %d+%d" % (k0[0], k0[1], k1[0], k1[1])
    ok = k1[0] <= k0[0] and k1[0] + k1[1] < k0[0] + k0[1]
    return ok, why, (j1, k1)


def probe(R, route, nets, layer, pts, box, step=0.05, rip=None, region=None):
    """one spine search + exact dry run (diagnostic)"""
    r = route
    if rip and region:
        r, _, _ = CO.rip(R, copy.deepcopy(route), set(rip), sbox(*region), None)
    spine, info = search(R, r, nets, layer, pts, box, step)
    if spine is None:
        return ["no spine: %s" % info.get("fail")]
    spec = dict(nets=list(nets), layer=layer, spine=spine, order="given")
    P = CO.lanes_of(R, r, spec)
    CO.fit(R, r, P)
    srep, rows = CO.slack_report(R, r, P)
    return ["spine %s (free %.3f, half %.3f)" % (" ".join("%g,%g" % p for p in spine), info["free_frac"], info["half"])] + srep


def probe_png(R, route, nets, layer, box, fn, step=0.05, spine=None, pts=None, rip=None, region=None):
    """free map of the bundle on layer (white = the bundle centre may run) with the layer's copper labelled"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = route
    if rip and region:
        r, _, _ = CO.rip(R, copy.deepcopy(route), set(rip), sbox(*region), None)
    half, w = bundle_half(R, r, nets)
    free, x0, y0, st = free_map(R, r, nets, layer, box, step, half)
    fig, ax = plt.subplots(figsize=(12, 12 * (box[3] - box[1]) / (box[2] - box[0])))
    ax.imshow(free, origin="lower", extent=(x0 - st / 2, x0 + st * (free.shape[1] - 0.5), y0 - st / 2,
                                            y0 + st * (free.shape[0] - 0.5)), cmap="gray", vmin=0, vmax=1, alpha=0.5)
    lab = set()
    for s in r["segments"]:
        if s["layer"] != layer:
            continue
        a, b = s["a"], s["b"]
        if not (box[0] - 1 < (a[0] + b[0]) / 2 < box[2] + 1 and box[1] - 1 < (a[1] + b[1]) / 2 < box[3] + 1):
            continue
        ax.plot([a[0], b[0]], [a[1], b[1]], "-", lw=1.5, color="C%d" % (hash(s["net"]) % 10))
        k = (s["net"], round(a[0]), round(a[1]))
        if k not in lab:
            lab.add(k)
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, s["net"][-8:], fontsize=6)
    for v in r["vias"]:
        if box[0] - 1 < v["x"] < box[2] + 1 and box[1] - 1 < v["y"] < box[3] + 1:
            ax.add_patch(matplotlib.patches.Circle((v["x"], v["y"]), v["d"] / 2, fill=False, color="k", lw=0.8))
            ax.text(v["x"], v["y"], v["net"][-6:], fontsize=5, color="r")
    if spine:
        ax.plot([p[0] for p in spine], [p[1] for p in spine], "r-", lw=2)
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "bx", ms=8)
    ax.set_xlim(box[0], box[2]); ax.set_ylim(box[3], box[1])
    ax.set_xticks(np.arange(math.floor(box[0]), box[2] + 0.01, 0.5)); ax.set_yticks(np.arange(math.floor(box[1]), box[3] + 0.01, 0.5))
    ax.tick_params(labelsize=6); ax.grid(lw=0.3)
    ax.set_title("%s on %s (half %.3f)" % (",".join(nets), layer, half))
    fig.savefig(fn, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return fn
