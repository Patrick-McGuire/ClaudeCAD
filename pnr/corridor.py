"""corridor.py - I116: bundle corridors (parallel full-width lanes at the exact minimum pitch along a spine).

The last hard boards (test board A I115, I114, test board AB I112) were finished by hand-planned corridors: a bundle of nets laid
as parallel lanes at exactly width + clearance pitch, bent on 45-degree lines, squeezed through gaps sized for
exactly N tracks, with a forced crossing resolved by a layer change.  This module turns that into a tool.

A corridor = an ordered list of nets, a polyline *spine* (octilinear) on one copper layer, and per end an anchor spec.
  * widths: each net keeps its one current width (never narrowed, never necked; a net without copper takes its rule
    width); the pitch of adjacent lanes a, b is w_a/2 + w_b/2 + max(clr_a, clr_b) + margin;
  * lanes: exact parallel offsets of the spine (the offset of each spine segment's line, consecutive lines
    intersected: mitred joins, so adjacent lanes stay exactly one pitch apart through every 45 / 90 degree bend);
    per spine segment an optional lateral shift of the whole bundle (`fit` balances the slack on both sides);
  * capacity: for every spine segment the exact slack of the outer lanes against everything that is not a corridor
    net (pads with their class / local clearance and arc error, other copper, vias, NPTH holes, board edge, keep-outs)
    -> "seg k holds N tracks, slack L + R = s mm (binding: ...)", and how many more lanes would fit there;
  * order: `auto` picks the lane permutation with the fewest end crossings (inversions against the anchor order at
    both ends; ties: the crossings go to the `cross_at` end); the nets that must cross at an end (all but a longest
    common subsequence) are flagged as hop nets;
  * rip: the corridor nets' copper inside the corridor envelope is cut out exactly (segments are split at the
    envelope boundary, the outside parts stay as targets; vias inside go);
  * fans: each lane end is joined to its anchor (a pad: pad-axis stubs + octilinear two-leg paths with a few
    straight extensions; existing own copper: the nearest point on it); if that fails (or the net is a hop net / the
    anchor is on another layer) by one via at the cheapest exactly-legal site (viasites slack, pnr/viashift.snap_site)
    or a via pair (lane -> via -> other layer -> via -> anchor); last fallback the exact engine (exactroute.connect);
  * every candidate is checked exactly (geomcheck on the changed box, violations of that net); the result is pruned
    (dangling remnants of the old copper) and re-joined by the exact engine if a net is still split.

A *plan* runs several steps on one copper (one judge at the end): corridor specs, `rip` (net copper in a box), `join`
(exact engine), `edits` (gate2-style --seg/--via/--rmseg/--rmvia/--rmbox lines).  Lanes whose anchor is `none` are
left open for a later corridor of the plan to fan into (chaining sections of different lane counts / layers).

API
  lanes_of(R, route, spec) -> Plan          widths, pitches, offsets, lane polylines (no copper change)
  slack_report(R, route, plan) -> lines     per spine segment capacity / slack
  apply(R, route, spec, log) -> (route, report lines)
  run_plan(R, route, steps, log, dry=False) -> (route, report lines)
Toolbox command (pnr/toolbox/session.py): corridor (see its help line).
"""
import copy, itertools, math

import shapely
import shapely.ops
from shapely.geometry import LineString, Point

import exactroute as X
import geomcheck
import viashift as VS

TOL = 1e-6
MARGIN = 0.001          # added to every pitch (coordinates are rounded to 1e-4 on export)


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _r(p):
    return [round(p[0], 4), round(p[1], 4)]


def _unit(a, b):
    L = _d(a, b)
    return ((b[0] - a[0]) / L, (b[1] - a[1]) / L)


def _geom(s):
    return LineString([s["a"], s["b"]]) if _d(s["a"], s["b"]) > TOL else Point(s["a"])


def parse_pts(s):
    """'x,y x,y ..' or 'x,y;x,y;..' -> [(x, y)]"""
    out = []
    for tok in s.replace(";", " ").split():
        x, y = tok.split(",")
        out.append((float(x), float(y)))
    return out


def clean_spine(pts):
    """drop repeated and collinear interior points"""
    q = [tuple(pts[0])]
    for p in pts[1:]:
        if _d(p, q[-1]) > 1e-6:
            q.append(tuple(p))
    k = 1
    while k < len(q) - 1:
        a, b, c = q[k - 1], q[k], q[k + 1]
        if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) < 1e-9 and \
                (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) > 0:
            del q[k]
        else:
            k += 1
    return q


def is_octilinear(a, b, tol=1e-4):
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    return dx < tol or dy < tol or abs(dx - dy) < tol


# ------------------------------------------------------------------------------------------------ widths / pitch
def net_width(R, route, net):
    """the net's one width (raises on a necked net: the corridor never adds a second width)"""
    ws = sorted({round(s["w"], 6) for s in route["segments"] if s["net"] == net})
    if len(ws) > 1:
        raise ValueError("%s has %d track widths %s (necked): fix that first" % (net, len(ws), ws))
    if ws:
        return ws[0]
    return X.net_width(R, route, net)


def pitch(R, a, wa, b, wb, margin=MARGIN):
    return wa / 2 + wb / 2 + max(R.clr(a), R.clr(b)) + margin


# ------------------------------------------------------------------------------------------------ geometry
def offset_polyline(spine, off, shifts=None):
    """exact parallel offset (mitred) of an octilinear spine by `off` (+ per-segment shift) along the left normal
    n = (-dy, dx) of each segment.  Consecutive offset lines are intersected."""
    m = len(spine) - 1
    sh = shifts or [0.0] * m
    D = [_unit(spine[i], spine[i + 1]) for i in range(m)]
    N = [(-d[1], d[0]) for d in D]
    base = [(spine[i][0] + N[i][0] * (off + sh[i]), spine[i][1] + N[i][1] * (off + sh[i])) for i in range(m)]
    pts = [base[0]]
    for j in range(1, m):
        p, d = base[j - 1], D[j - 1]
        q, e = base[j], D[j]
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-12:
            pts.append((spine[j][0] + N[j][0] * (off + sh[j]), spine[j][1] + N[j][1] * (off + sh[j])))
            continue
        t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
        pts.append((p[0] + d[0] * t, p[1] + d[1] * t))
    pts.append((spine[m][0] + N[m - 1][0] * (off + sh[m - 1]), spine[m][1] + N[m - 1][1] * (off + sh[m - 1])))
    return pts


class Plan:
    pass


def _anchor_pads(R, nets, spec):
    """anchor spec of one end -> ({net: pad}, {net: 'pad' | 'copper' | 'none'}).
    'copper' (the net's nearest own copper / pad) | 'none' (left open for a later corridor) | 'pads:REF[,REF..]' (the
    net's pad on those parts, else copper) | 'pad:T,T,..' one token per net in net order: REF-NUM, copper or none"""
    out, mode = {}, {}
    spec = spec or "copper"
    if spec in ("copper", "none"):
        return out, {n: spec for n in nets}
    kind, rest = spec.split(":", 1)
    if kind == "pads":
        refs = set(rest.split(","))
        for n in nets:
            ps = [p for p in R.g.pads if p.get("ref") in refs and p["net"] == n and p["kind"] != "npth" and p["layers"]]
            if ps:
                out[n] = ps[0]
            mode[n] = "pad" if ps else "copper"
    elif kind == "pad":
        toks = rest.split(",")
        if len(toks) != len(nets):
            raise ValueError("pad: needs one token per net (%d), got %d" % (len(nets), len(toks)))
        for n, rn in zip(nets, toks):
            if rn in ("copper", "none", "-", ""):
                mode[n] = "none" if rn in ("none", "-", "") else "copper"
                continue
            ref, num = rn.rsplit("-", 1)
            ps = [p for p in R.g.pads if p.get("ref") == ref and str(p.get("num")) == num]
            if not ps:
                raise ValueError("no pad %s" % rn)
            out[n] = ps[0]
            mode[n] = "pad"
    else:
        raise ValueError("bad anchor spec %r" % spec)
    return out, mode


def _own_targets(R, route, net, e, exclude=()):
    """nearest points of the net's own copper / pads to e: [(dist, point, layers set, pad or None, id(item))]"""
    g = R.g
    P_ = Point(e)
    out = []
    ex = {id(x) for x in exclude}
    for s in route["segments"]:
        if s["net"] != net or id(s) in ex:
            continue
        G = _geom(s)
        q = G.interpolate(G.project(P_)) if isinstance(G, LineString) else G
        out.append((P_.distance(q), (q.x, q.y), {s["layer"]}, None, id(s)))
    for v in route["vias"]:
        if v["net"] == net and id(v) not in ex:
            out.append((_d(e, (v["x"], v["y"])), (v["x"], v["y"]), set(g.layers), None, id(v)))
    for p in X.net_pads(R, net):
        out.append((_d(e, (p["X"], p["Y"])), (p["X"], p["Y"]), {g.layers[l] for l in p["layers"]}, p, id(p)))
    out.sort(key=lambda t: t[0])
    return out


def lanes_of(R, route, spec):
    """widths, pitches, order, offsets and lane polylines of a corridor spec (no copper change)."""
    P = Plan()
    P.spec = spec
    P.layer = spec["layer"]
    P.clear = list(spec.get("clear", []))
    P.spine = clean_spine(spec["spine"])
    if len(P.spine) < 2:
        raise ValueError("spine needs 2 points")
    P.skew = [i for i in range(len(P.spine) - 1) if not is_octilinear(P.spine[i], P.spine[i + 1])]
    nets = list(spec["nets"])
    P.w = {n: net_width(R, route, n) for n in nets}
    margin = float(spec.get("margin", MARGIN))
    P.margin = margin
    P.anc, P.mode = {}, {}
    for end in ("start", "end"):
        P.anc[end], P.mode[end] = _anchor_pads(R, nets, spec.get(end, "copper"))
    # anchor offset coordinate at each end (along that end segment's left normal)
    m = len(P.spine) - 1
    d0, d1 = _unit(P.spine[0], P.spine[1]), _unit(P.spine[m - 1], P.spine[m])
    n0, n1 = (-d0[1], d0[0]), (-d1[1], d1[0])
    apos = {}
    # anchors are ordered by their angle seen from the spine end (outward = 0, the lanes' left = +90 degrees): a pad
    # beside the end and one ahead of it both order like the lanes that reach them without crossing
    for end, (pt, nn, uu) in (("start", (P.spine[0], n0, (-d0[0], -d0[1]))), ("end", (P.spine[m], n1, d1))):
        a = {}
        for n in nets:
            if n in P.anc[end]:
                q = (P.anc[end][n]["X"], P.anc[end][n]["Y"])
            elif P.mode[end][n] == "copper":
                t = _own_targets(R, route, n, pt)
                q = t[0][1] if t else None
            else:
                q = None
            if q is not None:
                vx, vy = q[0] - pt[0], q[1] - pt[1]
                a[n] = math.atan2(vx * nn[0] + vy * nn[1], vx * uu[0] + vy * uu[1])
        apos[end] = a
    P.apos = apos
    # lane order: lane 0 is the +n-most (left of the spine direction)
    order = spec.get("order", "given")
    cross_at = spec.get("cross_at", "end")

    def inv(perm, end):
        a = apos[end]
        ks = [n for n in perm if n in a]
        return sum(1 for i in range(len(ks)) for j in range(i + 1, len(ks)) if a[ks[i]] < a[ks[j]])
    if order == "auto" and len(nets) <= 8:
        best = None
        for perm in itertools.permutations(nets):
            ci, ce = inv(perm, "start"), inv(perm, "end")
            key = (ci + ce, ci if cross_at == "end" else ce, [nets.index(n) for n in perm])
            if best is None or key < best[0]:
                best = (key, list(perm))
        nets = best[1]
    elif order not in ("given", "auto"):
        nets = order.split(",")
    P.nets = nets
    P.cross = {e: inv(nets, e) for e in ("start", "end")}
    # hop nets per end: all but a longest common subsequence of lane order and anchor order
    P.hop = {}
    for e in ("start", "end"):
        a = apos[e]
        ks = [n for n in nets if n in a]
        tgt = sorted(ks, key=lambda n: -a[n])
        L = [[0] * (len(ks) + 1) for _ in range(len(ks) + 1)]
        for i in range(len(ks) - 1, -1, -1):
            for j in range(len(ks) - 1, -1, -1):
                L[i][j] = L[i + 1][j + 1] + 1 if ks[i] == tgt[j] else max(L[i + 1][j], L[i][j + 1])
        keep, i, j = set(), 0, 0
        while i < len(ks) and j < len(ks):
            if ks[i] == tgt[j]:
                keep.add(ks[i]); i += 1; j += 1
            elif L[i + 1][j] >= L[i][j + 1]:
                i += 1
            else:
                j += 1
        # hop the nets with the fewest pads-side room: simply those outside the LCS
        P.hop[e] = [n for n in ks if n not in keep]
    P.pitch = [pitch(R, nets[k], P.w[nets[k]], nets[k + 1], P.w[nets[k + 1]], margin) for k in range(len(nets) - 1)]
    cum = [0.0]
    for p in P.pitch:
        cum.append(cum[-1] + p)
    tot = cum[-1]
    P.off = [tot / 2 - c for c in cum]
    sh = spec.get("shift", 0.0)
    P.shifts = list(sh) if isinstance(sh, (list, tuple)) else [float(sh)] * m
    if len(P.shifts) < m:
        P.shifts += [P.shifts[-1]] * (m - len(P.shifts))
    _build(P)
    return P


def trim(pts, s0=0.0, s1=0.0):
    """the polyline without its first s0 and last s1 mm"""
    def cut(p, s):
        if s <= 0:
            return list(p)
        acc = 0.0
        for k in range(len(p) - 1):
            L = _d(p[k], p[k + 1])
            if acc + L > s + 1e-9:
                f = (s - acc) / L
                return [(p[k][0] + (p[k + 1][0] - p[k][0]) * f, p[k][1] + (p[k + 1][1] - p[k][1]) * f)] + list(p[k + 1:])
            acc += L
        raise ValueError("trim longer than the lane")
    q = cut(pts, s0)
    return cut(q[::-1], s1)[::-1]


def cut_at(pts, ax, v, start):
    """cut a polyline where it crosses the line x = v (ax 'x') or y = v: start=True drops what is before the first
    crossing, else what is after the last one"""
    i = 0 if ax == "x" else 1
    hits = []
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]
        if (a[i] - v) * (b[i] - v) <= 0 and abs(b[i] - a[i]) > 1e-12:
            f = (v - a[i]) / (b[i] - a[i])
            hits.append((k, (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)))
    if not hits:
        raise ValueError("lane does not cross %s = %g" % (ax, v))
    if start:
        k, q = hits[0]
        return [q] + list(pts[k + 1:])
    k, q = hits[-1]
    return list(pts[:k + 1]) + [q]


def _build(P):
    """lane k = the exact offset of the spine; spec lane_start / lane_end {net: mm} let a net join / leave the bundle
    that far along (a lane that only runs part of the corridor)"""
    ls, le = P.spec.get("lane_start", {}), P.spec.get("lane_end", {})
    P.full = [offset_polyline(P.spine, o, P.shifts) for o in P.off]
    P.lanes = [trim(f, float(ls.get(n, 0.0)), float(le.get(n, 0.0))) for n, f in zip(P.nets, P.full)]
    for key, first in (("lane_start_at", True), ("lane_end_at", False)):
        for n, (ax, v) in (P.spec.get(key) or {}).items():
            k = P.nets.index(n)
            P.lanes[k] = cut_at(P.lanes[k], ax, float(v), first)


# ------------------------------------------------------------------------------------------------ capacity / slack
def obstacles(R, route, skip_nets, layer, skip_copper=()):
    """[(geom, r, lim(net) -> clearance, label, net)] for copper on `layer` that is not a corridor net (skip_copper:
    nets whose tracks / vias are cleared, their pads stay)"""
    skip_cu = set(skip_nets) | set(skip_copper)
    g = R.g
    out = []
    tr = bool(getattr(R, "TRUE", False))
    for p in g.pads:
        if p["kind"] == "npth" or not p["layers"] or layer not in {g.layers[l] for l in p["layers"]}:
            continue
        if p["net"] in skip_nets:
            continue
        ae = geomcheck._ae(p)
        G, r = (p["core"], p["core_r"]) if "core" in p else (p["poly"], 0.0)

        def lim(n, p=p, ae=ae):
            if tr and p.get("ovr") is not None:
                return max(p["ovr"], p.get("mask_exp") or 0.0) + ae
            return max(R.clr(p["net"]), R.clr(n), p.get("cfl") or 0.0, p.get("mask_exp") or 0.0) + ae
        out.append((G, r, lim, "pad %s-%s %s" % (p.get("ref"), p.get("num"), p["net"]), p["net"]))
    for s in route["segments"]:
        if s["layer"] == layer and s["net"] not in skip_cu:
            out.append((_geom(s), s["w"] / 2, (lambda n, m=s["net"]: max(R.clr(m), R.clr(n))),
                        "track %s" % s["net"], s["net"]))
    for v in route["vias"]:
        if v["net"] not in skip_cu:
            out.append((Point(v["x"], v["y"]), v["d"] / 2, (lambda n, m=v["net"]: max(R.clr(m), R.clr(n))),
                        "via %s" % v["net"], v["net"]))
    for h in g.holes:
        out.append((g.hole_geom(h), h[2], (lambda n: R.HOLE_CLR), "hole (%.3f,%.3f)" % (h[0], h[1]), None))
    out.append((g.outline.boundary, 0.0, (lambda n: X.edge_of(R, n)), "board edge", None))
    for z in g.bd["zones"]:
        if z.get("rule_area") and z.get("no_tracks") and layer in z["layers"]:
            from grid import mkpoly
            poly = mkpoly(z["outline"])
            if poly is not None:
                out.append((poly, 0.0, (lambda n: 0.0), "keep-out", None))
    return out


def seg_slack(R, P, obs, tree=None):
    """per spine segment: dict(side slack +/-, binding labels, intrusions)"""
    m = len(P.spine) - 1
    if tree is None:
        tree = shapely.STRtree([o[0] for o in obs])
    res = []
    for i in range(m):
        d = _unit(P.spine[i], P.spine[i + 1])
        n = (-d[1], d[0])
        pieces, ks = [], []
        for k in range(len(P.nets)):
            full = LineString([P.full[k][i], P.full[k][i + 1]])
            pc = LineString(P.lanes[k]).intersection(full.buffer(1e-5, cap_style="flat"))
            if pc.is_empty or pc.length < 1e-3:
                continue
            pieces.append(pc); ks.append(k)
        c0 = P.spine[i]
        best = {+1: (1e9, None, None), -1: (1e9, None, None)}
        intr = []
        if not pieces:
            res.append(dict(seg=i, a=P.spine[i], b=P.spine[i + 1], plus=best[+1], minus=best[-1], intr=intr, n=0))
            continue
        env = shapely.union_all(pieces).buffer(2.0)
        for j in tree.query(env):
            G, r, lim, lab, onet = obs[j]
            sls = []
            for k, pc in zip(ks, pieces):
                nk = P.nets[k]
                sls.append(pc.distance(G) - r - P.w[nk] / 2 - lim(nk))
            if min(sls) > 2.0:
                continue
            q = shapely.ops.nearest_points(pieces[len(pieces) // 2], G)[1] if not isinstance(G, Point) else G
            t = (q.x - c0[0]) * n[0] + (q.y - c0[1]) * n[1] - P.shifts[i]
            side = +1 if t >= 0 else -1
            outer = 0 if side > 0 else len(pieces) - 1
            sl = min(sls)
            if sl < -1e-4 and sls.index(sl) != outer and len(pieces) > 1 and sls[outer] > sl + 1e-4:
                intr.append((round(sl, 4), lab, (round(q.x, 3), round(q.y, 3))))
            if sl < best[side][0]:
                best[side] = (sl, lab, (round(q.x, 3), round(q.y, 3)))
        res.append(dict(seg=i, a=P.spine[i], b=P.spine[i + 1], plus=best[+1], minus=best[-1], intr=intr, n=len(pieces)))
    return res


def slack_report(R, route, P, obs=None):
    obs = obs if obs is not None else obstacles(R, route, set(P.nets), P.layer, P.clear)
    rows = seg_slack(R, P, obs)
    mean_p = (sum(P.pitch) / len(P.pitch)) if P.pitch else (P.w[P.nets[0]] + R.clr(P.nets[0]))
    out = []
    for r in rows:
        sp, sm = r["plus"][0], r["minus"][0]
        tot = min(sp, 9.99) + min(sm, 9.99)
        more = math.floor((tot + 1e-9) / mean_p) if tot >= 0 else -math.ceil(-tot / mean_p)
        out.append("  seg %d (%.3f,%.3f)-(%.3f,%.3f) %.2fmm: holds %d tracks%s, slack %.3f = left %.3f [%s %s] + right "
                   "%.3f [%s %s]%s%s" % (
                       r["seg"], r["a"][0], r["a"][1], r["b"][0], r["b"][1], _d(r["a"], r["b"]), r["n"],
                       (" (+%d more fit)" % more if more > 0 else " (%d too many)" % -more if more < 0 else ""),
                       tot, sp, r["plus"][1], r["plus"][2], sm, r["minus"][1], r["minus"][2],
                       "" if sp >= 0 and sm >= 0 else "  shift %+.3f balances" % ((sp - sm) / 2),
                       "" if not r["intr"] else "  INTRUDES: " + "; ".join("%s %s %.3f" % (b, c, a) for a, b, c in r["intr"][:3])))
    return out, rows


def fit(R, route, P, rounds=4):
    """shift each spine segment so the bundle's slack is balanced on both sides (lanes stay exact offsets)"""
    obs = obstacles(R, route, set(P.nets), P.layer, P.clear)
    tree = shapely.STRtree([o[0] for o in obs])
    for _ in range(rounds):
        rows = seg_slack(R, P, obs, tree)
        moved = 0.0
        for r in rows:
            sp, sm = min(r["plus"][0], 2.0), min(r["minus"][0], 2.0)
            ds = (sp - sm) / 2
            P.shifts[r["seg"]] += ds
            moved = max(moved, abs(ds))
        _build(P)
        if moved < 1e-4:
            break
    return P


# ------------------------------------------------------------------------------------------------ copper edits
def _segs(net, layer, w, pts):
    return [dict(net=net, layer=layer, w=w, a=_r(pts[k]), b=_r(pts[k + 1])) for k in range(len(pts) - 1)
            if _d(pts[k], pts[k + 1]) > 1e-4]


def envelope(R, P, grow=0.3):
    polys = []
    for k, n in enumerate(P.nets):
        polys.append(LineString(P.lanes[k]).buffer(P.w[n] / 2 + R.clr(n) + grow, cap_style="square", join_style="mitre",
                                                    mitre_limit=3.0))
    return shapely.union_all(polys)


def rip(R, route, nets, env, layers=None):
    """cut the nets' copper (on layers; None = all) out of env exactly: segments split at the boundary, vias inside go.
    -> (route, n_cut_segments, n_vias)"""
    r = dict(route, segments=[], vias=[])
    ncut = nv = 0
    shapely.prepare(env)
    for s in route["segments"]:
        if s["net"] not in nets or (layers and s["layer"] not in layers):
            r["segments"].append(s); continue
        G = _geom(s)
        if not env.intersects(G):
            r["segments"].append(s); continue
        ncut += 1
        rest = G.difference(env)
        parts = [rest] if isinstance(rest, LineString) else list(getattr(rest, "geoms", []))
        for pc in parts:
            if isinstance(pc, LineString) and pc.length > 1e-3:
                c = list(pc.coords)
                r["segments"].append(dict(s, a=_r(c[0]), b=_r(c[-1])))
    for v in route["vias"]:
        if v["net"] in nets and env.contains(Point(v["x"], v["y"])):
            nv += 1; continue
        r["vias"].append(v)
    return r, ncut, nv


def _box_of(pts, grow=0.6):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return (min(xs) - grow, min(ys) - grow, max(xs) + grow, max(ys) + grow)


def _new_viol(R, r, net, box, base_cache):
    vi = VS.local_viol(R, r, {net}, box)
    return vi


DIRS8 = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]


def _fan_paths(e, u, t, pad=None):
    """octilinear fan candidates from lane end e (outward u) to t: a first leg in any forward / sideways octilinear
    direction (0 .. 1.5 mm), then the two two-leg octilinear paths; plus the pad-axis stubs of a pad target"""
    out = []
    for dv in DIRS8:
        if dv[0] * u[0] + dv[1] * u[1] < -1e-6:
            continue
        for L in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0):
            if L == 0.0 and dv is not DIRS8[0]:
                continue
            e2 = (e[0] + dv[0] * L, e[1] + dv[1] * L)
            for pth in VS.octi(e2, t):
                out.append(([tuple(e)] if L > 0 else []) + [tuple(x) for x in pth])
    for c in ((e[0], t[1]), (t[0], e[1])):
        for ch in (0.0, 0.2, 0.4):
            a_, b_ = _d(e, c), _d(c, t)
            if a_ < 1e-6 or b_ < 1e-6:
                continue
            if ch <= 0 or ch >= min(a_, b_):
                out.append([tuple(e), c, tuple(t)])
            else:
                p1 = (c[0] + (e[0] - c[0]) * ch / a_, c[1] + (e[1] - c[1]) * ch / a_)
                p2 = (c[0] + (t[0] - c[0]) * ch / b_, c[1] + (t[1] - c[1]) * ch / b_)
                out.append([tuple(e), p1, p2, tuple(t)])
    if pad is not None:
        for st in VS.stub_paths(pad, e):
            out.append([tuple(x) for x in reversed(st)])
    seen, res = set(), []
    for pth in out:
        pth = [p for k, p in enumerate(pth) if k == 0 or _d(p, pth[k - 1]) > 1e-4]
        key = tuple((round(p[0], 4), round(p[1], 4)) for p in pth)
        if key not in seen and len(pth) >= 2:
            seen.add(key); res.append(pth)
    return res


def _near(R, vi, net, legs, vias, w):
    """the violations caused by the new copper (within its reach), not pre-existing ones in the box"""
    gs = [LineString(p) for _, p in legs if len(p) > 1] + [Point(v) for v in vias]
    if not gs:
        return vi
    G = shapely.union_all(gs)
    reach = max(w / 2, R.VIA_D / 2) + R.CLR_MAX + 0.05
    return [v for v in vi if G.distance(Point(v[3], v[4])) <= reach]


def _plen(pth):
    return sum(_d(pth[k], pth[k + 1]) for k in range(len(pth) - 1))


def _cost(legs, vias):
    skew = sum(1 for _, p in legs for k in range(len(p) - 1) if not is_octilinear(p[k], p[k + 1], 2e-3))
    return sum(_plen(p) + 0.05 * (len(p) - 2) for _, p in legs) + 2.0 * len(vias) + 1.0 * skew


def _eval(R, cur, net, w, cands, dbg=None, reserve=()):
    """cheapest candidate first; the first one without a violation wins -> (route, label, cost) | (None, best why).
    reserve: placeholder copper of the neighbours still to fan (their straight exit), counted as obstacles only"""
    vd, vdr = R.VIA_D, R.VIA_DRILL
    best = None
    for c, lab, legs, vias in sorted(cands, key=lambda x: x[0]):
        r = dict(cur, segments=list(cur["segments"]) + list(reserve), vias=list(cur["vias"]))
        pts = []
        for L, pth in legs:
            r["segments"] += _segs(net, L, w, pth)
            pts += pth
        for v in vias:
            r["vias"].append(dict(net=net, x=round(v[0], 4), y=round(v[1], 4), d=vd, drill=vdr))
        vi = _near(R, VS.local_viol(R, r, {net}, _box_of(pts)), net, legs, vias, w)
        if dbg is not None:
            dbg.append((c, lab, [[tuple(round(x, 3) for x in p) for p in pth] for _, pth in legs], vias, vi[:3]))
        if not vi:
            if reserve:
                ids = {id(x) for x in reserve}
                r["segments"] = [x for x in r["segments"] if id(x) not in ids]
            return r, "%s%s len %.2f" % (lab, "" if not vias else " %d via" % len(vias), c)
        if best is None or len(vi) < best[0]:
            best = (len(vi), lab, vi)
    if best is None:
        return None, "no candidate"
    return None, "best %s has %d violations (%s)" % (best[1], best[0], "; ".join(
        "%s/%s (%.3f,%.3f) %.3f" % (v[0], v[1], v[3], v[4], v[5]) for v in best[2][:2]))


def fan(R, cur, net, w, layer, e, u, target, hop=False, log=None, dbg=None, reserve=()):
    """join lane end e (outward direction u, on layer) to target = (point, layers, pad or None): directly on the
    lane's layer, else by one via at the cheapest legal site near the lane end (target on another layer) or a via
    pair (lane -> via -> other layer -> via by the target).  -> (route, label) or (None, why)"""
    g = R.g
    t, tl, pad = target
    tl = set(tl)
    why = "hop net"
    if layer in tl and not hop:
        cands = [(_cost([(layer, p)], []), "direct", [(layer, p)], []) for p in _fan_paths(e, u, t, pad)]
        r, why = _eval(R, cur, net, w, cands, dbg, reserve)
        if r is not None:
            return r, why
    others = [L for L in g.layers if L != layer]
    n = (-u[1], u[0])
    seeds = [(e[0] + u[0] * k + n[0] * j, e[1] + u[1] * k + n[1] * j) for k in (0.4, 0.75, 1.1) for j in (0.0, -0.45, 0.45)]
    tv = _d(e, t)
    if tv > 0.6:
        seeds += [(e[0] + (t[0] - e[0]) * f, e[1] + (t[1] - e[1]) * f) for f in (0.3, 0.6)]
    vsites = []
    own_v = [(v["x"], v["y"]) for v in cur["vias"] if v["net"] == net]
    for sd in seeds:
        q, sl = VS.snap_site(R, cur, net, sd, 0.3, step=0.02)
        # never a second via on top of one of the net's own (that one is the layer change already)
        if q is not None and all(_d(q, x) > 0.05 for x in vsites) and all(_d(q, o) > R.VIA_D for o in own_v):
            vsites.append(q)
    cands = []
    for v in vsites:
        for L2 in others:
            if L2 in tl:
                for p1 in VS.octi(e, v):
                    for p2 in _fan_paths(v, _unit(e, v) if _d(e, v) > 1e-6 else u, t,
                                         pad if pad is not None and L2 in {g.layers[l] for l in pad["layers"]} else None):
                        legs = [(layer, p1), (L2, p2)]
                        cands.append((_cost(legs, [v]), "via", legs, [v]))
    r, why2 = _eval(R, cur, net, w, cands, None, reserve)
    if r is not None:
        return r, why2
    if layer in tl:          # via pair: the other layer to a second via by the target, then the lane's layer
        cands = []
        for v in vsites:
            for f in (0.5, 0.8, 1.2):
                if tv < f + 0.2:
                    continue
                dvt = max(_d(v, t), 1e-6)
                sd2 = (t[0] + (v[0] - t[0]) * f / dvt, t[1] + (v[1] - t[1]) * f / dvt)
                q2, _ = VS.snap_site(R, cur, net, sd2, 0.3, step=0.02)
                if q2 is None or _d(q2, v) < 0.3:
                    continue
                for L2 in others:
                    for p1 in VS.octi(e, v):
                        for p2 in VS.octi(v, q2):
                            for p3 in _fan_paths(q2, _unit(v, q2), t, pad)[:8]:
                                legs = [(layer, p1), (L2, p2), (layer, p3)]
                                cands.append((_cost(legs, [v, q2]), "viapair", legs, [v, q2]))
        r, why3 = _eval(R, cur, net, w, cands, None, reserve)
        if r is not None:
            return r, why3
        why2 += "; " + why3
    return None, why + "; " + why2


def _pad_island_ids(R, route, net, lane=()):
    """(ids of the net's copper items / pads in an island with a pad, ids of the items / pads in the lane's island):
    a fan must join an island the lane is not in yet, preferably one with a pad"""
    ss = [s for s in route["segments"] if s["net"] == net]
    vv = [v for v in route["vias"] if v["net"] == net]
    out, mine = set(), set()
    lid = {id(x) for x in lane}
    for I in X.islands(R, net, ss, vv):
        ids = {id(x) for x in I.segs} | {id(x) for x in I.vias} | {id(p) for p in I.pads}
        if I.pads:
            out |= ids
        if ids & lid:
            mine |= ids
    return out, mine


# ------------------------------------------------------------------------------------------------ apply
def apply(R, route, spec, log=None):
    """lay one corridor on route -> (route, report lines, plan).  spec: nets, layer, spine, start/end anchor specs
    ('copper' | 'none' | 'pads:REF' | 'pad:T,..'), order, cross_at, rip ('layer' | 'all' | 'none'), grow, clear,
    shift, fit, margin, lane_start / lane_end, via_start / via_end (force a layer change at that end), fan_budget,
    viarow ("start" | "end" | true: that end's nets joined jointly by pnr/viarow.py, I118 opt-in; via_d / via_drill,
    viarow_step, viarow_budget)"""
    import time
    log = log or (lambda s: None)
    P = lanes_of(R, route, spec)
    if spec.get("fit"):
        fit(R, route, P)
    rep = describe(R, P)
    srep, rows = slack_report(R, route, P)
    rep += srep
    if spec.get("dry"):
        if spec.get("viarow"):
            import viarow as VR
            rep.append("  viarow " + VR.rules_text(VR.rules(R, P.nets, P.w, spec.get("via_d"), spec.get("via_drill")),
                                                   len(P.nets)))
        return route, rep, P
    cur = copy.deepcopy(route)
    rm = spec.get("rip", "layer")
    if rm != "none":
        env = envelope(R, P, float(spec.get("grow", 0.3)))
        cur, nc, nv = rip(R, cur, set(P.nets), env, None if rm == "all" else {P.layer})
        rep.append("  rip (%s): %d segments cut, %d vias removed" % (rm, nc, nv))
        if P.clear:
            # foreign nets cleared out of the corridor (re-joined by the exact engine at the end of the plan)
            cur, nc, nv = rip(R, cur, set(P.clear), env, {P.layer} if rm == "layer" else None)
            rep.append("  cleared %s: %d segments cut, %d vias removed" % (",".join(P.clear), nc, nv))
    lane_ids = {}
    for k, n in enumerate(P.nets):
        ss = _segs(n, P.layer, P.w[n], P.lanes[k])
        lane_ids[n] = ss
        cur["segments"] += ss
    P.lane_segs = lane_ids
    m = len(P.spine) - 1
    fails = []
    budget = float(spec.get("fan_budget", 300.0))
    reserve_len = float(spec.get("fan_reserve", 0.5))
    new_cu = {}
    for end in ("start", "end"):
        ks = [k for k in range(len(P.nets)) if P.mode[end][P.nets[k]] != "none"]
        if not ks or not spec.get("fans", True):
            continue
        # outward direction of each lane's own end segment (a trimmed lane ends on another spine segment)
        U = {k: (_unit(P.lanes[k][1], P.lanes[k][0]) if end == "start" else _unit(P.lanes[k][-2], P.lanes[k][-1]))
             for k in ks}
        hop = set(P.hop[end]) | (set(P.nets) if spec.get("via_" + end) else set())
        vr = spec.get("viarow")
        if vr and (vr is True or vr == end or (isinstance(vr, (list, tuple)) and end in vr)):
            # I118 (opt-in): the end's nets are joined jointly by the exact via-row solver (pnr/viarow.py): staggered
            # layer-change vias + jogs; the nets it lays leave the fan loop (on failure every net falls back to it)
            cur, done, vrep = _viarow_end(R, cur, P, end, ks, U, lane_ids, spec)
            rep += vrep
            ks = [k for k in ks if k not in done]
            if not ks:
                continue
        # the fans of one end are laid one after another; the order matters (a fan can block its neighbour), so
        # every order is tried (up to 4 nets; else outer-first both ways) until one lays them all
        seqs = list(itertools.permutations(ks)) if len(ks) <= 4 else [ks, ks[::-1]]
        best = None
        t0 = time.time()
        memo = {}
        for seq in seqs:
            r = cur
            lines, nf = [], 0
            path = ()
            for k in seq:
                n = P.nets[k]
                path = path + (k,)
                if path in memo:
                    r, ln_, f_ = memo[path]
                    lines.append(ln_); nf += f_
                    if f_:
                        break
                    continue
                e = P.lanes[k][0] if end == "start" else P.lanes[k][-1]
                if n in P.anc[end]:
                    p = P.anc[end][n]
                    tgts = [((p["X"], p["Y"]), {R.g.layers[l] for l in p["layers"]}, p)]
                else:
                    ex = list(lane_ids[n]) + new_cu.get(n, [])
                    good, mine = _pad_island_ids(R, r, n, lane_ids[n])
                    tt = [x for x in _own_targets(R, r, n, e, exclude=ex) if x[0] > 1e-3 and x[4] not in mine]
                    # prefer pad-island copper, then copper on the lane's own layer (a via of the net = a free layer change)
                    tt = sorted(tt, key=lambda x: (not (x[3] is not None or x[4] in good), P.layer not in x[2], x[0]))[:4]
                    tgts = [(x[1], x[2], x[3]) for x in tt]
                if not tgts:
                    ln_ = "    %s %s: no target" % (end, n)
                    memo[path] = (r, ln_, 1)
                    lines.append(ln_); nf += 1
                    break
                done, why = False, ""
                pend = [j for j in seq if j not in path]
                res_ = []
                for j in pend:
                    ej = P.lanes[j][0] if end == "start" else P.lanes[j][-1]
                    q = (ej[0] + U[j][0] * reserve_len, ej[1] + U[j][1] * reserve_len)
                    res_ += _segs(P.nets[j], P.layer, P.w[P.nets[j]], [ej, q])
                for tg in tgts:
                    r2, why = fan(R, r, n, P.w[n], P.layer, e, U[k], tg, hop=n in hop, reserve=res_)
                    if r2 is None and n in hop:
                        r2, why = fan(R, r, n, P.w[n], P.layer, e, U[k], tg, hop=False, reserve=res_)
                    if r2 is None and res_:
                        r2, why = fan(R, r, n, P.w[n], P.layer, e, U[k], tg, hop=False)
                    if r2 is not None:
                        done = True
                        ln_ = "    %s %s -> (%.3f,%.3f): %s%s" % (end, n, tg[0][0], tg[0][1], why, " [hop]" if n in hop else "")
                        old = {id(x) for x in r["segments"]} | {id(x) for x in r["vias"]}
                        new_cu[n] = new_cu.get(n, []) + [x for x in r2["segments"] + r2["vias"] if id(x) not in old]
                        r = r2
                        break
                if not done:
                    ln_ = "    %s %s: FAILED (%s)" % (end, n, why)
                memo[path] = (r, ln_, 0 if done else 1)
                lines.append(ln_)
                if not done:
                    nf += 1
                    break                 # this order is dead from here; the next order reuses the common prefix
            nf += len(seq) - len(path)
            key = (nf, -len(path))
            if best is None or key < best[0]:
                best = (key, r, lines, seq)
            if nf == 0 or time.time() - t0 > budget:
                break
        cur = best[1]
        rep.append("  %s fans, order %s:" % (end, ",".join(P.nets[k].split("/")[-1] for k in best[3])))
        rep += best[2]
        fails += [ln for ln in best[2] if "FAILED" in ln or "no target" in ln]
    P.fails = fails
    return cur, rep, P


def _target_end(R, route, net, pt, layers, pad=None):
    """viarow End for a fan target: a dangling own track end gets the track's outward direction"""
    import viarow as VR
    if pad is not None:
        return VR.End(pt, None, layers, pad)
    for s in route["segments"]:
        if s["net"] != net or _d(s["a"], s["b"]) < 1e-4:
            continue
        for e, o in (("a", "b"), ("b", "a")):
            if _d(s[e], pt) < 1e-4:
                deg = sum(1 for x in route["segments"] if x is not s and x["net"] == net and x["layer"] == s["layer"]
                          and (_d(x["a"], pt) < 1e-4 or _d(x["b"], pt) < 1e-4))
                onv = any(v["net"] == net and _d((v["x"], v["y"]), pt) < 1e-4 for v in route["vias"])
                if deg == 0 and not onv:
                    return VR.End(pt, _unit(s[o], s[e]), {s["layer"]})
    return VR.End(pt, None, layers)


def _viarow_end(R, cur, P, end, ks, U, lane_ids, spec):
    """joint via row / fan of one corridor end (I118) -> (route, set of lane indices laid, report lines)"""
    import viarow as VR
    tasks, kk = [], []
    for k in ks:
        n = P.nets[k]
        e = P.lanes[k][0] if end == "start" else P.lanes[k][-1]
        if n in P.anc[end]:
            p = P.anc[end][n]
            b = VR.End((p["X"], p["Y"]), None, {R.g.layers[l] for l in p["layers"]}, p)
        else:
            good, mine = _pad_island_ids(R, cur, n, lane_ids[n])
            tt = [x for x in _own_targets(R, cur, n, e, exclude=lane_ids[n]) if x[0] > 1e-3 and x[4] not in mine]
            tt = sorted(tt, key=lambda x: (not (x[3] is not None or x[4] in good), P.layer not in x[2], x[0]))
            if not tt:
                continue
            b = _target_end(R, cur, n, tt[0][1], tt[0][2], tt[0][3])
        tasks.append(dict(net=n, a=VR.End(e, U[k], {P.layer}), b=b, w=P.w[n]))
        kk.append(k)
    rep = ["  %s via row (viarow, %d nets):" % (end, len(tasks))]
    if not tasks:
        return cur, set(), rep
    vd = spec.get("via_d")
    r, vrep, info = VR.solve(R, cur, tasks, vd=vd, vdr=spec.get("via_drill"), step=float(spec.get("viarow_step", 0.05)),
                             budget=float(spec.get("viarow_budget", 120.0)))
    rep += ["  " + x for x in vrep]
    if r is None:
        rep.append("    via row FAILED: the fan loop takes these nets")
        return cur, set(), rep
    return r, set(kk), rep


def describe(R, P):
    out = ["corridor %s on %s: %d lanes, spine %s%s" % (
        ",".join(P.nets), P.layer, len(P.nets), " ".join("(%.3f,%.3f)" % p for p in P.spine),
        "" if not P.skew else " (segments %s not octilinear)" % P.skew)]
    out.append("  widths %s" % ", ".join("%s %.4f" % (n, P.w[n]) for n in P.nets))
    out.append("  pitches %s (bundle %.4f mm centre to centre)" % (", ".join("%.4f" % p for p in P.pitch), sum(P.pitch)))
    out.append("  end crossings: start %d end %d; hop nets start %s end %s" % (
        P.cross["start"], P.cross["end"], P.hop["start"], P.hop["end"]))
    if any(abs(s) > 1e-9 for s in P.shifts):
        out.append("  shifts %s" % ", ".join("%.3f" % s for s in P.shifts))
    for k, n in enumerate(P.nets):
        out.append("  lane %d %s: %s" % (k, n, " ".join("(%.4f,%.4f)" % p for p in P.lanes[k])))
    return out


# ------------------------------------------------------------------------------------------------ plan
def apply_edits(route, lines):
    """gate2-style edit lines (--seg net,L,w,x1,y1,x2,y2 | --via net,x,y[,d,drill] | --rmseg net,x1,y1,x2,y2 |
    --rmvia net,x,y | --rmbox net,layer,x0,y0,x1,y1)"""
    segs = copy.deepcopy(route["segments"]); vias = copy.deepcopy(route["vias"])
    R3 = lambda p: (round(p[0], 3), round(p[1], 3))
    rm_s, rm_v = set(), set()
    add_s, add_v = [], []
    toks = []
    for line in lines:
        line = line.split("#")[0].strip()
        if line:
            toks.append(line.split(None, 1))
    for op, arg in toks:
        if op == "--rmseg":
            n, *c = arg.rsplit(",", 4); c = [float(v) for v in c]
            e = {R3(c[:2]), R3(c[2:])}
            rm_s |= {i for i, s in enumerate(segs) if s["net"] == n and {R3(s["a"]), R3(s["b"])} == e}
        elif op == "--rmvia":
            n, x, y = arg.rsplit(",", 2)
            rm_v |= {i for i, v in enumerate(vias) if v["net"] == n and _d((v["x"], v["y"]), (float(x), float(y))) < 2e-3}
        elif op == "--rmbox":
            n, L, *b = arg.rsplit(",", 5); b = [float(v) for v in b]
            ib = lambda p: b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]
            rm_s |= {i for i, s in enumerate(segs) if s["net"] == n and (L == "*" or s["layer"] == L) and ib(s["a"]) and ib(s["b"])}
            rm_v |= {i for i, v in enumerate(vias) if v["net"] == n and L == "*" and ib((v["x"], v["y"]))}
        elif op == "--seg":
            n, L, w, x1, y1, x2, y2 = arg.rsplit(",", 6)
            add_s.append(dict(net=n, layer=L, w=float(w), a=[float(x1), float(y1)], b=[float(x2), float(y2)]))
        elif op == "--via":
            f = arg.split(",")
            if len(f) > 5:
                f = [",".join(f[:-4])] + f[-4:]
            d, dr = (float(f[3]), float(f[4])) if len(f) > 3 else (0.6, 0.3)
            add_v.append(dict(net=f[0], x=float(f[1]), y=float(f[2]), d=d, drill=dr))
        else:
            raise ValueError("unknown edit %s" % op)
    segs = [s for i, s in enumerate(segs) if i not in rm_s] + add_s
    vias = [v for i, v in enumerate(vias) if i not in rm_v] + add_v
    return dict(route, segments=segs, vias=vias)


def run_plan(R, route, steps, log=None, dry=False, prune=True, join=True):
    """steps: [{"kind": "corridor", ...spec} | {"kind": "rip", "net", "layer", "box"} | {"kind": "join", "nets"} |
    {"kind": "edits", "lines" | "file"}] -> (route, report lines, plans)"""
    log = log or (lambda s: None)
    cur = copy.deepcopy(route)
    rep, plans, touched = [], [], set()
    for st in steps:
        k = st.get("kind", "corridor")
        if k == "corridor":
            spec = dict(st, dry=dry or st.get("dry", False))
            cur, r, P = apply(R, cur, spec, log)
            rep += r
            plans.append(P)
            touched |= set(P.nets) | set(P.clear)
        elif k == "rip":
            n, L = st["net"], st.get("layer", "*")
            b = st["box"]
            env = shapely.box(*b)
            cur, nc, nv = rip(R, cur, {n}, env, None if L == "*" else {L})
            rep.append("rip %s %s %s: %d segments cut, %d vias" % (n, L, b, nc, nv))
            touched.add(n)
        elif k == "edits":
            lines = st.get("lines") or open(st["file"]).read().splitlines()
            cur = apply_edits(cur, lines)
            rep.append("edits %s: %d lines" % (st.get("file", "inline"), len(lines)))
            for ln in lines:
                ln = ln.split("#")[0].strip()
                if ln:
                    touched.add(ln.split(None, 1)[1].split(",")[0])
        elif k == "join" and not dry:
            for n in st["nets"]:
                ok = X.connect(R, cur, n, net_width(R, cur, n), None, X.Work(), lambda s: None)
                rep.append("join %s: %s" % (n, "ok" if ok else "FAILED"))
    if dry:
        return cur, rep, plans
    zone = set(R.su.get("pour_nets", {})) | set(R.su.get("planes", {}))
    for n in sorted(touched):
        if n in zone:
            continue
        if prune:
            ss = [s for s in cur["segments"] if s["net"] == n]
            vv = [v for v in cur["vias"] if v["net"] == n]
            ps, pv = X.prune(R, n, ss, vv)
            d = len(ss) - len(ps) + len(vv) - len(pv)
            if d:
                cur = dict(cur, segments=[s for s in cur["segments"] if s["net"] != n] + ps,
                           vias=[v for v in cur["vias"] if v["net"] != n] + pv)
                rep.append("prune %s: %d dead items" % (n, d))
        isl = [I for I in X.islands(R, n, [s for s in cur["segments"] if s["net"] == n],
                                    [v for v in cur["vias"] if v["net"] == n]) if I.pads]
        if len(isl) > 1 and join:
            ok = X.connect(R, cur, n, net_width(R, cur, n), None, X.Work(), lambda s: None)
            rep.append("re-join %s (%d pad islands) by the exact engine: %s" % (n, len(isl), "ok" if ok else "FAILED"))
    return cur, rep, plans
