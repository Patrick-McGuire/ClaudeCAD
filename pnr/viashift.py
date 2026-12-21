"""viashift.py - I112: dog-bone via-slot shift (re-seat a run of fan-out vias, re-lay their stubs and far sides).

A QFN / BGA escape row where one pad has no via site left is usually not short of space: the slots are taken by the
neighbours' dog-bone vias in an order that leaves the gap where it is not needed.  A *slot shift* moves the vias of a
run of adjacent pads one slot along the row (A takes B's slot, B takes C's, ..., the last net takes a new slot), and
re-lays, for each moved via,
  * the pad-side stub: the own-net chain on the pad's layer from the pad to the via is ripped and replaced by an
    octilinear stub (pad centre -> along the pad axis -> 45 degrees -> via, or diagonal first, or straight);
  * the far side: the own-net chains on the other layers that end at the old via are cut back k segments
    (k = 0: drag the end onto the new via; k >= 1: rip k segments and re-join the cut point with an octilinear
    dog-leg on the same layer, both bend orders) or, as the last variant, ripped up to 4 segments and re-joined by
    the exact engine (exactroute.connect: any layer, any path).
Every variant is checked exactly (geomcheck on the whole board; only violations that involve the moved net count) and
for connectivity (the net's pad islands may not grow); the moves run in the given order (the free end of the run
first, so a slot is empty when it is taken), each keeping its best variant.  A target can be snapped to the nearest
exactly legal via centre (viasites slack >= 0 against everything but the net's own copper) within --snap mm.

API
  shift(R, route, moves, snap=0.0, cuts=(0, 1, 2, 3, "route"), log=print) -> (route, report lines, n_bad)
     moves: [dict(net=, new=(x, y), old=(x, y) | None, pad=pad dict | None)]
  slot_moves(R, route, nets, end, head_pad=None) -> moves   A takes B's via slot, ..., last takes `end`
Toolbox command (pnr/toolbox/session.py): vshift (see its help line).
"""
import copy, math

import shapely
from shapely.geometry import LineString, Point

import exactroute as X
import geomcheck

TOL = 1e-3
S2 = math.sqrt(0.5)


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _r(p):
    return [round(p[0], 4), round(p[1], 4)]


def net_vias(route, net):
    return [k for k, v in enumerate(route["vias"]) if v["net"] == net]


def nearest_via(route, net, p, tol=0.5):
    ks = net_vias(route, net)
    if not ks:
        return None
    k = min(ks, key=lambda k: _d((route["vias"][k]["x"], route["vias"][k]["y"]), p))
    return k if _d((route["vias"][k]["x"], route["vias"][k]["y"]), p) <= tol else None


def smd_pads(R, net):
    return [p for p in R.g.pads if p["net"] == net and p["kind"] == "smd" and p["layers"]]


def pad_axis(p):
    """unit vector of the pad's long axis (from its outline's minimum rotated rectangle) and its half length"""
    mrr = p["poly"].minimum_rotated_rectangle
    c = list(mrr.exterior.coords)[:4]
    e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1]); e2 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
    L1, L2 = math.hypot(*e1), math.hypot(*e2)
    e, L = (e1, L1) if L1 >= L2 else (e2, L2)
    return (e[0] / L, e[1] / L), L / 2


def _touch(s, p):
    return _d(s["a"], p) < TOL or _d(s["b"], p) < TOL


def _other(s, p):
    return s["b"] if _d(s["a"], p) < TOL else s["a"]


def walk(route, net, start, layer, maxk=99, stop=None):
    """segment indices of the own-net chain on layer from point start: follow while exactly one unused segment
    continues at the node (a junction, a via or stop(point) ends it); -> (indices, end point)"""
    segs = route["segments"]
    used, out, p = set(), [], tuple(start)
    vpos = [(v["x"], v["y"]) for v in route["vias"] if v["net"] == net]
    for _ in range(maxk):
        nxt = [k for k, s in enumerate(segs) if k not in used and s["net"] == net and s["layer"] == layer and _touch(s, p)]
        if len(nxt) != 1:
            break
        k = nxt[0]
        used.add(k); out.append(k)
        p = tuple(_other(segs[k], p))
        if stop is not None and stop(p):
            break
        if any(_d(p, q) < TOL for q in vpos):
            break
        if len([j for j, s in enumerate(segs) if j not in used and s["net"] == net and s["layer"] == layer
                and _touch(s, p)]) != 1:
            break
    return out, p


def octi(a, b):
    """the two octilinear two-leg paths a -> b (straight leg first / diagonal leg first); one if a-b is octilinear"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    ax, ay = abs(dx), abs(dy)
    if ax < TOL or ay < TOL or abs(ax - ay) < TOL:
        return [[tuple(a), tuple(b)]]
    sx, sy = math.copysign(1, dx), math.copysign(1, dy)
    m = min(ax, ay)
    diag = (sx * m, sy * m)
    p1 = (b[0] - diag[0], b[1] - diag[1])          # straight first, then diagonal
    p2 = (a[0] + diag[0], a[1] + diag[1])          # diagonal first, then straight
    return [[tuple(a), p1, tuple(b)], [tuple(a), p2, tuple(b)]]


def stub_paths(p, q):
    """pad-side stub candidates from pad p's centre to via q (point lists)"""
    c = (p["X"], p["Y"])
    u, h = pad_axis(p)
    if (q[0] - c[0]) * u[0] + (q[1] - c[1]) * u[1] < 0:
        u = (-u[0], -u[1])
    out = []
    # along the pad axis, then 45 degrees (or straight) to the via
    along = (q[0] - c[0]) * u[0] + (q[1] - c[1]) * u[1]
    perp = abs(-(q[0] - c[0]) * u[1] + (q[1] - c[1]) * u[0])
    t = along - perp
    if t > TOL:
        m = (c[0] + u[0] * t, c[1] + u[1] * t)
        out.append([c, m, tuple(q)] if _d(m, q) > TOL else [c, tuple(q)])
    # out of the pad end, then octilinear to the via (both bend orders)
    e = (c[0] + u[0] * h, c[1] + u[1] * h)
    for pth in octi(e, q):
        out.append([c] + pth)
    out.append([c, tuple(q)])
    seen, res = set(), []
    for pth in out:
        key = tuple(_r(x)[0] * 1e4 + _r(x)[1] for x in pth)
        if key not in seen:
            seen.add(key); res.append([pt for k, pt in enumerate(pth) if k == 0 or _d(pt, pth[k - 1]) > TOL])
    return res


def _segs(net, layer, w, pts):
    return [dict(net=net, layer=layer, w=w, a=_r(pts[k]), b=_r(pts[k + 1])) for k in range(len(pts) - 1)
            if _d(pts[k], pts[k + 1]) > TOL]


def net_viol(R, route, net):
    return [v for v in geomcheck.check(R, route) if net in (v[0], v[1])]


def n_islands(R, route, net):
    ss = [s for s in route["segments"] if s["net"] == net]
    vv = [v for v in route["vias"] if v["net"] == net]
    return len([I for I in X.islands(R, net, ss, vv) if I.pads])


def snap_site(R, route, net, q, radius, step=0.01, d=None, drill=None):
    """nearest exactly legal via centre for net within radius of q (viasites slack >= 0 against every other net's
    copper, pads, drills, edge, keep-outs); None if there is none"""
    import numpy as np
    import viasites
    if not hasattr(R, "_vs_fixed"):
        R._vs_fixed = viasites.Fixed(R.g.bd, R.su)
    F = R._vs_fixed
    F.extra = []
    B = shapely.box(q[0] - radius - 2, q[1] - radius - 2, q[0] + radius + 2, q[1] + radius + 2)
    for s in route["segments"]:
        if s["net"] != net:
            g = LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"])
            if B.intersects(g):
                F.add_track([tuple(s["a"]), tuple(s["b"])], s["w"], s["layer"], s["net"])
    for v in route["vias"]:
        if v["net"] != net and B.contains(Point(v["x"], v["y"])):
            F.add_via(v["x"], v["y"], v["d"], v["drill"], v["net"])
    n = int(round(radius / step))
    xs, ys = [], []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if (i * i + j * j) * step * step <= radius * radius + 1e-12:
                xs.append(q[0] + i * step); ys.append(q[1] + j * step)
    xs, ys = np.array(xs), np.array(ys)
    sl = F.slack(xs, ys, F.probe_via(d or R.VIA_D, drill or R.VIA_DRILL), net=net)
    F.extra = []
    ok = np.nonzero(sl >= 0.001)[0]
    if not len(ok):
        return None, float(sl.max()) if len(sl) else None
    k = ok[np.argmin((xs[ok] - q[0]) ** 2 + (ys[ok] - q[1]) ** 2)]
    return (round(float(xs[k]), 4), round(float(ys[k]), 4)), float(sl[k])


def chains_at(R, route, net, o, maxk=8):
    """own-net chains that end at point o (one per incident segment): [(layer, [segment idx], [node points from o],
    pad or None)] - a chain ends at a junction, a via, a pad of the net on its layer, or after maxk segments"""
    segs = route["segments"]
    pads = smd_pads(R, net) + [p for p in R.g.pads if p["net"] == net and p["kind"] == "pth"]
    vpos = [(v["x"], v["y"]) for v in route["vias"] if v["net"] == net and _d((v["x"], v["y"]), o) > TOL]
    out = []
    for k0 in [k for k, s in enumerate(segs) if s["net"] == net and _touch(s, o)]:
        L = segs[k0]["layer"]
        lpads = [p for p in pads if L in [R.g.layers[li] for li in p["layers"]]]
        ch, pts, used = [k0], [tuple(o)], {k0}
        p = tuple(_other(segs[k0], o)); pts.append(p)
        pad = None
        while True:
            hit = [pp for pp in lpads if pp["poly"].distance(Point(p)) <= segs[ch[-1]]["w"] / 2 + 1e-6]
            if hit:
                pad = hit[0]; break
            if any(_d(p, q) < TOL for q in vpos) or len(ch) >= maxk:
                break
            nxt = [k for k, s in enumerate(segs) if k not in used and s["net"] == net and s["layer"] == L and _touch(s, p)]
            if len(nxt) != 1:
                break
            k = nxt[0]; used.add(k); ch.append(k)
            p = tuple(_other(segs[k], p)); pts.append(p)
        out.append((L, ch, pts, pad))
    return out


def move_variants(R, route, mv, cuts):
    """candidate routes for one move: yields (label, route)"""
    net, q = mv["net"], tuple(mv["new"])
    pad = mv.get("pad")
    base = copy.deepcopy(route)
    w = X.net_width(R, base, net)
    vd, vdr = R.VIA_D, R.VIA_DRILL
    far, rm, o = [], set(), None
    if mv.get("old") is not None:
        kv = nearest_via(base, net, mv["old"], tol=0.05)
        if kv is None:
            raise ValueError("%s: no via at %s" % (net, mv["old"]))
        v = base["vias"][kv]
        vd, vdr = v["d"], v["drill"]
        o = (v["x"], v["y"])
        for (L, ch, pts, pp) in chains_at(R, base, net, o):
            if pp is not None and pp["kind"] == "smd" and (pad is None or pp is pad) and not rm:
                pad = pp
                rm |= set(ch)                    # the pad-side stub: re-laid below
            else:
                far.append((L, ch, pts))
        del base["vias"][kv]
    if pad is None:
        pads = smd_pads(R, net)
        if not pads:
            raise ValueError("%s: no SMD pad for the stub" % net)
        pad = min(pads, key=lambda pp: _d((pp["X"], pp["Y"]), q))
    padL = R.g.layers[min(pad["layers"])]
    if o is not None:
        # left-over own-net pieces wholly inside the stub's pad (the old stub's first leg): the new stub starts at
        # the pad centre, so they only clutter the pad
        inner = pad["poly"].buffer(1e-6)
        rm |= {k for k, s in enumerate(base["segments"]) if s["net"] == net and s["layer"] == padL and
               inner.contains(Point(s["a"])) and inner.contains(Point(s["b"]))}
    stubs = stub_paths(pad, q)
    for si, st in enumerate(stubs):
        for cut in cuts:
            if cut == "route" and not far:
                continue
            if cut != "route" and int(cut) > 0 and any(int(cut) > len(ch) for (_, ch, _) in far):
                continue
            plans = [[]]
            dels = set(rm)
            for (L, ch, pts) in far:
                if cut == "route":
                    dels |= set(ch[:4])
                elif int(cut) == 0:
                    plans = [pl + [("drag", L, ch, pts, 0)] for pl in plans]
                else:
                    k = int(cut)
                    dels |= set(ch[:k])
                    n_alt = len(octi(q, pts[k]))
                    plans = [pl + [("octi", L, ch[:k], pts[k], j)] for pl in plans for j in range(n_alt)]
            for pl in plans:
                r = copy.deepcopy(base)
                newsegs = []
                for (kind, L, ch, pts_or_p, j) in pl:
                    if kind == "drag":
                        s = r["segments"][ch[0]]
                        if _d(s["a"], o) < TOL:
                            s["a"] = _r(q)
                        else:
                            s["b"] = _r(q)
                    else:
                        newsegs += _segs(net, L, r["segments"][ch[0]]["w"], octi(q, pts_or_p)[j])
                r["segments"] = [s for k, s in enumerate(r["segments"]) if k not in dels] + newsegs + _segs(net, padL, w, st)
                r["vias"].append(dict(net=net, x=round(q[0], 4), y=round(q[1], 4), d=vd, drill=vdr))
                lab = "stub%d cut %s%s" % (si, cut, "".join(" %s%d" % (x[0], x[4]) for x in pl if x[0] == "octi"))
                if cut == "route":
                    hint = (q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2) if o is None else (
                        min(q[0], o[0]) - 2, min(q[1], o[1]) - 2, max(q[0], o[0]) + 2, max(q[1], o[1]) + 2)
                    try:
                        ok = X.connect(R, r, net, w, hint, X.Work(), lambda s: None)
                    except Exception:            # noqa: BLE001
                        ok = False
                    if not ok:
                        continue
                yield lab, r


def head_variants(R, route, mv):
    """a net that gets its first via here: stub + via, then the exact engine joins the via island to the rest"""
    net, q = mv["net"], tuple(mv["new"])
    pad = mv.get("pad")
    if pad is None:
        pad = min(smd_pads(R, net), key=lambda pp: _d((pp["X"], pp["Y"]), q))
    w = X.net_width(R, route, net)
    padL = R.g.layers[min(pad["layers"])]
    for si, st in enumerate(stub_paths(pad, q)):
        r = copy.deepcopy(route)
        r["segments"] += _segs(net, padL, w, st)
        r["vias"].append(dict(net=net, x=round(q[0], 4), y=round(q[1], 4), d=R.VIA_D, drill=R.VIA_DRILL))
        yield "head stub%d (unjoined)" % si, copy.deepcopy(r)
        if not mv.get("join", True):
            continue
        try:
            ok = X.connect(R, r, net, w, (q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3), X.Work(), lambda s: None)
        except Exception:                        # noqa: BLE001
            ok = False
        if ok:
            yield "head stub%d joined" % si, r


def _changed_box(r0, r1, net, grow=1.0):
    """bbox of the net copper that differs between r0 and r1 (+ grow)"""
    def items(r):
        return {("s", s["layer"], tuple(s["a"]), tuple(s["b"])) for s in r["segments"] if s["net"] == net} |             {("v", v["x"], v["y"]) for v in r["vias"] if v["net"] == net}
    d = items(r0) ^ items(r1)
    xs, ys = [], []
    for it in d:
        if it[0] == "s":
            xs += [it[2][0], it[3][0]]; ys += [it[2][1], it[3][1]]
        else:
            xs.append(it[1]); ys.append(it[2])
    if not xs:
        return None
    return (min(xs) - grow, min(ys) - grow, max(xs) + grow, max(ys) + grow)


def local_viol(R, route, nets, box):
    """geomcheck violations involving nets, on the copper whose extent meets box (pads: all)"""
    if box is None:
        return []
    B = shapely.box(*box)

    def meets(g):
        return B.intersects(g)
    sub = dict(segments=[s for s in route["segments"]
                         if meets(LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"]))],
               vias=[v for v in route["vias"] if meets(Point(v["x"], v["y"]))])
    return [v for v in geomcheck.check(R, sub) if (v[0] in nets or v[1] in nets) and
            box[0] - 0.5 <= v[3] <= box[2] + 0.5 and box[1] - 0.5 <= v[4] <= box[3] + 0.5]


def n_skew(r, r0, net):
    """new segments of net (not in r0) that are not octilinear (0 / 45 / 90 degrees)"""
    old = {(tuple(s["a"]), tuple(s["b"])) for s in r0["segments"] if s["net"] == net}
    k = 0
    for s in r["segments"]:
        if s["net"] != net or (tuple(s["a"]), tuple(s["b"])) in old:
            continue
        dx, dy = abs(s["b"][0] - s["a"][0]), abs(s["b"][1] - s["a"][1])
        if min(dx, dy) > 2e-3 and abs(dx - dy) > 2e-3:
            k += 1
    return k


def _best(R, cur, mv, cuts, pending):
    net = mv["net"]
    i0 = n_islands(R, cur, net)
    best, n = None, 0
    gen = move_variants(R, cur, mv, cuts) if mv.get("old") is not None else head_variants(R, cur, mv)
    for lab, r in gen:
        n += 1
        vi = local_viol(R, r, {net}, _changed_box(cur, r, net))
        hard = [v for v in vi if not ({v[0], v[1]} & pending)]
        isl = n_islands(R, r, net)
        ln = sum(_d(s["a"], s["b"]) for s in r["segments"] if s["net"] == net)
        key = (len(hard) + max(0, isl - i0), isl, len(vi), n_skew(r, cur, net), ln)
        if best is None or key < best[0]:
            best = (key, lab, r, vi)
    return best, n, i0


def shift(R, route, moves, snap=0.0, cuts=(0, 1, 2, 3, "route"), log=print, settle=2):
    """apply the moves in order, each with its best exact variant (violations against nets still to be moved are
    counted last); then up to `settle` passes re-lay every moved net that still has a violation (its via kept where
    it is).  -> (route, report lines, total bad)"""
    cur = copy.deepcopy(route)
    rep = []
    todo = [m["net"] for m in moves]
    placed = {}
    for k, mv in enumerate(moves):
        net = mv["net"]
        q = tuple(mv["new"])
        if snap > 0:
            sq, sl = snap_site(R, cur, net, q, snap)
            if sq is None:
                rep.append("%s: no legal via centre within %.3f of %s (best slack %s)" % (net, snap, _r(q), sl))
            else:
                if _d(sq, q) > TOL:
                    rep.append("%s: target %s snapped to %s (slack %.3f)" % (net, _r(q), sq, sl))
                q = sq
        mv = dict(mv, new=q)
        best, n, i0 = _best(R, cur, mv, cuts, set(todo[k + 1:]))
        if best is None:
            rep.append("%s -> %s: no variant" % (net, _r(q)))
            continue
        key, lab, r, vi = best
        rep.append("%s -> %s: %d variants, best [%s] viol %d islands %d -> %d, length %.2f%s" % (
            net, _r(q), n, lab, len(vi), i0, key[1], key[4],
            "" if not vi else " | " + "; ".join("%s/%s %s (%.3f,%.3f) %.3f" % v[:6] for v in vi[:4])))
        cur = r
        placed[net] = q
    moved = set(placed)
    for it in range(settle):
        allv = local_viol(R, cur, moved, (min(p[0] for p in placed.values()) - 3, min(p[1] for p in placed.values()) - 3,
                                          max(p[0] for p in placed.values()) + 3,
                                          max(p[1] for p in placed.values()) + 3)) if placed else []
        bad = sorted({n for v in allv for n in v[:2] if n in moved})
        if not bad:
            break
        for net in bad:
            mv = dict(net=net, old=placed[net], new=placed[net])
            b, n, i0 = _best(R, cur, mv, cuts, set())
            if b is None:
                continue
            key, lab, r, vi = b
            v_now = local_viol(R, cur, {net}, _changed_box(cur, r, net))
            if (len(vi), key[1]) < (len(v_now), n_islands(R, cur, net)):
                rep.append("settle %d %s: [%s] viol %d -> %d" % (it + 1, net, lab, len(v_now), len(vi)))
                cur = r
    fin = local_viol(R, cur, moved, None if not placed else (
        min(p[0] for p in placed.values()) - 3, min(p[1] for p in placed.values()) - 3,
        max(p[0] for p in placed.values()) + 3, max(p[1] for p in placed.values()) + 3))
    return cur, rep, len(fin)


def slot_moves(R, route, nets, end, head_pad=None):
    """A takes B's via slot, B takes C's, ..., the last net takes `end`.  Order: the last move first (its slot is
    free), so every taken slot is empty when it is taken.  The vias are each net's via nearest its SMD pad."""
    def via_near_pad(n):
        ks = net_vias(route, n)
        if not ks:
            return None
        pads = smd_pads(R, n)
        k = min(ks, key=lambda k: min(_d((route["vias"][k]["x"], route["vias"][k]["y"]), (p["X"], p["Y"])) for p in pads))
        return (route["vias"][k]["x"], route["vias"][k]["y"])
    olds = [via_near_pad(n) for n in nets]
    targets = olds[1:] + [tuple(end)]
    moves = []
    for k in range(len(nets) - 1, -1, -1):
        moves.append(dict(net=nets[k], old=olds[k], new=targets[k], pad=head_pad if k == 0 else None))
    return moves
