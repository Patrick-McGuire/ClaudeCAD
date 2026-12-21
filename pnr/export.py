"""export.py - router state -> route.json (exact segments and vias in board mm).

Each consecutive pair of path cells on one layer that are 8-neighbours is a unit segment between the cells'
exported points (lattice centre, or the projection onto the exact pad exit line for corridor cells).  Unit segments
are merged into maximal straight runs (collinear degree-2 chains).  Signal terminals get a short in-pad segment to
the exact pad centre, so every track visibly starts at the centre.  Vias are through vias of the setup size.

route.json: {"segments": [{"net", "layer", "w", "a": [x, y], "b": [x, y]}], "vias": [{"net", "x", "y", "d", "drill"}]}
"""
import json, math, os, collections
from router import SUB


def r5(v):
    return round(v, 5)


def export(R):
    g = R.g
    segs, vias = [], []
    esc = getattr(R, "escape", None) or {}
    exy = getattr(R, "esc_xy", None) or {}
    for net, cells in R.paths.items():
        real = net.split(SUB)[0]
        w = R.real_w(net) if hasattr(R, "real_w") else R.width[net]
        if net in esc:
            # exact escape stub (Router pad_escape): its own exact geometry, not the lattice cells
            e = esc[net]
            for a, b in zip(e["pts"], e["pts"][1:]):
                segs.append(dict(net=real, layer=g.layers[e["layer"]], w=w, a=[r5(a[0]), r5(a[1])], b=[r5(b[0]), r5(b[1])]))
            vias.append(dict(net=real, x=r5(e["via"][0]), y=r5(e["via"][1]), d=e.get("d", R.VIA_D),
                              drill=e.get("drill", R.VIA_DRILL)))
            continue
        edges = {}     # layer -> set of (pa, pb)
        for a, b in zip(cells, cells[1:]):
            if a[0] == b[0] and abs(a[1] - b[1]) <= 1 and abs(a[2] - b[2]) <= 1 and (a[1], a[2]) != (b[1], b[2]):
                pa = R.point(net, *a)[:2]; pb = R.point(net, *b)[:2]
                pa = (r5(pa[0]), r5(pa[1])); pb = (r5(pb[0]), r5(pb[1]))
                if pa != pb:
                    edges.setdefault(a[0], set()).add((min(pa, pb), max(pa, pb)))
        # the grid model calls two 8-adjacent cells of a net connected even when they are not consecutive in the
        # path list (a piece ending next to another piece).  KiCad needs an endpoint join: every path end that touches
        # another cell of the net on its layer gets the unit segment to it.
        deg = collections.Counter()
        cons = set()
        for a, b in zip(cells, cells[1:]):
            if a[0] == b[0] and abs(a[1] - b[1]) <= 1 and abs(a[2] - b[2]) <= 1 and (a[1], a[2]) != (b[1], b[2]):
                deg[tuple(a)] += 1; deg[tuple(b)] += 1; cons.add((tuple(a), tuple(b))); cons.add((tuple(b), tuple(a)))
        cset = set(map(tuple, cells))
        vset = set(map(tuple, R.vias.get(net, [])))
        par = {c: c for c in cset}

        def fnd(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        for a, b in cons:
            par[fnd(a)] = fnd(b)
        byij = collections.defaultdict(list)
        for c in cset:
            byij[(c[1], c[2])].append(c)
        for ij in vset:
            cs = byij.get(ij, [])
            for q in cs[1:]:
                par[fnd(q)] = fnd(cs[0])
        for c in sorted(cset):
            if deg[c] > 1:
                continue
            l, i, j = c
            for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                q = (l, i + di, j + dj)
                if q in cset and fnd(q) != fnd(c):       # another piece: join them at this end
                    pa = R.point(net, *c)[:2]; pb = R.point(net, *q)[:2]
                    pa = (r5(pa[0]), r5(pa[1])); pb = (r5(pb[0]), r5(pb[1]))
                    if pa != pb:
                        edges.setdefault(l, set()).add((min(pa, pb), max(pa, pb)))
                    par[fnd(q)] = fnd(c)
        # in-pad segments from the terminal cell to the exact pad centre (signal nets)
        if True:
            on = set(map(tuple, cells))
            for (L, I, J, pid) in R.term.get(net, []):
                if pid < 0 or (net, pid) in getattr(R, "term_moved", ()):
                    continue          # (a moved terminal: the track ends in the pad copper, no piece to the centre)
                p = g.pads[pid]
                for l, i, j in zip(L.tolist(), I.tolist(), J.tolist()):
                    if (l, i, j) in on:
                        pa = R.point(net, l, i, j)[:2]; pa = (r5(pa[0]), r5(pa[1]))
                        pc = (r5(p["X"]), r5(p["Y"]))
                        if pa != pc and math.hypot(pa[0] - pc[0], pa[1] - pc[1]) > 1e-4:
                            edges.setdefault(l, set()).add((min(pa, pc), max(pa, pc)))
                        break
        stops = {(r5(exy.get((real, i, j), R.g.xy(i, j))[0]), r5(exy.get((real, i, j), R.g.xy(i, j))[1]))
                 for (i, j) in R.vias.get(net, [])}
        for l, es in edges.items():
            for a, b in merge(es, stops):
                segs.append(dict(net=real, layer=g.layers[l], w=w, a=list(a), b=list(b)))
        for (i, j) in sorted(set(R.vias.get(net, []))):
            x, y = exy.get((real, i, j), g.xy(i, j))
            vias.append(dict(net=real, x=r5(x), y=r5(y), d=R.VIA_D, drill=R.VIA_DRILL))
    # shared vias (same net, same spot) once
    seen = set(); vv = []
    for v in vias:
        k = (v["net"], v["x"], v["y"])
        if k not in seen:
            seen.add(k); vv.append(v)
    return dict(segments=segs, vias=vv)


def merge(es, stops=()):
    """merge unit segments into maximal straight runs (never through a via position: a via must stay a segment end,
    or a later geometric pass may slide the run off it)."""
    adj = {}
    for a, b in es:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)

    def direc(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]; L = math.hypot(dx, dy)
        return (dx / L, dy / L)
    used = set(); out = []
    for a, b in es:
        if (a, b) in used:
            continue
        used.add((a, b))
        d = direc(a, b)
        # extend forward from b and backward from a while collinear and degree 2
        def extend(p, q, d):
            while len(adj[q]) == 2 and q not in stops:
                nxt = [r for r in adj[q] if r != p][0]
                e = (min(q, nxt), max(q, nxt))
                if e in used:
                    break
                d2 = direc(q, nxt)
                if abs(d2[0] - d[0]) > 1e-6 or abs(d2[1] - d[1]) > 1e-6:
                    break
                used.add(e); p, q = q, nxt
            return q
        end = extend(a, b, d)
        start = extend(b, a, (-d[0], -d[1]))
        out.append((start, end))
    return out


def save(R, fn):
    d = export(R)
    tmp = fn + ".tmp"
    json.dump(d, open(tmp, "w"), indent=0)
    os.replace(tmp, fn)
    return d
