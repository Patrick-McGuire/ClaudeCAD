"""rpmetric.py - return-path metric per board (ideas100 I064).

  python rpmetric.py human <board> <fills.json> [--out m.json]                 human copper (runs/extract/<board>.json)
  python rpmetric.py route <board> <route.json> <fills.json> [--out m.json]    tool copper (route.json format)

Fills must be real KiCad fills of exactly that copper (kfills.py: the human board refilled; for tool copper the board
that checkpoint.kicad_judge applied and filled).  Nothing about the planes is assumed.

Fast nets = compute.classify classes high-speed / diff-pair / clock-crystal / rf (compute.HS), minus ground / power /
plane nets.  Reference candidates ("planes") = ground / power-rail / setup plane nets with a fill, or any net whose
fill totals >= 25 mm2 (small per-net zones, e.g. one test board's, are not planes).
Per fast net:
  reference net   the plane net (any net with a zone fill) whose fill on a layer adjacent (stack order) to the track's
                  layer lies under the most of the net's length; one reference net per fast net
  under-ref       a track point is "over its reference" when the reference fill on an adjacent layer, eroded by
                  BAND x w, contains it (no gap or split within BAND x w of the centreline; BAND = 1.5 so the band is
                  3 w wide)
  ref_mm / other_mm / none_mm   length over the reference / over another net's plane (eroded the same) / over nothing
  gaps            interior crossings: a run off the reference (> 0.05 mm) with reference coverage at both ends, per
                  (net, layer) after merging the net's centrelines (plane slot or split crossings)
  layer changes   a via of the net whose connected layers (tracks ending at it, pads under it) have no common
                  reference layer (reference fill within 1 mm of the via on an adjacent layer); it needs a return via:
                  a via / through-hole pad of the reference net within STITCH_GAP (1.0 mm) edge to edge that spans
                  both reference layers.  missing = layer changes without one.
  ref_switch      a via onto a layer with no reference of the net's reference net nearby (the return current must
                  change net, e.g. GND -> +3V3 plane: needs a decoupling cap, not a stitching via; counted apart)
Totals: hs_len, ref_cover = ref_mm / hs_len, other_mm, none_mm, gaps, layer_changes, missing_stitch, ref_switch.
"""
import argparse, collections, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

import shapely  # noqa: E402
from shapely.geometry import LineString, Point, Polygon  # noqa: E402
from shapely.ops import unary_union, linemerge  # noqa: E402
import compute  # noqa: E402

BAND = 1.5
STITCH_GAP = 1.0
VIA_REF_R = 1.0
MIN_GAP = 0.05
PLANE_MM2 = 25.0


def fill_geoms(fills):
    """{layer: {net: geometry}}"""
    out = collections.defaultdict(dict)
    for lay, nets in fills.items():
        for n, polys in nets.items():
            ps = [Polygon(o, [h for h in hs if len(h) >= 3]).buffer(0) for o, hs in polys if len(o) >= 3]
            if ps:
                g = unary_union(ps)
                shapely.prepare(g)
                out[lay][n] = g
    return out


def copper_from_board(bd):
    segs = [dict(net=t["net"], layer=t["layer"], w=t["w"], a=t["a"], b=t["b"]) for t in bd["tracks"]]
    for a in bd.get("arcs", []):
        for p, q in ((a["a"], a["m"]), (a["m"], a["b"])):
            segs.append(dict(net=a["net"], layer=a["layer"], w=a["w"], a=p, b=q))
    return segs, [dict(v) for v in bd["vias"]]


class Board:
    def __init__(self, bd, setup=None):
        self.bd = bd
        self.layers = [l["name"] for l in bd["layers"]]
        self.classes, self.partner = compute.classify(bd)
        su = setup or {}
        self.planes = set((su.get("planes") or {}).keys()) | {n for n, c in self.classes.items() if "ground" in c}
        self.pads = collections.defaultdict(list)          # net -> pads
        for ref, f in bd["fps"].items():
            for p in f["pads"]:
                if p["net"] and p["kind"] != "npth":
                    self.pads[p["net"]].append(p)

    def fast_nets(self, segs, FG=None):
        """compute.HS class nets that are not ground / power / plane nets (zone nets are allowed: some boards, e.g.
        some test boards, put a small zone on almost every net) and own no large fill (>= PLANE_MM2)."""
        have = {s["net"] for s in segs if s["net"]}
        big = set(self.ref_nets(FG)) if FG is not None else set()
        return sorted(n for n in have if compute.HS & set(self.classes.get(n, [])) and n not in self.planes
                      and not {"ground", "power-rail"} & set(self.classes.get(n, [])) and n not in big)

    def ref_nets(self, FG):
        """reference-plane candidates: ground / power-rail / setup plane nets with fill, or any net whose fill
        totals >= PLANE_MM2."""
        area = collections.Counter()
        for lay, d in FG.items():
            for n, g in d.items():
                area[n] += g.area
        return sorted(n for n in area if n in self.planes or {"ground", "power-rail"} & set(self.classes.get(n, []))
                      or area[n] >= PLANE_MM2)

    def adj(self, layer):
        i = self.layers.index(layer)
        return [self.layers[j] for j in (i - 1, i + 1) if 0 <= j < len(self.layers)]


def _span(v, layers):
    t, b = v.get("top", layers[0]), v.get("bot", layers[-1])
    if t not in layers or b not in layers:
        return set(layers)
    i, j = sorted((layers.index(t), layers.index(b)))
    return set(layers[i:j + 1])


def measure(B, segs, vias, FG, nets=None, detail=False):
    """FG: fill_geoms(fills)."""
    plane_nets = B.ref_nets(FG)
    nets = nets if nets is not None else B.fast_nets(segs, FG)
    ero = {}

    def eroded(lay, n, w):
        k = (lay, n, round(w, 4))
        if k not in ero:
            g = FG.get(lay, {}).get(n)
            if g is not None:
                g = g.buffer(-BAND * w)
                if g.is_empty:
                    g = None
                else:
                    shapely.prepare(g)
            ero[k] = g
        return ero[k]

    bynet = collections.defaultdict(list)
    for s in segs:
        if s["net"] in nets and math.dist(s["a"], s["b"]) > 1e-6:
            bynet[s["net"]].append(s)
    vbynet = collections.defaultdict(list)
    for v in vias:
        vbynet[v["net"]].append(v)
    tot = collections.Counter()
    per = {}
    examples = collections.defaultdict(list)
    needs = []
    for n in nets:
        ss = bynet.get(n, [])
        if not ss:
            continue
        L = sum(math.dist(s["a"], s["b"]) for s in ss)
        # reference net: most covered length
        best, bcov = None, 0.0
        for r in plane_nets:
            c = 0.0
            for s in ss:
                gs = [eroded(l, r, s["w"]) for l in B.adj(s["layer"])]
                gs = [g for g in gs if g is not None]
                if gs:
                    ln = LineString([s["a"], s["b"]])
                    c += unary_union([ln.intersection(g) for g in gs]).length
            key = (c, "ground" in B.classes.get(r, []), r)
            if best is None or key > (bcov, "ground" in B.classes.get(best, []), best):
                best, bcov = r, c
        if best is not None and bcov <= 0:
            best = None
        ref_mm = other_mm = 0.0
        gaps = 0
        bylayer = collections.defaultdict(list)
        for s in ss:
            bylayer[(s["layer"], s["w"])].append(s)
        for (lay, w), group in bylayer.items():
            ml = linemerge([LineString([s["a"], s["b"]]) for s in group])
            refg = [eroded(l, best, w) for l in B.adj(lay)] if best else []
            refg = unary_union([g for g in refg if g is not None]) if any(g is not None for g in refg) else None
            othg = [eroded(l, r, w) for l in B.adj(lay) for r in plane_nets if r != best]
            othg = [g for g in othg if g is not None]
            othg = unary_union(othg) if othg else None
            for line in getattr(ml, "geoms", [ml]):
                on = line.intersection(refg) if refg is not None else LineString()
                ref_mm += on.length
                off = line.difference(refg) if refg is not None else line
                if othg is not None and not off.is_empty:
                    other_mm += off.intersection(othg).length
                if refg is None or on.is_empty or off.is_empty:
                    continue
                for pc in getattr(off, "geoms", [off]):
                    if pc.length <= MIN_GAP or pc.geom_type != "LineString":
                        continue
                    c0, c1 = Point(pc.coords[0]), Point(pc.coords[-1])
                    if on.distance(c0) < 1e-3 and on.distance(c1) < 1e-3:
                        gaps += 1
                        if len(examples["gap"]) < 40:
                            examples["gap"].append((n, lay, [round(c0.x, 2), round(c0.y, 2)], round(pc.length, 2)))
        # layer changes
        lc = miss = sw = 0
        if best is not None:
            for v in vbynet.get(n, []):
                p = (v["x"], v["y"])
                r_ = v["d"] / 2 + 1e-3
                ls = {s["layer"] for s in ss if math.dist(s["a"], p) <= r_ or math.dist(s["b"], p) <= r_}
                P = Point(p)
                for pd in B.pads.get(n, []):
                    if math.dist((pd["x"], pd["y"]), p) < max(pd["w"], pd["h"]) / 2 + 0.01:
                        ls |= set(l for l in pd["layers"] if l in B.layers)
                if len(ls) < 2:
                    continue
                disc = P.buffer(VIA_REF_R)
                refs = []
                for l in sorted(ls):
                    rl = {a for a in B.adj(l) if FG.get(a, {}).get(best) is not None and FG[a][best].intersects(disc)}
                    refs.append(rl)
                if any(not r for r in refs):
                    if any(refs):
                        sw += 1             # onto a layer with no reference of the same net (return changes net)
                    continue
                if set.intersection(*refs):
                    continue
                lc += 1
                need = set().union(*refs)
                ok = False
                for rv in vbynet.get(best, []):
                    if math.dist((rv["x"], rv["y"]), p) <= STITCH_GAP + v["d"] / 2 + rv["d"] / 2 and need <= _span(rv, B.layers):
                        ok = True; break
                if not ok:
                    for pd in B.pads.get(best, []):
                        if pd["kind"] in ("pth", "conn") or len(pd["layers"]) > 2:
                            if need <= set(pd["layers"]) and Point(pd["x"], pd["y"]).distance(P) <= STITCH_GAP + v["d"] / 2 + max(pd["w"], pd["h"]) / 2:
                                ok = True; break
                if not ok:
                    miss += 1
                    needs.append(dict(net=n, ref=best, x=p[0], y=p[1], d=v["d"], layers=sorted(need)))
                    if len(examples["stitch"]) < 40:
                        examples["stitch"].append((n, [round(p[0], 2), round(p[1], 2)], sorted(need)))
        per[n] = dict(ref=best, len=round(L, 2), ref_mm=round(ref_mm, 2), other_mm=round(other_mm, 2),
                      none_mm=round(max(L - ref_mm - other_mm, 0), 2), gaps=gaps, layer_changes=lc, missing_stitch=miss, ref_switch=sw)
        tot["hs_len"] += L; tot["ref_mm"] += ref_mm; tot["other_mm"] += other_mm; tot["gaps"] += gaps
        tot["layer_changes"] += lc; tot["missing_stitch"] += miss; tot["ref_switch"] += sw; tot["nets"] += 1
    out = dict(nets=tot["nets"], hs_len=round(tot["hs_len"], 1), ref_mm=round(tot["ref_mm"], 1),
               ref_cover=round(tot["ref_mm"] / tot["hs_len"], 4) if tot["hs_len"] else None,
               off_ref_mm=round(tot["hs_len"] - tot["ref_mm"], 1), other_mm=round(tot["other_mm"], 1),
               gaps=tot["gaps"], layer_changes=tot["layer_changes"], missing_stitch=tot["missing_stitch"], ref_switch=tot["ref_switch"],
               plane_layers={l: sorted(d) for l, d in FG.items()})
    out["needs"] = needs
    if detail:
        out["per_net"] = per
        out["examples"] = dict(examples)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["human", "route"])
    ap.add_argument("board")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--setup")
    a = ap.parse_args()
    bd = json.load(open(paths.extract_json(a.board)))
    su = json.load(open(a.setup)) if a.setup else None
    B = Board(bd, su)
    if a.kind == "human":
        segs, vias = copper_from_board(bd)
        fills = json.load(open(a.files[0]))
    else:
        r = json.load(open(a.files[0]))
        segs, vias = r["segments"], r["vias"]
        fills = json.load(open(a.files[1]))
    m = measure(B, segs, vias, fill_geoms(fills), detail=True)
    m["board"], m["kind"] = a.board, a.kind
    if a.out:
        json.dump(m, open(a.out, "w"), indent=1)
    print("%s %s: fast nets %d, %.0f mm, ref cover %s, off-ref %.1f mm (other plane %.1f), gaps %d, layer changes %d, missing stitch %d, ref switch %d" % (
        a.board, a.kind, m["nets"], m["hs_len"], m["ref_cover"], m["off_ref_mm"], m["other_mm"], m["gaps"],
        m["layer_changes"], m["missing_stitch"], m["ref_switch"]))


if __name__ == "__main__":
    main()
