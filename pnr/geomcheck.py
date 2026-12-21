"""geomcheck.py - exact clearance check of an exported route (route.json) against the board, before KiCad.

The router works on cell centres (plus margins); the exported copper is exact segments.  This finds every place
where the exported geometry breaks the setup rules, with shapely:
  track-track / track-via / via-via (other nets, same layer; vias on every layer) < clearance,
  track/via to other-net pads < clearance, tracks/vias in no-track / no-via rule areas, copper to the board edge.
Returns [(net_a, net_b, layer, x, y, gap)] so the router can mark the cells there and re-finish them.
"""
import shapely
import shapely.ops
from shapely.geometry import LineString, Point
from grid import mkpoly


PAD_ARC_ERR = 0.002


def _ae(p):
    """the pad's arc error: PAD_ARC_ERR, or its exact-shape value (pnr/kspace.py)."""
    return PAD_ARC_ERR if p.get("arc_err") is None else p["arc_err"]


def _dp_suffix(n):
    """KiCad's diff-pair net name rule (MatchDpSuffix): last character + / - or P / N -> (base, polarity)"""
    if n and n[-1] in "+-PN":
        return n[:-1], n[-1]
    return None, None


def pair_clearances(R):
    """setup "dp_gap_clearance" (I093, opt-in): KiCad 9 adds an implicit rule per net class whose diff-pair gap is below
    its clearance ("netclass 'X' (diff pair)"): between the two nets of one coupled pair (names differing only in a
    final + / - or P / N, both in that class) the clearance is the diff-pair gap (floored at the board minimum
    clearance).  Without the key (default) the pair keeps the class clearance as before.  Returns {frozenset((a, b)):
    clearance}, cached on R.  Only the exact checker uses it; the lattice kernels stay at the class clearance."""
    if getattr(R, "_dpclr", None) is not None:
        return R._dpclr
    out = {}
    if R.su.get("dp_gap_clearance"):
        bd = R.g.bd
        rules = bd.get("rules") or {}
        nc = rules.get("netclasses") or {}
        minclr = float(rules.get("min_clearance") or 0.0)
        by = {}
        for net, v in bd["nets"].items():
            cls = (v.get("cls") or "Default").split(",")[0]
            c = nc.get(cls) or {}
            gap, clr = float(c.get("dp_gap") or 0.0), float(c.get("clearance") or 0.0)
            if not (0 < gap < clr - 1e-9):
                continue
            base, pol = _dp_suffix(net)
            if base is not None:
                by.setdefault((cls, base), {})[pol] = net
        for (cls, base), d in by.items():
            for a, b in (("+", "-"), ("P", "N")):
                if a in d and b in d:
                    out[frozenset((d[a], d[b]))] = max(float(nc[cls]["dp_gap"]), minclr)
    R._dpclr = out
    return out


def check(R, route, eps=None):
    if eps is None:
        # setup "drc_epsilon" (I093, opt-in): KiCad's DRC tolerance (ADVANCED_CFG DRCEpsilon, 0.0005 mm: KiCad flags an
        # item only below clearance - 0.0005, measured on a scratch board); default 2e-4 as before
        eps = float(R.su.get("drc_epsilon", 2e-4))
    pc = pair_clearances(R)
    g = R.g
    CLR = R.CLR
    items = []          # (geom, net, layers(set of names), kind)
    for s in route["segments"]:
        a, b = tuple(s["a"]), tuple(s["b"])
        ln = LineString([a, b]) if a != b else Point(a)
        items.append((ln, s["net"], {s["layer"]}, "track", s["w"] / 2, R.clr(s["net"])))
    allL = set(g.layers)
    for v in route["vias"]:
        items.append((Point(v["x"], v["y"]), v["net"], allL, "via", v["d"] / 2, R.clr(v["net"])))
    n_cu = len(items)
    pad_of = []         # pad dict per pad item (index j - n_cu)
    tr = bool(getattr(R, "TRUE", False))      # setup true_rules: a pad's local clearance override replaces the classes
    fpx = bool(R.su.get("fp_exit_base_clr"))
    for p in g.pads:
        if p["kind"] == "npth":
            continue
        ls = {g.layers[l] for l in p["layers"]}
        if ls:
            # pad outlines are inscribed polygons (KiCad ERROR_INSIDE, 2 um): add that error to the clearance
            # (setup exact_space "kicad", pnr/kspace.py: the exact pad shape = core + radius, no tax where exact)
            if "core" in p:
                ae = PAD_ARC_ERR if p["arc_err"] is None else p["arc_err"]
                items.append((p["core"], p["net"], ls, "pad", p["core_r"], max(R.clr(p["net"]), p.get("cfl") or 0.0, p.get("mask_exp") or 0.0) + ae))
            else:
                items.append((p["poly"], p["net"], ls, "pad", 0.0, max(R.clr(p["net"]), p.get("cfl") or 0.0, p.get("mask_exp") or 0.0) + PAD_ARC_ERR))
            pad_of.append(p)
    # exact distances: centreline / centre / pad polygon geometry, minus the half widths (no buffer() polygons)
    rmax = max([it[4] for it in items] + [0.0])
    tree = shapely.STRtree([it[0] for it in items])
    out = []
    seen = set()
    for k in range(n_cu):
        G, net, ls, kind, r, cl = items[k]
        for j in tree.query(G, predicate="dwithin", distance=R.CLR_MAX + r + rmax + 0.5):
            if j == k:
                continue
            G2, net2, ls2, kind2, r2, cl2 = items[j]
            if net2 == net or not (ls & ls2):
                continue
            if j < n_cu and (j, k) in seen:
                continue
            seen.add((k, j))
            d = G.distance(G2) - r - r2
            lim = max(cl, cl2)
            ovr = tr and kind2 == "pad" and pad_of[j - n_cu].get("ovr") is not None
            if ovr:
                q = pad_of[j - n_cu]
                lim = max(q["ovr"], q.get("mask_exp") or 0.0) + _ae(q)
            if fpx and not ovr and kind == "track" and kind2 == "pad":
                # a pin exit: the track touches a pad of its own net on the same part -> base clearance to that part's
                # other pads (what KiCad accepts on fine-pitch parts with mixed classes; see PLAN Phase 6)
                q = pad_of[j - n_cu]
                if any(o["ref"] == q["ref"] and o["poly"].intersects(G) for o in R.g.pads if o["net"] == net):
                    lim = max(R.CLR, q.get("cfl") or 0.0, q.get("mask_exp") or 0.0) + _ae(q)
            if pc and not ovr:
                pv = pc.get(frozenset((net, net2)))
                if pv is not None:
                    if kind2 == "pad":
                        q = pad_of[j - n_cu]
                        lim = min(lim, max(pv, q.get("mask_exp") or 0.0) + _ae(q))
                    else:
                        lim = min(lim, pv)
            if d < lim - eps:
                pt = shapely.ops.nearest_points(G, G2)[0]
                out.append((net, net2, sorted(ls & ls2)[0], pt.x, pt.y, round(d, 4)))
    # via drills: other-net copper keeps hole clearance from the drill edge; drills keep hole-to-hole spacing
    drills = [(Point(v["x"], v["y"]), v["drill"] / 2, v["net"]) for v in route["vias"]]
    drills += [(Point(p["X"], p["Y"]), p["drill"] / 2, p["net"]) for p in g.pads if p["kind"] == "pth" and p["drill"] > 0]
    for (H, hr, hnet) in drills[:len(route["vias"])]:
        for j in tree.query(H, predicate="dwithin", distance=hr + R.HOLE_CLR + rmax):
            G2, net2, ls2, kind2, r2, cl2 = items[j]
            if net2 == hnet:
                continue
            d = H.distance(G2) - hr - r2
            if d < R.HOLE_CLR - eps:
                pt = shapely.ops.nearest_points(H, G2)[0]
                out.append((hnet, net2, sorted(ls2)[0], pt.x, pt.y, round(d, 4)))
    for a in range(len(route["vias"])):
        Ha, ra, na = drills[a]
        for b in range(len(drills)):
            if b == a or (b < len(route["vias"]) and b < a):
                continue
            Hb, rb, nb = drills[b]
            if nb == na and b < len(route["vias"]):
                continue
            d = Ha.distance(Hb) - ra - rb
            if d < R.H2H - eps and Ha.distance(Hb) > 1e-6:
                out.append((na, nb or "<hole>", g.layers[0], Ha.x, Ha.y, round(d, 4)))
    # NPTH holes: copper keeps hole clearance from the hole edge; via drills keep hole-to-hole spacing
    for h in g.holes:
        hr = h[2]
        H = g.hole_geom(h)
        for k in range(n_cu):
            G, net, ls, kind, r, cl = items[k]
            d = H.distance(G) - hr - r
            if d < R.HOLE_CLR - eps:
                pt = shapely.ops.nearest_points(G, H)[0]
                out.append((net, "<hole>", sorted(ls)[0], pt.x, pt.y, round(d, 4)))
    # solder mask openings: only their own net's copper may be exposed there
    for poly, l, allowed in getattr(R, "mask_keep", []):
        lname = g.layers[l]
        for k in range(n_cu):
            G, net, ls, kind, r, cl = items[k]
            if lname in ls and R.netid.get(net) != allowed and poly.distance(G) < r - eps:
                pt = shapely.ops.nearest_points(G, poly)[0]
                out.append((net, "<mask>", lname, pt.x, pt.y, 0.0))
    # edge and rule areas
    bnd = g.outline.boundary
    en = getattr(R, "edge_net", None) or {}       # per-net edge clearance overrides (pnr/crossfix.py)
    rules = [(mkpoly(z["outline"]), set(z["layers"]), z) for z in g.bd["zones"] if z.get("rule_area")]
    for k in range(n_cu):
        G, net, ls, kind, r, cl = items[k]
        d = bnd.distance(G) - r
        if d < en.get(net, R.EDGE) - eps or not g.outline.contains(G.centroid):
            pt = shapely.ops.nearest_points(G, bnd)[0]
            out.append((net, "<edge>", sorted(ls)[0], pt.x, pt.y, round(d, 4)))
        for poly, zl, z in rules:
            if poly is None or not (ls & zl):
                continue
            if ((kind == "track" and z.get("no_tracks")) or (kind == "via" and z.get("no_vias"))) and poly.distance(G) < r - eps:
                pt = shapely.ops.nearest_points(G, poly)[0]
                out.append((net, "<keepout>", sorted(ls & zl)[0], pt.x, pt.y, 0.0))
    return out
