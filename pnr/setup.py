"""setup.py <board.json> <setup.json> [overrides.json]

Derives the per-board routing setup from an extracted board (pnr/kicad/extract.py), with no board-specific code:

  layers     copper stack; each layer's role: "route" or "plane" (net), from the human zones: an inner layer whose
             zone(s) of one net fill >= PLANE_FRAC of the board area is that net's plane.  Outer layers always route.
  planes     net -> [plane layer names]
  clearance  max(board minimum, net-class clearances in use); hole / edge / hole-to-hole from the board rules
  via        the human board's dominant via (diameter, drill) when it meets the rules, else the Default class via
  widths     per net: the length-weighted dominant human width, else the net-class width; never below the board
             minimum and never above the net's smallest pad (no necking)
  step       routing grid pitch (0.1 or 0.127 mm), whichever puts more pad centres on the lattice
  grid_off   lattice offset that puts the most pad centres on cell centres

overrides.json (optional, per board) may set any top-level key, plus "widths" / "planes" entries to merge.
"""
import json, sys, math, collections, os
import numpy as np

PLANE_FRAC = 0.60
SPLIT_FRAC = 0.10
POUR_FRAC = 0.20          # pour-connected net: zones on routing layers fill >= this share of the board
PLANE_MAX_TRACK = 0.03     # share of the human track length above which an inner layer is a routing layer


def is_teardrop(z):
    """a KiCad teardrop zone ((attr (teardrop ...)), named "$teardrop_padvia$" / "$teardrop_track$"): a fillet KiCad
    generated for a human track or via.  Not a pour: strip.py removes it with the tracks and vias it belongs to."""
    return bool(z.get("teardrop")) or str(z.get("name") or "").startswith("$teardrop")


def drop_teardrops(bd):
    """bd with the teardrop zones removed (in place); returns the number removed."""
    n = len(bd["zones"])
    bd["zones"] = [z for z in bd["zones"] if not is_teardrop(z)]
    return n - len(bd["zones"])


def mixed_planes(d, su, log=print):
    """setup "mixed_planes": true (opt-in; research notes).  An inner ROUTING layer (the human
    routed > PLANE_MAX_TRACK of the track length on it) whose zones of ONE net fill >= PLANE_FRAC of the board is
    still that net's plane in the human design: a mixed signal + plane layer (test board AA In1.Cu: GND fills
    79% of the board with 6% of the tracks on the layer).  The layer stays a routing layer, and the net additionally
    counts it as a plane layer: its stub vias may land anywhere inside its zone there (the router's via_forbid is
    built from every plane layer of the net), and the fill model / PGN loop (which model every zone on every layer)
    re-join what the signal tracks on the layer cut off.  Returns a copy of su (unchanged when nothing applies)."""
    A = outline_area(d)
    names = [l["name"] for l in d["layers"]]
    inner = set(names[1:-1])
    cover = collections.defaultdict(float)
    for z in d["zones"]:
        if z["rule_area"] or not z.get("net") or is_teardrop(z):
            continue
        for l in z["layers"]:
            cover[(l, z["net"])] += (z.get("fill") or {}).get(l, {}).get("area", 0.0)
    add = sorted((l, n) for (l, n), a in cover.items()
                 if l in inner and l in su.get("route_layers", []) and a >= PLANE_FRAC * A and
                 l not in su.get("planes", {}).get(n, []))
    if not add:
        return su
    out = json.loads(json.dumps(su))
    for l, n in add:
        out.setdefault("planes", {}).setdefault(n, []).append(l)
        out.get("pour_nets", {}).pop(n, None)
        log("mixed plane: %s also a %s plane layer (routing layer; zone fill %.0f%% of the board)" % (
            l, n, 100 * cover[(l, n)] / A))
    return out


def poly_area(pts):
    a = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        a += x0 * y1 - x1 * y0
    return abs(a) / 2


def outline_area(d):
    return sum(poly_area(o["outer"]) - sum(poly_area(h) for h in o["holes"]) for o in d["outline"])


def seglen(t):
    return math.hypot(t["b"][0] - t["a"][0], t["b"][1] - t["a"][1])


def pad_minor(p):
    """the pad's narrow dimension (no-necking cap)."""
    return min(p["w"], p["h"])


def grid_choice(pads, steps=(0.1, 0.127)):
    """(step, offset) that puts the most pad centres on cell centres (within 0.005 mm), weighting each pad once."""
    best = None
    xs = np.array([p["x"] for p in pads]); ys = np.array([p["y"] for p in pads])
    for s in steps:
        for ox_src in range(min(len(xs), 400)):
            pass
        # offset candidates: the residues of pad coordinates mod s; pick the most common residue per axis
        def best_off(v):
            r = np.round(np.mod(v - s / 2, s), 4)
            r = np.where(r > s - 0.0025, 0.0, r)
            c = collections.Counter(np.round(r / 0.005).astype(int))
            k, n = c.most_common(1)[0]
            return k * 0.005, n
        ox, nx = best_off(xs); oy, ny = best_off(ys)
        score = (nx + ny) / (2 * len(xs))
        if best is None or score > best[0] + 0.02:
            best = (score, s, ox, oy)
    return dict(step=best[1], grid_off=[round(best[2], 4), round(best[3], 4)], on_grid=round(best[0], 3))


def derive(d, ov=None):
    ov = ov or {}
    A = outline_area(d)
    names = [l["name"] for l in d["layers"]]
    nL = len(names)
    # ---- plane inference
    cover = collections.defaultdict(float)          # (layer, net) -> filled area
    outline_cover = collections.defaultdict(float)
    for z in d["zones"]:
        if z["rule_area"] or not z.get("net") or is_teardrop(z):
            continue
        for l in z["layers"]:
            if l not in names:
                continue
            cover[(l, z["net"])] += z.get("fill", {}).get(l, {}).get("area", 0.0)
            outline_cover[(l, z["net"])] += z["area"] if len(z["layers"]) == 1 else z["area"]
    roles = {}
    planes = collections.defaultdict(list)
    trk = collections.Counter()
    for t in d["tracks"]:
        trk[t["layer"]] += seglen(t)
    ttot = sum(trk.values()) or 1.0
    for i, l in enumerate(names):
        roles[l] = "route"
        if i in (0, nL - 1):
            continue
        # the designer routed signals on it (mixed signal + pour layer): a routing layer whose pour is rebuilt
        # afterwards as extra copper; only a layer with (almost) no tracks is a pure plane
        if trk[l] / ttot > PLANE_MAX_TRACK:
            roles[l] = "route"
            continue
        cands = [(cover[(l, n)] or 0.0, n) for (ll, n) in cover if ll == l]
        if not cands:
            # no fill information (unfilled board): fall back to zone outline area
            cands = [(outline_cover[(l, n)], n) for (ll, n) in outline_cover if ll == l]
        # a plane layer: its zones together cover >= PLANE_FRAC of the board.  Split planes are allowed: every net
        # holding >= SPLIT_FRAC of the board on it is a plane net there (its vias connect only inside its region,
        # see router via_forbid); smaller islands' nets are routed as ordinary nets.
        if cands and sum(a for a, _ in cands) >= PLANE_FRAC * A:
            pn = sorted([n for a, n in cands if a >= SPLIT_FRAC * A], key=lambda n: -cover[(l, n)])
            if pn:
                roles[l] = "plane:" + ",".join(pn)
                for n in pn:
                    planes[n].append(l)
    for n, ls in (ov.get("planes") or {}).items():
        planes[n] = ls
        for l in ls:
            roles[l] = "plane:" + n
    for l, r in (ov.get("roles") or {}).items():
        roles[l] = r
    route_layers = [l for l in names if roles[l] == "route"]
    # pour nets: not a plane net, but poured over >= POUR_FRAC of the board on routing layers (2-layer GND, mixed
    # inner layers).  Their pads join the pour by thermal relief instead of a routed tree (KiCad feedback fixes
    # what the real fill leaves unconnected).
    pour = collections.defaultdict(float); pour_l = collections.defaultdict(set)
    for (l, n), a in cover.items():
        if l in route_layers and n not in planes:
            pour[n] += a; pour_l[n].add(l)
    pour_nets = {n: sorted(pour_l[n]) for n, a in pour.items() if a >= POUR_FRAC * A}
    pour_nets.update(ov.get("pour_nets") or {})
    for n in ov.get("no_pour", []):
        pour_nets.pop(n, None)

    # ---- rules
    R = d["rules"]
    nc = R["netclasses"]
    used_cls = collections.Counter(v["cls"] for v in d["nets"].values())
    def cls_of(net):
        c = d["nets"].get(net, {}).get("cls", "Default")
        # composite class names ("Default,Power") -> the first that exists
        for part in c.split(","):
            if part in nc:
                return part
        return "Default"
    parts = {p for c in used_cls for p in c.split(",")}
    clr_cls = [nc[c]["clearance"] for c in parts if c in nc and nc[c].get("clearance")]
    clearance = max([R["min_clearance"] or 0.0] + clr_cls + [0.1])
    # per-net-class clearance (KiCad: clearance(a, b) = max of the two classes).  When the classes in use differ by
    # >= 0.02 mm, the board clearance becomes the smallest one in use and the other nets get theirs in net_clearance
    # (the router widens their spacing; exact checks use the pair maximum).  Uniform boards: unchanged.
    def cls_clr(net):
        c = d["nets"].get(net, {}).get("cls", "Default") or "Default"
        v = [nc[q]["clearance"] for q in c.split(",") if q in nc and nc[q].get("clearance")]
        return max(v) if v else (dflt_clr or 0.0)
    dflt_clr = nc.get("Default", {}).get("clearance")
    ncl = {net: max(cls_clr(net), R["min_clearance"] or 0.0, 0.1) for net in d["nets"]}
    net_clearance = {}
    if ncl and max(ncl.values()) - min(ncl.values()) >= 0.02:
        clearance = min(ncl.values())
        net_clearance = {n: round(c, 4) for n, c in ncl.items() if c > clearance + 1e-6}
    hole_clr = max(R["hole_clearance"] or 0.0, 0.2 if not R["hole_clearance"] else 0.0)
    edge_clr = R["edge_clearance"] if R["edge_clearance"] and R["edge_clearance"] > 0 else 0.3
    # ---- via
    vc = collections.Counter((v["d"], v["drill"]) for v in d["vias"] if v.get("type", 3) in (3, 0))
    dflt = nc.get("Default", {})
    via = None
    for (vd, vdr), _ in vc.most_common():
        if vd >= (R["min_via"] or 0) - 1e-6 and (vd - vdr) / 2 >= (R["min_annular"] or 0) - 1e-6 and vdr >= (R["min_through_hole"] or 0) - 1e-6:
            via = [vd, vdr]; break
    if via is None:
        via = [dflt.get("via_d") or 0.6, dflt.get("via_drill") or 0.3]
    # ---- widths
    minpad = {}
    for f in d["fps"].values():
        for p in f["pads"]:
            if p["net"] and p["kind"] != "npth":
                minpad[p["net"]] = min(minpad.get(p["net"], 99.0), pad_minor(p))
    wl = collections.defaultdict(lambda: collections.Counter())
    for t in d["tracks"]:
        if t["net"]:
            wl[t["net"]][t["w"]] += seglen(t)
    min_track = max(R["min_track"] or 0.0, 0.0)
    # fine-pitch exits: a track leaving a pin along its axis passes its row neighbours at
    # (pitch - neighbour half width - w/2); it must keep max(class clearance of both nets) there, so w is capped at
    # 2 * (pitch - nb/2 - clr) (never below the board minimum track).  The human does the same (test board S RP2040
    # 0.4 mm pitch: 0.16 tracks on 0.2 pads, class 0.23)
    wfit = {}
    pad_wcap = {}       # plane / pour nets: only the stub of the tight pin narrows (the net keeps its width)
    for ref, f in d["fps"].items():
        ps = [p for p in f["pads"] if p["kind"] != "npth" and p["net"]]
        for p in ps:
            lx = p["w"] >= 1.2 * p["h"]; ly = p["h"] >= 1.2 * p["w"]
            if not (lx or ly):
                continue
            best = None
            for q in ps:
                if q is p or q["net"] == p["net"]:
                    continue
                if lx and abs(q["x"] - p["x"]) < 0.05 and 0 < abs(q["y"] - p["y"]) <= 0.8:
                    gap = abs(q["y"] - p["y"]) - min(q["w"], q["h"]) / 2
                elif ly and abs(q["y"] - p["y"]) < 0.05 and 0 < abs(q["x"] - p["x"]) <= 0.8:
                    gap = abs(q["x"] - p["x"]) - min(q["w"], q["h"]) / 2
                else:
                    continue
                c = max(ncl.get(p["net"], clearance), ncl.get(q["net"], clearance))
                wf = 2 * (gap - c) - 0.01
                best = wf if best is None else min(best, wf)
            if best is not None:
                wfit[p["net"]] = min(wfit.get(p["net"], 9.0), best)
                pad_wcap["%s.%s" % (ref, p["num"])] = max(math.floor(best * 200) / 200, min_track)
    widths = {}
    for net in d["nets"]:
        if wl.get(net):
            w = wl[net].most_common(1)[0][0]
        else:
            w = nc.get(cls_of(net), {}).get("track") or dflt.get("track") or 0.2
        w = min(w, minpad.get(net, w))
        if net in wfit and wfit[net] < w and net not in planes and net not in pour_nets:
            w = max(math.floor(wfit[net] * 200) / 200, min_track)     # 0.005 steps, >= board minimum
        w = max(w, min_track, 0.1 if min_track < 0.1 else min_track)
        widths[net] = round(w, 4)
    widths.update(ov.get("widths") or {})
    # default (minimum) width actually used by signals
    sig = [w for n, w in widths.items() if n not in planes]
    default_w = round(min(sig) if sig else 0.2, 4)
    # ---- grid
    pads = [p for f in d["fps"].values() for p in f["pads"] if p["net"] and p["kind"] != "npth"]
    g = grid_choice(pads) if pads else dict(step=0.1, grid_off=[0, 0], on_grid=0)
    out = dict(board=os.path.basename(d["src"]), area=round(A, 2), layers=names, roles=roles, route_layers=route_layers,
               planes=dict(planes), pour_nets=pour_nets, clearance=round(clearance, 4), hole_clearance=round(hole_clr, 4),
               edge_clearance=round(edge_clr, 4), hole_to_hole=max(R.get("min_hole_to_hole") or 0.25, 0.25),
               via=via, default_w=default_w, widths=widths, net_clearance=net_clearance, pad_wcap=pad_wcap, **g)
    for k in ("step", "grid_off", "clearance", "via", "edge_clearance", "hole_clearance", "default_w"):
        if k in ov:
            out[k] = ov[k]
    return out


if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    ov = json.load(open(sys.argv[3])) if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else None
    s = derive(d, ov)
    tmp = sys.argv[2] + ".tmp"
    json.dump(s, open(tmp, "w"), indent=1)
    os.replace(tmp, sys.argv[2])
    print("%s: %s planes=%s clr=%.3f via=%s step=%.3f on_grid=%.2f route=%s" % (
        s["board"], len(s["layers"]), s["planes"], s["clearance"], s["via"], s["step"], s["on_grid"], s["route_layers"]))
