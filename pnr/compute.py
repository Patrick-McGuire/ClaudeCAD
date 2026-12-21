"""compute.py <board.json> <metrics.json> [--drc drc.json] [--setup setup.json] [--human-drc drc.json]

Routing metrics measured from an exported KiCad board (pnr/kicad/extract.py), never from the
router's grid.  Same code for the human board and the tool board, so the comparison is like for like.

Implemented (v1): net classification (sec. 1), legality from KiCad DRC (2), global efficiency (3), power bottleneck /
IPC-2152 capacity / DC drop estimate (4), diff-pair length mismatch (6), DFM clearance squeeze, edge distance and
via-in-pad (7), aesthetics: bends/m, jogs, acute corners, non-octilinear share, pad-entry aim (8).
Every guess (current estimates) is listed under "assumptions".
v2 (2026-11-22, research notes section 3): via split pour / signal and vias per power pad (M1), via
hops (M2), power trunk width (M3), diff-pair coupled length / gap (M4), return path with --fills (M5), new KiCad
warnings vs human (M6), corner census (M7), pad-entry style (M8), at-limit share (M9), per-net length (M10), edge
copper (M11), and the combined score quality_score() (Q, lower is better).  Existing keys are unchanged.
"""
import sys, os, re, json, math, collections, argparse
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- classification
R_GND = re.compile(r"(^|[/_\-])(A|P|D|S)?GND(\d|_|$)|(^|/)VSS|^0V$|EARTH", re.I)
R_SW = re.compile(r"(^|[/_\-])(SW|LX|PH|PHASE|VSW|BOOST_SW|BUCK_SW|SW_NODE)(\d|_|$)|_SW$|_LX$|VREG_LX", re.I)
R_FB = re.compile(r"(^|[/_\-])(FB|COMP|VSET|VFB|BUCK_FB|BUCK_CZ|ITH)(\d|_|$)", re.I)
R_PWR = re.compile(r"^\+|^-\d|VCC|VDD|VBAT|BATT|VIN|VBUS|VSYS|VOUT|V_IN|VPP|PWR|POWER|3V3|3\.3V|5V|12V|24V|1V1|1V8|2V5|"
                   r"VREG|AVDD|DVDD|IOVDD|VCORE|VM$|VMOT|MAIN\+|THRUSTER|PYRO|VPYRO|VBACKUP|V_BCKP|VREF_P", re.I)
R_DP = [(re.compile(r"(.*)(D\+|DP|D_P|DPLUS)(\d*)$", re.I), r"(.*)(D-|DM|D_N|D_M|DMINUS)(\d*)$"),
        (re.compile(r"(.*)_P$", re.I), r"(.*)_N$"), (re.compile(r"(.*)CAN_?H$", re.I), r"(.*)CAN_?L$"),
        (re.compile(r"(.*)(RS485_)?A$", re.I), r"(.*)(RS485_)?B$")]
R_HS = re.compile(r"USB|SDIO|QSPI|SD_|SDCLK|SD_CLK|CLK|SCK|SCLK|MISO|MOSI|COPI|CIPO|SPI|ETH|RMII|MII|LVDS|HDMI|MIPI|DDR|"
                  r"I2S|BCLK|LRCLK|PDM", re.I)
R_XTAL = re.compile(r"XIN|XOUT|XTAL|OSC|(^|/|-)XI($|_)|(^|/|-)XO($|_)|XOSC|32K|HSE|LSE", re.I)
R_RF = re.compile(r"ANT|(^|[/_\-])RF(\d|_|$)|RF_IN|RF_OUT|RFIO|LNA|_PA$", re.I)
R_ANA = re.compile(r"ADC|AIN|MIC|VREF|SENSE|ISNS|IMON|AN\d|ANALOG|HYDRO|PREAMP|CSA|THERM|NTC|AUDIO", re.I)
R_HV = re.compile(r"HV|MAINS|230V|120V|LINE|NEUTRAL|48V|60V", re.I)


def classify(bd):
    """net -> sorted list of classes; plus diff-pair partner map."""
    nets = [n for n in bd["nets"] if n and not n.startswith("unconnected")]
    pins = collections.defaultdict(list)            # net -> [(ref, pin name/function, value, fpid)]
    for ref, f in bd["fps"].items():
        for p in f["pads"]:
            if p["net"]:
                pins[p["net"]].append((ref, (p.get("pin_func") or "").upper(), f["value"].upper(), f["fpid"].upper()))
    cls = {}
    for n in nets:
        short = n.split("/")[-1]
        c = set()
        funcs = " ".join(pf for _, pf, _, _ in pins[n])
        if R_GND.search(short) or n == "GND":
            c.add("ground")
        elif R_SW.search(short) or re.search(r"\b(SW|LX|PH)\d*\b", funcs):
            c.add("switch-node")
        elif R_FB.search(short) or re.search(r"\bFB\b|\bCOMP\b", funcs):
            c.add("feedback")
        elif R_PWR.search(short) or (re.search(r"\b(VIN|VOUT|VCC|VDD\w*|VBUS|VBAT|IOVDD)\b", funcs) and len(pins[n]) >= 3):
            c.add("power-rail")
        if R_XTAL.search(short) or any(f_.startswith("CRYSTAL") or "XTAL" in f_ or "OSC" in f_ or ref.startswith("Y")
                                        for ref, _, _, f_ in pins[n]):
            if "ground" not in c and "power-rail" not in c:
                c.add("clock-crystal")
        if R_RF.search(short) and not c & {"ground", "power-rail"}:
            c.add("rf")
        if R_HS.search(short) and not c & {"ground", "power-rail"}:
            c.add("high-speed")
        if R_ANA.search(short) and not c & {"ground", "power-rail", "switch-node"}:
            c.add("analog-sensitive")
        if R_HV.search(short) and "ground" not in c:
            c.add("high-voltage")
        if not c:
            c.add("general-signal")
        cls[n] = c
    # diff pairs
    partner = {}
    byname = {n: n for n in nets}
    for n in nets:
        for rp, rn in R_DP:
            m = rp.match(n)
            if not m:
                continue
            base = m.group(1)
            for o in nets:
                if o != n and re.match(rn, o, re.I) and re.match(rn, o, re.I).group(1) == base:
                    if rp.pattern.endswith("A$") and not re.search(r"RS485|485", n, re.I):
                        continue
                    partner[n] = o; partner[o] = n
                    cls[n].add("diff-pair"); cls[o].add("diff-pair")
                    break
    ov = None
    return {n: sorted(c) for n, c in cls.items()}, partner


# ---------------------------------------------------------------- current estimates
def current_estimate(net, classes, bd, assumptions):
    """amps for a power net: name hints, else class default.  Every guess is logged."""
    s = net.upper()
    m = re.search(r"(\d+(?:\.\d+)?)A\b", s)
    if m:
        return float(m.group(1))
    hi = re.search(r"BATT|VBAT|MAIN|THRUSTER|MOTOR|VMOT|VM$|PYRO|24V|12V|VIN|VBUS|BOOST|BUCK", s)
    if "switch-node" in classes:
        I = 1.0
    elif hi:
        I = 2.0 if re.search(r"MAIN|THRUSTER|MOTOR|VMOT|PYRO", s) else 1.0
    else:
        I = 0.3
    assumptions.append("current %s = %.1f A (name/class default)" % (net, I))
    return I


def ipc2152_amps(w_mm, cu_mm, outer, dT=10.0):
    """IPC-2221 style capacity (A) of a track: I = k dT^0.44 A^0.725, A in mil^2 (k 0.048 outer, 0.024 inner)."""
    A = (w_mm / 0.0254) * (cu_mm / 0.0254)
    k = 0.048 if outer else 0.024
    return k * dT ** 0.44 * A ** 0.725


# ---------------------------------------------------------------- geometry helpers
def seglen(t):
    return math.hypot(t["b"][0] - t["a"][0], t["b"][1] - t["a"][1])


def mst_len(pts):
    pts = list(pts)
    if len(pts) < 2:
        return 0.0
    P = np.array(pts); n = len(P)
    inT = np.zeros(n, bool); inT[0] = True
    d = np.abs(P - P[0]).sum(1); tot = 0.0            # rectilinear MST (a Steiner-length proxy)
    for _ in range(n - 1):
        d2 = np.where(inT, np.inf, d); j = int(np.argmin(d2)); tot += d2[j]; inT[j] = True
        d = np.minimum(d, np.abs(P - P[j]).sum(1))
    return tot


def mkpoly(ps):
    polys = [Polygon(o["outer"], [h for h in o["holes"] if len(h) >= 3]) for o in ps if len(o["outer"]) >= 3]
    return unary_union([p.buffer(0) for p in polys]) if polys else None


def key(p):
    return (round(p[0], 4), round(p[1], 4))


def angle(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def turn(d1, d2):
    t = abs((d2 - d1 + 180) % 360 - 180)
    return t


# ---------------------------------------------------------------- main
def compute(bd, drc=None, human_drc=None, setup=None, fills=None):
    out = dict(assumptions=[])
    A = out["assumptions"]
    layers = [l["name"] for l in bd["layers"]]
    outer = {layers[0], layers[-1]}
    cu = {l["name"]: l["cu_mm"] for l in bd["layers"]}
    outline = mkpoly(bd["outline"])
    area = outline.area if outline is not None else 1.0
    classes, partner = classify(bd)
    out["classes"] = {k: v for k, v in classes.items()}
    cls_count = collections.Counter(c for v in classes.values() for c in v)
    out["class_counts"] = dict(cls_count)
    planes = (setup or {}).get("planes", {})
    # pads
    pads = []
    for ref, f in bd["fps"].items():
        for p in f["pads"]:
            poly = mkpoly(p["poly"]) if p.get("poly") else None
            if poly is None:
                poly = Point(p["x"], p["y"]).buffer(max(p["w"], p["h"]) / 2)
            pads.append(dict(p, ref=ref, P=poly))
    padnets = collections.defaultdict(list)
    for p in pads:
        if p["net"] and p["kind"] != "npth" and not p["net"].startswith("unconnected"):
            padnets[p["net"]].append(p)
    tracks = [t for t in bd["tracks"] if t["net"]] + [dict(t, b=t["b"], a=t["a"]) for t in bd.get("arcs", []) if t["net"]]
    vias = bd["vias"]

    # ---- 2. legality
    if drc is not None:
        err = collections.Counter(v["type"] for v in drc["violations"] if v["severity"] == "error")
        warn = collections.Counter(v["type"] for v in drc["violations"] if v["severity"] == "warning")
        hpar = collections.Counter((p["type"], p["description"]) for p in (human_drc or {}).get("schematic_parity", []))
        newp = 0
        for p in drc.get("schematic_parity", []):
            k = (p["type"], p["description"])
            if hpar[k] > 0:
                hpar[k] -= 1
            else:
                newp += 1
        out["legality"] = dict(errors=sum(err.values()), errors_by_type=dict(err), warnings_by_type=dict(warn),
                               unconnected=len(drc["unconnected_items"]), parity=len(drc.get("schematic_parity", [])),
                               parity_new=newp, legal=not err and not drc["unconnected_items"] and newp == 0)
        # M6: warnings the human board does not have (round 8 section 3)
        hv = [v for v in (human_drc or {}).get("violations", [])]
        hw = collections.Counter(v["type"] for v in hv if v["severity"] == "warning")
        hs = collections.Counter(v["type"] for v in hv)
        wn = {k: max(warn.get(k, 0) - hw.get(k, 0), 0) for k in WARN_NEW}
        wn["starved_thermal"] = max(err.get("starved_thermal", 0) + warn.get("starved_thermal", 0) -
                                    hs.get("starved_thermal", 0), 0)
        out["legality"]["warnings_new"] = wn

    # ---- 3. efficiency
    L_layer = collections.Counter(); L_class = collections.Counter(); L_net = collections.Counter()
    for t in tracks:
        L = seglen(t)
        L_layer[t["layer"]] += L; L_net[t["net"]] += L
        for c in classes.get(t["net"], ["general-signal"]):
            L_class[c] += L
    tot = sum(L_layer.values())
    V_net = collections.Counter(v["net"] for v in vias if v["net"])
    V_class = collections.Counter()
    for n, k in V_net.items():
        for c in classes.get(n, ["general-signal"]):
            V_class[c] += k
    detour = {}
    mst_sum = 0.0
    for n, ps in padnets.items():
        if len(ps) < 2 or n in planes or "ground" in classes.get(n, []):
            continue
        m = mst_len([(p["x"], p["y"]) for p in ps])
        mst_sum += m
        if m > 0.5 and L_net.get(n):
            detour[n] = L_net[n] / m
    dv = np.array(sorted(detour.values())) if detour else np.array([1.0])
    sig_len = sum(L_net[n] for n in detour)
    out["efficiency"] = dict(
        length_mm=round(tot, 1), length_by_layer={k: round(v, 1) for k, v in L_layer.items()},
        length_by_class={k: round(v, 1) for k, v in L_class.items()},
        layer_share={k: round(v / tot, 3) for k, v in L_layer.items()} if tot else {},
        inner_share=round(sum(v for k, v in L_layer.items() if k not in outer) / tot, 3) if tot else 0,
        signal_length_over_mst=round(sig_len / mst_sum, 3) if mst_sum else None,
        detour_median=round(float(np.median(dv)), 3), detour_p90=round(float(np.percentile(dv, 90)), 3),
        detour_worst=sorted(((round(v, 2), n) for n, v in detour.items()), reverse=True)[:10],
        vias=len(vias), vias_by_class=dict(V_class), vias_per_net_signal=round(sum(V_net[n] for n in detour) / max(len(detour), 1), 3),
        density_mm_per_mm2=round(tot / area, 4), area_mm2=round(area, 1))

    # ---- 4. power: bottleneck width, capacity margin, DC drop (track part, per net)
    pw = {}
    for n, cs in classes.items():
        if not ({"power-rail", "switch-node"} & set(cs)) or n in planes:
            continue
        ts = [t for t in tracks if t["net"] == n]
        if not ts:
            continue
        I = current_estimate(n, cs, bd, A)
        wmin = min(t["w"] for t in ts)
        tw = min(ts, key=lambda t: t["w"])
        cap = ipc2152_amps(wmin, cu.get(tw["layer"], 0.035), tw["layer"] in outer)
        nv = V_net.get(n, 0)
        # DC drop: resistance of the net's track copper on its longest source-load chain is approximated by
        # its total length over its narrowest-width bound (upper bound) and the median width (typical)
        rho = 1.72e-5      # ohm mm
        Ltot = sum(seglen(t) for t in ts)
        Rw = sum(seglen(t) / (t["w"] * cu.get(t["layer"], 0.035)) for t in ts) * rho
        pw[n] = dict(I_est=I, width_min=wmin, cap_A=round(cap, 2), margin=round(cap / I, 2), vias=nv,
                     length=round(Ltot, 1), R_track_mohm=round(Rw * 1000, 1), drop_mV_upper=round(Rw * I * 1000, 1))
    flagged = [n for n, v in pw.items() if v["margin"] < 1.5]
    out["power"] = dict(nets=pw, low_margin=sorted(flagged),
                        min_margin=min((v["margin"] for v in pw.values()), default=None))

    # ---- 6. diff pairs
    dps = {}
    for n, o in partner.items():
        if n < o and L_net.get(n) and L_net.get(o):
            dps["%s|%s" % (n, o)] = dict(mismatch_mm=round(abs(L_net[n] - L_net[o]), 3),
                                         vias=[V_net.get(n, 0), V_net.get(o, 0)])
    out["diff_pairs"] = dps

    # ---- 7. DFM: clearance squeeze, edge, via-in-pad
    clr = (setup or {}).get("clearance") or bd["rules"].get("min_clearance") or 0.15
    geoms, owners, lay_of = [], [], []
    for t in tracks:
        geoms.append(LineString([t["a"], t["b"]]).buffer(t["w"] / 2) if seglen(t) > 1e-6 else Point(t["a"]).buffer(t["w"] / 2))
        owners.append(t["net"]); lay_of.append({t["layer"]})
    for p in pads:
        if p["kind"] == "npth":
            continue
        geoms.append(p["P"]); owners.append(p["net"]); lay_of.append(set(p["layers"]))
    for v in vias:
        geoms.append(Point(v["x"], v["y"]).buffer(v["d"] / 2)); owners.append(v["net"]); lay_of.append(set(layers))
    tree = shapely.STRtree(geoms)
    squeezed = 0.0; mind = []
    for k, t in enumerate(tracks):
        g = geoms[k]
        best = 9.0
        near = []
        for j in tree.query(g, predicate="dwithin", distance=1.1 * clr):
            if owners[j] == t["net"] or t["layer"] not in lay_of[j]:
                continue
            best = min(best, g.distance(geoms[j]))
            near.append(geoms[j])
        mind.append(best)
        if best < 1.1 * clr and seglen(t) > 1e-6:
            # exact centreline length whose copper edge is within 1.1 x clearance of other-net copper
            zone = unary_union(near).buffer(1.1 * clr + t["w"] / 2)
            squeezed += LineString([t["a"], t["b"]]).intersection(zone).length
    edge = []
    if outline is not None:
        bnd = outline.boundary
        for k, t in enumerate(tracks):
            edge.append(bnd.distance(geoms[k]))
    vip = 0
    ptree = shapely.STRtree([p["P"] for p in pads])
    for v in vias:
        pt = Point(v["x"], v["y"])
        if any(pads[j]["P"].contains(pt) for j in ptree.query(pt)):
            vip += 1
    out["dfm"] = dict(squeezed_share=round(squeezed / tot, 4) if tot else 0, clearance=clr,
                      min_clearance_seen=round(min(mind), 4) if mind else None,
                      edge_min=round(min(edge), 3) if edge else None,
                      edge_p05=round(float(np.percentile(edge, 5)), 3) if edge else None, via_in_pad=vip)

    # ---- 8. aesthetics (visible copper: geometry outside pads)
    padu = collections.defaultdict(list)
    for p in pads:
        for l in p["layers"]:
            padu[l].append(p["P"])
    padU = {l: unary_union(v) for l, v in padu.items()}
    nodes = collections.defaultdict(list)       # (net, layer, point) -> [direction angles leaving it]
    for t in tracks:
        if seglen(t) < 1e-6:
            continue
        a, b = key(t["a"]), key(t["b"])
        nodes[(t["net"], t["layer"], a)].append((angle(a, b), seglen(t), b))
        nodes[(t["net"], t["layer"], b)].append((angle(b, a), seglen(t), a))
    viaset = {(v["net"], key((v["x"], v["y"]))) for v in vias}
    bends = acute = 0; bend_nodes = set()
    for (n, l, pnt), ds in nodes.items():
        if len(ds) != 2 or (n, pnt) in viaset:
            continue
        U = padU.get(l)
        if U is not None and U.contains(Point(pnt)):
            continue
        t = 180 - turn(ds[0][0], ds[1][0])        # direction change between in and out
        if t > 1.0:
            bends += 1; bend_nodes.add((n, l, pnt))
            if t > 90.5:
                acute += 1
    jogs = 0
    nonocto = 0.0
    for t in tracks:
        L = seglen(t)
        if L < 1e-6:
            continue
        a, b = key(t["a"]), key(t["b"])
        ang = angle(a, b) % 45
        if min(ang, 45 - ang) > 0.5:
            nonocto += L
        if L < 0.25 and (t["net"], t["layer"], a) in bend_nodes and (t["net"], t["layer"], b) in bend_nodes:
            U = padU.get(t["layer"])
            if U is None or not U.contains(LineString([a, b])):
                jogs += 1
    # pad entries: the segment crossing the pad boundary, extended, should pass within 0.05 mm of the pad centre
    # (or land on an elongated pad's outer end on its centre line)
    entries = bad_aim = 0
    for p in pads:
        if not p["net"] or p["kind"] == "npth":
            continue
        cx, cy = p["x"], p["y"]
        bnd = p["P"].boundary
        for t in tracks:
            if t["net"] != p["net"] or t["layer"] not in p["layers"]:
                continue
            ln = LineString([t["a"], t["b"]])
            ia, ib = p["P"].contains(Point(t["a"])), p["P"].contains(Point(t["b"]))
            if ia == ib:
                continue
            entries += 1
            (x0, y0), (x1, y1) = t["a"], t["b"]
            dx, dy = x1 - x0, y1 - y0; Ls = math.hypot(dx, dy)
            if Ls < 1e-9:
                continue
            dist = abs((cx - x0) * dy - (cy - y0) * dx) / Ls      # centre to the infinite line
            if dist > 0.05:
                # elongated pad: landing on its long-axis centre line at the outer end is fine
                W, H = p["w"], p["h"]
                inside = (x0, y0) if ia else (x1, y1)
                if not (max(W, H) > 1.2 * min(W, H) and (abs(inside[0] - cx) < 0.05 or abs(inside[1] - cy) < 0.05)):
                    bad_aim += 1
    out["aesthetics"] = dict(bends=bends, bends_per_m=round(bends / (tot / 1000), 1) if tot else 0, jogs=jogs,
                             acute_corners=acute, non_octilinear_share=round(nonocto / tot, 4) if tot else 0,
                             pad_entries=entries, pad_entries_bad_aim=bad_aim,
                             pad_entry_bad_share=round(bad_aim / entries, 3) if entries else 0)
    quality_metrics(out, bd, setup, classes, partner, layers, outer, cu, tracks, vias, pads, padnets, padU, nodes,
                    viaset, L_net, V_net, clr, outline, fills)
    return out


# ---------------------------------------------------------------- round 8 quality metrics (M1-M11, Q)
WARN_NEW = ("track_dangling", "via_dangling", "isolated_copper", "connection_width")
HS = {"high-speed", "diff-pair", "clock-crystal", "rf"}


def pour_set(bd, setup, classes):
    """nets whose copper is pour / plane copper: setup planes and pour nets, ground class, nets that own a zone."""
    su = setup or {}
    s = set((su.get("planes") or {}).keys()) | set((su.get("pour_nets") or {}).keys())
    s |= {n for n, c in classes.items() if "ground" in c}
    s |= {z["net"] for z in bd.get("zones", []) if z.get("net") and not z.get("rule_area")}
    return s


def _wq(ws, q):
    """length-weighted quantile of [(w, length)]."""
    ws = sorted(ws); tot = sum(l for _, l in ws); acc = 0.0
    for w, l in ws:
        acc += l
        if acc >= q * tot - 1e-12:
            return w
    return ws[-1][0] if ws else None


def quality_metrics(out, bd, setup, classes, partner, layers, outer, cu, tracks, vias, pads, padnets, padU, nodes,
                    viaset, L_net, V_net, clr, outline, fills):
    """round 8 metric additions (research notes, section 3), same code for tool and human."""
    ex = collections.defaultdict(list)
    pour = pour_set(bd, setup, classes)
    sig = lambda n: bool(n) and n not in pour
    E, P, A, D = out["efficiency"], out["power"], out["aesthetics"], out["dfm"]
    tr = [t for t in tracks if seglen(t) > 1e-6]
    # ---- M1 via split
    E["vias_pour"] = sum(1 for v in vias if v["net"] and not sig(v["net"]))
    E["vias_signal"] = sum(1 for v in vias if v["net"] and sig(v["net"]))
    pw_pads = [p for p in pads if p["net"] and p["kind"] == "smd" and
               ({"power-rail", "ground"} & set(classes.get(p["net"], [])) or p["net"] in pour)]
    vtree = shapely.STRtree([Point(v["x"], v["y"]) for v in vias]) if vias else None
    cnt = []
    for p in pw_pads:
        k = 0
        if vtree is not None:
            for j in vtree.query(p["P"], predicate="dwithin", distance=1.5):
                if vias[j]["net"] == p["net"]:
                    k += 1
        cnt.append(k)
    E["vias_per_power_pad"] = float(np.median(cnt)) if cnt else None
    # ---- M2 via hops: a signal net's piece on one layer with exactly 2 of its vias, no pad, < 5 mm
    by = collections.defaultdict(list)
    for t in tr:
        if sig(t["net"]):
            by[(t["net"], t["layer"])].append(t)
    vby = collections.defaultdict(list)
    for v in vias:
        vby[v["net"]].append(v)
    hops = 0
    for (n, lay), ts in sorted(by.items()):
        vn = vby.get(n, [])
        if len(vn) < 2:
            continue
        par = list(range(len(ts)))

        def f(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        ends = [(tuple(t["a"]), tuple(t["b"])) for t in ts]
        idx = collections.defaultdict(list)
        for i, (a, b) in enumerate(ends):
            for p in (a, b):
                idx[(round(p[0] / 0.05), round(p[1] / 0.05))].append(i)
        for i, (a, b) in enumerate(ends):
            for p in (a, b):
                ci, cj = round(p[0] / 0.05), round(p[1] / 0.05)
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        for j in idx.get((ci + di, cj + dj), ()):
                            if j > i and min(math.dist(p, q) for q in ends[j]) < 0.02:
                                par[f(i)] = f(j)
        comps = collections.defaultdict(list)
        for i in range(len(ts)):
            comps[f(i)].append(i)
        for c in comps.values():
            pts = [p for i in c for p in ends[i]]
            L = sum(seglen(ts[i]) for i in c)
            if L >= 5.0:
                continue
            nv = sum(1 for v in vn if any(math.dist(p, (v["x"], v["y"])) < v["d"] / 2 for p in pts))
            npd = sum(1 for p in padnets.get(n, []) if lay in p["layers"] and
                      any(p["P"].distance(Point(q)) < 1e-3 for q in pts))
            if nv == 2 and npd == 0:
                hops += 1
                ex["hop"].append((round(L, 2), n, lay, [round(x, 2) for x in pts[0]]))
    E["via_hops"] = hops
    # ---- M10 per-net length
    E["L_net"] = {n: round(v, 2) for n, v in sorted(L_net.items())}
    # ---- M3 power trunk width (segments farther than 1 mm from the net's pads; 20th percentile by length)
    for n, rec in P["nets"].items():
        ts = [t for t in tr if t["net"] == n]
        if not ts:
            continue
        pp = unary_union([p["P"] for p in padnets.get(n, [])]) if padnets.get(n) else None
        far = [(t["w"], seglen(t)) for t in ts
               if pp is None or LineString([t["a"], t["b"]]).distance(pp) > 1.0]
        ws = far or [(t["w"], seglen(t)) for t in ts]
        wt = _wq(ws, 0.2)
        wl = max(ts, key=lambda t: t["w"])["layer"]
        cap = ipc2152_amps(wt, cu.get(wl, 0.035), wl in outer)
        rec.update(w_trunk=wt, w_median=_wq([(t["w"], seglen(t)) for t in ts], 0.5), cap_trunk_A=round(cap, 2),
                   margin_trunk=round(cap / rec["I_est"], 2))
    zn = collections.defaultdict(set)
    for z in bd.get("zones", []):
        if z.get("net") and not z.get("rule_area"):
            for l in z["layers"]:
                zn[z["net"]].add(l)
    su = setup or {}
    P["zone_net_track_mm"] = round(sum(seglen(t) for t in tr if t["layer"] in zn.get(t["net"], ())
                                       and "ground" not in classes.get(t["net"], [])
                                       and t["net"] not in (su.get("planes") or {})
                                       and t["net"] not in (su.get("pour_nets") or {})), 1)
    P["min_margin_trunk"] = min((v["margin_trunk"] for v in P["nets"].values() if "margin_trunk" in v), default=None)
    # ---- M4 diff-pair coupling
    nc = bd.get("rules", {}).get("netclasses", {}).get("Default", {})
    gap_c = nc.get("dp_gap") or clr
    for k, rec in out["diff_pairs"].items():
        n, o = k.split("|")
        cl = 0.0; gaps = []
        for lay in layers:
            A_ = [t for t in tr if t["net"] == n and t["layer"] == lay]
            B_ = [t for t in tr if t["net"] == o and t["layer"] == lay]
            if not A_ or not B_:
                continue
            wB = max(t["w"] for t in B_)
            Bg = unary_union([LineString([t["a"], t["b"]]) for t in B_])
            for t in A_:
                lim = t["w"] / 2 + wB / 2 + gap_c + 0.25
                L = seglen(t); m = max(2, int(L / 0.1))
                for s_ in range(m):
                    q = Point(t["a"][0] + (t["b"][0] - t["a"][0]) * (s_ + .5) / m,
                              t["a"][1] + (t["b"][1] - t["a"][1]) * (s_ + .5) / m)
                    d = q.distance(Bg)
                    if d <= lim:
                        cl += L / m; gaps.append(d)
        Lm = (L_net.get(n, 0) + L_net.get(o, 0)) / 2
        rec.update(coupled_mm=round(cl, 2), length_mm=round(Lm, 2), coupled_share=round(cl / Lm, 3) if Lm else None,
                   uncoupled_mm=round(max(Lm - cl, 0.0), 2),
                   gap_med=round(float(np.median(gaps)), 3) if gaps else None,
                   gap_std=round(float(np.std(gaps)), 3) if gaps else None,
                   via_mismatch=abs(V_net.get(n, 0) - V_net.get(o, 0)))
    dps = out["diff_pairs"].values()
    E["pair_coupled_mm"] = round(sum(r.get("coupled_mm", 0) for r in dps), 1)
    E["pair_uncoupled_mm"] = round(sum(r.get("uncoupled_mm", 0) for r in dps), 1)
    # ---- M7 corner census at visible degree-2 points; acute T junctions
    cen = collections.Counter()
    for (n, l, pnt), ds in nodes.items():
        U = padU.get(l)
        inpad = U is not None and U.contains(Point(pnt))
        if len(ds) == 3 and not inpad and (n, pnt) not in viaset:
            angs = sorted(d[0] % 360 for d in ds)
            gaps_ = [(angs[(i + 1) % 3] - angs[i]) % 360 for i in range(3)]
            if min(gaps_) < 89.5:
                cen["acute_T"] += 1
        if len(ds) != 2 or (n, pnt) in viaset or inpad:
            continue
        t = 180 - turn(ds[0][0], ds[1][0])
        if t <= 1.0:
            continue
        if abs(t - 45) < 1:
            cen["c45"] += 1
        elif abs(t - 90) < 1:
            cen["c90"] += 1
        elif t > 90.5:
            cen["acute"] += 1
            ex["acute"].append((round(t), n, l, pnt))
            if t >= 179:
                cen["foldback"] += 1
        else:
            cen["odd"] += 1
    A["corners"] = {k: cen.get(k, 0) for k in ("c45", "c90", "odd", "acute", "foldback", "acute_T")}
    # ---- M8 pad-entry style on elongated pads
    ent = collections.Counter()
    tby = collections.defaultdict(list)
    for t in tr:
        tby[t["net"]].append(t)
    for p in pads:
        if not p["net"] or p["kind"] == "npth":
            continue
        mr = p["P"].minimum_rotated_rectangle
        if mr.geom_type != "Polygon":
            continue
        cs = list(mr.exterior.coords)
        e1 = (cs[1][0] - cs[0][0], cs[1][1] - cs[0][1]); e2 = (cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
        l1, l2 = math.hypot(*e1), math.hypot(*e2)
        if min(l1, l2) < 1e-6 or max(l1, l2) < 1.3 * min(l1, l2):
            continue
        ax = e1 if l1 > l2 else e2
        axa = math.degrees(math.atan2(ax[1], ax[0]))
        short = min(l1, l2)
        for t in tby.get(p["net"], []):
            if t["layer"] not in p["layers"]:
                continue
            ia, ib = p["P"].contains(Point(t["a"])), p["P"].contains(Point(t["b"]))
            if ia == ib:
                continue
            o = t["b"] if ia else t["a"]; i_ = t["a"] if ia else t["b"]
            d = math.degrees(math.atan2(o[1] - i_[1], o[0] - i_[0]))
            rel = abs((d - axa + 90) % 180 - 90)
            ent["n"] += 1
            if rel < 5:
                ent["axial"] += 1
            elif abs(rel - 45) < 5:
                ent["diag"] += 1
            elif rel > 85:
                ent["side"] += 1
            else:
                ent["oddangle"] += 1
            X = LineString([t["a"], t["b"]]).intersection(p["P"].exterior)
            if not X.is_empty:
                q = X.representative_point()
                off = abs((q.x - p["x"]) * ax[1] - (q.y - p["y"]) * ax[0]) / math.hypot(*ax)
                if off > 0.25 * short:
                    ent["offcentre"] += 1
    A["entry"] = {k: ent.get(k, 0) for k in ("n", "axial", "diag", "side", "oddangle", "offcentre")}
    # ---- M9 at-limit share, M11 edge copper
    geoms = [LineString([t["a"], t["b"]]).buffer(t["w"] / 2, 8) for t in tr]
    og, on, ol = list(geoms), [t["net"] for t in tr], [{t["layer"]} for t in tr]
    for p in pads:
        if p["kind"] != "npth":
            og.append(p["P"]); on.append(p["net"]); ol.append(set(p["layers"]))
    for v in vias:
        og.append(Point(v["x"], v["y"]).buffer(v["d"] / 2)); on.append(v["net"]); ol.append(set(layers))
    tree = shapely.STRtree(og) if og else None
    at_lim = 0.0; tot = sum(seglen(t) for t in tr)
    for k, t in enumerate(tr):
        best = 9.0
        for j in tree.query(geoms[k], predicate="dwithin", distance=clr + 0.05):
            if on[j] == t["net"] or t["layer"] not in ol[j]:
                continue
            best = min(best, geoms[k].distance(og[j]))
        if best < clr + 0.02:
            at_lim += seglen(t)
    D["at_limit_share"] = round(at_lim / tot, 4) if tot else 0
    if outline is not None:
        bnd = outline.boundary
        D["edge_0p5_mm"] = round(sum(seglen(t) for t, G in zip(tr, geoms) if sig(t["net"]) and bnd.distance(G) < 0.5), 1)
    # ---- M5 return path (needs zone fills: {layer: {net: [[outer, [holes]], ...]}} or extract.py --fills list)
    if fills is not None:
        fl = fills_by_layer(fills)
        cov = tot_hs = 0.0; cross = 0
        for t in tr:
            if not (HS & set(classes.get(t["net"], []))) or not sig(t["net"]):
                continue
            li = layers.index(t["layer"])
            refs = [layers[j] for j in (li - 1, li + 1) if 0 <= j < len(layers) and fl.get(layers[j]) is not None]
            L = seglen(t); tot_hs += L
            if not refs:
                continue
            ref = unary_union([fl[r] for r in refs])
            ln = LineString([t["a"], t["b"]])
            cov += ln.intersection(ref).length
            outside = ln.difference(ref)
            for pc in (list(getattr(outside, "geoms", [outside])) if not outside.is_empty else []):
                if pc.length > 0.05:
                    c0, c1 = pc.coords[0], pc.coords[-1]
                    if min(math.dist(c0, t["a"]), math.dist(c1, t["b"]), math.dist(c0, t["b"]),
                           math.dist(c1, t["a"])) > 0.05:
                        cross += 1
                        ex["ref_gap"].append((t["net"], t["layer"], [round(c0[0], 2), round(c0[1], 2)]))
        out["return_path"] = dict(ref_cover=round(cov / tot_hs, 3) if tot_hs else None, ref_gap_crossings=cross,
                                  hs_len=round(tot_hs, 1))
    out["examples"] = {k: v[:30] for k, v in ex.items()}


def fills_by_layer(fills):
    """zone fills -> {layer: shapely geometry (union of every net's fill)}."""
    acc = collections.defaultdict(list)
    if isinstance(fills, dict):
        for lay, nets in fills.items():
            for n, polys in nets.items():
                for o, hs in polys:
                    if len(o) >= 3:
                        acc[lay].append(Polygon(o, [h for h in hs if len(h) >= 3]).buffer(0))
    else:
        for f in fills:
            for o in f["polys"]:
                if len(o["outer"]) >= 3:
                    acc[f["layer"]].append(Polygon(o["outer"], [h for h in o["holes"] if len(h) >= 3]).buffer(0))
    return {l: unary_union(v) for l, v in acc.items()}


# ---------------------------------------------------------------- Q: one combined quality score (lower is better)
Q_WEIGHTS = dict(dangling=3.0, power_deficit=3.0, uncoupled_mm=2.0, return_gaps=2.0, hops=2.0, signal_vias=1.0,
                 side_entries=1.0, acute=1.0, length=1.0, jogs=0.5, c90=0.25, odd=0.25)
# jogs / 90 degree / odd-angle corners (2026-11-23): without them the Q pick worsened jogs/m by 19% (round 8 Q5 caveat)


def q_terms(m, human=None):
    """defect counts of one metrics dict (round 8 section 3, Q).  power_deficit needs the human metrics: power nets
    whose trunk width is below 0.8 x the human's."""
    wb = m.get("legality", {}).get("warnings_by_type", {})
    E, A = m["efficiency"], m["aesthetics"]
    t = dict(dangling=wb.get("track_dangling", 0) + wb.get("via_dangling", 0),
             uncoupled_mm=E.get("pair_uncoupled_mm", 0.0), hops=E.get("via_hops", 0),
             signal_vias=E.get("vias_signal", 0), side_entries=A.get("entry", {}).get("side", 0),
             acute=A.get("corners", {}).get("acute", A.get("acute_corners", 0)), length=E.get("length_mm", 0.0),
             jogs=A.get("jogs", 0))
    if "corners" in A:
        t["c90"] = A["corners"].get("c90", 0)
        t["odd"] = A["corners"].get("odd", 0)
    if m.get("return_path"):
        t["return_gaps"] = m["return_path"]["ref_gap_crossings"]
    pdf = 0
    if human is not None:
        for n, r in m["power"]["nets"].items():
            h = human["power"]["nets"].get(n)
            if h and r.get("w_trunk") and h.get("w_trunk") and r["w_trunk"] < 0.8 * h["w_trunk"]:
                pdf += 1
    t["power_deficit"] = pdf
    return t


def quality_score(m, human, weights=None):
    """Q = sum_k w_k * defect_k(tool) / max(defect_k(human), 1), over the terms both sides have; lower is better."""
    w = dict(Q_WEIGHTS, **(weights or {}))
    T, H = q_terms(m, human), q_terms(human, None)
    parts = {k: round(w[k] * T[k] / max(H[k], 1.0), 4) for k in w if k in T and k in H}
    return round(sum(parts.values()), 4), parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("out")
    ap.add_argument("--drc"); ap.add_argument("--human-drc"); ap.add_argument("--setup"); ap.add_argument("--fills")
    a = ap.parse_args()
    bd = json.load(open(a.board))
    drc = json.load(open(a.drc)) if a.drc and os.path.exists(a.drc) else None
    hd = json.load(open(a.human_drc)) if a.human_drc and os.path.exists(a.human_drc) else None
    su = json.load(open(a.setup)) if a.setup and os.path.exists(a.setup) else None
    fl = json.load(open(a.fills)) if a.fills and os.path.exists(a.fills) else None
    m = compute(bd, drc, hd, su, fl)
    tmp = a.out + ".tmp"
    json.dump(m, open(tmp, "w"), indent=1)
    os.replace(tmp, a.out)
    e, s = m["efficiency"], m["aesthetics"]
    print("%s: L %.0f mm, vias %d, detour med %.2f p90 %.2f, bends/m %.0f, jogs %d, acute %d, bad entries %d/%d, squeezed %.1f%%, power min margin %s" % (
        os.path.basename(a.board), e["length_mm"], e["vias"], e["detour_median"], e["detour_p90"], s["bends_per_m"],
        s["jogs"], s["acute_corners"], s["pad_entries_bad_aim"], s["pad_entries"], 100 * m["dfm"]["squeezed_share"],
        m["power"]["min_margin"]))


if __name__ == "__main__":
    main()
