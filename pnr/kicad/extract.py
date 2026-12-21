"""extract.py (KiCad python) <board.kicad_pcb> <board.json> [--fills fills.json]

Generic, exact export of a KiCad 9 board for the PnR toolchain and the benchmark metrics.  Everything is in
board coordinates (mm, y down), nothing is board-specific:

  layers      copper layers in stack order (name, id, kind), board thickness, copper thickness per layer
  outline     Edge.Cuts as polygons: [{"outer": [[x,y]...], "holes": [[[x,y]...], ...]}, ...]
  rules       design settings (min clearance/width/via/hole, edge clearance), net classes, net -> class
  nets        name -> {code, class}
  fps         ref -> value, fpid, x, y, rot, side, attrs, courtyard polys (F/B), local_clr (footprint clearance
              override or None), pads.  A reference used by several footprints (e.g. 130 GND stitching-via
              footprints all named STITCH1) keeps its first footprint under the plain ref; the others get the key
              ref#2, ref#3, ... and a "ref" field with the KiCad reference (they used to overwrite each other, which
              dropped their pads from every model while KiCad DRC still checks them)
  pads        per pad: num, net, x, y, w, h, rot, shape, kind (smd/pth/npth/conn), layers, drill, poly (exact copper
              outline on its first copper layer, board coords), roundrect ratio, die length, zone connection,
              local_clr (pad clearance override or None)
  tracks      segments {net, layer, w, a, b}; arcs {net, layer, w, a, m, b}
  vias        {net, x, y, d, drill, top, bot, type}
  zones       copper zones (net, layers, priority, clearance, min_w, connection, thermal gap/spoke, fill mode,
              island removal, outline) and rule areas (keep-out flags, layers, outline)
  dru         raw text of the board's .kicad_dru (if present next to the board)

--fills also writes each zone's filled polygons per layer (large).
"""
import sys, os, json, math
import pcbnew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kq  # noqa: F401,E402  (after pcbnew: silences wx assert popups)

TM = pcbnew.ToMM
ARC_ERR = pcbnew.FromMM(0.002)


def _ov(v):
    """optional KiCad override (None or an int in nm)."""
    try:
        return None if v is None else round(TM(v), 4)
    except Exception:
        return None


def _mask_exp(p):
    """solder mask expansion of a pad (mm) on its first mask layer, or None."""
    for lid in (pcbnew.F_Mask, pcbnew.B_Mask):
        if p.IsOnLayer(lid):
            for args in ((lid,), ()):
                try:
                    return round(TM(p.GetSolderMaskExpansion(*args)), 4)
                except Exception:
                    pass
    return None


def pt(v):
    return [round(TM(v.x), 5), round(TM(v.y), 5)]


def chain(ol):
    return [[round(TM(ol.CPoint(j).x), 5), round(TM(ol.CPoint(j).y), 5)] for j in range(ol.PointCount())]


def polyset(ps):
    out = []
    for i in range(ps.OutlineCount()):
        out.append(dict(outer=chain(ps.Outline(i)), holes=[chain(ps.Hole(i, h)) for h in range(ps.HoleCount(i))]))
    return out


def layer_names(b, lset):
    return [b.GetLayerName(l) for l in lset.CuStack()]


def via_type(v):
    """KiCad 9 numbering whatever the KiCad version (KiCad 10 renumbered VIATYPE and split blind / buried):
    0 not defined, 1 microvia, 2 blind or buried, 3 through"""
    t = int(v.GetViaType())
    if t == int(pcbnew.VIATYPE_THROUGH):
        return 3
    if t == int(pcbnew.VIATYPE_MICROVIA):
        return 1
    return 0 if t == int(pcbnew.VIATYPE_NOT_DEFINED) else 2


def main():
    src, dst = sys.argv[1], sys.argv[2]
    fills_out = sys.argv[sys.argv.index("--fills") + 1] if "--fills" in sys.argv else None
    b = pcbnew.LoadBoard(src)
    ds = b.GetDesignSettings()
    out = dict(src=os.path.abspath(src), kicad=pcbnew.Version())

    # ---- stack-up
    cu = [l for l in b.GetEnabledLayers().CuStack()]
    stack = []
    thick = {}
    try:
        st = ds.GetStackupDescriptor()
        for it in st.GetList():
            if it.GetType() == pcbnew.BS_ITEM_TYPE_COPPER:
                thick[b.GetLayerName(it.GetBrdLayerId())] = round(TM(it.GetThickness()), 4)
    except Exception:
        pass
    for i, l in enumerate(cu):
        stack.append(dict(name=b.GetLayerName(l), id=int(l), idx=i, type=int(b.GetLayerType(l)),
                          cu_mm=thick.get(b.GetLayerName(l), 0.035 if i in (0, len(cu) - 1) else 0.0175)))
    out["layers"] = stack
    out["thickness"] = round(TM(ds.GetBoardThickness()), 4)

    # ---- outline
    ps = pcbnew.SHAPE_POLY_SET()
    try:
        ok = b.GetBoardPolygonOutlines(ps)
    except TypeError:       # KiCad 10: GetBoardPolygonOutlines(aOutlines, aInferOutlineIfNecessary, ...)
        ok = b.GetBoardPolygonOutlines(ps, True)
    out["outline"] = polyset(ps)
    out["outline_ok"] = bool(ok)
    bb = b.GetBoardEdgesBoundingBox()
    out["bbox"] = [round(TM(bb.GetLeft()), 4), round(TM(bb.GetTop()), 4), round(TM(bb.GetRight()), 4), round(TM(bb.GetBottom()), 4)]

    # ---- rules
    ns = ds.m_NetSettings
    classes = {}
    def nc_dict(nc):
        d = {}
        for k, f in (("clearance", "GetClearance"), ("track", "GetTrackWidth"), ("via_d", "GetViaDiameter"),
                     ("via_drill", "GetViaDrill"), ("uvia_d", "GetuViaDiameter"), ("dp_w", "GetDiffPairWidth"),
                     ("dp_gap", "GetDiffPairGap")):
            try:
                v = getattr(nc, f)()
                d[k] = round(TM(v), 4) if v is not None else None
            except Exception:
                d[k] = None
        return d
    try:
        classes["Default"] = nc_dict(ns.GetDefaultNetclass())
    except Exception:
        pass
    try:
        for name, nc in ns.GetNetclasses().items():
            classes[str(name)] = nc_dict(nc)
    except Exception:
        pass
    pats = []
    try:
        for p in ns.GetNetclassPatternAssignments():
            pats.append([str(p.first.GetPattern()) if hasattr(p.first, "GetPattern") else str(p.first), str(p.second)])
    except Exception:
        pass
    out["rules"] = dict(
        min_clearance=round(TM(ds.m_MinClearance), 4), min_track=round(TM(ds.m_TrackMinWidth), 4),
        min_via=round(TM(ds.m_ViasMinSize), 4), min_annular=round(TM(ds.m_ViasMinAnnularWidth), 4),
        hole_clearance=round(TM(ds.m_HoleClearance), 4), edge_clearance=round(TM(ds.m_CopperEdgeClearance), 4),
        min_hole_to_hole=round(TM(getattr(ds, "m_HoleToHoleMin", 0)), 4),
        min_through_hole=round(TM(getattr(ds, "m_MinThroughDrill", 0)), 4),
        track_widths=[round(TM(w), 4) for w in ds.m_TrackWidthList],
        via_sizes=[[round(TM(v.m_Diameter), 4), round(TM(v.m_Drill), 4)] for v in ds.m_ViasDimensionsList],
        netclasses=classes, netclass_patterns=pats)
    dru = os.path.splitext(src)[0] + ".kicad_dru"
    out["dru"] = open(dru, encoding="utf-8").read() if os.path.exists(dru) else ""

    # ---- nets
    nets = {}
    for code, ni in b.GetNetsByNetcode().items():
        name = str(ni.GetNetname())
        if not name:
            continue
        try:
            cls = str(ni.GetNetClassName())
        except Exception:
            cls = "Default"
        nets[name] = dict(code=int(code), cls=cls)
    out["nets"] = nets

    # ---- footprints and pads
    fps = {}
    fpkey = {}                            # footprint -> its unique key in fps (zones / mask shapes refer to it)
    for f in b.GetFootprints():
        ref = kref = str(f.GetReference())
        k = 1
        while kref in fps:
            k += 1
            kref = "%s#%d" % (ref, k)
        attrs = f.GetAttributes()
        d = dict(value=str(f.GetValue()), fpid=str(f.GetFPID().GetUniStringLibId()), x=pt(f.GetPosition())[0],
                 y=pt(f.GetPosition())[1], rot=round(f.GetOrientationDegrees(), 4),
                 side="B" if f.IsFlipped() else "F", locked=bool(f.IsLocked()),
                 smd=bool(attrs & pcbnew.FP_SMD), tht=bool(attrs & pcbnew.FP_THROUGH_HOLE),
                 board_only=bool(attrs & pcbnew.FP_BOARD_ONLY), dnp=bool(attrs & getattr(pcbnew, "FP_DNP", 0)),
                 exclude_bom=bool(attrs & pcbnew.FP_EXCLUDE_FROM_BOM), sheet=str(f.GetSheetname()),
                 local_clr=_ov(f.GetLocalClearance()), pads=[])
        f.BuildCourtyardCaches()
        for side, lid in (("F", pcbnew.F_CrtYd), ("B", pcbnew.B_CrtYd)):
            c = f.GetCourtyard(lid)
            if c.OutlineCount():
                d["crt_" + side] = polyset(c)
        for p in f.Pads():
            attr = p.GetAttribute()
            kind = {pcbnew.PAD_ATTRIB_PTH: "pth", pcbnew.PAD_ATTRIB_NPTH: "npth", pcbnew.PAD_ATTRIB_SMD: "smd",
                    pcbnew.PAD_ATTRIB_CONN: "conn"}.get(attr, "smd")
            net = str(p.GetNetname()) or None
            ls = layer_names(b, p.GetLayerSet())
            sz = p.GetSize(pcbnew.F_Cu) if kind != "npth" or True else None
            q = dict(num=str(p.GetNumber()), net=net, x=pt(p.GetPosition())[0], y=pt(p.GetPosition())[1],
                     w=round(TM(sz.x), 5), h=round(TM(sz.y), 5), rot=round(p.GetOrientationDegrees(), 4),
                     shape=int(p.GetShape(pcbnew.F_Cu)), kind=kind, layers=ls,
                     drill=[round(TM(p.GetDrillSize().x), 4), round(TM(p.GetDrillSize().y), 4)],
                     rr=round(p.GetRoundRectRadiusRatio(pcbnew.F_Cu), 4), pin_type=str(p.GetPinType()),
                     pin_func=str(p.GetPinFunction()), zone_conn=int(p.GetLocalZoneConnection()),
                     spoke_angle=round(p.GetThermalSpokeAngleDegrees(), 3),
                     th_gap=_ov(p.GetLocalThermalGapOverride()), th_spoke=_ov(p.GetLocalSpokeWidthOverride()),
                     local_clr=_ov(p.GetLocalClearance()), mask_exp=_mask_exp(p))
            if ls:
                lid = p.GetLayerSet().CuStack()[0]
                poly = pcbnew.SHAPE_POLY_SET()
                p.TransformShapeToPolygon(poly, lid, 0, ARC_ERR, pcbnew.ERROR_INSIDE)
                q["poly"] = polyset(poly)
            d["pads"].append(q)
        if kref != ref:
            d["ref"] = ref
        fps[kref] = d
        fpkey[f.m_Uuid.AsString()] = kref
    out["fps"] = fps

    # ---- tracks / arcs / vias
    tracks, arcs, vias = [], [], []
    for t in b.GetTracks():
        cls = t.GetClass()
        if cls == "PCB_VIA":
            v = t.Cast() if hasattr(t, "Cast") else t
            top, bot = v.TopLayer(), v.BottomLayer()
            vias.append(dict(net=str(v.GetNetname()) or None, x=pt(v.GetPosition())[0], y=pt(v.GetPosition())[1],
                             d=round(TM(v.GetWidth(pcbnew.F_Cu)), 4), drill=round(TM(v.GetDrillValue()), 4),
                             top=b.GetLayerName(top), bot=b.GetLayerName(bot), type=via_type(v)))
        elif cls == "PCB_ARC":
            a = t.Cast() if hasattr(t, "Cast") else t
            arcs.append(dict(net=str(a.GetNetname()) or None, layer=b.GetLayerName(a.GetLayer()), w=round(TM(a.GetWidth()), 4),
                             a=pt(a.GetStart()), m=pt(a.GetMid()), b=pt(a.GetEnd())))
        else:
            tracks.append(dict(net=str(t.GetNetname()) or None, layer=b.GetLayerName(t.GetLayer()), w=round(TM(t.GetWidth()), 4),
                               a=pt(t.GetStart()), b=pt(t.GetEnd())))
    out["tracks"], out["arcs"], out["vias"] = tracks, arcs, vias

    # ---- zones
    zones, fills = [], []
    allz = [(z, None) for z in b.Zones()]
    for f in b.GetFootprints():          # footprint-level zones / rule areas (keep-outs inside a footprint)
        for z in f.Zones():
            allz.append((z, fpkey[f.m_Uuid.AsString()]))
    for z, zref in allz:
        ls = [b.GetLayerName(l) for l in z.GetLayerSet().Seq()]
        d = dict(name=str(z.GetZoneName()), layers=ls, outline=polyset(z.Outline()), area=round(TM(TM(z.GetOutlineArea())), 3), fp=zref)
        if z.GetIsRuleArea():
            d.update(rule_area=True, no_tracks=bool(z.GetDoNotAllowTracks()), no_vias=bool(z.GetDoNotAllowVias()),
                     no_pads=bool(z.GetDoNotAllowPads()), no_pour=bool(z.GetDoNotAllowCopperPour()),
                     no_fps=bool(z.GetDoNotAllowFootprints()))
        else:
            d.update(rule_area=False, net=str(z.GetNetname()) or None, priority=int(z.GetAssignedPriority()),
                     clearance=round(TM(z.GetLocalClearance() or 0), 4) if z.GetLocalClearance() is not None else None,
                     min_w=round(TM(z.GetMinThickness()), 4), connection=int(z.GetPadConnection()),
                     th_gap=round(TM(z.GetThermalReliefGap()), 4), th_spoke=round(TM(z.GetThermalReliefSpokeWidth()), 4),
                     fill_mode=int(z.GetFillMode()), island_mode=int(z.GetIslandRemovalMode()),
                     min_island=round(TM(TM(z.GetMinIslandArea())), 4), filled=bool(z.IsFilled()))
            if hasattr(z, "IsTeardropArea") and z.IsTeardropArea():
                d["teardrop"] = True        # a fillet of a track / via (pnr/setup.py is_teardrop), not a pour
            if z.IsFilled():
                fa = {}
                for l in z.GetLayerSet().Seq():
                    if z.HasFilledPolysForLayer(l):
                        fp = z.GetFilledPolysList(l)
                        fa[b.GetLayerName(l)] = dict(islands=fp.OutlineCount(), area=round(TM(TM(fp.Area())), 3))
                        if fills_out:
                            fills.append(dict(zone=len(zones), net=d["net"], layer=b.GetLayerName(l), polys=polyset(fp)))
                d["fill"] = fa
        zones.append(d)
    out["zones"] = zones

    # ---- graphic copper (non-pad copper shapes on copper layers: logos, straps)
    gc = []
    for dr in b.GetDrawings():
        try:
            l = dr.GetLayer()
        except Exception:
            continue
        if pcbnew.IsCopperLayer(l):
            poly = pcbnew.SHAPE_POLY_SET()
            try:
                dr.TransformShapeToPolygon(poly, l, 0, ARC_ERR, pcbnew.ERROR_INSIDE)
                gc.append(dict(layer=b.GetLayerName(l), net=str(dr.GetNetname()) if hasattr(dr, "GetNetname") else None,
                               cls=dr.GetClass(), poly=polyset(poly)))
            except Exception:
                pass
    # footprint-level graphic copper (I133): shapes / texts / visible fields a footprint draws on a copper layer
    # (copper logos, pad-like copper shapes).  KiCad DRC checks them like any copper; they used to be missing, so
    # the router put tracks and vias over them (test board Z, test board Y).  Entries carry "fp" (footprint key);
    # "net" is the shape's own net (KiCad 9: normally none for footprint shapes).  "pad_nets" lists the nets of the
    # footprint's own pads the shape touches on its layer (copper joined to that pad; a net tie touches two).
    for f in b.GetFootprints():
        fref = fpkey[f.m_Uuid.AsString()]
        its = list(f.GraphicalItems())
        try:
            its += [fl for fl in f.GetFields() if fl.IsVisible()]
        except Exception:
            pass
        for dr in its:
            try:
                l = dr.GetLayer()
            except Exception:
                continue
            if not pcbnew.IsCopperLayer(l):
                continue
            poly = pcbnew.SHAPE_POLY_SET()
            try:
                dr.TransformShapeToPolygon(poly, l, 0, ARC_ERR, pcbnew.ERROR_INSIDE)
            except Exception:
                continue
            if not poly.OutlineCount():
                continue
            pn = set()
            for p in f.Pads():
                if p.GetNetname() and p.IsOnLayer(l):
                    pp = pcbnew.SHAPE_POLY_SET()
                    p.TransformShapeToPolygon(pp, l, pcbnew.FromMM(0.001), ARC_ERR, pcbnew.ERROR_OUTSIDE)
                    pp.BooleanIntersection(poly)
                    if pp.OutlineCount():
                        pn.add(str(p.GetNetname()))
            net = (str(dr.GetNetname()) or None) if hasattr(dr, "GetNetname") else None
            gc.append(dict(layer=b.GetLayerName(l), net=net, cls=dr.GetClass(), poly=polyset(poly), fp=fref,
                           pad_nets=sorted(pn)))
    out["graphic_copper"] = gc

    # ---- solder mask openings drawn as graphics (board and footprint level): exposed copper areas
    ms = []
    items = [(dr, None) for dr in b.GetDrawings()] + [(dr, fpkey[f.m_Uuid.AsString()]) for f in b.GetFootprints() for dr in f.GraphicalItems()]
    for dr, ref in items:
        try:
            l = dr.GetLayer()
        except Exception:
            continue
        if l not in (pcbnew.F_Mask, pcbnew.B_Mask):
            continue
        poly = pcbnew.SHAPE_POLY_SET()
        try:
            dr.TransformShapeToPolygon(poly, l, 0, ARC_ERR, pcbnew.ERROR_OUTSIDE)
        except Exception:
            continue
        ms.append(dict(layer=b.GetLayerName(l), fp=ref, poly=polyset(poly)))
    out["mask_shapes"] = ms

    tmp = dst + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    os.replace(tmp, dst)
    if fills_out:
        with open(fills_out + ".tmp", "w") as fh:
            json.dump(fills, fh, separators=(",", ":"))
        os.replace(fills_out + ".tmp", fills_out)
    print("extracted %s: %d layers, %d fps, %d pads, %d tracks, %d arcs, %d vias, %d zones, outline %d poly" % (
        os.path.basename(src), len(stack), len(fps), sum(len(f["pads"]) for f in fps.values()), len(tracks), len(arcs),
        len(vias), len(zones), len(out["outline"])))


if __name__ == "__main__":
    main()
