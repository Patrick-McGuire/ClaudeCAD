"""kspace.py - KiCad-true exact free space for the exact stages (idea R7-2, research notes).

Opt-in with setup "exact_space": "kicad".  Without the key nothing here runs (defaults byte-identical).

Three false constraints of the exact stages' geometry model are removed:

  1. Pad distances.  The extract stores every pad as a polygon inscribed in its outline (KiCad ERROR_INSIDE, 2 um), so
     geomcheck / exactroute add PAD_ARC_ERR (2 um) to every pad clearance - also on straight pad sides, where the
     polygon has no error, and the human runs at exactly 0.200 mm there.  KiCad's DRC measures the pad's effective
     shape exactly (circle, rectangle, oval = segment + radius, rounded rectangle = rectangle + corner radius).  Each
     pad gets a CORE geometry and a radius with  pad = core.buffer(radius)  exactly:
        circle      (centre point, d / 2)
        rect        (the outline polygon, 0)          trapezoid / chamfered: (polygon, 0) as well (no arcs)
        oval        (centre segment, min(w, h) / 2)
        roundrect   (inner rectangle / segment / point, corner radius)
     and arc_err 0; custom pads (and any pad whose core does not reproduce the extracted outline to 3 um) keep the
     polygon and the tax (arc_err None = geomcheck.PAD_ARC_ERR).
  2. Thermal spoke reservations of other nets are a COST for tracks (THERM_PEN per mm), not a wall, as in the lattice
     router (THERM_SOFT); only the KiCad-reported starved pads (setup thermal_hard) stay walls, and vias never enter
     them.  The fill-model guard of every exact stage (exactroute.Pour: predicted pour unconnected + starved thermals
     must not grow) is what keeps a thermal fed.
  3. The raster margin (0.72 h + 2 um) shrinks to what a segment between two free cell centres can lose against a
     round obstacle (h^2 / (4 D_min)) + 1 um: every repair is validated by geomcheck anyway.
"""
import math

import shapely
from shapely.geometry import LineString, Point, Polygon

THERM_PEN = 3.0          # extra cost per mm of a track inside another net's soft thermal spoke reservation
CORE_TOL = 0.003         # a pad core must reproduce the extracted outline within this (mm), else the polygon is kept


def _rot(x, y, cx, cy, ca, sa):
    return (cx + x * ca - y * sa, cy + x * sa + y * ca)


def _core(fp_pad, q, hausdorff=False):
    """(core geometry, radius, arc_err) of one pad, or None (keep the polygon).  hausdorff (setup "core_hausdorff",
    I093, opt-in): accept a core whose exact outline is within CORE_TOL of the extracted polygon everywhere (Hausdorff
    distance) instead of the 1 % area tests, which reject the 24-gon of a small round pad (a 0.35 mm BGA ball: 1.1 %
    less area, 1.5 um sagitta), so those pads kept the polygon and the 2 um arc tax that KiCad does not apply."""
    sh = fp_pad.get("shape")
    w, h = float(fp_pad.get("w") or 0), float(fp_pad.get("h") or 0)
    poly = q["poly"]
    if w <= 0 or h <= 0:
        return None
    if sh == 1 or sh == 3:                       # rect, trapezoid: the outline is exact
        return (poly, 0.0, 0.0)
    if sh == 5:                                  # chamfered rect: exact unless it also has round corners
        return (poly, 0.0, 0.0) if not fp_pad.get("rr") else None
    cands = []
    c0 = poly.centroid
    for (cx, cy), sgn in [((q["X"], q["Y"]), 1.0), ((q["X"], q["Y"]), -1.0), ((c0.x, c0.y), 1.0), ((c0.x, c0.y), -1.0)]:
        a = math.radians(sgn * float(fp_pad.get("rot") or 0.0))
        ca, sa = math.cos(a), math.sin(a)
        if sh == 0:
            cands.append((Point(cx, cy), min(w, h) / 2))
            continue
        if sh == 2:
            r = min(w, h) / 2
            hx, hy = max(w / 2 - r, 0.0), max(h / 2 - r, 0.0)
            if hx < 1e-9 and hy < 1e-9:
                cands.append((Point(cx, cy), r))
            else:
                cands.append((LineString([_rot(-hx, -hy, cx, cy, ca, sa), _rot(hx, hy, cx, cy, ca, sa)]), r))
            continue
        if sh == 4:
            r = float(fp_pad.get("rr") or 0.0) * min(w, h)
            hx, hy = max(w / 2 - r, 0.0), max(h / 2 - r, 0.0)
            if hx < 1e-9 and hy < 1e-9:
                cands.append((Point(cx, cy), r))
            elif hx < 1e-9 or hy < 1e-9:
                cands.append((LineString([_rot(-hx, -hy, cx, cy, ca, sa), _rot(hx, hy, cx, cy, ca, sa)]), r))
            else:
                cands.append((Polygon([_rot(sx * hx, sy * hy, cx, cy, ca, sa)
                                       for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), r))
            continue
        return None
    ring = shapely.points(list(poly.exterior.coords))
    for core, r in cands:
        # every outline vertex on or inside the exact shape, none more than CORE_TOL inside it (inscribed polygon)
        d = shapely.distance(core, ring) - r
        if d.max() > 1e-4 or d.min() < -CORE_TOL:
            continue
        G = core.buffer(r, quad_segs=64) if r > 0 else core
        if hausdorff:
            if G.area > 0 and shapely.hausdorff_distance(G.exterior, poly.exterior, densify=0.05) <= CORE_TOL:
                return (core, r, 0.0)
            continue
        if G.area > 0 and abs(G.area - poly.area) <= 0.01 * G.area and G.symmetric_difference(poly).area <= 0.01 * G.area:
            return (core, r, 0.0)
    return None


def annotate_pads(g):
    """sets pad["core"], pad["core_r"], pad["arc_err"] on the grid's pads (same order as the extract)."""
    k = 0
    n_exact = 0
    hd = bool((getattr(g, "su", None) or {}).get("core_hausdorff"))
    for ref, f in g.bd["fps"].items():
        for fp in f["pads"]:
            q = g.pads[k]
            k += 1
            if q["kind"] == "npth":
                continue
            c = _core(fp, q, hd) if fp.get("poly") else None
            if c is None:
                q["core"], q["core_r"], q["arc_err"] = q["poly"], 0.0, None
            else:
                q["core"], q["core_r"], q["arc_err"] = c
                n_exact += 1
    return n_exact


def pad_geom(p):
    """(geometry, radius, arc error) for exact distances to pad p: distance(pad, X) = distance(geometry, X) - radius
    (+ arc error, the polygon tax where the outline is inscribed)."""
    import geomcheck
    if "core" in p:
        ae = geomcheck.PAD_ARC_ERR if p["arc_err"] is None else p["arc_err"]
        return p["core"], p["core_r"], ae
    return p["poly"], 0.0, geomcheck.PAD_ARC_ERR


def raster_margin(h):
    """the exact stages' raster margin in kicad mode (a chord between two free cell centres h apart, against a disk
    of radius >= 0.15 mm, loses at most h^2 / (4 * 0.15); 1 um on top)."""
    return h * h / 0.6 + 0.001
