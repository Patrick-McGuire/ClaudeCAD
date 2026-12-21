"""congestmap.py - coarse demand vs capacity maps (port of research code).

Raster 0.1 mm, gcell = 1 mm, statistics over 3 x 3 gcell (3 mm) windows.
  cap   per gcell, summed over routing layers: free centreline area (outside pads / holes by clr + w/2, inside the
        edge keep-out) / pitch (w + clr) = the track mm the cell could hold if packed with parallel tracks
  rudy  placement-only demand: each MST edge (L1) of each non-pour net spread uniformly over its bounding box
Used by router.py (dir_cost mode "rudy": the hot region map) and offline experiments (overflow of a route).
"""
import collections, math
import numpy as np
import shapely
from scipy.ndimage import uniform_filter

S = 0.1
G = 10


def _poly(o):
    return shapely.Polygon(o["outer"], o["holes"]).buffer(0)


def maps(bd, su):
    """dict(cap, rudy, area, x0, y0, gs, ok): (ngi, ngj) arrays on 1 mm gcells from the outline's lower-left corner."""
    rl = [l for l in su["route_layers"]]
    clr = float(su["clearance"]); w = float(su["default_w"]); pitch = w + clr
    outline = shapely.union_all([_poly(o) for o in bd["outline"]])
    x0, y0, x1, y1 = outline.bounds
    nj = int(math.ceil((x1 - x0) / S / G)) * G; ni = int(math.ceil((y1 - y0) / S / G)) * G
    xs = x0 + (np.arange(nj) + 0.5) * S; ys = y0 + (np.arange(ni) + 0.5) * S
    X, Y = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(outline.buffer(-(float(su["edge_clearance"]) + w / 2)), X, Y)
    pads_by_l = collections.defaultdict(list)
    for f in bd["fps"].values():
        for p in f["pads"]:
            ps = [_poly(o) for o in p["poly"]] if p.get("poly") else [shapely.Point(p["x"], p["y"]).buffer(max(p["w"], p["h"]) / 2)]
            pp = shapely.union_all(ps)
            if p["kind"] in ("pth", "npth"):
                for l in rl:
                    pads_by_l[l].append(pp)
            else:
                for l in p["layers"]:
                    if l in rl:
                        pads_by_l[l].append(pp)
    ngi, ngj = ni // G, nj // G

    def coarse(a):
        return a.reshape(ngi, G, ngj, G).sum(axis=(1, 3))
    cap = np.zeros((ngi, ngj))
    for l in rl:
        blk = shapely.union_all([q.buffer(clr + w / 2) for q in pads_by_l[l]]) if pads_by_l[l] else shapely.Polygon()
        cap += coarse((inside & ~shapely.contains_xy(blk, X, Y)).astype(float)) * S * S / pitch
    area = coarse(inside.astype(float)) * S * S
    pn = set(su.get("pour_nets", {})) | set(su.get("planes", {}))
    nets = collections.defaultdict(list)
    for f in bd["fps"].values():
        for p in f["pads"]:
            if p["net"] and not p["net"].startswith("unconnected") and p["net"] not in pn:
                nets[p["net"]].append((p["x"], p["y"]))
    rudy = np.zeros((ngi, ngj))
    gs = S * G
    for pts in nets.values():
        if len(pts) < 2:
            continue
        P = np.array(pts); m = len(P); inT = np.zeros(m, bool); inT[0] = True
        dist = np.abs(P - P[0]).sum(1); par = np.zeros(m, int)
        for _ in range(m - 1):
            dd = np.where(inT, np.inf, dist); k = int(np.argmin(dd)); inT[k] = True
            a, c = P[par[k]], P[k]
            L = abs(a[0] - c[0]) + abs(a[1] - c[1])
            gj0 = max(int((min(a[0], c[0]) - x0) / gs), 0); gj1 = min(int((max(a[0], c[0]) - x0) / gs), ngj - 1)
            gi0 = max(int((min(a[1], c[1]) - y0) / gs), 0); gi1 = min(int((max(a[1], c[1]) - y0) / gs), ngi - 1)
            if gi0 <= gi1 and gj0 <= gj1:
                rudy[gi0:gi1 + 1, gj0:gj1 + 1] += L / ((gi1 - gi0 + 1) * (gj1 - gj0 + 1))
            nd = np.abs(P - c).sum(1); upd = nd < dist; dist = np.where(upd, nd, dist); par = np.where(upd, k, par)
    return dict(cap=cap, rudy=rudy, area=area, x0=x0, y0=y0, gs=gs, ok=area > 0.5)


def ratio3(dem, cap):
    """demand / capacity over 3 mm windows."""
    return uniform_filter(dem, 3) / np.maximum(uniform_filter(cap, 3), 1e-6)


def demand_of_router(R, M):
    """track mm per gcell of a Router's current paths (all routing layers), on the maps() gcells."""
    dem = np.zeros_like(M["cap"])
    ngi, ngj = dem.shape
    xs, ys, s = R.g.xs, R.g.ys, R.step
    for net, cells in R.paths.items():
        for a, b in zip(cells, cells[1:]):
            if a[0] != b[0] or abs(a[1] - b[1]) > 1 or abs(a[2] - b[2]) > 1:
                continue
            L = s * math.hypot(a[1] - b[1], a[2] - b[2])
            x = 0.5 * (xs[a[2]] + xs[b[2]]); y = 0.5 * (ys[a[1]] + ys[b[1]])
            gi = int((y - M["y0"]) / M["gs"]); gj = int((x - M["x0"]) / M["gs"])
            if 0 <= gi < ngi and 0 <= gj < ngj:
                dem[gi, gj] += L
    return dem


def overflow(R, M):
    """capacity overflow of a router's route: total mm above capacity per 1 mm gcell, and 3 mm window stats."""
    dem = demand_of_router(R, M)
    ok = M["ok"]
    r3 = ratio3(dem, M["cap"])[ok]
    return dict(overflow_mm=round(float(np.maximum(dem - M["cap"], 0)[ok].sum()), 1),
                util3_p95=round(float(np.percentile(r3, 95)), 3), util3_max=round(float(r3.max()), 3),
                frac3_over1=round(float((r3 > 1.0).mean()), 4), demand_mm=round(float(dem.sum()), 1),
                cap_mm=round(float(M["cap"][ok].sum()), 1))


def hot_cells(R, M, thr):
    """(ni, nj) bool on the router lattice: cells whose 3 mm window RUDY / capacity exceeds thr."""
    r3 = np.where(M["ok"], ratio3(M["rudy"], M["cap"]), 0.0)
    ngi, ngj = r3.shape
    gi = np.clip(((R.g.ys - M["y0"]) / M["gs"]).astype(int), 0, ngi - 1)
    gj = np.clip(((R.g.xs - M["x0"]) / M["gs"]).astype(int), 0, ngj - 1)
    return r3[gi][:, gj] > thr
