"""legalgeom.py - shared geometry model of the ideas100 legalisers (I021 pnr/compact.py, I022 pnr/elastic.py).

Standalone research code: nothing in the flow imports it.

Problem: copper whose topology is right but whose geometry has small clearance shortfalls.  A legaliser moves the
*movable* copper (track segments of some nets, inside a box) without changing topology so that every exact clearance
of the true-rule judge (pnr/geomcheck.py) holds.  This module builds the common model both legalisers work on:

  vertices  V (n, 2), V0 the input positions, free[n] (False = pinned)
  edges     E (m, 2) vertex pairs = the movable track segments (net, layer, width per edge)
  obstacles capsules (centreline segment P-Q, radius r): fixed tracks of every net, vias, pad cores (kspace exact
            shape: core polygon edges + core_r), NPTH holes, the board edge
  pairs     (edge, obstacle, D) and (edge, edge, D): D = required centreline distance = clearance of the pair (the same
            rule as geomcheck.check: class clearances, pad overrides, pin-exit base clearance, via drill hole clearance,
            diff-pair clearance) + both radii.

Pins keep connectivity (pull.net_islands rule): a vertex is pinned when it touches own-net fixed copper, an own pad or
an own via, or lies outside the box; anchors (own pad / via centres, fixed own track ends) that lie on a movable
segment's copper split it there into a pinned vertex.  Vias are never moved.

Topology = the current side of every pair: a pair whose centrelines touch (a crossing) has no side and is reported as
a crossing, never "repaired".
"""
import math

import numba
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import geomcheck

EPS_V = 1e-6        # vertex merge (mm)


# ---------------------------------------------------------------------------------------------- numba kernels
@numba.njit(cache=True)
def segseg(ax, ay, bx, by, cx, cy, dx, dy):
    """closest points of segments a-b and c-d: (distance, s on ab, t on cd)."""
    d1x = bx - ax; d1y = by - ay
    d2x = dx - cx; d2y = dy - cy
    rx = ax - cx; ry = ay - cy
    a = d1x * d1x + d1y * d1y
    e = d2x * d2x + d2y * d2y
    f = d2x * rx + d2y * ry
    s = 0.0; t = 0.0
    if a <= 1e-18 and e <= 1e-18:
        return math.sqrt(rx * rx + ry * ry), 0.0, 0.0
    if a <= 1e-18:
        s = 0.0
        t = min(1.0, max(0.0, f / e))
    else:
        c = d1x * rx + d1y * ry
        if e <= 1e-18:
            t = 0.0
            s = min(1.0, max(0.0, -c / a))
        else:
            b = d1x * d2x + d1y * d2y
            den = a * e - b * b
            if den > 1e-18:
                s = min(1.0, max(0.0, (b * f - c * e) / den))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = min(1.0, max(0.0, (b - c) / a))
    # proper crossing test (2D): the clamped closest points above are exact for non-crossing segments
    px = ax + d1x * s; py = ay + d1y * s
    qx = cx + d2x * t; qy = cy + d2y * t
    dd = math.sqrt((px - qx) ** 2 + (py - qy) ** 2)
    o1 = d1x * (cy - ay) - d1y * (cx - ax)
    o2 = d1x * (dy - ay) - d1y * (dx - ax)
    o3 = d2x * (ay - cy) - d2y * (ax - cx)
    o4 = d2x * (by - cy) - d2y * (bx - cx)
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return 0.0, s, t
    return dd, s, t


@numba.njit(cache=True)
def pair_dists(V, E, OP, OQ, PE, PO, ME1, ME2):
    """centreline distances (and closest-point params) of the edge-obstacle and edge-edge pairs."""
    n1 = PE.shape[0]; n2 = ME1.shape[0]
    d1 = np.empty(n1); s1 = np.empty(n1); t1 = np.empty(n1)
    for k in range(n1):
        e = PE[k]; o = PO[k]
        a = E[e, 0]; b = E[e, 1]
        d, s, t = segseg(V[a, 0], V[a, 1], V[b, 0], V[b, 1], OP[o, 0], OP[o, 1], OQ[o, 0], OQ[o, 1])
        d1[k] = d; s1[k] = s; t1[k] = t
    d2 = np.empty(n2); s2 = np.empty(n2); t2 = np.empty(n2)
    for k in range(n2):
        e = ME1[k]; f = ME2[k]
        a = E[e, 0]; b = E[e, 1]; c = E[f, 0]; dd = E[f, 1]
        d, s, t = segseg(V[a, 0], V[a, 1], V[b, 0], V[b, 1], V[c, 0], V[c, 1], V[dd, 0], V[dd, 1])
        d2[k] = d; s2[k] = s; t2[k] = t
    return d1, s1, t1, d2, s2, t2


# ---------------------------------------------------------------------------------------------- the model
class Model:
    """see module doc.  fixed: route dict of everything that does not move (every net); mov: route dict of the movable
    copper.  box: (x0, y0, x1, y1) the movable box; vertices outside are pinned and free vertices are clamped to it.
    margin: extra clearance the legaliser aims for (mm).  move_vias: the movable copper's vias become vertices (shared
    by the track ends at their centre on every layer) with a zero-length pseudo-edge (layer "*", width = via
    diameter) that carries the via rules; otherwise they are fixed obstacles."""

    def __init__(self, R, fixed, mov, box, margin=0.001, move_vias=True, pad_slide=0.15):
        self.R = R
        self.g = R.g
        self.box = tuple(box)
        self.margin = margin
        self.layers = list(self.g.layers)
        self.lid = {l: i for i, l in enumerate(self.layers)}
        self.fixed = fixed
        self.mov_vias = [dict(v) for v in mov.get("vias", [])]
        self.move_vias = move_vias
        self.pad_slide = pad_slide
        self.vreg = {}          # vertex -> (N (k, 2), H (k)): a track end inside its own pad may slide in it: N x <= H
        self.allm = (1 << len(self.layers)) - 1
        self._build_vertices(mov["segments"])
        self._build_obstacles()
        self._pin()
        self.V0 = self.V.copy()

    # ------------------------------------------------------------------ vertices / edges
    def _vid(self, net, layer, p):
        k = (net, layer, round(p[0] / EPS_V), round(p[1] / EPS_V))
        if k not in self._vk:
            self._vk[k] = len(self._V)
            self._V.append([float(p[0]), float(p[1])])
            self._vnet.append(net); self._vlay.append(layer)
        return self._vk[k]

    def _build_vertices(self, segs):
        self._vk = {}
        self._V, self._vnet, self._vlay = [], [], []
        E, en, el, ew = [], [], [], []
        self.via_v = []
        if self.move_vias:
            for q in self.mov_vias:
                k0 = ("*", q["net"], round(q["x"] / EPS_V), round(q["y"] / EPS_V))
                if k0 in self._vk:
                    self.via_v.append(self._vk[k0]); continue
                v = len(self._V)
                self._vk[k0] = v
                self._V.append([float(q["x"]), float(q["y"])]); self._vnet.append(q["net"]); self._vlay.append("*")
                for L in self.layers:
                    self._vk.setdefault((q["net"], L, round(q["x"] / EPS_V), round(q["y"] / EPS_V)), v)
                self.via_v.append(v)
                E.append([v, v]); en.append(q["net"]); el.append("*"); ew.append(float(q["d"]))
        for s in segs:
            if tuple(s["a"]) == tuple(s["b"]):
                continue
            a = self._vid(s["net"], s["layer"], s["a"]); b = self._vid(s["net"], s["layer"], s["b"])
            if a == b:
                continue
            E.append([a, b]); en.append(s["net"]); el.append(s["layer"]); ew.append(float(s["w"]))
        self.V = np.array(self._V, dtype=float).reshape(-1, 2)
        self.E = np.array(E, dtype=np.int64).reshape(-1, 2)
        self.enet, self.elay, self.ew = en, el, np.array(ew, dtype=float)
        self.vnet, self.vlay = self._vnet, self._vlay
        self.free = np.ones(len(self.V), dtype=bool)
        self.edir = np.zeros((len(self.E), 2))          # fixed direction (compact.py), 0 = none
        self.eorig = list(range(len(self.E)))            # input segment of every edge (split-invariant metrics)
        self.eseg0 = [(tuple(self.V[a]), tuple(self.V[b])) for a, b in self.E]
        self._lcache = {}
        self.evia = {}                                   # via pseudo-edge -> via dict
        for i, v in enumerate(self.via_v):
            for e in range(len(self.E)):
                if self.E[e][0] == v and self.E[e][1] == v:
                    self.evia[e] = self.mov_vias[i]
        # T-junctions: a vertex lying on another same-net same-layer edge's centreline (or within its copper):
        # split that edge there (snap the vertex onto the centreline)
        changed = True
        while changed:
            changed = False
            for v in range(len(self.V)):
                for e in range(len(self.E)):
                    a, b = self.E[e]
                    if v in (a, b) or self.enet[e] != self.vnet[v] or self.elay[e] != self.vlay[v]:
                        continue
                    P, A, B = self.V[v], self.V[a], self.V[b]
                    d, s = _pt_seg(P, A, B)
                    if d <= self.ew[e] / 2 + 1e-9 and 1e-6 < s < 1 - 1e-6 and self._deg(v) == 1:
                        self.V[v] = A + (B - A) * s
                        self.split_edge(e, v)
                        changed = True
                        break
                if changed:
                    break

    def _deg(self, v):
        return int(np.sum(self.E == v))

    def add_vertex(self, p, net, layer, free=True):
        self.V = np.vstack([self.V, np.asarray(p, dtype=float)[None]])
        if hasattr(self, "V0"):
            self.V0 = np.vstack([self.V0, np.asarray(p, dtype=float)[None]])
        self.free = np.append(self.free, free)
        self.vnet.append(net); self.vlay.append(layer)
        return len(self.V) - 1

    def split_edge(self, e, v, dir2=None):
        """edge e = (a, b) -> (a, v) and (v, b): (v, b) is a new edge appended at the end."""
        a, b = self.E[e]
        self.E[e] = [a, v]
        self.E = np.vstack([self.E, np.array([[v, b]], dtype=np.int64)])
        self.enet.append(self.enet[e]); self.elay.append(self.elay[e]); self.ew = np.append(self.ew, self.ew[e])
        self.edir = np.vstack([self.edir, self.edir[e][None] if dir2 is None else np.asarray(dir2)[None]])
        self.eorig.append(self.eorig[e])
        return len(self.E) - 1

    def insert_edge(self, a, b, e_like, direction=None):
        self.E = np.vstack([self.E, np.array([[a, b]], dtype=np.int64)])
        self.enet.append(self.enet[e_like]); self.elay.append(self.elay[e_like])
        self.ew = np.append(self.ew, self.ew[e_like])
        self.edir = np.vstack([self.edir, np.zeros((1, 2)) if direction is None else np.asarray(direction)[None]])
        self.eorig.append(self.eorig[e_like])
        return len(self.E) - 1

    # ------------------------------------------------------------------ obstacles
    def _build_obstacles(self):
        R, g = self.R, self.g
        P, Q, rad, onet, olay, okind, oinfo = [], [], [], [], [], [], []
        allm = (1 << len(self.layers)) - 1

        def add(p, q, r, net, lm, kind, info=None):
            P.append(p); Q.append(q); rad.append(r); onet.append(net); olay.append(lm); okind.append(kind)
            oinfo.append(info)
        for s in self.fixed["segments"]:
            add(s["a"], s["b"], s["w"] / 2, s["net"], 1 << self.lid[s["layer"]], "track",
                (R.clr(s["net"]),))
        for v in list(self.fixed["vias"]) + ([] if self.move_vias else self.mov_vias):
            add((v["x"], v["y"]), (v["x"], v["y"]), v["d"] / 2, v["net"], allm, "via",
                (R.clr(v["net"]), v["drill"] / 2))
        for p in g.pads:
            if p["kind"] == "npth" or not p["layers"]:
                continue
            lm = 0
            for l in p["layers"]:
                lm |= 1 << l
            if "core" in p:
                G, r = p["core"], p["core_r"]
            else:
                G, r = p["poly"], 0.0
            for a, b in _edges_of(G):
                add(a, b, r, p["net"], lm, "pad", p)
            if p["kind"] == "pth" and p.get("drill", 0) > 0:
                add((p["X"], p["Y"]), (p["X"], p["Y"]), p["drill"] / 2, p["net"], allm, "drill", None)
        for h in g.holes:
            G = g.hole_geom(h)
            c = list(G.coords)
            add(c[0], c[-1], h[2], None, allm, "hole", None)
        for a, b in _edges_of(g.outline):
            add(a, b, 0.0, None, allm, "edge", None)
        self.OP = np.array(P, dtype=float).reshape(-1, 2)
        self.OQ = np.array(Q, dtype=float).reshape(-1, 2)
        self.orad = np.array(rad, dtype=float)
        self.onet, self.olay, self.okind, self.oinfo = onet, olay, okind, oinfo
        self.otree = shapely.STRtree([LineString([tuple(a), tuple(b)]) if tuple(a) != tuple(b) else Point(tuple(a))
                                      for a, b in zip(P, Q)])
        self._fpx_cache = {}

    def _pin(self):
        """pin vertices that carry connectivity; split movable edges at own anchors lying on their copper."""
        R, g = self.R, self.g
        x0, y0, x1, y1 = self.box
        # anchors: own pad centres, own via centres, fixed own-track ends (with their join radius)
        anchors = []        # (net, layer set, point, join radius beyond the track half width)
        for p in g.pads:
            if p["net"] and p["kind"] != "npth" and p["layers"]:
                anchors.append((p["net"], {g.layers[l] for l in p["layers"]}, (p["X"], p["Y"]), 0.0))
        for v in list(self.fixed["vias"]) + ([] if self.move_vias else self.mov_vias):
            anchors.append((v["net"], set(self.layers), (v["x"], v["y"]), 0.0))
        for s in self.fixed["segments"]:
            for e in (s["a"], s["b"]):
                anchors.append((s["net"], {s["layer"]}, tuple(e), s["w"] / 2))
        byk = {}
        for an in anchors:
            byk.setdefault(an[0], []).append(an)
        e = 0
        while e < len(self.E):
            hit = False
            for (net, ls, pt, jr) in byk.get(self.enet[e], []):
                if self.elay[e] not in ls or e in self.evia:
                    continue
                a, b = self.E[e]
                d, s = _pt_seg(np.asarray(pt, dtype=float), self.V[a], self.V[b])
                if d <= self.ew[e] / 2 + jr + 1e-6 and 0 < s < 1:
                    L = np.linalg.norm(self.V[b] - self.V[a])
                    if s * L < 1e-3 or (1 - s) * L < 1e-3:
                        continue
                    v = self.add_vertex(self.V[a] + (self.V[b] - self.V[a]) * s, net, self.elay[e], free=False)
                    self.split_edge(e, v)
                    hit = True
                    break
            if not hit:
                e += 1
        # vertices: outside box, touching own fixed copper / own pads / own vias
        fx = {}
        for s in self.fixed["segments"]:
            fx.setdefault((s["net"], s["layer"]), []).append(s)
        pads = {}
        for p in g.pads:
            if p["net"] and p["kind"] != "npth":
                for l in p["layers"]:
                    pads.setdefault((p["net"], g.layers[l]), []).append(p)
        vias = {}
        for v in list(self.fixed["vias"]) + self.mov_vias:
            vias.setdefault(v["net"], []).append(v)
        wmax = {}
        for e in range(len(self.E)):
            if e in self.evia:
                continue
            for v in self.E[e]:
                wmax[v] = max(wmax.get(v, 0.0), self.ew[e])
        vvert = {v: self.mov_vias[i] for i, v in enumerate(self.via_v)}
        for v in range(len(self.V)):
            if not self.free[v]:
                continue
            x, y = self.V[v]
            net, lay = self.vnet[v], self.vlay[v]
            w2 = wmax.get(v, 0.0) / 2
            pin = not (x0 < x < x1 and y0 < y < y1)
            P_ = Point(x, y)
            if lay == "*":
                # a movable via: pinned when it touches own fixed copper / pads / other vias, or a movable track end
                # of its net that is not at its centre (that join would break when the via moves)
                q = vvert[v]
                r = q["d"] / 2
                if not pin:
                    pin = any((LineString([tuple(s["a"]), tuple(s["b"])]) if tuple(s["a"]) != tuple(s["b"])
                               else Point(s["a"])).distance(P_) <= s["w"] / 2 + r + 1e-6
                              for L in self.layers for s in fx.get((net, L), []))
                if not pin:
                    pin = any(p["poly"].distance(P_) <= r + 1e-6 for L in self.layers for p in pads.get((net, L), []))
                if not pin:
                    pin = any(math.hypot(o["x"] - x, o["y"] - y) <= o["d"] / 2 + r + 1e-6 for o in vias.get(net, [])
                              if o is not q and o not in self.mov_vias)
                if not pin:
                    for u in range(len(self.V)):
                        if u != v and self.vnet[u] == net and self.vlay[u] != "*" and \
                                math.hypot(*(self.V[u] - self.V[v])) <= r + wmax.get(u, 0) / 2 + 1e-6:
                            pin = True; break
                self.free[v] = not pin
                continue
            if not pin:
                for s in fx.get((net, lay), []):
                    G = LineString([tuple(s["a"]), tuple(s["b"])]) if tuple(s["a"]) != tuple(s["b"]) else Point(s["a"])
                    if G.distance(P_) <= s["w"] / 2 + w2 + 1e-6:
                        pin = True; break
            if not pin:
                hits = [p for p in pads.get((net, lay), []) if p["poly"].distance(P_) <= w2 + 1e-6]
                if hits:
                    reg = self._pad_region(hits, P_) if self.pad_slide else None
                    if reg is None:
                        pin = True
                    else:
                        self.vreg[v] = reg
            if not pin:
                for q in vias.get(net, []):
                    if math.hypot(q["x"] - x, q["y"] - y) <= q["d"] / 2 + w2 + 1e-6:
                        pin = True; break
            self.free[v] = not pin

    def _pad_region(self, hits, P_):
        """a track end inside exactly one own pad: the convex region it may slide in (the pad shape within
        pad_slide of its input position), as half-planes; None = keep it pinned."""
        if len(hits) != 1 or not hits[0]["poly"].contains(P_):
            return None
        p = hits[0]
        G = p["core"].buffer(p["core_r"], quad_segs=2) if ("core" in p and p["core_r"] > 0) else             (p["core"] if "core" in p else p["poly"])
        d = self.pad_slide
        G = G.intersection(shapely.box(P_.x - d, P_.y - d, P_.x + d, P_.y + d)).convex_hull
        if G.geom_type != "Polygon" or not G.buffer(1e-9).contains(P_):
            return None
        G = shapely.geometry.polygon.orient(G, 1.0)
        c = list(G.exterior.coords)
        N, H = [], []
        for (x0, y0), (x1, y1) in zip(c, c[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 1e-9:
                continue
            n = ((y1 - y0) / L, -(x1 - x0) / L)       # outward normal of a CCW ring
            N.append(n); H.append(n[0] * x0 + n[1] * y0)
        return (np.array(N), np.array(H))

    def region_arrays(self):
        """(RV, RN, RH) flat half-plane arrays of the pad-slide regions (numba)."""
        RV, RN, RH = [], [], []
        for v, (N, H) in sorted(self.vreg.items()):
            for k in range(len(H)):
                RV.append(v); RN.append(N[k]); RH.append(H[k])
        return (np.array(RV, dtype=np.int64), np.array(RN, dtype=float).reshape(-1, 2), np.array(RH, dtype=float))

    # ------------------------------------------------------------------ pair limits (geomcheck rules)
    def _pc(self, a, b):
        pc = geomcheck.pair_clearances(self.R)
        return pc.get(frozenset((a, b))) if pc else None

    def elm(self, e):
        return self.allm if e in self.evia else 1 << self.lid[self.elay[e]]

    def lim_edge_obst(self, e, o):
        k = (0, self.eorig[e], o)
        if k not in self._lcache:
            self._lcache[k] = self._lim_edge_obst(e, o)
        return self._lcache[k]

    def lim_edge_edge(self, e, f):
        k = (1, self.eorig[e], self.eorig[f])
        if k not in self._lcache:
            self._lcache[k] = self._lim_edge_edge(e, f)
        return self._lcache[k]

    def _lim_edge_obst(self, e, o):
        """required centreline distance of movable edge e to obstacle o (None: no rule)."""
        R = self.R
        net = self.enet[e]
        on = self.onet[o]
        if on == net or not (self.olay[o] & self.elm(e)):
            return None
        if e in self.evia:
            return self._lim_via_obst(e, o)
        if self.okind[o] == "drill":
            return None
        r = self.ew[e] / 2
        cl = R.clr(net)
        kind = self.okind[o]
        if kind == "hole":
            return R.HOLE_CLR + r + self.orad[o]
        if kind == "edge":
            return getattr(R, "edge_net", {}).get(net, R.EDGE) + r
        if kind == "track":
            lim = max(cl, self.oinfo[o][0])
            pv = self._pc(net, on)
            if pv is not None:
                lim = min(lim, pv)
            return lim + r + self.orad[o]
        if kind == "via":
            lim = max(cl, self.oinfo[o][0])
            pv = self._pc(net, on)
            if pv is not None:
                lim = min(lim, pv)
            return max(lim + self.orad[o], R.HOLE_CLR + self.oinfo[o][1]) + r
        # pad
        q = self.oinfo[o]
        ae = geomcheck._ae(q) if "core" in q else geomcheck.PAD_ARC_ERR
        lim = max(cl, max(R.clr(q["net"]), q.get("cfl") or 0.0, q.get("mask_exp") or 0.0) + ae)
        ovr = bool(getattr(R, "TRUE", False)) and q.get("ovr") is not None
        if ovr:
            lim = max(q["ovr"], q.get("mask_exp") or 0.0) + ae
        if R.su.get("fp_exit_base_clr") and not ovr and self._fpx(e, q):
            lim = max(R.CLR, q.get("cfl") or 0.0, q.get("mask_exp") or 0.0) + ae
        pv = None if ovr else self._pc(net, q["net"])
        if pv is not None:
            lim = min(lim, max(pv, q.get("mask_exp") or 0.0) + ae)
        return lim + r + self.orad[o]

    def _lim_via_obst(self, e, o):
        R = self.R
        q = self.evia[e]
        net, r, hr = q["net"], q["d"] / 2, q["drill"] / 2
        kind, ro = self.okind[o], self.orad[o]
        if kind == "hole":
            return R.HOLE_CLR + r + ro
        if kind == "edge":
            return getattr(R, "edge_net", {}).get(net, R.EDGE) + r
        if kind == "drill":
            return R.H2H + hr + ro
        if kind in ("track", "via"):
            lim = max(R.clr(net), self.oinfo[o][0])
            pv = self._pc(net, self.onet[o])
            if pv is not None:
                lim = min(lim, pv)
            D = max(lim + r + ro, R.HOLE_CLR + hr + ro)
            if kind == "via":
                D = max(D, R.HOLE_CLR + self.oinfo[o][1] + r, R.H2H + hr + self.oinfo[o][1])
            return D
        p = self.oinfo[o]
        ae = geomcheck._ae(p) if "core" in p else geomcheck.PAD_ARC_ERR
        lim = max(R.clr(net), max(R.clr(p["net"]), p.get("cfl") or 0.0, p.get("mask_exp") or 0.0) + ae)
        ovr = bool(getattr(R, "TRUE", False)) and p.get("ovr") is not None
        if ovr:
            lim = max(p["ovr"], p.get("mask_exp") or 0.0) + ae
        pv = None if ovr else self._pc(net, p["net"])
        if pv is not None:
            lim = min(lim, max(pv, p.get("mask_exp") or 0.0) + ae)
        return max(lim + r + ro, R.HOLE_CLR + hr + ro)

    def _fpx(self, e, q):
        """geomcheck's pin-exit rule: the segment touches a pad of its own net on the same part (input geometry of
        the segment's original edge chain; cached per (net, ref, edge))."""
        k = (self.eorig[e], q["ref"])
        if k not in self._fpx_cache:
            A, B = self.eseg0[self.eorig[e]]
            G = LineString([A, B]) if A != B else Point(A)
            self._fpx_cache[k] = any(p["ref"] == q["ref"] and p["poly"].intersects(G)
                                     for p in self.g.pads if p["net"] == self.enet[e])
        return self._fpx_cache[k]

    def _lim_edge_edge(self, e, f):
        if self.enet[e] == self.enet[f] or not (self.elm(e) & self.elm(f)):
            return None
        R = self.R
        lim = max(R.clr(self.enet[e]), R.clr(self.enet[f]))
        pv = self._pc(self.enet[e], self.enet[f])
        if pv is not None:
            lim = min(lim, pv)
        D = lim + self.ew[e] / 2 + self.ew[f] / 2
        ve, vf = self.evia.get(e), self.evia.get(f)
        if ve is not None:
            D = max(D, R.HOLE_CLR + ve["drill"] / 2 + self.ew[f] / 2)
        if vf is not None:
            D = max(D, R.HOLE_CLR + vf["drill"] / 2 + self.ew[e] / 2)
        if ve is not None and vf is not None:
            D = max(D, R.H2H + ve["drill"] / 2 + vf["drill"] / 2)
        return D

    # ------------------------------------------------------------------ pairs
    def pairs(self, reach=0.3):
        """pairs within D + reach of the current geometry: (PE, PO, PD, ME1, ME2, MD) numpy arrays.  Candidates are
        found per input segment (all its pieces together: beads / jogs share one rule), with the largest possible D,
        then expanded to the pieces and filtered by the exact centreline distance (numba)."""
        A = lambda x, t: np.array(x, dtype=t)
        z, zf = A([], np.int64), A([], float)
        if len(self.E) == 0:
            return (z, z, zf, z, z, zf)
        eo = np.asarray(self.eorig, dtype=np.int64)
        gids = sorted(set(eo.tolist()))
        gedges = [np.flatnonzero(eo == g) for g in gids]
        ggeo = []
        for es in gedges:
            parts = []
            for e in es:
                a, b = self.E[e]
                parts.append(LineString([tuple(self.V[a]), tuple(self.V[b])]) if np.any(self.V[a] != self.V[b])
                             else Point(tuple(self.V[a])))
            ggeo.append(shapely.union_all(parts) if len(parts) > 1 else parts[0])
        R = self.R
        wmax = float(self.ew.max(initial=0.0)) / 2
        base = max(R.CLR_MAX, R.HOLE_CLR, R.H2H, R.EDGE) + 0.05 + wmax + reach
        I = self.otree.query(ggeo, predicate="dwithin", distance=base + float(self.orad.max(initial=0.0)))
        PE, PO, PD = [z], [z], [zf]
        for gi, o in zip(I[0].tolist(), I[1].tolist()):
            es = gedges[gi]
            D = self.lim_edge_obst(int(es[0]), o)
            if D is not None:
                PE.append(es); PO.append(np.full(len(es), o, dtype=np.int64)); PD.append(np.full(len(es), D))
        tr = shapely.STRtree(ggeo)
        J = tr.query(ggeo, predicate="dwithin", distance=base + wmax)
        ME1, ME2, MD = [z], [z], [zf]
        for gi, hi in zip(J[0].tolist(), J[1].tolist()):
            if hi <= gi:
                continue
            D = self.lim_edge_edge(int(gedges[gi][0]), int(gedges[hi][0]))
            if D is not None:
                e1, e2 = np.meshgrid(gedges[gi], gedges[hi], indexing="ij")
                ME1.append(e1.ravel()); ME2.append(e2.ravel()); MD.append(np.full(e1.size, D))
        PE, PO, PD = np.concatenate(PE), np.concatenate(PO), np.concatenate(PD)
        ME1, ME2, MD = np.concatenate(ME1), np.concatenate(ME2), np.concatenate(MD)
        d1, _, _, d2, _, _ = pair_dists(self.V, self.E, self.OP, self.OQ, PE, PO, ME1, ME2)
        k1 = d1 < PD + reach
        k2 = d2 < MD + reach
        return (PE[k1], PO[k1], PD[k1], ME1[k2], ME2[k2], MD[k2])

    def evaluate(self, pr, tol=2e-4):
        """(violating pairs, total deficit, crossing pairs, worst deficit) of the current geometry.  Pairs are counted
        per (input segment, obstacle / input segment) with their worst deficit, so splitting an edge (beads, jogs)
        does not change the numbers."""
        PE, PO, PD, ME1, ME2, MD = pr
        d1, _, _, d2, _, _ = pair_dists(self.V, self.E, self.OP, self.OQ, PE, PO, ME1, ME2)
        eo = np.asarray(self.eorig, dtype=np.int64)
        g = {}
        cr = set()
        for k in np.flatnonzero(PD - d1 > tol):
            key = (0, int(eo[PE[k]]), int(PO[k]))
            g[key] = max(g.get(key, 0.0), float(PD[k] - d1[k]))
            if d1[k] < 1e-9:
                cr.add(key)
        for k in np.flatnonzero(MD - d2 > tol):
            a, b = sorted((int(eo[ME1[k]]), int(eo[ME2[k]])))
            key = (1, a, b)
            g[key] = max(g.get(key, 0.0), float(MD[k] - d2[k]))
            if d2[k] < 1e-9:
                cr.add(key)
        return len(g), float(sum(g.values())), len(cr), max(g.values(), default=0.0)

    # ------------------------------------------------------------------ output
    def copper(self):
        out = []
        for e, (a, b) in enumerate(self.E):
            A, B = self.V[a], self.V[b]
            if e in self.evia or np.hypot(*(B - A)) < 1e-7:
                continue
            out.append(dict(net=self.enet[e], layer=self.elay[e], w=float(self.ew[e]),
                            a=[round(float(A[0]), 6), round(float(A[1]), 6)],
                            b=[round(float(B[0]), 6), round(float(B[1]), 6)]))
        return dict(segments=out, vias=self.vias_out())

    def vias_out(self):
        out = [dict(v) for v in self.mov_vias]
        if self.move_vias:
            for i, v in enumerate(self.via_v):
                out[i]["x"] = round(float(self.V[v, 0]), 6); out[i]["y"] = round(float(self.V[v, 1]), 6)
        return out

    def clamp_box(self, V):
        x0, y0, x1, y1 = self.box
        V[:, 0] = np.clip(V[:, 0], x0, x1)
        V[:, 1] = np.clip(V[:, 1], y0, y1)
        return V


def _pt_seg(P, A, B):
    d = B - A
    L2 = float(d @ d)
    s = 0.0 if L2 < 1e-18 else min(1.0, max(0.0, float((P - A) @ d) / L2))
    return float(np.hypot(*(A + d * s - P))), s


def _edges_of(G):
    """centreline capsule edges of a geometry (Point -> one degenerate edge)."""
    if G is None or G.is_empty:
        return []
    if G.geom_type == "Point":
        return [((G.x, G.y), (G.x, G.y))]
    if G.geom_type in ("LineString", "LinearRing"):
        c = list(G.coords)
        return [(c[i], c[i + 1]) for i in range(len(c) - 1)] if len(c) > 1 else [(c[0], c[0])]
    if G.geom_type == "Polygon":
        out = _edges_of(G.exterior)
        for r in G.interiors:
            out += _edges_of(r)
        return out
    if hasattr(G, "geoms"):
        return [e for g in G.geoms for e in _edges_of(g)]
    return []


# ---------------------------------------------------------------------------------------------- metrics
def crossings(segs_new, segs_all, merge=0.3):
    """centreline crossings of new segments with other-net same-layer segments, counted as distinct spots: crossing
    points of the same net pair and layer within merge mm are one spot (splitting a segment does not change it)."""
    keep = [s for s in segs_all if tuple(s["a"]) != tuple(s["b"])]
    tr = shapely.STRtree([LineString([tuple(s["a"]), tuple(s["b"])]) for s in keep])
    pts = {}
    for s in segs_new:
        if tuple(s["a"]) == tuple(s["b"]):
            continue
        G = LineString([tuple(s["a"]), tuple(s["b"])])
        for j in tr.query(G, predicate="intersects"):
            t = keep[int(j)]
            if t["net"] != s["net"] and t["layer"] == s["layer"]:
                X = G.intersection(LineString([tuple(t["a"]), tuple(t["b"])]))
                c = X.representative_point()
                pts.setdefault((tuple(sorted((s["net"], t["net"]))), s["layer"]), []).append((c.x, c.y))
    n = 0
    for P in pts.values():
        reps = []
        for p in P:
            if not any(math.dist(p, q) <= merge for q in reps):
                reps.append(p)
        n += len(reps)
    return n


def displacement(old_segs, new_segs):
    """(max, mean) per (net, layer) Hausdorff distance between old and new copper, and the length change (mm)."""
    by = {}
    for tag, segs in (("o", old_segs), ("n", new_segs)):
        for s in segs:
            if tuple(s["a"]) != tuple(s["b"]):
                by.setdefault((s["net"], s["layer"]), {"o": [], "n": []})[tag].append(
                    LineString([tuple(s["a"]), tuple(s["b"])]))
    hs = []
    for k, d in by.items():
        if d["o"] and d["n"]:
            hs.append(shapely.MultiLineString(d["o"]).hausdorff_distance(shapely.MultiLineString(d["n"])))
    L = lambda segs: sum(math.dist(s["a"], s["b"]) for s in segs)
    return (max(hs, default=0.0), (sum(hs) / len(hs)) if hs else 0.0, L(new_segs) - L(old_segs))


# ---------------------------------------------------------------------------------------------- post-stage driver
def clusters(viol, link=1.5):
    """single-link clusters of violation points (mm) -> list of index lists, largest first."""
    pts = [(v[3], v[4]) for v in viol]
    par = list(range(len(pts)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if math.dist(pts[i], pts[j]) <= link:
                par[f(i)] = f(j)
    out = {}
    for i in range(len(pts)):
        out.setdefault(f(i), []).append(i)
    return sorted(out.values(), key=lambda c: (-len(c), min(c)))


# deterministic mode: per cluster, besides its solver's own charges (fitted on wall time, I019_I021_integration.md)
CL_S = 0.5
CL_SEG_S = 0.045


def legalise_route(R, route, solve, pad=1.0, link=1.5, skip_nets=(), budget_s=600.0, cluster_s=60.0, log=None):
    """post-stage: legalise every violation cluster of a whole route with
    `solve(Model, budget_s, score) -> (copper, info)` (score(copper) = the local exact count, for keep-best).
    Per cluster (single-link `link` mm of the geomcheck items, largest first): box = cluster bbox + pad; movable =
    every track segment (except skip_nets) with an endpoint in the box and every via inside it; accepted only if the
    exact violations near the box drop, no centreline crossing is added and no moved net gains an island
    (pull.net_islands).  Returns (new route, info)."""
    import time
    import determ
    import exactroute as X
    import pull
    t0 = determ.now()
    tw = time.time()
    cur = dict(segments=[dict(s) for s in route["segments"]], vias=[dict(v) for v in route["vias"]])
    v0 = geomcheck.check(R, cur)
    cls = clusters([v for v in v0 if not str(v[1]).startswith("<")], link)
    acc = []
    for ci, idx in enumerate(cls):
        if determ.now() - t0 > budget_s:
            break
        tc = time.time()
        pts = [(v0[i][3], v0[i][4]) for i in idx]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        box = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)

        def inb(p):
            return box[0] < p[0] < box[2] and box[1] < p[1] < box[3]
        mov, fix = [], []
        for s in cur["segments"]:
            (mov if s["net"] not in skip_nets and (inb(s["a"]) or inb(s["b"])) else fix).append(s)
        mv, fv = [], []
        for v in cur["vias"]:
            (mv if v["net"] not in skip_nets and inb((v["x"], v["y"])) else fv).append(v)
        if not mov:
            continue
        nets = {s["net"] for s in mov} | {v["net"] for v in mv}

        def assemble(cu):
            return dict(segments=fix + cu["segments"], vias=fv + cu["vias"])

        def score(cu):
            return len(X.local_check(R, assemble(cu), nets, box))
        try:
            M = Model(R, dict(segments=fix, vias=fv), dict(segments=mov, vias=mv), box)
            cu, inf = solve(M, cluster_s, score)
        except Exception as ex:                  # noqa: BLE001  (research driver: record and go on)
            acc.append(dict(cluster=ci, n=len(idx), error=repr(ex)[:200]))
            continue
        tc_s = time.time()
        new = assemble(cu)
        before = X.local_check(R, cur, nets, box)
        after = X.local_check(R, new, nets, box)
        cb = crossings(mov, cur["segments"])
        ca = crossings(cu["segments"], new["segments"])

        def isl(rt, n):
            return pull.net_islands(R, n, [s for s in rt["segments"] if s["net"] == n],
                                    [v for v in rt["vias"] if v["net"] == n])
        isl_ok = all(isl(new, n) <= isl(cur, n) for n in sorted(nets))
        ok = len(after) < len(before) and ca <= cb and isl_ok
        if determ.ON:
            determ.charge(CL_S + CL_SEG_S * len(mov))
        acc.append(dict(cluster=ci, n=len(idx), box=[round(b, 3) for b in box], before=len(before), after=len(after),
                        cross=[cb, ca], islands_ok=isl_ok, accepted=ok, nmov=len(mov),
                        overhead_s=round(time.time() - tc_s + (tc_s - tc - float(inf.get("time_s") or 0.0)), 3),
                        round_stats=inf.get("round_stats"),
                        model=[inf.get("model_before"), inf.get("model_after")]))
        if log:
            log("cluster %d (%d items): local %d -> %d, cross %d -> %d, islands %s, %s" % (
                ci, len(idx), len(before), len(after), cb, ca, "ok" if isl_ok else "LOST", "accept" if ok else "reject"))
        if ok:
            cur = new
    v1 = geomcheck.check(R, cur)
    return cur, dict(viol_before=len(v0), viol_after=len(v1), clusters=acc, time_s=round(time.time() - tw, 1))
