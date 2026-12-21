"""router.py - generic negotiated-congestion grid router (PathFinder), board-agnostic port of v6's pathfinder2.

Occupancy is stored as centreline cells per width class (cen[k, layer]) plus via centres (vcen).  A candidate
centreline cell of width w conflicts with foreign centreline cells of class k within w/2 + CLR + w_k/2 (+ vias
within VIA_RC + w/2); a candidate via checks VIA_RC + w_k/2 against tracks on every layer and VIA_VIA against
other vias.  Distances are cell-centre to cell-centre, so they hold exactly for the exported geometry (plus CLR_M
for the sub-cell error of 45-degree runs).  Pads, holes, the board edge and rule areas are exact shapely distances.

Nets:
  * signal nets (>= 2 pads, not a plane net): a Steiner-ish tree, grown pad by pad from the routed tree
  * plane nets (setup["planes"]): every SMD pad gets its own stub net "<net>#<ref>.<pad>.<k>" from the pad to a
    via that lands inside the net's plane region; PTH pads connect to the plane through the zone (no copper)
One width per net (setup widths; never above the narrowest pad: no necking).
"""
import math, time, random
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import correlate, maximum_filter
import shapely
from numba import njit
from grid import Grid, mkpoly, npth_slot as grid_npth_slot
import determ


@njit(cache=True)
def _stamp(T, ls, ii, jj, di, dj, sgn):
    """T[l, i + di, j + dj] += sgn for every cell (ls, ii, jj) and kernel offset (di, dj) (clipped at the edges)."""
    H = T.shape[1]; W = T.shape[2]
    for c in range(len(ii)):
        l = ls[c]; i = ii[c]; j = jj[c]
        for k in range(len(di)):
            a = i + di[k]; b = j + dj[k]
            if 0 <= a < H and 0 <= b < W:
                T[l, a, b] += sgn


@njit(cache=True)
def _unstamp_win(occ, vocc, idx, ni, nj, i0, j0, di, dj, vdi, vdj, via, sgn):
    """the part of _foot_delta's stamps that falls into a window (origin i0, j0) for one query class: track cells
    (via=False: flat idx, occ on the cell's layer) or vias (via=True: idx = i * nj + j, occ on every layer); vocc
    gets the via-map stamp.  Same integer sums as stamping the whole board and slicing."""
    NL = occ.shape[0]; H = occ.shape[1]; W = occ.shape[2]
    R = 0
    for k in range(len(di)):
        R = max(R, abs(di[k]), abs(dj[k]))
    for k in range(len(vdi)):
        R = max(R, abs(vdi[k]), abs(vdj[k]))
    nij = ni * nj
    for c in range(len(idx)):
        f = idx[c]
        if via:
            l = 0; i = f // nj - i0; j = f % nj - j0
        else:
            l = f // nij; i = (f // nj) % ni - i0; j = f % nj - j0
        if i < -R or i >= H + R or j < -R or j >= W + R:
            continue
        for k in range(len(di)):
            a = i + di[k]; b = j + dj[k]
            if 0 <= a < H and 0 <= b < W:
                if via:
                    for m in range(NL):
                        occ[m, a, b] += sgn
                else:
                    occ[l, a, b] += sgn
        for k in range(len(vdi)):
            a = i + vdi[k]; b = j + vdj[k]
            if 0 <= a < H and 0 <= b < W:
                vocc[a, b] += sgn


@njit(cache=True)
def _stamp_all(T, ii, jj, di, dj, sgn):
    """T[:, i + di, j + dj] += sgn (a via: every layer)."""
    NL = T.shape[0]; H = T.shape[1]; W = T.shape[2]
    for c in range(len(ii)):
        i = ii[c]; j = jj[c]
        for k in range(len(di)):
            a = i + di[k]; b = j + dj[k]
            if 0 <= a < H and 0 <= b < W:
                for l in range(NL):
                    T[l, a, b] += sgn

SUB = "\t"         # sub-net separator (plane stubs: net + SUB + "ref.pad.k"); KiCad net names may contain "#"
SLACK = -0.0005       # exported coordinates are exact, so exactly-at-limit is legal
CLR_M = 0.02          # grid error margin on track-track clearance (segment-to-segment vs centre-to-centre; 0.0143 seen at 0.1 mm)
PAD_M = 0.015         # pad clearance margin: a unit step between two legal cells can pass ~0.014 closer to a pad corner
VIA_COST_MM = 1.6     # a via costs this much track length
FAILS_MAX = 3
PF_MAX = 200.0        # present-congestion factor cap (history does the rest)


REACH_MIN = 20000      # window cells (H * W) from which _search_dir runs the reachability pre-check (I134)
_ST8 = np.ones((3, 3), bool)


def reach_possible(blocked, vo, src, tmask):
    """I134: can any target state be reached from any source at all?  A necessary condition for astar.search: free
    cells joined by the 8 moves on each layer (scipy label) and between layers at via sites (vo, where both layers
    are free), ignoring headings, bend limits and source move masks (which only remove moves).  False means the
    A* search would expand every state reachable in the window and return None; on test board V such failing searches
    (target pads walled in, e.g. split-plane balls) were ~80% of a negotiation iteration, mostly in the 30 mm
    retry window.  Exact: the result of the search is unchanged, only its time."""
    from scipy.ndimage import label
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    NL, H, W = blocked.shape
    tl, ti, tj = np.nonzero(tmask.any(axis=1))
    if len(tl) == 0:
        return True
    labs = np.zeros((NL, H, W), np.int64)
    off = 0
    for l in range(NL):
        lab, n = label(~blocked[l], structure=_ST8)
        labs[l] = np.where(lab > 0, lab + off, 0)
        off += n
    tset = set(zip(tl.tolist(), ti.tolist(), tj.tolist()))
    sl = set()
    for s in src:
        l, i, j = int(s[0]), int(s[1]), int(s[2])
        if (l, i, j) in tset:
            return True
        if labs[l, i, j]:
            sl.add(int(labs[l, i, j]))
        else:                           # a blocked source cell (axis-stub end): it leaves through its neighbours
            nb = labs[l, max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
            sl.update(int(x) for x in nb[nb > 0].ravel())
    if not sl:
        return False
    tlab = labs[tl, ti, tj]
    tlab = tlab[tlab > 0]
    if len(tlab) == 0:
        return False
    if NL > 1 and off > 1:
        vi, vj = np.nonzero(vo)
        if len(vi):
            L = labs[:, vi, vj]
            a_, b_ = [], []
            for la in range(NL):
                for lb in range(la + 1, NL):
                    k = (L[la] > 0) & (L[lb] > 0)
                    a_.append(L[la][k]); b_.append(L[lb][k])
            a_ = np.concatenate(a_); b_ = np.concatenate(b_)
            if len(a_):
                g = coo_matrix((np.ones(len(a_), np.int8), (a_, b_)), shape=(off + 1, off + 1))
                _, comp = connected_components(g, directed=False)
                return bool(np.isin(comp[tlab], comp[np.array(sorted(sl))]).any())
    return bool(np.isin(tlab, np.array(sorted(sl))).any())


def mst_len(pts):
    pts = list(pts)
    if len(pts) < 2:
        return 0.0
    P = np.array(pts); n = len(P)
    inT = np.zeros(n, bool); inT[0] = True
    d = np.hypot(*(P - P[0]).T); tot = 0.0
    for _ in range(n - 1):
        d2 = np.where(inT, np.inf, d); j = int(np.argmin(d2)); tot += d2[j]; inT[j] = True
        d = np.minimum(d, np.hypot(*(P - P[j]).T))
    return tot


class Router:
    def __init__(self, bd, su, log=print, seed=0, pairs=False):
        ae = su.get("array_escape", "auto")
        if ae == "auto":
            # I134: on by default for a board with an area array (>= 4x4 balls, one square pitch <= 1 mm; on the 41
            # benchmark extracts only test board T U30 and test board V IC1 / U10); every other board keeps the old path
            import escape
            arrs = escape.area_arrays(bd)
            ae = bool(arrs)
            if ae:
                log("array escape (auto): %s" % ", ".join("%s %d balls pitch %.2f" % (r, len(ps), p)
                                                          for r, p, ps in arrs))
        if ae:
            # (pnr/escape.py): a via and lattice offset that give the inner balls of a BGA dog-bone sites
            import escape
            su = escape.apply(bd, su, log=log)
        elif su.get("grid_align"):
            # opt-in (pnr/escape.py): lattice offset with the most pad centres on cell centres (setup half-step fix)
            import escape
            su = escape.align_grid(su, log=log)
        self.g = g = Grid(bd, su)
        self.pairs = {}                  # merged differential pairs (pnr/diffpair.py, setup "pair_mode": "merged")
        self._src_head = None            # diffpair: source cell -> heading a leg continues (middle couple)
        self.su = su
        self.log = log
        self.seed = seed
        s = self.step = g.step
        self.NL = NL = g.NL
        self.ni, self.nj = g.ni, g.nj
        self.CLR = float(su["clearance"])
        # per-net-class clearance: nets of a wider class carry the extra on both sides of their SPACING width (so any
        # pair keeps >= the larger class clearance on the grid); the exported copper uses the real width
        self.NETCLR = {n: float(c) for n, c in (su.get("net_clearance") or {}).items()}
        self.CLR_MAX = max([self.CLR] + list(self.NETCLR.values()))
        # setup "true_rules" (R6-2, opt-in): KiCad's own clearance resolution instead of the conservative model -
        #   * a pad / footprint local clearance override replaces the net-class value for every pair with that pad
        #     (KiCad: the larger of the two items' overrides, floored at the board minimum clearance);
        #   * a pair of class nets keeps max(class a, class b), not the sum of both class extras;
        #   * a via may sit next to (or overlap) a pad of its own net (only other nets' pads keep it away).
        self.TRUE = bool(su.get("true_rules"))
        # setup "band_check" (R6-1, opt-in): no lattice margin on track-track spacing (CLR_M exists because a DIAGONAL
        # unit segment passes up to ~0.014 mm closer to a lattice point than its end cells; two axis runs have no such
        # error, yet the margin costs them a whole lattice step of pitch).  The occupancy kernels use the exact
        # clearance; net_conflicts judges every diagonal unit segment (and axis segments against off-lattice corridor
        # points) by the exact point-to-segment distance instead (band_seg_bad).
        self.BAND = bool(su.get("band_check"))
        self.CLR_MT = 0.0 if self.BAND else CLR_M
        # setup "exact_space": "kicad" (R7-2, opt-in): exact pad shapes (no 2 um arc tax on exact outlines), soft
        # thermal reservations and a minimal raster margin in the exact stages (pnr/kspace.py); setup
        # "exact_engine": "gridless" (R7-1, opt-in): exactroute.connect searches a tangent graph (pnr/gridless.py)
        self.KSPACE = su.get("exact_space") == "kicad"
        self.XENGINE = su.get("exact_engine")
        if self.KSPACE:
            import kspace
            kspace.annotate_pads(g)
        self.MINCLR = float((bd.get("rules") or {}).get("min_clearance") or 0.0)
        # setup "pad_clr_add" (R7-3 relaxed negotiation, pnr/relaxed.py; default 0): extra pad clearance on top of the
        # (lowered) clearance, so a relaxed lattice keeps tracks out of pad gaps they cannot pass at the true rules
        self.PADX = float(su.get("pad_clr_add", 0.0))
        if self.TRUE:
            import fillmodel
            fpc = fillmodel._fp_clearances(bd.get("src"))
            for p in g.pads:
                o = p.get("local_clr") or fpc.get(p["ref"])
                p["ovr"] = max(float(o), self.MINCLR) if o else None
        self._local_clr_floor(bd, su)
        self.VIA_D, self.VIA_DRILL = map(float, su["via"])
        # KiCad tests hole clearance against the drill's polygon (outer arc error up to 0.005 mm): test board O v2 setup
        # (board clearance 0.127, hole clearance binding) got 0.2449 < 0.25 at exact geometry
        # setup "hole_margin" (I093, opt-in, default 0.005): KiCad 9 measures a VIA drill exactly (scratch-board test:
        # hole gap 0.2500 passes, 0.2490 is reported as 0.2490 in every direction), and 100+ human tracks / vias sit at
        # exactly the hole clearance on legal boards; 0 drops the margin
        self.HOLE_CLR = float(su["hole_clearance"]) + float(su.get("hole_margin", 0.005))
        self.EDGE = float(su["edge_clearance"])
        self.H2H = float(su.get("hole_to_hole", 0.25))
        self.DEFAULT_W = float(su["default_w"])
        self.VIA_RC = max(self.VIA_D / 2 + self.CLR, self.VIA_DRILL / 2 + self.HOLE_CLR)
        # via to via (other nets): copper clearance, hole-to-hole, and hole clearance (one via's drill to the other
        # via's copper) - whichever is largest; plus the lattice error margin
        self.VIA_VIA = max(self.VIA_D + self.CLR, self.VIA_DRILL + self.H2H,
                           self.VIA_DRILL / 2 + self.HOLE_CLR + self.VIA_D / 2) + CLR_M
        self.VIA_RC += CLR_M
        self.OWN_VIA_MIN = self.VIA_DRILL + self.H2H
        if su.get("own_via_hole_gap") is not None:
            # setup "own_via_hole_gap" (I093, opt-in): KiCad 9 does not apply hole-to-hole between two vias of the SAME
            # net (scratch-board test: 0.6 / 0.3 vias of one net with 0.1 mm between the drills pass DRC; the human
            # test board T board has 14 such pairs at 0.2 mm).  Own-net vias then keep only this drill gap (e.g. 0.1)
            self.OWN_VIA_MIN = self.VIA_DRILL + float(su["own_via_hole_gap"])
        self.VIA_COST = VIA_COST_MM / s
        self.planes = {n: ls for n, ls in su["planes"].items()}
        fb = set(su.get("pour_fallback", []))
        self.pour = {n: ls for n, ls in su.get("pour_nets", {}).items() if n not in fb and n not in self.planes}
        pstub = {tuple(x) for x in su.get("pour_pad_stub", [])}
        W = su["widths"]
        # ---- nets
        self.nets, self.width, self.viaterm = {}, {}, set()
        for net, pids in g.nets.items():
            if net in self.pour:
                for pid in pids:
                    p = g.pads[pid]
                    if p["kind"] == "pth" and p["zone_conn"] != 0:
                        continue                          # through-hole: every pour layer reaches it
                    on_pour = bool(set(p["cu"]) & set(self.pour[net]))
                    if on_pour and (p["ref"], p["num"]) not in pstub:
                        continue                          # joins the pour on its own layer (thermal)
                    if not p["layers"]:
                        continue
                    k = SUB.join([net, "%s.%s.%d" % (p["ref"], p["num"], pid)])
                    self.nets[k] = [pid]
                    w = min(W.get(net, self.DEFAULT_W), 0.3, min(p["W"], p["H"]),
                            (su.get("pad_wcap") or {}).get("%s.%s" % (p["ref"], p["num"]), 9.0))
                    self.width[k] = round(max(self.DEFAULT_W, w), 4)
                    self.viaterm.add(k)
                continue
            if net in self.planes:
                for pid in pids:
                    p = g.pads[pid]
                    if p["kind"] == "pth" and p["zone_conn"] != 0:
                        continue                    # through-hole pad: the plane zone connects it
                    if not p["layers"]:
                        continue
                    k = SUB.join([net, "%s.%s.%d" % (p["ref"], p["num"], pid)])
                    self.nets[k] = [pid]
                    w = min(W.get(net, self.DEFAULT_W), 0.3, min(p["W"], p["H"]),
                            (su.get("pad_wcap") or {}).get("%s.%s" % (p["ref"], p["num"]), 9.0))
                    self.width[k] = round(max(self.DEFAULT_W, w), 4)
                    self.viaterm.add(k)
            elif len(pids) >= 2:
                if all(not g.pads[pid]["layers"] for pid in pids):
                    continue
                self.nets[net] = list(pids)
                self.width[net] = max(float(W.get(net, self.DEFAULT_W)), self.DEFAULT_W if self.DEFAULT_W < W.get(net, 9) else 0)
        # pour ties (KiCad feedback): a pour pad its via stub did not join gets a 2-pin sub-net to the nearest pad of
        # its net that the fill does reach (not itself reported unjoined), on a shared copper layer
        bad_ = {tuple(x) for x in su.get("pour_bad", [])}
        for ent in su.get("pour_tie", []):
            ref, num = ent[:2]
            pid = next((k for k, p in enumerate(g.pads) if p["ref"] == ref and p["num"] == num), None)
            if pid is None or g.pads[pid]["net"] not in self.pour or not g.pads[pid]["layers"]:
                continue
            p = g.pads[pid]; net = p["net"]
            cand = [q for q in g.nets[net] if q != pid and g.pads[q]["layers"] and
                    (g.pads[q]["ref"], g.pads[q]["num"]) not in bad_]
            if len(ent) >= 4:           # explicit target (a pad in the main pour group)
                cand = [q for q in g.nets[net] if (g.pads[q]["ref"], g.pads[q]["num"]) == tuple(ent[2:4])] or cand
            if not cand:
                continue
            q = min(cand, key=lambda q: math.hypot(g.pads[q]["X"] - p["X"], g.pads[q]["Y"] - p["Y"]))
            k = SUB.join([net, "%s.%s.tie%s" % (ref, num, "" if len(ent) < 4 else "-%s.%s" % tuple(ent[2:4]))])
            if k in self.nets:
                continue
            self.nets[k] = [pid, q]
            w = min(W.get(net, self.DEFAULT_W), min(p["W"], p["H"]), min(g.pads[q]["W"], g.pads[q]["H"]))
            self.width[k] = round(max(self.DEFAULT_W, w), 4)
        # spoke stubs (KiCad feedback, setup["spoke_stubs"] = [[ref, pad, layer name, count, reach mm], ...]): a pad
        # the zone cannot give enough thermal spokes gets short own-net tracks from its centre out past the relief
        self.spokestub = {}
        pk = {(p["ref"], p["num"]): k for k, p in enumerate(g.pads)}
        for ref, num, lname, cnt, reach in su.get("spoke_stubs", []):
            pid = pk.get((ref, num))
            if pid is None or lname not in g.lidx:
                continue
            p = g.pads[pid]
            for c in range(int(cnt)):
                k = SUB.join([p["net"], "%s.%s.spoke%d.%s" % (ref, num, c, lname)])
                self.nets[k] = [pid]
                self.width[k] = round(max(self.DEFAULT_W, min(W.get(p["net"], self.DEFAULT_W), min(p["W"], p["H"]), 0.5)), 4)
                self.spokestub[k] = (pid, g.lidx[lname], float(reach))
        self.stitch = {}
        self.pgn = {}            # pour-group connection nets (pnr/pgn.py, setup "pour_mode": "pgn"), added at run time
        self.dropped = set()     # feedback sub-nets given up this round (they only conflicted): not missing
        for k, (snet, slayer, spts) in enumerate(su.get("stitches", [])):
            if snet not in g.nets or slayer not in g.lidx or len(spts) < 3:
                continue
            name = SUB.join([snet, "stitch%d.%s" % (k, slayer)])
            self.nets[name] = []
            self.width[name] = self.DEFAULT_W
            self.viaterm.add(name)
            self.stitch[name] = (g.lidx[slayer], shapely.Polygon(spts))
        if self.NETCLR:
            for k in list(self.width):
                x = self.xc(k)
                if x > 0:
                    self.width[k] = round(self.width[k] + 2 * x, 4)
        if pairs:
            import diffpair
            diffpair.pre(self)
        allw = sorted({round(w, 4) for w in self.width.values()} | {self.DEFAULT_W})
        self.WCLS = allw
        self.netid = {k: i for i, k in enumerate(sorted({p["net"] for p in g.pads if p["net"]}))}
        for k in self.nets:
            self.netid.setdefault(k, self.netid[k.split(SUB)[0]])
        # ---- static maps
        ni, nj = self.ni, self.nj
        self.hole_dist = np.full((ni, nj), 99.0, np.float32)
        for h in g.holes:
            self.hole_dist = np.minimum(self.hole_dist, g.hole_dist(h, g.X, g.Y))
        self.drill_dist = np.full((ni, nj), 99.0, np.float32)     # to PTH drill edges (via hole-to-hole)
        for (x, y, r) in g.drills:
            self.drill_dist = np.minimum(self.drill_dist, np.hypot(g.X - x, g.Y - y) - r)
        self.rule_keep = []                                        # rule areas: no tracks (polygon, layers)
        self._keep_cache = {}
        self.novia = np.zeros((ni, nj), bool)                      # rule areas: no vias
        self.via_ok = (g.edge > self.EDGE + self.VIA_D / 2 + 0.005) & \
                      (self.hole_dist > max(self.HOLE_CLR + self.VIA_D / 2, self.H2H + self.VIA_DRILL / 2) + 0.005) & \
                      (self.drill_dist > self.H2H + self.VIA_DRILL / 2 + 0.005)
        for z in g.bd["zones"]:
            if not z.get("rule_area"):
                continue
            poly = mkpoly(z["outline"])
            if poly is None:
                continue
            ls = [g.lidx[l] for l in z["layers"] if l in g.lidx]
            if z.get("no_tracks"):
                self.rule_keep.append((poly, ls))
            if z.get("no_vias") and ls:
                # (I136: a rule area on no copper layer - a footprint's silkscreen keep-out - forbids no via in KiCad)
                m = np.zeros((ni, nj), bool); g.stamp(m, g.sub(poly, self.VIA_D / 2 + 0.005)); self.via_ok &= ~m
                self.novia |= m
        padany = np.zeros((ni, nj), bool)
        for p in g.pads:
            if p["kind"] != "npth":
                g.stamp(padany, g.sub(p["poly"], self._via_rc(p) + 0.005))
        if not self.TRUE:
            self.via_ok &= ~padany
            self.vpad = None
        else:
            self.vpad = self._via_pad_map()
        self.via_forbid = self._plane_via_forbid()
        self.far_join = set()            # setup "plane_far_mm" (opt-in): far-pad joins of split-plane nets
        if su.get("plane_far_mm"):
            self._plane_far_join(float(su["plane_far_mm"]), float(su.get("plane_far_link_mm", 5.0)))
        self.stub_reach = self._stub_reach()     # I135: split-plane pads far from their own net's island
        self.geo_block = {}
        # solder mask openings drawn as graphics: copper exposed there may belong to one net only (else KiCad
        # reports solder_mask_bridge).  The opening's net = the single net of the pads it exposes (none: nobody).
        self.mask_keep = []                 # (polygon, routing layer, allowed net id or -9)
        self._mask_cache = {}
        self.vmask = np.full((ni, nj), -1, np.int32)
        for ms in g.bd.get("mask_shapes", []):
            poly = mkpoly(ms["poly"])
            if poly is None:
                continue
            cu = "F" if ms["layer"].startswith("F") else "B"
            lname = g.layers[0] if cu == "F" else g.layers[-1]
            if (cu == "F" and not g.bd["layers"][0]["name"] == lname) and (cu == "B" and not g.bd["layers"][-1]["name"] == lname):
                continue
            l = 0 if cu == "F" else NL - 1
            nets = {p["net"] for p in g.pads if p["kind"] != "npth" and l in p["layers"] and p["poly"].intersects(poly)}
            nets.discard(None)
            allowed = self.netid.get(next(iter(nets)), -9) if len(nets) == 1 else -9
            self.mask_keep.append((poly, l, allowed))
            i0, j0, m = g.sub(poly, self.VIA_D / 2 + 0.005)
            if m.size:
                v = self.vmask[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                v[m & (v == -1)] = allowed
        # graphic copper (copper-layer text, dimensions, logos: extract "graphic_copper"; I101): fixed copper that no
        # routed net may come within the clearance of (a no-net item: KiCad applies the track's class clearance).
        # Kept as a mask_keep entry grown by that clearance, so every consumer (router lattice, exactroute, gridless,
        # pull, geomcheck) holds it.  A shape with a net only admits copper of that net.  Boards without graphic
        # copper are unchanged.
        # I133: footprint copper (logos, pad-like shapes) is in graphic_copper too; a no-net shape touching one net's
        # pads counts as that net's copper, a net tie (touching two nets' pads) is left out (grid.graphic_net)
        from grid import graphic_net
        for gc in g.bd.get("graphic_copper", []):
            if gc.get("layer") not in g.lidx:
                continue
            gnet, gskip = graphic_net(gc)
            if gskip:
                continue
            poly = mkpoly(gc["poly"]) if gc.get("poly") else None
            if poly is None or poly.is_empty:
                continue
            poly = poly.buffer(max([self.CLR] + list(self.NETCLR.values())) + 0.005)
            l = g.lidx[gc["layer"]]
            allowed = self.netid.get(gnet, -9) if gnet else -9
            self.mask_keep.append((poly, l, allowed))
            i0, j0, m = g.sub(poly, self.VIA_D / 2 + 0.005)
            if m.size:
                v = self.vmask[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                v[m & (v == -1)] = allowed
        self.therm_hard = {tuple(k) for k in su.get("thermal_hard", [])}
        self.THERM_SOFT = 4.0           # cost per cell for a foreign track over a soft spoke reservation
        self.thermals = self._thermal_spokes()
        self._therm_cache = {}
        if self.vpad is not None:
            # true_rules: a via may sit next to its own pad, but not in its own pour pad's reserved thermal spoke
            # corridors (an own-net via there cuts the spoke off the zone: test board D C10.1 starved with a GND via 0.3 mm
            # below the pad).  vown = the net whose reserved spokes cover the site (other nets' vias: as before)
            self.vown = np.full((ni, nj), -1, np.int32)
            ppoly = {(p["ref"], p["num"]): p["poly"] for p in g.pads}
            for (poly, nid, ls, zclr, pk) in self.thermals:
                i0, j0, m = g.sub(poly, zclr + self.VIA_D / 2 + 0.005)
                if m.size:
                    if pk in ppoly:          # (a via inside the pad itself - exposed-pad vias - is not in a spoke)
                        X = g.X[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]; Y = g.Y[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                        m = m & ~shapely.contains_xy(ppoly[pk], X, Y)
                    v = self.vown[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                    v[m] = nid
        self.vtherm = np.full((ni, nj), -1, np.int32)        # via sites reserved for a pad's thermal spokes
        for (poly, nid, ls, zclr, pk) in self.thermals:
            if pk not in self.therm_hard:
                continue
            i0, j0, m = g.sub(poly, zclr + self.VIA_D / 2 + 0.005)
            if m.size:
                v = self.vtherm[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                v[m & (v == -1)] = nid
        self.owner_cache = {}
        self.esc_cu = []                # via_sites escapes as pad-like fixed copper (owner maps; ideas100 I054)
        self.cen = np.zeros((len(self.WCLS), NL, ni, nj), np.int16)
        self.vcen = np.zeros((ni, nj), np.int16)
        # incremental occupancy (replaces per-search correlation): for each query width class q,
        #   Tq[q, l] = number of foreign items whose clearance zone (for a track of width WCLS[q]) covers the cell
        #   Vq        = the same for a via
        self._K = {}
        NQ = len(self.WCLS)
        self.Tq = np.zeros((NQ, NL, ni, nj), np.int32)
        self.Vq = np.zeros((1, ni, nj), np.int32)
        off = lambda r: tuple(np.ascontiguousarray(a, np.int64) for a in
                              (np.nonzero(self.kernel(r))[0] - int(math.ceil(r / self.step)),
                               np.nonzero(self.kernel(r))[1] - int(math.ceil(r / self.step))))
        self._off = off
        self.WXC = self._width_class_xc() if self.TRUE else None
        self.KT = [[off(self._kt_r(q, k)) for k in range(NQ)] for q in range(NQ)]
        self.KTV = [off(self.VIA_RC + self.WCLS[q] / 2) for q in range(NQ)]
        self.KV = [off(self.VIA_RC + self.WCLS[k] / 2) for k in range(NQ)]
        self.KVV = off(self.VIA_VIA)
        self.hist = np.zeros((NL, ni, nj), np.float32)
        self.foot, self.paths, self.vias = {}, {}, {}
        self._ci = {}
        self._padhit = {}               # corr_seg_bad: (layer, segment, width, net) -> segment too close to a foreign pad
        self._cic = np.zeros(NL * ni * nj, np.int32)    # number of nets in _ci per flat cell (fast neighbourhood scan)
        self._vi = {}                   # via site (i, j) -> nets with a via there (maintained by add_foot / rip)
        self._vic = np.zeros((ni, nj), np.int32)         # number of entries in _vi per site
        self.zone_pen = {}
        # ---- terminals: (L, I, J, pid) cell arrays inside each pad, on the pad's layers
        # a pad inside a no-track rule area on a layer cannot be reached on that layer (KiCad: items_not_allowed)
        # (also when the keep-out has a hole around the pad: the ring just outside the pad is what matters - if it is
        # (almost) all keep-out on a layer, no track can leave the pad there)
        self.pad_route_layers = {}
        from shapely.ops import unary_union as _uu
        keep_by_l = {}
        for poly, rl in self.rule_keep:
            for l in rl:
                keep_by_l.setdefault(l, []).append(poly)
        keep_by_l = {l: _uu(v) for l, v in keep_by_l.items()}
        for k, p in enumerate(g.pads):
            ls = set(p["layers"])
            for l in list(ls):
                K = keep_by_l.get(l)
                if K is None or not K.intersects(p["poly"].buffer(0.3)):
                    continue
                ring = p["poly"].buffer(self.DEFAULT_W / 2 + 2 * self.step).difference(p["poly"])
                free = ring.difference(K)
                if free.area < self.DEFAULT_W * self.step:
                    ls.discard(l)
            self.pad_route_layers[k] = ls
        self.fixed = {}                 # name -> net: fixed copper (via-in-pad), never ripped or rerouted
        self._vip = []
        for net in list(self.nets):
            for pid in self.nets[net]:
                p = g.pads[pid]
                if not self.pad_route_layers[pid] and p["kind"] != "npth" and NL > 1 and \
                        p["W"] >= self.VIA_D and p["H"] >= self.VIA_D and net not in self.viaterm:
                    self.pad_route_layers[pid] = set(range(NL))
                    self._vip.append((net, pid))
                    self.log("  via-in-pad fallback: %s %s.%s (inside keep-outs on its own layer)" % (net, p["ref"], p["num"]))
        for net in list(self.nets):
            if net in self.stitch:
                continue
            keep = [pid for pid in self.nets[net] if self.pad_route_layers[pid]]
            if len(keep) < len(self.nets[net]):
                self.log("  %s: %d pad(s) inside no-track keep-outs on all their layers (unreachable)" % (net, len(self.nets[net]) - len(keep)))
            if net in self.viaterm and not keep:
                del self.nets[net]; self.viaterm.discard(net); continue
            self.nets[net] = keep
        self.full_term, self.term, self.term_flat = {}, {}, {}
        for net, (sl, spoly) in self.stitch.items():
            # terminal: cells well inside the island (a via there sits in the island's copper)
            inner = spoly.buffer(-(self.VIA_D / 2 + 0.15))
            i0, j0, m = g.sub(inner, 0.0) if not inner.is_empty else (0, 0, np.zeros((0, 0), bool))
            ii, jj = np.nonzero(m) if m.size else (np.zeros(0, int), np.zeros(0, int))
            ii = ii + i0; jj = jj + j0
            if len(ii) == 0:
                c = spoly.representative_point(); i, j = g.ij(c.x, c.y); ii, jj = np.array([i]), np.array([j])
            T = (np.full(len(ii), sl), ii, jj, -1)
            self.full_term[net], self.term[net] = [T], [T]
            self.term_flat[net] = set()
        for net, pids in self.nets.items():
            if net in self.stitch:
                continue
            ft, tt = [], []
            for pid in pids:
                p = g.pads[pid]
                i0, j0, m = g.sub(p["poly"], -min(0.03, 0.25 * min(p["W"], p["H"])))
                ii, jj = np.nonzero(m) if m.size else (np.zeros(0, int), np.zeros(0, int))
                ii = ii + i0; jj = jj + j0
                if len(ii) == 0:
                    i, j = g.ij(p["X"], p["Y"]); ii, jj = np.array([i]), np.array([j])
                ls = sorted(self.pad_route_layers[pid])
                if net in self.spokestub:
                    ls = [self.spokestub[net][1]]
                L = np.repeat(ls, len(ii)); I = np.tile(ii, len(ls)); J = np.tile(jj, len(ls))
                ft.append((L, I, J, pid))
                # tracks start / end at the pad centre cell (straight entries from the centre; the rest of the pad is
                # its own copper).  Plane stubs fall back to the whole pad if the centre start finds no via site.
                k = int(np.argmin((g.xs[jj] - p["X"]) ** 2 + (g.ys[ii] - p["Y"]) ** 2))
                tt.append((np.array(ls), np.repeat(ii[k], len(ls)), np.repeat(jj[k], len(ls)), pid))
            self.full_term[net], self.term[net] = ft, tt
            self.term_flat[net] = set(int(v) for L, I, J, _ in ft for v in (L * ni * nj + I * nj + J))
        self._corridors()
        self._ep_vias()
        self._inring_vias()
        for net, pid in self._vip:
            p = g.pads[pid]
            i, j = g.ij(p["X"], p["Y"])
            name = SUB.join([net, "vip.%s.%s" % (p["ref"], p["num"])])
            self.width[name] = self.width.get(net, self.DEFAULT_W)
            self.netid[name] = self.netid[net]
            self.fixed[name] = net
            self.paths[name] = [(0, i, j), (NL - 1, i, j)]; self.vias[name] = [(i, j)]
            self.term_flat[name] = set()
            self.add_foot(name, self.footprint_cells([], self.width[name], [(i, j)], None))
        self.mode = "dir"            # "dir": direction-aware A* (bend costs, no acute turns); "plain": scipy Dijkstra
        self.BEND45, self.BEND90 = 2.0, 6.0
        if su.get("bend_ref_step"):
            # E4 opt-in: keep the bend cost per mm of route equal to the one at the reference step (a finer lattice
            # has more cells per mm, so the same bend costs would weigh less against length)
            self.BEND45 *= float(su["bend_ref_step"]) / s; self.BEND90 *= float(su["bend_ref_step"]) / s
        self._init_dir_cost(su.get("dir_cost"))
        self.LC = None
        if su.get("learned_cost"):
            self._init_learned_cost(su["learned_cost"])
        self.sched = su.get("schedule") or None     # E4 opt-in cost schedule for run() (None: established schedule)
        self.midrow = self._midrow()
        self.term_moved = set()          # (net, pid) whose terminal cell _pad_access moved off a walled pad centre
        if su.get("pad_access"):
            self._pad_access()
        self.plan = None                 # setup "plan_file" (opt-in): per-net topology corridors (pnr/plan.py)
        if su.get("plan_file"):
            import plan as _plan
            self.plan = _plan.Plan(self, su["plan_file"], log=log)
        if self.pairs:
            import diffpair
            diffpair.post(self)
        self.escape = {}                 # setup "pad_escape" (opt-in): exact escape stubs of sealed signal pads
        self.esc_xy = {}                 # (real net, i, j) -> exact (x, y) of an escape via (export / point)
        if su.get("pad_escape"):
            self._pad_escape(float(su.get("pad_escape_margin", 0.001)))
        if su.get("via_sites"):
            # opt-in (pnr/viasites.py, ideas100 I053): exact medial-axis via sites for sealed pads, incl. plane stubs
            self._site_escape(bd, float(su.get("via_sites_margin", 0.001)), float(su.get("via_sites_reach", 0.8)))
        self.RP = None                   # setup "rp_neg" (opt-in, ideas100 I064b): return-path costs (pnr/rpneg.py)
        if su.get("rp_neg"):
            import rpneg
            self.RP = rpneg.RPCost(self, su["rp_neg"], log=log)
        self.log("router: %d nets (%d plane stubs), %d layers %s, grid %dx%d step %.3f, clr %.3f, via %.2f/%.2f" % (
            len(self.nets), len(self.viaterm), NL, g.layers, ni, nj, s, self.CLR, self.VIA_D, self.VIA_DRILL))

    # ------------------------------------------------------------------ exact pad exits
    def _init_dir_cost(self, dc):
        """E4 opt-in preferred-direction cost (su["dir_cost"] = {"mode": "hv" | "rudy" | null, "penalty": p,
        "pref": {layer: "H" | "V"}, "diag": 1.0, "rudy_thr": 0.4}).  Absent / mode null: dpen stays None (zeros).
          * preferred direction per routing layer: "pref" if given, else alternate by routing-layer index
            (index 0 = F.Cu: H, 1: V, ...): on test board S that is the human's own choice (F 85% H, B 93% V)
          * cost: p per cell of off-direction displacement (A* base cost is 1 per cell at zero congestion), so an
            off-direction axis move costs p and a diagonal p * diag (one off-axis cell; diagonals stay the cheap
            way to jog).  Per cell, so independent of the step.
          * "rudy": the same cost only in cells whose 3 mm window RUDY / lattice capacity (congestmap.py) exceeds
            rudy_thr; elsewhere free routing.  Only the direction-aware A* (mode "dir") uses it."""
        self.dpen = None; self.dscale = None
        if not dc or not dc.get("mode"):
            return
        p = float(dc.get("penalty", 1.0)); dg = float(dc.get("diag", 1.0))
        pref = dc.get("pref") or {}
        self.dpen = np.zeros((self.NL, 8), np.float32)
        prefs = []
        for l, name in enumerate(self.g.layers):
            d = pref.get(name, "H" if l % 2 == 0 else "V")
            prefs.append(d)
            off = (2, 6) if d == "H" else (0, 4)              # MOVES: 0 / 4 = +-j (x, H), 2 / 6 = +-i (y, V)
            for m in off:
                self.dpen[l, m] = p
            for m in (1, 3, 5, 7):
                self.dpen[l, m] = p * dg
        msg = ""
        if dc["mode"] == "rudy":
            import congestmap
            hot = congestmap.hot_cells(self, congestmap.maps(self.g.bd, self.su), float(dc.get("rudy_thr", 0.4)))
            self.dscale = hot.astype(np.float64)
            msg = ", hot cells %.0f%%" % (100 * hot.mean())
        elif dc["mode"] != "hv":
            raise ValueError("dir_cost mode %r" % dc["mode"])
        self.log("dir_cost %s: penalty %.2f diag %.2f, preferred %s%s" % (dc["mode"], p, dg, dict(zip(self.g.layers, prefs)), msg))

    def _init_learned_cost(self, lc):
        """I078 opt-in (su["learned_cost"] = {"b45": mm, "b90": mm, "via": mm, "diag": d, "off": o, "hug": h,
        "inner": i, "back": b}; research notes): path-cost weights fitted to human
        paths.  Bends and vias in mm (cells = mm / step); diag = extra cost per mm-step of a diagonal move (the
        built-in is 0.3); off = per mm-step of an axis move against the layer's preferred direction (H, V, H, ... by
        routing-layer index); hug = per mm on a cell at or next to an obstacle (hard map or other-net occupancy);
        inner / back = per mm on an inner / the last routing layer.  Missing keys keep the defaults."""
        s = self.step
        if "b45" in lc:
            self.BEND45 = float(lc["b45"]) / s
        if "b90" in lc:
            self.BEND90 = float(lc["b90"]) / s
        if "via" in lc:
            self.VIA_COST = float(lc["via"]) / s
        NL = self.NL
        dp = np.zeros((NL, 8), np.float32) if self.dpen is None else self.dpen.copy()
        off = float(lc.get("off", 0.0)); dg = float(lc.get("diag", 0.3))
        for l in range(NL):
            for m in ((2, 6) if l % 2 == 0 else (0, 4)):
                dp[l, m] += off
            for m in (1, 3, 5, 7):
                dp[l, m] += max(dg, 0.0) - 0.3
        self.dpen = dp
        lay = np.zeros(NL)
        for l, name in enumerate(self.g.layers):
            if name not in ("F.Cu", "B.Cu"):
                lay[l] += float(lc.get("inner", 0.0))
            if NL > 1 and l == NL - 1:
                lay[l] += float(lc.get("back", 0.0))
        self.LC = dict(hug=float(lc.get("hug", 0.0)), layer=lay)
        self.log("learned_cost: bend45 %.2f bend90 %.2f via %.2f cells, diag %.2f off %.2f hug %.2f layer %s" % (
            self.BEND45, self.BEND90, self.VIA_COST, dg, off, self.LC["hug"], np.round(lay, 3).tolist()))

    def _lc_cells(self, blocked, occ):
        """I078: additive per-cell cost of the learned weights over a window (hug next to obstacles, layer cost)."""
        extra = np.zeros(blocked.shape, np.float64)
        if self.LC["hug"]:
            extra += self.LC["hug"] * maximum_filter(blocked | (occ > 0), size=(1, 3, 3))
        return extra + self.LC["layer"][:, None, None]

    def _corridors(self):
        """Exact pad exit corridors.  Pad centres of a human placement are not on the lattice, so near fine-pitch
        pads every cell centre can sit inside a neighbour's clearance zone although a track leaving exactly along
        the pad axis is legal.  For each pad of each net: lines from the pad centre along its axes (long axis for
        elongated pads, all four otherwise), long enough to clear the pad's own clearance zone, checked exactly
        (shapely) against other-net pads on the layer, NPTH holes and the board edge.  The lattice cells along a
        legal line (within 0.75 step) are unblocked for that net only, and export projects them back onto the
        exact line, so the copper KiCad sees is the legal axis exit.
          self.corr[net] = {flat cell: (x0, y0, x1, y1)}   line from the pad centre to the corridor end"""
        g = self.g
        self.corr = {}
        byl = {l: [p for p in g.pads if p["kind"] != "npth" and l in p["layers"]] for l in range(self.NL)}
        holes = [g.hole_geom(h).buffer(h[2]) for h in g.holes]
        bnd = g.outline.boundary
        self._corr_ctx = (byl, holes, bnd)
        for net in self.full_term:
            self.corr[net] = self._net_corridors(net, byl, holes, bnd)
        self._corr_arr = {}

    def _net_corridors(self, net, byl, holes, bnd, ts=None):
        """the exit corridors {flat cell: line} of one net (see _corridors).  ts: the pad terminals (L, I, J, pid) to
        use instead of the net's full_term (pnr/pgn.py: a pour-group connection net leaving a pin)."""
        from shapely.geometry import LineString
        g = self.g; s = self.step
        if ts is None:
            ts = self.full_term[net]
        w = self.width[net]
        real = net.split(SUB)[0]
        cm = {}
        for (L, I, J, pid) in ts:
            if pid < 0:
                continue
            p = g.pads[pid]
            W_, H_ = p["W"], p["H"]
            if W_ >= 1.2 * H_:
                dirs = [(1, 0), (-1, 0)]
            elif H_ >= 1.2 * W_:
                dirs = [(0, 1), (0, -1)]
            else:
                dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            for (dx, dy) in dirs:
                half = W_ / 2 if dx else H_ / 2
                lmax = half + self.CLR + w / 2 + 1.5 * s
                # the longest legal exit (>= just past the pad edge): long enough to leave the neighbours'
                # clearance zones where possible, shorter where a nearby part would be hit
                line = None
                ln = lmax
                while ln >= half + 0.02:
                    x1, y1 = p["X"] + dx * ln, p["Y"] + dy * ln
                    cand = LineString([(p["X"], p["Y"]), (x1, y1)])
                    if self._exit_ok(cand, w, real, set(L.tolist()), byl, holes, bnd, ref_=p["ref"]):
                        line = cand; break
                    ln -= s / 2
                if line is None:
                    continue
                i0, j0, m = g.sub(line, 0.75 * s)
                ii, jj = np.nonzero(m)
                for l in set(L.tolist()):
                    for i, j in zip((ii + i0).tolist(), (jj + j0).tolist()):
                        cm[self.flat(l, i, j)] = (p["X"], p["Y"], x1, y1)
        return cm

    def _pad_access(self):
        """setup "pad_access" (R5-3): a pad whose centre cell cannot leave the pad on the lattice (its 8-connected
        free region, with the centre itself unblocked as the search does, never gets past the pad's clearance zone)
        but whose other pad cells can, gets its terminal moved to the free pad cell nearest the centre in such a
        region: the track then ends in the pad copper there (export draws no in-pad piece to the centre for it).
        Causes seen: a pad centre inside a hole / edge keep-out that does not reach the rest of the pad (castellated
        pads at the board edge; test board U C14.1 next to an oval NPTH slot under the disk hole model).
        Signal nets and pour ties only (plane / pour stubs already fall back to the whole pad)."""
        from scipy import ndimage
        g = self.g; s = self.step
        moved = []
        for net in sorted(self.term):
            if net in self.viaterm or net in self.stitch or net in self.spokestub or len(self.term[net]) < 2:
                continue
            tt = list(self.term[net])
            for k, ((tl, ti, tj, pid), (L, I, J, _)) in enumerate(zip(tt, self.full_term[net])):
                if pid < 0 or pid in self.midrow:
                    continue
                p = g.pads[pid]
                reach = self.width[net] / 2 + self.clr(net) + 0.3
                m = int(math.ceil((reach + 0.3) / s)) + 2
                i0, i1, j0, j1 = self._win(int(I.min()), int(I.max()), int(J.min()), int(J.max()), m)
                blk = self.blocked_map(net, i0, i1, j0, j1)
                ci, cj = int(ti[0]), int(tj[0])
                X = g.X[i0:i1 + 1, j0:j1 + 1]; Y = g.Y[i0:i1 + 1, j0:j1 + 1]
                far = ~shapely.contains_xy(p["poly"].buffer(reach), X, Y)
                best = None
                ok_centre = False
                for l in sorted(set(L.tolist())):
                    fr = ~blk[l]
                    fr[ci - i0, cj - j0] = True
                    lab, _ = ndimage.label(fr, structure=np.ones((3, 3)))
                    c = lab[ci - i0, cj - j0]
                    if c and (lab == c)[far].any():
                        ok_centre = True; break
                    good = {x for x in np.unique(lab[far]) if x}
                    for ll, i, j in zip(L.tolist(), I.tolist(), J.tolist()):
                        if ll == l and not blk[l, i - i0, j - j0] and lab[i - i0, j - j0] in good:
                            d = (g.xs[j] - p["X"]) ** 2 + (g.ys[i] - p["Y"]) ** 2
                            if best is None or (d, l, i, j) < best:
                                best = (d, l, i, j)
                if ok_centre or best is None:
                    continue
                _, l, i, j = best
                ls = sorted(set(tl.tolist()))
                tt[k] = (np.array(ls), np.repeat(i, len(ls)), np.repeat(j, len(ls)), pid)
                self.term_moved.add((net, pid))
                moved.append("%s %s.%s %.2f mm" % (net, p["ref"], p["num"], math.sqrt(best[0])))
            self.term[net] = tt
        if moved:
            self.log("  pad access: %d terminal(s) moved off a walled pad centre: %s" % (len(moved), moved[:8]))

    def add_spoke_stub(self, pid, l, reach):
        """register a spoke stub of pad pid on layer index l at run time (no Router rebuild), as setup "spoke_stubs"
        does at init: an own-net track from the pad centre out past the thermal relief (reach mm from the pad).
        Returns its sub-net name.  Used by the PGN flow (pnr/spokefix.py)."""
        g = self.g
        p = g.pads[pid]
        lname = g.layers[l]
        c = 0
        while SUB.join([p["net"], "%s.%s.spoke%d.%s" % (p["ref"], p["num"], c, lname)]) in self.nets:
            c += 1
        k = SUB.join([p["net"], "%s.%s.spoke%d.%s" % (p["ref"], p["num"], c, lname)])
        W = self.su["widths"]
        self.nets[k] = [pid]
        self.netid[k] = self.netid[p["net"]]
        w = round(max(self.DEFAULT_W, min(W.get(p["net"], self.DEFAULT_W), min(p["W"], p["H"]), 0.5)), 4)
        w = round(w + 2 * self.xc(k), 4)
        ok = [c_ for c_ in self.WCLS if c_ <= w + 1e-6]
        self.width[k] = max(ok) if ok else min(self.WCLS)       # an existing width class (occupancy maps)
        self.spokestub[k] = (pid, l, float(reach))
        i0, j0, m = g.sub(p["poly"], -min(0.03, 0.25 * min(p["W"], p["H"])))
        ii, jj = np.nonzero(m) if m.size else (np.zeros(0, int), np.zeros(0, int))
        ii = ii + i0; jj = jj + j0
        if len(ii) == 0:
            i, j = g.ij(p["X"], p["Y"]); ii, jj = np.array([i]), np.array([j])
        L = np.repeat([l], len(ii)); I = np.asarray(ii); J = np.asarray(jj)
        q = int(np.argmin((g.xs[jj] - p["X"]) ** 2 + (g.ys[ii] - p["Y"]) ** 2))
        self.full_term[k] = [(L, I, J, pid)]
        self.term[k] = [(np.array([l]), np.array([ii[q]]), np.array([jj[q]]), pid)]
        ni, nj = self.ni, self.nj
        self.term_flat[k] = set(int(v) for v in (L * ni * nj + I * nj + J))
        ctx = getattr(self, "_corr_ctx", None)
        self.corr[k] = self._net_corridors(k, *ctx) if ctx else {}
        self._corr_arr.pop(k, None)
        return k

    def remove_net(self, k):
        """drop a run-time sub-net (spoke stub) completely."""
        self.rip(k)
        for d in (self.nets, self.width, self.term, self.full_term, self.term_flat, self.corr, self.netid, self.paths,
                  self.vias, self.spokestub):
            d.pop(k, None)
        self.dropped.discard(k)
        self._corr_arr.pop(k, None)

    def _exit_ok(self, line, w, real, layers, byl, holes, bnd, ref_=None):
        cu = line.buffer((w - 2 * self.xc(real)) / 2, cap_style="flat")     # real copper (w is the spacing width)
        if bnd.distance(line) < self.EDGE + w / 2 or not self.g.outline.contains(line):
            return False
        for poly, rl in self.rule_keep:
            if set(rl) & set(layers) and poly.intersects(cu):
                return False
        for l in layers:
            tree, ps = self.pad_tree(l)
            for k in tree.query(cu, predicate="dwithin", distance=self.CLR_MAX):
                q = ps[k]
                if q["net"] == real:
                    continue
                c = self.pad_clr(q, real)
                if self.su.get("fp_exit_base_clr") and q["ref"] == ref_:
                    c = min(c, self.CLR) if self.TRUE else self.CLR      # KiCad accepts a pin exit at the base clearance to its own part's row neighbours
                    if q.get("cfl") is not None:
                        c = max(c, q["cfl"])                             # ... never below a raising local override
                if q["poly"].distance(cu) < c - 1e-6:
                    return False
        return not any(h.distance(cu) < self.HOLE_CLR for h in holes)

    def _ep_vias(self):
        """An exposed pad (the large centre pad of a footprint ringed by >= 8 pins) on a plane / pour net gets a via
        in its own copper (a thermal via, as v6's EP via grid): its stub is satisfied by a fixed via at the pad centre
        instead of escaping between the pins."""
        g = self.g
        byref = {}
        for k, p in enumerate(g.pads):
            byref.setdefault(p["ref"], []).append(k)
        stub_of = {}
        for k in self.viaterm:
            if k in self.stitch or k in self.spokestub or not self.nets.get(k):
                continue
            stub_of.setdefault(self.nets[k][0], k)
        n_ok = 0
        for ref, ks in byref.items():
            ps = [(k, g.pads[k]) for k in ks if g.pads[k]["kind"] != "npth"]
            if len(ps) < 9:
                continue
            k_ep, ep = max(ps, key=lambda kp: kp[1]["W"] * kp[1]["H"])
            cx = sum(q["X"] for _, q in ps) / len(ps); cy = sum(q["Y"] for _, q in ps) / len(ps)
            others = [q["W"] * q["H"] for k, q in ps if k != k_ep]
            if math.hypot(ep["X"] - cx, ep["Y"] - cy) > 0.5 or ep["W"] * ep["H"] < 4 * max(others):
                continue
            stub = stub_of.get(k_ep)
            if stub is None:
                continue
            # the footprint already has thermal vias (same-net PTH pads inside the exposed pad): it reaches the plane
            # through them - no stub, no extra via
            if any(q["kind"] == "pth" and q["net"] == ep["net"] and ep["poly"].buffer(0.05).covers(shapely.Point(q["X"], q["Y"]))
                   for _, q in ps):
                del self.nets[stub]; self.viaterm.discard(stub); self.width.pop(stub, None)
                n_ok += 1
                continue
            if min(ep["W"], ep["H"]) < self.VIA_D + 0.1:
                continue
            # a cell inside the pad (via fully in its copper) where the via reaches the net's plane; nearest the centre
            net_ = stub.split(SUB)[0]
            vf = self.via_forbid.get(net_)
            inner = ep["poly"].buffer(-self.VIA_D / 2)
            if inner.is_empty:
                continue
            a0, b0, m = g.sub(inner, 0.0)
            ii, jj = np.nonzero(m)
            cand = [(int(a + a0), int(b + b0)) for a, b in zip(ii, jj)
                    if vf is None or not vf[a + a0, b + b0]]
            if not cand:
                continue                 # no plane under the pad: leave the stub to normal routing
            i, j = min(cand, key=lambda c: (g.xy(*c)[0] - ep["X"]) ** 2 + (g.xy(*c)[1] - ep["Y"]) ** 2)
            l = min(ep["layers"]) if ep["layers"] else 0
            other = self.NL - 1 if l == 0 else 0
            self.paths[stub] = [(l, i, j), (other, i, j)]
            self.vias[stub] = [(i, j)]
            self.add_foot(stub, self.footprint_cells(self.paths[stub], self.width[stub], self.vias[stub], stub))
            self.fixed[stub] = stub.split(SUB)[0]
            n_ok += 1
        if n_ok:
            self.log("exposed-pad vias: %d plane-net exposed pads get a via in their own copper" % n_ok)

    def _inring_vias(self):
        """Generic form of v6's RP2354A core template.  For a package with an exposed pad (a footprint whose largest
        pad sits at its centre, ringed by >= 12 pins), a plane-net pin drops INWARD: a straight strap along its axis
        towards the exposed pad and a via in the ring gap.  That frees the outward escape lane for a signal.  Each
        candidate is checked exactly (strap and via against every other-net pad, the via against the net's plane
        region, earlier in-ring vias and the board rules); a legal one becomes fixed copper for that pin's stub.
        Off by default (setup["inring"] = true enables): on the RP2354A boards it made negotiation worse (18 -> 125+
        cells on test board I) - under investigation."""
        # KiCad feedback may ask for it per pin (setup["inring_pads"]: fine-pitch plane / pour pins whose outward via
        # stub never joined); those need no exposed pad - the strap heads for the package centroid
        allp = {tuple(x) for x in self.su.get("inring_pads", [])}
        glob = self.su.get("inring", False)
        if not (glob or allp) or self.NL < 2:
            return
        g = self.g
        from shapely.geometry import LineString, Point as _Pt
        byref = {}
        for k, p in enumerate(g.pads):
            byref.setdefault(p["ref"], []).append(k)
        placed = []          # (x, y) of in-ring vias
        mr = self._midrow()
        n_ok = 0
        stub_of = {}
        for k in self.viaterm:
            if k in self.stitch or k in self.spokestub or not self.nets.get(k):
                continue
            stub_of.setdefault(self.nets[k][0], k)
        for ref, ks in byref.items():
            ps = [g.pads[k] for k in ks if g.pads[k]["kind"] != "npth"]
            if len(ps) < 13:
                continue
            ep = max(ps, key=lambda q: q["W"] * q["H"])
            cx = sum(q["X"] for q in ps) / len(ps); cy = sum(q["Y"] for q in ps) / len(ps)
            if math.hypot(ep["X"] - cx, ep["Y"] - cy) > 0.3 or ep["W"] * ep["H"] < 4 * max(
                    q["W"] * q["H"] for q in ps if q is not ep):
                if not any((ref, g.pads[k]["num"]) in allp for k in ks):
                    continue
                ep = None                                   # no exposed pad: head for the centroid
            tx, ty = (ep["X"], ep["Y"]) if ep is not None else (cx, cy)
            for k in ks:
                p = g.pads[k]
                if not glob and (ref, p["num"]) not in allp:
                    continue
                stub = stub_of.get(k)
                if stub is None or p is ep or k not in mr and not (p["W"] >= 1.2 * p["H"] or p["H"] >= 1.2 * p["W"]):
                    continue
                net = stub.split(SUB)[0]; w = self.width[stub]
                # inward axis: from the pad centre towards the exposed pad, along the pad's long axis
                if p["W"] >= p["H"]:
                    ux, uy = (1.0 if tx > p["X"] else -1.0), 0.0; half = p["W"] / 2
                else:
                    ux, uy = 0.0, (1.0 if ty > p["Y"] else -1.0); half = p["H"] / 2
                best = None
                t = half + self.VIA_D / 2 + self.CLR * 0.5
                while t < half + 1.2:
                    vx, vy = p["X"] + ux * t, p["Y"] + uy * t
                    i, j = g.ij(vx, vy)
                    vx, vy = g.xy(i, j)                         # via on a lattice cell centre (exported exactly there)
                    t += self.step / 2
                    V = _Pt(vx, vy)
                    strap = LineString([(p["X"], p["Y"]), (vx, vy)])
                    ok = True
                    for q in ps + [qq for qq in g.pads if qq["ref"] != ref and qq["kind"] != "npth" and
                                   abs(qq["X"] - vx) < 3 and abs(qq["Y"] - vy) < 3]:
                        if q["net"] == net:
                            continue
                        if q["poly"].distance(V) < self._via_rc(q) + 0.002 or (0 in q["layers"] or not q["layers"]) and \
                                q["poly"].distance(strap) < w / 2 + max(self.CLR, q.get("cfl") or 0.0) + 0.002:
                            ok = False; break
                    if not ok:
                        continue
                    # keep-out rule areas (e.g. an LGA sensor's no-via / no-track zone under its body)
                    if self.novia[i, j]:
                        continue
                    sl = 0 if 0 in p["layers"] else self.NL - 1
                    if any(sl in rl and poly.distance(strap) < w / 2 + 0.005 for poly, rl in self.rule_keep):
                        break                                   # the strap only gets longer: no inward site here
                    vf = self.via_forbid.get(net)
                    if vf is not None and vf[i, j]:
                        continue
                    if g.edge[i, j] < self.EDGE + self.VIA_D / 2 or any(math.hypot(vx - a, vy - b) < self.VIA_VIA for a, b in placed):
                        continue
                    if self.vmask[i, j] not in (-1, self.netid[stub]):
                        continue
                    best = (i, j, vx, vy); break
                if best is None:
                    continue
                i, j, vx, vy = best
                ci, cj = g.ij(p["X"], p["Y"])
                n = max(abs(i - ci), abs(j - cj))
                cells = []
                for s_ in range(n + 1):
                    c = (0 if 0 in p["layers"] else self.NL - 1, round(ci + (i - ci) * s_ / max(n, 1)), round(cj + (j - cj) * s_ / max(n, 1)))
                    if not cells or cells[-1] != c:
                        cells.append(c)
                lt = cells[-1][0]
                other = self.NL - 1 if lt == 0 else 0
                cells.append((other, i, j))
                self.paths[stub] = [(int(a), int(b), int(c)) for a, b, c in cells]
                self.vias[stub] = [(int(i), int(j))]
                self.add_foot(stub, self.footprint_cells(self.paths[stub], w, self.vias[stub], stub))
                self.fixed[stub] = net
                placed.append((vx, vy)); n_ok += 1
        if n_ok:
            self.log("in-ring plane vias: %d pins drop inward to a via in the package ring gap" % n_ok)

    def corr_mask(self, net, i0, i1, j0, j1):
        """(NL, H, W) bool: corridor cells of the net in the window."""
        cm = self.corr.get(net)
        m = np.zeros((self.NL, i1 - i0 + 1, j1 - j0 + 1), bool)
        if not cm:
            return m
        if net not in self._corr_arr:
            f = np.array(list(cm), np.int64)
            self._corr_arr[net] = (f // (self.ni * self.nj), (f // self.nj) % self.ni, f % self.nj)
        L, I, J = self._corr_arr[net]
        k = (I >= i0) & (I <= i1) & (J >= j0) & (J <= j1)
        m[L[k], I[k] - i0, J[k] - j0] = True
        return m

    # ------------------------------------------------------------------ thermal spokes
    def _thermal_spokes(self):
        """[(spoke region polygon, net id, routing layers, zone clearance)] for every pad that a same-net zone joins
        through thermal relief.  KiCad needs >= 2 spokes (spoke angle + pad rotation + k * 90 deg, width and gap
        from the pad override or the zone), each reaching from the pad edge across the gap into fill of at least
        the zone's minimum width.  The two directions free of fixed obstacles (foreign pads, holes, board edge) are
        reserved: other nets keep zone clearance from them (tracks on routing layers, vias on every layer)."""
        from shapely.geometry import LineString
        g = self.g; out = []
        zs = [z for z in g.bd["zones"] if not z.get("rule_area") and z.get("net")]
        zpoly = {}
        nreserved = 0
        for p in g.pads:
            if p["kind"] == "npth" or not p["net"]:
                continue
            for z in zs:
                if z["net"] != p["net"]:
                    continue
                ls = [l for l in z["layers"] if l in p["cu"]]
                if not ls:
                    continue
                conn = p["zone_conn"] if p["zone_conn"] is not None and p["zone_conn"] >= 0 else z.get("connection", 1)
                if not (conn == 1 or (conn == 3 and p["kind"] == "pth")):
                    continue
                k = id(z)
                if k not in zpoly:
                    zpoly[k] = mkpoly(z["outline"])
                if zpoly[k] is None or not zpoly[k].contains(shapely.Point(p["X"], p["Y"])):
                    continue
                gap = p["th_gap"] or z.get("th_gap") or 0.5
                sw = p["th_spoke"] or z.get("th_spoke") or 0.5
                sw = min(sw, min(p["W"], p["H"]))
                mw = max(z.get("min_w") or 0.25, 0.2)
                zclr = max(z.get("clearance") or 0.0, self.CLR)
                cands = []
                for kq in range(4):
                    a = math.radians(p["spoke_angle"] + p["rot"] + 90 * kq)
                    dx, dy = math.cos(a), -math.sin(a)
                    far = LineString([(p["X"], p["Y"]), (p["X"] + dx * 20, p["Y"] + dy * 20)])
                    inter = far.intersection(p["poly"])
                    ext = inter.length if not inter.is_empty else max(p["W"], p["H"]) / 2
                    L = ext + gap + mw + 0.05
                    seg = LineString([(p["X"], p["Y"]), (p["X"] + dx * L, p["Y"] + dy * L)])
                    reg = seg.buffer(sw / 2, cap_style="flat").difference(p["poly"])
                    bad = 0.0
                    if not g.outline.buffer(-(zclr if zclr else 0.2)).contains(reg):
                        bad += 10
                    for l in ls:
                        if l in g.lidx:
                            tree, ps = self.pad_tree(g.lidx[l])
                            for kk in tree.query(reg, predicate="dwithin", distance=zclr):
                                q = ps[kk]
                                if q["net"] != p["net"] and q["poly"].distance(reg) < zclr:
                                    bad += 1
                    for h in g.holes:
                        if g.hole_geom(h).buffer(h[2]).distance(reg) < zclr:
                            bad += 1
                    cands.append((bad, kq, reg))
                cands.sort(key=lambda c: (c[0], c[1]))
                rl = {g.lidx[l] for l in ls if l in g.lidx}
                for bad, kq, reg in cands[:2]:
                    if bad == 0:
                        out.append((reg, self.netid.get(p["net"], -3), rl, zclr, (p["ref"], p["num"]))); nreserved += 1
                break
        self.log("thermal spokes: %d (hard for %d pads from KiCad feedback)" % (nreserved, len(self.therm_hard)))
        return out

    def mask_map(self, w):
        """(NL, ni, nj) int32: allowed net id of the solder mask opening a track of width w would reach into
        (-1 none, -9 no net allowed)."""
        key = round(w, 4)
        if key not in self._mask_cache:
            m_ = np.full((self.NL, self.ni, self.nj), -1, np.int32)
            for poly, l, allowed in self.mask_keep:
                i0, j0, m = self.g.sub(poly, w / 2 + PAD_M)
                if m.size:
                    v = m_[l, i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                    v[m & (v == -1)] = allowed
            self._mask_cache[key] = m_
        return self._mask_cache[key]

    def keep_map(self, w):
        """(NL, ni, nj) bool: cells where a track of width w would reach into a no-track rule area."""
        key = round(w, 4)
        if key not in self._keep_cache:
            m_ = np.zeros((self.NL, self.ni, self.nj), bool)
            for poly, ls in self.rule_keep:
                sub = self.g.sub(poly, w / 2 + PAD_M)
                for l in ls:
                    self.g.stamp(m_[l], sub)
            self._keep_cache[key] = m_
        return self._keep_cache[key]

    def add_geo_block(self, net, l, x, y, r):
        """exact-geometry feedback (geomcheck): cells within r of (x, y) on layer l (all layers for l < 0) are blocked
        for `net` from now on; the net is ripped so it is rerouted around the spot."""
        m = self.geo_block.setdefault(net, np.zeros((self.NL, self.ni, self.nj), bool))
        sub = self.g.sub(shapely.Point(x, y), r)
        for ll in ([l] if l >= 0 else range(self.NL)):
            self.g.stamp(m[ll], sub)
        # keep the net's own pad cells reachable
        for (L, I, J, _) in self.full_term.get(net, []):
            m[L, I, J] = False
        # (corridor cells are NOT exempt: an exact violation at a corridor join must move the join)

    def therm_map(self, w, hard=True):
        """(NL, ni, nj) int32: net id of the pad whose reserved thermal spoke a track of width w must clear
        (hard: pads KiCad reported starved; soft: all other reservations, used as a cost)."""
        key = (round(w, 4), hard)
        if key not in self._therm_cache:
            g = self.g
            m_ = np.full((self.NL, self.ni, self.nj), -1, np.int32)
            for (poly, nid, ls, zclr, pk) in self.thermals:
                if (pk in self.therm_hard) != hard:
                    continue
                i0, j0, m = g.sub(poly, zclr + w / 2 + PAD_M)
                if not m.size:
                    continue
                for l in ls:
                    v = m_[l, i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                    v[m & (v == -1)] = nid
            self._therm_cache[key] = m_
        return self._therm_cache[key]

    # ------------------------------------------------------------------ planes
    def _plane_via_forbid(self):
        """net -> bool map of via sites where a via of that plane net would touch none of its plane regions:
        outside its zone outlines on its plane layers, or under a higher-priority zone of another net there."""
        g = self.g; out = {}
        zs = [z for z in g.bd["zones"] if not z.get("rule_area") and z.get("net")]
        for net, ls in list(self.planes.items()) + list(self.pour.items()):
            ok = np.zeros((self.ni, self.nj), bool)
            for l in ls:
                mine = [z for z in zs if z["net"] == net and l in z["layers"]]
                for z in mine:
                    poly = mkpoly(z["outline"])
                    if poly is None:
                        continue
                    m = np.zeros_like(ok)
                    g.stamp(m, g.sub(poly, -(self.VIA_D / 2 + max(z.get("min_w") or 0.2, 0.2) + 0.05)))
                    for o in zs:
                        if o["net"] != net and l in o["layers"] and o.get("priority", 0) > z.get("priority", 0):
                            op = mkpoly(o["outline"])
                            if op is not None:
                                c = np.zeros_like(ok)
                                g.stamp(c, g.sub(op, self.VIA_D / 2 + (o.get("clearance") or self.CLR) + 0.05))
                                m &= ~c
                    ok |= m
            out[net] = ~ok
        # KiCad feedback: dead fill islands where a via of the net would be isolated
        for net, polys in self.su.get("via_forbid_polys", {}).items():
            m = out.get(net, np.zeros((self.ni, self.nj), bool))
            for pts in polys:
                if len(pts) >= 3:
                    g.stamp(m, g.sub(shapely.Polygon(pts), self.VIA_D / 2))
            out[net] = m
        return out

    def _stub_reach(self):
        """I135 (split planes).  A plane / pour stub may only drop its via where it reaches its OWN net's plane region
        (via_forbid: on a split plane layer that is the net's island, not the other nets' areas), but route_net
        searched for that via only within 1.5 / 3 / 6 mm of the pad.  A pad farther than 6 mm from every legal via
        site of its net (bms_c1: /BAT+ J1.12 64 mm, D12.1 14 mm from the In1 /BAT+ island) could therefore never be
        routed: it failed from iteration 0 and counted as 10 missing cells in every conflict count (KiCad never saw
        those: PGN or the routing-layer fill joined the pad later).  stub -> search reach (mm) for exactly those
        stubs: distance from the pad centre to the nearest legal via site of its net (distance transform of
        via_ok & ~via_forbid) + 3 mm, so the island is a target from the start.  Pads within 6 mm (every pad of a
        board without split planes) get no entry: their search is unchanged."""
        from scipy.ndimage import distance_transform_edt
        g = self.g; out = {}; dist = {}
        for k in sorted(self.viaterm):
            if k in self.far_join or not self.nets.get(k):
                continue
            net = k.split(SUB)[0]
            vf = self.via_forbid.get(net)
            if vf is None:
                continue
            if net not in dist:
                allowed = self.via_ok & ~vf
                dist[net] = distance_transform_edt(~allowed) * self.step if allowed.any() else None
            if dist[net] is None:
                continue
            p = g.pads[self.nets[k][0]]
            i, j = g.ij(p["X"], p["Y"])
            d = float(dist[net][min(max(i, 0), self.ni - 1), min(max(j, 0), self.nj - 1)])
            if d > 6.0:
                out[k] = round(d + 3.0, 1)
        if out:
            self.log("split planes: %d plane stubs farther than 6 mm from their net's plane region, search reach up "
                     "to %.0f mm" % (len(out), max(out.values())))
        return out

    def _plane_far_join(self, far_mm, link_mm):
        """setup "plane_far_mm" (opt-in; research notes).  A plane pad's stub must drop its via
        inside one of its net's plane regions (via_forbid), and route_net searches stubs only within 1.5 / 3 / 6 mm:
        on a SPLIT plane (islands of the net under other nets' zones) a pad farther than that from every legal via
        site of its net never connects.  Such far pads lose their stubs; the far pads of a net are clustered (single
        linkage at link_mm) and each cluster becomes one ordinary sub-net "<net>\\tfar.<ref>.<pad>" whose pads are
        the cluster plus an ANCHOR: the nearest pad of the net that does reach its plane (its own stub or zone joins
        it there).  The sub-net is routed like a signal net (what the human does: tracks to the island), its vias
        anywhere legal (they need not land in the plane); width = the net's width capped at the sub-net's
        narrowest pad (one width, no necking, a separate sub-net like the stubs)."""
        from scipy.ndimage import distance_transform_edt
        g = self.g; W = self.su["widths"]; wcap = self.su.get("pad_wcap") or {}
        made = 0
        for net in sorted(self.planes):
            vf = self.via_forbid.get(net)
            if vf is None:
                continue
            allowed = self.via_ok & ~vf
            if not allowed.any():
                continue
            dist = distance_transform_edt(~allowed) * self.step
            pids = [pid for pid in g.nets.get(net, []) if g.pads[pid]["layers"]]
            dpad = {}
            for pid in pids:
                p = g.pads[pid]
                i, j = g.ij(p["X"], p["Y"])
                dpad[pid] = float(dist[min(max(i, 0), self.ni - 1), min(max(j, 0), self.nj - 1)])
            far = [pid for pid in pids if dpad[pid] > far_mm]
            near = [pid for pid in pids if dpad[pid] <= far_mm]
            if not far or not near:
                continue
            # single-linkage clusters of the far pads
            par = {pid: pid for pid in far}

            def root(a):
                while par[a] != a:
                    par[a] = par[par[a]]; a = par[a]
                return a
            for a in far:
                for b in far:
                    if a < b and math.hypot(g.pads[a]["X"] - g.pads[b]["X"], g.pads[a]["Y"] - g.pads[b]["Y"]) <= link_mm:
                        par[root(a)] = root(b)
            cl = {}
            for pid in far:
                cl.setdefault(root(pid), []).append(pid)
            for members in sorted(cl.values(), key=lambda m: min(m)):
                members = sorted(members)
                anc = min(near, key=lambda q: (min(math.hypot(g.pads[q]["X"] - g.pads[m]["X"], g.pads[q]["Y"] - g.pads[m]["Y"])
                                                   for m in members), q))
                for pid in members:
                    p = g.pads[pid]
                    k = SUB.join([net, "%s.%s.%d" % (p["ref"], p["num"], pid)])
                    if k in self.nets:
                        del self.nets[k]; self.viaterm.discard(k); self.width.pop(k, None)
                p0 = g.pads[members[0]]
                name = SUB.join([net, "far.%s.%s" % (p0["ref"], p0["num"])])
                allp = members + [anc]
                w = min([float(W.get(net, self.DEFAULT_W)), 0.3] +
                        [min(g.pads[q]["W"], g.pads[q]["H"]) for q in allp] +
                        [float(wcap.get("%s.%s" % (g.pads[q]["ref"], g.pads[q]["num"]), 9.0)) for q in allp])
                w = round(max(self.DEFAULT_W, w), 4) + 2 * self.xc(net)
                self.nets[name] = allp
                self.width[name] = round(w, 4)
                self.netid.setdefault(name, self.netid[net])
                self.far_join.add(name)
                made += 1
                self.log("  plane far join %s: %s -> anchor %s.%s (far %.1f-%.1f mm from a legal plane via)" % (
                    name.replace(SUB, " "), " ".join("%s.%s" % (g.pads[q]["ref"], g.pads[q]["num"]) for q in members),
                    g.pads[anc]["ref"], g.pads[anc]["num"], min(dpad[q] for q in members), max(dpad[q] for q in members)))
        if made:
            self.WCLS = sorted(set(self.WCLS) | {round(w, 4) for w in self.width.values()})

    ESC_R = 2.0          # pad_escape: search radius around the pad (mm)
    ESC_H = 0.005        # ... raster step of the exact escape search (mm)

    def _sealed(self, net, pid):
        """True when the lattice gives the pad no way out: on its own layer(s) the cells the net may use around it
        (blocked_map, corridors included) form a pocket that stays inside a 1.5 mm window and holds no legal via site."""
        from scipy.ndimage import label
        T = [t for t in self.term[net] if t[3] == pid]
        if not T:
            return False
        L, I, J, _ = T[0]
        src = list(zip(L.tolist(), I.tolist(), J.tolist()))
        (i0, i1, j0, j1), _, blocked, vo, _ = self._window(net, src, None, 0.0, 1.5, None, False)
        for l in sorted(set(L.tolist())):
            lab, _ = label(~blocked[l], structure=np.ones((3, 3), int))
            ids = {int(lab[i - i0, j - j0]) for (ll, i, j) in src if ll == l and lab[i - i0, j - j0] > 0}
            if not ids:
                continue
            comp = np.isin(lab, list(ids))
            if comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any():
                return False
            if (comp & vo).any():
                return False
        return True

    def _escape_search(self, net, pid, l, m):
        """exact escape of pad pid on layer l: a track of the net's width from the pad centre to a via whose disk is
        exactly clear on every layer.  Fine raster (ESC_H) of exact distances (shapely) to every foreign item with the
        KiCad clearances + margin m; Dijkstra from the pad centre to the nearest legal via centre; the raster path is
        shortened to straight pieces that are checked exactly.  Returns ([(x, y), ...], (vx, vy)) or None."""
        from scipy.sparse.csgraph import dijkstra as _dij
        g = self.g; p = g.pads[pid]
        w = self.real_w(net) if hasattr(self, "real_w") else self.width[net]
        h = self.ESC_H; R_ = self.ESC_R
        xs = p["X"] - R_ + h * np.arange(int(2 * R_ / h) + 1); ys = p["Y"] - R_ + h * np.arange(int(2 * R_ / h) + 1)
        X, Y = np.meshgrid(xs, ys)
        pts = shapely.points(X.ravel(), Y.ravel())
        box = shapely.box(p["X"] - R_ - 1, p["Y"] - R_ - 1, p["X"] + R_ + 1, p["Y"] + R_ + 1)
        nid = self.netid[net]
        trk_ok = np.ones(X.size, bool); via_ok = np.ones(X.size, bool)
        trk_obs = []; via_obs = []        # (geometry, required centre distance) for the exact checks
        for q in g.pads:
            if q["net"] == p["net"] and q["net"] or q["kind"] == "npth" or not q["poly"].intersects(box):
                continue
            c = self.pad_clr(q, net) + m
            if l in q["layers"] or not q["layers"]:
                trk_obs.append((q["poly"], c + w / 2))
            if q["layers"]:
                via_obs.append((q["poly"], c + self.VIA_D / 2))
        for (x, y, r, q) in g.holes:
            if abs(x - p["X"]) < R_ + 2 and abs(y - p["Y"]) < R_ + 2:
                hp = shapely.Point(x, y).buffer(r, 32)
                trk_obs.append((hp, self.HOLE_CLR + w / 2 + m)); via_obs.append((hp, self.HOLE_CLR + self.VIA_D / 2 + m))
        for (x, y, r) in g.drills:
            if abs(x - p["X"]) < R_ + 2 and abs(y - p["Y"]) < R_ + 2:
                via_obs.append((shapely.Point(x, y).buffer(r, 32), self.H2H + self.VIA_DRILL / 2 + m))
        for poly, rl in self.rule_keep:
            if poly.intersects(box):
                if l in rl:
                    trk_obs.append((poly, w / 2 + m))
                via_obs.append((poly, self.VIA_D / 2 + m))
        for poly, ml, allowed in self.mask_keep:
            if poly.intersects(box) and allowed != nid:
                if ml == l:
                    trk_obs.append((poly, w / 2 + m))
                via_obs.append((poly, self.VIA_D / 2 + m))
        bnd = g.outline.boundary
        trk_obs.append((bnd, self.EDGE + w / 2 + m)); via_obs.append((bnd, self.EDGE + self.VIA_D / 2 + m))
        for geom, d in trk_obs:
            trk_ok &= shapely.distance(geom, pts) >= d
        for geom, d in via_obs:
            via_ok &= shapely.distance(geom, pts) >= d
        # no via in (over) the own pad: the escape leaves it with a track (as the human does)
        via_ok &= shapely.distance(p["poly"], pts) >= self.VIA_D / 2
        inside = shapely.contains_xy(g.outline, X.ravel(), Y.ravel())
        trk_ok &= inside; via_ok &= inside & trk_ok
        # lattice-only via restrictions (regions, not tight clearances), sampled at the nearest lattice cell
        gi = np.clip(((Y.ravel() - g.y0) / g.step).astype(int), 0, self.ni - 1)
        gj = np.clip(((X.ravel() - g.x0) / g.step).astype(int), 0, self.nj - 1)
        via_ok &= ~self.novia[gi, gj] & ((self.vtherm[gi, gj] == -1) | (self.vtherm[gi, gj] == nid)) & \
            ((self.vmask[gi, gj] == -1) | (self.vmask[gi, gj] == nid))
        n = X.shape[0]
        ok = trk_ok.reshape(n, n)
        ci = cj = int(round(R_ / h))
        ok[ci, cj] = True
        if not via_ok.any():
            return None
        idx = np.arange(n * n).reshape(n, n)
        rows, cols, dat = [], [], []
        for di, dj, c in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)):
            ja0, ja1 = max(0, -dj), n - max(0, dj)
            a = ok[0:n - di, ja0:ja1]; b = ok[di:n, ja0 + dj:ja1 + dj]
            ia = idx[0:n - di, ja0:ja1]; ib = idx[di:n, ja0 + dj:ja1 + dj]
            e = a & b
            rows.append(ia[e]); cols.append(ib[e]); dat.append(np.full(int(e.sum()), c * h))
        G = sparse.csr_matrix((np.concatenate(dat), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))
        dist, pred = _dij(G, directed=False, indices=idx[ci, cj], return_predecessors=True)
        cand = np.nonzero(via_ok & np.isfinite(dist))[0]
        if not len(cand):
            return None
        # nearest via site (path length), ties by index (deterministic)
        best = int(cand[np.lexsort((cand, dist[cand]))[0]])
        chain = []
        cur = best
        while cur >= 0:
            chain.append((float(xs[cur % n]), float(ys[cur // n])))
            cur = int(pred[cur]) if cur != idx[ci, cj] else -1
        chain.reverse()
        chain[0] = (p["X"], p["Y"])

        def seg_ok(a, b):
            s = shapely.LineString([a, b])
            for geom, d in trk_obs:
                if shapely.distance(geom, s) < d - m / 2:
                    return False
            return True
        # greedy farthest straight reach, exactly checked (the unit raster steps are the fallback)
        out = [chain[0]]; k = 0
        while k < len(chain) - 1:
            nxt = k + 1
            for k2 in range(len(chain) - 1, k + 1, -1):
                if seg_ok(chain[k], chain[k2]):
                    nxt = k2; break
            if nxt == k + 1 and not seg_ok(chain[k], chain[k + 1]):
                return None
            out.append(chain[nxt]); k = nxt
        return out, chain[-1]

    def _pad_escape(self, margin):
        """setup "pad_escape" (opt-in; research notes).  A signal pad deep in a fine-pitch package
        (test board AA U4, a staggered 0.5 mm aQFN: inner-row pins, 0.275 mm pads) can be sealed for the
        lattice: no exit between its neighbours and no via site within reach, because the human escape sits at
        ~0.001 mm slack off the lattice (a 0.46 mm via 0.126 mm from two foreign pins).  For each sealed pad an exact
        escape (pad -> track -> via, _escape_search) becomes FIXED copper of the sub-net "<net>\\tesc.<ref>.<pad>"
        (exported exactly, never rerouted); the pad's terminal becomes the via cell on every layer, so the net routes
        to the via like to a through-hole pad."""
        g = self.g
        zn = set(self.planes) | set(self.pour)
        made = 0
        for net in sorted(self.nets):
            if net in self.viaterm or SUB in net or net in zn or net in self.stitch or len(self.term.get(net, [])) < 2:
                continue
            for pid in list(self.nets[net]):
                p = g.pads[pid]
                if p["kind"] != "smd" or not self.pad_route_layers.get(pid) or not self._sealed(net, pid):
                    continue
                l = min(self.pad_route_layers[pid])
                res = self._escape_search(net, pid, l, margin)
                if res is None:
                    self.log("  pad escape %s %s.%s: sealed, no exact escape found" % (net, p["ref"], p["num"]))
                    continue
                pts, (vx, vy) = res
                vi, vj = g.ij(vx, vy)
                name = SUB.join([net, "esc.%s.%s" % (p["ref"], p["num"])])
                cells = []
                for a, b in zip(pts, pts[1:]):
                    nn = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.step / 2)) + 1)
                    for t in np.linspace(0.0, 1.0, nn):
                        c = (l,) + g.ij(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                        if not cells or cells[-1] != c:
                            cells.append(c)
                if cells[-1] != (l, vi, vj):
                    cells.append((l, vi, vj))
                cells += [(ll, vi, vj) for ll in range(self.NL) if ll != l]
                self.width[name] = self.width[net]
                self.netid[name] = self.netid[net]
                self.fixed[name] = net
                self.paths[name] = cells; self.vias[name] = [(vi, vj)]
                self.term_flat[name] = set()
                self.add_foot(name, self.footprint_cells(cells, self.width[name], [(vi, vj)], name))
                self.escape[name] = dict(pts=pts, via=(vx, vy), layer=l, pid=pid)
                self.esc_xy[(net, vi, vj)] = (vx, vy)
                # the pad's terminal is now the via cell on every layer (no in-pad piece: pid -1)
                Tn = (np.arange(self.NL), np.full(self.NL, vi), np.full(self.NL, vj), -1)
                self.term[net] = [Tn if t[3] == pid else t for t in self.term[net]]
                self.full_term[net] = [Tn if t[3] == pid else t for t in self.full_term[net]]
                self.term_flat[net] = set(int(v) for L, I, J, _ in self.full_term[net]
                                          for v in (L * self.ni * self.nj + I * self.nj + J))
                made += 1
                self.log("  pad escape %s %s.%s: exact via at (%.4f, %.4f), %d track pieces" % (
                    net, p["ref"], p["num"], vx, vy, len(pts) - 1))
        if made:
            self.log("pad escape: %d sealed pads get an exact escape via" % made)

    def _site_escape(self, bd, margin, reach):
        """setup "via_sites" (opt-in; ideas100 I053 sites, I054 global assignment; research notes
        not included).  Exact escapes for the pads the lattice cannot serve:
          * jobs: every SMD signal pad that `_sealed` finds sealed, and every plane / pour stub without a legal
            lattice via near it that does not route alone on the empty lattice (an inner BGA ground ball's pocket
            joins its own-net neighbours, so _sealed does not see it; a stub that routes anyway gets no escape);
          * options per job: the exact medial-axis via sites of the board's via sizes (setup via first, then the
            others) within `reach` (2 x reach for a job without any), each with its exact shortest track
            (pnr/viasites.py escape_options);
          * one global assignment: min cost (escape length + via size) with every job escaped where possible and no
            two chosen escapes in exact conflict (copper / hole clearance, hole-to-hole): a HiGHS MILP per
            conflict component (viasites.assign); this replaces I053's greedy net-order choice;
          * check (up to via_sites_rounds - 1 times): every net with a pad within 2.5 mm of a placed escape must
            route alone on the board; a failing net's pads there (the newly sealed ones first; a failing stub) join
            the jobs and the assignment is redone from scratch (test board T: U30.J7 / B4 and two GND cap stubs);
          * the chosen escapes become FIXED copper: a signal pad's terminal moves to the via cell on every layer;
            a plane / pour stub is complete.  Their lattice footprint is their exact copper as pad-like obstacles
            (owner maps, via-site maps: `_esc_copper`), so a 0.4 / 0.2 escape via blocks what a 0.4 via blocks,
            not the router's via kernel; export, the fill model and the exact stages see the exact size."""
        import collections
        from scipy.spatial import cKDTree
        import viasites
        g = self.g
        F = viasites.Fixed(bd, self.su, hole_arc=0.005)
        sv = (self.VIA_D, self.VIA_DRILL)
        sizes = [sv] + sorted((v for v in F.via_sizes() if abs(v[0] - sv[0]) > 1e-6 or abs(v[1] - sv[1]) > 1e-6),
                              key=lambda v: (v[0], v[1]))
        fpad = {(p["ref"], p["num"]): p for p in F.pads}
        jobs = []
        nstub_ok = 0
        for net in sorted(self.nets):
            if (net in self.fixed or net in self.stitch or (SUB in net and net not in self.viaterm) or
                    net in self.spokestub or net in self.far_join):
                continue
            stub = net in self.viaterm
            if not stub and len(self.term.get(net, [])) < 2:
                continue
            for pid in list(self.nets[net]):
                p = g.pads[pid]
                if p["kind"] != "smd" or not self.pad_route_layers.get(pid):
                    continue
                if (p["ref"], p["num"]) not in fpad:
                    continue
                if stub:
                    if self._lattice_via_near(net, p, reach):
                        continue
                    ok = self.route_net(net, 0.5)
                    self.rip(net); self.paths.pop(net, None); self.vias.pop(net, None)
                    if ok:
                        nstub_ok += 1
                        continue
                elif not self._sealed(net, pid):
                    continue
                jobs.append((net, pid, stub))
        if not jobs:
            return

        def accept_for(net, stub):
            vf = self.plane_vf(net) if stub else None
            nid = self.netid[net]

            def accept(x, y):
                i, j = g.ij(x, y)
                if not (0 <= i < self.ni and 0 <= j < self.nj):
                    return False
                if self.novia[i, j] or self.vtherm[i, j] not in (-1, nid) or self.vmask[i, j] not in (-1, nid):
                    return False
                return vf is None or not vf[i, j]
            return accept
        nmax = int(self.su.get("via_sites_nmax", 6))
        ocache = {}

        def options(job, rch):
            key = (job, rch)
            if key not in ocache:
                net, pid, stub = job
                p = g.pads[pid]
                l = min(self.pad_route_layers[pid])
                w = self.real_w(net)
                out = F.escape_options(fpad[(p["ref"], p["num"])], net.split(SUB)[0], g.layers[l], w, sizes,
                                       reach=rch, margin=margin, accept=accept_for(net, stub), nmax=nmax)
                for o in out:
                    o.update(net=net.split(SUB)[0], w=w, layer=l, reach=rch, cost=1.0 + o["length"] + 0.5 * o["d"])
                ocache[key] = out
            return ocache[key]

        def clr(a, b):
            return max(F.ncl.get(a, F.dflt_clr), F.ncl.get(b, F.dflt_clr), F.min_clr)

        def solve(jobs):
            opts = []
            for k, job in enumerate(jobs):
                o = options(job, reach) or options(job, 2 * reach)   # (2 x reach: test board AA U4.AC13's human via
                opts += [dict(x, job=k) for x in o]                  # is 1.5 mm out of the package)
            choice = [None] * len(jobs)
            for rnd in range(2):
                pairs = viasites.option_conflicts(opts, clr, F.h2h, F.hole_clr, margin)
                choice = viasites.assign(opts, len(jobs), pairs, time_limit=float(self.su.get("via_sites_time", 60.0)),
                                         log=self.log)
                # an unassigned job whose options were all within `reach`: add its long escapes and solve again
                more = [k for k in range(len(jobs)) if choice[k] is None and
                        all(o["reach"] == reach for o in opts if o["job"] == k)]
                if rnd or not more:
                    break
                for k in more:
                    opts += [dict(x, job=k) for x in options(jobs[k], 2 * reach)]
            return opts, choice
        t0 = time.time()
        rounds = int(self.su.get("via_sites_rounds", 3))
        for rnd in range(rounds):
            opts, choice = solve(jobs)
            undo = self._esc_place(jobs, opts, choice)
            if rnd == rounds - 1:
                break
            # check: every net with a pad near a placed escape routes alone on the (otherwise empty) board; a pad of
            # a failing net that the escapes sealed (or a failing stub) joins the jobs, and the assignment is redone
            vv = np.array([e["via"] for e in self.escape.values() if e.get("site")])
            if not len(vv):
                break
            kd = cKDTree(vv)
            near = collections.defaultdict(list)
            for net in sorted(self.nets):
                if net in self.fixed or net in self.stitch or net in self.spokestub or net in self.far_join or \
                        (SUB in net and net not in self.viaterm):
                    continue
                for pid in self.nets[net]:
                    p = g.pads[pid]
                    if p["kind"] == "smd" and self.pad_route_layers.get(pid) and (p["ref"], p["num"]) in fpad and \
                            kd.query([p["X"], p["Y"]])[0] <= 2.5:
                        near[net].append(pid)
            have = set((n, p) for n, p, _ in jobs)
            new = []
            for net in sorted(near):
                ok = self.route_net(net, 0.5)
                self.rip(net); self.paths.pop(net, None); self.vias.pop(net, None)
                if ok:
                    continue
                stub = net in self.viaterm
                cand = [pid for pid in near[net] if (net, pid) not in have]
                if not stub:
                    sealed = [pid for pid in cand if self._sealed(net, pid)]
                    cand = sealed or cand
                new += [(net, pid, stub) for pid in cand]
            self.log("via sites round %d: %d escapes, %d nets near them fail alone -> %d new jobs" % (
                rnd, sum(c is not None for c in choice), len(set(n for n, _, _ in new)), len(new)))
            if not new:
                break
            self._esc_undo(undo)
            jobs = jobs + new
        made = sum(c is not None for c in choice)
        self.log("via sites: %d of %d jobs get an exact medial-axis escape via (%d stubs route alone without one), "
                 "%.0f s" % (made, len(jobs), nstub_ok, time.time() - t0))

    def _esc_place(self, jobs, opts, choice):
        """make the chosen escapes fixed copper (see _site_escape); returns the undo record"""
        g = self.g
        undo = dict(vmap=(self.vpad if self.vpad is not None else self.via_ok).copy(), ncu=len(self.esc_cu),
                    names=[], terms={})
        for k, (net, pid, stub) in enumerate(jobs):
            p = g.pads[pid]
            if choice[k] is None:
                self.log("  via sites %s %s.%s: no exact site escape" % (net.replace(SUB, " "), p["ref"], p["num"]))
                continue
            e = opts[choice[k]]
            real = net.split(SUB)[0]
            l = e["layer"]
            pts, (vx, vy) = list(e["pts"]), e["via"]
            pts[0] = (p["X"], p["Y"])
            vi, vj = g.ij(vx, vy)
            cells = []
            for a, b in zip(pts, pts[1:]):
                nn = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.step / 2)) + 1)
                for t in np.linspace(0.0, 1.0, nn):
                    c = (l,) + g.ij(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                    if not cells or cells[-1] != c:
                        cells.append(c)
            if not cells or cells[-1] != (l, vi, vj):
                cells.append((l, vi, vj))
            cells += [(ll, vi, vj) for ll in range(self.NL) if ll != l]
            name = net if stub else SUB.join([net, "esc.%s.%s" % (p["ref"], p["num"])])
            if not stub:
                self.width[name] = self.width[net]
                self.netid[name] = self.netid[net]
                self.term_flat[name] = set()
            self.fixed[name] = real
            self.paths[name] = cells; self.vias[name] = [(vi, vj)]
            self.add_foot(name, ([], []))          # (the lattice sees the exact copper through _esc_copper)
            self.escape[name] = dict(pts=pts, via=(vx, vy), layer=l, pid=pid, d=e["d"], drill=e["drill"], site=True)
            self.esc_xy[(real, vi, vj)] = (vx, vy)
            undo["names"].append((name, stub, (real, vi, vj)))
            self._esc_copper(real, self.netid[net], pts, l, vx, vy, e["d"], e["drill"], e["w"])
            if not stub:
                if net not in undo["terms"]:
                    undo["terms"][net] = (self.term[net], self.full_term[net], self.term_flat[net])
                Tn = (np.arange(self.NL), np.full(self.NL, vi), np.full(self.NL, vj), -1)
                self.term[net] = [Tn if t[3] == pid else t for t in self.term[net]]
                self.full_term[net] = [Tn if t[3] == pid else t for t in self.full_term[net]]
                self.term_flat[net] = set(int(v) for L, I, J, _ in self.full_term[net]
                                          for v in (L * self.ni * self.nj + I * self.nj + J))
            self.log("  via sites %s %s.%s: exact via %.2f/%.2f at (%.4f, %.4f), slack %.4f, %d track pieces" % (
                net.replace(SUB, " "), p["ref"], p["num"], e["d"], e["drill"], vx, vy, e["slack"], len(pts) - 1))
        self.owner_cache = {}
        return undo

    def _esc_undo(self, undo):
        """remove the escapes _esc_place made (back to the state before it)"""
        if self.vpad is not None:
            self.vpad[...] = undo["vmap"]
        else:
            self.via_ok[...] = undo["vmap"]
        del self.esc_cu[undo["ncu"]:]
        for name, stub, xy in undo["names"]:
            self.fixed.pop(name, None); self.paths.pop(name, None); self.vias.pop(name, None)
            self.foot.pop(name, None); self.escape.pop(name, None); self.esc_xy.pop(xy, None)
            if not stub:
                self.width.pop(name, None); self.netid.pop(name, None); self.term_flat.pop(name, None)
        for net, (t, ft, tf) in undo["terms"].items():
            self.term[net], self.full_term[net], self.term_flat[net] = t, ft, tf
        self.owner_cache = {}

    def _esc_copper(self, real, nid, pts, l, vx, vy, d, drill, w):
        """a via_sites escape as pad-like fixed copper: the via disk (every layer), the track (its layer) and the
        drill (hole clearance to other nets' tracks; hole-to-hole and hole clearance to every via) enter the owner maps (_cu_pads) and the via-site maps (vpad with true_rules, else via_ok) at their
        exact size"""
        g = self.g
        NL = self.NL
        base = dict(kind="esc", net=real, cfl=None, ovr=None, mask_exp=0.0, ref="esc", num="")
        cu = [dict(base, poly=shapely.Point(vx, vy).buffer(d / 2, quad_segs=32), layers=set(range(NL)))]
        if len(pts) > 1:
            cu.append(dict(base, poly=shapely.LineString(pts).buffer(w / 2, quad_segs=16), layers={l}))
        hole = shapely.Point(vx, vy).buffer(drill / 2, quad_segs=32)
        cu.append(dict(base, poly=hole, layers=set(range(NL)), cfl=self.HOLE_CLR,
                       ovr=self.HOLE_CLR - self.PADX))
        self.esc_cu += cu
        for q in cu[:-1]:
            c = self.pad_clr(q, None) if self.TRUE else self.CLR + self.xc(real)
            r = max(self.VIA_D / 2 + c, self.VIA_DRILL / 2 + self.HOLE_CLR) + CLR_M + 0.005
            i0, j0, m = g.sub(q["poly"], r)
            if not m.size:
                continue
            if self.vpad is not None:
                blk = self.vpad[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                cur = blk[m]
                blk[m] = np.where(cur == -1, nid, np.where(cur == nid, nid, -2))
            else:
                v = self.via_ok[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                v[m] = False
        r = max(self.VIA_DRILL / 2 + self.H2H, self.VIA_D / 2 + self.HOLE_CLR) + CLR_M + 0.005
        i0, j0, m = g.sub(hole, r)
        if m.size:
            if self.vpad is not None:
                v = self.vpad[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                v[m] = -2
            else:
                v = self.via_ok[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                v[m] = False

    def _lattice_via_near(self, net, p, reach):
        """via_sites: a legal lattice via site of net (via_ok, own-pad rule, plane region, thermal / mask
        reservations) within reach of pad p's centre (a plane stub without one is treated like a sealed pad: an
        inner BGA ground ball's pocket joins its own-net neighbours, so _sealed does not see it)"""
        g = self.g
        i0, j0 = g.ij(p["X"] - reach, p["Y"] - reach); i1, j1 = g.ij(p["X"] + reach, p["Y"] + reach)
        i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(i1, self.ni - 1), min(j1, self.nj - 1)
        nid = self.netid[net]
        m = self.via_ok[i0:i1 + 1, j0:j1 + 1].copy()
        X = g.X[i0:i1 + 1, j0:j1 + 1]; Y = g.Y[i0:i1 + 1, j0:j1 + 1]
        m &= np.hypot(X - p["X"], Y - p["Y"]) <= reach
        vf = self.plane_vf(net)
        if vf is not None:
            m &= ~vf[i0:i1 + 1, j0:j1 + 1]
        vt = self.vtherm[i0:i1 + 1, j0:j1 + 1]; vm = self.vmask[i0:i1 + 1, j0:j1 + 1]
        m &= ((vt == -1) | (vt == nid)) & ((vm == -1) | (vm == nid))
        if self.vpad is not None:
            vp = self.vpad[i0:i1 + 1, j0:j1 + 1]; vo = self.vown[i0:i1 + 1, j0:j1 + 1]
            m &= ((vp == -1) | (vp == nid)) & (vo != nid)
        return bool(m.any())

    def plane_vf(self, net):
        """the via-forbid map that applies to a (sub-)net: its plane net's, except for far-pad joins (any via)."""
        if net in self.far_join:
            return None
        return self.via_forbid.get(net.split(SUB)[0])

    # ------------------------------------------------------------------ kernels / classes
    def kernel(self, r):
        key = round(r, 4)
        if key not in self._K:
            k = int(math.ceil(r / self.step))
            a = np.arange(-k, k + 1)
            self._K[key] = ((a[:, None] ** 2 + a[None] ** 2) * self.step ** 2 < (r + SLACK) ** 2).astype(np.float32)
        return self._K[key]

    # ------------------------------------------------------------------ true_rules (R6-2)
    def _width_class_xc(self):
        """per width class: the smallest class extra (xc) of any net whose spacing width falls in it (0 for a class no
        net uses yet).  Two tracks of classes q, k then need WCLS[q]/2 + WCLS[k]/2 + CLR - min(WXC[q], WXC[k]) between
        centres: real_a/2 + real_b/2 + max(clr_a, clr_b) for every net pair (never less).  add_foot lowers a class's
        value if a net with a smaller extra ever lands in it (and re-stamps)."""
        x = [None] * len(self.WCLS)
        for k, w in self.width.items():
            q = self.wcls(w)
            v = self.xc(k) if abs(self.WCLS[q] - w) < 1e-6 else 0.0
            x[q] = v if x[q] is None else min(x[q], v)
        return [v or 0.0 for v in x]

    def _kt_r(self, q, k):
        r = self.WCLS[q] / 2 + self.CLR + self.CLR_MT + self.WCLS[k] / 2
        if self.WXC is not None:
            r -= min(self.WXC[q], self.WXC[k])
        return r

    def _xc_pair(self, a, b):
        """lattice track-track spacing reduction for the pair (true_rules: class max instead of sum)"""
        return min(self.xc(a), self.xc(b)) if self.TRUE else 0.0

    def _wxc_guard(self, net, rec):
        """true_rules: a footprint of `net` in a width class whose WXC exceeds the net's class extra would be spaced
        too tightly; lower the class value, rebuild its kernels and re-stamp every footprint (rare)."""
        x = self.xc(net)
        low = [kw for kw, _ in rec[0] if x < self.WXC[kw] - 1e-9]
        if not low:
            return
        for f in self.foot:
            self._foot_delta(self.foot[f], -1)
        for kw in low:
            self.WXC[kw] = x
        NQ = len(self.WCLS)
        self.KT = [[self._off(self._kt_r(q, k)) for k in range(NQ)] for q in range(NQ)]
        for f in self.foot:
            self._foot_delta(self.foot[f], +1)

    def pad_clr(self, p, net):
        """clearance between pad p and copper of `net` (real edges).  true_rules: a local override of the pad (or its
        footprint) replaces the class values; otherwise the larger class clearance."""
        if self.TRUE and p.get("ovr") is not None:
            return p["ovr"] + self.PADX
        c = max(self.clr(p["net"]), self.clr(net))
        return (c if p.get("cfl") is None else max(c, p["cfl"])) + self.PADX

    def _via_rc(self, p):
        """via centre to pad p's copper: VIA_RC, or the pad's raising local override + the via radius (+ margin)"""
        return self.VIA_RC if p.get("cfl") is None else max(self.VIA_RC, self.VIA_D / 2 + p["cfl"] + CLR_M)

    def _local_clr_floor(self, bd, su):
        """KiCad's pad / footprint LOCAL clearance overrides (pad value, else its footprint's; floored at the board
        minimum clearance, and for a hole at the board hole clearance) are honoured by DEFAULT wherever they RAISE the
        clearance the model would use (a lower override only matters to true_rules, which may relax to it):
          * copper pads (SMD / PTH, with or without net): pad["cfl"] = the override when it exceeds the pad's class
            clearance; every pad-clearance test takes max(class model, cfl);
          * NPTH holes: KiCad's hole clearance of the pad is max(override, hole clearance) (and its copper ring, when
            the pad is larger than its drill, keeps the override): the hole radius in g.holes grows by the excess, so
            every HOLE_CLR test against it (lattice hole_dist, exact checks, exact / gridless stages) gets it.
        Boards without such overrides are unchanged (no key set, no radius changed, CLR_MAX unchanged)."""
        g = self.g
        fpc = {ref: f["local_clr"] for ref, f in bd["fps"].items() if f.get("local_clr")}
        if any("local_clr" not in f for f in bd["fps"].values()):      # extract before 11-23: parse the board file
            import fillmodel
            fpc = dict(fillmodel._fp_clearances(bd.get("src")), **fpc)

        def ovr(p):
            o = p.get("local_clr") or fpc.get(p["ref"])
            return float(o) if o else None
        for p in g.pads:
            if p.get("nc_net") and p["kind"] != "npth":
                # a one-pad no-connect (grid.py: no net) keeps its KiCad net's class clearance (I101): KiCad applies
                # the pair max of the classes, the no-net model the board clearance
                c = self.NETCLR.get(p["nc_net"], self.CLR)
                if c > self.clr(None) + 1e-9 and c > (p.get("cfl") or 0.0):
                    p["cfl"] = c
                    self.CLR_MAX = max(self.CLR_MAX, c)
            o = ovr(p)
            if o is None or p["kind"] == "npth":
                continue
            o = max(o, self.MINCLR)
            if o > self.clr(p["net"]) + 1e-9:
                p["cfl"] = max(o, p.get("cfl") or 0.0)
                self.CLR_MAX = max(self.CLR_MAX, o)
        hc = float(su["hole_clearance"])
        ec = float(su.get("edge_clearance") or 0.0)
        for k, (x, y, r, p) in enumerate(g.holes):
            o = ovr(p)
            # I136: KiCad treats an NPTH slot (oval drill) as board edge: copper keeps max(hole clearance, edge
            # clearance) from it (a round NPTH hole only the hole clearance; tested in KiCad 9)
            es = max(ec - hc, 0.0) if grid_npth_slot(p) else 0.0
            if o is None and es <= 0:
                continue
            e = es
            if o is not None:
                e = max(e, max(o, hc) - hc)
                rp = max(p["W"], p["H"]) / 2
                if not p.get("hole_seg") and rp > r + 1e-6:
                    e = max(e, rp - r + max(o, self.MINCLR) - hc)
            if e > 1e-9:
                g.holes[k] = (x, y, r + e, p)
                p["hole_e"] = e             # (exact stages widen their hole window by it)

    def _via_pad_map(self):
        """true_rules via sites: (ni, nj) int32, the net id of the pads whose clearance zone for a via covers the site
        (-1 none, -2 pads of several nets / a pad without net / inside an SMD pad).  A via of net n may sit where the
        map is -1 or n: next to (or overlapping) its own pads, never other nets' (copper clearance with the pad's
        override / class, hole clearance from the via drill; plus the lattice margin)."""
        g = self.g
        vp = np.full((self.ni, self.nj), -1, np.int32)
        for p in g.pads:
            if p["kind"] == "npth":
                continue
            nid = self.netid.get(p["net"], -3) if p["net"] else -3
            c = max(self.pad_clr(p, None), p["mask_exp"])
            r = max(self.VIA_D / 2 + c, self.VIA_DRILL / 2 + self.HOLE_CLR) + CLR_M + 0.005
            i0, j0, m = g.sub(p["poly"], r)
            if m.size:
                blk = vp[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                cur = blk[m]
                blk[m] = np.where(cur == -1, nid, np.where(cur == nid, nid, -2))
            if p["kind"] != "pth":
                # no via centre inside an SMD pad unless the whole via fits in the pad (exposed-pad / large-pad
                # via-in-pad, as _ep_vias and the keep-out fallback place them): a small pad keeps the dog-bone style
                i0, j0, m = g.sub(p["poly"], 0.0)
                if m.size:
                    inner = p["poly"].buffer(-(self.VIA_D / 2) + 1e-3)
                    if not inner.is_empty:
                        X = g.X[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]; Y = g.Y[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                        m = m & ~shapely.contains_xy(inner, X, Y)
                    blk = vp[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                    blk[m] = -2
        return vp

    def vsite(self, net, i, j):
        """true_rules own-pad via test of one site (always True without the key)"""
        if self.vpad is None:
            return True
        nid = self.netid[net]
        return self.vpad[i, j] in (-1, nid) and self.vown[i, j] != nid

    def xc(self, net):
        """extra clearance of a net's class over the board clearance (0 for most nets)"""
        if not net or not self.NETCLR:
            return 0.0
        return max(0.0, self.NETCLR.get(net.split(SUB)[0], self.CLR) - self.CLR)

    def clr(self, net):
        """clearance of a net's class (pair clearance = max of the two)"""
        return self.CLR + self.xc(net)

    def real_w(self, net):
        """exported copper width (the router's width carries the class extra on both sides)"""
        return round(self.width[net] - 2 * self.xc(net), 4)

    def wcls(self, w):
        for k, c in enumerate(self.WCLS):
            if w <= c + 1e-6:
                return k
        return len(self.WCLS) - 1

    # ------------------------------------------------------------------ pads
    def owner(self, w, xt=0.0):
        """(NL, ni, nj) int32: net id of the pad whose clearance zone (for a track of width w) covers the cell,
        -1 free, -2 two different nets, -3 a pad without net.  true_rules: xt = the track net's class extra (carried in
        w on both sides): the zone is the pair clearance (pad override, else the class max) + the real half width."""
        if self.TRUE:
            return self._owner_true(w, xt)
        key = round(w, 4)
        if key in self.owner_cache:
            return self.owner_cache[key]
        g = self.g
        own = np.full((self.NL, self.ni, self.nj), -1, np.int32)
        for p in self._cu_pads():
            if p["kind"] == "npth" or not p["layers"]:
                continue
            nid = self.netid.get(p["net"], -3) if p["net"] else -3
            i0, j0, m = g.sub(p["poly"], max(self.CLR + self.xc(p["net"]) + self.PADX, (p["cfl"] + self.PADX) if p.get("cfl") else 0.0, p["mask_exp"]) + w / 2 + PAD_M)
            if not m.size:
                continue
            for l in p["layers"]:
                blk = own[l, i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                cur = blk[m]
                blk[m] = np.where(cur == -1, nid, np.where(cur == nid, nid, -2))
        self.owner_cache[key] = own
        return own

    def _cu_pads(self):
        """pads for the owner maps: the board's pads, then the via_sites escapes' exact copper (empty by default)"""
        return self.g.pads if not self.esc_cu else list(self.g.pads) + self.esc_cu

    def _owner_true(self, w, xt):
        key = (round(w, 4), round(xt, 4))
        if key in self.owner_cache:
            return self.owner_cache[key]
        g = self.g
        own = np.full((self.NL, self.ni, self.nj), -1, np.int32)
        for p in self._cu_pads():
            if p["kind"] == "npth" or not p["layers"]:
                continue
            nid = self.netid.get(p["net"], -3) if p["net"] else -3
            c = (p["ovr"] if p.get("ovr") is not None else max(self.CLR + max(self.xc(p["net"]), xt), p.get("cfl") or 0.0)) + self.PADX
            i0, j0, m = g.sub(p["poly"], max(c, p["mask_exp"]) + w / 2 - xt + PAD_M)
            if not m.size:
                continue
            for l in p["layers"]:
                blk = own[l, i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
                cur = blk[m]
                blk[m] = np.where(cur == -1, nid, np.where(cur == nid, nid, -2))
        self.owner_cache[key] = own
        return own

    # ------------------------------------------------------------------ occupancy
    def flat(self, l, i, j):
        return (l * self.ni + i) * self.nj + j

    def footprint_cells(self, cells, w, vias, net=None):
        tf = self.term_flat.get(net, set()) if net is not None else set()
        kw = self.wcls(w)
        seen = set(); idx = []
        for (l, i, j) in cells:
            f = self.flat(l, i, j)
            if f in tf or f in seen:
                continue
            seen.add(f); idx.append(f)
        rec = [(kw, np.array(idx, np.int64))] if idx else []
        return (rec, sorted(set((int(i), int(j)) for i, j in vias)))

    def add_foot(self, net, rec):
        if self.WXC is not None:
            self._wxc_guard(net, rec)
        self.foot[net] = rec
        self._foot_delta(rec, 1)
        for _, arr in rec[0]:
            np.add.at(self._cic, arr, 1)
            for f in arr.tolist():
                self._ci.setdefault(f, []).append(net)
        for v in rec[1]:
            self._vi.setdefault(v, []).append(net)
            self._vic[v] += 1

    def _foot_delta(self, rec, sgn):
        cells, vv = rec
        NQ = len(self.WCLS)
        for k, idx in cells:
            np.add.at(self.cen[k].reshape(-1), idx, sgn)
            ls = idx // (self.ni * self.nj); ii = (idx // self.nj) % self.ni; jj = idx % self.nj
            for q in range(NQ):
                di, dj = self.KT[q][k]
                _stamp(self.Tq[q], ls, ii, jj, di, dj, sgn)
            di, dj = self.KV[k]
            _stamp(self.Vq, np.zeros_like(ii), ii, jj, di, dj, sgn)
        if vv:
            vi = np.array([v[0] for v in vv], np.int64); vj = np.array([v[1] for v in vv], np.int64)
            for i, j in vv:
                self.vcen[i, j] += sgn
            for q in range(NQ):
                di, dj = self.KTV[q]
                _stamp_all(self.Tq[q], vi, vj, di, dj, sgn)
            di, dj = self.KVV
            _stamp(self.Vq, np.zeros_like(vi), vi, vj, di, dj, sgn)

    def rip(self, net):
        if net in getattr(self, "fixed", {}):
            return
        rec = self.foot.pop(net, None)
        if rec is not None:
            self._foot_delta(rec, -1)
            for _, arr in rec[0]:
                np.subtract.at(self._cic, arr, 1)
                for f in arr.tolist():
                    v = self._ci.get(f)
                    if v is not None:
                        v.remove(net)
                        if not v:
                            del self._ci[f]
            for v in rec[1]:
                self._vi[v].remove(net)
                self._vic[v] -= 1
        self.paths.pop(net, None); self.vias.pop(net, None)

    def _win(self, i0, i1, j0, j1, pad):
        return max(i0 - pad, 0), min(i1 + pad, self.ni - 1), max(j0 - pad, 0), min(j1 + pad, self.nj - 1)

    def occ_maps(self, i0, i1, j0, j1, w):
        """track occupancy (NL, H, W) for a centreline of width w and via occupancy (H, W) in a window
        (slices of the incrementally maintained maps; same kernels as the old per-search correlation)."""
        q = self.wcls(w)
        occ = self.Tq[q][:, i0:i1 + 1, j0:j1 + 1].astype(np.float32)
        vocc = self.Vq[0, i0:i1 + 1, j0:j1 + 1].astype(np.float32)
        return occ, vocc

    def _occ_without(self, recs, i0, i1, j0, j1, w):
        """occ_maps(i0, i1, j0, j1, w) as if the footprints recs were ripped: the window slice minus only their stamps
        inside the window (exact integers: the same maps as rip, slice and re-add, at window cost)."""
        q = self.wcls(w)
        occ = self.Tq[q][:, i0:i1 + 1, j0:j1 + 1].copy()
        vocc = self.Vq[0, i0:i1 + 1, j0:j1 + 1].copy()
        for cells, vv in recs:
            for k, idx in cells:
                di, dj = self.KT[q][k]; vdi, vdj = self.KV[k]
                _unstamp_win(occ, vocc, idx, self.ni, self.nj, i0, j0, di, dj, vdi, vdj, False, -1)
            if vv:
                vf = np.array([v[0] * self.nj + v[1] for v in vv], np.int64)
                di, dj = self.KTV[q]; vdi, vdj = self.KVV
                _unstamp_win(occ, vocc, vf, self.ni, self.nj, i0, j0, di, dj, vdi, vdj, True, -1)
        return occ.astype(np.float32), vocc.astype(np.float32)

    def net_occ(self, net, i0, i1, j0, j1, own=None):
        """occupancy without the net's own electrical copper (sub-nets / stubs of the same net are not obstacles;
        only hole spacing to same-net vias remains, except an exact shared via).  own: the net's own footprint, left
        in place by the caller (net_conflicts) but to be removed as well."""
        w = self.width[net]
        nid = self.netid.get(net)
        same = [f for f in self.foot if f != net and self.netid.get(f) == nid]
        if 0 <= i0 <= i1 < self.ni and 0 <= j0 <= j1 < self.nj:
            occ, vocc = self._occ_without([self.foot[f] for f in same] + ([own] if own is not None else []),
                                          i0, i1, j0, j1, w)
        else:
            assert own is None
            for f in same:
                self._foot_delta(self.foot[f], -1)
            try:
                occ, vocc = self.occ_maps(i0, i1, j0, j1, w)
            finally:
                for f in same:
                    self._foot_delta(self.foot[f], +1)
        sv = {v for f in same for v in self.foot[f][1]}
        if sv:
            r = int(math.ceil(self.OWN_VIA_MIN / self.step))
            for (vi, vj) in sv:
                a0, a1 = max(vi - r, i0), min(vi + r, i1); c0, c1 = max(vj - r, j0), min(vj + r, j1)
                if a0 > a1 or c0 > c1:
                    continue
                yy, xx = np.mgrid[a0:a1 + 1, c0:c1 + 1]
                m = ((yy - vi) ** 2 + (xx - vj) ** 2) * self.step ** 2 < self.OWN_VIA_MIN ** 2
                m &= ~((yy == vi) & (xx == vj))
                vocc[a0 - i0:a1 - i0 + 1, c0 - j0:c1 - j0 + 1] += m
        return occ, vocc

    def blocked_map(self, net, i0, i1, j0, j1):
        g = self.g
        w = self.width[net]
        nid = self.netid[net]
        e = g.edge[i0:i1 + 1, j0:j1 + 1] > self.EDGE + w / 2 + 0.005
        e &= self.hole_dist[i0:i1 + 1, j0:j1 + 1] > self.HOLE_CLR + w / 2 + 0.005
        blocked = np.repeat(~e[None], self.NL, axis=0)
        o = (self.owner(w, self.xc(net)) if self.TRUE else self.owner(w))[:, i0:i1 + 1, j0:j1 + 1]
        blocked |= (o != -1) & (o != nid)
        if self.rule_keep:
            blocked |= self.keep_map(w)[:, i0:i1 + 1, j0:j1 + 1]
        if self.mask_keep:
            mm = self.mask_map(w)[:, i0:i1 + 1, j0:j1 + 1]
            blocked |= (mm != -1) & (mm != nid)
        if net in self.geo_block:
            blocked |= self.geo_block[net][:, i0:i1 + 1, j0:j1 + 1]
        if self.therm_hard:
            t = self.therm_map(w, True)[:, i0:i1 + 1, j0:j1 + 1]
            blocked |= (t != -1) & (t != nid)
        blocked &= ~self.corr_mask(net, i0, i1, j0, j1)
        return blocked

    def centre_list(self, net):
        tf = self.term_flat.get(net, set())
        return [(l, i, j) for (l, i, j) in self.paths.get(net, []) if self.flat(l, i, j) not in tf]

    def net_conflicts(self, net):
        cells = self.centre_list(net)
        V = sorted(set(self.vias.get(net, [])))
        if not cells and not V:
            return []
        rec = self.foot.get(net)
        P, VV = self.paths[net], self.vias[net]
        pts = [(i, j) for _, i, j in cells] + V
        I = [p[0] for p in pts]; J = [p[1] for p in pts]
        i0, i1, j0, j1 = min(I), max(I), min(J), max(J)
        fast = net not in self.fixed
        if fast:
            # (the old code ripped the net and re-added it.)  Only the occupancy maps need the net's own copper
            # gone: net_occ removes it inside the window; every other test skips the own net by net id.  The
            # dict-order side effect is kept: the net moves to the end of foot, paths and vias as rip + re-add did.
            self.foot.pop(net, None); self.paths.pop(net, None); self.vias.pop(net, None)
            occ, vocc = self.net_occ(net, i0, i1, j0, j1, own=rec)
        else:
            self.rip(net)
            occ, vocc = self.net_occ(net, i0, i1, j0, j1)
        blk = self.blocked_map(net, i0, i1, j0, j1)
        bad = []
        cm = self.corr.get(net, {})
        for (l, i, j) in cells:
            if blk[l, i - i0, j - j0]:
                bad.append((l, i, j))
            elif occ[l, i - i0, j - j0] > 0:
                # the grid says too close; when corridor cells are involved, decide on the exact projected points
                if not self.exact_ok(net, l, i, j):
                    bad.append((l, i, j))
        if True:
            for c in self.corr_seg_bad(net, P):
                if c not in bad:
                    bad.append(c)
        if self.BAND:
            for c in self.band_seg_bad(net, P):
                if c not in bad:
                    bad.append(c)
        vf = self.plane_vf(net)
        for (i, j) in V:
            if vocc[i - i0, j - j0] > 0 or not self.via_ok[i, j] or (vf is not None and vf[i, j]) or \
                    self.vtherm[i, j] not in (-1, self.netid[net]) or self.vmask[i, j] not in (-1, self.netid[net]) or \
                    not self.vsite(net, i, j) or self._via_blocked(net, i, j):
                bad.append((-1, i, j))
        self.paths[net] = P; self.vias[net] = VV
        if rec is not None:
            if fast:
                self.foot[net] = rec
            else:
                self.add_foot(net, rec)
        if len(V) > 1:
            A = np.array(V, float) * self.step
            d = np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1)) + np.eye(len(A)) * 9
            if (d < self.OWN_VIA_MIN - 1e-6).any():
                bad.append((-2, V[0][0], V[0][1]))
        return bad

    def pad_tree(self, l):
        """STRtree of the pad polygons on routing layer l (with their nets)."""
        if not hasattr(self, "_ptree"):
            self._ptree = {}
        if l not in self._ptree:
            ps = [p for p in self.g.pads if p["kind"] != "npth" and l in p["layers"]]
            self._ptree[l] = (shapely.STRtree([p["poly"] for p in ps]), ps)
        return self._ptree[l]

    def corr_seg_bad(self, net, cells):
        """cells ending a unit segment that touches a corridor cell and comes closer than CLR to a foreign pad
        (exact geometry: the projected corridor point to the neighbouring cell centre).

        Same answers as corr_seg_bad_ref (the original, kept for dual-run checks), faster: the foreign copper near a
        segment comes from a numpy scan of the occupancy count (_cic) instead of a Python loop over every cell of
        the (2rr+1)^2 neighbourhoods, and the point-segment distance is closed-form; only a distance within 1e-9 of
        the limit is decided by shapely as before (the closed form is good to ~1e-13 mm), so every answer is the
        shapely one."""
        cm = self.corr.get(net, {}); tf = self.term_flat.get(net, set())
        real = net.split(SUB)[0]; w = self.width[net]
        out = []
        ni, nj = self.ni, self.nj
        nid = None
        for a, b in zip(cells, cells[1:]):
            la, ia, ja = a; lb, ib, jb = b
            if la != lb or abs(ia - ib) > 1 or abs(ja - jb) > 1:
                continue
            fa, fb = (la * ni + ia) * nj + ja, (lb * ni + ib) * nj + jb
            if fa not in cm and fb not in cm and fa not in tf and fb not in tf:
                continue
            xa, ya, _ = self.point(net, *a); xb, yb, _ = self.point(net, *b)
            pt = (xa, ya) == (xb, yb)
            seg = None
            # the pad test depends only on the segment, the width and the net (pads never change): memoised
            pk = (la, xa, ya, xb, yb, w, real)
            hit = self._padhit.get(pk)
            if hit is None:
                seg = shapely.LineString([(xa, ya), (xb, yb)]) if not pt else shapely.Point(xa, ya)
                tree, ps = self.pad_tree(la)
                hit = False
                for k in tree.query(seg, predicate="dwithin", distance=w / 2 + self.CLR_MAX):
                    q = ps[k]
                    if self.TRUE:
                        lim_p = w / 2 - self.xc(real) + self.pad_clr(q, real)
                    else:
                        lim_p = w / 2 + max(self.CLR + self.xc(q["net"]), q.get("cfl") or 0.0) + self.PADX
                    if q["net"] != real and q["poly"].distance(seg) < lim_p - 1e-6:
                        hit = True; break
                self._padhit[pk] = hit
            if not hit:
                if nid is None:
                    nid = self.netid[net]
                    rr = int(math.ceil((w / 2 + self.CLR + CLR_M + max(self.WCLS) / 2) / self.step)) + 1
                    cic = self._cic.reshape(self.NL, ni, nj); ci = self._ci
                    corr = self.corr; netid = self.netid; width = self.width; CLR = self.CLR
                    g = self.g; gx0, gy0, gs = g.x0, g.y0, g.step
                r0, r1 = max(min(ia, ib) - rr, 0), min(max(ia, ib) + rr, ni - 1)
                c0, c1 = max(min(ja, jb) - rr, 0), min(max(ja, jb) + rr, nj - 1)
                II, JJ = np.nonzero(cic[la, r0:r1 + 1, c0:c1 + 1])
                if len(II):
                    dx, dy = xb - xa, yb - ya; L2 = dx * dx + dy * dy
                    for i_, j_ in zip((II + r0).tolist(), (JJ + c0).tolist()):
                        if not ((abs(i_ - ia) <= rr and abs(j_ - ja) <= rr) or (abs(i_ - ib) <= rr and abs(j_ - jb) <= rr)):
                            continue
                        f_ = (la * ni + i_) * nj + j_
                        for o in ci.get(f_, ()):
                            if netid.get(o) == nid:
                                continue
                            co = corr.get(o, {}).get(f_)
                            if co is None:
                                xo, yo = gx0 + (j_ + 0.5) * gs, gy0 + (i_ + 0.5) * gs
                            else:
                                xo, yo, co = self.point(o, la, i_, j_)
                            if o not in width:
                                continue        # stale index entry of a removed run-time sub-net (spoke stub)
                            lim = w / 2 + width[o] / 2 + CLR + (0.0 if co else self.CLR_MT) - self._xc_pair(net, o)
                            thr = lim - 1e-6
                            if pt:
                                d = math.hypot(xo - xa, yo - ya)
                            else:
                                r = ((xo - xa) * dx + (yo - ya) * dy) / L2
                                if r <= 0.0:
                                    d = math.hypot(xo - xa, yo - ya)
                                elif r >= 1.0:
                                    d = math.hypot(xo - xb, yo - yb)
                                else:
                                    d = abs((ya - yo) * dx - (xa - xo) * dy) / math.sqrt(L2)
                            if d < thr - 1e-9:
                                hit = True; break
                            if d < thr + 1e-9:
                                if seg is None:
                                    seg = shapely.LineString([(xa, ya), (xb, yb)]) if not pt else shapely.Point(xa, ya)
                                if seg.distance(shapely.Point(xo, yo)) < thr:
                                    hit = True; break
                        if hit:
                            break
            if hit:
                out.append(tuple(b))
        return out

    def band_seg_bad(self, net, cells):
        """setup band_check: cells ending a unit segment of `net` that comes closer than the clearance to a foreign
        track point, by the exact point-to-segment distance, where the lattice's centre-distance test (margin 0) can
        be optimistic: a diagonal segment against every foreign track point near it, an axis segment against foreign
        off-lattice (corridor) points.  Segments touching the net's own corridor / terminal cells are corr_seg_bad's.
        (A segment-to-segment distance is attained at an endpoint of one of the two; a lattice point's distance to an
        axis unit segment is its distance to an end cell, which the occupancy kernels already test.)"""
        cm = self.corr.get(net, {}); tf = self.term_flat.get(net, set())
        w = self.width[net]
        ni, nj = self.ni, self.nj
        nid = self.netid[net]
        rr = int(math.ceil((w / 2 + self.CLR + max(self.WCLS) / 2) / self.step)) + 1
        cic = self._cic.reshape(self.NL, ni, nj); ci = self._ci
        corr = self.corr; netid = self.netid; width = self.width; CLR = self.CLR
        gx0, gy0, gs = self.g.x0, self.g.y0, self.g.step
        out = []
        for a, b in zip(cells, cells[1:]):
            la, ia, ja = a; lb, ib, jb = b
            if la != lb or abs(ia - ib) > 1 or abs(ja - jb) > 1 or (ia == ib and ja == jb):
                continue
            fa, fb = (la * ni + ia) * nj + ja, (lb * ni + ib) * nj + jb
            if fa in cm or fb in cm or fa in tf or fb in tf:
                continue
            diag = ia != ib and ja != jb
            xa, ya = gx0 + (ja + 0.5) * gs, gy0 + (ia + 0.5) * gs
            xb, yb = gx0 + (jb + 0.5) * gs, gy0 + (ib + 0.5) * gs
            dx, dy = xb - xa, yb - ya; L2 = dx * dx + dy * dy
            r0, r1 = max(min(ia, ib) - rr, 0), min(max(ia, ib) + rr, ni - 1)
            c0, c1 = max(min(ja, jb) - rr, 0), min(max(ja, jb) + rr, nj - 1)
            II, JJ = np.nonzero(cic[la, r0:r1 + 1, c0:c1 + 1])
            hit = False
            for i_, j_ in zip((II + r0).tolist(), (JJ + c0).tolist()):
                f_ = (la * ni + i_) * nj + j_
                for o in ci.get(f_, ()):
                    if netid.get(o) == nid:
                        continue
                    co = corr.get(o, {}).get(f_)
                    if co is None:
                        if not diag:
                            continue
                        xo, yo = gx0 + (j_ + 0.5) * gs, gy0 + (i_ + 0.5) * gs
                    else:
                        xo, yo, _ = self.point(o, la, i_, j_)
                    if o not in self.width:
                        continue        # stale index entry of a removed run-time sub-net
                    lim = w / 2 + width[o] / 2 + CLR - self._xc_pair(net, o)
                    r = ((xo - xa) * dx + (yo - ya) * dy) / L2
                    if r <= 0.0:
                        d = math.hypot(xo - xa, yo - ya)
                    elif r >= 1.0:
                        d = math.hypot(xo - xb, yo - yb)
                    else:
                        d = abs((ya - yo) * dx - (xa - xo) * dy) / math.sqrt(L2)
                    if d < lim - 1e-6:
                        hit = True; break
                if hit:
                    break
            if hit:
                out.append(tuple(b))
        return out

    def corr_seg_bad_ref(self, net, cells):
        """reference implementation of corr_seg_bad (the pre-2026-11-21 code; slow, for dual-run checks)."""
        cm = self.corr.get(net, {}); tf = self.term_flat.get(net, set())
        real = net.split(SUB)[0]; w = self.width[net]
        out = []
        for a, b in zip(cells, cells[1:]):
            if a[0] != b[0] or abs(a[1] - b[1]) > 1 or abs(a[2] - b[2]) > 1:
                continue
            fa, fb = self.flat(*a), self.flat(*b)
            if fa not in cm and fb not in cm and fa not in tf and fb not in tf:
                continue
            xa, ya, _ = self.point(net, *a); xb, yb, _ = self.point(net, *b)
            seg = shapely.LineString([(xa, ya), (xb, yb)]) if (xa, ya) != (xb, yb) else shapely.Point(xa, ya)
            tree, ps = self.pad_tree(a[0])
            hit = False
            for k in tree.query(seg, predicate="dwithin", distance=w / 2 + self.CLR_MAX):
                q = ps[k]
                if q["net"] != real and q["poly"].distance(seg) < w / 2 + max(self.CLR + self.xc(q["net"]), q.get("cfl") or 0.0) - 1e-6:
                    hit = True; break
            if not hit:
                # exact segment against the other nets' copper cells near it (their exported points: corridor
                # projection or lattice centre, with the lattice error margin for non-corridor cells)
                nid = self.netid[net]
                rr = int(math.ceil((w / 2 + self.CLR + CLR_M + max(self.WCLS) / 2) / self.step)) + 1
                ci = self.cell_index()
                for (l_, i_, j_) in (a, b):
                    for di in range(-rr, rr + 1):
                        for dj in range(-rr, rr + 1):
                            f_ = self.flat(a[0], i_ + di, j_ + dj) if 0 <= i_ + di < self.ni and 0 <= j_ + dj < self.nj else None
                            if f_ is None:
                                continue
                            for o in ci.get(f_, ()):
                                if self.netid.get(o) == nid:
                                    continue
                                xo, yo, co = self.point(o, a[0], i_ + di, j_ + dj)
                                if o not in self.width:
                                    continue        # stale index entry of a removed run-time sub-net
                                lim = w / 2 + self.width[o] / 2 + self.CLR + (0.0 if co else CLR_M)
                                if seg.distance(shapely.Point(xo, yo)) < lim - 1e-6:
                                    hit = True; break
                            if hit:
                                break
                        if hit:
                            break
                    if hit:
                        break
            if hit:
                out.append(tuple(b))
        return out

    def point(self, net, l, i, j):
        """exported position of a path cell: the projection onto the pad exit line for corridor cells."""
        c = self.corr.get(net, {}).get(self.flat(l, i, j))
        x, y = self.g.xy(i, j)
        if c is None:
            if getattr(self, "esc_xy", None):
                e = self.esc_xy.get((net.split(SUB)[0], i, j))
                if e is not None:
                    return e[0], e[1], True       # an exact escape via (pad_escape): tracks end on its centre
            return x, y, False
        x0, y0, x1, y1 = c
        dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
        return x0 + t * dx, y0 + t * dy, True

    def exact_ok(self, net, l, i, j):
        """exact clearance of one track cell of `net` against foreign track cells and vias near it, using corridor
        projections on both sides.  Only meaningful when at least one side is a corridor cell; a pure lattice
        pair is judged exactly like the grid model (with its 45-degree margin)."""
        nid = self.netid[net]; w = self.width[net]
        xa, ya, ca = self.point(net, l, i, j)
        rmax = w / 2 + self.CLR + CLR_M + max(self.WCLS) / 2
        k = int(math.ceil(rmax / self.step)) + 1
        idx = self.cell_index()
        # (the same tests as looping over every cell of the neighbourhood and every footprint's vias; the occupied
        # cells / via sites come from numpy scans of the count maps; the answer is a pure "any", so order is free)
        ni, nj = self.ni, self.nj
        r0, c0 = max(i - k, 0), max(j - k, 0)
        II, JJ = np.nonzero(self._cic.reshape(self.NL, ni, nj)[l, r0:min(i + k, ni - 1) + 1, c0:min(j + k, nj - 1) + 1])
        for ii, jj in zip((II + r0).tolist(), (JJ + c0).tolist()):
            for o in idx.get(self.flat(l, ii, jj), ()):
                if self.netid.get(o) == nid:
                    continue
                xb, yb, cb = self.point(o, l, ii, jj)
                if o not in self.width:
                    continue        # stale index entry of a removed run-time sub-net
                lim = w / 2 + self.width[o] / 2 + self.CLR + (0 if (ca or cb) else self.CLR_MT) - self._xc_pair(net, o)
                if math.hypot(xa - xb, ya - yb) < lim - 1e-6:
                    return False
        r0, c0 = max(i - k - 3, 0), max(j - k - 3, 0)
        II, JJ = np.nonzero(self._vic[r0:min(i + k + 3, ni - 1) + 1, c0:min(j + k + 3, nj - 1) + 1])
        foot = self.foot
        for vi, vj in zip((II + r0).tolist(), (JJ + c0).tolist()):
            for o in self._vi.get((vi, vj), ()):
                if self.netid.get(o) == nid or o not in foot:
                    continue
                xv, yv = self.g.xy(vi, vj)
                if math.hypot(xa - xv, ya - yv) < self.VIA_RC + w / 2 - 1e-6:
                    return False
        return True

    def cell_index(self):
        """flat track cell -> nets occupying it (maintained by add_foot / rip)."""
        return self._ci

    def _via_blocked(self, net, i, j):
        """a via at (i, j) needs its whole pad free of foreign pad keep-out / rule areas on every layer."""
        r = (self.VIA_D - self.DEFAULT_W) / 2
        k = int(math.ceil(r / self.step))
        a0, a1, c0, c1 = max(i - k, 0), min(i + k, self.ni - 1), max(j - k, 0), min(j + k, self.nj - 1)
        blk = self.blocked_map(net, a0, a1, c0, c1).any(axis=0)
        fp = self.kernel(r)[k - (i - a0):k + (a1 - i) + 1, k - (j - c0):k + (c1 - j) + 1] > 0
        return bool((blk & fp).any())

    def missing(self):
        out = []
        for net in self.nets:
            if net in self.spokestub or net in self.dropped:
                continue           # best effort: KiCad decides whether the pad still lacks spokes (next feedback)
            elif net in self.viaterm:
                if not self.vias.get(net):
                    out.append(net)
            elif len(self.term.get(net, [])) >= 2 and not self.paths.get(net):
                out.append(net)
        return out

    def conflicts(self):
        bad = set(); cells = 0
        for net in self.missing():
            bad.add(net); cells += 10
        for net in list(self.foot):
            if net in self.fixed:
                continue
            c = self.net_conflicts(net)
            if c:
                bad.add(net); cells += len(c)
        return bad, cells

    # ------------------------------------------------------------------ pad axis rules
    def _midrow(self):
        """pid -> outward axis heading for fine-pitch mid-row pins: an elongated pad with a same-footprint neighbour
        pad on both sides along its row (pitch <= 0.8 mm).  Such a pin must leave straight along its axis, away from
        the package, past its edge (STYLE.md); every other pad may leave its centre at any angle."""
        g = self.g; out = {}
        byref = {}
        for k, p in enumerate(g.pads):
            byref.setdefault(p["ref"], []).append(k)
        for ref, ks in byref.items():
            ps = [g.pads[k] for k in ks if g.pads[k]["kind"] != "npth"]
            if len(ps) < 3:
                continue
            cx = sum(p["X"] for p in ps) / len(ps); cy = sum(p["Y"] for p in ps) / len(ps)
            for k in ks:
                p = g.pads[k]
                if p["kind"] == "npth":
                    continue
                lx = p["W"] >= 1.2 * p["H"]; ly = p["H"] >= 1.2 * p["W"]
                if not (lx or ly):
                    continue
                side = [False, False]
                for q in ps:
                    if q is p:
                        continue
                    if lx and abs(q["X"] - p["X"]) < 0.05 and 0 < abs(q["Y"] - p["Y"]) <= 0.8:
                        side[q["Y"] > p["Y"]] = True
                    if ly and abs(q["Y"] - p["Y"]) < 0.05 and 0 < abs(q["X"] - p["X"]) <= 0.8:
                        side[q["X"] > p["X"]] = True
                if side[0] and side[1]:
                    if lx:
                        out[k] = 0 if p["X"] >= cx else 4          # east / west (heading index, MOVES order)
                    else:
                        out[k] = 2 if p["Y"] >= cy else 6          # south / north (+y is down)
        return out

    def axis_stub(self, net, pid, l):
        """[(l, i, j)] from the pad centre cell straight out along its outward axis to just past the pad edge, or
        None if any of those cells is blocked for the net (then the pad falls back to a centre start)."""
        from astar import MOVES
        hd = self.midrow.get(pid)
        if hd is None:
            return None
        p = self.g.pads[pid]
        di, dj = MOVES[hd]
        half = p["W"] / 2 if dj else p["H"] / 2
        K = int(math.ceil((half + self.width[net] / 2 + 0.02) / self.step))
        i, j = self.g.ij(p["X"], p["Y"])
        cells = [(l, i + di * k, j + dj * k) for k in range(K + 1)]
        if any(not (0 <= c[1] < self.ni and 0 <= c[2] < self.nj) for c in cells):
            return None
        blk = self.blocked_map(net, min(c[1] for c in cells), max(c[1] for c in cells),
                               min(c[2] for c in cells), max(c[2] for c in cells))
        i0 = min(c[1] for c in cells); j0 = min(c[2] for c in cells)
        if any(blk[l, c[1] - i0, c[2] - j0] for c in cells[1:]):
            return None
        return cells

    # ------------------------------------------------------------------ search
    def _search(self, net, sources, tgt_cells, pf, margin, box=None, hard=False):
        plan = getattr(self, "plan", None)
        if plan is not None and not plan.relax and plan.hard(net):
            res = self._search1(net, sources, tgt_cells, pf, margin, box, hard)
            # a hard plan never leaves a connection open: retry in the grown corridor, then with the corridor as a
            # soft preference
            for lv in (1, 2):
                if res is not None:
                    break
                plan.relax = lv
                try:
                    res = self._search1(net, sources, tgt_cells, pf, margin, box, hard)
                finally:
                    plan.relax = 0
            return res
        return self._search1(net, sources, tgt_cells, pf, margin, box, hard)

    def _search1(self, net, sources, tgt_cells, pf, margin, box=None, hard=False):
        if self.mode == "dir":
            res = self._search_dir(net, sources, tgt_cells, pf, margin, box, hard)
            if res is None and self.midrow and not getattr(self, "_noaxis", False):
                # the straight axis exit / entry of a mid-row pin may be impossible here: plain centre start / end
                self._noaxis = True
                try:
                    res = self._search_dir(net, sources, tgt_cells, pf, margin, box, hard)
                finally:
                    self._noaxis = False
            return res
        return self._search_plain(net, sources, tgt_cells, pf, margin, box, hard)

    def _window(self, net, sources, tgt_cells, pf, margin, box, hard):
        """window bounds and the maps every solver needs: cost, blocked, via sites and via cost."""
        ni, nj, NL = self.ni, self.nj, self.NL
        S = np.array(sources)
        m = int(margin / self.step)
        if box is not None:
            i0, i1, j0, j1 = max(box[0], 0), min(box[1], ni - 1), max(box[2], 0), min(box[3], nj - 1)
        else:
            ai = S[:, 1]; aj = S[:, 2]
            if tgt_cells is not None:
                ai = np.concatenate([ai, tgt_cells[1]]); aj = np.concatenate([aj, tgt_cells[2]])
            i0 = max(ai.min() - m, 0); i1 = min(ai.max() + m, ni - 1)
            j0 = max(aj.min() - m, 0); j1 = min(aj.max() + m, nj - 1)
        H, W = i1 - i0 + 1, j1 - j0 + 1
        determ.search(NL * H * W)                       # deterministic mode: the virtual clock's work count
        occ, vocc = self.net_occ(net, i0, i1, j0, j1)
        hist = self.hist[:, i0:i1 + 1, j0:j1 + 1]
        cost = (1.0 + hist) * (1.0 + pf * occ)
        if net in self.zone_pen:
            cost = cost + self.zone_pen[net][:, i0:i1 + 1, j0:j1 + 1]
        rpv = None
        if getattr(self, "RP", None) is not None:
            # I064b opt-in (setup "rp_neg", pnr/rpneg.py): return-path cell / via costs
            rpc, rpv = self.RP.cost(net, i0, i1, j0, j1)
            if rpc is not None:
                cost = cost + rpc
        if self.thermals:
            t = self.therm_map(self.width[net], False)[:, i0:i1 + 1, j0:j1 + 1]
            cost = cost + self.THERM_SOFT * ((t != -1) & (t != self.netid[net]))
        blocked = self.blocked_map(net, i0, i1, j0, j1)
        if hard:
            blocked |= occ > 0
        if self.LC is not None:
            cost = cost + self._lc_cells(blocked, occ)
        pblk = None
        if self.plan is not None:
            # the corridor block is applied after the via maps: it is not an obstacle for a via's footprint
            cost, pblk = self.plan.tracks(net, i0, i1, j0, j1, cost)
        for (l, i, j) in sources:
            if i0 <= i <= i1 and j0 <= j <= j1:
                blocked[l, i - i0, j - j0] = False
        if tgt_cells is not None:
            L, I, J = tgt_cells
            k = (I >= i0) & (I <= i1) & (J >= j0) & (J <= j1)
            blocked[L[k], I[k] - i0, J[k] - j0] = False
        vo = np.zeros((H, W), bool); vcost = np.zeros((H, W), np.float32)
        if NL > 1:
            vo = self.via_ok[i0:i1 + 1, j0:j1 + 1].copy()
            vf = self.plane_vf(net)
            if vf is not None:
                vo &= ~vf[i0:i1 + 1, j0:j1 + 1]
            vt = self.vtherm[i0:i1 + 1, j0:j1 + 1]
            vo &= (vt == -1) | (vt == self.netid[net])
            if self.vpad is not None:
                vp = self.vpad[i0:i1 + 1, j0:j1 + 1]
                vo &= ((vp == -1) | (vp == self.netid[net])) & (self.vown[i0:i1 + 1, j0:j1 + 1] != self.netid[net])
            vm = self.vmask[i0:i1 + 1, j0:j1 + 1]
            vo &= (vm == -1) | (vm == self.netid[net])
            r = int(math.ceil(self.OWN_VIA_MIN / self.step))
            for (vi, vj) in getattr(self, "_cur_vias", []):
                a0, a1 = max(vi - r - i0, 0), min(vi + r - i0, H - 1)
                c0, c1 = max(vj - r - j0, 0), min(vj + r - j0, W - 1)
                if a0 <= a1 and c0 <= c1:
                    yy, xx = np.mgrid[a0:a1 + 1, c0:c1 + 1]
                    close = ((yy + i0 - vi) ** 2 + (xx + j0 - vj) ** 2) * self.step ** 2 < self.OWN_VIA_MIN ** 2
                    close &= ~((yy + i0 == vi) & (xx + j0 == vj))
                    vo[a0:a1 + 1, c0:c1 + 1] &= ~close
            fpv = self.kernel((self.VIA_D - self.DEFAULT_W) / 2) > 0
            vblk = maximum_filter(blocked.any(axis=0).astype(np.uint8), footprint=fpv, mode="constant") > 0
            if hard:
                vo &= vocc <= 0
            vcost = self.VIA_COST * (1.0 + hist.max(axis=0)) * (1.0 + pf * vocc)
            if rpv is not None:
                vcost = vcost + rpv
            vo &= ~vblk
            vo &= ~blocked.any(axis=0)
            if self.pairs and net in self.pairs:
                import diffpair
                vo, vcost = diffpair.via_maps(self, net, vo, vcost, blocked)
            if self.plan is not None:
                vo, vcost = self.plan.vias(net, i0, i1, j0, j1, vo, vcost)
        if pblk is not None:
            src_ok = [(l, i, j) for (l, i, j) in sources if i0 <= i <= i1 and j0 <= j <= j1 and not blocked[l, i - i0, j - j0]]
            blocked = blocked | pblk
            for (l, i, j) in src_ok:
                blocked[l, i - i0, j - j0] = False
            if tgt_cells is not None:
                L, I, J = tgt_cells
                k = (I >= i0) & (I <= i1) & (J >= j0) & (J <= j1)
                blocked[L[k], I[k] - i0, J[k] - j0] = False
            if NL > 1:
                vo &= ~pblk.any(axis=0)
        return (i0, i1, j0, j1), cost, blocked, vo, vcost

    def _search_dir(self, net, sources, tgt_cells, pf, margin, box=None, hard=False):
        """direction-aware A* (astar.py).  Sources: pad centres (mid-row pins through their axis stub), free ends of
        the existing tree continue their heading, mid-run tree cells branch at >= 90 degrees to the run."""
        import astar
        (i0, i1, j0, j1), cost, blocked, vo, vcost = self._window(net, sources, tgt_cells, pf, margin, box, hard)
        H, W = i1 - i0 + 1, j1 - j0 + 1
        NL = self.NL
        MVL = astar.MOVES.tolist()
        sset = set(map(tuple, sources))
        pidcell = {}
        for (L, I, J, pid) in self.term.get(net, []):
            for l, i, j in zip(L.tolist(), I.tolist(), J.tolist()):
                pidcell[(l, i, j)] = pid
        padcells = set()
        for (L, I, J, pid) in self.full_term.get(net, []):
            padcells.update(zip(L.tolist(), I.tolist(), J.tolist()))
        src = []; stub_of = {}
        for c in sources:
            l, i, j = c
            if not (i0 <= i <= i1 and j0 <= j <= j1):
                continue
            if self._src_head and c in self._src_head:
                src.append((l, i - i0, j - j0, self._src_head[c], 255)); continue
            pid = pidcell.get(c)
            if pid is not None and pid in self.midrow and not getattr(self, "_noaxis", False):
                st = self.axis_stub(net, pid, l)
                if st is not None and all(i0 <= q[1] <= i1 and j0 <= q[2] <= j1 for q in st):
                    e = st[-1]
                    src.append((l, e[1] - i0, e[2] - j0, self.midrow[pid], 255)); stub_of[len(src) - 1] = st
                    continue
            if c in padcells or pid is not None:
                src.append((l, i - i0, j - j0, astar.FRESH, 255)); continue
            ab = 0; na = 0; a1 = 0
            for k in range(8):
                if (l, i - MVL[k][0], j - MVL[k][1]) in sset:
                    ab |= 1 << k; na += 1; a1 = k
            if na == 1:
                # free end of a run: continue its heading (k points from the neighbour to this cell)
                src.append((l, i - i0, j - j0, a1, 255))
            else:
                # mid-run: a branch leaves at >= 90 degrees to every arm (lookup table)
                mask = int(astar.BRANCH[ab])
                if mask:
                    src.append((l, i - i0, j - j0, astar.FRESH, mask))
        if not src:
            return None
        tmask = np.zeros((NL, 9, H, W), bool)
        tstub = {}
        if tgt_cells is None:
            sl = {l for (l, _, _) in sources}
            for l in range(NL):
                if l not in sl:
                    tmask[l] = True
        else:
            L, I, J = tgt_cells
            for l, i, j in zip(L.tolist(), I.tolist(), J.tolist()):
                if not (i0 <= i <= i1 and j0 <= j <= j1):
                    continue
                pid = pidcell.get((l, i, j))
                if pid is not None and pid in self.midrow and not getattr(self, "_noaxis", False):
                    st = self.axis_stub(net, pid, l)
                    if st is not None and all(i0 <= q[1] <= i1 and j0 <= q[2] <= j1 for q in st):
                        e = st[-1]
                        hin = (self.midrow[pid] + 4) % 8
                        tmask[l, hin, e[1] - i0, e[2] - j0] = True
                        tstub[(l, e[1], e[2])] = st
                        continue
                tmask[l, :, i - i0, j - j0] = True
        dpen = np.zeros((NL, 8), np.float32) if self.dpen is None else self.dpen
        dsc = None if self.dscale is None else self.dscale[i0:i1 + 1, j0:j1 + 1]
        if H * W >= REACH_MIN and not reach_possible(blocked, vo, src, tmask):
            return None                 # I134: A* would flood the whole window and fail (same result, no search)
        res = astar.search(cost, blocked, vo, vcost, dpen, src, tmask, self.BEND45, self.BEND90, dscale=dsc)
        if res is None:
            return None
        path, si, _ = res
        path = [(l, i + i0, j + j0) for (l, i, j) in path]
        if si in stub_of:
            path = stub_of[si][:-1] + path
        if path[-1] in tstub:
            path = path + list(reversed(tstub[path[-1]]))[1:]
        vias = [(a[1], a[2]) for a, bb in zip(path, path[1:]) if a[0] != bb[0]]
        return path, vias

    def _search_plain(self, net, sources, tgt_cells, pf, margin, box=None, hard=False):
        """multi-source Dijkstra over the window.  sources: [(l, i, j)].  tgt_cells: (L, I, J) arrays, or None for a
        plane-via stub (any cell on another layer = a via was placed).  hard: foreign copper is a wall."""
        ni, nj, NL = self.ni, self.nj, self.NL
        S = np.array(sources)
        m = int(margin / self.step)
        if box is not None:
            i0, i1, j0, j1 = max(box[0], 0), min(box[1], ni - 1), max(box[2], 0), min(box[3], nj - 1)
        else:
            ai = S[:, 1]; aj = S[:, 2]
            if tgt_cells is not None:
                ai = np.concatenate([ai, tgt_cells[1]]); aj = np.concatenate([aj, tgt_cells[2]])
            i0 = max(ai.min() - m, 0); i1 = min(ai.max() + m, ni - 1)
            j0 = max(aj.min() - m, 0); j1 = min(aj.max() + m, nj - 1)
        H, W = i1 - i0 + 1, j1 - j0 + 1
        determ.search(NL * H * W)                       # deterministic mode: the virtual clock's work count
        occ, vocc = self.net_occ(net, i0, i1, j0, j1)
        hist = self.hist[:, i0:i1 + 1, j0:j1 + 1]
        cost = (1.0 + hist) * (1.0 + pf * occ)
        if net in self.zone_pen:
            cost = cost + self.zone_pen[net][:, i0:i1 + 1, j0:j1 + 1]
        rpv = None
        if getattr(self, "RP", None) is not None:
            rpc, rpv = self.RP.cost(net, i0, i1, j0, j1)
            if rpc is not None:
                cost = cost + rpc
        if self.thermals:
            t = self.therm_map(self.width[net], False)[:, i0:i1 + 1, j0:j1 + 1]
            cost = cost + self.THERM_SOFT * ((t != -1) & (t != self.netid[net]))
        blocked = self.blocked_map(net, i0, i1, j0, j1)
        if hard:
            blocked |= occ > 0
        for (l, i, j) in sources:
            if i0 <= i <= i1 and j0 <= j <= j1:
                blocked[l, i - i0, j - j0] = False
        if tgt_cells is not None:
            L, I, J = tgt_cells
            k = (I >= i0) & (I <= i1) & (J >= j0) & (J <= j1)
            blocked[L[k], I[k] - i0, J[k] - j0] = False
        idx = np.arange(NL * H * W).reshape(NL, H, W)
        rows, cols, data = [], [], []

        def add(a, bb, length, extra):
            ok = ~(blocked[a] | blocked[bb])
            wgt = length * (cost[a] + cost[bb]) * 0.5 + extra
            rows.append(idx[a][ok]); cols.append(idx[bb][ok]); data.append(wgt[ok])
        A = slice(None)
        add((A, A, slice(0, W - 1)), (A, A, slice(1, W)), 1.0, 0.0)
        add((A, slice(0, H - 1), A), (A, slice(1, H), A), 1.0, 0.0)
        add((A, slice(0, H - 1), slice(0, W - 1)), (A, slice(1, H), slice(1, W)), 1.4142, 0.3)
        add((A, slice(0, H - 1), slice(1, W)), (A, slice(1, H), slice(0, W - 1)), 1.4142, 0.3)
        if NL > 1:
            vo = self.via_ok[i0:i1 + 1, j0:j1 + 1].copy()
            vf = self.plane_vf(net)
            if vf is not None:
                vo &= ~vf[i0:i1 + 1, j0:j1 + 1]
            vt = self.vtherm[i0:i1 + 1, j0:j1 + 1]
            vo &= (vt == -1) | (vt == self.netid[net])
            if self.vpad is not None:
                vp = self.vpad[i0:i1 + 1, j0:j1 + 1]
                vo &= ((vp == -1) | (vp == self.netid[net])) & (self.vown[i0:i1 + 1, j0:j1 + 1] != self.netid[net])
            r = int(math.ceil(self.OWN_VIA_MIN / self.step))
            for (vi, vj) in getattr(self, "_cur_vias", []):
                a0, a1 = max(vi - r - i0, 0), min(vi + r - i0, H - 1)
                c0, c1 = max(vj - r - j0, 0), min(vj + r - j0, W - 1)
                if a0 <= a1 and c0 <= c1:
                    yy, xx = np.mgrid[a0:a1 + 1, c0:c1 + 1]
                    close = ((yy + i0 - vi) ** 2 + (xx + j0 - vj) ** 2) * self.step ** 2 < self.OWN_VIA_MIN ** 2
                    close &= ~((yy + i0 == vi) & (xx + j0 == vj))
                    vo[a0:a1 + 1, c0:c1 + 1] &= ~close
            fpv = self.kernel((self.VIA_D - self.DEFAULT_W) / 2) > 0
            vblk = maximum_filter(blocked.any(axis=0).astype(np.uint8), footprint=fpv, mode="constant") > 0
            if hard:
                vo &= vocc <= 0
            # PathFinder history applies to via sites too (a via conflict raises hist on all layers at the cell)
            vcost = self.VIA_COST * (1.0 + hist.max(axis=0)) * (1.0 + pf * vocc)
            if rpv is not None:
                vcost = vcost + rpv
            vo &= ~vblk
            for la in range(NL):
                for lb in range(la + 1, NL):
                    ok = vo & ~blocked[la] & ~blocked[lb]
                    rows.append(idx[la][ok]); cols.append(idx[lb][ok]); data.append(vcost[ok])
        r_ = np.concatenate(rows); cc = np.concatenate(cols); d = np.concatenate(data)
        Nn = NL * H * W
        G = sparse.csr_matrix((d, (r_, cc)), shape=(Nn, Nn))
        srcs = np.unique([idx[l, i - i0, j - j0] for (l, i, j) in sources if i0 <= i <= i1 and j0 <= j <= j1])
        if len(srcs) == 0:
            return None
        dist, pred, _ = dijkstra(G, directed=False, indices=srcs, min_only=True, return_predecessors=True)
        if tgt_cells is None:
            sl = {l for (l, _, _) in sources}
            tgt = np.concatenate([idx[l].ravel() for l in range(NL) if l not in sl]) if len(sl) < NL else np.zeros(0, int)
        else:
            L, I, J = tgt_cells
            k = (I >= i0) & (I <= i1) & (J >= j0) & (J <= j1)
            tgt = idx[L[k], I[k] - i0, J[k] - j0]
        if len(tgt) == 0:
            return None
        k = int(np.argmin(dist[tgt]))
        best = int(tgt[k])
        if not np.isfinite(dist[best]):
            return None
        path = []
        cur = best
        while cur >= 0:
            l, ii, jj = np.unravel_index(cur, (NL, H, W))
            path.append((int(l), int(ii + i0), int(jj + j0)))
            cur = int(pred[cur])
        path.reverse()
        vias = [(a[1], a[2]) for a, bb in zip(path, path[1:]) if a[0] != bb[0]]
        return path, vias

    def spoke_target(self, net):
        """(L, I, J) cells on the stub's layer at the required reach from the pad (just past the relief ring)."""
        pid, l, reach = self.spokestub[net]
        p = self.g.pads[pid]
        i0, j0, outer = self.g.sub(p["poly"], reach + 1.5 * self.step)
        X = self.g.X[i0:i0 + outer.shape[0], j0:j0 + outer.shape[1]]; Y = self.g.Y[i0:i0 + outer.shape[0], j0:j0 + outer.shape[1]]
        d = shapely.distance(p["poly"], shapely.points(X.ravel(), Y.ravel())).reshape(X.shape)
        ring = outer & (d >= reach)
        # a spoke must leave in its own direction: KiCad counts separate connections through the relief ring, so
        # ring cells near the pad's other own-net copper (stubs, tracks, sibling spokes) are not targets
        nid = self.netid[net]
        sep = 0.25 + self.width[net]
        for o, (rec, vv) in self.foot.items():
            if o == net or self.netid.get(o) != nid:
                continue
            for _, arr in rec:
                ll = arr // (self.ni * self.nj); ci = (arr // self.nj) % self.ni; cj = arr % self.nj
                k = (ll == l) & (np.abs(ci - (i0 + outer.shape[0] // 2)) < outer.shape[0]) & (np.abs(cj - (j0 + outer.shape[1] // 2)) < outer.shape[1])
                for a, b in zip(ci[k].tolist(), cj[k].tolist()):
                    ring &= (X - self.g.xs[b]) ** 2 + (Y - self.g.ys[a]) ** 2 >= sep * sep
        # KiCad counts a track as a spoke only where it reaches zone fill: the end cell needs room for fill (zone
        # minimum width + clearance) - test it as a fat track against foreign pads, keep-outs and copper
        if ring.any():
            w0 = self.width[net]
            self.width[net] = max(w0, 0.6)
            try:
                a0, a1 = i0, i0 + ring.shape[0] - 1; b0, b1 = j0, j0 + ring.shape[1] - 1
                blk = self.blocked_map(net, a0, a1, b0, b1)[l]
                occ, _ = self.occ_maps(a0, a1, b0, b1, self.width[net])
                fill_ok = ~blk & (occ[l] <= 0)
            finally:
                self.width[net] = w0
            if (ring & fill_ok).any():
                ring &= fill_ok
        ii, jj = np.nonzero(ring)
        return (np.full(len(ii), l), ii + i0, jj + j0)

    def route_net(self, net, pf, margin=2.5, hard=False):
        if net in getattr(self, "fixed", {}):
            return True                     # fixed copper (exposed-pad / in-ring / via-in-pad vias) is never rerouted
        if self.pairs and net in self.pairs:
            import diffpair
            return diffpair.route(self, net, pf, margin, hard)
        w = self.width[net]
        terms = self.term[net]
        self._cur_vias = []
        if net in self.spokestub:
            L, I, J, _ = terms[0]
            src = list(zip(L.tolist(), I.tolist(), J.tolist()))
            res = self._search(net, src, self.spoke_target(net), pf, 2.0, hard=hard)
            if res is None or res[1]:              # no path, or it needed a via: not a spoke on this layer
                self.paths[net] = []; self.vias[net] = []
                return False
            self.paths[net], self.vias[net] = res[0], []
            self.add_foot(net, self.footprint_cells(res[0], w, [], net))
            return True
        if net in self.pgn:
            # pour-group connection net: from any cell of the stranded group (term 0) to any cell of the main group
            # (term 1), on any routing layer, through vias where needed (pnr/pgn.py)
            (L, I, J, _), (tL, tI, tJ, _) = terms[0], terms[1]
            src = list(zip(L.tolist(), I.tolist(), J.tolist()))
            res = None
            for mg in (margin, margin * 3, 30.0):
                res = self._search(net, src, (tL, tI, tJ), pf, mg, hard=hard)
                if res is not None:
                    break
            if res is None:
                self.paths[net] = []; self.vias[net] = []
                return False
            self.paths[net], self.vias[net] = res
            self.add_foot(net, self.footprint_cells(res[0], w, res[1], net))
            return True
        if net in self.stitch:
            L, I, J, _ = terms[0]
            src = list(zip(L.tolist(), I.tolist(), J.tolist()))
            res = self._search(net, src, None, pf, 1.0, hard=hard)
            if res is None:
                self.paths[net] = []; self.vias[net] = []
                return False
            self.paths[net], self.vias[net] = res
            self.add_foot(net, self.footprint_cells(res[0], self.width[net], res[1], net))
            return True
        if net in self.viaterm:
            res = None
            for T in (terms[0], self.full_term[net][0]):
                L, I, J, _ = T
                src = list(zip(L.tolist(), I.tolist(), J.tolist()))
                far = getattr(self, "stub_reach", {}).get(net)
                for mg in (1.5, 3.0, 6.0) if far is None else (1.5, 3.0, 6.0, far):
                    res = self._search(net, src, None, pf, mg, hard=hard)
                    if res is not None:
                        break
                if res is not None:
                    break
            if res is None:
                self.paths[net] = []; self.vias[net] = []
                return False
            path, v = res
            self.paths[net] = path; self.vias[net] = v
            self.add_foot(net, self.footprint_cells(path, w, v, net))
            return True
        if len(terms) < 2:
            self.paths[net] = []; self.vias[net] = []
            return True
        L, I, J, _ = terms[0]
        allcells = list(zip(L.tolist(), I.tolist(), J.tolist()))
        remaining = list(range(1, len(terms)))
        cells, vias = [], []
        ok = True
        while remaining:
            A = np.array([[c[1], c[2]] for c in allcells])

            def dmin(t):
                return np.min(np.abs(A[:, 0, None] - terms[t][1][None]) + np.abs(A[:, 1, None] - terms[t][2][None]))
            remaining.sort(key=dmin)
            t = remaining.pop(0)
            tL, tI, tJ, _ = terms[t]
            res = None
            for mg in (margin, margin * 3, 30.0):
                res = self._search(net, allcells, (tL, tI, tJ), pf, mg, hard=hard)
                if res is not None:
                    break
            if res is None:
                ok = False
                continue
            path, v = res
            cells += path; vias += v
            self._cur_vias = list(vias)
            allcells += path + list(zip(tL.tolist(), tI.tolist(), tJ.tolist()))
        self.paths[net] = cells
        self.vias[net] = vias
        self.add_foot(net, self.footprint_cells(cells, w, vias, net))
        return ok

    # ------------------------------------------------------------------ negotiation
    def order(self):
        g = self.g

        def key(nn):
            if nn in self.viaterm:
                return (1, 0, 0)
            pts = [(g.pads[i]["X"], g.pads[i]["Y"]) for i in self.nets[nn]]
            span = mst_len(pts)
            # a process-independent hash: hash() of a str is randomised per process (PYTHONHASHSEED), which made the
            # net order of a seed differ run to run
            jit = random.Random(determ.strhash(nn, self.seed)).uniform(0, 1) if self.seed else 0
            return (0, -self.width[nn], -span * (1 + 0.6 * jit))
        return sorted((n for n in self.nets if n not in self.fixed), key=key)

    def run(self, iters=30, pf0=0.5, pf_mult=1.4, hist_inc=0.5, time_limit=None, full_iters=0, todo=None, stop=None):
        """PathFinder negotiation.  full_iters: the first iterations rip up and reroute EVERY net (classic
        PathFinder: congestion cost reaches all nets sharing an area), later ones only the conflicting nets.
        todo: the nets routed in the first iteration (None = every net; pnr/pgn.py passes its new nets plus the
        conflicting ones, so an already routed board is renegotiated locally instead of from scratch).
        E4 opt-in schedule (su["schedule"], None = the established one): hist_decay (history *= decay each
        iteration before the new conflicts are added), full_ripup_every k (every k-th iteration is followed by a
        rip-up of EVERY net), stall_stop n (stop when the conflict cell count has not improved for n iterations),
        keep_best (default on: end on the best iteration's routing, not the last one).
        stop(it, n_fails, cells) -> bool (I134, pnr/bigboard.py): called after each iteration that left work; True
        ends the run there."""
        sch = self.sched or {}
        decay = float(sch.get("hist_decay", 1.0))
        full_k = int(sch.get("full_ripup_every", 0) or 0)
        stall_stop = int(sch.get("stall_stop", 0) or 0)
        keep_best = bool(sch) and sch.get("keep_best", True)
        sbest = None; sbest_it = 0; snap = None
        order = self.order()
        pf = pf0
        todo = list(order) if todo is None else [nn for nn in order if nn in set(todo)]
        t0 = determ.now()
        best = None
        stall = 0
        for it in range(iters):
            t = time.time()
            fails = set()
            hot = np.zeros((self.NL, self.ni, self.nj), bool)
            for net in todo:
                self.rip(net)
                if not self.route_net(net, pf):
                    fails.add(net)
            bad = set(); cells = 0
            for net in list(self.foot):
                if net in self.fixed:
                    continue
                c = self.net_conflicts(net)
                if c:
                    bad.add(net); cells += len(c)
                    for l, i, j in c:
                        if l >= 0:
                            hot[l, i, j] = True
                        else:
                            hot[:, i, j] = True
            if decay != 1.0:
                self.hist *= decay
            self.hist += hist_inc * hot
            self.log("iter %2d pf %6.2f: routed %3d, conflicting nets %3d, cells %5d, fails %d (%.0fs)"
                     % (it, pf, len(todo), len(bad), cells, len(fails), time.time() - t))
            if not bad and not fails:
                return True
            if stop is not None and stop(it, len(fails), cells):
                break
            if sch:
                key = (len(fails), cells)
                if sbest is None or key < sbest:
                    sbest, sbest_it = key, it
                    if keep_best:
                        snap = self.state()
                if stall_stop and it - sbest_it >= stall_stop:
                    self.log("   stall stop: no improvement since iter %d" % sbest_it)
                    break
            # stalled: also rip the nets whose copper is near the conflicts (ripple), so the blockers move too
            stall = stall + 1 if (best is not None and cells >= best) else 0
            best = cells if best is None else min(best, cells)
            todo = set(bad) | fails
            if stall >= 3:
                r = int(math.ceil(2.0 / self.step))
                hi, hj = np.nonzero(hot.any(axis=0))
                for o, (rec, vv) in self.foot.items():
                    pts = [(i, j) for _, i, j in self.paths.get(o, [])[::3]] + list(vv)
                    if any(abs(i - a) <= r and abs(j - b) <= r for a, b in zip(hi[:50], hj[:50]) for i, j in pts):
                        todo.add(o)
                stall = 0
            rr = random.Random(self.seed * 1000 + it)
            if it + 1 < full_iters or (full_k and (it + 1) % full_k == 0):
                todo = set(order)
            todo = [nn for nn in order if nn in todo]
            if stall == 0 and it > 3:
                rr.shuffle(todo)
            if fails and it in (0, 5, 15):
                self.log("   failing: %s" % sorted(fails)[:8])
            pf = min(pf * pf_mult, PF_MAX)
            if time_limit and determ.now() - t0 > time_limit:
                break
        if snap is not None and (len(fails), cells) > sbest:
            self.load_state(snap)
            self.log("   keep_best: restored iter %d (%d fails, %d cells)" % (sbest_it, sbest[0], sbest[1]))
        return False

    def stats(self):
        nv = sum(len(set(v)) for v in self.vias.values())
        L = 0.0
        for net, cells in self.paths.items():
            for a, bb in zip(cells, cells[1:]):
                if a[0] == bb[0] and abs(a[1] - bb[1]) <= 1 and abs(a[2] - bb[2]) <= 1:
                    L += self.step * math.hypot(a[1] - bb[1], a[2] - bb[2])
        return dict(vias=nv, length_mm=round(L, 1))

    def state(self):
        """a snapshot (copies: later routing must not change it)."""
        return dict(paths={n: list(p) for n, p in self.paths.items()}, vias={n: list(v) for n, v in self.vias.items()},
                    width=dict(self.width), viaterm=sorted(self.viaterm))

    def load_state(self, st):
        for n in list(self.foot):
            self.rip(n)          # fixed copper (via-in-pad) stays
        for n, p in st["paths"].items():
            if n not in self.nets:
                continue
            v = st["vias"].get(n, [])
            self.paths[n] = [tuple(c) for c in p]; self.vias[n] = [tuple(x) for x in v]
            if p or v:
                self.add_foot(n, self.footprint_cells(self.paths[n], self.width[n], self.vias[n], n))
