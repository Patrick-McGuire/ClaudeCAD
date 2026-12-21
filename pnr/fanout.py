"""fanout.py - package-side river fan-out to an escape ring (R5-5), opt-in setup "fanout": true.

For each fine-pitch package (median pad pitch <= fo_pitch (0.65 mm), >= fo_min_pins (8) signal pins) every side row
of pins gets an order-preserving planar fan-out ("river routing") from the pads to an escape ring fo_ring mm beyond
the pad toes, on the package's own layer, before negotiation:
  * slots: the pins keep their order along the side; their ring positions are the least-squares spread of the pin
    positions (isotonic regression) that gives every adjacent pair the lattice track pitch of its two widths (the
    ring rows run on lattice cells, so a 0.4 / 0.5 mm pin pitch has to open to 0.5 / 0.51 mm), clamped to the side's
    corner wedge
  * geometry: each pin is routed by the router's own direction-aware A* with HARD blocking (only fixed copper and
    the fan-outs already placed are present at init), from its pad (axis exit corridor) to its ring cell arriving
    heading outward, outermost pins first, so the staggered straight / 45 / straight ribbon of a human fan-out
    comes out of the bend costs.  Legality is the router's own (lattice kernels + exact corridor projections).
  * which pins keep a fan-out: signal pins whose nearest other terminal lies beyond the ring (a pin wired to a part
    inside the ring, a plane / pour pin, a stub pin is only a phantom: it takes a slot while the ribbon is built so
    its lane stays open, then its copper is dropped and it routes freely)
  * ring distance: per package the smallest of fo_rings (mm) with the fewest pins failing
Negotiation (Router.route_net hook): a fanned pin's terminal is its ring end (leaving / arriving along the ring
heading); the fan-out cells are prepended to the net's path, so they are re-laid identically every time the net is
routed (soft fixed copper: other nets may still overlap them at the congestion cost).  A fan-out is released for good
(the pin routes from its pad again) when the net cannot be connected from the ring end, or after fo_release routings
of the net that found foreign copper on the fan-out (0 = never).
Inversions: the pin order vs the destination order (angle of the nearest other terminal around the package centre)
is reported per side (an inversion is a crossing that negotiation must solve outside the ring).  With
"fo_vias": true the pins outside a longest order-consistent subsequence end their fan-out with a via on the ring
(staggered rows), so they cross the others on the other layer.
"""
import math
import numpy as np
import shapely

from router import SUB, CLR_M
from astar import MOVES


def _cfg(R):
    su = R.su
    return dict(pitch=float(su.get("fo_pitch", 0.65)), min_pins=int(su.get("fo_min_pins", 8)),
                rings=[float(x) for x in su.get("fo_rings", [1.0, 1.25, 1.5, 1.75, 2.0, 2.5])],
                release=int(su.get("fo_release", 10)), vias=bool(su.get("fo_vias", False)),
                band=float(su.get("fo_band", 1.5)), min_ring=float(su.get("fo_min_ring", 0.5)),
                refs=su.get("fo_refs"), debug=bool(su.get("fo_debug")),
                long=bool(su.get("fo_long", True)))


def packages(R, cfg):
    """[(ref, pitch, [pid])] fine-pitch packages (smd pads with copper; signal pins counted as pads on routed signal
    nets)."""
    g = R.g
    byref = {}
    for k, p in enumerate(g.pads):
        if p["kind"] == "smd" and p["layers"]:
            byref.setdefault(p["ref"], []).append(k)
    sig_nets = {n for n in R.nets if n not in R.viaterm and SUB not in n}
    out = []
    for ref in sorted(byref):
        ks = byref[ref]
        if len(ks) < cfg["min_pins"] or (cfg["refs"] and ref not in cfg["refs"]):
            continue
        P = np.array([(g.pads[k]["X"], g.pads[k]["Y"]) for k in ks])
        D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)) + np.eye(len(ks)) * 99
        pitch = float(np.median(D.min(1)))
        nsig = sum(1 for k in ks if g.pads[k]["net"] in sig_nets)
        if pitch <= cfg["pitch"] + 1e-6 and nsig >= cfg["min_pins"]:
            out.append((ref, pitch, ks))
    return out


def sides(R, ks):
    """{heading: [pid sorted along the side]} for the elongated pins of a package (heading = outward MOVES index:
    0 east, 2 south, 4 west, 6 north), and the toe box (x0, y0, x1, y1) of those pins."""
    g = R.g
    pins = [k for k in ks if (g.pads[k]["W"] >= 1.2 * g.pads[k]["H"] or g.pads[k]["H"] >= 1.2 * g.pads[k]["W"])
            and max(g.pads[k]["W"], g.pads[k]["H"]) < 2.5]
    if len(pins) < 4:
        return {}, None
    cx = sum(g.pads[k]["X"] for k in pins) / len(pins); cy = sum(g.pads[k]["Y"] for k in pins) / len(pins)
    out = {}
    for k in pins:
        p = g.pads[k]
        if p["W"] >= 1.2 * p["H"]:
            h = 0 if p["X"] >= cx else 4
        else:
            h = 2 if p["Y"] >= cy else 6
        out.setdefault(h, []).append(k)
    for h in out:
        out[h].sort(key=lambda k: (g.pads[k]["Y"] if h in (0, 4) else g.pads[k]["X"]))
    box = (min(g.pads[k]["X"] - g.pads[k]["W"] / 2 for k in pins), min(g.pads[k]["Y"] - g.pads[k]["H"] / 2 for k in pins),
           max(g.pads[k]["X"] + g.pads[k]["W"] / 2 for k in pins), max(g.pads[k]["Y"] + g.pads[k]["H"] / 2 for k in pins))
    return out, box


def _isotonic(z):
    """non-decreasing least-squares fit (pool adjacent violators)."""
    blocks = []
    for v in z:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a, b = blocks.pop(), blocks.pop()
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]])
    out = []
    for v, n in blocks:
        out += [v] * n
    return out


def slots(a, gaps, lo, hi):
    """integer ring positions for natural positions a (floats, sorted), adjacent minimum gaps (ints), within [lo, hi]
    (ints); None if they do not fit."""
    n = len(a)
    G = [0]
    for gg in gaps:
        G.append(G[-1] + gg)
    if G[-1] > hi - lo:
        return None
    z = _isotonic([a[k] - G[k] for k in range(n)])
    U = [int(round(z[k] + G[k])) for k in range(n)]
    for k in range(1, n):
        U[k] = max(U[k], U[k - 1] + gaps[k - 1])
    sh = max(0, U[-1] - hi)
    U = [u - sh for u in U]
    sh = max(0, lo - U[0])
    U = [u + sh for u in U]
    for k in range(1, n):
        U[k] = max(U[k], U[k - 1] + gaps[k - 1])
    if U[-1] > hi:
        return None
    return U


def _member(R, pid):
    """(name, width, kind) of the copper that leaves pad pid: ("sig", net) a routed signal net, ("stub", sub-net) a
    plane / pour stub, ("phantom", None) a pad with no routed copper (pour thermal, no net)."""
    p = R.g.pads[pid]
    net = p["net"]
    if net in R.nets and net not in R.viaterm and pid in R.nets[net]:
        return net, R.width[net], "sig"
    for k in R.viaterm:
        if R.nets.get(k) == [pid] and k not in R.stitch and k not in R.spokestub:
            return k, R.width[k], "stub"
    return None, min(R.WCLS), "phantom"


def _pad_term(R, pid):
    g = R.g; p = g.pads[pid]
    i0, j0, m = g.sub(p["poly"], -min(0.03, 0.25 * min(p["W"], p["H"])))
    ii, jj = np.nonzero(m) if m.size else (np.zeros(0, int), np.zeros(0, int))
    ii = ii + i0; jj = jj + j0
    if len(ii) == 0:
        i, j = g.ij(p["X"], p["Y"]); ii, jj = np.array([i]), np.array([j])
    ls = sorted(R.pad_route_layers.get(pid, p["layers"]))
    L = np.repeat(ls, len(ii)); I = np.tile(ii, len(ls)); J = np.tile(jj, len(ls))
    k = int(np.argmin((g.xs[jj] - p["X"]) ** 2 + (g.ys[ii] - p["Y"]) ** 2))
    return (L, I, J, pid), (np.array(ls), np.repeat(ii[k], len(ls)), np.repeat(jj[k], len(ls)), pid)


def _dest_angle(R, pid, cx, cy):
    """angle (around the package centre) of the nearest other terminal of the pin's net."""
    g = R.g; p = g.pads[pid]
    others = [q for q in g.nets.get(p["net"], []) if q != pid and g.pads[q]["ref"] != p["ref"]]
    if not others:
        return None, 0.0
    q = min(others, key=lambda q: math.hypot(g.pads[q]["X"] - p["X"], g.pads[q]["Y"] - p["Y"]))
    d = math.hypot(g.pads[q]["X"] - p["X"], g.pads[q]["Y"] - p["Y"])
    return math.atan2(g.pads[q]["Y"] - cy, g.pads[q]["X"] - cx), d


def _boxdist(R, pid_other, box):
    p = R.g.pads[pid_other]
    return max(box[0] - p["X"], p["X"] - box[2], box[1] - p["Y"], p["Y"] - box[3], 0.0)


class _Tmp:
    """temporary router entries for a fan-out under construction (removed by drop())."""
    def __init__(self, R):
        self.R = R; self.names = []

    def add(self, base, pid, w, h=None, length=0.0):
        R = self.R
        name = SUB.join([base, "fo.%d" % pid])
        F, T = _pad_term(R, pid)
        R.width[name] = w
        R.netid[name] = R.netid.get(base, -7)
        R.term[name] = [T]; R.full_term[name] = [F]
        R.term_flat[name] = set(int(v) for v in (F[0] * R.ni * R.nj + F[1] * R.nj + F[2]))
        ctx = getattr(R, "_corr_ctx", None)
        R.corr[name] = R._net_corridors(name, *ctx, ts=[F]) if ctx else {}
        if h is not None and ctx:
            for k, v in long_corridor(R, name, pid, h, length).items():
                R.corr[name].setdefault(k, v)
        self.names.append(name)
        return name

    def drop(self):
        R = self.R
        for n in self.names:
            R.rip(n)
            for d in (R.width, R.netid, R.term, R.full_term, R.term_flat, R.corr, R.paths, R.vias):
                d.pop(n, None)
            R._corr_arr.pop(n, None)
        self.names = []


def long_corridor(R, net, pid, h, length):
    """{flat cell: line} of the pin's exit corridor extended along its outward axis (heading h) to `length` mm from
    the pad centre, or as far as it is legal (the same exact test as the router's exit corridors).  A fan-out's
    straight runs then sit on the exact pin axis, so adjacent runs keep the true pin pitch (exact clearance, no
    lattice margin) instead of the lattice pitch: the staggered ribbon of a human fan-out."""
    from shapely.geometry import LineString
    g = R.g; s = R.step
    p = g.pads[pid]
    byl, holes, bnd = R._corr_ctx
    di, dj = MOVES[h]
    dx, dy = dj, di
    half = p["W"] / 2 if dx else p["H"] / 2
    ls = set(R.pad_route_layers.get(pid, p["layers"]))
    real = net.split(SUB)[0]
    ln = length
    line = None
    while ln >= half + 0.02:
        x1, y1 = p["X"] + dx * ln, p["Y"] + dy * ln
        cand = LineString([(p["X"], p["Y"]), (x1, y1)])
        if R._exit_ok(cand, R.width[net], real, ls, byl, holes, bnd, ref_=p["ref"]):
            line = cand; break
        ln -= s / 2
    if line is None:
        return {}
    i0, j0, m = g.sub(line, 0.75 * s)
    ii, jj = np.nonzero(m)
    out = {}
    for l in sorted(ls):
        for i, j in zip((ii + i0).tolist(), (jj + j0).tolist()):
            out[R.flat(l, i, j)] = (p["X"], p["Y"], x1, y1)
    return out


def _ring_cell(R, h, toe, u, D):
    """lattice cell of the ring position u (lattice index along the side) at D mm beyond the toe line."""
    g = R.g
    if h == 6:
        return g.ij(g.xs[0], toe - D)[0], u
    if h == 2:
        return g.ij(g.xs[0], toe + D)[0], u
    if h == 0:
        return u, g.ij(toe + D, g.ys[0])[1]
    return u, g.ij(toe - D, g.ys[0])[1]


def _build_package(R, ref, pitch, ks, D, cfg, tmp, log):
    """one attempt at ring distance D: {pid: piece} for every member routed, and the failures."""
    g = R.g; s = R.step
    sd, box = sides(R, ks)
    if not sd:
        return {}, [], {}
    cx = (box[0] + box[2]) / 2; cy = (box[1] + box[3]) / 2
    plan = []          # (rank, h, pid, ring cell, name, w, kind)
    info = {}
    for h, pids in sorted(sd.items()):
        mem = []
        for pid in pids:
            name, w, kind = _member(R, pid)
            net_ = g.pads[pid]["net"]
            if kind == "phantom" and (not net_ or (len(g.nets.get(net_, [])) < 2 and net_ not in R.pour
                                                   and net_ not in R.planes)):
                continue                                   # a no-connect / single-pad pin: no lane needed
            mem.append((pid, name, w, kind))
        if not mem:
            continue
        along = (lambda p: (p["Y"] - g.y0) / s - 0.5) if h in (0, 4) else (lambda p: (p["X"] - g.x0) / s - 0.5)
        a = [along(g.pads[pid]) for pid, _, _, _ in mem]
        gaps = [int(math.ceil((mem[k][2] / 2 + mem[k + 1][2] / 2 + R.CLR + CLR_M) / s - 1e-9)) for k in range(len(mem) - 1)]
        # slots stay within the toe box's extent along the side (less half a pitch), so each side keeps to its own
        # quadrant and the corner squares stay free (adjacent sides' ribbons cannot meet there)
        mg = (max(m_[2] for m_ in mem) + R.CLR) / 2 + CLR_M
        if h in (0, 4):
            lo_mm, hi_mm = box[1] + mg, box[3] - mg
            lo, hi = int(math.ceil((lo_mm - g.y0) / s - 0.5)), int(math.floor((hi_mm - g.y0) / s - 0.5))
            toe = box[2] if h == 0 else box[0]
        else:
            lo_mm, hi_mm = box[0] + mg, box[2] - mg
            lo, hi = int(math.ceil((lo_mm - g.x0) / s - 0.5)), int(math.floor((hi_mm - g.x0) / s - 0.5))
            toe = box[3] if h == 2 else box[1]
        U = slots(a, gaps, lo, hi)
        if U is None:
            return None, None, None
        c = (len(mem) - 1) / 2
        for k, (pid, name, w, kind) in enumerate(mem):
            ri, rj = _ring_cell(R, h, toe, U[k], D)
            plan.append((-abs(k - c), h, pid, ri, rj, name, w, kind))
        # destination order: the angle of each signal pin's nearest other terminal around the package centre,
        # unwrapped around the side's outward direction, listed clockwise along the side (+y down: the east side
        # runs +y, south -x, west -y, north +x).  An inversion = a crossing negotiation must make outside the ring.
        base = {0: 0.0, 2: math.pi / 2, 4: math.pi, 6: -math.pi / 2}[h]
        seq = []
        for pid, name, w, kind in (mem[::-1] if h in (2, 4) else mem):
            if kind == "sig":
                an, _ = _dest_angle(R, pid, cx, cy)
                if an is not None:
                    seq.append((pid, ((an - base + math.pi) % (2 * math.pi)) - math.pi))
        t = [x for _, x in seq]
        inv = sum(1 for x in range(len(t)) for y in range(x + 1, len(t)) if t[x] > t[y])
        info[h] = dict(n=len(mem), inversions=inv, dest=seq)
    plan.sort(key=lambda r: (r[0], r[1], r[2]))
    pieces = {}; fails = []
    for rank, h, pid, ri, rj, name, w, kind in plan:
        l = sorted(R.pad_route_layers.get(pid, g.pads[pid]["layers"]))
        if not l:
            continue
        l = l[0]
        p_ = g.pads[pid]
        reach = (p_["W"] / 2 if h in (0, 4) else p_["H"] / 2) + D + cfg["band"]
        tn = tmp.add(name.split(SUB)[0] if name else (g.pads[pid]["net"] or "nonet"), pid, w,
                     h if cfg["long"] else None, reach)
        # the ring is a band: the slot's column from D to D + fo_band mm out (the first free cell is the ring end, so
        # a part sitting on the ring line pushes the end outwards instead of failing the pin)
        # (second try: the band short of the ring, from fo_min_ring mm out, for a part sitting on / behind the ring)
        di, dj = MOVES[h]
        T = R.term[tn][0]
        src = [(int(x), int(y), int(z)) for x, y, z in zip(T[0].tolist(), T[1].tolist(), T[2].tolist()) if x == l]
        path = _explicit(R, tn, l, h, src[0], ri, rj, w, cfg)
        if path is not None:
            pieces[pid] = dict(path=path, end=path[-1], head=h, name=name, kind=kind, side=h, tmp=tn, w=w,
                               corr=dict(R.corr[tn]))
            continue
        res = None; why = "ring blocked"
        nin = int(round((D - cfg["min_ring"]) / s))
        for t0, t1 in ((0, int(math.ceil(cfg["band"] / s))), (-nin, -1)):
            band = []
            for t in range(t0, t1 + 1):
                ci, cj = ri + di * t, rj + dj * t
                if 0 <= ci < R.ni and 0 <= cj < R.nj and not R.blocked_map(tn, ci, ci, cj, cj)[l, 0, 0]:
                    band.append((l, ci, cj))
            if not band:
                continue
            I0 = min([c[1] for c in band] + [src[0][1]]); I1 = max([c[1] for c in band] + [src[0][1]])
            J0 = min([c[2] for c in band] + [src[0][2]]); J1 = max([c[2] for c in band] + [src[0][2]])
            m = int(math.ceil(1.0 / s))
            R._fo_tgt = {c: h for c in band}
            R._cur_vias = []
            try:
                res = R._search(tn, src, tuple(np.array([c[k] for c in band]) for k in range(3)), 1.0, 0.0,
                                box=(I0 - m, I1 + m, J0 - m, J1 + m), hard=True)
            finally:
                R._fo_tgt = None
            if res is not None and not res[1]:
                break
            res = None; why = "no path"
        if res is None:
            fails.append((pid, kind, why)); continue
        path = [tuple(int(v) for v in c) for c in res[0]]
        R.paths[tn] = path; R.vias[tn] = []
        R.add_foot(tn, R.footprint_cells(path, w, [], tn))
        pieces[pid] = dict(path=path, end=path[-1], head=h, name=name, kind=kind, side=h, tmp=tn, w=w, astar=True,
                           corr=dict(R.corr[tn]))
    if cfg["vias"]:
        _ring_vias(R, pieces, info, cfg)
    return pieces, fails, info


def _explicit(R, tn, l, h, c0, ri, rj, w, cfg):
    """the classic staggered fan-out shape on the lattice: straight out of the pad (on the pin's long exact exit
    corridor), s more straight cells, one 45-degree run to the slot's column, straight to the ring row (or up to
    fo_band further, or back to fo_min_ring short of it when a part sits on the ring).  The smallest s whose copper
    the router itself calls legal (net_conflicts against the fixed copper and the fan-outs already placed) wins; the
    copper stays stamped.  None: no such shape (the caller falls back to A*)."""
    p = R.g.pads[R.term[tn][0][3]]
    di, dj = MOVES[h]
    _, pi, pj = c0
    if h in (0, 4):
        lat = (1, 0); a0, U = pi, ri; T = abs(rj - pj)
        half = p["W"] / 2
    else:
        lat = (0, 1); a0, U = pj, rj; T = abs(ri - pi)
        half = p["H"] / 2
    d = U - a0
    sg = 1 if d > 0 else -1
    n0 = int(math.ceil((half + R.clr(tn) + w / 2) / R.step))
    nb = int(math.ceil(cfg["band"] / R.step))
    tmin = int(math.ceil((half + cfg["min_ring"]) / R.step))

    def ok(cells):
        if not all(0 <= c[1] < R.ni and 0 <= c[2] < R.nj for c in cells):
            return False
        R.paths[tn] = cells; R.vias[tn] = []
        R.add_foot(tn, R.footprint_cells(cells, w, [], tn))
        if not R.net_conflicts(tn):
            return True
        R.rip(tn)
        return False
    for s_ in range(0, max(0, T - n0 - abs(d)) + nb + 1):
        cells = [(l, pi + di * t, pj + dj * t) for t in range(n0 + s_ + 1)]
        ci, cj = cells[-1][1], cells[-1][2]
        for t in range(abs(d)):
            ci += di + lat[0] * sg; cj += dj + lat[1] * sg
            cells.append((l, ci, cj))
        reach = n0 + s_ + abs(d)              # outward cells from the pad centre so far
        if not ok(cells):
            continue                          # the stagger itself conflicts: stagger more
        R.rip(tn)
        e0 = max(T, reach)
        q = max(1, nb // 6)
        ends = [e0] + list(range(e0 + q, T + nb + 1, q)) + list(range(min(T, reach + 1) - q, max(tmin, reach) - 1, -q))
        for L in ends:
            tail = [(l, ci + di * t, cj + dj * t) for t in range(1, L - reach + 1)]
            if ok(cells + tail):
                return cells + tail
    return None


def _lis_keep(t):
    """indices of a longest non-decreasing subsequence of t."""
    n = len(t)
    if not n:
        return set()
    best = [1] * n; prev = [-1] * n
    for k in range(n):
        for m in range(k):
            if t[m] <= t[k] and best[m] + 1 > best[k]:
                best[k] = best[m] + 1; prev[k] = m
    k = max(range(n), key=lambda q: (best[q], -q))
    out = set()
    while k >= 0:
        out.add(k); k = prev[k]
    return out


def _via_site_ok(R, tn, i, j):
    base = tn.split(SUB)[0]
    nid = R.netid[tn]
    if not R.via_ok[i, j] or R.Vq[0, i, j] > 0:
        return False
    vf = R.via_forbid.get(base)
    if vf is not None and vf[i, j]:
        return False
    if R.vtherm[i, j] not in (-1, nid) or R.vmask[i, j] not in (-1, nid) or not R.vsite(tn, i, j):
        return False
    return not R._via_blocked(tn, i, j)


def _ring_vias(R, pieces, info, cfg):
    """fo_vias: per side, the signal pins outside a longest destination-order-consistent subsequence end their
    fan-out with a via (the first legal site straight out from the ring end, within fo_band mm), so they cross the
    order-keeping pins on the other layer.  Placed in pin order; each via is stamped before the next is tried, so the
    via rows stagger by themselves."""
    s = R.step
    for h, inf in sorted(info.items()):
        seq = [(pid, x) for pid, x in inf.get("dest", []) if pid in pieces]
        keep = _lis_keep([x for _, x in seq])
        inf["via_pins"] = []
        for k, (pid, _) in enumerate(seq):
            if k in keep:
                continue
            pc = pieces[pid]; tn = pc["tmp"]; w = pc["w"]
            l, i, j = pc["end"]
            other = R.NL - 1 if l == 0 else 0
            di, dj = MOVES[h]
            R.rip(tn)
            q = R.wcls(w)
            ext = []; site = None
            for t in range(0, int(math.ceil(cfg["band"] / s)) + 1):
                ci, cj = i + di * t, j + dj * t
                if not (0 <= ci < R.ni and 0 <= cj < R.nj):
                    break
                if t and (R.blocked_map(tn, ci, ci, cj, cj)[l, 0, 0] or R.Tq[q][l, ci, cj] > 0):
                    break
                if t:
                    ext.append((l, ci, cj))
                if _via_site_ok(R, tn, ci, cj) and not R.blocked_map(tn, ci, ci, cj, cj)[other, 0, 0]                         and R.Tq[q][other, ci, cj] == 0:
                    site = (ci, cj); break
            if site is None:
                R.add_foot(tn, R.footprint_cells(pc["path"], w, [], tn))
                continue
            path = pc["path"] + ext + [(other, site[0], site[1])]
            R.paths[tn] = path; R.vias[tn] = [site]
            R.add_foot(tn, R.footprint_cells(path, w, [site], tn))
            pc.update(path=path, end=(other, site[0], site[1]), head=None, via=site)
            inf["via_pins"].append(R.g.pads[pid]["num"])


def build(R, log=None):
    """construct the fan-outs (Router init, after corridors / pad access); sets R.fo = {net: {pid: piece}}."""
    log = log or R.log
    cfg = _cfg(R)
    R.fo_cfg = cfg
    R.fo_report = []
    pk = packages(R, cfg)
    if not pk:
        return
    g = R.g
    for ref, pitch, ks in pk:
        best = None
        for D in cfg["rings"]:
            tmp = _Tmp(R)
            pieces, fails, info = _build_package(R, ref, pitch, ks, D, cfg, tmp, log)
            tmp.drop()
            if pieces is None:
                continue
            nsig_fail = sum(1 for f in fails if f[1] == "sig")
            nast = sum(1 for pc in pieces.values() if pc.get("astar"))
            key = (nsig_fail + nast, len(fails), D)
            if cfg.get("debug"):
                log("  fanout %s ring %.2f: %d pieces, %d by A*, fails %s" % (ref, D, len(pieces), nast, fails))
            if best is None or key < best[0]:
                best = (key, D, pieces, fails, info)
            if not fails and not nast:
                break
        if best is None:
            log("fanout %s: no ring fits (pitch %.2f)" % (ref, pitch))
            continue
        _, D, pieces, fails, info = best
        sd, box = sides(R, ks)
        kept = 0; skipped_near = 0
        for pid, pc in sorted(pieces.items()):
            if pc["kind"] != "sig":
                continue
            net = pc["name"]
            others = [q for q in R.nets[net] if q != pid and g.pads[q]["ref"] != ref]
            if not others or min(_boxdist(R, q, box) for q in others) < D:
                skipped_near += 1
                continue
            # the piece's long exit corridor becomes part of the net's corridors (its straight runs export on the
            # exact pin axis and are judged exactly, as during construction)
            for k_, v_ in pc["corr"].items():
                R.corr[net].setdefault(k_, v_)
            R._corr_arr.pop(net, None)
            R.fo.setdefault(net, {})[pid] = dict(path=pc["path"], end=pc["end"], head=pc["head"], released=False, hits=0,
                                                 vias=[pc["via"]] if pc.get("via") else [])
            kept += 1
        R.fo_report.append(dict(ref=ref, pitch=round(pitch, 3), ring=D, kept=kept, near=skipped_near,
                                astar=sum(1 for pc in pieces.values() if pc.get("astar")),
                                fails=[(g.pads[p]["num"], k, why) for p, k, why in fails],
                                sides={int(h): dict(n=v["n"], inversions=v["inversions"], via_pins=v.get("via_pins", []))
                                       for h, v in info.items()}))
        log("fanout %s: pitch %.2f, ring +%.2f mm, %d fan-outs kept (%d pins wired inside the ring), %d failed %s, "
            "inversions per side %s" % (ref, pitch, D, kept, skipped_near, len(fails),
                                        [(g.pads[p]["num"], why) for p, k, why in fails][:6],
                                        {int(h): v["inversions"] for h, v in info.items()}))


def _piece_hit(R, net, pc):
    """foreign copper on the fan-out (incremental occupancy of the net's width class), pad cells excluded."""
    q = R.wcls(R.width[net])
    tf = R.term_flat.get(net, set())
    for (l, i, j) in pc["path"]:
        if R.flat(l, i, j) in tf:
            continue
        if R.Tq[q][l, i, j] > 0 and not R.exact_ok(net, l, i, j):
            return True
    return False


def route_net(R, net, pf, margin=2.5, hard=False):
    """Router.route_net for a signal net with fan-outs (None: no active fan-out, the caller routes normally)."""
    fo = R.fo.get(net)
    if not fo:
        return None
    rel = R.fo_cfg["release"]
    act = {}
    for pid, pc in fo.items():
        if pc["released"]:
            continue
        if rel > 0 and not hard and _piece_hit(R, net, pc):
            pc["hits"] += 1
            if pc["hits"] >= rel:
                pc["released"] = True
                R.fo_released = getattr(R, "fo_released", 0) + 1
                continue
        act[pid] = pc
    if not act:
        return None
    w = R.width[net]
    terms = []
    cells, vias = [], []
    src_head, tgt_head = {}, {}
    for (L, I, J, pid) in R.term[net]:
        pc = act.get(pid)
        if pc is None:
            terms.append((L, I, J, pid)); continue
        l, i, j = pc["end"]
        cells += pc["path"]; vias += pc["vias"]
        terms.append((np.array([l]), np.array([i]), np.array([j]), -1))
        if pc["head"] is not None:                    # (a ring via end leaves fresh, in any direction)
            src_head[(l, i, j)] = pc["head"]
            tgt_head[(l, i, j)] = (pc["head"] + 4) % 8
    R._cur_vias = list(vias)
    if len(terms) < 2:
        R.paths[net] = cells; R.vias[net] = list(vias)
        R.add_foot(net, R.footprint_cells(cells, w, vias, net))
        return True
    L, I, J, _ = terms[0]
    allcells = list(zip(L.tolist(), I.tolist(), J.tolist()))
    remaining = list(range(1, len(terms)))
    ok = True
    R._fo_src = src_head; R._fo_tgt = tgt_head
    try:
        while remaining:
            A = np.array([[c[1], c[2]] for c in allcells])

            def dmin(t):
                return np.min(np.abs(A[:, 0, None] - terms[t][1][None]) + np.abs(A[:, 1, None] - terms[t][2][None]))
            remaining.sort(key=dmin)
            t = remaining.pop(0)
            tL, tI, tJ, _ = terms[t]
            res = None
            for mg in (margin, margin * 3, 30.0):
                res = R._search(net, allcells, (tL, tI, tJ), pf, mg, hard=hard)
                if res is not None:
                    break
            if res is None:
                ok = False
                continue
            path, v = res
            cells += path; vias += v
            R._cur_vias = list(vias)
            allcells += path + list(zip(tL.tolist(), tI.tolist(), tJ.tolist()))
    finally:
        R._fo_src = None; R._fo_tgt = None
    if not ok and not hard:
        # the ring ends cannot be joined: give the fan-outs of this net up for good, route from the pads
        for pc in act.values():
            pc["released"] = True
        R.fo_released = getattr(R, "fo_released", 0) + len(act)
        return None
    R.paths[net] = cells
    R.vias[net] = vias
    R.add_foot(net, R.footprint_cells(cells, w, vias, net))
    return ok


def window_stats(R, pad=2.0):
    """conflict cells of the current routing inside / outside the fine-pitch package windows (toe box + pad mm),
    in mm of conflict length (cells * step), as {ref: mm, "_outside": mm}."""
    cfg = getattr(R, "fo_cfg", None) or _cfg(R)
    wins = []
    for ref, pitch, ks in packages(R, cfg):
        _, box = sides(R, ks)
        if box is None:
            continue
        wins.append((ref, box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad))
    out = {ref: 0 for ref, *_ in wins}; out["_outside"] = 0
    g = R.g
    for net in list(R.foot):
        if net in R.fixed:
            continue
        for (l, i, j) in R.net_conflicts(net):
            x, y = g.xy(i, j)
            hit = next((ref for ref, a, b, c, d in wins if a <= x <= c and b <= y <= d), "_outside")
            out[hit] += 1
    return {k: round(v * R.step, 2) for k, v in out.items()}
