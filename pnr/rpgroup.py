"""rpgroup.py - I064 group pass of pnr/rpath.py: return-path-aware re-route of fast-net groups.

Fast nets (rpmetric) are grouped by the set of parts they join (diff-pair partners always together; at most
MAX_GROUP nets per group).  Worst groups first (off-reference length on the KiCad fills of the current copper):

  1. rip the group; predict the fills of the copper without it with the fill model (pnr/fillmodel.py via pourfix,
     0.05 mm raster), so the planes the group vacates count as plane
  2. route the group's nets one after the other with the exact raster engine (exactroute._connect_raster) at via
     costs VCOSTS and an extra cost PEN per mm on every cell whose adjacent layers have no fill of the net's reference
     net within BAND x w (the cost map of the return path); prune, pull tight, qpolish local polish
  3. score = qpolish's quality score of the group + rpath.rp_score of *every* fast net, measured on the fill model of
     the candidate copper (rasterised version of rpmetric: off-reference length and gap crossings), so plane cuts
     that hurt other fast nets count.  The same model scores the current copper.  The best candidate is kept if
     the score drops, the group's length grows by at most LEN_SLACK, and qpolish's per-move legality holds.
"""
import collections, math, time

import numpy as np
from scipy import ndimage
import shapely
from shapely.geometry import LineString
from shapely.ops import linemerge

import exactroute as X
import pull
import pourfix
import qpolish as QP
import rpmetric
import rpath
import ribbon
import cleanup

STEP = 0.05


class Model:
    """fill-model reference rasters of one copper state."""

    def __init__(self, S, B, route, model):
        self.B = B
        fr = pourfix.predict(S.R, S.su, route, model)
        self.ras = fr.raster
        self.fr = fr
        self._edt = {}

    def edt(self, net, layer):
        """distance (mm) from each cell to the nearest non-fill cell of net's fill on layer (0 outside the fill)."""
        k = (net, layer)
        if k not in self._edt:
            m = self.fr.fill(net, layer)
            self._edt[k] = ndimage.distance_transform_edt(m) * self.ras.step if m.any() else None
        return self._edt[k]

    def covered_xy(self, net, layer, w, xs, ys, margin=None):
        """bool per point: on a layer adjacent to `layer`, net's fill reaches BAND x w (or margin mm) beyond it."""
        mg = rpmetric.BAND * w if margin is None else margin
        out = np.zeros(len(xs), bool)
        r = self.ras
        I = np.clip(np.floor((ys - r.y0) / r.step).astype(np.int64), 0, r.ni - 1)
        J = np.clip(np.floor((xs - r.x0) / r.step).astype(np.int64), 0, r.nj - 1)
        for a in self.B.adj(layer):
            E = self.edt(net, a)
            if E is not None:
                out |= E[I, J] > mg + 0.5 * r.step
        return out

    def terms(self, route, refs):
        """{net: (off-ref mm, gaps)} for the nets in refs (net -> reference net)."""
        by = collections.defaultdict(list)
        for s in route["segments"]:
            if s["net"] in refs and math.dist(s["a"], s["b"]) > 1e-6:
                by[(s["net"], s["layer"], s["w"])].append(s)
        res = collections.defaultdict(lambda: [0.0, 0])
        for (n, lay, w), ss in sorted(by.items()):
            ref = refs[n]
            ml = linemerge([LineString([s["a"], s["b"]]) for s in ss])
            for line in getattr(ml, "geoms", [ml]):
                L = line.length
                k = max(2, int(math.ceil(L / (STEP / 2))))
                d = (np.arange(k) + 0.5) * L / k
                pts = shapely.line_interpolate_point(line, d)
                xs, ys = shapely.get_x(pts), shapely.get_y(pts)
                cov = self.covered_xy(ref, lay, w, xs, ys) if ref else np.zeros(k, bool)
                res[n][0] += float((~cov).sum()) * L / k
                # interior uncovered runs with cover on both sides, longer than MIN_GAP
                if cov.any() and (~cov).any():
                    run = 0
                    seen = False
                    for c in cov:
                        if c:
                            if seen and run * L / k > rpmetric.MIN_GAP:
                                res[n][1] += 1
                            seen, run = True, 0
                        else:
                            run += 1
        return res


def terms_delta(Q, r0, r1, grp):
    """the biggest weighted quality-term changes of a group move (diagnostics)."""
    a, b = collections.Counter(), collections.Counter()
    for n in grp:
        for k, v in Q.terms(r0, [n]).items():
            a[k] += v
        for k, v in Q.terms(r1, [n]).items():
            b[k] += v
    d = {k: b[k] - a[k] for k in set(a) | set(b) if isinstance(b[k], (int, float)) and abs(b[k] - a[k]) > 1e-9}
    return ", ".join("%s %+.4g" % (k, d[k]) for k in sorted(d, key=lambda k: -abs(d[k]))[:5])


def make_pen(M, ref, w, layers, P, margin=None):
    def f(ras, G=None):
        out = np.zeros((ras.NL, ras.H, ras.W), np.float32)
        X_, Y_ = np.meshgrid(ras.xs, ras.ys)
        xs, ys = X_.ravel(), Y_.ravel()
        for li, l in enumerate(layers):
            cov = M.covered_xy(ref, l, w, xs, ys, margin=margin).reshape(ras.H, ras.W)
            out[li][~cov] = P
        return out
    return f


def groups_of(S, fast, partner, refs, m0):
    pads = collections.defaultdict(set)
    for n in fast:
        for p in S.pads_of.get(n, []):
            pads[n].add(p.get("ref") or p.get("fp") or "")
    key = {}
    for n in fast:
        k = tuple(sorted(pads[n]))
        if n in partner and partner[n] in fast:
            k = min(k, tuple(sorted(pads[partner[n]])))
        key[n] = k
    gs = collections.defaultdict(list)
    for n in fast:
        gs[key[n]].append(n)
    out = []
    for k, ns in gs.items():
        ns = sorted(ns)
        # keep pairs together when splitting large groups
        units, seen = [], set()
        for n in ns:
            if n in seen:
                continue
            u = [n] + ([partner[n]] if n in partner and partner[n] in ns else [])
            seen |= set(u)
            units.append(u)
        cur = []
        for u in units:
            if len(cur) + len(u) > rpath.MAX_GROUP:
                out.append(cur); cur = []
            cur = cur + u
        if cur:
            out.append(cur)
    per = m0.get("per_net", {})
    out.sort(key=lambda g: -sum(per.get(n, {}).get("len", 0) - per.get(n, {}).get("ref_mm", 0) for n in g))
    return out


def pass_group(S, P, Q, B, route, m0, FG, HR, deadline, log):
    R = S.R
    layers = list(R.g.layers)
    fast = sorted(n for n in m0.get("per_net", {}) if n in S.pads_of and len(S.pads_of[n]) >= 2 and n not in Q.pour)
    refs = {n: m0["per_net"][n]["ref"] for n in fast}
    model = pourfix.make_model(R, S.su)
    groups = groups_of(S, fast, Q.partner, refs, m0)
    pairs = ribbon.find_pairs(R, S.su, lambda s: None)
    log("  group pass: %d fast nets in %d groups" % (len(fast), len(groups)))

    def rp_total(M, rt):
        T = M.terms(rt, refs)
        off = sum(v[0] for v in T.values()); gaps = sum(v[1] for v in T.values())
        return (rpath.W_OFF * off / max(HR["off_ref_mm"], 10.0) + rpath.W_GAP * gaps / max(HR["gaps"], 1)), off, gaps

    acc = []
    M_cur = Model(S, B, route, model)
    rp_cur, off_cur, gaps_cur = rp_total(M_cur, route)
    log("  model start: off-ref %.1f mm, gaps %d (KiCad fills: %.1f, %d)" % (off_cur, gaps_cur, m0["off_ref_mm"], m0["gaps"]))
    for grp in groups:
        if time.time() > deadline:
            log("  group: budget out")
            break
        ws = {}
        okw = True
        for n in grp:
            w_ = {round(s["w"], 6) for s in route["segments"] if s["net"] == n}
            if len(w_) != 1:
                okw = False; break
            ws[n] = w_.pop()
        if not okw or not all(refs.get(n) for n in grp):
            continue
        q0 = sum(Q.score(route, [n]) for n in grp)
        L0 = sum(math.dist(s["a"], s["b"]) for s in route["segments"] if s["net"] in grp)
        s0 = q0 + rp_cur
        base = dict(segments=[s for s in route["segments"] if s["net"] not in grp],
                    vias=[v for v in route["vias"] if v["net"] not in grp])
        t0 = time.time()
        M_base = Model(S, B, base, model)
        gpairs = [pr for pr in pairs if pr["A"] in grp and pr["B"] in grp]
        ctx = None
        if gpairs:
            frb = pourfix.predict(R, S.su, base, model)
            ctx = dict(model=model, fr=frb, zn=ribbon.zone_nets(S.su), C=cleanup.NetCtx(R, frb))
        order = sorted(grp, key=lambda n: -sum(math.dist(s["a"], s["b"]) for s in route["segments"] if s["net"] == n))
        best = None
        for Pn in rpath.PENS:
            for vc in rpath.VCOSTS:
                if vc != rpath.VCOSTS[0] and gpairs and all(any(n in (p_['A'], p_['B']) for p_ in gpairs) for n in grp):
                    continue
                if time.time() > deadline:
                    break
                tt = dict(segments=list(base["segments"]), vias=list(base["vias"]))
                ok = True
                done_ = set()
                for pr in gpairs:
                    A_, B_ = pr["A"], pr["B"]
                    gap, _ = ribbon.pair_gap(R, A_, B_, S.su)
                    G = ribbon.Geo(R, A_, B_, ws[A_], ws[B_], gap)
                    ribbon.CPEN_FN = make_pen(M_base, refs[A_], max(ws[A_], ws[B_]), layers, Pn,
                                              margin=G.half + (rpmetric.BAND - 0.5) * max(ws[A_], ws[B_]))
                    try:
                        old_ = dict(segments=tt["segments"] + [s for s in route["segments"] if s["net"] in (A_, B_)],
                                    vias=tt["vias"] + [v for v in route["vias"] if v["net"] in (A_, B_)])
                        old_v = [v for v in route["vias"] if v["net"] in (A_, B_)]
                        cands, why = ribbon._candidates(R, old_, pr, G, tt, old_v, ctx, X.Work(), lambda s: None, [])
                    except Exception as e:      # geometry corner cases: no ribbon for this pair
                        cands, why = [], repr(e)
                    finally:
                        ribbon.CPEN_FN = None
                    if cands:
                        tt = dict(segments=list(cands[0][1]["segments"]), vias=list(cands[0][1]["vias"]))
                        done_ |= {A_, B_}
                for n in order:
                    if n in done_:
                        continue
                    pads = S.pads_of[n]
                    xs = [p["X"] for p in pads]; ys = [p["Y"] for p in pads]
                    box = (min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0)
                    k0, v0 = len(tt["segments"]), len(tt["vias"])
                    try:
                        r_ = X._connect_raster(R, tt, n, ws[n], box, X.Work(), lambda s: None, vcost=vc,
                                               penfn=make_pen(M_base, refs[n], ws[n], layers, Pn))
                    except MemoryError:
                        r_ = False
                    if r_ is not True:
                        ok = False; break
                    tt["segments"][k0:] = [dict(s, w=ws[n]) for s in tt["segments"][k0:]]
                if not ok:
                    continue
                cand = tt
                for n in grp:
                    cand = P.tidy(cand, n)
                pull.pull(R, cand, log=lambda s: None, nets=set(grp))
                for n in grp:
                    cand = P.tidy(cand, n)
                cand, _ = P.pass_local(cand, list(grp), min(deadline, time.time() + 30))
                L1 = sum(math.dist(s["a"], s["b"]) for s in cand["segments"] if s["net"] in grp)
                if L1 > rpath.LEN_SLACK * L0 + 2.0:
                    log("    %s pen %g vc %g: length %.1f -> %.1f (too long)" % (grp[0], Pn, vc, L0, L1))
                    continue
                M1 = Model(S, B, cand, model)
                rp1, off1, gaps1 = rp_total(M1, cand)
                q1 = sum(Q.score(cand, [n]) for n in grp)
                s1 = q1 + rp1
                dt = terms_delta(Q, route, cand, grp)
                log("    %s.. pen %g vc %g: q %.3f -> %.3f [%s], off-ref %.1f -> %.1f, gaps %d -> %d, L %.1f -> %.1f" % (
                    grp[0], Pn, vc, q0, q1, dt, off_cur, off1, gaps_cur, gaps1, L0, L1))
                if s1 < s0 - 1e-6 and (best is None or s1 < best[1]):
                    best = (cand, s1, "pen%g:vc%g" % (Pn, vc), rp1, off1, gaps1)
        if best is None:
            log("  group %s (%d nets): no better candidate (%.0fs)" % (grp[0], len(grp), time.time() - t0))
            continue
        cand, s1, how, rp1, off1, gaps1 = best
        ok, why = P.legal_delta(route, cand, list(grp))
        if not ok:
            log("  group %s %s: better (%.3f -> %.3f) but %s" % (grp[0], how, s0, s1, why))
            continue
        log("  group %s (%d nets) %s: %.3f -> %.3f, model off-ref %.1f -> %.1f mm, gaps %d -> %d (%.0fs)" % (
            grp[0], len(grp), how, s0, s1, off_cur, off1, gaps_cur, gaps1, time.time() - t0))
        delta = {n: QP.net_items(cand, n) for n in grp}
        acc.append(dict(kind="group", nets=list(grp), why=how, gain=round(s0 - s1, 4), delta=delta,
                        apply=(lambda r, delta=delta: QP.replace_nets(r, delta))))
        route = cand
        rp_cur, off_cur, gaps_cur = rp1, off1, gaps1
    return route, acc
