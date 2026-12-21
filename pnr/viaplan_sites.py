"""viaplan_sites.py - ideas100 I099 option (a): candidate via sites as nodes of the topological graph; the via choice
is made inside the negotiation.  Used only by pnr/topoflow.py with `--viaplan sites` (opt-in).

The vias of the failing cluster (viaplan.cluster) become MOVABLE.  Each gets candidate exact sites (viasites slack
against the fixed obstacles and the non-movable vias; local ring + connection-wide, as viaplan.replan).  Every
candidate is a zero-radius point feature of the triangulation on every layer (kind "fixed", net = the via's net), so a
leg can end at it and other paths pass it on either side through links incident to it.
  * An UNUSED site keeps no clearance (obs_clr = 0): it only refines the corridors.
  * The ACTIVE site of a via is a via: obs_clr = d / 2 + the pair clearance for foreign nets, i.e. exactly the
    requirement of a via feature of radius d / 2 measured from its centre.  The via consumes the capacity of the
    corridors it sits in (via-track exclusion as a capacity resource of the negotiation).
  * Two active sites closer than the exact via-via rule (copper clearance, hole clearance, hole-to-hole) are a
    conflict, priced by the negotiation's present / history factors like an over-capacity link.

negotiate_sites(): an incremental PathFinder in which a movable via is re-planned as one unit: rip all its legs,
deactivate its site, price every candidate site s in order of the Euclidean lower bound (pruned by the best so far):
sum over its legs of the A* cost in the live sketch to s + the over-capacity cost its activation adds to the links
incident to s + its conflicts with other active sites; activate the best and insert its legs.  Keep-best by legs open
after shedding + via conflicts.  The chosen sites are the via plan, which topoflow then routes as a normal fixed plan
(rebuild, negotiation, realise)."""
import collections
import math
import time

import numpy as np
from shapely.geometry import Point

import rubber
import toporoute
from viaplan import REACH, STEP, _vxy, _shape

NCAND = 16           # local candidates per movable via
NWIDE = 12           # connection-wide candidates per movable via
WIDE_THIN = 0.4      # mm
SITE_THIN = 0.35     # mm: min spacing of one via's local candidates
MAX_SITES = 10       # sites priced per via re-plan (in lower-bound order; None: all, pruned by the bound)
PRES_MAX = None      # cap of the present factor (None: unbounded growth)
VCONF = 3.0          # mm per conflicting active site pair (x present factor) in the site choice


def make_topo(bd, rules, layers, fixed_vias, sites):
    """a topo.Topo with the fixed vias and the candidate sites [(x, y, net)] as zero-radius point features whose
    clearance follows T.active {fid: (net, d)}.  Returns (T, site fids)"""
    import topo

    class SiteTopo(topo.Topo):
        def obs_clr(self, fid, net, exit_refs=()):
            if fid not in self.site_of:
                return topo.Topo.obs_clr(self, fid, net, exit_refs)
            a = self.active.get(fid)
            if a is None:
                return 0.0
            if net is not None and net == a[0]:
                return 0.0
            return a[1] / 2 + self.R.pair(net, a[0])

    n0 = len(fixed_vias)
    fixed = dict(segments=[], vias=[dict(net=v["net"], x=v["x"], y=v["y"], d=v["d"]) for v in fixed_vias]
                 + [dict(net=s[2], x=s[0], y=s[1], d=0.0) for s in sites])
    T = SiteTopo.__new__(SiteTopo)
    T.site_of, T.active = {}, {}
    topo.Topo.__init__(T, bd, rules, layers=layers, fixed=fixed, log=lambda s: None)
    fx = [f for f in T.features if f.kind == "fixed" and f.core.geom_type == "Point"]
    site_fids = [f.fid for f in fx[n0:]]
    assert len(site_fids) == len(sites)
    for k, fid in enumerate(site_fids):
        T.site_of[fid] = k
    return T, site_fids


def candidate_sites(F, vias, j, legs_xy):
    """exact legal centres for via j (F.extra must hold only the non-movable vias): its current centre when legal,
    a local ring (REACH, SITE_THIN) and connection-wide sites (NWIDE, WIDE_THIN) between the other terminals"""
    v = vias[j]
    x0, y0 = _vxy(v)
    d, dr = float(v["d"]), float(v.get("drill", 0.3))
    pr = F.probe_via(d, dr)
    sites = []
    if F.slack([x0], [y0], pr, net=v["net"])[0] >= 1e-3:
        sites.append((x0, y0))
    n = int(round(REACH / STEP))
    gx, gy = np.meshgrid(np.arange(-n, n + 1) * STEP, np.arange(-n, n + 1) * STEP)
    X, Y = x0 + gx.ravel(), y0 + gy.ravel()
    r = np.hypot(gx.ravel(), gy.ravel())
    m = r <= REACH + 1e-9
    X, Y, r = X[m], Y[m], r[m]
    s = F.slack(X, Y, pr, net=v["net"])
    ok = np.nonzero(s >= 1e-3)[0]
    ok = ok[np.lexsort((-s[ok], r[ok]))]
    loc = []
    for i in ok:
        q = (float(X[i]), float(Y[i]))
        if all(math.hypot(q[0] - o[0], q[1] - o[1]) >= SITE_THIN - 1e-9 for o in sites + loc):
            loc.append(q)
    if len(loc) > NCAND:
        h = NCAND // 2
        rest = loc[h:]
        loc = loc[:h] + [rest[int(k)] for k in np.linspace(0, len(rest) - 1, NCAND - h)]
    sites += loc
    if NWIDE and len(legs_xy):
        oth = np.array(legs_xy, float)
        lo, hi = oth.min(0) - 0.5, oth.max(0) + 0.5
        X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, 0.1), np.arange(lo[1], hi[1] + 1e-9, 0.1))
        X, Y = X.ravel(), Y.ravel()
        s = F.slack(X, Y, pr, net=v["net"])
        ok = np.nonzero(s >= 1e-3)[0]
        det = np.zeros(len(ok))
        for o in oth:
            det += np.hypot(X[ok] - o[0], Y[ok] - o[1])
        nw = 0
        for i in ok[np.argsort(det, kind="stable")]:
            q = (float(X[i]), float(Y[i]))
            if all(math.hypot(q[0] - o[0], q[1] - o[1]) >= WIDE_THIN for o in sites):
                sites.append(q)
                nw += 1
                if nw >= NWIDE:
                    break
    if not sites:
        sites = [(x0, y0)]
    return sites


class SitePlan:
    """the movable vias of a site topology / router: groups {j: dict(net, d, drill, fids, legs [(pid, side)])}, the
    active site per group, exact pairwise site conflicts"""

    def __init__(self, T, TR, g, vias, paths, groups, F):
        self.T, self.TR, self.g, self.vias, self.paths, self.groups, self.F = T, TR, g, vias, paths, groups, F
        self.cur = {j: None for j in groups}
        self.site_xy = {}
        for j, G_ in groups.items():
            for fid in G_["fids"]:
                c = T.features[fid].core
                self.site_xy[fid] = (c.x, c.y)
        self.owner = {fid: j for j, G_ in groups.items() for fid in G_["fids"]}
        self.conf = collections.defaultdict(set)
        fids = sorted(self.owner)
        XY = np.array([self.site_xy[f] for f in fids]) if fids else np.zeros((0, 2))
        for a_i, fa in enumerate(fids):
            ja = self.owner[fa]
            A = groups[ja]
            dd = np.hypot(XY[:, 0] - XY[a_i, 0], XY[:, 1] - XY[a_i, 1])
            for b_i in np.nonzero(dd < 2.0)[0]:
                fb = fids[b_i]
                jb = self.owner[fb]
                if jb == ja or fb <= fa:
                    continue
                B = groups[jb]
                need = A["drill"] / 2 + B["drill"] / 2 + F.h2h
                if A["net"] != B["net"]:
                    c = T.R.pair(A["net"], B["net"])
                    need = max(need, A["d"] / 2 + B["d"] / 2 + c, A["drill"] / 2 + F.hole_clr + B["d"] / 2,
                               A["d"] / 2 + F.hole_clr + B["drill"] / 2)
                if dd[b_i] < need + 1e-3:
                    self.conf[fa].add(fb)
                    self.conf[fb].add(fa)
        self.vhist = collections.defaultdict(float)
        self.base_terms = {}

    def _clear(self):
        TR = self.TR
        TR._req_cache.clear()
        TR._exit_cache.clear()
        TR._depth_cache.clear()

    def activate(self, j, fid):
        old = self.cur[j]
        if old is not None:
            self.T.active.pop(old, None)
        self.cur[j] = fid
        if fid is not None:
            self.T.active[fid] = (self.groups[j]["net"], self.groups[j]["d"])
        self._clear()

    def conflicts(self):
        act = {f for f in self.cur.values() if f is not None}
        return sorted({(min(a, b), max(a, b)) for a in act for b in self.conf.get(a, ()) if b in act})

    def leg_terms(self, pid):
        p = self.paths[pid]
        out = []
        for k, t in enumerate((p.t0, p.t1)):
            if t[0] == "via" and t[1] in self.groups:
                f = self.cur[t[1]]
                out.append(None if f is None else frozenset([f]))
            else:
                out.append(self.base_terms[pid][k])
        return tuple(out)

    def set_terms(self, j):
        for pid, side in self.groups[j]["legs"]:
            self.TR.term[pid] = self.leg_terms(pid)

    def snapshot(self):
        return (self.TR.snapshot(), dict(self.cur),
                {pid: self.TR.term[pid] for j in self.groups for pid, _ in self.groups[j]["legs"]})

    def restore(self, snap):
        s, cur, terms = snap
        self.TR.restore(s)
        self.T.active.clear()
        self.cur = dict(cur)
        for j, f in self.cur.items():
            if f is not None:
                self.T.active[f] = (self.groups[j]["net"], self.groups[j]["d"])
        self.TR.term.update(terms)
        self._clear()

    def _other_shape(self, pid, side):
        p = self.paths[pid]
        t = p.t1 if side == 0 else p.t0
        if t[0] == "via" and t[1] in self.groups:
            f = self.cur.get(t[1])
            return Point(self.site_xy[f]) if f is not None else None
        return _shape(self.g, self.vias, t)

    def _incident_cost(self, fid):
        """the over-capacity cost of the links incident to fid (call with the via active)"""
        TR = self.TR
        tot = 0.0
        for L, G in TR.G.items():
            for lid, _ in G.side_links.get(fid, ()):
                ln = G.links[lid]
                nets = TR.link_nets(G, ln)
                if not nets:
                    continue
                ex = TR._need(ln, nets) - ln.d0
                if ex > TR.tol:
                    pitch = max(nets.values()) + TR.T.R.CLR
                    tot += TR.pres * max(ex / pitch, 0.25) + TR.hist.get((L, lid), 0.0)
        return tot

    def replan_group(self, j, max_sites=-1):
        """rip the via's legs, choose its best site in the live sketch, activate it and insert the legs.  Returns the
        number of its legs left unrouted (None: no site routable; the old site is kept, its legs stay unrouted)."""
        TR, paths = self.TR, self.paths
        if max_sites == -1:
            max_sites = MAX_SITES
        G_ = self.groups[j]
        legs = G_["legs"]
        for pid, _ in legs:
            if pid in TR.route:
                TR.ripup(paths[pid])
        old = self.cur[j]
        self.activate(j, None)
        shapes = [self._other_shape(pid, side) for pid, side in legs]
        act = {f for f in self.cur.values() if f is not None}
        cand = []
        for fid in G_["fids"]:
            q = Point(self.site_xy[fid])
            lb = sum(sh.distance(q) for sh in shapes if sh is not None)
            nconf = sum(1 for b in self.conf.get(fid, ()) if b in act)
            vc = nconf * VCONF * max(TR.pres, 1.0) + self.vhist.get(fid, 0.0)
            cand.append((lb + vc, vc, fid))
        cand.sort()
        best = None
        for k, (lbv, vc, fid) in enumerate(cand):
            if best is not None and lbv >= best[0]:
                break
            if max_sites is not None and k >= max_sites and best is not None:
                break
            self.activate(j, fid)
            tot = vc + self._incident_cost(fid)
            self.activate(j, None)
            self.cur[j] = fid              # its legs end there (inactive: own net, no clearance anyway)
            ok = True
            for pid, side in legs:
                TR.term[pid] = self.leg_terms(pid)
                if None in TR.term[pid]:
                    continue
                st = TR.search(paths[pid])
                if st is None:
                    ok = False
                    break
                tot += TR.last_cost
                if best is not None and tot >= best[0]:
                    ok = False
                    break
            self.cur[j] = None
            if ok and (best is None or tot < best[0]):
                best = (tot, fid)
        if best is None:
            self.activate(j, old)
            self.set_terms(j)
            return None
        fid = best[1]
        self.activate(j, fid)
        self.set_terms(j)
        lost = 0
        for pid, side in legs:
            if None in TR.term[pid]:
                continue
            st = TR.search(paths[pid])
            if st is None:
                lost += 1
                continue
            TR.insert(paths[pid], st)
        return lost


def build_sites(bd, rules, g, layers, vias, paths, movable, F, log):
    """site topology + TopoRouterNR + SitePlan for the plan's paths, the vias `movable` on candidate sites"""
    import topoflow
    t = time.time()
    Ms = set(movable)
    saved = F.extra
    mxy = [(_vxy(vias[j]), vias[j]["net"]) for j in movable]
    F.extra = [it for it in F.extra if not any(it[2] == n and it[0].centroid.distance(Point(q)) < 1e-6
                                               for q, n in mxy)]
    byvia = collections.defaultdict(list)
    for p in paths:
        for side, t_ in ((0, p.t0), (1, p.t1)):
            if t_[0] == "via" and t_[1] in Ms:
                byvia[t_[1]].append((p.pid, side))
    sites, owner = [], []
    try:
        for j in movable:
            oth = []
            for pid, side in byvia[j]:
                tt = paths[pid].t1 if side == 0 else paths[pid].t0
                oth.append(rubber._tpoint(g, dict(vias=vias), tt, None))
            for q in candidate_sites(F, vias, j, oth):
                if any(abs(q[0] - s[0]) < 0.02 and abs(q[1] - s[1]) < 0.02 for s in sites):
                    continue
                sites.append((q[0], q[1], vias[j]["net"]))
                owner.append(j)
    finally:
        F.extra = saved
    fixed_vias = [v for k, v in enumerate(vias) if k not in Ms]
    T, site_fids = make_topo(bd, rules, layers, fixed_vias, sites)
    P2 = [topoflow.leg_path(g, vias, p.pid, p.net, p.layer, p.w, p.t0, p.t1) for p in paths]
    terms = toporoute.terminal_features(T, P2, g)
    TR = topoflow.TopoRouterNR(T, P2, terms)
    TR.exit_pen, TR.deep_exits, TR.free_exits, TR.rungs, TR.rung_max = 20.0, True, True, True, 0.65
    groups = {}
    for j in movable:
        v = vias[j]
        fids = [site_fids[k] for k in range(len(sites)) if owner[k] == j]
        groups[j] = dict(net=v["net"], d=float(v["d"]), drill=float(v.get("drill", 0.3)), fids=fids, legs=byvia[j])
    SP = SitePlan(T, TR, g, vias, P2, groups, F)
    SP.base_terms = {pid: TR.term[pid] for pid in TR.term}
    log("  sites: %d movable vias, %d candidate sites (max %d per via), %d conflict pairs; build %.0fs"
        % (len(movable), len(sites), max([len(G_["fids"]) for G_ in groups.values()] or [0]),
           sum(len(x) for x in SP.conf.values()) // 2, time.time() - t))
    return T, TR, P2, SP


def negotiate_sites(SP, rounds=40, pres0=0.5, pres_mult=1.6, hist_fac=0.5, stall=12, log=None, score_fn=None):
    """incremental PathFinder with movable vias (module docstring).  Returns the best score"""
    TR, paths = SP.TR, SP.paths
    log = log or (lambda s: None)
    t0 = time.time()
    TR.pres = pres0
    gl = {pid for G_ in SP.groups.values() for pid, _ in G_["legs"]}
    owner_of = collections.defaultdict(list)
    for j, G_ in SP.groups.items():
        for pid, _ in G_["legs"]:
            owner_of[pid].append(j)
    for j, G_ in SP.groups.items():
        SP.activate(j, G_["fids"][0])
    for j in SP.groups:
        SP.set_terms(j)
    for p in paths:
        if None in TR.term[p.pid]:
            continue
        st = TR.search(p)
        if st is not None:
            TR.insert(p, st)
    for j in sorted(SP.groups):
        SP.replan_group(j)
    log("sites: round 0 placed (%.0fs)" % (time.time() - t0))

    def score():
        nc = len(SP.conflicts())
        s = score_fn(TR) if score_fn else (sum(1 for p in paths if p.pid not in TR.route
                                               and None not in TR.term[p.pid]), 0.0)
        return (s[0] + nc, s[1])
    best = None
    quiet = 0
    for rnd in range(rounds):
        sc = score()
        ov = TR.over()
        unr = [p.pid for p in paths if p.pid not in TR.route]
        cf = SP.conflicts()
        log("sites round %d: score %s, %d over-capacity links, %d unrouted, %d via conflicts, pres %.2f, %.0fs"
            % (rnd, sc, len(ov), len(unr), len(cf), TR.pres, time.time() - t0))
        if best is None or sc < best[0]:
            best = (sc, SP.snapshot(), rnd)
            quiet = 0
        else:
            quiet += 1
        if sc[0] == 0 or quiet >= stall:
            break
        for L, lid, ex, nets in ov:
            pitch = max(TR.T.R.width(n) for n in nets) + TR.T.R.CLR
            TR.hist[(L, lid)] = TR.hist.get((L, lid), 0.0) + hist_fac * max(ex / pitch, 0.25)
        for a, b in cf:
            SP.vhist[a] += hist_fac * VCONF
            SP.vhist[b] += hist_fac * VCONF
        TR.pres *= pres_mult
        if PRES_MAX is not None:
            TR.pres = min(TR.pres, PRES_MAX)
        TR._req_cache.clear()
        overset = {(L, lid) for L, lid, _, _ in ov}
        sel, gsel = set(unr), set()
        for L, lid, _, _ in ov:
            ln = TR.G[L].links[lid]
            for key in list(ln.through) + [k for e in (0, 1) for k in ln.tA[e] + ln.tB[e]]:
                sel.add(key[0])
            for f in (ln.fa, ln.fb):
                if f in SP.owner and SP.cur.get(SP.owner[f]) == f:
                    gsel.add(SP.owner[f])
        for a, b in cf:
            gsel.add(SP.owner[a])
            gsel.add(SP.owner[b])
        for pid in list(sel):
            if pid in gl:
                gsel.update(owner_of[pid])
                sel.discard(pid)
        for j in sorted(gsel):
            SP.replan_group(j)
        queue = collections.deque(sorted(sel))
        budget_rip = 3 * len(queue) + 20
        ripped = 0
        while queue:
            i = queue.popleft()
            p = paths[i]
            if None in TR.term[p.pid]:
                continue
            if i in gl:
                for j in owner_of[i]:
                    SP.replan_group(j)
                continue
            if p.pid in TR.route:
                TR.ripup(p)
            st = TR.search(p)
            if st is not None and TR._uses(p, st, overset):
                c0 = TR.last_cost
                r = TR.search(p, xpen=TR.xpen)
                if r is not None and r[1] and TR.last_cost < c0 - 1e-6 and ripped < budget_rip:
                    for q in sorted({k[0] for k in r[1]} - {p.pid}):
                        if q in TR.route:
                            TR.ripup(paths[q])
                        queue.append(q)
                        ripped += 1
                    st = TR.search(p)
            tries = 0
            while st is None and ripped < budget_rip and tries < 4:
                tries += 1
                r = TR.search(p, xpen=TR.xpen)
                if r is None:
                    break
                for q in sorted({k[0] for k in r[1]} - {p.pid}):
                    if q in TR.route:
                        TR.ripup(paths[q])
                    queue.append(q)
                    ripped += 1
                st = TR.search(p)
            if st is not None:
                TR.insert(p, st)
    if best is not None:
        SP.restore(best[1])
        log("sites: keep round %d %s" % (best[2], best[0]))
    return best[0] if best else None


def plan_vias(SP, vias):
    """the via list with every movable via at its active site"""
    out = [dict(v) for v in vias]
    for j, f in SP.cur.items():
        if f is not None:
            x, y = SP.site_xy[f]
            out[j]["x"], out[j]["y"] = round(x, 4), round(y, 4)
    return out
