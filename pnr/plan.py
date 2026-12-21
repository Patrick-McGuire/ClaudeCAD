"""plan.py - topology plan files ("sleeves", R6-3 / R5-7): per-net corridors that the negotiation router realises.

Opt-in through the setup key "plan_file": <path to a plan JSON> (and optionally "plan_opts": {..} overriding the
plan's "defaults").  Without it the router is unchanged.

Plan file format ("pnr-plan/1"):

{
  "format": "pnr-plan/1",
  "board": "<board name>",                      informative
  "planner": "<who / what wrote it>",           informative (provenance; a plan must not be derived from the
                                                 human copper of the board it is used on)
  "defaults": {                                 all optional
     "hw": 0.35,          corridor half-width (mm) around each stretch centreline
     "via_r": 0.35,       radius (mm) of a via zone
     "pad_r": 0.25,       own pads are always part of the corridor on their layers, dilated by pad_r (mm)
     "mode": "soft",      "hard": cells outside the corridor are blocked and vias are allowed only in via zones,
                          with a soft retry when a connection finds no path ("hard" never leaves a net open;
                          "relax": false switches the retry off, as in the round-6 sleeve test q3_sleeve.py;
                          the retry first tries the corridor grown by "relax_grow" mm (hard), then soft);
     "check": false,      true: at router init route every planned net alone on the empty board inside its
                          corridor (hard, no retry) and drop the plan of each net that cannot be realised there;
                          "soft": outside costs (1 + pen) times more per cell, vias outside zones (1 + via_pen) times
     "pen": 4.0, "via_pen": 4.0
  },
  "nets": {
     "<net name>": {
        "stretches": [ {"layer": "F.Cu", "pts": [[x, y], [x, y], ...], "hw": 0.35}, ... ],
                          ordered polylines (mm, board coordinates); "hw" optional (net / default value)
        "vias": [ [x, y] | {"x": x, "y": y, "r": 0.35}, ... ],     layer-change zones
        "hw": .., "mode": .., "pen": .., "via_pen": ..             optional per-net overrides
     }, ...
  }
}

Nets missing from the plan route freely.  Sub-nets (plane / pour stubs "net<TAB>...") follow their base net's plan.
The plan only shapes the search windows (Router._window); conflicts are judged by the unchanged rules, so the plan
cannot make illegal copper legal.
"""
import json
import numpy as np
import shapely
from shapely.geometry import LineString, Point

SUB = "\t"
DEF = dict(hw=0.35, via_r=0.35, pad_r=0.25, mode="soft", pen=4.0, via_pen=4.0, relax=True, relax_grow=0.5, check=False)


def load(path):
    with open(path) as f:
        P = json.load(f)
    if P.get("format", "pnr-plan/1") != "pnr-plan/1":
        raise ValueError("unknown plan format %r" % P.get("format"))
    return P


class Plan:
    def __init__(self, R, P, log=None):
        if isinstance(P, str):
            P = load(P)
        self.P = P
        self.d = dict(DEF)
        self.d.update(P.get("defaults") or {})
        self.d.update(R.su.get("plan_opts") or {})     # setup "plan_opts": overrides of the plan's defaults
        self.masks = {}           # base net -> (i0, j0, T (NL, h, w) bool, V (h, w) bool, has_vias)
        self.opt = {}             # base net -> dict(mode, pen, via_pen)
        self.relax = 0            # Router._search's retry level for a hard plan: 0 hard, 1 hard on the grown
                                  # corridor, 2 soft
        self.wide = {}            # base net -> grown (T, V), built on first use
        g = R.g
        L = {n: k for k, n in enumerate(g.layers)}
        nskip = 0
        for net, spec in (P.get("nets") or {}).items():
            if net not in g.nets and not any(k.split(SUB)[0] == net for k in R.nets):
                nskip += 1
                continue
            hw0 = float(spec.get("hw", self.d["hw"]))
            geoms = {l: [] for l in range(R.NL)}
            for s in spec.get("stretches", []):
                if s.get("layer") not in L:
                    continue
                pts = [tuple(p) for p in s["pts"]]
                G = LineString(pts) if len(pts) > 1 else Point(pts[0])
                geoms[L[s["layer"]]].append(G.buffer(float(s.get("hw", hw0)), quad_segs=4))
            vz = []
            for v in spec.get("vias", []):
                x, y, r = (v[0], v[1], self.d["via_r"]) if isinstance(v, (list, tuple)) else \
                    (v["x"], v["y"], v.get("r", self.d["via_r"]))
                vz.append(Point(x, y).buffer(float(r), quad_segs=4))
                # a via zone is also track corridor on every layer (the via pad itself)
                for l in range(R.NL):
                    geoms[l].append(Point(x, y).buffer(min(float(r), hw0), quad_segs=4))
            for pid in g.nets.get(net, []):
                p = g.pads[pid]
                for l in p["layers"]:
                    geoms[l].append(p["poly"].buffer(self.d["pad_r"], quad_segs=4))
            allg = [G for l in geoms for G in geoms[l]] + vz
            if not allg:
                continue
            x0, y0, x1, y1 = shapely.union_all(allg).bounds
            mg = 2 * R.step + float(self.d.get("relax_grow", 0.0))
            i0, j0 = g.ij(x0 - mg, y0 - mg); i1, j1 = g.ij(x1 + mg, y1 + mg)
            i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(i1, R.ni - 1), min(j1, R.nj - 1)
            X = g.X[i0:i1 + 1, j0:j1 + 1]; Y = g.Y[i0:i1 + 1, j0:j1 + 1]
            T = np.zeros((R.NL, i1 - i0 + 1, j1 - j0 + 1), bool)
            for l in range(R.NL):
                if geoms[l]:
                    T[l] = shapely.contains_xy(shapely.union_all(geoms[l]), X, Y)
            V = shapely.contains_xy(shapely.union_all(vz), X, Y) if vz else np.zeros(X.shape, bool)
            self.masks[net] = (i0, j0, T, V, bool(vz))
            self.opt[net] = dict(mode=spec.get("mode", self.d["mode"]), pen=float(spec.get("pen", self.d["pen"])),
                                 via_pen=float(spec.get("via_pen", self.d["via_pen"])))
        self.step = R.step
        self.dropped = []
        if self.d.get("check"):
            self._check(R)
        if log:
            log("plan: %d planned nets (%d not on the board, %d dropped as unrealisable %s), mode %s, hw %.2f, "
                "planner %s" % (len(self.masks), nskip, len(self.dropped), self.dropped[:20], self.d["mode"],
                                self.d["hw"], P.get("planner", "?")))

    def _check(self, R):
        """route each planned signal net alone inside its corridor (hard, no retry); unplan the ones that fail."""
        saved = {b: dict(o) for b, o in self.opt.items()}
        relax0 = self.d.get("relax", True)
        self.d["relax"] = False
        for o in self.opt.values():
            o["mode"] = "hard"
        bad = set()
        for k in R.order():
            b = k.split(SUB)[0]
            if b not in self.masks or k in R.viaterm or b in bad:
                continue
            ok = R.route_net(k, 0.5)
            R.rip(k)                   # rip also forgets the paths: the router state is as before
            if not ok:
                bad.add(b)
        self.d["relax"] = relax0
        for b, o in saved.items():
            self.opt[b] = o
        for b in sorted(bad):
            del self.masks[b]; del self.opt[b]
        self.dropped = sorted(bad)

    def has(self, net):
        return net.split(SUB)[0] in self.masks

    def hard(self, net):
        b = net.split(SUB)[0]
        return b in self.masks and self.opt[b]["mode"] == "hard" and bool(self.d.get("relax", True))

    def win(self, net, i0, i1, j0, j1):
        b = net.split(SUB)[0]
        a0, b0, T, V, _ = self.masks[b]
        if self.relax == 1:
            if b not in self.wide:
                from scipy.ndimage import binary_dilation
                r = int(round(float(self.d.get("relax_grow", 0.5)) / self.step))
                yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
                disk = yy * yy + xx * xx <= r * r
                self.wide[b] = (np.stack([binary_dilation(t, disk) for t in T]), binary_dilation(V, disk))
            T, V = self.wide[b]
        H, W = i1 - i0 + 1, j1 - j0 + 1
        tm = np.zeros((T.shape[0], H, W), bool); vm = np.zeros((H, W), bool)
        r0, r1 = max(i0, a0), min(i1, a0 + T.shape[1] - 1); c0, c1 = max(j0, b0), min(j1, b0 + T.shape[2] - 1)
        if r0 <= r1 and c0 <= c1:
            tm[:, r0 - i0:r1 - i0 + 1, c0 - j0:c1 - j0 + 1] = T[:, r0 - a0:r1 - a0 + 1, c0 - b0:c1 - b0 + 1]
            vm[r0 - i0:r1 - i0 + 1, c0 - j0:c1 - j0 + 1] = V[r0 - a0:r1 - a0 + 1, c0 - b0:c1 - b0 + 1]
        return tm, vm

    def tracks(self, net, i0, i1, j0, j1, cost):
        """shape the track maps of one search window: (cost, corridor block mask or None).  The router ORs the
        block mask into its blocked map after the via maps are built (the corridor is not an obstacle for a via's
        footprint) and keeps the window's source / target cells open."""
        if not self.has(net):
            return cost, None
        tm, _ = self.win(net, i0, i1, j0, j1)
        o = self.opt[net.split(SUB)[0]]
        if o["mode"] == "hard" and self.relax < 2:
            return cost, ~tm
        return cost * np.where(tm, 1.0, 1.0 + o["pen"]).astype(cost.dtype), None

    def vias(self, net, i0, i1, j0, j1, vo, vcost):
        if not self.has(net):
            return vo, vcost
        _, vm = self.win(net, i0, i1, j0, j1)
        o = self.opt[net.split(SUB)[0]]
        if o["mode"] == "hard" and self.relax < 2:
            return vo & vm, vcost
        return vo, vcost * np.where(vm, 1.0, 1.0 + o["via_pen"]).astype(vcost.dtype)
