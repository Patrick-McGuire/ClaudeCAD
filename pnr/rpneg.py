"""rpneg.py - return-path cost inside negotiation (ideas100 I064b; opt-in setup key "rp_neg").

setup "rp_neg": true | {"pen": 1.0, "inv": 0.5, "gap": 0.0, "band": 1.5, "refresh": 0, "via_inv": true}

Fast nets = compute.classify classes high-speed / diff-pair / clock-crystal / rf (compute.HS) that are not ground /
power-rail / plane / pour nets (the rpmetric.py definition).  Their
reference = one plane net per board: the ground-class (else largest) plane / pour net with the most fill on the empty
board (fill model, pnr/fillmodel.py, on the router's own lattice, computed once).

Two per-cell costs, added to the A* cell cost of the lattice router (router._window / _search_plain), so negotiation,
the finisher and every lattice reroute see them:
  (a) a fast net pays `pen` per cell on a routing layer where no stack-adjacent layer has reference fill within
      band x w of the cell (empty-board fill, minus the cuts of other nets' current copper there: tracks dilated by
      clearance + default width / 2, vias by via radius + clearance); off-reference runs and plane-gap crossings;
      plus `gap` per cell where the empty board had that reference and other copper cut it (a slot / split crossing)
  (b) every other net (not fast, not the reference) pays `inv` per cell on a layer where it would sit in reference
      fill within band x w_fast + clearance + w / 2 of a fast net's current copper on a stack-adjacent layer (it cuts
      the plane under the fast net), and `inv` x (via diameter / step) per via site whose antipad would cut such fill
      on any layer (via_inv).
The "current copper" maps are refreshed every `refresh` searches (0: every max(64, nets / 2) searches; the counter is
deterministic).  The refresh is wall time only: the deterministic work clock is not charged, so budgets match runs
without the key.
"""
import math, os, sys

import numpy as np
from scipy import ndimage

SUB = "\t"
DEF = dict(pen=1.0, inv=0.5, gap=0.0, band=1.5, refresh=0, via_inv=True)


def _metrics_path():
    p = os.path.dirname(os.path.abspath(__file__))
    if p not in sys.path:
        sys.path.insert(0, p)


class RPCost:
    def __init__(self, R, cfg, log=print):
        _metrics_path()
        import compute
        import fillmodel as fm
        opt = dict(DEF)
        if isinstance(cfg, dict):
            opt.update(cfg)
        self.R = R
        self.pen, self.inv, self.band = float(opt["pen"]), float(opt["inv"]), float(opt["band"])
        self.via_inv = bool(opt["via_inv"])
        self.gap = float(opt["gap"])
        g = R.g
        bd = g.bd
        su = R.su
        self.stack = list(su.get("layers") or [l["name"] for l in bd["layers"]])
        self.rl = list(g.layers)                      # routing layers (router index order)
        classes, _ = compute.classify(bd)
        m = fm.FillModel(bd)
        fr = m.run(fm.Copper(m.B, [], (), []), fm.Raster(g.x0, g.y0, g.step, g.ni, g.nj))
        area = {}
        for (k, l), (i0, j0, w) in fr.zone_fill.items():
            n = fr.zone_net[k]
            area[n] = area.get(n, 0.0) + float(w.sum()) * g.step ** 2
        planes = set((su.get("planes") or {}).keys()) | set((su.get("pour_nets") or {}).keys())
        cand = [n for n in area if area[n] > 0 and (n in planes or {"ground", "power-rail"} & set(classes.get(n, []))
                                                    or area[n] >= 25.0)]
        self.ref = None
        if cand:
            self.ref = max(cand, key=lambda n: ("ground" in classes.get(n, []), area[n], n))
        bigs = {n for n in cand}
        real_nets = sorted({n.split(SUB)[0] for n in R.nets})
        self.fast = sorted(n for n in real_nets if compute.HS & set(classes.get(n, [])) and n not in planes
                           and not {"ground", "power-rail"} & set(classes.get(n, [])) and n not in bigs)
        # static reference fill per stack layer, and its inside distance (mm) for the band erosion
        self.ref_fill = {}
        self.inside = {}
        for a in self.stack:
            f = fr.fill(self.ref, a) if self.ref else np.zeros((g.ni, g.nj), bool)
            if f.any():
                self.ref_fill[a] = f
                self.inside[a] = ndimage.distance_transform_edt(f).astype(np.float32) * g.step
        self.adj = {}
        for l in self.stack:
            k = self.stack.index(l)
            self.adj[l] = [self.stack[q] for q in (k - 1, k + 1) if 0 <= q < len(self.stack)]
        self.wfast = sorted({round(R.width[n], 4) for n in R.nets if n.split(SUB)[0] in self.fast})
        nets = len(R.nets)
        self.every = int(opt["refresh"]) or max(64, nets // 2)
        self.count = 0
        self.off = {}
        self.inv_map = None
        self.vinv = None
        self.refreshes = 0
        log("rp_neg: reference %s (fill %s), %d fast nets (widths %s), pen %.2f inv %.2f band %.1f, refresh every %d "
            "searches; reference layers %s" % (self.ref, round(area.get(self.ref, 0.0), 1) if self.ref else None,
                                               len(self.fast), self.wfast, self.pen, self.inv, self.band, self.every,
                                               sorted(self.ref_fill)))
        if not self.ref or not self.fast:
            self.pen = self.inv = self.gap = 0.0
        self.refresh()

    # ------------------------------------------------------------------ maps
    def _occ(self):
        R = self.R
        g = R.g
        NL = len(self.rl)
        oth = np.zeros((NL, g.ni, g.nj), bool)
        fst = np.zeros((NL, g.ni, g.nj), bool)
        voth = np.zeros((g.ni, g.nj), bool)
        for n in sorted(R.paths):
            real = n.split(SUB)[0]
            if real == self.ref:
                continue
            cells = R.paths.get(n)
            if cells:
                c = np.asarray(cells, np.int64)
                (fst if real in self.fast else oth)[c[:, 0], c[:, 1], c[:, 2]] = True
                if real in self.fast:
                    oth[c[:, 0], c[:, 1], c[:, 2]] = True      # fast copper also cuts the plane under other fast nets
            vv = R.vias.get(n)
            if vv:
                v = np.asarray(vv, np.int64)
                voth[v[:, 0], v[:, 1]] = True
        return oth, fst, voth

    @staticmethod
    def _dist(m, step):
        if not m.any():
            return None
        return ndimage.distance_transform_edt(~m).astype(np.float32) * step

    def refresh(self):
        R = self.R
        g = R.g
        s = g.step
        self.refreshes += 1
        NL = len(self.rl)
        if not self.pen and not self.inv and not self.gap:
            return
        oth, fst, voth = self._occ()
        d_oth = {l: self._dist(oth[k], s) for k, l in enumerate(self.rl)}
        d_v = self._dist(voth, s)
        cw = R.CLR + R.DEFAULT_W / 2
        cv = R.VIA_D / 2 + R.CLR
        # (a) per fast width: off-reference cost per routing layer
        self.off = {}
        for w in self.wfast:
            e = self.band * w
            cov = np.zeros((NL, g.ni, g.nj), bool)
            scov = np.zeros((NL, g.ni, g.nj), bool)        # covered on the empty board (a cut here = a gap)
            for k, l in enumerate(self.rl):
                for a in self.adj[l]:
                    ins = self.inside.get(a)
                    if ins is None:
                        continue
                    f = ins > e
                    scov[k] |= f
                    d = d_oth.get(a)
                    if d is not None:
                        f &= d > cw + e
                    if d_v is not None:
                        f &= d_v > cv + e
                    cov[k] |= f
            off = (self.pen * ~cov).astype(np.float32)
            if self.gap:
                off[scov & ~cov] += self.gap
            self.off[w] = off
        # (b) inverse: other copper in reference fill near a fast net on an adjacent layer
        self.inv_map = None
        self.vinv = None
        if self.inv and fst.any():
            wf = max(self.wfast) if self.wfast else R.DEFAULT_W
            r = self.band * wf + R.CLR + R.DEFAULT_W / 2
            d_f = {l: self._dist(fst[k], s) for k, l in enumerate(self.rl)}
            near = {}
            for a in self.stack:
                f = self.ref_fill.get(a)
                if f is None:
                    continue
                m = np.zeros((g.ni, g.nj), bool)
                for l in self.adj[a]:
                    d = d_f.get(l)
                    if d is not None:
                        m |= d <= r
                near[a] = m & f
            inv = np.zeros((NL, g.ni, g.nj), np.float32)
            for k, a in enumerate(self.rl):
                if a in near:
                    inv[k][near[a]] = self.inv
            self.inv_map = inv
            if self.via_inv and near:
                rv = int(math.ceil((R.VIA_D / 2 + R.CLR) / s))
                anyn = np.zeros((g.ni, g.nj), bool)
                for m in near.values():
                    anyn |= m
                anyn = ndimage.binary_dilation(anyn, iterations=rv) if rv > 0 else anyn
                self.vinv = (self.inv * (R.VIA_D / s) * anyn).astype(np.float32)

    # ------------------------------------------------------------------ the router hook
    def cost(self, net, i0, i1, j0, j1):
        """(cell cost (NL, H, W) or None, via cost (H, W) or None) to add for net in the window."""
        self.count += 1
        if self.count % self.every == 0:
            self.refresh()
        real = net.split(SUB)[0]
        if real == self.ref:
            return None, None
        if real in self.fast:
            o = self.off.get(round(self.R.width[net], 4))
            if o is None and self.off:
                o = self.off[min(self.off, key=lambda w: abs(w - self.R.width[net]))]
            return (o[:, i0:i1 + 1, j0:j1 + 1] if o is not None else None), None
        c = self.inv_map[:, i0:i1 + 1, j0:j1 + 1] if self.inv_map is not None else None
        v = self.vinv[i0:i1 + 1, j0:j1 + 1] if self.vinv is not None else None
        return c, v
