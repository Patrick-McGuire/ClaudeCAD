"""escape.py - area-array (BGA) escape fit, opt-in setup key "array_escape": true.

An inner ball of a fine-pitch area array (BGA) can only leave on another layer: a dog-bone via at the centre of the
four-ball square next to it (the lattice cannot pass a track between two balls at zero slack).  The router has one
via size and puts vias on lattice cell centres, so two setup values decide whether such a via site exists at all:

  * the via: the board's dominant via may not fit between four balls (test board T: 0.6 mm via, 0.8 mm pitch,
    0.35 mm balls: the square centre is 0.391 mm from the ball copper, the via needs 0.3 + 0.15 clearance);
  * the lattice offset: the square centres must be cell centres.  setup.grid_choice takes the residue of
    (coordinate - step / 2) while Grid puts cell centres at grid_off (mod step), so its offset sits half a step
    off the most common pad residue (test board T: balls at x.x0, cells at x.x5; every square centre is 0.07 mm off).

apply(bd, su) returns the setup unchanged when the board has no area array whose inner balls need it, else a copy
with
  * "via": the largest legal via of the board (the human's own vias meeting the rules, then the rule via sizes)
    whose square-centre site keeps the copper clearance and hole clearance to the four balls (with the router's
    lattice margin), if the setup via does not;
  * "grid_off": the offset that puts the array's balls (hence, for an even pitch / step ratio, its square centres)
    on cell centres.
The router calls it before building the lattice; nothing changes for a setup without the key.
"""
import collections
import math

CLR_M = 0.02          # router lattice margin on via clearances (router.CLR_M)


def area_arrays(bd, min_side=4):
    """[(ref, pitch, balls)]: footprints whose copper pads (>= min_side x min_side) sit on a square lattice of one
    pitch with inner balls (not on the bounding ring), all pads round / square of one size."""
    out = []
    for ref, f in sorted(bd["fps"].items()):
        ps = [p for p in f["pads"] if p["kind"] == "smd" and p.get("layers")]
        if len(ps) < min_side * min_side:
            continue
        if len({(round(p["w"], 3), round(p["h"], 3)) for p in ps}) != 1 or abs(ps[0]["w"] - ps[0]["h"]) > 1e-3:
            continue
        xs = sorted({round(p["x"], 3) for p in ps}); ys = sorted({round(p["y"], 3) for p in ps})
        if len(xs) < min_side or len(ys) < min_side:
            continue
        dx = {round(b - a, 3) for a, b in zip(xs, xs[1:])}; dy = {round(b - a, 3) for a, b in zip(ys, ys[1:])}
        if len(dx) != 1 or dx != dy:
            continue
        pitch = dx.pop()
        if pitch > 1.0:
            continue
        out.append((ref, pitch, ps))
    return out


def legal_vias(bd, su):
    """candidate vias, largest first: the human's vias that meet the rules, then the rule via sizes"""
    R = bd.get("rules") or {}

    def ok(vd, vdr):
        return vd > 0 and vdr > 0 and vd >= (R.get("min_via") or 0) - 1e-6 and \
            (vd - vdr) / 2 >= (R.get("min_annular") or 0) - 1e-6 and vdr >= (R.get("min_through_hole") or 0) - 1e-6
    c = collections.Counter((v["d"], v["drill"]) for v in bd["vias"] if v.get("type", 3) in (3, 0))
    cand = [v for v, _ in c.most_common() if ok(*v)]
    cand += [tuple(v) for v in R.get("via_sizes", []) if ok(*v) and tuple(v) not in cand]
    return sorted(set(cand), key=lambda v: (-v[0], -v[1]))


def via_fits(vd, vdr, pitch, ball_r, su):
    """a via of (vd, vdr) at a square centre of the array keeps the router's clearances to the four balls"""
    clr = max([float(su["clearance"])] + [float(c) for c in (su.get("net_clearance") or {}).values()])
    gap = pitch / math.sqrt(2) - ball_r          # square centre to ball copper
    hc = float(su["hole_clearance"]) + 0.005
    need = max(vd / 2 + clr, vdr / 2 + hc) + CLR_M + 0.005
    v2v = max(vd + clr, vdr + float(su.get("hole_to_hole", 0.25)), vdr / 2 + hc + vd / 2) + CLR_M
    return gap >= need and pitch >= v2v


def apply(bd, su, log=print):
    arrs = area_arrays(bd)
    if not arrs:
        return su
    s = float(su["step"])
    out = dict(su)
    for ref, pitch, ps in arrs:
        ball_r = ps[0]["w"] / 2
        vd, vdr = map(float, out["via"])
        if not via_fits(vd, vdr, pitch, ball_r, out):
            fit = [v for v in legal_vias(bd, out) if via_fits(v[0], v[1], pitch, ball_r, out)]
            if fit:
                out["via"] = [fit[0][0], fit[0][1]]
                log("array escape: %s (pitch %.2f): via %.2f/%.2f has no square-centre site, using %.2f/%.2f"
                    % (ref, pitch, vd, vdr, fit[0][0], fit[0][1]))
            else:
                log("array escape: %s (pitch %.2f): no legal via fits a square centre" % (ref, pitch))
    # lattice: one offset for the board, set by the largest array (balls on cell centres, and square centres too
    # when pitch / 2 is a whole number of steps)
    ref, pitch, ps = max(arrs, key=lambda a: len(a[2]))
    half = pitch / 2 / s
    if abs(half - round(half)) < 1e-6:
        x0, y0 = ps[0]["x"], ps[0]["y"]
        off = [round(math.fmod(x0, s) % s, 4), round(math.fmod(y0, s) % s, 4)]
        off = [0.0 if o > s - 1e-4 else o for o in off]
        cur = [float(o) % s for o in out.get("grid_off", [0.0, 0.0])]
        if any(min(abs(a - b), s - abs(a - b)) > 1e-4 for a, b in zip(off, cur)):
            log("array escape: %s balls on the lattice: grid_off %s -> %s" % (ref, out.get("grid_off"), off))
            out["grid_off"] = off
    return out


def align_grid(su, log=print):
    """opt-in setup key "grid_align": true - correct setup.grid_choice's half-step: grid_choice picks the most common
    residue of (pad coordinate - step / 2) mod step, but Grid puts cell centres at grid_off (mod step), so the
    lattice it builds sits half a step off the most common pad centre (measured on all 32 boards: 1.1-14x fewer pad
    centres on cell centres than the shifted lattice; test board T 0.205 vs 0.294).  Shifts grid_off by step / 2."""
    s = float(su["step"])
    off = [round((float(o) + s / 2) % s, 4) for o in su.get("grid_off", [0.0, 0.0])]
    off = [0.0 if o > s - 1e-4 else o for o in off]
    log("grid align: grid_off %s -> %s" % (su.get("grid_off"), off))
    return dict(su, grid_off=off)
