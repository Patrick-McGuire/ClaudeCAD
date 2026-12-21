"""flow.py <board_id> <out_dir> [--seed N] [--iters N] [--finish-min M] [--setup setup.json] [--deterministic]

Usually run through `python -m pnr route` (pnr/__main__.py), which prepares the board in the workspace (pnr/paths.py)
first.  Routing-only job for one board (the board's own placement):
  copy the frozen snapshot -> strip tracks/vias/fills -> route (negotiation + windowed finisher) -> export ->
  apply + zone refill (KiCad) -> KiCad DRC with schematic parity -> summary.json

Writes into out_dir (the runner passes <out>.tmp and renames on success):
  board/            the routed KiCad project (stripped copy + tool copper + refilled zones)
  state.pkl         router state (paths/vias), route.json (exact copper), drc.json, log.txt, summary.json
"legal" = KiCad DRC 0 errors, 0 unconnected, and no schematic-parity issue beyond those of the human board itself
(value/footprint mismatches in the human design are not routing faults).

Deterministic mode (--deterministic or setup "deterministic": true; pnr/determ.py): every time budget runs on a
virtual work clock, and the job runs under PYTHONHASHSEED=0 (re-launched if the environment does not set it; the
runner should pass env {"PYTHONHASHSEED": "0"}), so the same board + seed + setup gives the same copper.
"""
import sys, os, re, json, time, shutil, subprocess, pickle, collections, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402


def det_requested(argv):
    """deterministic mode asked for: --deterministic, or the setup's "deterministic" key."""
    if "--deterministic" in argv:
        return True
    try:
        if "--setup" in argv:
            fn = argv[argv.index("--setup") + 1]
        else:
            fn = paths.setup_json(argv[1])
        return bool(json.load(open(fn)).get("deterministic", False))
    except (OSError, IndexError, ValueError):
        return False


if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0" and det_requested(sys.argv):
    # str hashes (the order of sets / dicts of net names) are randomised per process: run the job itself under a
    # fixed hash seed, as a child (the runner's pid and kill-tree keep working), before the heavy imports
    sys.exit(subprocess.run([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")).returncode)

import numpy as np  # noqa: E402
import copy  # noqa: E402
try:
    KICAD = paths.kicad_bin()
except RuntimeError:          # no KiCad: the pure-Python stages still import; KiCad steps fail when called
    KICAD = None
MAX_NEW_FIX = 6          # KiCad feedback: at most this many new pad fixes (pour stubs, spoke stubs) per round
from router import Router, SUB  # noqa: E402
import determ  # noqa: E402
import finisher, export, geomcheck, pull, compute  # noqa: E402


PAIR_AUTO_MM = 20.0     # I144: pair_mode "auto" merges pairs whose couple chain is at least this long


def plane_referenced(su):
    """I144: every routing layer has a plane layer (role "plane:...") next to it in the stack."""
    L = list(su.get("layers") or [])
    roles = su.get("roles") or {}
    rl = [l for l in L if roles.get(l) == "route"]
    if not rl:
        return False
    pl = lambda k: 0 <= k < len(L) and str(roles.get(L[k], "")).startswith("plane:")
    return all(pl(L.index(l) - 1) or pl(L.index(l) + 1) for l in rl)


def kpy(args, log):
    r = subprocess.run([paths.kicad_python()] + args, capture_output=True, text=True)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "memory leak" not in l and "image handler" not in l)
    log(out.strip())
    if r.returncode:
        raise RuntimeError("kicad python failed: %s" % args[0])


def drc(pcb, out_json):
    subprocess.run([paths.kicad_cli(), "pcb", "drc", "--schematic-parity", "--format", "json",
                    "--severity-error", "--severity-warning", "-o", out_json, pcb], capture_output=True, text=True)
    return json.load(open(out_json))


def parity_key(p):
    return (p.get("type"), p.get("description"))


def vkey(v):
    """identity of a DRC violation independent of the routing: its type and the descriptions of its items.
    copper_edge_clearance: KiCad names whichever Edge.Cuts primitive is nearest (arc vs segment of the same outline),
    and that choice can change with the surrounding copper, so the edge item is left out of the identity; the copper
    item (pad / footprint polygon / track with its net) still has to match the human board exactly."""
    items = v["items"]
    if v["type"] == "copper_edge_clearance":
        kept = [i for i in items if not i["description"].endswith("on Edge.Cuts")]
        if kept:
            items = kept
    return (v["type"], tuple(sorted(i["description"] for i in items)))


def summarize_drc(d, human=None):
    """errors that already exist identically in the human board (courtyard overlaps, footprint issues...) are not
    routing faults: they are counted apart as preexisting and do not make the routed board illegal."""
    hv = collections.Counter(vkey(v) for v in (human or {}).get("violations", []) if v["severity"] == "error")
    errs, pre = [], 0
    for v in d["violations"]:
        if v["severity"] != "error":
            continue
        k = vkey(v)
        if hv[k] > 0:
            hv[k] -= 1; pre += 1
        else:
            errs.append(v)
    err = collections.Counter(v["type"] for v in errs)
    warn = collections.Counter(v["type"] for v in d["violations"] if v["severity"] == "warning")
    par = d.get("schematic_parity", [])
    hpar = collections.Counter(parity_key(p) for p in (human or {}).get("schematic_parity", []))
    new_par = []
    for p in par:
        k = parity_key(p)
        if hpar[k] > 0:
            hpar[k] -= 1
        else:
            new_par.append(p)
    return dict(errors=sum(err.values()), errors_by_type=dict(err), errors_preexisting=pre, warnings_by_type=dict(warn),
                unconnected=len(d["unconnected_items"]), parity=len(par), parity_new=len(new_par),
                parity_new_items=[p["description"] for p in new_par][:20],
                legal=sum(err.values()) == 0 and len(d["unconnected_items"]) == 0 and not new_par)


def export_route(R, no_pull, log):
    """exact copper (as main()'s exported()): broken plane / pour stubs rerouted, grid export, pull-tight."""
    for n in list(R.viaterm):
        if n in R.stitch or n not in R.nets or not R.paths.get(n):
            continue
        pc = set(map(tuple, R.paths[n]))
        ft = {c for L, I, J, _ in R.full_term.get(n, []) for c in zip(L.tolist(), I.tolist(), J.tolist())}
        ok = bool(R.vias.get(n)) and bool(pc & ft) and finisher.connected(R, n) and \
            len(finisher.components(R, pc | ft, R.vias.get(n, []))) == 1
        if not ok:
            log("  broken stub %s: rerouted" % n.replace("\t", " "))
            R.rip(n); R.route_net(n, 20.0)
    rt = export.export(R)
    if not no_pull:
        pull.pull(R, rt, log=log)
    return rt


ISL_W = 10000                   # I143: one newly stranded pour group outweighs any router-cell / violation count


def pour_unconnected(R, route):
    """I143: predicted unconnected pour groups (fill model, res 0.05) summed over the setup's pour + plane nets on the
    exported copper; 0 when the board has none.  Not charged to the virtual clock: it is a guard that only changes a
    decision when a step strands a group (boards where it never fires keep their exact budget timeline)."""
    zn = set(R.su.get("pour_nets", {})) | set(R.su.get("planes", {}))
    if not zn:
        return 0
    import fillmodel
    m = getattr(R, "_fillmodel", None)
    if m is None:
        m = R._fillmodel = fillmodel.FillModel(R.g.bd)
    fr = fillmodel.predict_route(R.g.bd, route, R.su, res=0.05, model=m)
    return sum(r.unconnected for n, r in fr.nets.items() if n in zn)


def exact_loop(R, seed, finish_min, no_pull, log):
    """main()'s geomcheck loop as a function: exact violations get history cost, their nets are rerouted and
    re-finished; never ends worse than the best step.  Returns (route, router cells, bad nets).
    I143 (setup "island_guard", default on): a step whose exported copper strands a pour group that the loop's entry
    copper had connected scores ISL_W per new group, so it is never kept over a step without it (test board U: the step
    that cleared the last +3.3V / +1V8 violation sealed a GND island with no via site under it); the residue goes to
    the pour-guarded exact stages (exactroute / crossfix accept nothing that grows the predicted unconnected)."""
    bad, cells = R.conflicts()
    gbest = None
    route = None
    worse = 0                   # consecutive steps worse than the best one
    guard = bool(R.su.get("island_guard", True))
    unc0 = None
    for gk in range(6):
        route = export_route(R, no_pull, log)
        viol = geomcheck.check(R, route)
        score = cells * 10 + len(viol)
        if guard:
            unc = pour_unconnected(R, route)
            if unc0 is None:
                unc0 = unc
            elif unc > unc0:
                log("geomcheck %d: island guard: predicted pour unconnected %d > %d at entry" % (gk, unc, unc0))
            score += ISL_W * max(0, unc - unc0)
        if gbest is None or score < gbest[0]:
            gbest = (score, R.state(), route)
            worse = 0
        elif score > gbest[0]:
            R.load_state(gbest[1]); route = gbest[2]; bad, cells = R.conflicts()
            log("geomcheck %d: worse (%d > %d), restored best" % (gk, score, gbest[0]))
            viol = geomcheck.check(R, route)
            if not viol:
                break
            worse += 1
            if worse >= int(getattr(R, "big_worse", 2)) and getattr(R, "big", False):
                # I134 big board stuck in negotiation (pnr/bigboard.py): two repairs in a row worse than the best
                # step - stop here on the best step (test board V: all 10 repair steps of two loops were worse, 22 min).
                # I137: one worse step after the post-stage caps (bigboard.post_budgets; test board R: every step after
                # the first of 3 loops was worse, ~150 s of finisher + pull each)
                log("geomcheck %d: big board, %d step(s) in a row worse: stop on the best step" % (gk, worse))
                break
        if not viol:
            break
        log("geomcheck %d: %d exact violations (router %d), e.g. %s" % (gk, len(viol), cells, viol[:3]))
        if getattr(R, "big_norepair", False) and getattr(R, "big", False):
            # I137 big board: no lattice repair step (test board R: each rip + reroute + 200 s finisher step ended worse
            # than the step before it, ~240 s wall each with the two exports; the exact residue goes to the
            # compact / exact post-stages, which took 42 -> 10 there)
            log("geomcheck %d: big board, no repair step" % gk)
            break
        touched = set()
        for (na, nb, layer, x, y, gap) in viol:
            l = R.g.lidx.get(layer, -1)
            i, j = R.g.ij(x, y)
            rr = 3
            for ll in ([l] if l >= 0 else list(range(R.NL))):
                R.hist[ll, max(i - rr, 0):i + rr + 1, max(j - rr, 0):j + rr + 1] += 8.0
            for nn in (na, nb):
                if not nn or nn.startswith("<"):
                    continue
                for sub in [k for k in R.nets if k.split("\t")[0] == nn]:
                    if any(abs(c[1] - i) <= 6 and abs(c[2] - j) <= 6 for c in R.paths.get(sub, [])) or \
                            any(abs(v[0] - i) <= 6 and abs(v[1] - j) <= 6 for v in R.vias.get(sub, [])):
                        touched.add(sub)
        for sub in (sorted(touched) if determ.ON else touched):
            R.rip(sub); R.route_net(sub, 20.0)
        bad, cells = finisher.finish(R, max(2.0, finish_min / 6), seed=seed + 101 + gk, log=log)
    else:
        # all steps used: the last repair + finisher was never judged, and `route` is the best step's export, not the
        # router state.  Judge it; keep it only when it is not worse (test board AB: 259 -> 699 -> 1292 -> 1874 router cells
        # through the spoke rounds, each starting from an unjudged last step)
        bad, cells = R.conflicts()
        route = export_route(R, no_pull, log)
        viol = geomcheck.check(R, route)
        score = cells * 10 + len(viol)
        if guard and unc0 is not None:
            unc = pour_unconnected(R, route)
            if unc > unc0:
                log("geomcheck end: island guard: predicted pour unconnected %d > %d at entry" % (unc, unc0))
            score += ISL_W * max(0, unc - unc0)
        if gbest is not None and score > gbest[0]:
            R.load_state(gbest[1]); route = gbest[2]
            log("geomcheck end: last step worse (%d > %d), restored best" % (score, gbest[0]))
    bad, cells = R.conflicts()
    return route, cells, bad


def human_starved(human):
    """{(ref, num): count} of the human board's starved_thermal errors (runs/human/<board>/drc.json), the allowance
    summarize_drc grants per pad (it excuses identical (type, items) reports one for one; the items are the zone and
    the pad, not the layer)."""
    out = collections.Counter()
    for v in (human or {}).get("violations", []):
        if v["severity"] != "error" or v["type"] != "starved_thermal":
            continue
        for it in v["items"]:
            m = re.search(r"[Pp]ad (\S+) \[.*\] of (\S+)", it["description"])
            if m:
                out[(m.group(2), m.group(1))] += 1
    return dict(out)


def xf_ok(R, su, no_pull):
    """exact-first gate: the exported, pulled copper has at most xf_max_viol (default 3) exact violations, the residue
    exactroute + tangle clear in minutes (test board K s1: 2 -> 0 in 27 s).  Larger residues (test board D s0: 10, test board I s0: 11,
    test board M s0: 4) were not cleared in 50-65 min, while the standard path's lattice loops did clear them
    (report 2026-11-21_exact_first.md).  export / pull / geomcheck do not touch the router state.
    Returns (ok, violations)."""
    rt = export.export(R)
    if not no_pull:
        pull.pull(R, rt, log=lambda s_: None)
    nv = len(geomcheck.check(R, rt))
    return nv <= int(su.get("xf_max_viol", 3)), nv


def export_only(R, seed, finish_min, no_pull, log):
    """exact_loop's signature without the geomcheck repair loop (exact-first pipeline): export + pull only; the exact
    defects are left to exactroute / tangle / pourfix, which accept a change only when the exact check passes."""
    route = export_route(R, no_pull, log)
    bad, cells = R.conflicts()
    return route, cells, bad


def exact_first(R, su, seed, finish_min, no_pull, log, human=None):
    """setup "pipeline": "exact_first" (research notes, R4-1; report 2026-11-21_exact_first.md).
    The main finisher has already stopped at its stall hand-off (main()).  Then: export + fill model on the exported
    copper, ONE PGN round on it (kept only if it does not make router cells + predicted stranded groups worse), prune,
    spoke stubs (no geomcheck loop inside), and back to the caller for exactroute + tangle, pourfix and the single
    KiCad round.  No geomcheck repair loop and no outer PGN passes.  Returns as pgn_route."""
    import pgn
    import fillmodel
    import spokefix
    t0 = time.time()
    nets = pgn.zone_nets(R)
    route = export_route(R, no_pull, log)
    fr = fillmodel.predict_route(R.g.bd, route, su, res=0.05)
    if determ.ON:
        determ.charge(determ.FILL_S)
    bad, cells = R.conflicts()
    nst = sum(len(fr.nets[n].stranded) for n in nets if n in fr.nets)
    log("exact-first: hand-off state router %d, predicted stranded %d %s" % (
        cells, nst, {n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets}))
    rec = []
    if nst and su.get("xf_pgn_round", True):
        snap = R.state(); snap_pgn = pgn.save_terms(R)
        _, rec = pgn.run_loop(R, rounds=1, minutes=float(su.get("pgn_finish_min", 4.0)), seed=seed, log=log,
                              t_budget=60 * float(su.get("pgn_budget_min", 20.0)), res0=fr)
        pgn.prune(R, log)
        route2 = export_route(R, no_pull, log)
        fr2 = fillmodel.predict_route(R.g.bd, route2, su, res=0.05)
        if determ.ON:
            determ.charge(determ.FILL_S)
        bad2, cells2 = R.conflicts()
        nst2 = sum(len(fr2.nets[n].stranded) for n in nets if n in fr2.nets)
        if cells2 + nst2 <= cells + nst:
            log("exact-first: PGN round kept: router %d -> %d, stranded %d -> %d" % (cells, cells2, nst, nst2))
            route, fr, bad, cells = route2, fr2, bad2, cells2
        else:
            # back to the hand-off state (its PGN nets included: they are not in R.state())
            log("exact-first: PGN round worse (router %d -> %d, stranded %d -> %d): restored" % (
                cells, cells2, nst, nst2))
            for name in list(R.pgn):
                pgn.remove_pgn(R, name)
            pgn.load_terms(R, snap_pgn)
            R.load_state(snap)
            route = export_route(R, no_pull, log)
            bad, cells = R.conflicts()
    pred = {n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets}
    sinfo = None
    if su.get("pgn_spokes", True):
        allow = human_starved(human) if su.get("spoke_human_allow", True) else None
        route, cells, bad, fr, sinfo = spokefix.run(R, su, route, fr, seed, finish_min, no_pull, log, export_only,
                                                    allow=allow)
        pred = {n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets}
        log("exact-first: after spoke stubs, predicted unconnected %s (router %d)" % (pred, cells))
    info = dict(pipeline="exact_first", pgn_rounds=rec, pgn_nets=len(R.pgn), pgn_mm=round(pgn.pgn_len(R), 1),
                predicted=pred, t_pgn=round(time.time() - t0, 1), pgn_terms=pgn.save_terms(R))
    if sinfo is not None:
        info["spokes"] = sinfo
    return route, cells, bad, info


def pgn_route(R, su, seed, finish_min, no_pull, log, human=None):
    """setup "pour_mode": "pgn" (E3): the pour-group connection net loop on the routed grid state (pnr/pgn.py), the
    exact geometry loop, then the fill model on the exported copper; while it still predicts stranded pour groups,
    another short PGN loop (at most 2).  No KiCad here: the caller runs one judging round.
    Returns (route, router cells, bad nets, info dict)."""
    if su.get("pipeline") == "exact_first":
        ok, nv = xf_ok(R, su, no_pull)
        if ok:
            return exact_first(R, su, seed, finish_min, no_pull, log, human=human)
        log("exact-first: %d exact violations > xf_max_viol %d: standard PGN path" % (nv, int(su.get("xf_max_viol",
                                                                                                    3))))
    if su.get("post_mode") == "archive":
        # one objective + keep-best archive + adaptive local search over the post-negotiation moves (pnr/archive.py)
        import archive
        return archive.run(R, su, seed, finish_min, no_pull, log, export_route)
    import pgn
    import fillmodel
    t0 = time.time()
    v0 = determ.now()           # the budget clock (virtual work clock in deterministic mode)
    step_min = float(su.get("pgn_finish_min", 4.0))
    budget = 60 * float(su.get("pgn_budget_min", 20.0))
    res, rec = pgn.run_loop(R, rounds=int(su.get("pgn_rounds", 6)), minutes=step_min, seed=seed, log=log,
                            t_budget=budget)
    pgn.prune(R, log)
    nets = pgn.zone_nets(R)
    pred = None
    for outer in range(3):
        route, cells, bad = exact_loop(R, seed + 50 * outer, finish_min, no_pull, log)
        fr = fillmodel.predict_route(R.g.bd, route, su, res=0.05)
        pred = {n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets}
        log("pgn: exported copper, predicted unconnected %s (router %d)" % (pred, cells))
        if not sum(pred.values()) or outer == int(su.get("pgn_outer", 3)) - 1 or determ.now() - v0 > 1.5 * budget:
            break
        res, r2 = pgn.run_loop(R, rounds=2, minutes=step_min, seed=seed + 300 + outer, log=log, t_budget=budget / 3,
                               res0=fr)
        rec += r2
        pgn.prune(R, log)
    sinfo = None
    if su.get("pgn_spokes", True):
        # starved thermal reliefs predicted on the exported copper get spoke stubs before the single KiCad round
        # (the legacy flow fixed them from KiCad feedback; pnr/spokefix.py)
        import spokefix
        route, cells, bad, fr, sinfo = spokefix.run(R, su, route, fr, seed, finish_min, no_pull, log, exact_loop)
        pred = {n: fr.nets[n].unconnected for n in sorted(nets) if n in fr.nets}
        log("pgn: after spoke stubs, predicted unconnected %s (router %d)" % (pred, cells))
    info = dict(pgn_rounds=rec, pgn_nets=len(R.pgn), pgn_mm=round(pgn.pgn_len(R), 1), predicted=pred,
                t_pgn=round(time.time() - t0, 1), pgn_terms=pgn.save_terms(R))
    if sinfo is not None:
        info["spokes"] = sinfo
    return route, cells, bad, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--finish-min", type=float, default=30.0)
    ap.add_argument("--setup", default=None)
    ap.add_argument("--no-pull", action="store_true")
    ap.add_argument("--plain", action="store_true", help="plain 8-neighbour search instead of the direction-aware A*")
    ap.add_argument("--deterministic", action="store_true",
                    help="repeatable job: work-based budgets, fixed hash seed (also setup key 'deterministic')")
    a = ap.parse_args()
    su_fn = a.setup or paths.setup_json(a.board)
    su0 = json.load(open(su_fn))
    det = a.deterministic or bool(su0.get("deterministic", False))
    if det:
        determ.enable(su0.get("det_scale", 1.0))
    out = a.out
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a", buffering=1)

    def log(s):
        print(s, flush=True); logf.write(s + "\n")
    t0 = time.time()
    v0 = determ.now()           # the budget clock (virtual work clock in deterministic mode)
    if det:
        log("deterministic mode: virtual work clock, PYTHONHASHSEED=%s" % os.environ.get("PYTHONHASHSEED"))
    man = paths.manifest_entry(a.board)
    src = paths.board_dir(a.board)
    bdir = os.path.join(out, "board")
    if os.path.exists(bdir):
        shutil.rmtree(bdir)
    shutil.copytree(src, bdir)
    pcb = os.path.join(bdir, man["pcb"])
    import importlib.util
    spec = importlib.util.spec_from_file_location("kstrip", os.path.join(HERE, "kicad", "strip.py"))
    ks = importlib.util.module_from_spec(spec); spec.loader.exec_module(ks)
    buf = open(pcb, "rb").read()
    res, nseg, nfill = ks.strip(buf)
    open(pcb, "wb").write(res)
    log("stripped %d copper items, %d fills" % (nseg, nfill))
    bd = json.load(open(paths.extract_json(a.board)))
    # teardrop zones went with the stripped tracks (strip.py): the board model must not keep them as pours
    import setup as setup_mod
    ntd = setup_mod.drop_teardrops(bd)
    if ntd:
        log("teardrop zones: %d removed (stripped with the human tracks / vias)" % ntd)
    if su0.get("mixed_planes"):
        # opt-in: a routing inner layer that is mostly one net's pour also counts as that net's plane layer
        su0 = setup_mod.mixed_planes(bd, su0, log=log)
    su = su0
    t1 = time.time()
    # R7-3 (setup "realise": "gridless_relaxed", pnr/relaxed.py): the lattice stages run on a setup whose clearances
    # are lowered by relax_mm; the exact realisation then rebuilds every signal net at the true rules
    su_true = None
    if su0.get("realise") == "gridless_relaxed":
        import relaxed
        su_true = relaxed.true_setup(su0)
        su = relaxed.relax_setup(su0, su0.get("relax_mm", 0.1))
        log("realise gridless_relaxed: lattice stages at clearance %.3f (relax %.3f mm), realisation at %.3f" % (
            su["clearance"], float(su0.get("relax_mm", 0.1)), su_true["clearance"]))
    # merged differential pairs (pnr/diffpair.py, R5-4): one object in negotiation, split right after it
    # I144 (research notes, not included): pair_mode "auto" (the default) merges the pairs
    # whose couple chain is >= pair_min_mm (default PAIR_AUTO_MM), so their corridors are reserved in negotiation;
    # "merged" = every pair (pair_min_mm default 0), anything else (e.g. "off") = no merged pairs
    pmode = su.get("pair_mode", "auto")
    if pmode == "auto":
        if plane_referenced(su):
            su.setdefault("pair_min_mm", PAIR_AUTO_MM)
        else:
            # no plane layer next to every routing layer (2-layer boards): the merged envelope walls off pour islands
            # there (test board W I144, test board U R5-4), so no pair is merged
            pmode = "off"
            log("pair_mode auto: a routing layer has no plane layer next to it, pairs not merged")
    R = Router(bd, su, log=log, seed=a.seed, pairs=pmode in ("merged", "auto"))
    if a.plain:
        R.mode = "plain"
    t_init = time.time() - t1
    # R7-3 resume (setup "realise_from": a route_relaxed.json of an earlier run with the same setup): skip the lattice
    # stages and realise that relaxed copper
    resume = su_true is not None and su0.get("realise_from")
    if resume:
        log("realise: resuming from %s (lattice stages skipped)" % su0["realise_from"])
    elif su.get("neg_resume"):
        # I137 experiment aid (setup "neg_resume": a state_neg.pkl of an earlier run with the same board + setup, see
        # "neg_save"): skip the negotiation and continue from its end state (copper, PGN nets, history, big flag)
        import pgn
        S = pickle.load(open(su["neg_resume"], "rb"))
        pgn.load_terms(R, S["pgn"])
        R.load_state(S["state"])
        R.hist = S["hist"]
        if S.get("big"):
            R.big, R.big_stall_s = True, S["big_stall_s"]
        if determ.ON:
            determ.charge(S.get("virtual_s", 0.0))
        log("negotiation resumed from %s" % su["neg_resume"])
    elif su.get("pour_mode") == "pgn" and su.get("pgn_in_negotiation", True):
        import pgn
        import bigboard
        nbud = bigboard.NegBudget(R, su, log=log)          # I134 big-board budgets
        pgn.negotiate(R, iters=a.iters, every=int(su.get("pgn_every", 5)), first=int(su.get("pgn_first", 10)),
                      hist_inc=0.5 + 0.1 * (a.seed % 4), log=log, stop=nbud)
        nbud.done(R.conflicts()[1])
        if su.get("neg_save"):
            pickle.dump(dict(state=R.state(), pgn=pgn.save_terms(R), hist=R.hist, big=getattr(R, "big", False),
                             big_stall_s=getattr(R, "big_stall_s", None), virtual_s=determ.now() - v0),
                        open(os.path.join(out, "state_neg.pkl"), "wb"))
    else:
        import bigboard
        nbud = bigboard.NegBudget(R, su, log=log)
        ok = R.run(iters=a.iters, hist_inc=0.5 + 0.1 * (a.seed % 4), stop=nbud)
        nbud.done(R.conflicts()[1])
    pair_info = None
    if R.pairs:
        import diffpair
        pair_info = diffpair.split(R, log)
    t_neg = time.time() - t1 - t_init
    bad, cells = R.conflicts()
    log("negotiation: %d nets %d cells %s %.0fs" % (len(bad), cells, R.stats(), t_neg))
    if cells and not resume:
        def save(R_, c):
            pickle.dump(R_.state(), open(os.path.join(out, "state_best.pkl"), "wb"))
        # exact-first pipeline: stall hand-off after xf_stall_s seconds without a new best (<= 0: full budget),
        # taken only when the exact residue is small enough (xf_ok); otherwise the finisher goes on unchanged
        xf = su.get("pour_mode") == "pgn" and su.get("pipeline") == "exact_first"
        xf_stall = float(su.get("xf_stall_s", 300.0)) if xf else 0.0

        def handoff_ok(R_, best):
            ok, nv = xf_ok(R_, su, a.no_pull)
            log("finisher stall at %d cells: %d exact violations -> %s" % (best, nv, "hand off" if ok else "go on"))
            return ok
        bad, cells = finisher.finish(R, a.finish_min, seed=a.seed + 7, log=log, save=save,
                                     stall_s=xf_stall if xf_stall > 0 else None, on_stall=handoff_ok)
    t_route = time.time() - t1
    if getattr(R, "big", False) and not su_true:
        # I137 big board with conflicts left: capped post-stage budgets, and the finisher's copper as a first
        # best-so-far route.json (grid export, no pull) in case the job timeout ends the run
        import bigboard
        su = bigboard.post_budgets(su, log, R=R)
        json.dump(export.export(R), open(os.path.join(out, "route.json"), "w"))
    hfn = paths.human_drc(a.board)
    human = json.load(open(hfn)) if os.path.exists(hfn) else None
    rj = os.path.join(out, "route.json")
    pristine = open(pcb, "rb").read()          # stripped board, before any tool copper
    rounds = []

    def exported():
        """exact copper: grid export, then the geometric pull-tight / repair pass.  Plane / pour stubs that lost their
        pad or via (grid check: one piece touching the pad and holding the via) are rerouted first."""
        for n in list(R.viaterm):
            if n in R.stitch or n not in R.nets or not R.paths.get(n):
                continue
            pc = set(map(tuple, R.paths[n]))
            ft = {c for L, I, J, _ in R.full_term.get(n, []) for c in zip(L.tolist(), I.tolist(), J.tolist())}
            ok = bool(R.vias.get(n)) and bool(pc & ft) and finisher.connected(R, n) and                 len(finisher.components(R, pc | ft, R.vias.get(n, []))) == 1
            if not ok:
                log("  broken stub %s: rerouted" % n.replace("	", " "))
                R.rip(n); R.route_net(n, 20.0)
        rt = export.export(R)
        if not a.no_pull:
            pull.pull(R, rt, log=log)
        return rt
    best_round = None
    hist_cells = []
    fix_cap = None              # per-round feedback budget; halved each time a round ends worse than the best one
    pgn_info = None
    nrounds = 12
    if su.get("pour_mode") == "pgn":
        # E3: the pour is negotiated with the fill model (pour-group connection nets); KiCad judges once, no
        # feedback rounds (legacy feedback off)
        if resume:
            route, cells, bad, pgn_info = json.load(open(su0["realise_from"])), 0, [], dict(pgn_terms={})
        elif su_true is not None and not su0.get("realise_pgn_route", False):
            # R7-3 default: the relaxed negotiation + finisher copper as it is (the PGN / geomcheck / spoke loops of
            # pgn_route on the relaxed lattice made test board A's true-rule residue worse: 448 -> 799 exact violations)
            import pgn
            contin = None
            if su0.get("realise_contin"):
                # clearance continuation (ideas100 S10, research notes): the
                # clearance is tightened in steps; each step's lattice router is warm-started from the previous
                # copper, PGN nets and history costs, and only the windowed finisher (monotone) repairs the new
                # conflicts; the realisation then starts from the last step's copper
                import relaxed
                contin = []
                # hybrid schedule (opt-in "realise_contin_reneg": true, or one bool per step): a step first
                # renegotiates its conflicting nets (R.run, "realise_contin_iters" iterations at present factor
                # "realise_contin_pf0"), then the finisher; for boards whose warm-start jumps are thousands of cells
                # (test board S, I019 note section 3)
                reneg = su0.get("realise_contin_reneg", False)
                for k_c, d in enumerate(su0["realise_contin"]):
                    Rn = Router(bd, relaxed.relax_setup(su0, d), log=log, seed=a.seed)
                    pgn.load_terms(Rn, pgn.save_terms(R))
                    Rn.load_state(R.state())
                    if Rn.hist.shape == R.hist.shape:
                        Rn.hist = R.hist.copy()
                    b0, c0 = Rn.conflicts()
                    c_now = c0
                    if c0 and (reneg[k_c] if isinstance(reneg, list) else reneg):
                        Rn.run(iters=int(su0.get("realise_contin_iters", 12)),
                               pf0=float(su0.get("realise_contin_pf0", 2.0)),
                               hist_inc=0.5 + 0.1 * (a.seed % 4), todo=set(b0))
                        c_now = Rn.conflicts()[1]
                        log("clearance continuation d=%.3f: renegotiation %d -> %d cells" % (d, c0, c_now))
                    if c_now:
                        finisher.finish(Rn, float(su0.get("realise_contin_min", 15.0)), seed=a.seed + 7 + k_c, log=log)
                    b1, c1 = Rn.conflicts()
                    log("clearance continuation d=%.3f: warm start %d cells -> %d cells" % (d, c0, c1))
                    contin.append(dict(d=d, cells_start=c0, cells=c1))
                    R = Rn
            route = export.export(R)
            bad, cells = R.conflicts()
            pgn_info = dict(pgn_terms=pgn.save_terms(R), relaxed_cells=cells)
            if contin is not None:
                pgn_info["contin"] = contin
        else:
            route, cells, bad, pgn_info = pgn_route(R, su, a.seed, a.finish_min, a.no_pull, log, human=human)
        pickle.dump(dict(R.state(), pgn=pgn_info["pgn_terms"]), open(os.path.join(out, "state.pkl"), "wb"))
        big = getattr(R, "big", False)

        def bigck(route_):
            """I137 big board: the copper so far as route.json before each post-stage, so a run killed by the job
            timeout still leaves its best-so-far copper to judge (the final route.json overwrites it)"""
            if big:
                json.dump(route_, open(rj, "w"))
        bigck(route)
        if su_true is not None:
            # R7-3: exact realisation of the relaxed copper at the true rules (pnr/relaxed.py); every later stage
            # and the judge use the true router.  route_relaxed.json is the relaxed copper
            import relaxed
            json.dump(route, open(os.path.join(out, "route_relaxed.json"), "w"))
            R_rel = R
            R = Router(bd, su_true, log=lambda s_: None, seed=a.seed)
            su = su_true
            route, pgn_info["realise"] = relaxed.realise(R, route, su, log)
            pgn_info["realise"]["relaxed_stats"] = R_rel.stats()
            bad, cells = [], 0
        if su0.get("stop_after") == "lattice":
            # opt-in experiment cut (ideas100 I064b): end after the lattice stages (+ realisation), no post-stages, no
            # KiCad; route_lattice.json is the hand-off copper (judge it apart, e.g. checkpoint.kicad_judge)
            json.dump(route, open(os.path.join(out, "route_lattice.json"), "w"))
            json.dump(su, open(os.path.join(out, "setup_used.json"), "w"), indent=1)
            summ = dict(board=a.board, seed=a.seed, stop_after="lattice", router_conflicts=cells,
                        router_bad_nets=sorted(bad)[:30], stats=R.stats(), nets=len(R.nets), layers=R.g.layers,
                        t_init=round(t_init, 1), t_negotiation=round(t_neg, 1), t_route=round(t_route, 1),
                        t_total=round(time.time() - t0, 1), setup=su_fn,
                        rp_refreshes=getattr(getattr(R_rel if su_true is not None else R, "RP", None), "refreshes", None))
            if determ.ON:
                summ["deterministic"] = dict(virtual_s=round(determ.now() - v0, 1), searches=determ.n_search,
                                             search_cells=determ.n_cells)
            json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
            log("DONE %s stop_after lattice: router %d, %s  %.0fs" % (a.board, cells, R.stats(), time.time() - t0))
            return
        if su.get("compact_post"):
            # opt-in LP compaction post-stage (ideas100 I021, pnr/compact.py): every exact-violation cluster is
            # legalised in place (topology kept, fixed segment directions, jogs on stall); a cluster's result is kept
            # only when its exact count drops with no new crossing and no lost island.  route_pre_compact.json is the
            # copper before it (research notes, not included)
            import compact
            json.dump(route, open(os.path.join(out, "route_pre_compact.json"), "w"))
            new, cinfo = compact.post_stage(
                R, route, budget_s=float(su.get("compact_post_s", 1800.0)),
                cluster_s=float(su.get("compact_cluster_s", 120.0)), log=log)
            route = dict(route, segments=new["segments"], vias=new["vias"])
            cl = cinfo.get("clusters", [])
            pgn_info["compact_post"] = dict(
                viol_before=int(cinfo["viol_before"]), viol_after=int(cinfo["viol_after"]),
                clusters=len(cl), accepted=sum(1 for c in cl if c.get("accepted")), time_s=float(cinfo["time_s"]))
            log("compact post-stage: %d -> %d exact violations, %d of %d clusters accepted (%.0fs)" % (
                pgn_info["compact_post"]["viol_before"], pgn_info["compact_post"]["viol_after"],
                pgn_info["compact_post"]["accepted"], len(cl), cinfo["time_s"]))
        bigck(route)
        if su.get("pour_movable"):
            # elastic pour copper (pnr/pourmove.py, R5-1): drop redundant pour stubs / vias, move pour copper in
            # exact violation; replan then also accepts moves with exact violations already in its window
            import pourmove
            route, pgn_info["pour_move"] = pourmove.stage(R, route, su, log, out)
        bigck(route)
        if su.get("exact_fix"):
            # exact gridless reroute of the nets / net pairs still in exact violation (pnr/exactroute.py), on the
            # exported copper; state.pkl stays the lattice state, route_pre_exact.json is the copper before it
            import exactroute
            json.dump(route, open(os.path.join(out, "route_pre_exact.json"), "w"))
            route, xinfo = exactroute.run(R, route, su, log)
            pgn_info["exact_fix"] = xinfo
        bigck(route)
        if su.get("cross_fix"):
            # crossing resolver (pnr/crossfix.py): one net of a remaining crossing goes around / under the other,
            # through pour copper that moves, with the board's own edge rule
            import crossfix
            route, pgn_info["cross_fix"] = crossfix.run(R, route, su, log)
        bigck(route)
        if su.get("pour_fix"):
            # exact own-net joins for the pour groups still stranded on the final copper (pnr/pourfix.py); nothing
            # else moves.  route_pre_pourfix.json is the copper before it
            import pourfix
            json.dump(route, open(os.path.join(out, "route_pre_pourfix.json"), "w"))
            route, pinfo = pourfix.run(R, route, su, log)
            pgn_info["pour_fix"] = pinfo
        bigck(route)
        if su.get("replan"):
            # local re-plan (pnr/replan.py): signal nets yield to the pour groups pourfix cannot join
            import replan
            route, pgn_info["replan"] = replan.stage(R, route, su, log, out)
        bigck(route)
        if su.get("unrouted_fix"):
            # signal connections never completed (pnr/unrouted.py, R5-3): exact join, else blockers yield
            import unrouted
            route, pgn_info["unrouted"] = unrouted.stage(R, route, su, log, out)
        bigck(route)
        if su.get("spoke_exact"):
            # KiCad's exact starved-thermal rule on the final copper (pnr/spokefix.exact_stage): own-net stubs for the
            # pads starved on more layers than the human board; nothing else moves
            import spokefix
            json.dump(route, open(os.path.join(out, "route_pre_spokex.json"), "w"))
            route, pgn_info["spoke_exact"] = spokefix.exact_stage(R, route, su, log, allow=human_starved(human))
        bigck(route)
        pre_clean = None
        if su.get("cleanup"):
            # post-legal copper cleanup (pnr/cleanup.py, round 8 Q1 + Q4): dangling stubs, fold-backs, acute corners,
            # via hops; nothing else moves.  route_pre_cleanup.json is the copper before it.  Last stage.
            import cleanup
            pre_clean = route
            json.dump(route, open(os.path.join(out, "route_pre_cleanup.json"), "w"))
            route, pgn_info["cleanup"] = cleanup.run(R, route, su, log)
        if su.get("pair_ribbon"):
            # post-legal differential-pair ribbons (pnr/ribbon.py, round 8 Q3): each pair re-routed as one coupled
            # ribbon, every other net frozen, keep-best per pair.  Keep-best below falls back to the copper before it.
            import ribbon
            pre_clean = route
            json.dump(route, open(os.path.join(out, "route_pre_ribbon.json"), "w"))
            route, pgn_info["pair_ribbon"] = ribbon.run(R, route, su, log)
        json.dump(route, open(rj, "w"))
        open(pcb, "wb").write(pristine)
        kpy([os.path.join(HERE, "kicad", "apply.py"), pcb, rj, pcb], log)
        d = drc(pcb, os.path.join(out, "drc.json"))
        sd = summarize_drc(d, human)
        if pre_clean is not None and not sd["legal"] and pre_clean is not route:
            # keep-best: KiCad judges the copper before the cleanup too (only when the cleaned board is not legal)
            json.dump(pre_clean, open(rj, "w"))
            open(pcb, "wb").write(pristine)
            kpy([os.path.join(HERE, "kicad", "apply.py"), pcb, rj, pcb], log)
            d0 = drc(pcb, os.path.join(out, "drc.json"))
            sd0 = summarize_drc(d0, human)
            k1 = sd["errors"] + sd["unconnected"] + sd["parity_new"]
            k0 = sd0["errors"] + sd0["unconnected"] + sd0["parity_new"]
            log("cleanup: cleaned board not legal (%d), before cleanup %s (%d)" % (k1, sd0["legal"], k0))
            if sd0["legal"] or k0 < k1:
                d, sd, route = d0, sd0, pre_clean
                pgn_info["cleanup"]["reverted"] = True
            else:
                json.dump(route, open(rj, "w"))
                open(pcb, "wb").write(pristine)
                kpy([os.path.join(HERE, "kicad", "apply.py"), pcb, rj, pcb], log)
                d = drc(pcb, os.path.join(out, "drc.json"))
                sd = summarize_drc(d, human)
        if su.get("cross_fix") and su.get("cross_fix_late", True) and not sd["legal"] and sd["errors"] > 0:
            # I140: late second cross fix on the final copper (after pour fix / replan / spoke / cleanup / ribbon).
            # The first pass runs on earlier copper, where a push plan may not exist yet (test board R PWM2 / PA4).  Only
            # a board KiCad still flags reaches it; the result is applied and judged again and kept only when KiCad's
            # count drops (else the board, route.json and drc.json before it stay).  Own budget "cross_fix_late_min"
            # (default 12 virtual min, not big-board capped): test board R's push fix needs more than the 6-min cap there
            import crossfix
            route_l, linfo = crossfix.run(R, route, su, log, budget_min=float(su.get("cross_fix_late_min", 12.0)))
            pgn_info["cross_fix_late"] = linfo
            if linfo["fixed"]:
                route_l = dict(route, segments=route_l["segments"], vias=route_l["vias"])
                pcb_prev = open(pcb, "rb").read()
                drc_prev = open(os.path.join(out, "drc.json"), "rb").read()
                json.dump(route, open(os.path.join(out, "route_pre_crosslate.json"), "w"))
                json.dump(route_l, open(rj, "w"))
                open(pcb, "wb").write(pristine)
                kpy([os.path.join(HERE, "kicad", "apply.py"), pcb, rj, pcb], log)
                dl = drc(pcb, os.path.join(out, "drc.json"))
                sdl = summarize_drc(dl, human)
                k0 = sd["errors"] + sd["unconnected"] + sd["parity_new"]
                kl = sdl["errors"] + sdl["unconnected"] + sdl["parity_new"]
                log("late cross fix: KiCad %d -> %d (legal %s)" % (k0, kl, sdl["legal"]))
                if sdl["legal"] or kl < k0:
                    d, sd, route = dl, sdl, route_l
                    linfo["kept"] = True
                else:
                    json.dump(route, open(rj, "w"))
                    open(pcb, "wb").write(pcb_prev)
                    open(os.path.join(out, "drc.json"), "wb").write(drc_prev)
                    linfo["kept"] = False
        rounds.append(dict(router=cells, errors=sd["errors_by_type"], unconnected=sd["unconnected"]))
        log("KiCad round 0 (pgn, single): router %d, errors %s, unconnected %d, parity_new %d" % (
            cells, sd["errors_by_type"], sd["unconnected"], sd["parity_new"]))
        nrounds = 0
    for rnd in range(nrounds):
        # exact geometry first: every violation found in the exported copper is blocked for its net and re-finished
        gbest = None
        for gk in range(6):
            route = exported()
            viol = geomcheck.check(R, route)
            score = cells * 10 + len(viol)
            if gbest is None or score < gbest[0]:
                gbest = (score, R.state(), route)
            elif score > gbest[0]:
                # this feedback step made things worse: back to the best state, stop
                # restore the best state and try again (next step uses another seed); never end worse than best
                R.load_state(gbest[1]); route = gbest[2]; bad, cells = R.conflicts()
                log("geomcheck %d: worse (%d > %d), restored best" % (gk, score, gbest[0]))
                viol = geomcheck.check(R, route)
                if not viol:
                    break
            if not viol:
                break
            log("geomcheck %d: %d exact violations (router %d), e.g. %s" % (gk, len(viol), cells, viol[:3]))
            # PathFinder-style: a strong history cost at each exact violation (expensive, never forbidden, so pads
            # stay reachable), then the involved nets are rerouted at once
            touched = set()
            for (na, nb, layer, x, y, gap) in viol:
                l = R.g.lidx.get(layer, -1)
                i, j = R.g.ij(x, y)
                rr = 3
                ls = [l] if l >= 0 else list(range(R.NL))
                for ll in ls:
                    R.hist[ll, max(i - rr, 0):i + rr + 1, max(j - rr, 0):j + rr + 1] += 8.0
                for nn in (na, nb):
                    if not nn or nn.startswith("<"):
                        continue
                    for sub in [k for k in R.nets if k.split("\t")[0] == nn]:
                        if any(abs(c[1] - i) <= 6 and abs(c[2] - j) <= 6 for c in R.paths.get(sub, [])) or                                 any(abs(v[0] - i) <= 6 and abs(v[1] - j) <= 6 for v in R.vias.get(sub, [])):
                            touched.add(sub)
            for sub in (sorted(touched) if determ.ON else touched):
                R.rip(sub); R.route_net(sub, 20.0)
            bad, cells = finisher.finish(R, max(2.0, a.finish_min / 6), seed=a.seed + 101 + gk, log=log)
        else:
            # all steps used: judge the last one too (see exact_loop)
            bad, cells = R.conflicts()
            route = exported()
            score = cells * 10 + len(geomcheck.check(R, route))
            if gbest is not None and score > gbest[0]:
                R.load_state(gbest[1]); route = gbest[2]; bad, cells = R.conflicts()
                log("geomcheck end: last step worse (%d > %d), restored best" % (score, gbest[0]))
        pickle.dump(R.state(), open(os.path.join(out, "state.pkl"), "wb"))
        json.dump(route, open(rj, "w"))
        open(pcb, "wb").write(pristine)
        kpy([os.path.join(HERE, "kicad", "apply.py"), pcb, rj, pcb], log)
        d = drc(pcb, os.path.join(out, "drc.json"))
        if determ.ON:
            determ.charge(determ.KICAD_S)
        sd = summarize_drc(d, human)
        kscore = (0 if sd["legal"] else 1, sd["errors"] + sd["unconnected"] + sd["parity_new"] + cells)
        if best_round is None or kscore < best_round[0]:
            best_round = (kscore, rnd, R.state(), json.load(open(rj)), copy.deepcopy(su), cells, d)
            shutil.copy(os.path.join(out, "drc.json"), os.path.join(out, "drc_best.json"))
            shutil.copy(rj, os.path.join(out, "route_best.json"))
        rounds.append(dict(router=cells, errors=sd["errors_by_type"], unconnected=sd["unconnected"]))
        log("KiCad round %d: router %d, errors %s, unconnected %d, parity_new %d" % (
            rnd, cells, sd["errors_by_type"], sd["unconnected"], sd["parity_new"]))
        # KiCad feedback always gets at least 3 rounds; after that the job's time budget decides
        # a round that set a new best may keep going (slow but steady pour / thermal convergence) up to 10x budget;
        # otherwise the 4x budget; never past 12 rounds or 3 rounds without a new best
        el = determ.now() - v0
        improving = rnd - best_round[1] < 3      # a new best within the last 3 rounds
        if sd["legal"] or rnd >= 2 and (el > a.finish_min * 60 * (15 if improving else 4) or rnd - best_round[1] >= 3):
            break
        # a round worse than the best one: its feedback was too much for the board.  Back to the best round (state,
        # setup, DRC) and redo its feedback with half the budget
        if kscore > best_round[0]:      # strictly worse (an equal round keeps its feedback and goes on)
            fix_cap = max(1, (fix_cap or max(MAX_NEW_FIX, len(best_round[6]["unconnected_items"]) // 3)) // 2)
            log("  round %d worse than round %d: back to it, feedback budget %d" % (rnd, best_round[1], fix_cap))
            tried_fb = set(su.get("pour_fallback", [])) - set(best_round[4].get("pour_fallback", []))
            keep_dr = su.get("dead_rounds", {})          # escalation counters survive the back-off
            keep_ntf = su.get("no_tree_fallback", [])    # ... and so do fallbacks already found harmful
            R.load_state(best_round[2]); su = copy.deepcopy(best_round[4]); d = best_round[6]; cells = best_round[5]
            su["dead_rounds"] = keep_dr
            su["no_tree_fallback"] = sorted(set(su.get("no_tree_fallback", [])) | set(keep_ntf))
            if tried_fb:
                # the whole-net tree fallback made this round worse (dense board): never again for these nets
                su["no_tree_fallback"] = sorted(set(su.get("no_tree_fallback", [])) | tried_fb)
                log("  tree fallback of %s made things worse: off for this job" % ", ".join(sorted(tried_fb)))
            bad, _ = R.conflicts()
        fb_start = set(su.get("pour_fallback", []))
        # KiCad feedback: pads with starved thermal relief get a hard spoke reservation, then re-finish
        starved = set()
        stubs = {tuple(x[:3]): x for x in su.get("spoke_stubs", [])}
        stubs0 = set(stubs)
        # incremental, but scaled: a pour-heavy board with many unconnected pads gets through them in a few rounds
        max_fix = fix_cap if fix_cap is not None else max(MAX_NEW_FIX, len(d["unconnected_items"]) // 3)
        # new fixes this round, max_fix per kind: one shared count let spoke stubs starve the pour pad stubs
        # (test board M: 7 spoke stubs per round, no pour stub ever placed)
        nfs = collections.Counter()
        for v in d["violations"]:
            if v["severity"] == "error" and v["type"] == "starved_thermal":
                mm = re.search(r"layer (\S+); zone min spoke count (\d+); actual (\d+)", v["description"])
                for it in v["items"]:
                    m = re.search(r"[Pp]ad (\S+) \[.*\] of (\S+)", it["description"])
                    if m:
                        starved.add((m.group(2), m.group(1)))
                        if mm:
                            key = (m.group(2), m.group(1), mm.group(1))
                            need = int(mm.group(2)) - int(mm.group(3))
                            zr = [z for z in bd["zones"] if not z.get("rule_area") and mm.group(1) in z["layers"]]
                            reach = max([(z.get("th_gap") or 0.5) + (z.get("min_w") or 0.25) for z in zr] + [0.75]) + 0.1
                            if key not in stubs:
                                if nfs["spoke"] >= max_fix:
                                    continue
                                nfs["spoke"] += 1
                            old = stubs.get(key, [key[0], key[1], key[2], 0, reach])
                            stubs[key] = [key[0], key[1], key[2], old[3] + max(need, 1), reach]
        su["spoke_stubs"] = list(stubs.values())
        # pour / plane islands from KiCad's real fill (unconnected items of a zone net):
        #  * Zone <-> Zone: every fill island of the net holding none of its copper gets a stitch via
        #  * Track / Via of a plane or pour net left dangling: its via landed in a dead island -> every island of the
        #    net that is not its largest on that layer becomes a forbidden via area for the net (v6 plane feedback)
        zn = set(su.get("pour_nets", {})) | set(su.get("planes", {}))
        zone_nets, dead_nets = set(), set()
        for u in d["unconnected_items"]:
            ds = [i["description"] for i in u["items"]]
            m = [re.match(r"(Zone|Track|Via|Pad\b.*?) ?\[(.*?)\]", x) for x in ds]
            nets_ = {mm.group(2) for mm in m if mm}
            if len(nets_) != 1:
                continue
            net = nets_.pop()
            if all(x.startswith("Zone [") for x in ds):
                zone_nets.add(net)
            elif net in zn and all(x.startswith(("Track [", "Via [")) for x in ds):
                dead_nets.add(net)
                # a plane / pour via the fill does not join (no island survives around it, e.g. a sliver removed
                # by island removal): forbid via sites near it for the net, so its stub moves the via
                for it in u["items"]:
                    if it["description"].startswith("Via ["):
                        x_, y_ = it["pos"]["x"], it["pos"]["y"]
                        circ = [[round(x_ + 0.8 * np.cos(t), 4), round(y_ + 0.8 * np.sin(t), 4)] for t in np.linspace(0, 2 * np.pi, 13)[:-1]]
                        vfp = su.setdefault("via_forbid_polys", {}).setdefault(net, [])
                        if circ not in vfp:
                            vfp.append(circ)
                            log("  via of %s at (%.2f, %.2f) not joined by its zone: via sites near it forbidden" % (net, x_, y_))
        # a pour net left with dangling copper round after round (its via-site feedback does not help): escalate to
        # the guarded whole-net tree fallback after 2 rounds
        # (counted over every feedback round a pour net still has unconnected items, kept through back-offs: a back-off
        # returns to an earlier round and would otherwise undo the escalation each time - test board N)
        dc = su.setdefault("dead_rounds", {})
        unc_nets = set()
        for u in d["unconnected_items"]:
            for it in u["items"]:
                mm = re.search(r"\[(.*?)\]", it["description"])
                if mm and mm.group(1) in su.get("pour_nets", {}):
                    unc_nets.add(mm.group(1))
        for net in unc_nets:
            dc[net] = dc.get(net, 0) + 1
            if dc[net] >= 2 and net in su.get("pour_nets", {}) and su.get("pour_tree_fallback", True) and                     net not in su.get("no_tree_fallback", []) and net not in su.get("pour_fallback", []):
                su.setdefault("pour_fallback", []).append(net)
                log("  pour fallback: %s routed as a tree (still unconnected after %d rounds)" % (net, dc[net]))
        isl = sorted(zone_nets | dead_nets)
        su["pour_isl_pads"] = []            # refreshed from this round's fill
        if isl:
            fj = os.path.join(out, "fills.json")
            kpy([os.path.join(HERE, "kicad", "extract.py"), pcb, os.path.join(out, "fills_board.json"), "--fills", fj], log)
            import shapely as _sh
            fills = json.load(open(fj))
            fb_ = json.load(open(os.path.join(out, "fills_board.json")))
            st = su.setdefault("stitches", [])
            vf = su.setdefault("via_forbid_polys", {})
            for net in isl:
                # fill islands of the net (all layers) joined by its vias / PTH pads -> groups; every group other
                # than the one holding the largest island gets a stitch via where one of its islands overlaps a
                # main-group island on another layer
                if net in zone_nets:
                    isls = []
                    for f_ in fills:
                        if f_["net"] == net:
                            for o in f_["polys"]:
                                if len(o["outer"]) >= 3:
                                    isls.append((f_["layer"], _sh.Polygon(o["outer"], o["holes"]).buffer(0)))
                    joins = [_sh.Point(v["x"], v["y"]) for v in fb_["vias"] if v["net"] == net]
                    joins += [_sh.Point(p["x"], p["y"]) for f2 in fb_["fps"].values() for p in f2["pads"] if p["net"] == net and p["kind"] == "pth"]
                    par = list(range(len(isls)))
                    def fnd(a_):
                        while par[a_] != a_:
                            par[a_] = par[par[a_]]; a_ = par[a_]
                        return a_
                    for q in joins:
                        hit = [k for k, (_, P_) in enumerate(isls) if P_.covers(q)]
                        for k in hit[1:]:
                            par[fnd(k)] = fnd(hit[0])
                    if isls:
                        big = max(range(len(isls)), key=lambda k: isls[k][1].area)
                        main = fnd(big)
                        groups = {}
                        for k in range(len(isls)):
                            groups.setdefault(fnd(k), []).append(k)
                        isl_pads = set()        # pads in fill groups cut off from the main pour: never tie targets
                        for gid, ks in groups.items():
                            if gid == main:
                                continue
                            for ref_, f2 in fb_["fps"].items():
                                for p in f2["pads"]:
                                    if p["net"] == net and any(isls[k][1].covers(_sh.Point(p["x"], p["y"])) for k in ks):
                                        isl_pads.add((ref_, p["num"]))
                            done_ = False
                            for k in sorted(ks, key=lambda k: -isls[k][1].area):
                                for m in groups[main]:
                                    if isls[m][0] == isls[k][0]:
                                        continue
                                    ov = isls[k][1].intersection(isls[m][1]).buffer(-0.45)
                                    if ov.is_empty or ov.area < 0.01:
                                        continue
                                    P2 = max(getattr(ov, "geoms", [ov]), key=lambda q: q.area)
                                    key = [net, isls[k][0], [list(c) for c in P2.exterior.coords]]
                                    if key not in st and nfs["island"] < max_fix:
                                        st.append(key); nfs["island"] += 1
                                        log("  stitch via joining a %s island on %s to the main pour (%.1f mm2)" % (net, isls[k][0], isls[k][1].area))
                                    done_ = True
                                    break
                                if done_:
                                    break
                            if not done_ and net in su.get("pour_nets", {}):
                                # no room for a stitch via (a sliver around a pad, or a region walled off on every
                                # layer): the pads in it get via stubs; once they all have one, the group's pad
                                # nearest to a main-group pad gets a tie to it
                                ps_ = {tuple(x) for x in su.get("pour_pad_stub", [])}
                                gp = [(ref_, p) for ref_, f2 in fb_["fps"].items() for p in f2["pads"]
                                      if p["net"] == net and any(isls[k][1].covers(_sh.Point(p["x"], p["y"])) for k in ks)]
                                mp = [(ref_, p) for ref_, f2 in fb_["fps"].items() for p in f2["pads"]
                                      if p["net"] == net and any(isls[m][1].covers(_sh.Point(p["x"], p["y"])) for m in groups[main])]
                                gk_ = {(r_, p["num"]) for r_, p in gp}
                                mp = [(r_, q) for r_, q in mp if (r_, q["num"]) not in gk_]   # a pad in both: not a target
                                if gp and mp and all((r_, p["num"]) in ps_ for r_, p in gp):
                                    tl = su.setdefault("pour_tie", [])
                                    d_, a_, b_ = min((((p["x"] - q["x"]) ** 2 + (p["y"] - q["y"]) ** 2, (r1, p), (r2, q))
                                                      for r1, p in gp for r2, q in mp), key=lambda t: t[0])
                                    ent = [a_[0], a_[1]["num"], b_[0], b_[1]["num"]]
                                    have = {tuple(x) for x in tl}
                                    if tuple(ent) in have or any(tuple(x[:2]) == tuple(ent[:2]) for x in have):
                                        # this group's tie is already there and the group is still cut off: the
                                        # whole-net tree fallback is the last step (guarded by the KiCad back-off)
                                        if su.get("pour_tree_fallback", True) and net not in su.get("no_tree_fallback", [])                                                 and net not in su.get("pour_fallback", []):
                                            su.setdefault("pour_fallback", []).append(net)
                                            log("  pour fallback: %s routed as a tree (walled-off group of %s.%s still cut off)"
                                                % (net, ent[0], ent[1]))
                                    elif nfs["tie"] < max_fix:
                                        tl.append(ent); nfs["tie"] += 1
                                        log("  %s island group walled off (%.1f mm2): tie %s.%s -> %s.%s" % (
                                            net, sum(isls[k][1].area for k in ks), *ent))
                                    continue
                                for ref_, f2 in fb_["fps"].items():
                                    for p in f2["pads"]:
                                        if p["net"] == net and any(isls[k][1].covers(_sh.Point(p["x"], p["y"])) for k in ks):
                                            if (ref_, p["num"]) not in ps_ and nfs["island"] < max_fix:
                                                ps_.add((ref_, p["num"])); nfs["island"] += 1
                                                log("  pad %s.%s in a %s sliver island: via stub" % (ref_, p["num"], net))
                                su["pour_pad_stub"] = sorted(ps_)
                        su["pour_isl_pads"] = sorted(set(map(tuple, su["pour_isl_pads"])) | isl_pads)
                for f in fills:
                    if f["net"] != net or net not in dead_nets:
                        continue
                    polys = [_sh.Polygon(o["outer"], o["holes"]) for o in f["polys"] if len(o["outer"]) >= 3]
                    if not polys:
                        continue
                    big = max(polys, key=lambda q: q.area)
                    for P_, o in zip(polys, [o for o in f["polys"] if len(o["outer"]) >= 3]):
                        if P_ is big:
                            continue
                        vf.setdefault(net, [])
                        if o["outer"] not in vf[net]:
                            vf[net].append(o["outer"])
                if net in dead_nets:
                    log("  dead-island via feedback for %s: %d forbidden areas" % (net, len(vf.get(net, []))))
        # pour nets, escalating per pad: a pad the real fill does not reach gets a via stub; a pad that already had
        # one gets a tie (a track to its nearest same-net pad the fill does reach); a pad whose tie failed too -> the
        # whole net is routed as a tree (last resort: on a 2-layer board that is hundreds of conflicts)
        pn = su.get("pour_nets", {})
        ps = {tuple(x) for x in su.get("pour_pad_stub", [])}
        ps0 = set(ps)                                   # stubs from earlier rounds
        ti = {tuple(x) for x in su.get("pour_tie", [])}
        ti_pads = {x[:2] for x in ti}
        ti0 = set(ti)
        fb = set(su.get("pour_fallback", []))
        pour_fix = 0
        badp = set()
        for u in d["unconnected_items"]:
            for it in u["items"]:
                m = re.search(r"[Pp]ad (\S+) \[(.*?)\] of (\S+)", it["description"])
                if m and m.group(2) in pn and m.group(2) not in fb:
                    key = (m.group(3), m.group(1))
                    badp.add(key)
                    if key in {x[:2] for x in ti0}:
                        # the whole-net tree fallback replaces every stub of a pour net: it legalised test board G
                        # (GND, +3.3V) but made hundreds of conflicts on test board M - so it is guarded: a round it
                        # makes worse backs off and the net goes on setup["no_tree_fallback"]
                        if su.get("pour_tree_fallback", True) and m.group(2) not in su.get("no_tree_fallback", []):
                            if m.group(2) not in fb:
                                log("  pour fallback: %s routed as a tree (tie of %s.%s failed)" % (m.group(2), key[0], key[1]))
                            fb.add(m.group(2))
                    elif key in ps0:
                        ir = {tuple(x) for x in su.get("inring_pads", [])}
                        pid_ = next((k for k, p in enumerate(R.g.pads) if (p["ref"], p["num"]) == key), None)
                        if pid_ in R.midrow and key not in ir:
                            # fine-pitch mid-row pin: its outward lane is too tight for a via - drop inward under
                            # the package body instead (the tie is the next step if that fails too)
                            if nfs["tie"] < max_fix:
                                su.setdefault("inring_pads", []).append(list(key)); nfs["tie"] += 1
                                log("  pour pad %s.%s (fine-pitch) still unjoined after its via stub: inward via" % key)
                        elif key not in ti_pads and nfs["tie"] < max_fix:
                            ti.add(key); nfs["tie"] += 1
                            log("  pour pad %s.%s still unjoined after its via stub: tie to a joined pad" % key)
                    elif key not in ps and nfs["pad"] < max_fix:     # incremental: a dense board absorbs a few fixes per round
                        ps.add(key); nfs["pad"] += 1
                    pour_fix += 1
        su["pour_pad_stub"] = sorted(ps); su["pour_fallback"] = sorted(fb); su["pour_tie"] = sorted(ti)
        su["pour_bad"] = sorted(badp | {x[:2] for x in ti} | {tuple(x) for x in su.get("pour_isl_pads", [])})
        # plane-net pads KiCad reports unconnected: the stub's via does not reach the plane -> forbid via sites
        # around its current via (the stub is rerouted to another site after the rebuild)
        for u in d["unconnected_items"]:
            for it in u["items"]:
                m = re.search(r"[Pp]ad (\S+) \[(.*?)\] of (\S+)", it["description"])
                if not m or m.group(2) not in su.get("planes", {}):
                    continue
                key = "%s.%s." % (m.group(3), m.group(1))
                for k_ in R.nets:
                    if k_.split("\t")[0] == m.group(2) and k_.split("\t")[-1].startswith(key) and R.vias.get(k_):
                        vi, vj = R.vias[k_][0]
                        x_, y_ = R.g.xy(vi, vj)
                        circ = [[round(x_ + 0.6 * np.cos(t), 4), round(y_ + 0.6 * np.sin(t), 4)] for t in np.linspace(0, 2 * np.pi, 13)[:-1]]
                        vfp = su.setdefault("via_forbid_polys", {}).setdefault(m.group(2), [])
                        if circ not in vfp:
                            vfp.append(circ); dead_nets.add(m.group(2)); pour_fix += 1
                            log("  plane pad %s.%s unjoined: its via site (%.2f, %.2f) forbidden" % (m.group(3), m.group(1), x_, y_))
        new_hard = starved - {tuple(k) for k in su.get("thermal_hard", [])}
        if not new_hard and not cells and not starved and not isl and not pour_fix and                 not (set(su.get("pour_fallback", [])) - fb_start):
            break                                   # nothing the router can act on (a new tree fallback is something)
        # starved thermals are fixed with own-net spoke stubs (above); no hard reservations: they wall off other
        # pads' exits (test board L U1.15/16 were pushed into vias inside the QFN body by a neighbour's hard spokes)
        st = R.state(); gb = R.geo_block
        big = getattr(R, "big", False), getattr(R, "big_stall_s", None)
        R = Router(bd, su, log=log, seed=a.seed)
        R.geo_block = gb
        if big[0]:
            R.big, R.big_stall_s = big           # I134: the big-board finisher stall stop stays on
        R.load_state(st)
        for n in [k for k in R.nets if k.split("\t")[0] in dead_nets and k in R.viaterm and R.vias.get(k) and
                  any(R.via_forbid.get(k.split("\t")[0], np.zeros(1, bool))[v] for v in R.vias[k])]:
            R.rip(n)                                    # via now in a forbidden (dead) area
        cells_before = cells
        snap = R.state()                                # before any new feedback copper
        snap_bad, snap_cells = R.conflicts()
        snap_cells -= 10 * len([n for n in R.missing()])   # copper conflicts only (missing new nets are routed below)
        if snap_cells > 0:
            log("  rebuilt router: the kept copper already has %d conflict cells under this round's constraints (%s)"
                % (snap_cells, sorted(n.replace("	", " ") for n in snap_bad if R.paths.get(n))[:6]))
            # new fixed copper (inward / EP vias) or a new tree net conflicts with copper kept from the last round: that
            # is this round's starting point (the finisher clears it; the KiCad back-off judges the result), not a
            # failure of the new fixes
            cells_before = max(cells_before, snap_cells)
        fresh = []
        for n in R.missing() + [k for k in R.spokestub if not R.paths.get(k)]:   # new spoke stubs, anything lost
            fresh.append(n)
            R.rip(n)
            # legal paths only first (a feedback stub must not wreck a clean board); conflicting fallback after
            ok_ = R.route_net(n, 5.0, hard=True)
            if not ok_:
                R.rip(n); ok_ = R.route_net(n, 5.0)
            if not ok_ and n in R.spokestub:
                log("  spoke stub could not be placed: %s" % n.replace("	", " "))
        # a clean board gets the full finisher budget: its new fixes (ties into walled-off pour regions) can only
        # land by pushing other nets aside, which takes negotiation, not a short pass
        bad, cells = finisher.finish(R, a.finish_min / (1 if cells_before == 0 else 3), seed=a.seed + 11 + rnd, log=log)
        # a new fix that found no route at all is simply not there this round (it counts 10 "cells" as missing, but
        # it harms nothing): drop it, so only real conflicts decide whether the round made things worse
        miss_ = [n for n in R.missing() if n in fresh and SUB in n]
        if miss_:
            for n in miss_:
                R.dropped.add(n)
            bad, cells = R.conflicts()
            log("  %d new fixes found no route: dropped this round" % len(miss_))
        fb_added = set(su.get("pour_fallback", [])) - fb_start
        if cells > cells_before and not fb_added:      # a new tree fallback is judged by KiCad (back-off above)
            # the board did not absorb the new fixes (they pushed other nets into conflict): back to the copper before
            # this round and add only the fixes that route legally around it; the rest wait (a missing stub is one
            # unconnected item, a conflicting one is shorts / clearance errors)
            worse_cells = cells
            R.load_state(snap)
            kept, drop = 0, 0
            for n in fresh:
                R.rip(n)
                if R.route_net(n, 5.0, hard=True):
                    kept += 1
                else:
                    R.rip(n)
                    if SUB in n:
                        R.dropped.add(n); drop += 1
            bad, cells = R.conflicts()
            for n in fresh:                             # "hard" is not strictly conflict-free (exits, corridors)
                if SUB in n and n in bad and n not in R.dropped:
                    R.rip(n); R.dropped.add(n); kept -= 1; drop += 1
            bad, cells = R.conflicts()
            log("  feedback round ended worse (router %d > %d): legal fixes only, %d kept, %d dropped -> router %d"
                % (worse_cells, cells_before, kept, drop, cells))
            if cells > cells_before:
                bad, cells = finisher.finish(R, max(2.0, a.finish_min / 6), seed=a.seed + 31 + rnd, log=log)
        hist_cells.append(cells)
        if len(hist_cells) >= 3 and cells > 0 and len(set(hist_cells[-3:])) == 1 and not starved and not isl and not pour_fix:
            log("  router stuck at %d cells for 3 rounds: stop feedback" % cells)
            break
    if best_round is not None and best_round[1] != rnd:
        log("final: restoring best KiCad round %d" % best_round[1])
        R.load_state(best_round[2]); su = best_round[4]
        bad, _ = R.conflicts()
        cells = best_round[5]           # that round's router count (the rebuilt router may hold later feedback stubs)
        shutil.copy(os.path.join(out, "route_best.json"), rj)
        open(pcb, "wb").write(pristine)
        kpy([os.path.join(HERE, "kicad", "apply.py"), pcb, rj, pcb], log)
        d = drc(pcb, os.path.join(out, "drc.json"))
        sd = summarize_drc(d, human)
        pickle.dump(R.state(), open(os.path.join(out, "state.pkl"), "wb"))
    json.dump(su, open(os.path.join(out, "setup_used.json"), "w"), indent=1)
    # measure the tool board exactly like the human one (same extractor, same metrics code)
    try:
        kpy([os.path.join(HERE, "kicad", "extract.py"), pcb, os.path.join(out, "routed.json")], log)
        met = compute.compute(json.load(open(os.path.join(out, "routed.json"))), d, human, su)
        json.dump(met, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    except Exception as e:      # metrics never fail the routing job
        log("metrics failed: %r" % e)
    summ = dict(board=a.board, seed=a.seed, router_conflicts=cells, kicad_rounds=rounds, router_bad_nets=sorted(bad)[:30],
                stats=R.stats(), nets=len(R.nets), plane_stubs=len(R.viaterm), layers=R.g.layers,
                t_init=round(t_init, 1), t_negotiation=round(t_neg, 1), t_route=round(t_route, 1),
                t_total=round(time.time() - t0, 1), drc=sd, legal=sd["legal"], setup=su_fn)
    if pgn_info is not None:
        summ["pgn"] = {k: v for k, v in pgn_info.items() if k != "pgn_terms"}
    if pair_info is not None:
        summ["pairs"] = pair_info
    if determ.ON:
        summ["deterministic"] = dict(virtual_s=round(determ.now() - v0, 1), cpu_s=round(time.process_time(), 1),
                                     searches=determ.n_search, search_cells=determ.n_cells,
                                     hashseed=os.environ.get("PYTHONHASHSEED"))
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    log("DONE %s legal=%s router=%d drc errors=%d %s unconnected=%d parity_new=%d  %.0fs" % (
        a.board, sd["legal"], cells, sd["errors"], sd["errors_by_type"], sd["unconnected"], sd["parity_new"], time.time() - t0))


if __name__ == "__main__":
    main()
