"""checkpoint.py - resume the PGN post-stage chain of a saved run from a stage snapshot (ideas100 A29).

  python checkpoint.py list <run_dir>
  python checkpoint.py resume <run_dir> <out_dir> --from <stage> [--to <stage>] [--set key=json ...] [--kicad]
                       [--seed N]

<run_dir> is a finished flow.py job (e.g. <PNR_WORK>/runs/det/<cfg>/<board>/s0; read only).
flow.py (PGN mode) runs, after the lattice stages, this fixed chain on the exported copper; each stage is gated by a
setup key and several write the copper they start from (the snapshots):

  stage         setup key        snapshot written before the stage (input copper)
  realise       realise          route_relaxed.json         (R7-3: relaxed lattice copper; realise_from also exists)
  compact_post  compact_post     route_pre_compact.json     (I021 LP compaction; a run without it: its
                                                            route_pre_pourmove.json is the same copper)
  pour_movable  pour_movable     route_pre_pourmove.json    (= the lattice hand-off copper when realise is off)
  exact_fix     exact_fix        route_pre_exact.json
  cross_fix     cross_fix        -                          (no snapshot: resume at exact_fix and stop there)
  pour_fix      pour_fix         route_pre_pourfix.json
  replan        replan           route_pre_replan.json
  unrouted_fix  unrouted_fix     route_pre_unrouted.json
  spoke_exact   spoke_exact      route_pre_spokex.json
  cleanup       cleanup          route_pre_cleanup.json
  pair_ribbon   pair_ribbon      route_pre_ribbon.json
  (kicad)       -                route.json                 (the copper KiCad judged)

The post-stages read only the copper and the board / setup (a fresh Router), not the lattice state, so they can be
replayed from any snapshot.  `resume` rebuilds the Router (true setup for realise runs, deterministic clock when the
setup says so), runs the enabled stages from --from (through --to), writes route.json (+ route_<stage>.json after
each stage) and stage times, and with --kicad applies the copper to a stripped copy of the board and runs KiCad DRC
(drc.json, summary.json) like flow.py.  --set overrides setup keys (e.g. --set exact_fix_min=30 or a new stage key
read by a patched stage).  Not resumable: the lattice stages (negotiation, finisher, pgn_route); state.pkl /
state_best.pkl hold the router lattice state after pgn_route / the finisher's best (Router.load_state + pgn.load_terms
can rebuild it, but nothing downstream reads it).  Windows (extract_windows.py) can be cut from any snapshot too:
source "run:<cfg>/<board>/s<seed>:route_pre_exact.json".
"""
import argparse, json, os, pickle, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wb  # noqa: E402
import paths  # noqa: E402

CHAIN = [  # (stage, setup key, snapshot file feeding it)
    ("realise", "realise", "route_relaxed.json"),
    ("compact_post", "compact_post", "route_pre_compact.json"),
    ("pour_movable", "pour_movable", "route_pre_pourmove.json"),
    ("exact_fix", "exact_fix", "route_pre_exact.json"),
    ("cross_fix", "cross_fix", None),
    ("pour_fix", "pour_fix", "route_pre_pourfix.json"),
    ("replan", "replan", "route_pre_replan.json"),
    ("unrouted_fix", "unrouted_fix", "route_pre_unrouted.json"),
    ("spoke_exact", "spoke_exact", "route_pre_spokex.json"),
    ("cleanup", "cleanup", "route_pre_cleanup.json"),
    ("pair_ribbon", "pair_ribbon", "route_pre_ribbon.json"),
]
NAMES = [c[0] for c in CHAIN]


def board_of(run_dir):
    return os.path.basename(os.path.dirname(os.path.abspath(run_dir)))


def do_list(run_dir):
    su = json.load(open(os.path.join(run_dir, "setup_used.json")))
    print("board %s, setup %s" % (board_of(run_dir), "pgn" if su.get("pour_mode") == "pgn" else "legacy (not resumable)"))
    for st, key, snap in CHAIN:
        on = bool(su.get(key))
        have = snap and os.path.exists(os.path.join(run_dir, snap))
        print("  %-13s %-4s %-26s %s" % (st, "on" if on else "off", snap or "-", "present" if have else "-"))
    for f in ("route.json", "state.pkl", "state_best.pkl", "drc.json"):
        print("  %-13s      %-26s %s" % ("", f, "present" if os.path.exists(os.path.join(run_dir, f)) else "-"))


def stage(name, R, route, su, log, out, human):
    import flow
    if name == "realise":
        import relaxed
        return relaxed.realise(R, route, su, log)
    if name == "compact_post":
        import compact
        new, info = compact.post_stage(R, route, budget_s=float(su.get("compact_post_s", 1800.0)),
                                       cluster_s=float(su.get("compact_cluster_s", 120.0)), log=log)
        cl = info.get("clusters", [])
        return dict(route, segments=new["segments"], vias=new["vias"]), dict(
            viol_before=int(info["viol_before"]), viol_after=int(info["viol_after"]), clusters=len(cl),
            accepted=sum(1 for c in cl if c.get("accepted")), time_s=float(info["time_s"]))
    if name == "pour_movable":
        import pourmove
        return pourmove.stage(R, route, su, log, out)
    if name == "exact_fix":
        import exactroute
        return exactroute.run(R, route, su, log)
    if name == "cross_fix":
        import crossfix
        return crossfix.run(R, route, su, log)
    if name == "pour_fix":
        import pourfix
        return pourfix.run(R, route, su, log)
    if name == "replan":
        import replan
        return replan.stage(R, route, su, log, out)
    if name == "unrouted_fix":
        import unrouted
        return unrouted.stage(R, route, su, log, out)
    if name == "spoke_exact":
        import spokefix
        return spokefix.exact_stage(R, route, su, log, allow=flow.human_starved(human))
    if name == "cleanup":
        import cleanup
        return cleanup.run(R, route, su, log)
    if name == "pair_ribbon":
        import ribbon
        return ribbon.run(R, route, su, log)
    raise ValueError(name)


def kicad_judge(board, route_fn, out, human, log):
    """flow.py's judging round: stripped board copy + tool copper + zone refill, KiCad DRC with parity."""
    import flow, importlib.util
    man = paths.manifest_entry(board)
    bdir = os.path.join(out, "board")
    if os.path.exists(bdir):
        shutil.rmtree(bdir)
    shutil.copytree(paths.board_dir(board), bdir)
    pcb = os.path.join(bdir, man["pcb"])
    spec = importlib.util.spec_from_file_location("kstrip", os.path.join(wb.PNR, "kicad", "strip.py"))
    ks = importlib.util.module_from_spec(spec); spec.loader.exec_module(ks)
    res, nseg, nfill = ks.strip(open(pcb, "rb").read())
    open(pcb, "wb").write(res)
    flow.kpy([os.path.join(wb.PNR, "kicad", "apply.py"), pcb, route_fn, pcb], log)
    d = flow.drc(pcb, os.path.join(out, "drc.json"))
    return d, flow.summarize_drc(d, human)


def do_resume(a):
    import determ
    from router import Router
    run_dir = a.run_dir
    board = a.board or board_of(run_dir)
    su = json.load(open(os.path.join(run_dir, "setup_used.json")))
    for kv in a.set:
        k, v = kv.split("=", 1)
        su[k] = json.loads(v)
    if su.get("pour_mode") != "pgn":
        raise SystemExit("only PGN-mode runs have the resumable post-stage chain")
    if su.get("deterministic"):
        determ.enable(su.get("det_scale", 1.0))
    i0 = NAMES.index(a.frm)
    i1 = NAMES.index(a.to) if a.to else len(NAMES) - 1
    snap = CHAIN[i0][2]
    if snap is None:
        raise SystemExit("stage %s has no snapshot; start earlier" % a.frm)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a", buffering=1)

    def log(s):
        print(s, flush=True); logf.write(s + "\n")
    if snap == "route_pre_compact.json" and not os.path.exists(os.path.join(run_dir, snap)):
        snap = "route_pre_pourmove.json"          # a run without compact_post: the same copper
    route = json.load(open(os.path.join(run_dir, snap)))
    log("resume %s from %s (%s): %d segments %d vias" % (board, a.frm, snap, len(route["segments"]), len(route["vias"])))
    bd = wb.load_board(board)
    if su.get("realise") == "gridless_relaxed":
        import relaxed
        su = relaxed.true_setup(su)       # setup_used of a realise run is already the true setup
    t = time.time()
    seed = a.seed if a.seed is not None else int(os.path.basename(os.path.abspath(run_dir)).lstrip("s").split(".")[0])
    R = Router(bd, su, log=lambda s: None, seed=seed, pairs=su.get("pair_mode") == "merged")
    if R.pairs:
        import diffpair
        diffpair.split(R, lambda s: None)
    log("router init %.0fs" % (time.time() - t))
    hfn = paths.human_drc(board)
    human = json.load(open(hfn)) if os.path.exists(hfn) else None
    info = {}
    times = {}
    for name, key, _ in CHAIN[i0:i1 + 1]:
        if not su.get(key):
            continue
        t = time.time(); v = determ.now()
        route, info[name] = stage(name, R, route, su, log, a.out, human)
        times[name] = dict(wall_s=round(time.time() - t, 1), virtual_s=round(determ.now() - v, 1))
        json.dump(route, open(os.path.join(a.out, "route_%s.json" % name), "w"))
        log("stage %s done: %.0fs" % (name, times[name]["wall_s"]))
    rj = os.path.join(a.out, "route.json")
    json.dump(route, open(rj, "w"))
    summ = dict(board=board, run_dir=run_dir, frm=a.frm, to=CHAIN[i1][0], times=times,
                info={k: (v if isinstance(v, dict) else str(v)) for k, v in info.items()})
    ref = os.path.join(run_dir, "route.json")
    if CHAIN[i1][0] == NAMES[-1] and os.path.exists(ref):
        summ["identical_to_run"] = open(ref, "rb").read() == open(rj, "rb").read()
        log("route.json byte-identical to the run's: %s" % summ["identical_to_run"])
    if a.kicad:
        d, sd = kicad_judge(board, rj, a.out, human, log)
        summ["drc"] = sd
        log("KiCad: errors %d %s unconnected %d legal %s" % (sd["errors"], sd["errors_by_type"], sd["unconnected"], sd["legal"]))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "resume"])
    ap.add_argument("run_dir")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--from", dest="frm", default="exact_fix", choices=NAMES)
    ap.add_argument("--to", default=None, choices=NAMES)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--seed", type=int, default=None, help="default: the run dir's s<N>")
    ap.add_argument("--kicad", action="store_true")
    ap.add_argument("--board", default=None, help="default: the run dir's parent directory name")
    a = ap.parse_args()
    if a.cmd == "list":
        do_list(a.run_dir); return
    if os.environ.get("PYTHONHASHSEED") != "0":
        import subprocess
        sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))
    if not a.out:
        ap.error("resume needs an out dir")
    do_resume(a)


if __name__ == "__main__":
    main()
