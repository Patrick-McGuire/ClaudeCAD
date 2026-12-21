"""python -m pnr <command> ...   offline routing of a KiCad board (run with the engine's Python: see pnr/README.md)

  kicad                                        which KiCad the engine uses (PNR_KICAD_BIN / auto-detected)
  prepare BOARD.kicad_pcb [--id ID] [--work DIR] [--force]
                                               add a board to the workspace: frozen project copy, KiCad DRC of the
                                               input board, board model (extract), routing setup
  route BOARD.kicad_pcb OUTDIR [--id ID] [--work DIR] [--seed N] [--iters N] [--finish-min M]
                               [--set key=json ...] [--setup FILE] [--no-deterministic] [--timeout-min M]
                                               prepare (workspace OUTDIR/work unless --work) and route it: the
                                               existing tracks, vias and zone fills are stripped, the board is routed
                                               from scratch at its own rules, zones are refilled and KiCad DRC judges
                                               the result.  Writes OUTDIR/board/ (routed project copy),
                                               route.json, drc.json, summary.json, log.txt, report.json
  apply BOARD.kicad_pcb ROUTE.json OUT.kicad_pcb [--keep-copper] [--no-fill]
                                               write route.json copper into a copy of a board (existing tracks / vias
                                               stripped first unless --keep-copper; zones refilled unless --no-fill)
  report OUTDIR                                compact JSON report of a finished route run

Nothing here edits the input board: every step works on copies.  The toolbox for an agent operator is
`python -m pnr.toolbox` (see pnr/README.md).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paths  # noqa: E402

# folders of a KiCad project that routing never needs (bulky or generated)
SKIP = {"3dmodels", "3d", "img", "images", "doc", "docs", "pcba", "gerbers", "gerber", "plots", "production", ".git",
        "jlcpcb", "fab", "output", "outputs", ".claude_kicad", "pnr_work"}
SKIP_RE = re.compile(r"(-backups$|^_autosave-|\.lck$|^~)")


def _id_from(pcb):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(pcb))[0]).strip("_") or "board"


def _run(cmd, env=None, timeout=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines()
                    if "memory leak" not in l and "image handler" not in l)
    if r.returncode:
        raise SystemExit("failed (%d): %s\n%s" % (r.returncode, " ".join(cmd[:3]), out[-3000:]))
    return out


def _set_work(work):
    if work:
        os.environ["PNR_WORK"] = os.path.abspath(work)


def prepare(pcb, board=None, work=None, force=False, log=print, exclude=()):
    """frozen copy of the board's project folder + human DRC + extract + setup, in the workspace.  -> board id"""
    _set_work(work)
    pcb = os.path.abspath(pcb)
    if not os.path.isfile(pcb):
        raise SystemExit("no such board: %s" % pcb)
    board = board or _id_from(pcb)
    src = os.path.dirname(pcb)
    dst = paths.board_dir(board)
    if os.path.exists(dst):
        if not force:
            raise SystemExit("%s exists (use --force to replace it)" % dst)
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    excl = {os.path.normcase(os.path.abspath(p)) for p in exclude}
    excl.add(os.path.normcase(paths.work()))
    shutil.copytree(src, dst, ignore=lambda d, names: [n for n in names if n in SKIP or SKIP_RE.search(n)
                                                       or os.path.normcase(os.path.join(d, n)) in excl
                                                       or (n.endswith(".kicad_pcb") and d == src and
                                                           n != os.path.basename(pcb))])
    man = paths.manifest()
    man[board] = {"pcb": os.path.basename(pcb), "source": pcb, "added": time.strftime("%Y-%m-%d %H:%M")}
    with open(paths.manifest_path(), "w") as f:
        json.dump(man, f, indent=1)
    # the input board's own DRC: its violations (courtyards, footprint issues, parity) are not routing faults
    hdir = paths.human_dir(board)
    if os.path.exists(hdir):
        shutil.rmtree(hdir)
    shutil.copytree(dst, hdir)
    hp = os.path.join(hdir, os.path.basename(pcb))
    log("prepare %s: KiCad DRC of the input board (%s)" % (board, paths.kicad_bin()))
    _run([paths.kicad_cli(), "pcb", "drc", "--schematic-parity", "--format", "json", "--severity-error",
          "--severity-warning", "-o", paths.human_drc(board), hp])
    ex = paths.extract_json(board)
    os.makedirs(os.path.dirname(ex), exist_ok=True)
    log("prepare %s: board model (pnr/kicad/extract.py)" % board)
    _run([paths.kicad_python(), os.path.join(HERE, "kicad", "extract.py"), hp, ex])
    st = paths.setup_json(board)
    os.makedirs(os.path.dirname(st), exist_ok=True)
    log("prepare %s: routing setup (pnr/setup.py)" % board)
    _run([sys.executable, os.path.join(HERE, "setup.py"), ex, st])
    d = json.load(open(paths.human_drc(board)))
    log("prepare %s: input board DRC %d errors, %d unconnected" % (
        board, sum(1 for v in d["violations"] if v["severity"] == "error"), len(d["unconnected_items"])))
    return board


def report(out):
    """compact summary of a finished route run (what an MCP tool returns)"""
    sfn = os.path.join(out, "summary.json")
    if not os.path.exists(sfn):
        tail = ""
        lf = os.path.join(out, "log.txt")
        if os.path.exists(lf):
            tail = "".join(open(lf, encoding="utf8", errors="replace").readlines()[-15:])
        return {"finished": False, "out": out, "log_tail": tail}
    s = json.load(open(sfn))
    meta = json.load(open(os.path.join(out, "pnr_run.json"))) if os.path.exists(os.path.join(out, "pnr_run.json")) else {}
    rt = os.path.join(out, "route.json")
    r = json.load(open(rt)) if os.path.exists(rt) else {"segments": [], "vias": []}
    d = s.get("drc", {})
    pcbs = [f for f in os.listdir(os.path.join(out, "board"))] if os.path.isdir(os.path.join(out, "board")) else []
    routed = next((os.path.join(out, "board", f) for f in pcbs if f.endswith(".kicad_pcb")), None)
    return {"finished": True, "legal": s.get("legal"), "board": s.get("board"), "input": meta.get("input"),
            "routed_board": routed, "route_json": rt, "segments": len(r["segments"]), "vias": len(r["vias"]),
            "drc_errors": d.get("errors"), "drc_errors_by_type": d.get("errors_by_type"),
            "drc_errors_preexisting": d.get("errors_preexisting"), "unconnected": d.get("unconnected"),
            "parity_new": d.get("parity_new"), "nets": s.get("nets"), "layers": s.get("layers"),
            "t_total_s": s.get("t_total"), "kicad": meta.get("kicad"), "out": out}


def route(a):
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    _set_work(a.work or os.path.join(out, "work"))
    board = prepare(a.board, a.id, None, force=True, exclude=[out])
    su_fn = a.setup or paths.setup_json(board)
    su = json.load(open(su_fn))
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        try:
            su[k] = json.loads(v)
        except ValueError:
            su[k] = v
    run_setup = os.path.join(out, "setup.json")
    with open(run_setup, "w") as f:
        json.dump(su, f, indent=1)
    meta = dict(board=board, input=os.path.abspath(a.board), work=paths.work(), setup=run_setup,
                kicad=paths.kicad_bin(), kicad_version=paths.kicad_version(), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out, "pnr_run.json"), "w") as f:
        json.dump(meta, f, indent=1)
    cmd = [sys.executable, os.path.join(HERE, "flow.py"), board, out, "--seed", str(a.seed), "--iters", str(a.iters),
           "--finish-min", str(a.finish_min), "--setup", run_setup]
    env = dict(os.environ, PNR_WORK=paths.work())
    if not a.no_deterministic:
        cmd.append("--deterministic")
        env["PYTHONHASHSEED"] = "0"
    print("route %s -> %s" % (board, out), flush=True)
    t = time.time()
    try:
        r = subprocess.run(cmd, env=env, timeout=a.timeout_min * 60 if a.timeout_min else None)
        code = r.returncode
    except subprocess.TimeoutExpired:
        code = "timeout"
    rep = report(out)
    rep["exit"] = code
    rep["wall_s"] = round(time.time() - t, 1)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    return 0 if code == 0 else 1


def apply(a):
    """route.json copper -> a copy of the board (stripped first unless --keep-copper), zones refilled"""
    import importlib.util
    src, dst = os.path.abspath(a.board), os.path.abspath(a.out)
    if os.path.normcase(src) == os.path.normcase(dst):
        raise SystemExit("refusing to overwrite the input board: give another output file")
    buf = open(src, "rb").read()
    if not a.keep_copper:
        spec = importlib.util.spec_from_file_location("kstrip", os.path.join(HERE, "kicad", "strip.py"))
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)
        buf, nseg, nfill = ks.strip(buf)
        print("stripped %d copper items, %d fills" % (nseg, nfill))
    tmp = dst + ".stripped.kicad_pcb"
    with open(tmp, "wb") as f:
        f.write(buf)
    try:
        print(_run([paths.kicad_python(), os.path.join(HERE, "kicad", "apply.py"), tmp, os.path.abspath(a.route), dst]
                   + (["--no-fill"] if a.no_fill else [])))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pnr", description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("kicad")
    q = sp.add_parser("prepare")
    q.add_argument("board"); q.add_argument("--id"); q.add_argument("--work"); q.add_argument("--force", action="store_true")
    q = sp.add_parser("route")
    q.add_argument("board"); q.add_argument("out"); q.add_argument("--id"); q.add_argument("--work")
    q.add_argument("--seed", type=int, default=0); q.add_argument("--iters", type=int, default=40)
    q.add_argument("--finish-min", type=float, default=30.0); q.add_argument("--setup")
    q.add_argument("--set", action="append", help="setup override key=json (repeatable)")
    q.add_argument("--no-deterministic", action="store_true")
    q.add_argument("--timeout-min", type=float, default=None)
    q = sp.add_parser("apply")
    q.add_argument("board"); q.add_argument("route"); q.add_argument("out")
    q.add_argument("--keep-copper", action="store_true"); q.add_argument("--no-fill", action="store_true")
    q = sp.add_parser("report")
    q.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "kicad":
        print(json.dumps(dict(bin=paths.kicad_bin(), cli=paths.kicad_cli(), python=paths.kicad_python(),
                              version=paths.kicad_version(), work=paths.work()), indent=1))
        return 0
    if a.cmd == "prepare":
        print(prepare(a.board, a.id, a.work, a.force))
        return 0
    if a.cmd == "route":
        return route(a)
    if a.cmd == "apply":
        return apply(a)
    if a.cmd == "report":
        print(json.dumps(report(os.path.abspath(a.out)), indent=1))
        return 0


if __name__ == "__main__":
    sys.exit(main())
