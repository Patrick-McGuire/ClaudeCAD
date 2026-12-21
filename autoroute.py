"""autoroute.py - launch the offline PnR engine (pnr/) from ClaudeCAD and read its results. Standard library only.

The engine needs numpy / scipy / shapely / numba, which KiCad's own Python does not have, so it always runs as a
separate process with its own Python (a venv; see pnr/README.md):
  CLAUDECAD_PNR_PYTHON   that Python (default: .venv-pnr next to this file, if it exists)
  PNR_KICAD_BIN          the KiCad the engine uses for DRC / extraction (default: the newest installed)

Jobs run detached (routing takes minutes to hours) and write everything into their own output folder; nothing here
touches the board file the user has open.  kb.py's `autoroute*` commands (MCP `kicad_autoroute*`) wrap these.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def engine_python():
    p = os.environ.get("CLAUDECAD_PNR_PYTHON")
    if p:
        return p
    for c in (os.path.join(HERE, ".venv-pnr", "Scripts", "python.exe"), os.path.join(HERE, ".venv-pnr", "bin", "python")):
        if os.path.exists(c):
            return c
    raise RuntimeError("no Python for the PnR engine: create one with `python -m venv .venv-pnr` and "
                       "`.venv-pnr\\Scripts\\pip install -r pnr/requirements.txt` in %s, or set CLAUDECAD_PNR_PYTHON" % HERE)


def jobs_root():
    return os.environ.get("CLAUDECAD_PNR_JOBS") or os.path.join(os.environ.get("TEMP") or os.path.expanduser("~"),
                                                                 "claudecad_pnr")


def _alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True, text=True)
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start(pcb, out=None, finish_min=10.0, seed=0, iters=40, sets=None, timeout_min=None):
    """start `python -m pnr route pcb out` detached; -> job info (out folder, pid)"""
    pcb = os.path.abspath(pcb)
    if not os.path.isfile(pcb):
        raise ValueError("no such board file: %s" % pcb)
    out = os.path.abspath(out or os.path.join(jobs_root(), "%s_%s" % (
        os.path.splitext(os.path.basename(pcb))[0].replace(" ", "_"), time.strftime("%Y%m%d_%H%M%S"))))
    os.makedirs(out, exist_ok=True)
    cmd = [engine_python(), "-m", "pnr", "route", pcb, out, "--seed", str(int(seed)), "--iters", str(int(iters)),
           "--finish-min", str(float(finish_min))]
    for s in sets or []:
        cmd += ["--set", s]
    if timeout_min:
        cmd += ["--timeout-min", str(float(timeout_min))]
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    env.pop("PYTHONPATH", None)          # KiCad's Python paths must not leak into the engine's venv
    log = open(os.path.join(out, "stdout.txt"), "w")
    kw = dict(cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, close_fds=True)
    if os.name == "nt":
        # hidden console (its kicad-cli children inherit it: no windows pop up), own process group, and out of the
        # caller's job object when allowed, so the job outlives the MCP server / pane that started it
        base = subprocess.CREATE_NEW_PROCESS_GROUP | 0x08000000          # CREATE_NO_WINDOW
        try:
            p = subprocess.Popen(cmd, creationflags=base | 0x01000000, **kw)   # CREATE_BREAKAWAY_FROM_JOB
        except OSError:
            p = subprocess.Popen(cmd, creationflags=base, **kw)
    else:
        p = subprocess.Popen(cmd, start_new_session=True, **kw)
    job = dict(out=out, pid=p.pid, board=pcb, cmd=cmd, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out, "job.json"), "w") as f:
        json.dump(job, f, indent=1)
    return job


def status(out):
    """state of a job: running / finished (with the engine's report) / failed (with the log tail)"""
    out = os.path.abspath(out)
    if not os.path.isdir(out):
        return dict(state="unknown", out=out, error="no such job folder")
    job = json.load(open(os.path.join(out, "job.json"))) if os.path.exists(os.path.join(out, "job.json")) else {}
    rep = os.path.join(out, "report.json")
    if os.path.exists(rep):
        return dict(state="finished", **json.load(open(rep)))
    running = _alive(job.get("pid"))
    tail = ""
    for fn in ("log.txt", "stdout.txt"):
        p = os.path.join(out, fn)
        if os.path.exists(p):
            tail = "".join(open(p, encoding="utf8", errors="replace").readlines()[-12:])
            break
    return dict(state="running" if running else "failed", out=out, pid=job.get("pid"), log_tail=tail)


def load_route(out):
    """the routed copper of a finished job: {segments: [{net, layer, w, a, b}], vias: [{net, x, y, d, drill}]} (mm)"""
    fn = os.path.join(os.path.abspath(out), "route.json")
    if not os.path.exists(fn):
        raise ValueError("no route.json in %s (job not finished?)" % out)
    r = json.load(open(fn))
    return dict(segments=r.get("segments", []), vias=r.get("vias", []))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["start"] and len(a) >= 2:
        print(json.dumps(start(a[1], a[2] if len(a) > 2 else None), indent=1))
    elif a[:1] == ["status"] and len(a) == 2:
        print(json.dumps(status(a[1]), indent=1))
    else:
        print(__doc__)
