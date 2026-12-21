"""pnr/paths.py - where the engine finds KiCad and where it keeps its per-board data.

KiCad
  PNR_KICAD_BIN     folder holding kicad-cli (and, on Windows, KiCad's python.exe).  Default: the newest KiCad found
                    in the usual install places (C:\\Program Files\\KiCad\\<ver>\\bin, /Applications/KiCad, /usr/bin).
  PNR_KICAD_PYTHON  a Python that can `import pcbnew` (KiCad's SWIG bindings).  Default: python.exe in the KiCad bin
                    folder on Windows, the KiCad app's Python on macOS, python3 elsewhere.

Workspace (PNR_WORK, default ./pnr_work): the engine refers to a board by an id and finds its data here:
  boards/<id>/            frozen copy of the board's KiCad project (never edited; jobs work on copies)
  manifest.json           {<id>: {"pcb": <board file name inside boards/<id>/>, ...}}
  extract/<id>.json       board model (pnr/kicad/extract.py)
  setup/<id>.json         routing setup (pnr/setup.py)
  human/<id>/drc.json     KiCad DRC of the input board (its pre-existing violations are not routing faults)
  runs/                   job output written by the tools (toolbox sessions, autoop, ...)
`python -m pnr prepare` fills these in for one board; `python -m pnr route` does that and then routes it.
"""
import glob
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _ver_key(path):
    m = re.search(r"(\d+(?:\.\d+)*)", os.path.basename(os.path.dirname(path.rstrip("/\\"))) or "")
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)


def kicad_bin():
    """folder holding kicad-cli: PNR_KICAD_BIN, else the newest installed KiCad, else the folder of kicad-cli on PATH"""
    env = os.environ.get("PNR_KICAD_BIN")
    if env:
        return env
    cands = []
    if os.name == "nt":
        roots = [os.environ.get(k) for k in ("ProgramFiles", "ProgramW6432", "LOCALAPPDATA")]
        for r in filter(None, roots):
            for d in glob.glob(os.path.join(r, "KiCad", "*", "bin")) + glob.glob(os.path.join(r, "Programs", "KiCad", "*", "bin")):
                if os.path.exists(os.path.join(d, "kicad-cli.exe")):
                    cands.append(d)
    elif sys.platform == "darwin":
        for d in glob.glob("/Applications/KiCad*/KiCad.app/Contents/MacOS"):
            if os.path.exists(os.path.join(d, "kicad-cli")):
                cands.append(d)
    if cands:
        return max(cands, key=lambda d: _ver_key(d))
    w = shutil.which("kicad-cli")
    if w:
        return os.path.dirname(w)
    raise RuntimeError("KiCad not found: set PNR_KICAD_BIN to the folder holding kicad-cli")


def kicad_cli():
    return os.path.join(kicad_bin(), "kicad-cli.exe" if os.name == "nt" else "kicad-cli")


def kicad_python():
    """a Python with KiCad's pcbnew module"""
    env = os.environ.get("PNR_KICAD_PYTHON")
    if env:
        return env
    b = kicad_bin()
    for c in (os.path.join(b, "python.exe"), os.path.join(b, "python3"), os.path.join(b, "python")):
        if os.path.exists(c):
            return c
    if sys.platform == "darwin":
        c = glob.glob(os.path.join(b, "..", "Frameworks", "Python.framework", "Versions", "Current", "bin", "python3"))
        if c:
            return c[0]
    return shutil.which("python3") or "python3"


def kicad_version():
    """'9.0.6' style version of the KiCad in use ('' if kicad-cli cannot be run)"""
    import subprocess
    try:
        r = subprocess.run([kicad_cli(), "version"], capture_output=True, text=True, timeout=60)
        return (r.stdout or "").strip().splitlines()[0] if r.stdout.strip() else ""
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return ""


# ---------------------------------------------------------------- workspace
def work():
    return os.path.abspath(os.environ.get("PNR_WORK") or os.path.join(os.getcwd(), "pnr_work"))


def board_dir(board):
    return os.path.join(work(), "boards", board)


def manifest_path():
    return os.path.join(work(), "manifest.json")


def manifest():
    fn = manifest_path()
    return json.load(open(fn)) if os.path.exists(fn) else {}


def manifest_entry(board):
    m = manifest()
    if board not in m:
        raise SystemExit("board %r is not in %s (run `python -m pnr prepare` first)" % (board, manifest_path()))
    return m[board]


def board_pcb(board):
    return os.path.join(board_dir(board), manifest_entry(board)["pcb"])


def extract_json(board):
    return os.path.join(work(), "extract", board + ".json")


def setup_json(board):
    return os.path.join(work(), "setup", board + ".json")


def human_dir(board):
    return os.path.join(work(), "human", board)


def human_drc(board):
    return os.path.join(human_dir(board), "drc.json")


def runs(*p):
    return os.path.join(os.environ.get("PNR_RUNS") or os.path.join(work(), "runs"), *p)
