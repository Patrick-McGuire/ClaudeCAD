"""determ.py - opt-in deterministic mode (setup "deterministic": true or flow.py --deterministic).

Off (the default) nothing changes: every budget reads the wall clock.  On:
  * every time budget (finisher minutes, Router.run time_limit, PGN loop budgets, the legacy KiCad-round budget)
    reads a VIRTUAL clock instead of time.time().  The virtual clock advances only with counted work: each A*
    search is charged SEARCH_S + CELL_S * (window states NL*H*W), each finisher round ROUND_S, each fill-model
    prediction FILL_S, each KiCad apply / DRC round KICAD_S.  The same board + seed then does the same work in
    the same order whatever the machine load.  The constants are calibrated against process CPU time (a proxy
    for wall time on a lightly loaded machine) so the budgets keep about the meaning they had in minutes
    (research notes, not included).
  * flow.py re-launches itself with PYTHONHASHSEED=0 unless that is already set (str hashes, hence the iteration
    order of sets / dicts keyed by net names, are otherwise randomised per process); child processes inherit it.
  * the per-seed net-order jitter uses a stable hash (crc32) instead of Python's hash().
"""
import time
import zlib

ON = False
SCALE = 1.0                 # setup "det_scale": multiplies every virtual cost (>1 = budgets end sooner)

# virtual seconds per unit of work, fitted on process CPU time (2026-11-20, see the research note)
SEARCH_S = 4.0e-2           # per A* search: window maps, python overhead
CELL_S = 7.5e-7             # per window state cell (NL * H * W) of a search
ROUND_S = 0.05              # per finisher window round (cut, conflict cache, snapshots) besides its searches
FILL_S = 2.0                # per fill-model prediction (pnr/pgn.py)
KICAD_S = 20.0              # per KiCad apply + zone fill + DRC round

_v = 0.0                    # the virtual clock (seconds)
n_search = 0                # work counters (also counted when off; used for calibration only)
n_cells = 0


def enable(scale=1.0):
    global ON, SCALE
    ON = True
    SCALE = float(scale)


def charge(seconds):
    global _v
    _v += seconds * SCALE


def search(ncells):
    global n_search, n_cells
    n_search += 1
    n_cells += int(ncells)
    if ON:
        charge(SEARCH_S + CELL_S * ncells)


def now():
    """the clock every budget reads: wall time, or the virtual work clock in deterministic mode."""
    return _v if ON else time.time()


def strhash(s, seed=0):
    """a process-independent 32-bit hash of a string (+ seed)."""
    return zlib.crc32(("%s|%d" % (s, seed)).encode("utf-8")) & 0xffffffff
