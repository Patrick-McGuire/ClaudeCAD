# pnr: offline auto-router and agent routing toolbox

`pnr/` is a routing engine for KiCad boards and a set of tools for an agent (Claude) to repair and polish the
copper it makes. It keeps the board's placement, rules, zones and net classes. It strips the existing tracks, vias
and zone fills, routes every net from scratch, refills the zones with KiCad's own filler and lets KiCad's DRC
(with schematic parity) judge the result.

It runs **offline**, on copies of the board files, in its own Python environment. ClaudeCAD's live tools
(`kb.py` / `mcp_server.py`) start it on a copy of the open board and can then show or apply the result (see
"From ClaudeCAD" below).

Status: research-grade. It produces DRC-clean boards on many small and medium 2- and 4-layer boards, and it keeps
working on hard ones until a time budget runs out. It does not place parts. Expect minutes on a small board and an
hour or more on a dense one.

## Install

1. KiCad 9 or 10. The engine needs `kicad-cli` and a KiCad Python with the `pcbnew` module. On Windows that is
   KiCad's own `bin\python.exe`; on Linux it is the system `python3` with KiCad's Python package installed.
   `pnr/paths.py` finds the newest KiCad in the usual places. You can override that:
   - `PNR_KICAD_BIN`: the folder that holds `kicad-cli` (e.g. `C:\Program Files\KiCad\10.0\bin`).
   - `PNR_KICAD_PYTHON`: a Python that can `import pcbnew`.
   - `python -m pnr kicad` prints what it found.
2. A separate Python 3.11+ environment for the engine itself. Its dependencies are not vendored; install them from
   PyPI:
   ```
   python -m venv .venv-pnr
   .venv-pnr\Scripts\pip install -r pnr/requirements.txt
   ```
   (`.venv-pnr/bin/pip` on Linux and macOS.) ClaudeCAD looks for `.venv-pnr` next to `kb.py`. Set
   `CLAUDECAD_PNR_PYTHON` to use a Python somewhere else.

Run everything from the repository root, so that `-m pnr` resolves.

## Command line

```
python -m pnr kicad                                    # KiCad in use
python -m pnr route  path\to\board.kicad_pcb  out\     # prepare + route + KiCad DRC
python -m pnr report out\                              # compact JSON summary of a finished run
python -m pnr apply  board.kicad_pcb out\route.json routed.kicad_pcb   # copper into a copy of a board
python -m pnr prepare board.kicad_pcb [--id NAME]      # only the preparation step (see "Workspace")
```

`route` options:
- `--finish-min M` (default 30): budget of the windowed finisher.
- `--seed N`, `--iters N`: negotiation seed and rounds.
- `--set key=json`: setup override (repeatable). The keys are documented where `setup.py` and `flow.py` read them.
- `--timeout-min M`: hard stop for the whole job.
- `--no-deterministic`.

By default a run is deterministic: the budgets run on a work clock rather than wall time, and the job runs under
`PYTHONHASHSEED=0`. The same board, seed and setup give the same copper.

A route run writes the following into `out\`:
- `board\`: a copy of the project with the routed copper and refilled zones. Open it in KiCad.
- `route.json`: the routed copper. The format is
  `{segments: [{net, layer, w, a: [x, y], b: [x, y]}], vias: [{net, x, y, d, drill}]}`, in mm.
- `drc.json`, `summary.json`, `report.json`, `log.txt`.
- `work\`: the workspace.

"legal" means 0 DRC errors, 0 unconnected items and no new schematic-parity issue. Errors that the input board
already had in exactly the same form (courtyard overlaps, footprint issues) are counted apart as pre-existing.
They are not routing faults.

## Workspace

The engine refers to a board by an id. It keeps that board's data in a workspace: `PNR_WORK`, or `out\work` for
`route`. The workspace holds:
- `boards\<id>\`: a frozen copy of the project folder, without bulky folders such as 3D models and gerbers.
- `manifest.json`.
- `human\<id>\drc.json`: DRC of the input board.
- `extract\<id>.json`: the board model, from `kicad/extract.py`, run in KiCad's Python.
- `setup\<id>.json`: the routing setup, from `setup.py`. It derives layer roles, plane nets, clearances, the via and
  per-net widths from the board itself, with no board-specific code.
- `runs\`: output of the tools.

## Agent toolbox

`python -m pnr.toolbox` is a server-plus-client toolbox. An operator (Claude, or a person) uses it to work on a routed
board one command at a time:
- `look`: an exact rule judge, KiCad DRC grouped into clusters, PNG renders, net and pour reports.
- `region`: cut a window and run a solver in it (rip-up and reroute, MILP over candidate routes, topological
  routing, LP compaction), then splice the result back only if the window improved.
- `w ...`: hand-level primitives (route, path, via, move, cut, ...).
- Whole-net re-plans, via shifts, stitching vias.
- Snapshots and undo.

Every change is judged, and by default it is kept only if it strictly improves the board.

```
start /b .venv-pnr\Scripts\python -m pnr.toolbox serve      # once, in the background
.venv-pnr\Scripts\python -m pnr.toolbox load out\           # a `pnr route` run (finds its workspace)
.venv-pnr\Scripts\python -m pnr.toolbox help
.venv-pnr\Scripts\python -m pnr.toolbox status
.venv-pnr\Scripts\python -m pnr.toolbox quit
```

`python pnr/autoop.py BOARD ROUTE.json --setup SETUP.json` is the automatic
operator. It applies the toolbox's tools to every remaining defect under time budgets and logs every attempt.

## Layout

| Part | Modules |
|---|---|
| Pipeline | `flow.py`: strip, negotiate (lattice PathFinder), finish, export, then post-stages, then KiCad feedback rounds, then DRC |
| Board I/O (KiCad Python) | `kicad/extract.py`, `kicad/apply.py`, `kicad/strip.py` (pure Python), `kicad/kfills_*.py`, `kicad/zonestats.py` |
| Lattice routing | `router.py`, `grid.py`, `astar.py`, `finisher.py`, `pgn.py` (pour-group nets), `diffpair.py`, `bigboard.py` |
| Exact geometry | `geomcheck.py`, `kspace.py`, `exactroute.py`, `gridless.py`, `relaxed.py`, `pull.py` |
| Post-stages | `pourfix.py`, `pourmove.py`, `crossfix.py`, `replan.py`, `unrouted.py`, `spokefix.py`, `cleanup.py`, `ribbon.py`, `compact.py`, `tangle.py` |
| Pour model | `fillmodel.py` (predicts KiCad's zone fill), `pourfix.py` |
| Window tools | `wb.py`, `extract_windows.py`, `winrepair.py`, `closeopens.py`, `fix.py`, `solvers/`, `legal_solvers.py` |
| Agent tools | `toolbox/` (server, session, net planner, memory guard), `autoop.py`, `checkpoint.py` (replays post-stages from a snapshot) |
| Quality passes (opt-in) | `qpolish.py`, `rpath.py` / `rpgroup.py` / `rpneg.py` / `rpmetric.py` (return paths), `eqspace.py`, `plns.py` |
| Metrics | `compute.py` |
| Planners (opt-in or research) | `topo*.py`, `spineplan.py`, `busplan.py`, `bgaplan.py`, `clusterplan.py`, `viaplan*.py`, `octi*.py`, `candroute.py`, ... |

Comments refer to experiment ids (I0xx, R5-x, ...) and to research notes. The notes are not part of this
repository; the code and its docstrings are the documentation.

## From ClaudeCAD

`kb.py` and the MCP server do not import the engine. They start it as a subprocess with the engine's own Python
(`autoroute.py`), because KiCad's Python has no numpy, scipy, shapely or numba.

| MCP tool | kb.py | What it does |
|---|---|---|
| `kicad_autoroute` | `autoroute [--board F]` | writes the live board (`get_as_string`) and its project to a temp folder, or uses `--board`, then starts `pnr route` detached. Returns the job folder. |
| `kicad_autoroute_status` | `autoroute-status OUT` | running / finished / failed. When finished: legal, DRC numbers, the routed board copy and `route.json`. |
| `kicad_autoroute_apply` | `autoroute-apply OUT [--apply] [--replace]` | **experimental**: adds the job's tracks and vias to the live board as one undo step. Dry run by default. With `replace` it removes the board's existing tracks and vias in the same step. Refill zones afterwards. |

Nothing here saves the user's board. The user can open the routed copy (`<out>\board\...kicad_pcb`) in KiCad, or
apply the copper to the open board and Ctrl+Z it.

## KiCad versions

- The engine was developed and validated on **KiCad 9.0**: the board model, the zone-fill model calibration and the
  DRC feedback.
- With **KiCad 10.0** (10.0.8 tested), `prepare` gives an identical board model. A full deterministic route of a small
  2-layer board gave byte-identical copper and the same DRC result on KiCad 9 and 10. Two changes in KiCad 10 needed
  fixes:
  - `GetBoardPolygonOutlines` gained an argument.
  - `VIATYPE` was renumbered. `extract.py` now writes KiCad 9 numbering.
  KiCad 10's DRC reports some violations that KiCad 9 did not (e.g. hole clearance on the same input board). These
  are pre-existing in the input board, so they are excused.
- To route a live KiCad 10 board, `PNR_KICAD_BIN` must point at KiCad 10 (auto-detect picks the newest). An older
  KiCad cannot read a newer board file.

What's left for KiCad 10:
- A route and DRC regression on KiCad 10 over more boards, especially 4-layer boards with planes and pours. The zone-fill model (`fillmodel.py`) is calibrated
  against KiCad 9's filler, and thermal-spoke rules may differ.
- `kicad/strip.py` edits the board file as text. It was checked against KiCad 9 files; recheck it with KiCad 10's
  new tokens.
- `extract.py` and `apply.py` use the SWIG `pcbnew` API. That API is deprecated in KiCad 10 and expected to be
  removed in KiCad 11. Porting them to the IPC API (kipy) would let the live bridge feed the engine directly, with no
  file round trip.
- `kicad_autoroute_apply` has not yet been run against a live KiCad 10 session.

## Limitations

- Routing only. Placement is kept as is.
- Through vias only. No blind, buried or microvias.
- No length or phase matching. Differential pairs are routed as coupled ribbons where the setup finds them.
- Big boards (hundreds of footprints, BGAs) can take hours and may end with DRC errors. The result is still written,
  and the toolbox can work on what is left.
- Windows is the main platform. The code is plain Python plus KiCad, and paths come from `paths.py`, but Linux and
  macOS are less tested.
- Some toolbox commands start helper processes that use the local ports 6083 and 6097 for their server.
