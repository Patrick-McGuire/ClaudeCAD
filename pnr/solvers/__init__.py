"""WindowBench solver registry (ideas100 A32).

A solver is a function  solve(win, budget_s) -> copper | (copper, info)
  win       wb.Window (fields: board, rect, region, region_box, nets, widths, ports, fixed, setup, R = the shared
            true-rule judge Router: read-only; build your own mutable one with wb.build_router)
  budget_s  wall-clock budget (seconds) for this window; the harness records the real time and does not kill
  copper    dict(segments=[{net, layer, w, a:[x,y], b:[x,y]}], vias=[{net, x, y, d, drill}]) - the NEW copper of the
            window nets only (route.json format); everything in win.fixed stays as it is
  info      optional dict of solver statistics, stored in the results

Register a solver here (name -> "module:function", module relative to this package) or pass
"--solver path/to/file.py:function" to harness.py.
"""
import importlib, importlib.util, os

REGISTRY = {
    "ref": "baseline:solve_ref",                      # the window's own ripped copper (judge sanity / reference row)
    "empty": "baseline:solve_empty",                  # nothing (lower bound: every connection missing)
    "gridless_seq": "baseline:solve_gridless_seq",    # gridless exact realiser, net by net (pnr/gridless.py)
    "gridless_neg": "baseline:solve_gridless_neg",    # + exact PathFinder rounds among the window nets, keep-best
    "lattice": "baseline:solve_lattice",              # lattice PathFinder negotiation (pnr/router.py) + export
    "simple_ripup": "simple_ripup:solve",             # I027: strictly legal gridless rip-up-and-reroute, small first
    "simple_ripup_big": "simple_ripup:solve_big",     # I027 variant: longest span first
    "octipf": "octipf_solver:solve_octipf",           # I028 follow-up: discrete PathFinder on a shared exact-offset graph
    "candmilp": "candmilp:solve",                     # I012: candidate pool (pnr/candroute.py) + MILP + priced columns
    "toporoute": "toporoute_solver:solve",            # I002: topological PathFinder on the exact-capacity CDT + rubber.py
    "hybrid_cr": "hybrid_cr:solve",                   # I012 follow-up: I027 legal rip-up columns + I012 pool / MILP / pricing
    "tactic_ripup": "tactic_ripup:solve",             # I094: simple_ripup + the I083 agent tactics (exact legs, pin exits, bus, pair, pad vias, blocker swap)
    "tactic_off": "tactic_ripup:solve_no_tactics",    # I094 control: same loop, tactics off
    "tactic_all": "tactic_ripup:solve_all_tactics",   # I094: the full-tactic member alone (no portfolio)
    "toporoute2": "toporoute2_solver:solve",          # I002 follow-up: realiser-aware exits / rungs, topological via
                                                      # sites, keep-best over plans by the judge, polish
    "tactic_fu": "tactic_ripup:solve_followup",       # I094 follow-up: bus >= 3, keep-best, all-pair partial joins, pair together (T8)
}


def get(name):
    """a solver function by registry name or 'file.py:function' / 'package.module:function'."""
    spec = REGISTRY.get(name, name)
    mod, fn = spec.rsplit(":", 1)
    if mod.endswith(".py"):
        s = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(mod))[0], mod)
        m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    elif "." in mod:
        m = importlib.import_module(mod)
    else:
        m = importlib.import_module("solvers." + mod)
    return getattr(m, fn)
