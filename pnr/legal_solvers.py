"""legal_solvers.py - WindowBench wrappers of the I021 / I022 legalisers: the input is the window's own `ref` copper
(right topology, clearance shortfalls); the output is that copper legalised (window nets only).

  toolbox: repair BOX --solver compact
  toolbox: repair BOX --solver elastic
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wb  # noqa: E402
import legalgeom as LG  # noqa: E402
import compact as CP  # noqa: E402
import elastic as EL  # noqa: E402


def _model(win, margin=0.001):
    return LG.Model(win.R, win.fixed, dict(segments=[dict(s) for s in win.ref["segments"]],
                                           vias=[dict(v) for v in win.ref["vias"]]), win.region_box, margin=margin)


def _finish(win, cu, info):
    # keep-best against the untouched input (the model's own pins / T-junction snaps may move copper by < w / 2)
    ref = dict(segments=[dict(s) for s in win.ref["segments"]], vias=[dict(v) for v in win.ref["vias"]])
    if _score(win)(ref) <= _score(win)(cu):
        cu = ref
        info["kept_input"] = True
    allsegs = win.fixed["segments"] + cu["segments"]
    info["cross_before"] = LG.crossings(win.ref["segments"], win.fixed["segments"] + win.ref["segments"])
    info["cross_after"] = LG.crossings(cu["segments"], allsegs)
    hmax, hmean, dl = LG.displacement(win.ref["segments"], cu["segments"])
    info.update(disp_max=round(hmax, 4), disp_mean=round(hmean, 4), dlen=round(dl, 3))
    return cu, info


def _score(win):
    def f(cu):
        sc = wb.judge(win, cu)
        return (sc["unconn"] + (1 if sc["out_mm"] > 0 else 0), sc["viol"])
    return f


def compact(win, budget_s):
    M = _model(win)
    cu, info = CP.legalise(M, budget_s=max(10.0, budget_s), score=_score(win))
    return _finish(win, cu, info)


def compact_free(win, budget_s):
    """LP with free directions (no direction constraints, no jogs): the any-angle SLP variant."""
    M = _model(win)
    cu, info = CP.legalise(M, fixdir=False, jogs=False, budget_s=max(10.0, budget_s), score=_score(win))
    return _finish(win, cu, info)


def elastic(win, budget_s):
    M = _model(win)
    cu, info = EL.legalise(M, budget_s=max(10.0, budget_s), score=_score(win))
    return _finish(win, cu, info)


def identity(win, budget_s):
    """the ref copper through the model (no move): checks that model build + output keep the judge score."""
    M = _model(win)
    cu = M.copper()
    return _finish(win, cu, dict(model_before=list(M.evaluate(M.pairs())[:3])))
