"""pnr/toolbox/boardview.py - PNG of the board (or a box) with the problems marked (ideas100 I097).

One panel per routing layer.  Pads grey (highlighted nets coloured), tracks coloured per net when --nets, else per
layer; vias orange rings.  Red x = exact violations, magenta circle = KiCad errors, blue dashed line = KiCad
unconnected pairs.  y grows downwards (KiCad)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MPoly, Circle  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

COLS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#e377c2", "#8c564b", "#bcbd22", "#393b79"]
LCOL = {"F.Cu": "#c83434", "B.Cu": "#3434c8", "In1.Cu": "#2a9a2a", "In2.Cu": "#b07a10"}


def _poly(ax, G, **kw):
    if G.is_empty:
        return
    for g in getattr(G, "geoms", [G]):
        if g.geom_type == "Polygon":
            ax.add_patch(MPoly(list(g.exterior.coords), closed=True, **kw))


def render(S, out, box, layers, nets, viol, kerr, kunc):
    R = S.R; g = R.g
    route_layers = sorted({s["layer"] for s in S.cur["segments"]}, key=lambda l: g.layers.index(l) if l in g.layers else 9)
    L = layers or route_layers or list(g.layers)
    if box is None:
        box = list(g.outline.bounds)
    x0, y0, x1, y1 = box
    V = shapely.box(x0, y0, x1, y1)
    span = max(x1 - x0, y1 - y0)
    small = span < 15
    fs = 8 if small else 10
    fig, axs = plt.subplots(1, len(L), figsize=(fs * len(L), fs * max(0.4, (y1 - y0) / max(x1 - x0, 1e-3))), dpi=110 if small else 130)
    if len(L) == 1:
        axs = [axs]
    col = {n: COLS[k % len(COLS)] for k, n in enumerate(sorted(nets))}
    for li, ax in enumerate(axs):
        Ln = L[li]
        lidx = g.layers.index(Ln) if Ln in g.layers else -1
        ax.set_title("%s %s  exact %d  KiCad err %d unc %d" % (S.name, Ln, len(viol), len(kerr), len(kunc)), fontsize=9)
        for p in g.pads:
            if lidx not in p["layers"] or not p["poly"].intersects(V):
                continue
            c = col.get(p["net"], "#b0b0b0")
            _poly(ax, p["poly"], facecolor=c, alpha=0.5, edgecolor="k", lw=0.2)
            if small:
                ax.text(p["X"], p["Y"], "%s-%s\n%s" % (p["ref"], p["num"], (p["net"] or "")[-12:]), fontsize=4, ha="center", va="center")
        for s in S.cur["segments"]:
            if s["layer"] != Ln:
                continue
            G = LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"])
            if not G.intersects(V.buffer(0.5)):
                continue
            c = col.get(s["net"]) or (LCOL.get(Ln, "#606060") if not nets else "#909090")
            _poly(ax, G.buffer(s["w"] / 2, quad_segs=4), facecolor=c, alpha=0.75 if s["net"] in col or not nets else 0.4, edgecolor="none")
            if small and s["net"] in col:
                pass
        for v in S.cur["vias"]:
            if not (x0 - 0.5 <= v["x"] <= x1 + 0.5 and y0 - 0.5 <= v["y"] <= y1 + 0.5):
                continue
            c = col.get(v["net"], "#808080")
            ax.add_patch(Circle((v["x"], v["y"]), v["d"] / 2, facecolor=c, alpha=0.8, edgecolor="orange", lw=0.8))
            ax.add_patch(Circle((v["x"], v["y"]), v["drill"] / 2, facecolor="w", edgecolor="none"))
        for v in viol:
            if v[2] == Ln or v[2] not in L:
                ax.plot(v[3], v[4], "rx", ms=8 if small else 5, mew=1.5)
                if small:
                    ax.text(v[3], v[4], " %s|%s %.3f" % (str(v[0])[-10:], str(v[1])[-10:], v[5]), fontsize=5, color="r")
        for e in kerr:
            ax.add_patch(Circle((e[1][1], e[1][2]), 0.25 if small else 0.6, facecolor="none", edgecolor="m", lw=1.2))
        for u in kunc:
            if len(u) >= 2:
                ax.plot([u[0][1], u[1][1]], [u[0][2], u[1][2]], "b--", lw=1.0)
        _poly(ax, g.outline.intersection(V.buffer(1.0)) if hasattr(g.outline, "intersection") else g.outline,
              facecolor="none", edgecolor="k", lw=0.6)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.set_aspect("equal")
        st = 0.5 if span < 8 else (1.0 if span < 20 else 5.0)
        ax.set_xticks(np.arange(round(x0 / st) * st, x1, st)); ax.set_yticks(np.arange(round(y0 / st) * st, y1, st))
        ax.tick_params(labelsize=5)
        plt.setp(ax.get_xticklabels(), rotation=90)
        ax.grid(True, lw=0.2, alpha=0.5)
    if col:
        hs = [plt.Line2D([], [], color=col[n], lw=4, label=n[-25:]) for n in sorted(col)]
        fig.legend(handles=hs, loc="lower center", ncol=min(5, len(hs)), fontsize=7)
    fig.tight_layout(rect=(0, 0.05 if col else 0, 1, 1))
    fig.savefig(out)
    plt.close(fig)
