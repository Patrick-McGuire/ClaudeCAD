"""plot.py - quick matplotlib view of a router state (pads, tracks per layer, vias, conflicts).

  plot_state(R, fn, box=(x0, y0, x1, y1) or None, mark=[(x, y), ...])
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle

LCOL = ["tab:red", "tab:blue", "tab:green", "tab:purple", "tab:orange", "tab:brown"]


def _draw_poly(ax, g, **kw):
    gs = getattr(g, "geoms", [g])
    for p in gs:
        if p.is_empty:
            continue
        ax.add_patch(MPoly(np.array(p.exterior.coords), closed=True, **kw))


def plot_state(R, fn, box=None, mark=(), title=""):
    g = R.g
    fig, ax = plt.subplots(figsize=(12, 12))
    xs, ys = g.outline.exterior.xy if hasattr(g.outline, "exterior") else g.outline.geoms[0].exterior.xy
    ax.plot(xs, ys, "k-", lw=1)
    for p in g.pads:
        if box and not (box[0] - 2 < p["X"] < box[2] + 2 and box[1] - 2 < p["Y"] < box[3] + 2):
            continue
        col = "0.6" if p["kind"] == "npth" else ("goldenrod" if p["kind"] == "pth" else ("salmon" if 0 in p["layers"] else "lightblue"))
        _draw_poly(ax, p["poly"], fc=col, ec="k", lw=0.3, alpha=0.8)
        if box:
            ax.text(p["X"], p["Y"], "%s.%s" % (p["ref"], p["num"]), fontsize=6, ha="center", va="center", clip_on=True)
    for net, cells in R.paths.items():
        w = R.width[net]
        prev = None
        for c in cells:
            if prev is not None and prev[0] == c[0] and abs(prev[1] - c[1]) <= 1 and abs(prev[2] - c[2]) <= 1:
                xa, ya, _ = R.point(net, *prev); xb, yb, _ = R.point(net, *c)
                ax.plot([xa, xb], [ya, yb], "-", color=LCOL[c[0] % len(LCOL)], lw=max(w * 72 / 25.4 * 12 / ((box[2] - box[0]) if box else 50) * 4, 0.4),
                        alpha=0.7, solid_capstyle="round")
            prev = c
        for (i, j) in R.vias.get(net, []):
            x, y = g.xy(i, j)
            ax.add_patch(Circle((x, y), R.VIA_D / 2, fc="0.3", ec="k", lw=0.3, alpha=0.8))
    for (x, y) in mark:
        ax.plot(x, y, "x", color="magenta", ms=14, mew=2)
    if box:
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[3], box[1])
    else:
        x0, y0, x1, y1 = g.outline.bounds
        ax.set_xlim(x0 - 1, x1 + 1); ax.set_ylim(y1 + 1, y0 - 1)
    ax.set_aspect("equal"); ax.set_title(title)
    fig.savefig(fn, dpi=110, bbox_inches="tight"); plt.close(fig)
