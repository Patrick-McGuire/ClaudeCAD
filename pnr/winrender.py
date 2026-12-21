"""winrender.py - PNG of a window state, one panel per copper layer (used by fix.py `show`).

Grey = other nets' copper / pads (true widths), coloured = window nets (fixed outside copper lighter, window copper
solid), black outline = region, dotted = rect, numbered squares = ports (alias N#), red x = violations,
orange ring = vias.  Axis ticks every 0.5 mm, y grows downwards (KiCad)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Circle
import shapely
from shapely.geometry import LineString, Point

COLS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#e377c2", "#8c564b", "#bcbd22", "#7f7f7f",
        "#393b79", "#637939"]


def _poly(ax, G, **kw):
    if G.is_empty:
        return
    for g in getattr(G, "geoms", [G]):
        if g.geom_type == "Polygon":
            ax.add_patch(MPoly(list(g.exterior.coords), closed=True, **kw))


def render(ST, sc, out, box=None, free=None):
    """free: a gridless.Space of one net: its free track-centre region (light green) and via-centre region (dots)."""
    w = ST.win; R = w.R; g = R.g
    L = list(g.layers)
    x0, y0, x1, y1 = box or (w.region_box[0] - 0.4, w.region_box[1] - 0.4, w.region_box[2] + 0.4, w.region_box[3] + 0.4)
    V = shapely.box(x0, y0, x1, y1)
    span = max(x1 - x0, y1 - y0)
    fs = 7.5 if span < 8 else 9
    fig, axs = plt.subplots(1, len(L), figsize=(fs * len(L), fs), dpi=110)
    if len(L) == 1:
        axs = [axs]
    col = {n: COLS[k % len(COLS)] for k, n in enumerate(w.nets)}
    for li, ax in enumerate(axs):
        Ln = L[li]
        ax.set_title("%s  %s  %s" % (w.id, Ln, "viol %d unconn %d" % (sc["viol"], sc["unconn"])), fontsize=10)
        # pads
        for p in g.pads:
            if li not in p["layers"] or not p["poly"].intersects(V):
                continue
            c = col.get(p["net"], "#b0b0b0")
            _poly(ax, p["poly"], facecolor=c, alpha=0.35 if p["net"] in col else 0.55, edgecolor="k", lw=0.3)
            cx, cy = p["X"], p["Y"]
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                lab = ST.nm(p["net"]) if p["net"] in col else ""
                ax.text(cx, cy, "%s-%s%s" % (p["ref"], p["num"], ("\n" + lab) if lab else ""), fontsize=5, ha="center",
                        va="center", color="k")
        for h in g.holes:
            H = g.hole_geom(h)
            if H.intersects(V):
                _poly(ax, H.buffer(0.0) if H.geom_type == "Polygon" else H.buffer(h[2]), facecolor="w", edgecolor="k", lw=0.5)

        def segs(items, mine):
            for s in items:
                if s["layer"] != Ln:
                    continue
                G = LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"])
                if not G.intersects(V.buffer(0.5)):
                    continue
                c = col.get(s["net"], "#808080")
                a = 0.9 if mine else (0.45 if s["net"] in col else 0.6)
                _poly(ax, G.buffer(s["w"] / 2, quad_segs=6), facecolor=c, alpha=a, edgecolor="none")

        def vias(items, mine):
            for v in items:
                if not (x0 - 0.5 <= v["x"] <= x1 + 0.5 and y0 - 0.5 <= v["y"] <= y1 + 0.5):
                    continue
                c = col.get(v["net"], "#808080")
                ax.add_patch(Circle((v["x"], v["y"]), v["d"] / 2, facecolor=c, alpha=0.9 if mine else 0.6,
                                    edgecolor="orange", lw=1.0))
                ax.add_patch(Circle((v["x"], v["y"]), v["drill"] / 2, facecolor="w", edgecolor="none"))
        if free is not None:
            _poly(ax, free.F[li].intersection(V), facecolor="#7fff7f", alpha=0.35, edgecolor="#2a2", lw=0.3)
            _poly(ax, free.V.intersection(V), facecolor="none", edgecolor="#f0a", lw=0.6, hatch="..")
        segs(w.fixed["segments"], False)
        segs(ST.cop["segments"], True)
        vias(w.fixed["vias"], False)
        vias(ST.cop["vias"], True)
        # region and rect
        _poly(ax, w.region, facecolor="none", edgecolor="k", lw=1.0)
        rx0, ry0, rx1, ry1 = w.rect
        ax.plot([rx0, rx1, rx1, rx0, rx0], [ry0, ry0, ry1, ry1, ry0], "k:", lw=0.6)
        for k, q in enumerate([q for n in w.nets for q in w.ports if q["net"] == n]):
            if q["layer"] == Ln and x0 <= q["x"] <= x1 and y0 <= q["y"] <= y1:
                ax.plot(q["x"], q["y"], "s", ms=6, mfc="w", mec=col[q["net"]], mew=1.5)
                ax.text(q["x"], q["y"], " p%d %s" % (k, ST.nm(q["net"])), fontsize=6, color=col[q["net"]], va="bottom")
        for v in sc.get("viol_pts", []):
            if v[2] == Ln:
                ax.plot(v[3], v[4], "rx", ms=9, mew=2)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.set_aspect("equal")
        import numpy as np
        st = 0.5 if span < 10 else 1.0
        ax.set_xticks(np.arange(round(x0 / st) * st, x1, st)); ax.set_yticks(np.arange(round(y0 / st) * st, y1, st))
        ax.tick_params(labelsize=6)
        plt.setp(ax.get_xticklabels(), rotation=90)
        ax.grid(True, lw=0.2, alpha=0.5)
    hs = [plt.Line2D([], [], color=col[n], lw=4, label="%s %s" % (ST.nm(n), n[-22:])) for n in w.nets]
    fig.legend(handles=hs, loc="lower center", ncol=min(5, len(hs)), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out)
    plt.close(fig)
