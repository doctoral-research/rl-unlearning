"""paperplot: publication figures that print at their true size.

Copy this file and check_figure.py next to the figure scripts of a paper.

    import paperplot as pp
    pp.setup("iclr")                       # fonts, sizes, line weights
    fig, (a, b) = pp.figure(ncols=2, height=2.0)
    ...
    pp.panel_label(a, "a", "Training return")
    pp.save(fig, "fig_results.pdf")        # checks layout, then saves

The figure is created at the width it prints at, laid out with constrained
layout, and saved without a tight bounding box. Include it in LaTeX with
\\includegraphics{fig_results.pdf} and no width, or with exactly that width,
so that 8 pt in the script is 8 pt on the page.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------- page sizes
# Text-block widths in inches: (full width, single column or None).
VENUES = {
    "iclr": (5.5, None),
    "neurips": (5.5, None),
    "icml": (6.75, 3.25),
    "aistats": (6.75, 3.25),
    "aaai": (7.0, 3.3),
    "cvpr": (6.875, 3.25),
    "acl": (6.3, 3.03),
    "jmlr": (6.0, None),
    "arxiv": (6.5, None),           # article class with 1in margins
}
TEXTWIDTH, COLUMNWIDTH = VENUES["iclr"][0], None

# ------------------------------------------------------------------- colour
# Neutrals carry text, axes and context. Colour is for data only.
INK = "#222222"        # labels, titles, primary text
INK2 = "#555555"       # tick labels, secondary text
MUTE = "#9A9A9A"       # context series, reference lines, seed dots
FAINT = "#C8C8C8"      # connectors, separators
GRID = "#E6E6E6"       # grid lines
WASH = "#F3F3F3"       # background bands

# Categorical, in this order. Validated with check_palette.py: every pair is
# >= 17 apart in OKLab x100 under normal vision and >= 11 under simulated
# protanopia, deuteranopia and tritanopia. GOLD and TEAL are 2.2:1 and
# 2.5:1 against white, so use them for lines of 1.2 pt or more, filled
# markers or fills, not hairlines.
BLUE = "#2A5B8C"
VERMILION = "#CF5B3C"
GOLD = "#E0A43A"
TEAL = "#62B39C"
PURPLE = "#A26DB3"
CATEGORICAL = [BLUE, VERMILION, GOLD, TEAL, PURPLE]

# One hue for "the thing the figure is about", grey for everything it is
# compared against. Most paper figures need nothing more.
FOCUS = VERMILION
CONTEXT = MUTE


def sequential(color=BLUE, n=256, name="seq"):
    """Single-hue ramp from near-white to `color` (magnitudes, heatmaps)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, ["#F7F7F7", color], N=n)


def diverging(lo=BLUE, hi=VERMILION, n=256, name="div"):
    """Two hues through a neutral grey midpoint (signed quantities)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, [lo, "#EDEDED", hi], N=n)


# ------------------------------------------------------------------ setup
SIZE = 8.0             # labels, legends, panel titles
SMALL = 7.0            # tick labels and annotations
# Two sizes, plus bold for panel letters. The checker warns above three.


def setup(venue: str = "iclr", font: str = "sans", size: float = 8.0):
    """Set rcParams for the venue. `font` is "sans" (Helvetica-like, the
    modern default) or "serif" (Times-like, to match the body text)."""
    global TEXTWIDTH, COLUMNWIDTH, SIZE, SMALL
    TEXTWIDTH, COLUMNWIDTH = VENUES[venue]
    SIZE, SMALL = size, size - 1.0
    if font == "sans":
        fam = {"font.family": "sans-serif",
               "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial",
                                   "Liberation Sans", "DejaVu Sans"],
               "mathtext.fontset": "custom",
               "mathtext.rm": "Nimbus Sans",
               "mathtext.it": "Nimbus Sans:italic",
               "mathtext.bf": "Nimbus Sans:bold",
               "mathtext.sf": "Nimbus Sans",
               "mathtext.tt": "Nimbus Mono PS",
               "mathtext.cal": "Nimbus Sans:italic",
               "mathtext.fallback": "stixsans"}
    else:
        fam = {"font.family": "serif",
               "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral",
                              "DejaVu Serif"],
               "mathtext.fontset": "stix"}
    mpl.rcParams.update({
        **fam,
        "font.monospace": ["Nimbus Mono PS", "Courier New", "DejaVu Sans Mono"],
        "font.size": SIZE,
        "axes.labelsize": SIZE,
        "axes.titlesize": SIZE,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.titlepad": 5.0,
        "axes.labelpad": 3.0,
        "legend.fontsize": SIZE,
        "legend.title_fontsize": SIZE,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.0,
        "lines.solid_capstyle": "round",
        "patch.linewidth": 0.0,
        "errorbar.capsize": 0.0,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.4,
        "legend.borderaxespad": 0.3,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "savefig.dpi": 600,                 # only affects rasterized parts
        "savefig.bbox": None,               # never 'tight': it rescales type
        "savefig.facecolor": "white",
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 2 / 72,
        "figure.constrained_layout.w_pad": 2 / 72,
        "figure.constrained_layout.hspace": 0.04,
        "figure.constrained_layout.wspace": 0.04,
        "pdf.fonttype": 42,                 # embed TrueType, editable text
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def figure(width="text", height=2.2, nrows=1, ncols=1, **subplots_kw):
    """A figure at its printed size. `width` is "text", "column", a
    fraction of the text width (0 < w <= 1) or inches (> 1)."""
    if width == "text":
        w = TEXTWIDTH
    elif width == "column":
        if COLUMNWIDTH is None:
            raise ValueError("this venue has a single column")
        w = COLUMNWIDTH
    elif 0 < float(width) <= 1:
        w = float(width) * TEXTWIDTH
    else:
        w = float(width)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, height),
                             layout="constrained", **subplots_kw)
    return fig, axes


# ---------------------------------------------------------------- helpers
def panel_label(ax, letter: str, title: str | None = None):
    """Bold panel letter at the top left of the axes, optionally followed by
    a short title in regular weight. It is the axes' left title, so
    constrained layout reserves room for it and it aligns across a row."""
    s = rf"$\mathbf{{({letter})}}$"
    ax.set_title(f"{s}  {title}" if title else s, loc="left", fontsize=SIZE)
    return ax


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def zero_line(ax, axis="y", value=0.0):
    """Reference line at a meaningful value (zero effect, chance level)."""
    f = ax.axhline if axis == "y" else ax.axvline
    f(value, color=INK2, lw=0.6, zorder=1)


def direct_labels(ax, ys, texts, colors=None, x=None, pad_pt=10.0,
                  min_gap_pt=None):
    """Label lines at their right end, outside the data, spreading labels
    vertically so that they never touch. `ys` are the data y values at the
    line ends. Labels are set in ink, with a short leader in the series
    colour from the line end to the label.

    Positions are offsets in points from the line ends, solved again after
    each layout pass, because constrained layout makes room for the labels
    and so moves the axes they were computed in."""
    fig = ax.figure
    if x is None:
        x = ax.get_xlim()[1]
    colors = colors or [INK2] * len(ys)
    gap_pt = min_gap_pt or SIZE * 1.4
    anns = [ax.annotate(t, xy=(x, y), xytext=(pad_pt, 0),
                        textcoords="offset points", va="center", ha="left",
                        fontsize=SIZE, color=INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.8,
                                        shrinkA=1.5, shrinkB=1.0))
            for y, t, c in zip(ys, texts, colors)]
    for _ in range(3):
        fig.canvas.draw()
        to_pt = 72.0 / fig.dpi
        ends = ax.transData.transform(np.column_stack([np.full(len(ys), x), ys]))
        y0 = ends[:, 1] * to_pt
        order = np.argsort(y0)
        pos = y0[order].copy()
        for _ in range(500):                  # push apart, keep centred
            moved = False
            for i in range(1, len(pos)):
                g = pos[i] - pos[i - 1]
                if g < gap_pt:
                    d = (gap_pt - g) / 2
                    pos[i - 1] -= d
                    pos[i] += d
                    moved = True
            if not moved:
                break
        for k, i in enumerate(order):
            anns[i].xyann = (pad_pt, pos[k] - y0[i])
    return anns


def jitter(n, width=0.22, seed=0):
    """Deterministic horizontal offsets for strip plots."""
    rng = np.random.default_rng(seed)
    return (rng.random(n) - 0.5) * 2 * width


def t_ci(values, level=0.95):
    """Mean and half-width of the t interval over seeds."""
    from scipy import stats
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    m = v.mean()
    if n < 2:
        return m, np.nan
    h = stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return m, h


def seed_strip(ax, x, values, color=INK, dot_color=MUTE, horizontal=False,
               width=0.07, seed=0, size=7.0, marker_size=4.6, lw=1.8,
               split=0.11):
    """Individual seeds as small dots, with the mean and its 95% t interval
    beside them. `split` moves the dots to one side of the category and the
    summary to the other, so that neither hides the other. Set split=0 to
    draw the summary on top of the dots."""
    v = np.asarray(values, float)
    j = jitter(len(v), width, seed)
    m, h = t_ci(v)
    xd, xs = x - split, x + split * 0.6
    if horizontal:
        ax.scatter(v, xd + j, s=size, color=dot_color, alpha=0.75, lw=0, zorder=2)
        ax.plot([m - h, m + h], [xs, xs], color=color, lw=lw, zorder=3,
                solid_capstyle="butt")
        ax.plot([m], [xs], "o", color=color, ms=marker_size, mec="white",
                mew=0.6, zorder=4)
    else:
        ax.scatter(xd + j, v, s=size, color=dot_color, alpha=0.75, lw=0, zorder=2)
        ax.plot([xs, xs], [m - h, m + h], color=color, lw=lw, zorder=3,
                solid_capstyle="butt")
        ax.plot([xs], [m], "o", color=color, ms=marker_size, mec="white",
                mew=0.6, zorder=4)
    return m, h


def band(ax, x, runs, color, label=None, ls="-", lw=1.4, alpha=0.15,
         show_band=True):
    """Mean over runs with a 95% t band. `runs` is (n_runs, len(x))."""
    a = np.asarray(runs, float)
    m = a.mean(0)
    if show_band and a.shape[0] > 1:
        from scipy import stats
        h = (stats.t.ppf(0.975, a.shape[0] - 1) * a.std(0, ddof=1)
             / np.sqrt(a.shape[0]))
        ax.fill_between(x, m - h, m + h, color=color, alpha=alpha, lw=0,
                        zorder=2)
    ax.plot(x, m, color=color, lw=lw, ls=ls, label=label, zorder=3)
    return m


def legend_above(fig_or_ax, handles=None, ncol=None, **kw):
    """One-row legend above the axes (or the whole figure), outside the
    data, in the layout."""
    if hasattr(fig_or_ax, "legend") and hasattr(fig_or_ax, "transAxes"):
        ax = fig_or_ax
        h, lab = ax.get_legend_handles_labels() if handles is None else (handles, None)
        return ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.02),
                         ncol=ncol or len(h), borderaxespad=0, **kw)
    fig = fig_or_ax
    return fig.legend(handles=handles, loc="outside upper center",
                      ncol=ncol or len(handles), **kw)


# ------------------------------------------------------------------- save
def save(fig, path, check=True, strict=True, target_width=None, png=False):
    """Check the layout, then save as vector PDF without a creation date
    (so unchanged figures rebuild byte for byte). With strict=True, layout
    errors stop the build."""
    path = Path(path)
    if check:
        try:
            from check_figure import check as _check, format_report
        except ImportError:
            _check = None
        if _check is not None:
            w = target_width or fig.get_size_inches()[0]
            issues = _check(fig, target_width=w, savefig_kwargs={"bbox_inches": None})
            if issues:
                print(format_report(issues, path.name, fig, w))
            if strict and any(i.severity == "error" for i in issues):
                raise SystemExit(f"layout errors in {path.name}")
    meta = {"CreationDate": None} if path.suffix == ".pdf" else {}
    fig.savefig(path, metadata=meta or None, bbox_inches=None)
    if png:
        fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches=None)
    plt.close(fig)
    print(f"  wrote {path}")
