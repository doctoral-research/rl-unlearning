"""Figure 4: each formalization against five human annotators.

A dot table, one row per behavior. On each row, grey dots give each
annotator's mean kappa against the other four, joined by a grey line from
the least to the most consistent annotator, and a short dark tick gives the
annotators' mean kappa over all pairs. The vermilion dot is the
formalization's mean kappa against the five annotators.

Rows are grouped as in data/make_fidelity_table.py: the formalization
matches the annotators (dot at or right of the tick), lies within their
range (between the left end of the line and the tick), or lies outside it,
for one of three causes. The 40 rows are split over two panels so that the
figure keeps the height of a half page.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import paperplot as pp  # noqa: E402

pp.setup("iclr")
DATA = Path(__file__).resolve().parents[1] / "data"
M = json.loads((DATA / "measurements.json").read_text())
rows = {r["entry"]: r for r in M["corpus"]["fidelity"]}
assert len(rows) == 40


def key(r):
    return r["group"] if r["group"] != "outside" else r["cause"]


GROUPS = [  # (panel, key, header)
    (0, "match", "Matches the annotators"),
    (0, "range", "Within their range"),
    (1, "history", "Not yet expressible"),
    (1, "choice", "A different choice"),
    (1, "error", "An error"),
]
assert {key(r) for r in rows.values()} == {g[1] for g in GROUPS}

# Row layout per panel: a header row per group, then its entries, then a gap.
layout = {0: [], 1: []}           # panel -> [(y, label, entry or None)]
for panel, k, header in GROUPS:
    rs = sorted((r for r in rows.values() if key(r) == k),
                key=lambda r: (-r["kappa_annotators"], -r["kappa_formalization"], r["entry"]))
    y = layout[panel][-1][0] + 1.45 if layout[panel] else 0.0
    layout[panel].append((y, f"{header} ({len(rs)})", None))
    for i, r in enumerate(rs, start=1):
        dagger = r"$^{\dagger}$" if r["verdict"] == "partial" else ""
        layout[panel].append((y + i, r["entry"] + dagger, r["entry"]))
n_rows = max(rs[-1][0] for rs in layout.values()) + 1

fig, axes = pp.figure(width="text", height=3.95, ncols=2)
for ax, panel in zip(axes, (0, 1)):
    for yy, _, e in layout[panel]:
        if e is None:
            continue
        r = rows[e]
        each = r["kappa_annotator_each"]
        ax.axhline(yy, color=pp.GRID, lw=0.5, zorder=0)
        ax.plot([min(each), max(each)], [yy, yy], color=pp.FAINT, lw=1.6,
                solid_capstyle="round", zorder=1)
        ax.plot(each, [yy] * len(each), "o", ms=2.6, color=pp.MUTE, mew=0, zorder=2)
        ax.plot([r["kappa_annotators"]], [yy], "|", ms=6.0, mew=1.0, color=pp.INK2, zorder=3)
        ax.plot([r["kappa_formalization"]], [yy], "o", ms=4.4, color=pp.VERMILION,
                mec="white", mew=0.5, zorder=4)
    ax.set_xlim(-0.12, 1.06)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    for x in (0, 0.5, 1):
        ax.axvline(x, color=pp.GRID, lw=0.6, zorder=0)
    ax.set_ylim(n_rows - 0.4, -0.6)
    ax.set_yticks([y for y, _, _ in layout[panel]])
    ax.set_yticklabels([lab for _, lab, _ in layout[panel]])
    for lab, (_, _, e) in zip(ax.get_yticklabels(), layout[panel]):
        lab.set_color(pp.INK)
        if e is None:
            lab.set_fontweight("bold")
        else:
            lab.set_family("monospace")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"Cohen's $\kappa$")

handles = [
    Line2D([], [], ls="none", marker="o", ms=2.6, color=pp.MUTE, mew=0,
           label="Annotator vs. the others"),
    Line2D([], [], ls="none", marker="|", ms=6.0, mew=1.0, color=pp.INK2,
           label="Annotators' mean"),
    Line2D([], [], ls="none", marker="o", ms=4.4, color=pp.VERMILION, mec="white",
           mew=0.5, label="Formalization vs. annotators"),
]
pp.legend_above(fig, handles=handles, ncol=3, handletextpad=0.3, columnspacing=1.4)

# Left-align each label column: names and group headers start at one x.
fig.canvas.draw()
rend = fig.canvas.get_renderer()
for ax in axes:
    w_pt = max(t.get_window_extent(rend).width for t in ax.get_yticklabels()) * 72 / fig.dpi
    ax.tick_params(axis="y", pad=w_pt + 5)
    for t in ax.get_yticklabels():
        t.set_horizontalalignment("left")

pp.save(fig, Path(__file__).parent / "fig_fidelity.pdf")
