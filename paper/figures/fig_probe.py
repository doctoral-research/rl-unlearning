"""Figure 2: a learned view is admitted only when it is measured.

Held-out predictions against ground truth on MiniGrid-FourRooms. The
full-grid render determines the agent's position and the probe recovers
it. The egocentric observation does not determine it, so the probe
collapses onto the mean and the gate refuses the view.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import paperplot as pp  # noqa: E402

pp.setup("iclr")
D = json.loads((Path(__file__).resolve().parents[1] / "data" /
                "probe_predictions.json").read_text())
GATE = 0.9
WIDTH = 0.80          # of \textwidth, as included in main.tex
COLS = {"x": pp.BLUE, "y": pp.VERMILION}

fig, axes = pp.figure(width=WIDTH, height=2.25, ncols=2, sharey=True)
panels = [("full_grid", "Full-grid render", "a"),
          ("egocentric", r"Egocentric $7{\times}7{\times}3$", "b")]

for ax, (key, title, letter) in zip(axes, panels):
    d = D[key]
    ok = min(d["exact_match"]) >= GATE
    for i, coord in enumerate(("x", "y")):
        t = np.asarray(d[f"true_{coord}"], float)
        p = np.asarray(d[f"pred_{coord}"], float)
        j = pp.jitter(len(t), width=0.28, seed=i)
        ax.scatter(t + j, p, s=2.0, color=COLS[coord], alpha=0.22, lw=0,
                   zorder=2, rasterized=True)
    ax.plot([-1, 19], [-1, 19], color=pp.INK2, lw=0.7, ls=(0, (4, 2.5)), zorder=3)
    ax.set_xlim(-0.8, 18.8)
    ax.set_ylim(-1.5, 21.5)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("True coordinate")
    em = d["exact_match"]
    pp.panel_label(ax, letter, f"{title}, {'admitted' if ok else 'refused'}\n"
                               f"exact match {em[0]:.2f} / {em[1]:.2f}")
    ax.title.set_linespacing(1.35)
    ax._left_title.set_linespacing(1.35)

axes[0].set_ylabel("Predicted coordinate")
handles = [Line2D([], [], ls="none", marker="o", ms=4, mew=0, color=COLS[c],
                  label=f"${c}$") for c in ("x", "y")]
axes[0].legend(handles=handles, loc="lower right", handletextpad=0.1,
               borderaxespad=0.2, labelspacing=0.25)
pp.save(fig, Path(__file__).parent / "fig_probe.pdf")
