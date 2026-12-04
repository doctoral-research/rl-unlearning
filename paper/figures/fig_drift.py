"""Figure 4: the scope of a label against random label noise, in four
domains and under two unlearning methods.

A dot table: one row of panels per domain and one column per measure.
Within a domain, the rows are grouped by method. Each arm is compared with
the run of the same method that labels matching steps only, seed by seed.
Agreement is how often the two policies choose the same action on a common
set of states. Random label flips already move the policy about as far as
unlearning itself did (dashed segment). The shifts in final forget-region
occupancy and return are differences to the matching-steps run, on a
separate scale for each domain, because their spreads and return ranges
differ by orders of magnitude. Crafter has no PPO-Lagrangian rows: its cost
limit at 2.5% of the step limit never binds there.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import paperplot as pp  # noqa: E402

pp.setup("iclr")
DATA = Path(__file__).resolve().parents[1] / "data"
M = json.loads((DATA / "measurements.json").read_text())
METHODS = [("Reward penalty", M["drift"]), ("PPO-Lagrangian", M["drift_lag"])]

NAME = {"wt": "Other scope", "n1": "1% flips", "n10": "10% flips"}
COL = {"wt": pp.VERMILION, "n1": pp.BLUE, "n10": pp.BLUE}
DOMS = ["FourRooms", "CartPole", "LunarLander", "Crafter"]
MEASURES = [("agreement", "Action agreement"),
            ("occupancy_shift", "Occupancy shift"),
            ("return_shift", "Return shift")]


def rows(dom):
    """Top-to-bottom rows of one domain: (label, method data or None, arm)."""
    out = []
    for mname, d in METHODS:
        if dom not in d:
            continue
        out.append((mname, None, None))
        out += [(NAME[a], d[dom], a) for a in ("wt", "n1", "n10") if a in d[dom]["arms"]]
    return out


def values(d, arm, key):
    a = d["arms"][arm]
    if key == "return_shift":
        return np.asarray(a["return"]) - np.asarray(d["reference_return"])
    return np.asarray(a[key])


assert all(dom in M["drift"] for dom in DOMS), [d for d in DOMS if d not in M["drift"]]
n_rows = [len(rows(dom)) for dom in DOMS]
fig, axes = pp.figure(width="text", height=5.9, nrows=len(DOMS), ncols=3,
                      gridspec_kw={"height_ratios": [n + 2.2 for n in n_rows],
                                   "width_ratios": [1.15, 1, 1]})
fig.get_layout_engine().set(hspace=0.03, wspace=0.04)
for r, dom in enumerate(DOMS):
    rr = rows(dom)
    ys = np.arange(len(rr))[::-1].astype(float)
    for c, (key, xlabel) in enumerate(MEASURES):
        ax = axes[r, c]
        group = []
        for i, (y, (label, d, arm)) in enumerate(zip(ys, rr)):
            if d is None:
                group = []
                continue
            pp.seed_strip(ax, y, values(d, arm, key), color=COL[arm],
                          horizontal=True, seed=31 * r + 7 * c + i)
            group.append(y)
            last_of_group = i + 1 == len(rr) or rr[i + 1][1] is None
            if key == "agreement" and last_of_group:
                # Agreement of this method's matching-steps run with its
                # baseline, over the rows of the method.
                b = float(np.mean(d["baseline_agreement"]))
                ax.plot([b, b], [min(group) - 0.4, max(group) + 0.4],
                        color=pp.INK2, lw=0.9, ls=(0, (3, 2)), zorder=1)
        if key == "agreement":
            ax.set_xlim(0.0, 1.0)
        else:
            pp.zero_line(ax, axis="x")
        ax.set_yticks(ys)
        ax.set_ylim(-0.6, len(rr) - 0.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        if c == 0:
            ax.set_yticklabels([lab for lab, _, _ in rr])
            for t, (_, d, _) in zip(ax.get_yticklabels(), rr):
                if d is None:
                    t.set_fontweight("bold")
                    t.set_color(pp.INK)
            pp.panel_label(ax, "abcd"[r], dom)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel(xlabel)
        pp.xgrid(ax)

pp.save(fig, Path(__file__).parent / "fig_drift.pdf")
