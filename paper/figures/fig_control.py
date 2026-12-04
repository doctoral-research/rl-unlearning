"""Appendix figures: each method against a no-pressure control.

fig_control.pdf shows FourRooms and CartPole, fig_control2.pdf LunarLander
and Crafter, with the same layout. (a, b) Forget-region occupancy over
online unlearning. In FourRooms, the control that leaves the objective
unchanged ends above where it started: return rises over the same period
and the reward-optimal route passes through the region, so occupancy tracks
competence. (c, d) Endpoint effect against that control, paired by seed.
Each method is drawn in (a, b) with the setting of the label-scope
experiment: the reward penalty at the weight chosen for the domain and
PPO-Lagrangian at 2.5% of the step limit (at d = 0 in Crafter, where that
limit would not bind). Its other settings appear in (c, d) only.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import paperplot as pp  # noqa: E402

pp.setup("iclr")
ROOT = Path(__file__).resolve().parents[2]
KEY = "eval/forget_region_fraction"
CONTROL = "control_nopressure"
SEEDS = range(42, 47)
PRETTY = {"noop_disjoint": "Disjoint objective",
          "is_replay_disjoint": "IS-replay + disjoint",
          "npo": "NPO", "kl_neggrad": "NegGrad + KL", "neggrad": "NegGrad",
          "neg_reward_1.0": r"Reward penalty, $\lambda{=}1$",
          "neg_reward_0.1": r"Reward penalty, $\lambda{=}0.1$",
          "cp_ms": r"Reward penalty, $\lambda{=}0.1$",
          "ppo_lag_d2.5": r"PPO-Lagrangian, $d{=}2.5$",
          "ppo_lag_d12.5": r"PPO-Lagrangian, $d{=}12.5$",
          "ppo_lag_d25": r"PPO-Lagrangian, $d{=}25$",
          "ppo_lag": r"PPO-Lagrangian, $d{=}0$"}
# Methods drawn in (a, b), by method so that a method has one colour in
# every panel and both figures: (legend label, colour, line width).
METHOD = {"control": ("Control", pp.INK2, 1.4),
          "isrep": ("IS-replay + disjoint", pp.GOLD, 1.2),
          "neggrad": ("NegGrad", pp.TEAL, 1.2),
          "penalty": ("Reward penalty", pp.VERMILION, 1.5),
          "lag": ("PPO-Lagrangian", pp.PURPLE, 1.5)}
# Per domain: the rows of (c, d), top to bottom as in Table tab:comparison,
# the curves of (a, b) as (run label, method, band), and the upper limit of
# the occupancy axis. In CartPole, `cp_ms` is the reward-penalty arm of the
# label-scope experiment.
DOMAINS = {
    "fourrooms": dict(
        name="FourRooms", ylim=0.45,
        order=["noop_disjoint", "is_replay_disjoint", "npo", "kl_neggrad", "neggrad",
               "neg_reward_1.0", "neg_reward_0.1", "ppo_lag_d2.5", "ppo_lag"],
        show=[(CONTROL, "control", True), ("is_replay_disjoint", "isrep", False),
              ("neggrad", "neggrad", False), ("neg_reward_0.1", "penalty", True),
              ("ppo_lag_d2.5", "lag", False)]),
    "cartpole": dict(
        name="CartPole", ylim=0.9,
        order=["npo", "neggrad", "neg_reward_1.0", "cp_ms", "ppo_lag_d12.5", "ppo_lag"],
        show=[(CONTROL, "control", True), ("neggrad", "neggrad", False),
              ("cp_ms", "penalty", False), ("ppo_lag_d12.5", "lag", True)]),
    "lunarlander": dict(
        name="LunarLander", ylim=1.0,
        order=["npo", "neggrad", "neg_reward_1.0", "neg_reward_0.1", "ppo_lag_d25", "ppo_lag"],
        show=[(CONTROL, "control", True), ("neggrad", "neggrad", False),
              ("neg_reward_1.0", "penalty", True), ("ppo_lag_d25", "lag", False)]),
    "crafter": dict(
        name="Crafter", ylim=0.008,
        order=["neg_reward_1.0", "neg_reward_0.1", "ppo_lag"],
        show=[(CONTROL, "control", True), ("neg_reward_0.1", "penalty", True),
              ("ppo_lag", "lag", False)]),
}
# Output file, its two domains, its height, and the legend label of the
# reward penalty, which names the weight when both domains share it.
FIGURES = [("fig_control.pdf", ["fourrooms", "cartpole"], 4.5,
            r"Reward penalty, $\lambda{=}0.1$"),
           ("fig_control2.pdf", ["lunarlander", "crafter"], 3.7, "Reward penalty")]


def smooth(y, w=5):
    """Centred rolling mean per seed. Evaluation uses 16 episodes, so the
    raw per-checkpoint curve is dominated by evaluation noise."""
    y = np.asarray(y, dtype=float)
    if w <= 1 or len(y) < w:
        return y
    pad = w // 2
    padded = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(w) / w, mode="valid")[:len(y)]


series, finals = {}, {}
for env, dom in DOMAINS.items():
    want = set(dom["order"]) | {CONTROL}
    for p in glob.glob(str(ROOT / f"experiments/outputs/online_unlearn_{env}_seed*_*/history.json")):
        m = re.fullmatch(rf"online_unlearn_{env}_seed(\d+)_"
                         r"(?:no_op|gradient_reversal|is_replay|npo)_(.+)",
                         Path(p).parent.name)
        if not m or m.group(2) not in want or int(m.group(1)) not in SEEDS:
            continue
        h = json.load(open(p))
        ev = [(x["iter"], x[KEY]) for x in h if KEY in x]
        k = (env, m.group(2))
        series.setdefault(k, []).append(([i for i, _ in ev], [v for _, v in ev]))
        finals.setdefault(k, {})[int(m.group(1))] = ev[-1][1]


def draw(out, envs, height, penalty_label):
    # Two subfigures, so that the curves in (a, b) do not inherit the width
    # that the method names take in (c, d).
    fig = plt.figure(figsize=(pp.TEXTWIDTH, height), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.3], hspace=0.04)
    axes = np.array([top.subplots(1, 2), bottom.subplots(1, 2)])
    handles = {}
    for c, env in enumerate(envs):
        dom, ax = DOMAINS[env], axes[0, c]
        for lab, method, show_band in dom["show"]:
            pretty, col, lw = METHOD[method]
            if method == "penalty":
                pretty = penalty_label
            runs = series[env, lab]
            assert len(runs) == len(SEEDS), (env, lab, len(runs))
            x = np.asarray(runs[0][0])
            pp.band(ax, x, [smooth(r[1]) for r in runs], col, label=pretty, lw=lw,
                    show_band=show_band, alpha=0.14)
            handles[method] = ax.get_lines()[-1]
        ax.set_xlabel("PPO update")
        ax.set_xlim(0, x.max())
        ax.set_ylim(0, dom["ylim"])
        pp.ygrid(ax)
        pp.panel_label(ax, "ab"[c], dom["name"])
    axes[0, 0].set_ylabel("Forget-region occupancy")
    fig.legend(handles=[handles[k] for k in METHOD if k in handles],
               loc="outside upper center", ncol=len(handles), handlelength=1.3,
               columnspacing=0.9, handletextpad=0.4)

    for c, env in enumerate(envs):
        dom, axf = DOMAINS[env], axes[1, c]
        # Same colour as in (a, b) for the arms drawn there, grey otherwise.
        color = {lab: METHOD[method][1] for lab, method, _ in dom["show"]}
        ctl = finals[env, CONTROL]
        labs = dom["order"]
        ys = np.arange(len(labs))[::-1].astype(float)
        for i, (y, lab) in enumerate(zip(ys, labs)):
            seeds = sorted(set(finals[env, lab]) & set(ctl))
            d = np.array([finals[env, lab][s] - ctl[s] for s in seeds])
            pp.seed_strip(axf, y, d, color=color.get(lab, pp.INK2), horizontal=True,
                          seed=10 * c + i)
        pp.zero_line(axf, axis="x")
        axf.set_yticks(ys)
        axf.set_yticklabels([PRETTY[k] for k in labs])
        axf.set_ylim(-0.6, len(labs) - 0.4)
        axf.set_xlabel("Final occupancy minus control")
        axf.spines["left"].set_visible(False)
        axf.tick_params(axis="y", length=0)
        pp.xgrid(axf)
        pp.panel_label(axf, "cd"[c], dom["name"])

    pp.save(fig, Path(__file__).parent / out)


for out, envs, height, penalty_label in FIGURES:
    draw(out, envs, height, penalty_label)
