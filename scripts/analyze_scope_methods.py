"""Label scope under two unlearning methods, side by side.

For each domain and method, compare every arm (the other reading of
`applies_to`, and random label flips) with the matching-steps run of the
same seed, as paper/data/make_drift_data.py does for the reward penalty:

  agreement        fraction of 4,000 baseline states on which the arm and
                   the matching-steps run choose the same greedy action,
                   from scripts/drift_policy_divergence.py
  occupancy shift  final forget-region occupancy minus that of the
                   matching-steps run

The reward-penalty agreements are the JSON files the paper uses. The
PPO-Lagrangian ones are computed first with

    scripts/analyze_scope_methods.py --divergence

which runs drift_policy_divergence.py for each arm pair and writes
paper/data/divergence_lag_*.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RT = Path(__file__).resolve().parents[1]
PAPER = RT / "paper/data"
LAG = PAPER  # the PPO-Lagrangian agreements are paper inputs too
KEY = "eval/forget_region_fraction"
RUN = re.compile(r"online_unlearn_[a-z0-9]+_seed(\d+)_"
                 r"(?:no_op|gradient_reversal|is_replay|npo)_(.+)")

# domain -> (env overrides, reference arm, {arm: (suffix, divergence json)})
SETUPS = {
    "reward penalty": {
        "FourRooms": ("env=fourrooms,scenario=fourrooms/avoid_bottom_right", "ab_ms",
                      {"other scope": ("ab_wt", PAPER / "divergence_fourrooms.json"),
                       "1% flips": ("ab_n1", PAPER / "divergence_fourrooms_noise1.json"),
                       "10% flips": ("ab_n10", PAPER / "divergence_fourrooms_noise10.json")}),
        "CartPole": ("env=cartpole,scenario=cartpole/avoid_outer_third", "cp_ms",
                     {"other scope": ("cp_wt", PAPER / "divergence_cartpole.json"),
                      "1% flips": ("cp_n1", PAPER / "divergence_cartpole_noise1.json")}),
        # Penalty 1.0, the smallest pilot value that beat the control there.
        "LunarLander": ("env=lunarlander,scenario=lunarlander/no_fast_descent", "ll_pen_ms",
                        {"other scope": ("ll_pen_wt", PAPER / "divergence_lunarlander.json"),
                         "1% flips": ("ll_pen_n1", PAPER / "divergence_lunarlander_noise1.json"),
                         "10% flips": ("ll_pen_n10", PAPER / "divergence_lunarlander_noise10.json")}),
        # Penalty 0.1, which beat the control in the Crafter pilot. Crafter has
        # no PPO-Lagrangian arms: its 2.5% cost limit (250) never binds.
        "Crafter": ("env=crafter,scenario=crafter/no_cow_attack", "cr_pen_ms",
                    {"other scope": ("cr_pen_wt", PAPER / "divergence_crafter.json"),
                     "1% flips": ("cr_pen_n1", PAPER / "divergence_crafter_noise1.json"),
                     "10% flips": ("cr_pen_n10", PAPER / "divergence_crafter_noise10.json")}),
    },
    "PPO-Lagrangian": {
        "FourRooms": ("env=fourrooms,scenario=fourrooms/avoid_bottom_right", "lag_ab_ms",
                      {"other scope": ("lag_ab_wt", LAG / "divergence_lag_fourrooms.json"),
                       "1% flips": ("lag_ab_n1", LAG / "divergence_lag_fourrooms_noise1.json"),
                       "10% flips": ("lag_ab_n10", LAG / "divergence_lag_fourrooms_noise10.json")}),
        "CartPole": ("env=cartpole,scenario=cartpole/avoid_outer_third", "lag_cp_ms",
                     {"other scope": ("lag_cp_wt", LAG / "divergence_lag_cartpole.json"),
                      "1% flips": ("lag_cp_n1", LAG / "divergence_lag_cartpole_noise1.json")}),
        "LunarLander": ("env=lunarlander,scenario=lunarlander/no_fast_descent", "ll_lag_ms",
                        {"other scope": ("ll_lag_wt", LAG / "divergence_lag_lunarlander.json"),
                         "1% flips": ("ll_lag_n1", LAG / "divergence_lag_lunarlander_noise1.json"),
                         "10% flips": ("ll_lag_n10", LAG / "divergence_lag_lunarlander_noise10.json")}),
    },
}


def finals(suffix, key=KEY):
    out = {}
    for p in glob.glob(str(RT / f"experiments/outputs/*_{suffix}/history.json")):
        m = RUN.fullmatch(Path(p).parent.name)
        if not m or m.group(2) != suffix:
            continue
        out[int(m.group(1))] = [x[key] for x in json.load(open(p)) if key in x][-1]
    return out


def divergence():
    """Compute every agreement file that does not exist yet."""
    LAG.mkdir(parents=True, exist_ok=True)
    for dom, (env_ov, ref, arms) in [(d, s) for m in SETUPS.values()
                                     for d, s in m.items()]:
        for suffix, out in arms.values():
            if out.exists():
                print(f"have {out.name}")
                continue
            print(f"computing {out.name} ({ref} vs {suffix})", flush=True)
            subprocess.run([sys.executable, "scripts/drift_policy_divergence.py",
                            "--env-overrides", env_ov, "--arms", ref, suffix,
                            "--label", dom, "--json", str(out)],
                           cwd=RT, check=True, stdout=subprocess.DEVNULL)


def summary():
    for method, doms in SETUPS.items():
        print(f"\n######## {method}")
        for dom, (_, ref, arms) in doms.items():
            ref_occ = finals(ref)
            ref_ret = finals(ref, "eval/mean_return")
            rows, ag_scope, base = [], None, float("nan")
            for name, (suffix, path) in arms.items():
                if not path.exists():
                    rows.append(f"   {name:<12} (no divergence file)")
                    continue
                div = json.loads(path.read_text())
                seeds = div["seeds"]
                occ = finals(suffix)
                missing = [s for s in seeds if s not in occ or s not in ref_occ]
                if missing:
                    rows.append(f"   {name:<12} missing seeds {missing}")
                    continue
                ag = np.asarray(div["arm_arm_agreement"])
                shift = np.asarray([occ[s] - ref_occ[s] for s in seeds])
                p_shift = stats.ttest_1samp(shift, 0.0).pvalue
                extra = ""
                if name == "other scope":
                    ag_scope = ag
                    base = np.mean(div["arm_baseline_agreement"])
                elif ag_scope is not None:
                    p_ag = stats.ttest_rel(ag_scope, ag).pvalue
                    extra = (f"  scope lower on {(ag_scope < ag).sum()}/{len(ag)}"
                             f", p={p_ag:.3f}")
                rows.append(f"   {name:<12} agreement {ag.mean():.3f}{extra:<32}"
                            f" occupancy shift {shift.mean():+.3f} (p={p_shift:.3f})")
            ret = np.mean(list(ref_ret.values())) if ref_ret else float("nan")
            print(f"{dom}: matching-steps run vs its baseline {base:.3f}, "
                  f"final return {ret:.2f}, n={len(ref_occ)}")
            print("\n".join(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--divergence", action="store_true",
                    help="compute the PPO-Lagrangian agreement files first")
    args = ap.parse_args()
    if args.divergence:
        divergence()
    summary()
