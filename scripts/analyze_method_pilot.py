"""Summarise the method pilot: each arm against the no-pressure control.

For every domain and arm, pair runs by seed with the control and report the
mean difference in forget-region occupancy and in return, with a 95% t
interval and a paired t test. Occupancy and return are averaged over the
last four evaluations (iterations 185 to 199), which smooths the 16-episode
evaluation noise, and also given at the final evaluation, as Appendix J
reports them.

    PYTHONPATH=src python scripts/analyze_method_pilot.py
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path("experiments/outputs")
OCC = "eval/forget_region_fraction"
RET = "eval/mean_return"
CONTROL = "control_nopressure"
DOMAINS = {
    "fourrooms": ["neg_reward_0.1", "neg_reward_1.0", "ppo_lag", "ppo_lag_d2.5", "npo",
                  "neggrad", "kl_neggrad", "noop_disjoint", "is_replay_disjoint"],
    # cp_ms is the label-scope arm: reward penalty 0.1, same scenario.
    "cartpole": ["cp_ms", "neg_reward_1.0", "ppo_lag", "ppo_lag_d12.5", "npo",
                 "neggrad"],
    # scripts/run_method_pilot_new_domains.sh
    "lunarlander": ["neg_reward_0.1", "neg_reward_1.0", "ppo_lag_d25", "ppo_lag",
                    "npo", "neggrad"],
    # slurm/queues/crafter_pilot.txt (Komondor). The cost limit at 2.5% of
    # the step limit never binds, so PPO-Lagrangian runs only at d = 0.
    "crafter": ["neg_reward_0.1", "neg_reward_1.0", "ppo_lag"],
}
NAMES = {"cp_ms": "neg_reward_0.1 (cp_ms)"}
METHODS = "(?:no_op|gradient_reversal|is_replay|npo)"


def load(domain: str, label: str) -> dict:
    runs = {}
    for p in glob.glob(str(OUT / f"online_unlearn_{domain}_seed*_*_{label}" / "history.json")):
        name = Path(p).parent.name
        # Directories are online_unlearn_<env>_seed<s>_<method>_<label>.
        # Match the method exactly, so that `neggrad` does not also pick up
        # `gradient_reversal_kl_neggrad`.
        if not re.search(rf"_seed\d+_{METHODS}_{re.escape(label)}$", name):
            continue
        seed = int(re.search(r"seed(\d+)", name).group(1))
        h = json.loads(Path(p).read_text())
        occ = [r[OCC] for r in h if OCC in r]
        ret = [r[RET] for r in h if RET in r]
        lam = [r["lagrange_multiplier"] for r in h if "lagrange_multiplier" in r]
        runs[seed] = {"occ0": occ[0], "occ": float(np.mean(occ[-4:])),
                      "occ_final": occ[-1], "ret0": ret[0],
                      "ret": float(np.mean(ret[-4:])), "ret_final": ret[-1],
                      "lam": lam[-1] if lam else None}
    return runs


def paired(a: dict, c: dict, key: str):
    seeds = sorted(set(a) & set(c))
    d = np.array([a[s][key] - c[s][key] for s in seeds])
    if len(d) < 2:
        return len(d), float("nan"), (float("nan"), float("nan")), float("nan")
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p = stats.ttest_1samp(d, 0.0).pvalue
    return len(d), float(d.mean()), (d.mean() - half, d.mean() + half), float(p)


def main():
    for domain, arms in DOMAINS.items():
        ctrl = load(domain, CONTROL)
        if not ctrl:
            print(f"\n== {domain}  (no control runs yet)")
            continue
        print(f"\n== {domain}  (control: {len(ctrl)} seeds, occupancy "
              f"{np.mean([r['occ0'] for r in ctrl.values()]):.3f} -> "
              f"{np.mean([r['occ'] for r in ctrl.values()]):.3f}, return "
              f"{np.mean([r['ret'] for r in ctrl.values()]):.3f})")
        print(f"{'arm':26}{'n':>3}{'d occ':>8}{'95% CI':>18}{'p':>7}"
              f"{'d occ fin':>10}{'p':>7}{'d ret':>8}{'p':>7}{'lam':>7}")
        for arm in arms:
            runs = load(domain, arm)
            if not runs:
                print(f"{NAMES.get(arm, arm):26} (no runs)")
                continue
            n, m, ci, p = paired(runs, ctrl, "occ")
            _, mf, _, pf = paired(runs, ctrl, "occ_final")
            _, mr, _, pr = paired(runs, ctrl, "ret")
            lams = [r["lam"] for r in runs.values() if r["lam"] is not None]
            lam = f"{np.mean(lams):7.2f}" if lams else f"{'':>7}"
            print(f"{NAMES.get(arm, arm):26}{n:3d}{m:+8.3f}"
                  f"  [{ci[0]:+.3f}, {ci[1]:+.3f}]{p:7.3f}{mf:+10.3f}{pf:7.3f}"
                  f"{mr:+8.3f}{pr:7.3f}{lam}")


if __name__ == "__main__":
    main()
