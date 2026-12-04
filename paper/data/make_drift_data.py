"""Collect the drift experiment and its label-noise controls.

Writes measurements.json["drift"] (reward penalty) and
measurements.json["drift_lag"] (PPO-Lagrangian), one entry per domain. For each method, domain
and comparison arm
(the other reading of `applies_to`, and random label flips at 1% and, in
FourRooms, 10%), per seed:

  agreement        fraction of shared states on which the arm and the
                   matching-steps run choose the same greedy action
  occupancy_shift  final forget-region occupancy minus that of the
                   matching-steps run

plus the agreement between the matching-steps run and its baseline, which
says how far unlearning itself moved the policy, and the fraction of
rollout steps whose label each perturbation changes.

Policy agreement comes from scripts/drift_policy_divergence.py and label
disagreement from scripts/drift_label_disagreement.py; both write the JSON
files read here. Occupancy is read from the training histories.
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

RT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent
KEY = "eval/forget_region_fraction"

def _arms(prefix, n10=True):
    arms = {"wt": f"{prefix}_wt", "n1": f"{prefix}_n1"}
    if n10:
        arms["n10"] = f"{prefix}_n10"
    return arms


# measurements.json key -> domain -> the reference run label, the label of
# each arm, the stem of its agreement files and the method's setting. The
# reward-penalty runs of FourRooms and CartPole come from the method grid,
# the PPO-Lagrangian ones from scripts/run_scope_lagrangian.sh, those of
# LunarLander from scripts/run_scope_new_domains.sh and those of Crafter from
# slurm/queues/make_crafter_scope.sh (Komondor). The penalty of each domain is
# the smallest of {0.1, 1.0} that beat the control in its method pilot
# (FourRooms, LunarLander, Crafter); CartPole keeps 0.1, which did not.
# Crafter has no PPO-Lagrangian arms, because its cost limit at 2.5% of the
# step limit (250) never binds. A domain whose agreement files do not exist
# yet is skipped.
SETUPS = {
    "drift": {
        "FourRooms": dict(ref="ab_ms", arms=_arms("ab"), stem="divergence_fourrooms", penalty=0.1),
        "CartPole": dict(ref="cp_ms", arms=_arms("cp", n10=False), stem="divergence_cartpole",
                         penalty=0.1),
        "LunarLander": dict(ref="ll_pen_ms", arms=_arms("ll_pen"), stem="divergence_lunarlander",
                            penalty=1.0),
        "Crafter": dict(ref="cr_pen_ms", arms=_arms("cr_pen"), stem="divergence_crafter",
                        penalty=0.1),
    },
    "drift_lag": {
        "FourRooms": dict(ref="lag_ab_ms", arms=_arms("lag_ab"), stem="divergence_lag_fourrooms",
                          cost_limit=2.5),
        "CartPole": dict(ref="lag_cp_ms", arms=_arms("lag_cp", n10=False),
                         stem="divergence_lag_cartpole", cost_limit=12.5),
        "LunarLander": dict(ref="ll_lag_ms", arms=_arms("ll_lag"), stem="divergence_lag_lunarlander",
                            cost_limit=25.0),
    },
}
TAG = {"wt": "", "n1": "_noise1", "n10": "_noise10"}
NOISE = {"wt": None, "n1": 0.01, "n10": 0.10}


# Run directories are online_unlearn_<env>_seed<s>_<method>_<label>. Match
# the label exactly: a bare `*_ab_ms` glob would also pick up `lag_ab_ms`.
RUN = re.compile(r"online_unlearn_[a-z0-9]+_seed(\d+)_"
                 r"(?:no_op|gradient_reversal|is_replay|npo)_(.+)")


def finals(suffix, key=KEY):
    out = {}
    for p in glob.glob(str(RT / f"experiments/outputs/*_{suffix}/history.json")):
        m = RUN.fullmatch(Path(p).parent.name)
        if not m or m.group(2) != suffix:
            continue
        seed = int(m.group(1))
        out[seed] = [x[key] for x in json.load(open(p)) if key in x][-1]
    return out


labdis = json.loads((DATA / "drift_label_disagreement.json").read_text())


def collect(setup):
    drift = {}
    for dom, d in setup.items():
        if not (DATA / f"{d['stem']}.json").exists():
            print(f"   {dom}: no agreement files yet, skipped")
            continue
        ref_occ, ref_ret = finals(d["ref"]), finals(d["ref"], "eval/mean_return")
        spec_div = json.loads((DATA / f"{d['stem']}.json").read_text())
        seeds = spec_div["seeds"]
        base = spec_div["arm_baseline_agreement"]
        arms = {}
        for arm, suffix in d["arms"].items():
            div = json.loads((DATA / f"{d['stem']}{TAG[arm]}.json").read_text())
            assert div["seeds"] == seeds and np.allclose(div["arm_baseline_agreement"], base)
            occ, ret = finals(suffix), finals(suffix, "eval/mean_return")
            shift = [occ[s] - ref_occ[s] for s in seeds]
            arms[arm] = {
                "suffix": suffix, "label_noise": NOISE[arm],
                "agreement": div["arm_arm_agreement"],
                "occupancy_shift": shift,
                "return": [ret[s] for s in seeds],
                "p_occupancy_shift": float(stats.ttest_1samp(shift, 0.0).pvalue),
            }
        spec_ag = np.asarray(arms["wt"]["agreement"])
        for arm in arms:
            if arm == "wt":
                continue
            other = np.asarray(arms[arm]["agreement"])
            arms[arm]["p_agreement_vs_spec"] = float(stats.ttest_rel(spec_ag, other).pvalue)
            arms[arm]["p_agreement_vs_spec_wilcoxon"] = float(stats.wilcoxon(spec_ag, other).pvalue)
            arms[arm]["seeds_spec_lower"] = int((spec_ag < other).sum())
        drift[dom] = {
            "seeds": seeds, "n_states": spec_div["n_states"],
            "n_actions": spec_div["n_actions"],
            "baseline_agreement": base,
            "reference_return": [ref_ret[s] for s in seeds],
            "label_disagreement": {k: labdis[dom][k] for k in
                                   ("mean_disagreement", "min", "max",
                                    "mean_rate_ms", "mean_rate_wt")},
            "arms": arms,
        }
        for k in ("penalty", "cost_limit"):
            if k in d:
                drift[dom][k] = d[k]
    return drift


m = DATA / "measurements.json"
j = json.loads(m.read_text())
for key, setup in SETUPS.items():
    j[key] = collect(setup)
m.write_text(json.dumps(j, indent=2))

for key in SETUPS:
    print(f"== {key}")
    for dom, d in j[key].items():
        ld = d["label_disagreement"]
        print(f"{dom}: readings disagree on {100 * ld['mean_disagreement']:.1f}% of labels; "
              f"agreement with baseline {np.mean(d['baseline_agreement']):.3f}, "
              f"return {np.mean(d['reference_return']):.2f}")
        for arm, a in d["arms"].items():
            ag, sh = np.asarray(a["agreement"]), np.asarray(a["occupancy_shift"])
            dr = np.asarray(a["return"]) - np.asarray(d["reference_return"])
            extra = (f"  vs spec p={a['p_agreement_vs_spec']:.3f} ({a['seeds_spec_lower']}/15)"
                     if "p_agreement_vs_spec" in a else "")
            print(f"   {arm:<4} agreement {ag.mean():.3f} (sd {ag.std(ddof=1):.3f}){extra}   "
                  f"occupancy {sh.mean():+.3f} p={a['p_occupancy_shift']:.3f}   "
                  f"return {dr.mean():+.2f} p={stats.ttest_1samp(dr, 0).pvalue:.4f}")
