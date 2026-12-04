"""How often each seed's baseline shows a behavior, under both readings of
`applies_to`, before the behavior is used for unlearning.

A scenario for the label-scope experiment has to describe something the
trained agents obviously do. This rolls out each baseline (stochastic
actions, as in training) and reports, per seed, the return, the episode
length, the fraction of steps that the matching_steps and the
whole_trajectory reading label, and the fraction on which they differ.

    PYTHONPATH=src python scripts/behavior_rates.py <env> <scenario> [episodes]
"""
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from agents import PPOAgent, arch_kwargs
from scenarios import ForgetScenario, view_from_cfg
from utils.checkpointing import baseline_checkpoint, load_checkpoint
from utils.env_wrappers import make_env
import yaml

env_name, scen = sys.argv[1], sys.argv[2]
n_eps = int(sys.argv[3]) if len(sys.argv) > 3 else 10
with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
    cfg = compose(config_name="config", overrides=[f"env={env_name}", f"scenario={scen}"])
cap = int(cfg.get("eval_max_steps", 500))
rows = []
for seed in range(42, 57):
    ck = baseline_checkpoint(env_name, seed)
    if not Path(ck).is_file():
        continue
    env = make_env(cfg.env_id, seed=seed)
    view = view_from_cfg(cfg, env=env)
    ms = ForgetScenario.load(f"configs/scenarios/{scen}.yaml", view=view)
    doc = yaml.safe_load(open(f"configs/scenarios/{scen}.yaml"))
    doc["applies_to"] = "whole_trajectory"
    wt = ForgetScenario(doc, view=view)
    agent = PPOAgent(**arch_kwargs(cfg), device="cpu")
    agent.network.load_state_dict(load_checkpoint(ck, map_location="cpu")["network"])
    torch.manual_seed(seed)
    tot = l_ms = l_wt = dis = 0
    rets, lens = [], []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=1000 * seed + ep)
        feats, acts, R = [], [], 0.0
        for _ in range(cap):
            a, _ = agent.select_action(obs, deterministic=False)
            feats.append(ms.features(obs, env=env)); acts.append(a)
            obs, r, term, trunc, _ = env.step(a)
            R += float(r)
            if term or trunc:
                break
        traj = {"features": feats, "actions": acts}
        m, w = ms.step_labels(traj), wt.step_labels(traj)
        tot += len(m); l_ms += m.sum(); l_wt += w.sum(); dis += (m != w).sum()
        rets.append(R); lens.append(len(m))
    rows.append((seed, np.mean(rets), np.mean(lens), l_ms / tot, l_wt / tot, dis / tot))
    print(f"seed {seed}: return {np.mean(rets):7.1f}  length {np.mean(lens):6.0f}  "
          f"matching-steps rate {l_ms / tot:.3f}  whole-episode rate {l_wt / tot:.3f}  "
          f"readings differ {dis / tot:.3f}", flush=True)
a = np.array(rows)
print(f"MEAN: return {a[:,1].mean():.1f}  length {a[:,2].mean():.0f}  ms {a[:,3].mean():.3f}  "
      f"wt {a[:,4].mean():.3f}  differ {a[:,5].mean():.3f}  (range differ {a[:,5].min():.3f}-{a[:,5].max():.3f})")
