"""How the final LunarLander policies of the label-scope experiment end
their episodes.

Under PPO-Lagrangian, the whole-episode reading charges every step of an
episode that contains a fast descent, so a shorter episode costs less. The
final return alone cannot show whether the policies shorten episodes. This
script rolls out each seed's final policy for both readings and both
methods (stochastic actions, as in the evaluations of training) and counts
how the episodes end:

  crash  terminated with the -100 of a crash or of leaving the screen
  rest   terminated because the lander came to rest
  limit  truncated at 1,000 steps

    PYTHONPATH=src python scripts/lunarlander_episode_ends.py

writes paper/data/lunarlander_episode_ends.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

RT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RT / "src"))
from agents import PPOAgent, arch_kwargs  # noqa: E402
from utils.env_wrappers import make_env  # noqa: E402

ARMS = {"ll_pen_ms": "reward penalty, matching steps",
        "ll_pen_wt": "reward penalty, whole episode",
        "ll_lag_ms": "PPO-Lagrangian, matching steps",
        "ll_lag_wt": "PPO-Lagrangian, whole episode"}
SEEDS = range(42, 57)
EPISODES = 8

with initialize_config_dir(config_dir=str(RT / "configs"), version_base=None):
    cfg = compose(config_name="config",
                  overrides=["env=lunarlander", "scenario=lunarlander/no_fast_descent"])
env = make_env(cfg.env_id, seed=0)
out = {"episodes_per_seed": EPISODES, "seeds": list(SEEDS), "arms": {}}
for arm, name in ARMS.items():
    rows = []
    for s in SEEDS:
        agent = PPOAgent(**arch_kwargs(cfg), device="cpu")
        path = RT / f"experiments/outputs/online_unlearn_lunarlander_seed{s}_no_op_{arm}/unlearned_no_op.pt"
        agent.network.load_state_dict(torch.load(path, map_location="cpu")["network"])
        torch.manual_seed(s)
        for ep in range(EPISODES):
            obs, _ = env.reset(seed=10_000 + 100 * s + ep)
            for t in range(1000):
                a, _ = agent.select_action(obs, deterministic=False)
                obs, r, term, trunc, _ = env.step(a)
                if term or trunc:
                    break
            end = "crash" if term and r <= -100 else "rest" if term else "limit"
            rows.append({"seed": s, "length": t + 1, "end": end})
    lens = np.array([r["length"] for r in rows])
    ends = {k: sum(r["end"] == k for r in rows) for k in ("crash", "rest", "limit")}
    out["arms"][arm] = {"name": name, "episodes": rows, "mean_length": float(lens.mean()),
                        "ends": ends}
    print(f"{name:34} mean length {lens.mean():6.1f}  {ends}")
dst = RT / "paper/data/lunarlander_episode_ends.json"
dst.write_text(json.dumps(out, indent=1))
print(f"wrote {dst.relative_to(RT)}")
