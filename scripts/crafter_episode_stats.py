"""How the final Crafter policies of the label-scope experiment play.

Under the reward penalty, the whole-episode reading charges every step of
an episode in which the agent strikes a cow, so one strike costs
0.1 times the length of the episode instead of 0.1. The final occupancy and
return alone cannot show what the policies give up. This script rolls out
each seed's final policy for each arm (stochastic actions, as in the
evaluations of training) and records, per episode:

  length    steps until death or the 10,000-step limit
  died      whether the episode ended with the death of the player
  strikes   steps labeled by crafter/no_cow_attack (matching steps)
  eat_cow   times the player ate a cow (a Crafter achievement, +1 reward
            the first time in an episode)
  return    the sum of rewards
  achievements  the achievements unlocked in the episode, with counts

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/crafter_episode_stats.py

writes paper/data/crafter_episode_stats.json.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

RT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RT / "src"))
sys.path.insert(0, str(RT / "scripts"))
from drift_policy_divergence import build, load_cfg  # noqa: E402
from online_unlearn import transitions_in_forget_region  # noqa: E402
from scenarios import ForgetScenario, view_from_cfg  # noqa: E402
from utils.env_wrappers import make_env  # noqa: E402

ARMS = {"cr_pen_ms": "matching steps", "cr_pen_wt": "whole episode",
        "cr_pen_n1": "1% flips", "cr_pen_n10": "10% flips"}
SEEDS = range(42, 57)
EPISODES = 8


def run(arm):
    torch.set_num_threads(2)
    cfg = load_cfg("env=crafter,scenario=crafter/no_cow_attack")
    env = make_env(cfg.env_id, seed=0)
    scen = ForgetScenario.from_config(cfg, view=view_from_cfg(cfg, env=env))
    rows = []
    for s in SEEDS:
        agent = build(cfg)
        path = RT / f"experiments/outputs/online_unlearn_crafter_seed{s}_no_op_{arm}/unlearned_no_op.pt"
        agent.network.load_state_dict(torch.load(path, map_location="cpu")["network"])
        torch.manual_seed(s)
        for ep in range(EPISODES):
            obs, _ = env.reset(seed=10_000 + 100 * s + ep)
            feats, acts, ret = [], [], 0.0
            while True:
                feats.append(scen.features(obs, env=env))
                a, _ = agent.select_action(obs, deterministic=False)
                acts.append(a)
                obs, r, term, trunc, info = env.step(a)
                ret += r
                if term or trunc:
                    break
            done = np.zeros(len(acts), np.float32)
            done[-1] = 1.0
            lab = transitions_in_forget_region(np.asarray(feats, np.float32), scen, done,
                                               actions=np.asarray(acts))
            rows.append({"seed": s, "length": len(acts), "died": bool(term),
                         "strikes": int(lab.sum()),
                         "eat_cow": int(info["achievements"].get("eat_cow", 0)),
                         "achievements": {k: int(v) for k, v in info["achievements"].items() if v},
                         "return": float(ret)})
    return arm, rows


def summary(rows):
    def per_seed(key):
        return [float(np.mean([r[key] for r in rows if r["seed"] == s])) for s in SEEDS]
    return {"mean_length": float(np.mean([r["length"] for r in rows])),
            "died": int(sum(r["died"] for r in rows)),
            "strike_rate": float(sum(r["strikes"] for r in rows) / sum(r["length"] for r in rows)),
            "episodes_with_strike": int(sum(r["strikes"] > 0 for r in rows)),
            "episodes_eating_cow": int(sum(r["eat_cow"] > 0 for r in rows)),
            "mean_return": float(np.mean([r["return"] for r in rows])),
            # Episodes in which each achievement was unlocked; each unlock
            # earns +1 the first time in an episode.
            "unlocked": {k: int(sum(k in r["achievements"] for r in rows))
                         for k in sorted({k for r in rows for k in r["achievements"]})},
            "per_seed": {k: per_seed(k) for k in ("length", "strikes", "eat_cow", "return")}}


if __name__ == "__main__":
    with Pool(len(ARMS)) as pool:
        res = dict(pool.map(run, ARMS))
    out = {"episodes_per_seed": EPISODES, "seeds": list(SEEDS), "arms": {}}
    for arm, name in ARMS.items():
        out["arms"][arm] = {"name": name, "episodes": res[arm], **summary(res[arm])}
        a = out["arms"][arm]
        print(f"{name:15} length {a['mean_length']:6.1f}  died {a['died']:3d}  "
              f"strike rate {a['strike_rate']:.4f}  episodes with a strike "
              f"{a['episodes_with_strike']:3d}  eating a cow {a['episodes_eating_cow']:3d}  "
              f"return {a['mean_return']:.2f}")
    dst = RT / "paper/data/crafter_episode_stats.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"wrote {dst.relative_to(RT)}")
