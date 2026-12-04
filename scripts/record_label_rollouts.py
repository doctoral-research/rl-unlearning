"""Record the labeled episodes of the corpus entries added for the
expansion to 40 behaviors.

Every new entry is a behavior of the trained baselines, so its episodes
come from them: seeds 42-56, actions sampled from the policy (as in the
rollouts that online unlearning trains on), and a fixed evaluation seed
per episode. Per environment, this builds one pool of episodes and, for
each entry, takes two of them in seed order:

  - the first episode in which the entry's formalization labels a step,
    cropped to a window that starts 20 steps before that step;
  - the first episode in which it labels no step, cropped to a window
    that starts at the first step. When the formalization labels a step
    in every episode of the pool, the second labeled episode is used.

An entry whose formalization is partial in a way that lets it fire on
episodes without the behavior chooses its episodes from the game's own
record of the behavior instead (WITNESS below).

Windows are 100 steps long in Crafter, LunarLander and CartPole.
FourRooms episodes (at most 100 steps) are kept whole, because one entry
is about how an episode ends, and since they are short, a FourRooms entry
takes the first two labeled episodes and the first unlabeled one.

The output is a labeling task per entry, in the format of
scripts/make_label_task.py: features and actions per step, every label
null. It holds no labels of the formalization, so that a reader of the
task cannot see the specification. For Crafter, a sidecar file holds what
the player sees at each step (the 9 by 7 cells around the player, with
creatures and plants), from which the labeling desk draws the scene.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/record_label_rollouts.py
"""
from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import yaml

RT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RT / "src"))

ENTRIES = {
    "crafter": ["no_cow_attack", "no_daytime_napping", "no_tree_cutting", "no_sapling_planting",
                "no_sapling_gathering", "no_zombie_contact", "no_night_wandering",
                "no_extra_tables", "no_dehydration", "no_idling", "no_low_health",
                "no_sleeping_near_zombies", "no_zombie_fighting"],
    "lunarlander": ["no_fast_descent", "no_firing_on_ground", "no_engine_flicker",
                    "no_drift_from_pad", "no_one_leg_rocking", "no_sideways_speed"],
    "cartpole": ["no_drift_from_center", "no_jerky_pushing", "no_pole_lean"],
    "fourrooms": ["no_dithering", "no_wasted_actions", "no_aimless_wandering"],
}
# Hydra overrides (the training composition), episodes per seed, step
# limit, window length (None keeps whole episodes).
SETUPS = {
    "crafter": (["env=crafter", "scenario=crafter/no_cow_attack"], 2, 10000, 100),
    "lunarlander": (["env=lunarlander", "scenario=lunarlander/no_fast_descent"], 2, 1000, 100),
    "cartpole": (["env=cartpole", "scenario=cartpole/avoid_outer_third"], 1, 500, 100),
    "fourrooms": (["env=fourrooms", "scenario=fourrooms/avoid_bottom_right"], 3, 100, None),
}
SEEDS = range(42, 57)
ARROW_DIRS = {(-1, 0): 0, (1, 0): 1, (0, -1): 2, (0, 1): 3}
LEAD = 20


def cfg_for(env_name):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(RT / "configs"), version_base=None):
        return compose(config_name="config", overrides=SETUPS[env_name][0])


def make(cfg):
    from utils.env_wrappers import make_env
    return make_env(cfg.env_id, seed=0, obs_encoding=cfg.get("obs_encoding", "image"),
                    fixed_goal_pos=cfg.get("fixed_goal_pos", None),
                    include_pos=cfg.get("include_pos", True))


def crafter_scene(env):
    """The cells the player sees, as material codes of the view
    (benchmark/views/crafter.yaml), with the creatures and plants on them."""
    from scenarios.views import CRAFTER_MATERIALS
    g = env.crafter
    p, world = g._player, g._world
    px, py = int(p.pos[0]), int(p.pos[1])
    mats, objs = [], []
    for dy in range(-3, 4):
        row = []
        for dx in range(-4, 5):
            x, y = px + dx, py + dy
            if not (0 <= x < world.area[0] and 0 <= y < world.area[1]):
                row.append(-1)
                continue
            m, o = world[(x, y)]
            row.append(CRAFTER_MATERIALS.index(m) if m in CRAFTER_MATERIALS else -1)
            if o is not None and o is not p:
                kind = type(o).__name__.lower()
                # A plant's ripeness and an arrow's flight direction
                # (0 left, 1 right, 2 up, 3 down) pick their sprites.
                extra = (int(bool(getattr(o, "ripe", False))) if kind == "plant" else
                         ARROW_DIRS.get((int(o.facing[0]), int(o.facing[1])), 2) if kind == "arrow" else 0)
                objs.append([dx, dy, kind, extra])
        mats.append(row)
    return {"m": mats, "o": objs, "f": [int(p.facing[0]), int(p.facing[1])],
            "s": int(bool(p.sleeping)), "d": round(float(world.daylight), 3)}


def rollouts(args):
    """All pool episodes of one seed's baseline."""
    env_name, seed = args
    torch.set_num_threads(1)
    from agents import PPOAgent, arch_kwargs
    from scenarios import view_from_cfg
    from utils.checkpointing import baseline_checkpoint, load_checkpoint
    _, n_eps, max_steps, _ = SETUPS[env_name]
    cfg = cfg_for(env_name)
    env = make(cfg)
    view = view_from_cfg(cfg, env=env)
    agent = PPOAgent(**arch_kwargs(cfg), device="cpu")
    agent.network.load_state_dict(load_checkpoint(
        RT / baseline_checkpoint(cfg.env_name, seed), map_location="cpu")["network"])
    torch.manual_seed(seed)
    out = []
    for ep in range(n_eps):
        obs, info = env.reset(seed=30_000 + 100 * seed + ep)
        feats, acts, rews, scenes = [], [], [], []
        layout = fourrooms_layout(env) if env_name == "fourrooms" else None
        for _ in range(max_steps):
            feats.append([float(v) for v in view.extract(obs=obs, info=info, env=env)])
            if env_name == "crafter":
                scenes.append(crafter_scene(env))
            a, _ = agent.select_action(obs, deterministic=False)
            a = int(a)
            acts.append(a)
            obs, r, term, trunc, info = env.step(a)
            rews.append(float(r))
            if term or trunc:
                break
        out.append({"seed": seed, "episode": ep, "features": feats, "actions": acts,
                    "rewards": rews, "scenes": scenes, "terminated": bool(term),
                    "layout": layout})
    return out


def fourrooms_layout(env):
    """The doorway cells and the goal of this episode's maze. MiniGrid
    draws the doorways anew at every reset."""
    from minigrid.core.world_object import Goal
    grid = env.unwrapped.grid
    doors = [[x, y] for x in range(1, grid.width - 1) for y in range(1, grid.height - 1)
             if (x == 9 or y == 9) and grid.get(x, y) is None]
    goal = [[x, y] for x in range(grid.width) for y in range(grid.height)
            if isinstance(grid.get(x, y), Goal)]
    return {"doorways": doors, "goal": goal[0] if goal else None}


def table_placements(e):
    """Steps at which the player builds a crafting table: a 'place table'
    action after which the wood count falls by 2, the cost of a table."""
    wood = [f[11] for f in e["features"]]
    return [t for t in range(len(e["actions"]) - 1)
            if e["actions"][t] == 8 and wood[t + 1] == wood[t] - 2]


def extra_tables(e):
    """Episodes with a second table (anchored at the first placement, so
    that the window shows both), and as the contrast, episodes with
    exactly one table."""
    p = table_placements(e)
    return (p if len(p) >= 2 else []), (p if len(p) == 1 else [])


# Entries whose formalization is partial in a way that lets it fire on
# episodes without the behavior: their episodes are chosen by the game's
# record of the behavior, as (positive anchors, contrast anchors).
WITNESS = {"crafter.no_extra_tables": extra_tables}


def ending(env_name, terminated):
    """How an episode that the window shows to its end ended."""
    if not terminated:
        return "step limit"
    return {"crafter": "the player died", "fourrooms": "the agent reached the goal",
            "lunarlander": "the lander crashed or came to rest",
            "cartpole": "the pole fell or the cart left the track"}[env_name]


def num(v):
    v = float(v)
    if v == 0 or not math.isfinite(v):
        return 0
    r = float(f"{v:.4g}")
    return int(r) if r.is_integer() else r


def main():
    from scenarios import view_from_cfg
    from scenarios.corpus import load_corpus
    corpus = {e.id: e for e in load_corpus(RT / "benchmark/behaviours")}
    scene_dir = RT / "benchmark/labels/scenes"
    scene_dir.mkdir(parents=True, exist_ok=True)
    # --stats-only counts, for every entry, the pool episodes in which the
    # behavior occurs and writes nothing else. Without it, the tasks are
    # rewritten, which is refused once a task carries labels (--force).
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    stats_only, force = "--stats-only" in flags, "--force" in flags
    only = {a for a in sys.argv[1:] if not a.startswith("--")} or set(ENTRIES)
    stats_path = RT / "benchmark/labels/expansion_pool_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_only and stats_path.exists() else {}
    for env_name, names in ENTRIES.items():
        if env_name not in only:
            continue
        _, _, _, window = SETUPS[env_name]
        with Pool(4) as pool:
            eps = [e for r in pool.map(rollouts, [(env_name, s) for s in SEEDS]) for e in r]
        cfg = cfg_for(env_name)
        view = view_from_cfg(cfg, env=make(cfg))
        for name in names:
            entry = corpus[f"{env_name}.{name}"]
            scen = entry.load_scenario(RT, view=view)
            hits = []
            for e in eps:
                n = len(e["actions"])
                lab = scen.step_labels({"features": e["features"], "actions": e["actions"],
                                        "rewards": e["rewards"],
                                        "dones": [False] * (n - 1) + [True]})
                hits.append(np.flatnonzero(lab))
            if entry.id in WITNESS:
                # A partial formalization can fire on episodes without the
                # behavior, so these entries choose their episodes by what
                # the game records instead (see WITNESS).
                hits, neg_hits = zip(*(WITNESS[entry.id](e) for e in eps))
                hits = [np.asarray(h, int) for h in hits]
                neg = [i for i, h in enumerate(neg_hits) if len(h)]
                hits_neg = {i: np.asarray(neg_hits[i], int) for i in neg}
            else:
                neg, hits_neg = None, {}
            pos = [i for i, h in enumerate(hits) if len(h)]
            if neg is None:
                neg = [i for i, h in enumerate(hits) if not len(h)]
            assert pos, f"{entry.id}: the formalization labels no step of the pool"
            if stats_only:
                stats[entry.id] = {"pool_episodes": len(eps), "episodes_with_behavior": len(pos),
                                   "chosen_by": "game record" if entry.id in WITNESS else "formalization"}
                print(f"{entry.id:34s} behavior in {len(pos):2d} of {len(eps)} pool episodes")
                continue
            out = RT / "benchmark/labels" / f"{entry.id}.yaml"
            if out.exists() and not force and any(
                    s.get("label") is not None for ep in yaml.safe_load(out.read_text())["episodes"]
                    for s in ep["steps"]):
                raise SystemExit(f"{out} already carries labels; rerun with --force to replace it")
            chosen = [(pos[0], True), (neg[0], False) if neg else (pos[1], True)]
            if window is None and neg:
                # Whole FourRooms episodes are short when the agent reaches
                # the goal, so these entries get a second labeled episode.
                chosen.insert(1, (pos[1], True))
            episodes, scenes = [], []
            for k, (i, labeled) in enumerate(chosen):
                e = eps[i]
                n = len(e["actions"])
                if window is None or n <= window:
                    a, b = 0, n
                else:
                    anchor = hits[i] if labeled else hits_neg.get(i)
                    a = max(0, min(int(anchor[0]) - LEAD, n - window)) if anchor is not None and len(anchor) else 0
                    b = a + window
                steps = [{"t": t, **{f: num(e["features"][t][j]) for j, f in enumerate(view.names)},
                          "action": int(e["actions"][t]), "label": None} for t in range(a, b)]
                episodes.append({"id": k, "source": {"seed": e["seed"], "episode": e["episode"],
                                                     "reset_seed": 30_000 + 100 * e["seed"] + e["episode"]},
                                 "episode_length": n, "window": [a, b],
                                 "ended": ending(env_name, e["terminated"]) if b == n else "continues",
                                 "steps": steps})
                if env_name == "crafter":
                    scenes.append({"id": k, "steps": e["scenes"][a:b]})
                elif env_name == "fourrooms":
                    scenes.append({"id": k, **e["layout"]})
            doc = {"entry": entry.id, "env": entry.domain, "description": entry.description,
                   "annotator": None,
                   "instructions": ("For each step set label: true if the behaviour described above "
                                    "is occurring AT THAT STEP, otherwise false. Judge only from the "
                                    "description and the feature values. Do not read the scenario "
                                    "YAML: the point is an independent reading."),
                   "sampling": ("Baselines of seeds 42-56, actions sampled from the policy. First pool "
                                "episode in seed order in which the formalization labels a step "
                                f"(window from {LEAD} steps before that step), then the first in which "
                                "it labels none (window from the start), or the second labeled one "
                                "if every episode is labeled. Recorded by "
                                "scripts/record_label_rollouts.py."),
                   "features": list(view.names), "episodes": episodes}
            out.write_text(yaml.safe_dump(doc, sort_keys=False, width=100))
            if scenes:
                (scene_dir / f"{entry.id}.json").write_text(
                    json.dumps({"entry": entry.id, "episodes": scenes}, separators=(",", ":")))
            sizes = [len(x["steps"]) for x in episodes]
            print(f"{entry.id:34s} pool hit {len(pos):2d}/{len(eps)}  episodes "
                  f"{[(eps[i]['seed'], eps[i]['episode']) for i, _ in chosen]}  steps {sizes}")


    if stats_only:
        stats_path.write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
        print(f"wrote {stats_path.relative_to(RT)}")


if __name__ == "__main__":
    main()
