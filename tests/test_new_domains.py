"""LunarLander and Crafter support for the label-scope experiment:
scenarios that condition on the action, the online labeler and evaluation
that pass the action, and the Crafter adapter and feature view."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from scenarios import ForgetScenario

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name):
    return ForgetScenario.load(str(ROOT / f"configs/scenarios/{name}.yaml"))


def test_uses_actions_flags_action_conditions_only():
    assert _load("lunarlander/no_firing_on_ground").uses_actions
    assert not _load("cartpole/avoid_outer_third").uses_actions
    assert not _load("fourrooms/avoid_bottom_right").uses_actions
    # A condition on the action inside a temporal formula counts too.
    assert _load("fourrooms/avoid_turn_left_in_BR").uses_actions


def test_online_labeler_passes_the_action():
    from online_unlearn import transitions_in_forget_region
    s = _load("lunarlander/no_firing_on_ground")
    on_ground = np.zeros((4, 8), np.float32)
    on_ground[:, 6:8] = 1.0
    acts = np.array([0, 1, 2, 0])
    dones = np.array([0, 0, 0, 1], np.float32)
    with_actions = transitions_in_forget_region(on_ground, s, dones, actions=acts)
    assert with_actions.tolist() == [False, True, True, False]
    # Without the actions, a condition on the action never holds.
    assert not transitions_in_forget_region(on_ground, s, dones).any()


def test_state_only_labels_do_not_depend_on_actions():
    from online_unlearn import transitions_in_forget_region
    s = _load("cartpole/avoid_outer_third")
    feats = np.zeros((5, 4), np.float32)
    feats[[1, 3], 0] = 0.5
    dones = np.array([0, 0, 0, 0, 1], np.float32)
    a = transitions_in_forget_region(feats, s, dones)
    b = transitions_in_forget_region(feats, s, dones, actions=np.array([0, 1, 0, 1, 0]))
    assert a.tolist() == b.tolist() == [False, True, False, True, False]


class _OneStepEnv:
    """Two-step episodes whose second state is in the region."""

    def __init__(self):
        self.t = 0

    def reset(self, seed=None):
        self.t = 0
        return np.zeros(8, np.float32), {}

    def step(self, a):
        self.t += 1
        obs = np.zeros(8, np.float32)
        obs[6:8] = 1.0
        return obs, 0.0, self.t >= 2, False, {}


class _Agent:
    def __init__(self, actions):
        self.actions = list(actions)

    def select_action(self, obs, deterministic=False):
        return self.actions.pop(0), {}


def test_eval_judges_action_behaviors_at_the_decision():
    from online_unlearn import eval_agent
    s = _load("lunarlander/no_firing_on_ground")
    # The first firing happens in the start state (legs up) and does not
    # count. The second happens with both legs down and counts, although
    # the state it leads to is the same: the decision is what is judged.
    ev = eval_agent(_Agent([1, 1]), _OneStepEnv(), s, baseline_return=0.0,
                    num_episodes=1, max_steps=10)
    assert ev["forget_region_fraction"] == pytest.approx(0.5)


crafter = pytest.importorskip("crafter")


def test_crafter_adapter_and_view():
    from utils.env_wrappers import make_env
    from scenarios.views import build_view
    env = make_env("CrafterReward-v1", seed=7)
    obs, _ = env.reset(seed=7)
    assert obs.shape == (64, 64, 3) and obs.dtype == np.float32
    assert 0.0 <= obs.min() and obs.max() <= 1.0
    view = build_view(env=env, prefer="crafter")
    f = view.extract(obs, None, env)
    assert f.shape == (len(view.names),) == (24,)
    assert tuple(f[:2]) == (32.0, 32.0)  # the player starts at the center
    # A seeded reset reproduces the world.
    a, _ = env.reset(seed=7)
    b, _ = env.reset(seed=7)
    assert np.array_equal(a, b)


def test_crafter_registered_with_gymnasium():
    import gymnasium as gym
    from scenarios.views import build_view
    env = gym.make("CrafterReward-v1")
    env.reset(seed=1)
    assert build_view(env=env, prefer="crafter").provenance == "auto:crafter"


def test_crafter_docs_match_view():
    from scenarios.viewdocs import load_view_docs, check_docs_match_view
    from scenarios.views import build_view
    from utils.env_wrappers import make_env
    docs = load_view_docs(ROOT)["CrafterReward-v1"]
    check_docs_match_view(docs, build_view(env=make_env("CrafterReward-v1"), prefer="crafter"))
