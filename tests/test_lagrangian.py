"""PPO-Lagrangian pieces, checked against the OmniSafe update rules."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from agents import PPOAgent
from agents.lagrangian import CostLagrangian, standardize


def make(**kw):
    return CostLagrangian(observation_dim=4, **kw)


def test_multiplier_rises_with_cost_above_the_limit_and_stays_non_negative():
    lag = make(cost_limit=0.0, multiplier_init=0.001, lambda_lr=0.035)
    for _ in range(10):
        lag.update_multiplier(5.0)
    # Adam moves by about lr per step when the gradient keeps its sign.
    assert lag.lam == pytest.approx(0.001 + 10 * 0.035, rel=0.05)
    # Below the limit lam falls. Adam's second moment still remembers the
    # large earlier gradient, so it falls more slowly than it rose.
    before = lag.lam
    lag.update_multiplier(-1.0)
    lag.update_multiplier(-1.0)
    for _ in range(300):
        lag.update_multiplier(-1.0)
    assert lag.lam == 0.0 < before


def test_multiplier_does_not_move_at_the_limit():
    lag = make(cost_limit=2.0, multiplier_init=0.5)
    lag.update_multiplier(2.0)
    assert lag.lam == pytest.approx(0.5)


def test_episode_cost_is_carried_across_rollouts():
    lag = make()
    assert lag.episode_costs([1, 1, 0], [0, 0, 0]) == []
    assert lag.episode_costs([1, 0, 1, 1], [0, 1, 0, 1]) == [3.0, 2.0]
    assert lag.episode_costs([0], [1]) == [0.0]


def test_cost_gae_matches_the_reward_gae_of_the_agent():
    agent = PPOAgent(observation_dim=4, action_dim=2, gamma=0.99, gae_lambda=0.95)
    lag = make(gamma=0.99, gae_lambda=0.95)
    rng = np.random.default_rng(0)
    c = rng.integers(0, 2, 50).astype(np.float32)
    v = rng.normal(size=50).astype(np.float32)
    d = (rng.random(50) < 0.1).astype(np.float32)
    adv, ret = lag.gae(c, v, d, 0.3)
    a2, r2 = agent.compute_gae(torch.as_tensor(c), torch.as_tensor(v),
                               torch.as_tensor(d), 0.3)
    np.testing.assert_allclose(adv, a2.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ret, r2.numpy(), rtol=1e-5, atol=1e-6)


def test_combined_advantage_is_omnisafes_surrogate():
    lag = make(multiplier_init=0.5)
    rng = np.random.default_rng(1)
    ar, ac = rng.normal(size=30), rng.normal(3.0, 2.0, size=30)
    expected = (standardize(ar) - 0.5 * standardize(ac)) / 1.5
    np.testing.assert_allclose(lag.combine(ar, ac), expected, rtol=1e-6)


def test_cost_critic_learns_a_constant_cost():
    torch.manual_seed(0)
    lag = make(n_epochs=150, batch_size=32, critic_norm_coef=0.0)
    obs = np.random.default_rng(2).normal(size=(256, 4)).astype(np.float32)
    lag.update_critic(obs, np.full(256, 2.0, dtype=np.float32))
    assert np.abs(lag.values(obs) - 2.0).mean() < 0.1


def test_ppo_keeps_given_advantages_when_asked():
    agent = PPOAgent(observation_dim=4, action_dim=2, n_epochs=1, batch_size=8)
    n = 16
    rollout = {"observations": np.zeros((n, 4), np.float32),
               "actions": np.zeros(n), "log_probs": np.zeros(n, np.float32),
               "values": np.zeros(n, np.float32),
               "advantages": np.ones(n, np.float32),
               "returns": np.zeros(n, np.float32),
               "normalize_advantages": False}
    agent.update(rollout)    # constant advantages would be NaN-free only unnormalised
    with pytest.raises(ValueError):
        agent.update(dict(rollout, forget_mask=np.zeros(n, bool)))


def test_conv_cost_critic_reads_images_and_fits():
    import numpy as np
    import torch
    from agents.lagrangian import CostLagrangian
    torch.manual_seed(0)
    lag = CostLagrangian(observation_dim=64 * 64 * 3, use_conv=True,
                         conv_features=32, n_epochs=40, batch_size=16)
    rng = np.random.default_rng(0)
    obs = rng.random((64, 64, 64, 3)).astype(np.float32)
    # Cost 1 when the image is bright on average, else 0.
    obs[:32] *= 0.2
    returns = np.r_[np.zeros(32), np.ones(32)].astype(np.float32)
    before = np.abs(lag.values(obs) - returns).mean()
    lag.update_critic(obs, returns)
    after = np.abs(lag.values(obs) - returns).mean()
    assert lag.values(obs).shape == (64,)
    assert after < 0.5 * before
