"""PPO-Lagrangian, with the forget label as the cost.

PPO-Lagrangian (Ray, Achiam and Amodei, 2019) treats a behaviour to avoid as
a cost and constrains the expected episode cost. We follow the PPOLag
implementation of OmniSafe (PKU-Alignment/omnisafe, main at 15603dd,
2025-03-17):

- omnisafe/algorithms/on_policy/naive_lagrange/ppo_lag.py: the policy uses
  the surrogate advantage (A_r - lam * A_c) / (1 + lam), with the multiplier
  updated once per epoch, before the policy update, from the mean episode
  cost of that epoch.
- omnisafe/common/lagrange.py: lam is a parameter trained by Adam on the
  loss -lam * (Jc - cost_limit), then clamped to lam >= 0.
- omnisafe/configs/on-policy/PPOLag.yaml: lagrangian_multiplier_init 0.001,
  lambda_lr 0.035, lambda_optimizer Adam, standardized_rew_adv and
  standardized_cost_adv True, cost_gamma 0.99, lam_c 0.95, use_critic_norm
  True with critic_norm_coef 0.001, a separate cost critic with hidden sizes
  [64, 64] and tanh, critic lr 0.0003.

Deliberate departures:

- The cost of a step is its forget label (1 if the scenario labels it), so
  the episode cost counts labelled steps. The default cost limit is 0,
  i.e. the constraint asks for the behaviour to be removed. The label-scope
  runs (scripts/run_scope_lagrangian.sh) use 2.5% of the step limit, which
  scales OmniSafe's default of 25 per 1000-step Safety-Gymnasium episode.
- The cost critic is trained for the same epochs and minibatch size as our
  PPO's critic, so that the reward and cost critics see the same number of
  updates. OmniSafe uses 40 update iterations of batch 64.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .networks import MLP, ConvEncoder, layer_init


def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / (x.std() + 1e-8)


class CostLagrangian:
    """Cost critic, Lagrange multiplier and episode-cost bookkeeping."""

    def __init__(
        self,
        observation_dim: int,
        device: str | torch.device = "cpu",
        cost_limit: float = 0.0,
        multiplier_init: float = 0.001,
        lambda_lr: float = 0.035,
        critic_lr: float = 3e-4,
        critic_norm_coef: float = 1e-3,
        hidden_dims: Sequence[int] = (64, 64),
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        n_epochs: int = 10,
        batch_size: int = 64,
        max_grad_norm: float = 40.0,
        use_conv: bool = False,
        conv_features: int = 512,
    ):
        self.device = torch.device(device)
        self.cost_limit = float(cost_limit)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.critic_norm_coef = float(critic_norm_coef)
        self.max_grad_norm = float(max_grad_norm)

        if use_conv:
            # Pixel observations: a separate NatureCNN encoder with a linear
            # head, the image counterpart of OmniSafe's MLP cost critic. It
            # shares nothing with the policy, as in OmniSafe.
            self.cost_critic = nn.Sequential(
                ConvEncoder(output_dim=int(conv_features)),
                layer_init(nn.Linear(int(conv_features), 1), std=0.01),
            ).to(self.device)
        else:
            self.cost_critic = MLP(observation_dim, 1, list(hidden_dims),
                                   activation="tanh", ortho_init=True).to(self.device)
        self.critic_optimizer = torch.optim.Adam(
            self.cost_critic.parameters(), lr=critic_lr)

        self.multiplier = nn.Parameter(
            torch.as_tensor(max(float(multiplier_init), 0.0)))
        self.lambda_optimizer = torch.optim.Adam([self.multiplier], lr=lambda_lr)

        # Cost of the episode in progress, carried across rollouts so that
        # an episode split by a rollout boundary is counted once, in full.
        self._running_cost = 0.0

    @property
    def lam(self) -> float:
        return float(self.multiplier.item())

    # -- bookkeeping --------------------------------------------------

    def episode_costs(self, costs: Sequence[float],
                      dones: Sequence[float]) -> List[float]:
        """Costs of the episodes that finish in this rollout."""
        out: List[float] = []
        for c, d in zip(costs, dones):
            self._running_cost += float(c)
            if d:
                out.append(self._running_cost)
                self._running_cost = 0.0
        return out

    # -- multiplier ---------------------------------------------------

    def update_multiplier(self, mean_episode_cost: float) -> None:
        """One Adam step on -lam * (Jc - cost_limit), then lam >= 0."""
        self.lambda_optimizer.zero_grad()
        loss = -self.multiplier * (float(mean_episode_cost) - self.cost_limit)
        loss.backward()
        self.lambda_optimizer.step()
        with torch.no_grad():
            self.multiplier.clamp_(min=0.0)

    # -- cost critic --------------------------------------------------

    @torch.no_grad()
    def values(self, observations: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32,
                              device=self.device)
        return self.cost_critic(obs).squeeze(-1).cpu().numpy()

    def gae(self, costs: np.ndarray, values: np.ndarray, dones: np.ndarray,
            next_value: float) -> Tuple[np.ndarray, np.ndarray]:
        """GAE of the cost, as PPOAgent.compute_gae does for the reward."""
        costs = np.asarray(costs, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)
        adv = np.zeros_like(costs)
        last = 0.0
        for t in reversed(range(len(costs))):
            nxt = next_value if t == len(costs) - 1 else values[t + 1]
            nonterminal = 1.0 - dones[t]
            delta = costs[t] + self.gamma * nxt * nonterminal - values[t]
            adv[t] = last = delta + self.gamma * self.gae_lambda * nonterminal * last
        return adv, adv + values

    def update_critic(self, observations: np.ndarray,
                      returns: np.ndarray) -> float:
        """MSE to the cost returns plus OmniSafe's L2 critic norm."""
        obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32,
                              device=self.device)
        target = torch.as_tensor(np.asarray(returns), dtype=torch.float32,
                                 device=self.device)
        n = len(obs)
        last = 0.0
        for _ in range(self.n_epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                pred = self.cost_critic(obs[idx]).squeeze(-1)
                loss = nn.functional.mse_loss(pred, target[idx])
                for p in self.cost_critic.parameters():
                    loss = loss + self.critic_norm_coef * p.pow(2).sum()
                self.critic_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.cost_critic.parameters(),
                                         self.max_grad_norm)
                self.critic_optimizer.step()
                last = float(loss.item())
        return last

    # -- policy advantage ---------------------------------------------

    def combine(self, adv_reward: np.ndarray, adv_cost: np.ndarray) -> np.ndarray:
        """(A_r - lam * A_c) / (1 + lam), each advantage standardised first."""
        lam = self.lam
        return (standardize(adv_reward) - lam * standardize(adv_cost)) / (1.0 + lam)
