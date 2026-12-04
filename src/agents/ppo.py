"""
PPO (Proximal Policy Optimization) Agent
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple
from .networks import ActorCritic



def arch_kwargs(cfg) -> Dict:
    """Architecture options of an agent, read from a Hydra config.

    A checkpoint only loads into a network built with the same options.
    Every script that builds an agent from a config, to train it or to
    load a checkpoint into it, passes these, so that no builder silently
    falls back to a default architecture.
    """
    net = cfg.get("network", None) or {}
    return dict(
        observation_dim=cfg.observation_dim,
        action_dim=cfg.action_dim,
        action_type=cfg.action_type,
        hidden_dims=list(net.get("hidden_dims", [64, 64])),
        activation=net.get("activation", "tanh"),
        use_sde=cfg.get("use_sde", False),
        sde_sample_freq=cfg.get("sde_sample_freq", 4),
        sde_log_std_init=cfg.get("sde_log_std_init", -2.0),
        tanh_squash=cfg.get("tanh_squash", False),
        action_scale=cfg.get("action_scale", 1.0),
        use_conv=cfg.get("use_conv", False),
        sb3_mlp=cfg.get("sb3_mlp", False),
        conv_features=cfg.get("conv_features", None),
    )

class PPOAgent:
    """Proximal Policy Optimization agent."""
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        action_type: str = "discrete",
        hidden_dims: list = [64, 64],
        activation: str = "tanh",
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        clip_value: bool = True,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 64,
        device: str = "cpu",
        **kwargs
    ):
        self.device = torch.device(device)
        self.action_type = action_type
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.clip_value = clip_value
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        
        # Network
        self.network = ActorCritic(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            ortho_init=True,
            action_type=action_type,
            use_sde=bool(kwargs.get("use_sde", False)),
            sde_log_std_init=float(kwargs.get("sde_log_std_init", -2.0)),
            tanh_squash=bool(kwargs.get("tanh_squash", False)),
            action_scale=float(kwargs.get("action_scale", 1.0)),
            use_conv=bool(kwargs.get("use_conv", False)),
            sb3_mlp=bool(kwargs.get("sb3_mlp", False)),
            conv_features=kwargs.get("conv_features", None),
        ).to(self.device)
        self.sde_sample_freq = int(kwargs.get("sde_sample_freq", 4))
        self._sde_step_counter = 0
        
        # Optimizer
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate, eps=1e-5)
        
    def select_action(self, observation: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Dict]:
        """Select action given observation."""
        obs_tensor = torch.as_tensor(np.asarray(observation), dtype=torch.float32).unsqueeze(0).to(self.device)

        # Resample the SDE exploration matrix every sde_sample_freq steps.
        # This gates the temporally-correlated noise that makes Pendulum
        # learnable.
        if self.network.use_sde and not deterministic:
            if self._sde_step_counter % self.sde_sample_freq == 0:
                self.network.sample_sde_noise()
            self._sde_step_counter += 1

        with torch.no_grad():
            if deterministic:
                # Single forward pass, then pick the greedy action
                action_output, value = self.network(obs_tensor)
                if self.action_type == "discrete":
                    action = torch.argmax(action_output, dim=-1)
                    dist = torch.distributions.Categorical(logits=action_output)
                    log_prob = dist.log_prob(action)
                else:
                    action = action_output  # mean is the deterministic action
                    if self.network.use_sde:
                        # Use bounded SDE std for log_prob bookkeeping
                        feats = self.network.shared(obs_tensor)
                        std_per_dim = self.network._sde_std()
                        variance = (feats ** 2) @ (std_per_dim ** 2)
                        std = torch.sqrt(variance + 1e-6)
                        dist = torch.distributions.Normal(action_output, std)
                    else:
                        action_std = torch.exp(self.network.actor_logstd.expand_as(action_output))
                        dist = torch.distributions.Normal(action_output, action_std)
                    log_prob = dist.log_prob(action).sum(-1)
            else:
                action, log_prob, _, value = self.network.get_action_and_value(obs_tensor)

        action_np = action.cpu().numpy()[0]

        info = {
            "log_prob": log_prob.item(),
            "value": value.item(),
        }

        return action_np, info
    
    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation."""
        advantages = torch.zeros_like(rewards)
        lastgaelam = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                nextvalues = next_value
            else:
                nextvalues = values[t + 1]

            # dones[t] indicates step t was terminal — don't bootstrap
            # from nextvalues across an episode boundary.
            nextnonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * nextvalues * nextnonterminal - values[t]
            advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam
        
        returns = advantages + values
        return advantages, returns
    
    def update(self, rollout_buffer: Dict) -> Dict[str, float]:
        """Update policy using PPO."""
        observations = torch.as_tensor(np.array(rollout_buffer["observations"]), dtype=torch.float32).to(self.device)
        actions = torch.as_tensor(np.array(rollout_buffer["actions"]), dtype=torch.float32).to(self.device)
        old_log_probs = torch.as_tensor(np.array(rollout_buffer["log_probs"]), dtype=torch.float32).to(self.device)
        old_values = torch.as_tensor(np.array(rollout_buffer["values"]), dtype=torch.float32).to(self.device)
        advantages = torch.as_tensor(np.asarray(rollout_buffer["advantages"]), dtype=torch.float32).to(self.device)
        returns = torch.as_tensor(np.asarray(rollout_buffer["returns"]), dtype=torch.float32).to(self.device)
        
        # Normalize advantages.
        #
        # When a forget mask is supplied, normalise over RETAIN transitions
        # only and then re-zero the masked entries. Normalising over the
        # whole vector after masking does not leave the masked entries at
        # zero: they become -mean/std, a small but systematic advantage
        # applied to every forget transition in every epoch. That turns an
        # intended gradient ablation into an implicit, self-calibrating
        # penalty whose sign depends on whether the forget region happened
        # to be above or below average value.
        #
        # A caller that has already standardised its advantages (PPO-
        # Lagrangian combines separately standardised reward and cost
        # advantages) passes normalize_advantages=False to keep them as is.
        forget_mask = rollout_buffer.get("forget_mask")
        if not rollout_buffer.get("normalize_advantages", True):
            if forget_mask is not None:
                raise ValueError("normalize_advantages=False cannot be "
                                 "combined with a forget mask")
        elif forget_mask is not None:
            fm = torch.as_tensor(np.asarray(forget_mask), dtype=torch.bool).to(self.device)
            retain = ~fm
            if retain.any():
                mu = advantages[retain].mean()
                sd = advantages[retain].std()
            else:
                mu, sd = advantages.mean(), advantages.std()
            advantages = (advantages - mu) / (sd + 1e-8)
            advantages = advantages.masked_fill(fm, 0.0)
        else:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0
        
        for epoch in range(self.n_epochs):
            # Shuffle data
            indices = torch.randperm(len(observations))
            
            for start in range(0, len(observations), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_old_values = old_values[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Get current policy outputs
                _, log_probs, entropy, values = self.network.get_action_and_value(
                    batch_obs, batch_actions
                )
                
                # Policy loss
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                values = values.flatten()
                if self.clip_value:
                    values_clipped = batch_old_values + torch.clamp(
                        values - batch_old_values,
                        -self.clip_epsilon,
                        self.clip_epsilon
                    )
                    value_loss = torch.max(
                        (values - batch_returns) ** 2,
                        (values_clipped - batch_returns) ** 2
                    ).mean()
                else:
                    value_loss = ((values - batch_returns) ** 2).mean()
                
                # Entropy loss
                entropy_loss = entropy.mean()
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy_loss.item()
                n_updates += 1
        
        return {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy": total_entropy / n_updates,
        }
    
    def save(self, path: str) -> None:
        """Save agent."""
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)
    
    def load(self, path: str) -> None:
        """Load agent."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint["network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
    
    def state_dict(self):
        """Get state dict."""
        return {
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
    
    def load_state_dict(self, state_dict):
        """Load state dict."""
        self.network.load_state_dict(state_dict["network"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
