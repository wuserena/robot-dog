"""Discrete Actor-Critic for grid action PPO.

Actor:  obs_actor → K logits → masked Categorical → sample 1 integer
Critic: obs_critic → scalar value (asymmetric — richer input)

No log_std parameter (Categorical has no variance to learn).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical


class DiscreteActorCritic(nn.Module):
    def __init__(
        self,
        obs_actor_dim: int,
        obs_critic_dim: int,
        K: int,
        actor_hidden_dims: list[int] = [128, 64],
        critic_hidden_dims: list[int] = [128, 64],
        activation: str = "tanh",
        safety_bias_scale: float = 0.3,
        policy_temperature: float = 1.0,
        exploration_epsilon: float = 0.0,
    ):
        super().__init__()
        self.K = K
        self.safety_bias_scale = safety_bias_scale
        self.policy_temperature = max(0.5, float(policy_temperature))
        self.exploration_epsilon = float(max(0.0, min(0.5, exploration_epsilon)))

        act_fn = {"tanh": nn.Tanh, "elu": nn.ELU, "relu": nn.ReLU}[activation]

        # Actor: obs_actor → K logits
        actor_layers = []
        dims = [obs_actor_dim] + actor_hidden_dims + [K]
        for i in range(len(dims) - 1):
            actor_layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                actor_layers.append(act_fn())
        self.actor = nn.Sequential(*actor_layers)

        # Critic: obs_critic → 1 value
        critic_layers = []
        dims = [obs_critic_dim] + critic_hidden_dims + [1]
        for i in range(len(dims) - 1):
            critic_layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                critic_layers.append(act_fn())
        self.critic = nn.Sequential(*critic_layers)

    def _candidate_safety_bias(self, obs_actor: torch.Tensor) -> torch.Tensor:
        """从 actor 观测中提取候选特征，并构造固定安全先验偏置。

        Args:
            obs_actor: actor 观测，布局为 23 + 4K。

        Returns:
            (N, K) 的 logits 偏置，偏向正 margin、适度前踏、较小横向外摆。
        """
        prefix = 23
        dx = obs_actor[:, prefix : prefix + self.K]
        dy = obs_actor[:, prefix + self.K : prefix + 2 * self.K]
        margins = obs_actor[:, prefix + 2 * self.K : prefix + 3 * self.K]
        # actor 观测前缀布局：
        # gravity(3), lin_vel_b(3), ang_vel_b(3), desired_contact(4),
        # swing_onehot(4), phase(1), cmd_x(1), current_margin(1),
        # stance_centroid_xy(2), height_err(1)。
        # 这里提取横向速度和支撑多边形质心横向偏移，构造横向回中偏置。
        lin_vel_y = obs_actor[:, 4].unsqueeze(1)
        stance_centroid_y = obs_actor[:, 21].unsqueeze(1)
        lateral_error = torch.clamp(stance_centroid_y + 0.25 * lin_vel_y, -0.05, 0.05)

        # 固定偏置项（降权并限幅，避免压制策略网络输出导致 entropy 过早塌缩）：
        # 1. 正 margin 加分，负 margin 扣分
        # 2. 保留适度前踏倾向
        # 3. 抑制过大的横向摆腿
        # 4. 在存在横向误差时提高回中候选的优先级
        bias = 8.0 * margins + 2.0 * dx - 3.0 * dy.abs() - 220.0 * dy * lateral_error
        return bias.clamp(min=-6.0, max=6.0)

    def _masked_dist(self, obs_actor: torch.Tensor, valid_mask: torch.Tensor) -> Categorical:
        """Build Categorical distribution with unstable candidates masked.

        Uses epsilon-mixture exploration over valid candidates during training
        to keep entropy from collapsing to 0 too early.
        """
        logits = self.actor(obs_actor) + self.safety_bias_scale * self._candidate_safety_bias(obs_actor)  # (N, K)
        logits = logits / self.policy_temperature
        logits[~valid_mask] = -1e9
        base_dist = Categorical(logits=logits)

        if self.exploration_epsilon <= 0.0:
            return base_dist

        base_probs = base_dist.probs
        valid_float = valid_mask.float()
        valid_count = valid_float.sum(dim=-1, keepdim=True).clamp(min=1.0)
        uniform_valid = valid_float / valid_count
        mixed_probs = (1.0 - self.exploration_epsilon) * base_probs + self.exploration_epsilon * uniform_valid
        return Categorical(probs=mixed_probs)

    def act(
        self,
        obs_actor: torch.Tensor,
        obs_critic: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action and return (action_idx, value, log_prob)."""
        dist = self._masked_dist(obs_actor, valid_mask)
        action = dist.sample()  # (N,) long
        log_prob = dist.log_prob(action)  # (N,)
        value = self.critic(obs_critic).squeeze(-1)  # (N,)
        return action, value, log_prob

    def act_inference(
        self,
        obs_actor: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Deterministic action (argmax) for evaluation."""
        logits = self.actor(obs_actor) + self.safety_bias_scale * self._candidate_safety_bias(obs_actor)
        logits[~valid_mask] = -1e9
        return logits.argmax(dim=-1)

    def evaluate(
        self,
        obs_actor: torch.Tensor,
        obs_critic: torch.Tensor,
        valid_mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate stored actions: returns (value, log_prob, entropy)."""
        dist = self._masked_dist(obs_actor, valid_mask)
        log_prob = dist.log_prob(actions.long())
        entropy = dist.entropy()
        value = self.critic(obs_critic).squeeze(-1)
        return value, log_prob, entropy

    def reset(self, dones=None):
        """No-op for MLP policy."""
        pass
