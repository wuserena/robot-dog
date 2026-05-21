"""Discrete PPO with asymmetric observations.

Stores obs_actor (latched), obs_critic (live), valid_mask, and scalar actions.
Evaluates using Categorical distribution from DiscreteActorCritic.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from .actor_critic_discrete import DiscreteActorCritic


# ---- Rollout Storage ----

class DiscreteRolloutStorage:
    """Stores transitions for discrete PPO with asymmetric obs."""

    def __init__(
        self,
        num_envs: int,
        num_steps: int,
        obs_actor_dim: int,
        obs_critic_dim: int,
        K: int,
        device: str = "cpu",
    ):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.device = device

        self.obs_actor = torch.zeros(num_steps, num_envs, obs_actor_dim, device=device)
        self.obs_critic = torch.zeros(num_steps, num_envs, obs_critic_dim, device=device)
        self.valid_masks = torch.zeros(num_steps, num_envs, K, dtype=torch.bool, device=device)
        self.actions = torch.zeros(num_steps, num_envs, dtype=torch.long, device=device)
        self.rewards = torch.zeros(num_steps, num_envs, device=device)
        self.dones = torch.zeros(num_steps, num_envs, device=device)
        self.values = torch.zeros(num_steps, num_envs, device=device)
        self.log_probs = torch.zeros(num_steps, num_envs, device=device)
        self.returns = torch.zeros(num_steps, num_envs, device=device)
        self.advantages = torch.zeros(num_steps, num_envs, device=device)

        self.step = 0

    def add_transition(
        self,
        obs_actor, obs_critic, valid_mask,
        actions, rewards, dones, values, log_probs,
    ):
        self.obs_actor[self.step] = obs_actor
        self.obs_critic[self.step] = obs_critic
        self.valid_masks[self.step] = valid_mask
        self.actions[self.step] = actions
        self.rewards[self.step] = rewards
        self.dones[self.step] = dones
        self.values[self.step] = values
        self.log_probs[self.step] = log_probs
        self.step += 1

    def compute_returns(self, last_values, gamma, lam):
        last_gae = 0.0
        for t in reversed(range(self.num_steps)):
            next_values = last_values if t == self.num_steps - 1 else self.values[t + 1]
            non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_values * non_terminal - self.values[t]
            last_gae = delta + gamma * lam * non_terminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def mini_batch_generator(self, num_mini_batches):
        batch_size = self.num_envs * self.num_steps
        mini_batch_size = batch_size // num_mini_batches

        oa_flat = self.obs_actor.reshape(batch_size, -1)
        oc_flat = self.obs_critic.reshape(batch_size, -1)
        vm_flat = self.valid_masks.reshape(batch_size, -1)
        act_flat = self.actions.reshape(batch_size)
        val_flat = self.values.reshape(batch_size)
        lp_flat = self.log_probs.reshape(batch_size)
        ret_flat = self.returns.reshape(batch_size)
        adv_flat = self.advantages.reshape(batch_size)

        indices = torch.randperm(batch_size, device=self.device)
        for start in range(0, batch_size, mini_batch_size):
            end = start + mini_batch_size
            idx = indices[start:end]
            yield (
                oa_flat[idx], oc_flat[idx], vm_flat[idx],
                act_flat[idx], val_flat[idx], lp_flat[idx],
                ret_flat[idx], adv_flat[idx],
            )

    def clear(self):
        self.step = 0


# ---- PPO Algorithm ----

class DiscretePPO:
    """PPO-Clip for discrete action space with asymmetric actor/critic."""

    def __init__(
        self,
        actor_critic: DiscreteActorCritic,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 3e-4,
        max_grad_norm: float = 1.0,
        gamma: float = 0.99,
        lam: float = 0.95,
        desired_kl: float | None = 0.01,
        use_clipped_value_loss: bool = True,
        device: str = "cpu",
    ):
        self.actor_critic = actor_critic
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.clip_param = clip_param
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.gamma = gamma
        self.lam = lam
        self.desired_kl = desired_kl
        self.use_clipped_value_loss = use_clipped_value_loss
        self.device = device

        self.optimizer = optim.Adam(actor_critic.parameters(), lr=learning_rate)
        self.learning_rate = learning_rate
        self.storage: DiscreteRolloutStorage | None = None

    def init_storage(self, num_envs, num_steps, obs_actor_dim, obs_critic_dim, K):
        self.storage = DiscreteRolloutStorage(
            num_envs, num_steps, obs_actor_dim, obs_critic_dim, K, self.device,
        )

    def act(self, obs_actor, obs_critic, valid_mask):
        with torch.no_grad():
            return self.actor_critic.act(obs_actor, obs_critic, valid_mask)

    def process_env_step(self, obs_actor, obs_critic, valid_mask,
                          actions, rewards, dones, values, log_probs):
        self.storage.add_transition(
            obs_actor, obs_critic, valid_mask,
            actions, rewards, dones, values, log_probs,
        )

    def compute_returns(self, obs_critic):
        with torch.no_grad():
            last_values = self.actor_critic.critic(obs_critic).squeeze(-1)
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        num_updates = 0

        for epoch in range(self.num_learning_epochs):
            for mb in self.storage.mini_batch_generator(self.num_mini_batches):
                (oa, oc, vm, acts, old_vals, old_lp, rets, advs) = mb

                advs = (advs - advs.mean()) / (advs.std() + 1e-8)

                values, log_probs, entropy = self.actor_critic.evaluate(oa, oc, vm, acts)

                ratio = torch.exp(log_probs - old_lp)
                surr1 = ratio * advs
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advs
                surrogate_loss = -torch.min(surr1, surr2).mean()

                if self.use_clipped_value_loss:
                    v_clipped = old_vals + (values - old_vals).clamp(
                        -self.clip_param, self.clip_param
                    )
                    vl1 = (values - rets).pow(2)
                    vl2 = (v_clipped - rets).pow(2)
                    value_loss = 0.5 * torch.max(vl1, vl2).mean()
                else:
                    value_loss = 0.5 * (values - rets).pow(2).mean()

                entropy_loss = -entropy.mean()
                loss = surrogate_loss + self.value_loss_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_entropy += entropy.mean().item()
                num_updates += 1

            if self.desired_kl is not None and epoch == 0:
                with torch.no_grad():
                    kl = self._approx_kl()
                    if kl > 2.0 * self.desired_kl:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl < 0.5 * self.desired_kl and kl > 1e-6:
                        # Only increase lr if KL is genuinely low (not zero from entropy collapse)
                        self.learning_rate = min(1e-3, self.learning_rate * 1.5)
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = self.learning_rate

        self.storage.clear()
        return {
            "value_loss": mean_value_loss / max(num_updates, 1),
            "surrogate_loss": mean_surrogate_loss / max(num_updates, 1),
            "entropy": mean_entropy / max(num_updates, 1),
            "learning_rate": self.learning_rate,
        }

    def _approx_kl(self) -> float:
        s = self.storage
        oa = s.obs_actor.reshape(-1, s.obs_actor.shape[-1])
        oc = s.obs_critic.reshape(-1, s.obs_critic.shape[-1])
        vm = s.valid_masks.reshape(-1, s.valid_masks.shape[-1])
        acts = s.actions.reshape(-1)
        old_lp = s.log_probs.reshape(-1)
        _, new_lp, _ = self.actor_critic.evaluate(oa, oc, vm, acts)
        return abs((old_lp - new_lp).mean().item())
