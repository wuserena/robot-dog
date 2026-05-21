"""Discrete on-policy PPO runner for grid-action environments.

Key differences from the continuous runner:
  - Latched actor observation: frozen at swing start, reused mid-swing
  - Latched action: chosen once per swing, held for the entire swing
  - Asymmetric obs: actor sees latched obs, critic sees live obs
  - Actions are scalar integers (Categorical), not 12-dim vectors
"""

from __future__ import annotations

import os
import time
import csv
from collections import deque

import torch
from torch.utils.tensorboard import SummaryWriter

from .actor_critic_discrete import DiscreteActorCritic
from .ppo_discrete import DiscretePPO


class DiscreteOnPolicyRunner:
    """Training runner for discrete grid-action environments."""

    def __init__(self, env, cfg: dict, log_dir: str | None = None, device: str = "cuda:0"):
        self.device = device
        self.cfg = cfg
        self.log_dir = log_dir

        self._env = env
        if hasattr(env, "unwrapped"):
            self._unwrapped = env.unwrapped
        else:
            self._unwrapped = env

        self.num_envs = self._unwrapped.num_envs

        # Read dimensions from env config
        env_cfg = self._unwrapped.cfg
        self.obs_actor_dim = env_cfg.observation_space
        self.obs_critic_dim = env_cfg.obs_critic_dim
        self.K = env_cfg.K

        self.num_steps_per_env = cfg.get("num_steps_per_env", 64)
        self.save_interval = cfg.get("save_interval", 100)
        self.reward_csv_every = int(cfg.get("reward_csv_every", 100))
        self._reward_csv_path = None

        # Build actor-critic
        policy_cfg = cfg.get("policy", {})
        self.actor_critic = DiscreteActorCritic(
            obs_actor_dim=self.obs_actor_dim,
            obs_critic_dim=self.obs_critic_dim,
            K=self.K,
            actor_hidden_dims=policy_cfg.get("actor_hidden_dims", [128, 64]),
            critic_hidden_dims=policy_cfg.get("critic_hidden_dims", [128, 64]),
            activation=policy_cfg.get("activation", "tanh"),
            safety_bias_scale=policy_cfg.get("safety_bias_scale", 0.3),
            policy_temperature=policy_cfg.get("policy_temperature", 1.0),
            exploration_epsilon=policy_cfg.get("exploration_epsilon", 0.0),
        ).to(self.device)

        # Build PPO
        alg_cfg = cfg.get("algorithm", {})
        self.alg = DiscretePPO(
            actor_critic=self.actor_critic,
            num_learning_epochs=alg_cfg.get("num_learning_epochs", 5),
            num_mini_batches=alg_cfg.get("num_mini_batches", 4),
            clip_param=alg_cfg.get("clip_param", 0.2),
            value_loss_coef=alg_cfg.get("value_loss_coef", 1.0),
            entropy_coef=alg_cfg.get("entropy_coef", 0.01),
            learning_rate=alg_cfg.get("learning_rate", 3e-4),
            max_grad_norm=alg_cfg.get("max_grad_norm", 1.0),
            gamma=alg_cfg.get("gamma", 0.995),
            lam=alg_cfg.get("lam", 0.99),
            desired_kl=alg_cfg.get("desired_kl", 0.01),
            use_clipped_value_loss=alg_cfg.get("use_clipped_value_loss", True),
            device=self.device,
        )
        self.alg.init_storage(
            self.num_envs, self.num_steps_per_env,
            self.obs_actor_dim, self.obs_critic_dim, self.K,
        )

        # TensorBoard
        self.writer = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=log_dir)

        # CSV reward log (iteration snapshots)
        if self.log_dir and self.reward_csv_every > 0:
            self._reward_csv_path = os.path.join(self.log_dir, "reward_history.csv")
            with open(self._reward_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "iteration",
                    "mean_reward",
                    "mean_ep_length",
                    "entropy",
                    "value_loss",
                    "surrogate_loss",
                    "learning_rate",
                    "fps",
                ])

        # Tracking
        self.current_iteration = 0
        self.total_timesteps = 0
        self._ep_rewards = torch.zeros(self.num_envs, device=self.device)
        self._ep_lengths = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._recent_ep_rewards = deque(maxlen=self.num_envs * 4)
        self._recent_ep_lengths = deque(maxlen=self.num_envs * 4)
        self._iter_ep_count = 0

        # Latched buffers (per env)
        self._latched_obs_actor = torch.zeros(self.num_envs, self.obs_actor_dim, device=self.device)
        self._latched_actions = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._latched_log_probs = torch.zeros(self.num_envs, device=self.device)
        self._latched_valid_mask = torch.ones(self.num_envs, self.K, dtype=torch.bool, device=self.device)

    def learn(self, num_iterations: int, init_at_random_ep_len: bool = True):
        # Initial reset
        obs_dict = self._env.reset()
        if isinstance(obs_dict, tuple):
            obs_dict = obs_dict[0]
        if isinstance(obs_dict, dict):
            obs_actor = obs_dict.get("policy", obs_dict.get("obs"))
        else:
            obs_actor = obs_dict
        obs_actor = obs_actor.to(self.device)

        self._ep_rewards.zero_()
        self._ep_lengths.zero_()

        print(f"[DiscretePPO] Training: {num_iterations} iters, {self.num_envs} envs, "
              f"{self.num_steps_per_env} steps/env")
        print(f"[DiscretePPO] obs_actor={self.obs_actor_dim}, obs_critic={self.obs_critic_dim}, K={self.K}")
        print(f"[DiscretePPO] Actor:  {self.actor_critic.actor}")
        print(f"[DiscretePPO] Critic: {self.actor_critic.critic}")

        for it in range(self.current_iteration, num_iterations):
            start_time = time.time()
            self.current_iteration = it
            self._iter_ep_count = 0

            self.actor_critic.eval()
            for step in range(self.num_steps_per_env):
                # Read env state
                uw = self._unwrapped
                swing_start = uw.swing_just_started.clone()
                obs_critic = uw.obs_critic_buf.clone().to(self.device)
                valid_mask = uw.valid_mask.clone().to(self.device)

                # At swing start: make a new decision
                if swing_start.any():
                    with torch.no_grad():
                        new_actions, _, new_log_probs = self.actor_critic.act(
                            obs_actor, obs_critic, valid_mask,
                        )
                    self._latched_obs_actor[swing_start] = obs_actor[swing_start]
                    self._latched_actions[swing_start] = new_actions[swing_start]
                    self._latched_log_probs[swing_start] = new_log_probs[swing_start]
                    self._latched_valid_mask[swing_start] = valid_mask[swing_start]

                # Compute value from live critic obs
                with torch.no_grad():
                    values = self.actor_critic.critic(obs_critic).squeeze(-1)

                # Step environment with latched actions
                step_result = self._env.step(self._latched_actions)
                if len(step_result) == 5:
                    next_obs, rewards, terminated, truncated, infos = step_result
                    dones = terminated | truncated
                else:
                    next_obs, rewards, dones, infos = step_result

                if isinstance(next_obs, dict):
                    next_obs = next_obs.get("policy", next_obs.get("obs"))
                next_obs = next_obs.to(self.device)
                rewards = rewards.to(self.device)
                dones_float = dones.float().to(self.device)

                # Add terminal fall penalty if env provided it
                if "terminal_reward" in infos:
                    term_rew = infos["terminal_reward"]
                    if not isinstance(term_rew, torch.Tensor):
                        term_rew = torch.tensor(term_rew, device=self.device, dtype=rewards.dtype)
                    rewards = rewards + term_rew.to(self.device)

                # Store transition (latched obs/action/log_prob, fresh reward/value)
                self.alg.process_env_step(
                    self._latched_obs_actor, obs_critic, self._latched_valid_mask,
                    self._latched_actions, rewards, dones_float, values,
                    self._latched_log_probs,
                )

                # Episode tracking
                self._ep_rewards += rewards
                self._ep_lengths += 1
                done_mask = dones.bool()
                if done_mask.any():
                    self._recent_ep_rewards.extend(self._ep_rewards[done_mask].tolist())
                    self._recent_ep_lengths.extend(self._ep_lengths[done_mask].tolist())
                    self._iter_ep_count += done_mask.sum().item()
                    self._ep_rewards[done_mask] = 0.0
                    self._ep_lengths[done_mask] = 0

                    # Reset latched buffers for done envs
                    self._latched_actions[done_mask] = 0
                    self._latched_log_probs[done_mask] = 0.0

                obs_actor = next_obs
                self.total_timesteps += self.num_envs
                self.actor_critic.reset(dones)

            # Compute returns (using live critic obs for bootstrap)
            self.alg.compute_returns(uw.obs_critic_buf.to(self.device))

            # PPO update
            self.actor_critic.train()
            update_stats = self.alg.update()

            elapsed = time.time() - start_time
            fps = self.num_envs * self.num_steps_per_env / elapsed

            # Logging
            if len(self._recent_ep_rewards) > 0:
                mean_reward = sum(self._recent_ep_rewards) / len(self._recent_ep_rewards)
                mean_length = sum(self._recent_ep_lengths) / len(self._recent_ep_lengths)
            else:
                mean_reward = float("nan")
                mean_length = float("nan")

            if it % 10 == 0 or it == num_iterations - 1:
                print(
                    f"[{it:5d}/{num_iterations}] "
                    f"reward: {mean_reward:7.2f} | "
                    f"ep_len: {mean_length:6.1f} | "
                    f"ep/iter: {self._iter_ep_count:4d} | "
                    f"v_loss: {update_stats['value_loss']:.4f} | "
                    f"s_loss: {update_stats['surrogate_loss']:.4f} | "
                    f"entropy: {update_stats['entropy']:.4f} | "
                    f"lr: {update_stats['learning_rate']:.2e} | "
                    f"fps: {fps:.0f}"
                )

            if self._reward_csv_path and (it % self.reward_csv_every == 0 or it == num_iterations - 1):
                with open(self._reward_csv_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        it,
                        mean_reward,
                        mean_length,
                        update_stats["entropy"],
                        update_stats["value_loss"],
                        update_stats["surrogate_loss"],
                        update_stats["learning_rate"],
                        fps,
                    ])

            # Reward breakdown + candidate diagnostics every 100 iterations
            if (it % 100 == 0 or it == num_iterations - 1) and isinstance(infos, dict):
                reward_keys = (
                    "r_progress", "r_forward", "r_lateral",
                    "r_tc", "r_sl",
                    "r_height", "r_roll", "r_pitch", "r_ang",
                    "r_support", "r_com_fwd", "stance_fwd_offset",
                )
                parts = []
                for k in reward_keys:
                    if k in infos:
                        parts.append(f"{k}={infos[k]:+.3f}")
                if parts:
                    print(f"  [reward] {' | '.join(parts)}")

                # Candidate diagnostics
                cand_parts = []
                for k, fmt in [
                    ("cand_valid_count", ".1f"),
                    ("cand_chosen_dx", "+.4f"),
                    ("cand_chosen_dy", "+.4f"),
                    ("cand_chosen_margin", "+.4f"),
                ]:
                    if k in infos:
                        cand_parts.append(f"{k}={infos[k]:{fmt}}")
                if cand_parts:
                    print(f"  [cand]   {' | '.join(cand_parts)}")

                # Gait / command diagnostics (Check 1 + 2)
                uw = self._unwrapped
                cmd_vx      = uw.commands[:, 0].mean().item()
                phase       = uw.phase_in_swing.mean().item()
                swing_foot  = uw.current_swing_foot[0].item()
                foot_names  = ["LF", "RF", "LH", "RH"]
                cmd_flag    = "  ← CMD=0!" if abs(cmd_vx) < 0.01 else ""
                print(f"  [gait]   cmd_vel_x={cmd_vx:+.3f}{cmd_flag}"
                      f"  phase_in_swing={phase:.2f}"
                      f"  swing_foot={foot_names[swing_foot]}")

                if "task_success" in infos:
                    print(f"  [task]   success={infos['task_success']}")

            if self.writer is not None:
                self.writer.add_scalar("Loss/value", update_stats["value_loss"], it)
                self.writer.add_scalar("Loss/surrogate", update_stats["surrogate_loss"], it)
                self.writer.add_scalar("Loss/entropy", update_stats["entropy"], it)
                if len(self._recent_ep_rewards) > 0:
                    self.writer.add_scalar("Perf/mean_reward", mean_reward, it)
                    self.writer.add_scalar("Perf/mean_ep_length", mean_length, it)
                    if mean_length > 0:
                        self.writer.add_scalar("Perf/per_step_reward", mean_reward / mean_length, it)
                self.writer.add_scalar("Perf/fps", fps, it)
                self.writer.add_scalar("Train/learning_rate", update_stats["learning_rate"], it)
                if isinstance(infos, dict):
                    reward_keys = (
                    "r_vel_track",
                    "r_progress", "r_forward", "r_lateral",
                    "r_tc", "r_sl",
                    "r_height", "r_roll", "r_pitch", "r_ang",
                    "r_support", "r_com_fwd",
                )
                    for k in reward_keys:
                        if k in infos:
                            self.writer.add_scalar(f"Reward/{k}", infos[k], it)
                    cand_keys = ("cand_valid_count", "cand_chosen_dx", "cand_chosen_dy", "cand_chosen_margin")
                    for k in cand_keys:
                        if k in infos:
                            self.writer.add_scalar(f"Candidates/{k}", infos[k], it)

            if it % self.save_interval == 0 or it == num_iterations - 1:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

        if self.writer:
            self.writer.close()

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state_dict": self.actor_critic.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iteration": self.current_iteration,
            "total_timesteps": self.total_timesteps,
        }, path)
        print(f"[DiscretePPO] Saved: {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor_critic.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.alg.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "iteration" in ckpt:
            # checkpoint 记录的是最后一次已经完成的迭代号；
            # 续训时从下一轮开始，避免重复训练同一轮。
            self.current_iteration = int(ckpt["iteration"]) + 1
        if "total_timesteps" in ckpt:
            self.total_timesteps = ckpt["total_timesteps"]
        print(f"[DiscretePPO] Loaded: {path} (iter {self.current_iteration})")

    def get_inference_policy(self, device: str | None = None, stochastic: bool = False):
        self.actor_critic.eval()
        if device:
            self.actor_critic.to(device)
        uw = self._unwrapped

        @torch.inference_mode()
        def policy(obs):
            if isinstance(obs, dict):
                obs = obs.get("policy", obs.get("obs"))
            valid_mask = uw.valid_mask.to(obs.device)
            if stochastic:
                # 回放时可选用采样策略，便于验证训练出来的分布式策略是否已学会前进。
                obs_critic = uw.obs_critic_buf.to(obs.device)
                actions, _, _ = self.actor_critic.act(obs, obs_critic, valid_mask)
                return actions
            return self.actor_critic.act_inference(obs, valid_mask)

        return policy
