# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained grid-action checkpoint.

Usage:
  python play_grid_action.py --task Isaac-Minipupper-GridAction-Stand-v0 --checkpoint logs/ppo/grid_action_stand/<run>/model_900.pt
  python play_grid_action.py --task Isaac-Minipupper-GridAction-Direct-v0 --checkpoint logs/ppo/grid_action_walk/<run>/model_1400.pt
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher


def _append_windows_d3d12_kit_args(args: argparse.Namespace) -> None:
    """在 Windows GUI 模式下默认切到 D3D12。

    Args:
        args: AppLauncher 命令行参数。
    """
    # Windows 渲染路径默认切换到 D3D12。
    if sys.platform != "win32" or (args.headless and not args.video):
        return
    kit_args = getattr(args, "kit_args", "") or ""
    if "--/app/vulkan" in kit_args:
        return
    extra_args = (
        "--/app/vulkan=false "
        "--/renderer/multiGpu/enabled=false "
        "--/renderer/multiGpu/autoEnable=false"
    )
    args.kit_args = f"{kit_args} {extra_args}".strip()

parser = argparse.ArgumentParser(description="Play grid-action checkpoint.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos.")
parser.add_argument("--video_length", type=int, default=300, help="Length of recorded video (steps).")
parser.add_argument("--num_envs", type=int, default=4, help="Number of environments.")
parser.add_argument("--task", type=str, default="Isaac-Minipupper-GridAction-Direct-v0")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint.")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time.")
parser.add_argument("--max_steps", type=int, default=0, help="Maximum rollout steps before exit. 0 means unlimited.")
parser.add_argument("--stochastic", action="store_true", default=False, help="Use sampling policy instead of argmax.")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

_append_windows_d3d12_kit_args(args_cli)

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import torch

import task  # noqa: F401

from ppo.runner_discrete import DiscreteOnPolicyRunner

# Training configuration
GRID_PPO_CFG = {
    "seed": 42,
    "num_steps_per_env": 64,
    "save_interval": 100,
    "policy": {
        "actor_hidden_dims": [128, 64],
        "critic_hidden_dims": [128, 64],
        "activation": "tanh",
    },
    "algorithm": {
        "learning_rate": 3e-4,
        "gamma": 0.995,
        "lam": 0.99,
        "clip_param": 0.2,
        "value_loss_coef": 1.0,
        "entropy_coef": 0.01,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "max_grad_norm": 1.0,
        "desired_kl": 0.01,
        "use_clipped_value_loss": True,
    },
}


def _build_env_cfg(task_name: str):
    from task.grid_action_env_cfg import GridActionEnvCfg, GridActionStandCfg

    cfg_map = {
        "Isaac-Minipupper-GridAction-Direct-v0": GridActionEnvCfg,
        "Isaac-Minipupper-GridAction-Stand-v0": GridActionStandCfg,
    }
    if task_name not in cfg_map:
        raise ValueError(f"Unsupported task for this script: {task_name}")
    return cfg_map[task_name]()


def main():
    env_cfg = _build_env_cfg(args_cli.task)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed

    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg.sim.device = device

    resume_path = os.path.abspath(args_cli.checkpoint)
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Checkpoint not found: {resume_path}")

    log_dir = os.path.dirname(resume_path)

    # Auto-detect model dimensions from checkpoint weights.
    ckpt_probe = torch.load(resume_path, map_location="cpu")
    sd = ckpt_probe["model_state_dict"]
    obs_actor_dim  = sd["actor.0.weight"].shape[1]   # first actor layer input
    K_ckpt         = sd["actor.4.weight"].shape[0]   # output layer = K logits
    obs_critic_dim = sd["critic.0.weight"].shape[1]  # first critic layer input
    print(f"[play] checkpoint dims: obs_actor={obs_actor_dim}  K={K_ckpt}  obs_critic={obs_critic_dim}")
    env_cfg.observation_space = obs_actor_dim
    env_cfg.K                 = K_ckpt
    env_cfg.action_space      = K_ckpt
    env_cfg.obs_critic_dim    = obs_critic_dim
    del ckpt_probe, sd

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos", "play"),
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
        print("[INFO] Recording video.")

    # Load checkpoint
    runner = DiscreteOnPolicyRunner(env, GRID_PPO_CFG, log_dir=None, device=device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=device, stochastic=args_cli.stochastic)

    dt = env.unwrapped.step_dt

    # Run simulation
    obs_dict = env.reset()
    if isinstance(obs_dict, tuple):
        obs_dict = obs_dict[0]
    if isinstance(obs_dict, dict):
        obs = obs_dict.get("policy", obs_dict.get("obs"))
    else:
        obs = obs_dict

    timestep = 0

    while simulation_app.is_running():
        start_time = time.time()

        with torch.inference_mode():
            actions = policy(obs)
            step_result = env.step(actions)

            if len(step_result) == 5:
                obs, _, terminated, truncated, infos = step_result
            else:
                obs, _, dones, infos = step_result

            if isinstance(obs, dict):
                obs = obs.get("policy", obs.get("obs"))

        uw = env.unwrapped

        if timestep % 100 == 0:
            base_x   = uw.robot.data.root_pos_w[0, 0].item() - uw.scene.env_origins[0, 0].item()
            base_y   = uw.robot.data.root_pos_w[0, 1].item() - uw.scene.env_origins[0, 1].item()
            base_z   = uw.robot.data.root_pos_w[0, 2].item() - uw.scene.env_origins[0, 2].item()
            vel_x    = uw.robot.data.root_lin_vel_w[0, 0].item()
            cmd_vx   = uw.commands[0, 0].item()
            phase    = uw.phase_in_swing[0].item()
            nominal_h = uw.cfg.nominal_base_height
            h_err = base_z - nominal_h
            print(f"  step={timestep:5d}"
                  f"  x={base_x:+.3f}m  y={base_y:+.3f}m"
                  f"  h={base_z:.4f}m(err={h_err:+.4f})"
                  f"  vx={vel_x:+.3f}  cmd={cmd_vx:+.3f}"
                  f"  phase={phase:.2f}")

        timestep += 1

        if args_cli.video and timestep >= args_cli.video_length:
            break

        if args_cli.max_steps > 0 and timestep >= args_cli.max_steps:
            break

        if args_cli.real_time:
            elapsed = time.time() - start_time
            if elapsed < dt:
                time.sleep(dt - elapsed)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
