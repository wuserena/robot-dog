# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Train Mini Pupper with discrete grid-action PPO.

The policy selects one of K flat-ground foothold candidates per swing.
Candidate masking biases the policy toward stable supports, but does not
provide a formal stability guarantee.

Usage:
  python train_grid_action.py --task Isaac-Minipupper-GridAction-Stand-v0 --num_envs 32 --max_iterations 1000
  python train_grid_action.py --task Isaac-Minipupper-GridAction-Direct-v0 --num_envs 32 --max_iterations 1500 --resume --checkpoint logs/ppo/grid_action_stand/<run>/model_900.pt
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
    if sys.platform != "win32" or args.headless:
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

parser = argparse.ArgumentParser(description="Train grid-action discrete PPO.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", type=str, default="Isaac-Minipupper-GridAction-Direct-v0")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=1500)
parser.add_argument("--resume", action="store_true", default=False)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--experiment_name", type=str, default="grid_action")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

_append_windows_d3d12_kit_args(args_cli)

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import copy
import os
import random
import time
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch

# Register task environments
import task  # noqa: F401

# Import discrete PPO runner
from ppo.runner_discrete import DiscreteOnPolicyRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

# --- Discrete PPO config ---
GRID_PPO_CFG = {
    "seed": 42,
    "num_steps_per_env": 64,       # ~1/3 gait cycle per rollout
    "save_interval": 100,
    "reward_csv_every": 100,       # write reward snapshot to CSV every N iterations
    "policy": {
        "actor_hidden_dims": [128, 64],
        "critic_hidden_dims": [128, 64],
        "activation": "tanh",
        "safety_bias_scale": 0.2,
        "policy_temperature": 1.0,  # reduced from 1.5 — less uniform action distribution
        "exploration_epsilon": 0.05, # reduced from 0.12 — less random noise in rollouts
    },
    "algorithm": {
        "learning_rate": 1e-4,     # reduced from 3e-4 — cuts reward oscillation amplitude
        "gamma": 0.995,
        "lam": 0.99,
        "clip_param": 0.15,        # tighter clip — smaller policy steps
        "value_loss_coef": 1.0,
        "entropy_coef": 0.01,      # reduced from 0.05 — let policy commit to good actions
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "max_grad_norm": 0.5,      # tighter gradient clipping
        "desired_kl": None,
        "use_clipped_value_loss": True,
    },
}


def _set_global_seed(seed: int) -> None:
    """设置全局随机种子，保证实验可复现。

    Args:
        seed: 随机种子。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _print_device_info(device: str) -> None:
    """打印当前训练设备信息。

    Args:
        device: 设备字符串。
    """
    resolved_device = torch.device(device if device != "cuda" else "cuda:0")
    if resolved_device.type == "cuda" and torch.cuda.is_available():
        device_index = 0 if resolved_device.index is None else resolved_device.index
        device_name = torch.cuda.get_device_name(device_index)
        print(f"[INFO] Device: cuda:{device_index} ({device_name})")
    else:
        print(f"[INFO] Device: {resolved_device}")


def _build_env_cfg(task_name: str):
    """Create the environment config that matches the selected training task."""
    from task.grid_action_env_cfg import GridActionEnvCfg, GridActionStandCfg

    cfg_map = {
        "Isaac-Minipupper-GridAction-Direct-v0": GridActionEnvCfg,
        "Isaac-Minipupper-GridAction-Stand-v0": GridActionStandCfg,
    }
    if task_name not in cfg_map:
        raise ValueError(f"Unsupported task for this script: {task_name}")
    return cfg_map[task_name]()


def _build_runner_cfg(task_name: str, seed: int) -> dict:
    """Create task-specific PPO settings without mutating the shared defaults."""
    cfg = copy.deepcopy(GRID_PPO_CFG)
    cfg["seed"] = seed

    if task_name == "Isaac-Minipupper-GridAction-Stand-v0":
        # Stand training uses a slower gait and a longer rollout horizon.
        cfg["num_steps_per_env"] = 128

    return cfg


def main():
    _set_global_seed(args_cli.seed)
    env_cfg = _build_env_cfg(args_cli.task)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed

    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg.sim.device = device
    _print_device_info(device)

    experiment_name = args_cli.experiment_name
    if experiment_name == "grid_action":
        experiment_name = "grid_action_stand" if "Stand" in args_cli.task else "grid_action_walk"

    log_root = os.path.join("logs", "ppo", experiment_name)
    log_root = os.path.abspath(log_root)
    log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    print(f"[INFO] Log dir: {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos", "train"),
            step_trigger=lambda step: step % args_cli.video_interval == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )

    start_time = time.time()

    cfg = _build_runner_cfg(args_cli.task, args_cli.seed)
    runner = DiscreteOnPolicyRunner(env, cfg, log_dir=log_dir, device=device)

    if args_cli.resume and args_cli.checkpoint:
        runner.load(args_cli.checkpoint)

    runner.learn(num_iterations=args_cli.max_iterations, init_at_random_ep_len=True)

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")
    print(
        f"Reproduce: python train_grid_action.py --task {args_cli.task} "
        f"--num_envs {args_cli.num_envs} --max_iterations {args_cli.max_iterations} "
        f"--seed {args_cli.seed}"
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
