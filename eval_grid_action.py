"""评估 Mini Pupper 离散落脚点策略的短步数表现。"""

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate grid-action checkpoint.")
parser.add_argument("--task", type=str, default="Isaac-Minipupper-GridAction-Direct-v0")
parser.add_argument("--checkpoint", type=str, required=True, help="待评估的 checkpoint 路径。")
parser.add_argument("--num_envs", type=int, default=1, help="评估环境数。")
parser.add_argument("--seed", type=int, default=42, help="随机种子。")
parser.add_argument("--steps", type=int, default=200, help="评估步数。")
parser.add_argument("--stochastic", action="store_true", default=False, help="是否使用采样策略。")
parser.add_argument("--output", type=str, required=True, help="评估结果输出文件。")
parser.add_argument("--log_swings", action="store_true", default=False, help="是否打印每次摆腿起始的候选选择。")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import task  # noqa: F401

from ppo.runner_discrete import DiscreteOnPolicyRunner


GRID_PPO_CFG: dict[str, object] = {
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
    """构造与任务匹配的环境配置。"""
    from task.grid_action_env_cfg import GridActionEnvCfg, GridActionStandCfg

    cfg_map = {
        "Isaac-Minipupper-GridAction-Direct-v0": GridActionEnvCfg,
        "Isaac-Minipupper-GridAction-Stand-v0": GridActionStandCfg,
    }
    if task_name not in cfg_map:
        raise ValueError(f"Unsupported task for this script: {task_name}")
    return cfg_map[task_name]()


def _load_checkpoint_dims(checkpoint_path: str) -> tuple[int, int, int]:
    """从 checkpoint 自动读取 actor/critic 输入维度与动作数。"""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]
    obs_actor_dim = int(state_dict["actor.0.weight"].shape[1])
    k_dim = int(state_dict["actor.4.weight"].shape[0])
    obs_critic_dim = int(state_dict["critic.0.weight"].shape[1])
    return obs_actor_dim, k_dim, obs_critic_dim


def _resolve_policy_obs(obs_dict: object) -> torch.Tensor:
    """从 Isaac 环境返回值中提取 actor 观测。"""
    if isinstance(obs_dict, tuple):
        obs_dict = obs_dict[0]
    if isinstance(obs_dict, dict):
        return obs_dict.get("policy", obs_dict.get("obs"))
    return obs_dict


def _write_summary(output_path: Path, summary: str) -> None:
    """写入评估摘要文件。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary, encoding="utf-8")


def main() -> None:
    """执行评估并输出关键指标。"""
    checkpoint_path = os.path.abspath(args_cli.checkpoint)
    output_path = Path(args_cli.output).resolve()
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    env_cfg = _build_env_cfg(args_cli.task)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed

    device = args_cli.device if args_cli.device is not None else "cuda:0"
    env_cfg.sim.device = device

    obs_actor_dim, k_dim, obs_critic_dim = _load_checkpoint_dims(checkpoint_path)
    env_cfg.observation_space = obs_actor_dim
    env_cfg.K = k_dim
    env_cfg.action_space = k_dim
    env_cfg.obs_critic_dim = obs_critic_dim

    env = gym.make(args_cli.task, cfg=env_cfg)
    runner = DiscreteOnPolicyRunner(env, GRID_PPO_CFG, log_dir=None, device=device)
    runner.load(checkpoint_path)
    policy = runner.get_inference_policy(device=device, stochastic=args_cli.stochastic)

    obs = _resolve_policy_obs(env.reset())
    uw = env.unwrapped

    resets = 0
    max_x = float("-inf")
    min_x = float("inf")
    mean_cmd = 0.0
    mean_vx = 0.0
    end_x = 0.0

    for step in range(args_cli.steps):
        with torch.inference_mode():
            actions = policy(obs)
            step_result = env.step(actions)

        if len(step_result) == 5:
            obs, _, terminated, truncated, _ = step_result
            dones = terminated | truncated
        else:
            obs, _, dones, _ = step_result

        obs = _resolve_policy_obs(obs)

        base_x = float(uw.robot.data.root_pos_w[0, 0].item() - uw.scene.env_origins[0, 0].item())
        base_y = float(uw.robot.data.root_pos_w[0, 1].item() - uw.scene.env_origins[0, 1].item())
        base_z = float(uw.robot.data.root_pos_w[0, 2].item() - uw.scene.env_origins[0, 2].item())
        vel_x = float(uw.robot.data.root_lin_vel_w[0, 0].item())
        cmd_x = float(uw.commands[0, 0].item())

        max_x = max(max_x, base_x)
        min_x = min(min_x, base_x)
        mean_cmd += cmd_x
        mean_vx += vel_x
        end_x = base_x
        resets += int(dones[0].item())

        if args_cli.log_swings and bool(uw.swing_just_started[0].item()):
            swing_foot = int(uw.current_swing_foot[0].item())
            cand_idx = int(uw.chosen_candidate_idx[0].item())
            cand_dx = float(uw.selected_candidate_offset_b[0, 0].item())
            cand_dy = float(uw.selected_candidate_offset_b[0, 1].item())
            cand_margin = float(uw.selected_candidate_margin[0].item())
            cand_valid = bool(uw.selected_candidate_valid[0].item())
            valid_count = int(uw.valid_mask[0].sum().item())
            print(
                f"[swing] step={step:04d} foot={swing_foot} cand={cand_idx} "
                f"dx={cand_dx:+.4f} dy={cand_dy:+.4f} margin={cand_margin:+.4f} "
                f"chosen_valid={cand_valid} "
                f"valid={valid_count}/{uw.cfg.K}"
            )
            sys.stdout.flush()

        if step % 25 == 0 or step == args_cli.steps - 1:
            print(
                f"[eval] step={step:04d} x={base_x:+.4f} y={base_y:+.4f} z={base_z:+.4f} "
                f"vx={vel_x:+.4f} cmd={cmd_x:+.4f} resets={resets}"
            )
            sys.stdout.flush()

    env.close()

    steps = max(args_cli.steps, 1)
    summary = "\n".join(
        [
            f"checkpoint={checkpoint_path}",
            f"task={args_cli.task}",
            f"mode={'stochastic' if args_cli.stochastic else 'deterministic'}",
            f"steps={args_cli.steps}",
            f"resets={resets}",
            f"end_x={end_x:+.6f}",
            f"max_x={max_x:+.6f}",
            f"min_x={min_x:+.6f}",
            f"mean_cmd_x={mean_cmd / steps:+.6f}",
            f"mean_vx={mean_vx / steps:+.6f}",
        ]
    )
    print(summary)
    sys.stdout.flush()
    _write_summary(output_path, summary)
    os._exit(0)


if __name__ == "__main__":
    main()
