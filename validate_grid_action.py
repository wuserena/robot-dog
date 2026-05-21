"""Validate a Mini Pupper grid-action model checkpoint.

Measures per episode:
  - Steps before fall (terminated) or timeout
  - Forward displacement (m)
  - Attitude angle: roll / pitch / tilt-from-vertical (deg)
  - Slip: mean XY foot speed when foot is in contact (m/s)
  - Ground clearance: mean foot height during swing phase (m)
  - Energy: estimated mechanical power integrated over the episode (J)

Outputs:
  <output>_steps.csv   — per-step detail (one row per control step)
  <output>_summary.csv — per-episode summary (one row per episode)

Usage:
  python validate_grid_action.py --checkpoint logs/ppo/grid_action_walk/<run>/model_XXXXX.pt --output results/validate --num_episodes 5
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Validate grid-action checkpoint.")
parser.add_argument("--task", type=str, default="Isaac-Minipupper-GridAction-Direct-v0")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel envs (use 1 for clean per-episode stats).")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num_episodes", type=int, default=5, help="Number of episodes to evaluate.")
parser.add_argument("--max_steps", type=int, default=1000, help="Safety step cap per episode.")
parser.add_argument("--stochastic", action="store_true", default=False, help="Use sampling policy instead of argmax.")
parser.add_argument("--output", type=str, default="results/validate", help="Output path prefix (without file extension).")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import math
import os
from pathlib import Path

import gymnasium as gym
import torch

import task  # noqa: F401

from ppo.runner_discrete import DiscreteOnPolicyRunner

GRID_PPO_CFG: dict = {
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

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _build_env_cfg(task_name: str):
    from task.grid_action_env_cfg import GridActionEnvCfg, GridActionStandCfg
    cfg_map = {
        "Isaac-Minipupper-GridAction-Direct-v0": GridActionEnvCfg,
        "Isaac-Minipupper-GridAction-Stand-v0": GridActionStandCfg,
    }
    if task_name not in cfg_map:
        raise ValueError(f"Unsupported task: {task_name}")
    return cfg_map[task_name]()


def _load_checkpoint_dims(checkpoint_path: str) -> tuple[int, int, int]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    obs_actor_dim = int(sd["actor.0.weight"].shape[1])
    k_dim = int(sd["actor.4.weight"].shape[0])
    obs_critic_dim = int(sd["critic.0.weight"].shape[1])
    return obs_actor_dim, k_dim, obs_critic_dim


def _resolve_obs(obs_dict) -> torch.Tensor:
    if isinstance(obs_dict, tuple):
        obs_dict = obs_dict[0]
    if isinstance(obs_dict, dict):
        return obs_dict.get("policy", obs_dict.get("obs"))
    return obs_dict


def _quat_to_euler_zyx(quat: torch.Tensor) -> tuple[float, float, float]:
    """Convert Isaac Lab quaternion (w, x, y, z) → ZYX Euler angles in radians."""
    w, x, y, z = quat[0].item(), quat[1].item(), quat[2].item(), quat[3].item()
    # Roll (rotation about X)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    # Pitch (rotation about Y)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    # Yaw (rotation about Z)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _get_step_metrics(uw, dt_control: float, env_idx: int = 0) -> dict:
    """Extract all validation metrics for env `env_idx` from the current physics state."""
    i = env_idx
    origin = uw.scene.env_origins[i]

    # ---- Position & velocity ------------------------------------------------
    pos_w = uw.robot.data.root_pos_w[i]
    vel_w = uw.robot.data.root_lin_vel_w[i]
    x = (pos_w[0] - origin[0]).item()
    y = (pos_w[1] - origin[1]).item()
    z = (pos_w[2] - origin[2]).item()
    vx = vel_w[0].item()
    vy = vel_w[1].item()
    vz = vel_w[2].item()

    # ---- Attitude -----------------------------------------------------------
    # Roll / pitch / yaw from base quaternion
    quat = uw.robot.data.root_quat_w[i]
    roll, pitch, yaw = _quat_to_euler_zyx(quat)

    # Overall tilt from vertical (same formula as _get_dones)
    gravity_b = uw.imu.data.projected_gravity_b[i]
    cos_tilt = (-gravity_b[2]).clamp(-1.0, 1.0)
    tilt_rad = math.acos(cos_tilt.item())

    # ---- Ground clearance (swing feet only) ---------------------------------
    foot_pos_w = uw.robot.data.body_pos_w[i, uw._foot_body_ids, :]   # (4, 3)
    ground_z = origin[2].item()
    foot_heights = foot_pos_w[:, 2] - ground_z                        # (4,)
    swing_mask = uw.desired_contact[i] < 0.5                          # True = swinging
    n_swing = int(swing_mask.sum().item())
    clearance_mean = float(foot_heights[swing_mask].mean().item()) if n_swing > 0 else float("nan")

    # ---- Slip (contact feet only) -------------------------------------------
    foot_vel_w = uw.robot.data.body_lin_vel_w[i, uw._foot_body_ids, :2]  # (4, 2)
    slip_speed = torch.norm(foot_vel_w, dim=1)                            # (4,)
    contact_mask = uw.desired_contact[i] > 0.5
    n_contact = int(contact_mask.sum().item())
    slip_mean = float(slip_speed[contact_mask].mean().item()) if n_contact > 0 else float("nan")

    # ---- Energy (mechanical power, implicit PD actuator estimate) -----------
    # τ = Kp*(q_des − q) − Kd*q̇   →   power = |τ · q̇|
    Kp = float(uw.cfg.robot_cfg.actuators["legs"].stiffness)
    Kd = float(uw.cfg.robot_cfg.actuators["legs"].damping)
    q     = uw.robot.data.joint_pos[i, uw._leg_joint_ids]    # (12,)
    qd    = uw.robot.data.joint_vel[i, uw._leg_joint_ids]    # (12,)
    q_des = uw.actions_joint[i]                               # (12,) PD targets

    # Squeeze any trailing dim (Isaac Lab occasionally returns (12, 1) for older versions)
    if qd.dim() > 1:
        qd = qd.squeeze(-1)
    if q.dim() > 1:
        q = q.squeeze(-1)

    torque = Kp * (q_des - q) - Kd * qd
    power_W = float((torque * qd).abs().sum().item())
    energy_step_J = power_W * dt_control

    return {
        "x": x,
        "y": y,
        "z": z,
        "vx": vx,
        "vy": vy,
        "vz": vz,
        "roll_deg": math.degrees(roll),
        "pitch_deg": math.degrees(pitch),
        "yaw_deg": math.degrees(yaw),
        "tilt_deg": math.degrees(tilt_rad),
        "slip_m_s": slip_mean,
        "clearance_m": clearance_mean,
        "power_W": power_W,
        "energy_step_J": energy_step_J,
        "cmd_x": uw.commands[i, 0].item(),
    }


def _classify_fall(metrics: dict, cfg) -> str:
    """Heuristic: classify most likely fall cause from the last captured state."""
    reasons = []
    if metrics["z"] < cfg.fall_height_threshold + 0.008:
        reasons.append(f"height({metrics['z'] * 1000:.1f}mm)")
    if abs(math.radians(metrics["tilt_deg"])) > cfg.max_attitude_angle * 0.80:
        reasons.append(f"attitude({metrics['tilt_deg']:.1f}deg)")
    if abs(metrics["y"]) > cfg.max_lateral_drift * 0.80:
        reasons.append(f"drift({abs(metrics['y']) * 1000:.1f}mm)")
    return "|".join(reasons) if reasons else "unknown(knee?)"


# --------------------------------------------------------------------------- #
# CSV schema
# --------------------------------------------------------------------------- #

STEP_CSV_FIELDS = [
    "episode", "step",
    "x", "y", "z",
    "vx", "vy", "vz",
    "roll_deg", "pitch_deg", "yaw_deg", "tilt_deg",
    "slip_m_s", "clearance_m",
    "power_W", "energy_step_J",
    "cmd_x",
    "fell",
]

SUMMARY_CSV_FIELDS = [
    "episode", "checkpoint",
    "steps_to_event", "fell", "fell_reason",
    "forward_displacement_m", "max_x_m",
    "mean_tilt_deg",
    "mean_roll_deg", "mean_pitch_deg",
    "mean_slip_m_s",
    "mean_clearance_m",
    "total_energy_J",
    "mean_cmd_x",
]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    checkpoint_path = os.path.abspath(args_cli.checkpoint)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_prefix = Path(args_cli.output).resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    steps_csv   = Path(str(output_prefix) + "_steps.csv")
    summary_csv = Path(str(output_prefix) + "_summary.csv")

    # ------------------------------------------------------------------
    # Build env
    # ------------------------------------------------------------------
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

    uw = env.unwrapped
    # Control step duration in seconds
    dt_control = env_cfg.sim.dt * env_cfg.decimation

    step_rows: list[dict] = []
    summary_rows: list[dict] = []

    # ------------------------------------------------------------------
    # Episode loop
    # ------------------------------------------------------------------
    for ep in range(args_cli.num_episodes):
        obs = _resolve_obs(env.reset())
        ep_step = 0
        fell = False
        fell_reason = "timeout_or_goal"

        # Running accumulators
        sum_tilt = 0.0
        sum_roll = 0.0
        sum_pitch = 0.0
        sum_slip = 0.0;  n_slip = 0
        sum_clearance = 0.0;  n_clearance = 0
        total_energy_J = 0.0
        sum_cmd_x = 0.0
        max_x = float("-inf")
        last_x = 0.0
        last_metrics: dict = {}

        for _ in range(args_cli.max_steps):
            # Read current valid physics state BEFORE stepping
            metrics = _get_step_metrics(uw, dt_control)
            last_metrics = metrics

            # Policy inference
            with torch.inference_mode():
                actions = policy(obs)
            step_result = env.step(actions)

            if len(step_result) == 5:
                obs, _, terminated, truncated, _ = step_result
                dones = terminated | truncated
                fell_this_step = bool(terminated[0].item())
            else:
                obs, _, dones, _ = step_result
                fell_this_step = bool(dones[0].item())  # terminated vs truncated not separated

            obs = _resolve_obs(obs)
            ep_step += 1

            # Accumulate
            sum_tilt      += metrics["tilt_deg"]
            sum_roll      += abs(metrics["roll_deg"])
            sum_pitch     += abs(metrics["pitch_deg"])
            sum_cmd_x     += metrics["cmd_x"]
            total_energy_J += metrics["energy_step_J"]
            max_x          = max(max_x, metrics["x"])
            last_x         = metrics["x"]

            if not math.isnan(metrics["slip_m_s"]):
                sum_slip += metrics["slip_m_s"];  n_slip += 1
            if not math.isnan(metrics["clearance_m"]):
                sum_clearance += metrics["clearance_m"];  n_clearance += 1

            # Record per-step row
            step_rows.append({
                "episode": ep + 1,
                "step": ep_step,
                **{k: (f"{v:.6f}" if isinstance(v, float) and not math.isnan(v) else v)
                   for k, v in metrics.items()},
                "fell": int(fell_this_step),
            })

            if dones[0].item():
                if fell_this_step:
                    fell = True
                    fell_reason = _classify_fall(last_metrics, uw.cfg)
                else:
                    fell = False
                    fell_reason = "timeout_or_goal"
                break

        # Episode summary
        n = max(ep_step, 1)
        summary_rows.append({
            "episode": ep + 1,
            "checkpoint": checkpoint_path,
            "steps_to_event": ep_step,
            "fell": int(fell),
            "fell_reason": fell_reason,
            "forward_displacement_m": round(last_x, 6),
            "max_x_m": round(max_x, 6),
            "mean_tilt_deg": round(sum_tilt / n, 4),
            "mean_roll_deg": round(sum_roll / n, 4),
            "mean_pitch_deg": round(sum_pitch / n, 4),
            "mean_slip_m_s": round(sum_slip / max(n_slip, 1), 6),
            "mean_clearance_m": round(sum_clearance / max(n_clearance, 1), 6),
            "total_energy_J": round(total_energy_J, 4),
            "mean_cmd_x": round(sum_cmd_x / n, 4),
        })

        print(
            f"[ep {ep + 1:2d}/{args_cli.num_episodes}]  "
            f"steps={ep_step:4d}  fell={fell}({fell_reason})  "
            f"x={last_x:+.4f}m  tilt={sum_tilt / n:.2f}°  "
            f"slip={sum_slip / max(n_slip, 1):.4f}m/s  "
            f"clr={sum_clearance / max(n_clearance, 1) * 1000:.1f}mm  "
            f"E={total_energy_J:.2f}J"
        )
        sys.stdout.flush()

    env.close()

    # ------------------------------------------------------------------
    # Write CSVs
    # ------------------------------------------------------------------
    with open(steps_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STEP_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(step_rows)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    # ------------------------------------------------------------------
    # Aggregate summary
    # ------------------------------------------------------------------
    total_eps   = len(summary_rows)
    fell_count  = sum(r["fell"] for r in summary_rows)
    mean_steps  = sum(r["steps_to_event"] for r in summary_rows) / max(total_eps, 1)
    mean_x      = sum(r["forward_displacement_m"] for r in summary_rows) / max(total_eps, 1)
    mean_energy = sum(r["total_energy_J"] for r in summary_rows) / max(total_eps, 1)
    mean_tilt   = sum(r["mean_tilt_deg"] for r in summary_rows) / max(total_eps, 1)
    mean_slip   = sum(r["mean_slip_m_s"] for r in summary_rows) / max(total_eps, 1)
    mean_clr    = sum(r["mean_clearance_m"] for r in summary_rows) / max(total_eps, 1)

    print("\n" + "=" * 60)
    print("  AGGREGATE RESULTS")
    print("=" * 60)
    print(f"  Episodes evaluated    : {total_eps}")
    print(f"  Fall rate             : {fell_count}/{total_eps}")
    print(f"  Mean steps-to-event   : {mean_steps:.1f}")
    print(f"  Mean forward disp.    : {mean_x:+.4f} m")
    print(f"  Mean tilt (deg)       : {mean_tilt:.2f}°")
    print(f"  Mean slip (m/s)       : {mean_slip:.4f}")
    print(f"  Mean clearance (mm)   : {mean_clr * 1000:.2f}")
    print(f"  Mean total energy (J) : {mean_energy:.2f}")
    print("=" * 60)
    print(f"\nStep-level CSV  → {steps_csv}")
    print(f"Summary CSV     → {summary_csv}")
    sys.stdout.flush()

    os._exit(0)


if __name__ == "__main__":
    main()
