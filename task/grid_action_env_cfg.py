"""Grid Action environment configuration for Mini Pupper.

Finite discrete action space: policy picks one of K candidate foot
landing positions per swing. Candidate masking steers learning toward
more stable support polygons, but it is not a hard stability guarantee.

Current configuration targets flat-ground balance and basic walking.
"""

from pathlib import Path

from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ImuCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils


_USD_ROOT = Path(__file__).resolve().parents[1] / "usd"
_MINI_PUPPER_USD = str((_USD_ROOT / "mini-pupper.usd").resolve())


@configclass
class GridActionEnvCfg(DirectRLEnvCfg):
    # ---- env ----
    decimation = 2  # GC at 100 Hz, sim at 200 Hz
    episode_length_s = 5.0  # 10s × 200Hz / decimation2 = 1000 control steps
    K = 9  # candidates per foot: 7×3 grid inside ellipse → 9 distinct points
    action_space = 9  # overridden to Discrete(K) in env __init__
    # actor obs: 23 scalar + 4*K candidate features = 23 + 36 = 59
    # Added stance-centroid XY so the policy can infer where the support polygon
    # sits relative to the base and learn when it must shift mass forward / sideways.
    observation_space = 59
    obs_critic_dim = 62  # actor obs + 3 extra critic features
    state_space = 0

    # ---- simulation ----
    sim: SimulationCfg = SimulationCfg(dt=1 / 200, render_interval=decimation)

    # ---- robot (identical to walk_stright) ----
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_MINI_PUPPER_USD,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.065),  # measured settled height + small margin
            joint_pos={
                # Corrected from 0.785/-1.57 (equal-link assumption, foot at 2mm)
                # to equilibrium angles that place foot_link at 8mm (sphere contact):
                #   FK at 0.928/-1.728 → foot_link world z = 8.0mm ✓
                #   3-foot stance now supports body weight (contact force is load-proportional)
                "lf_hip_joint": 0.0,
                "lf_upper_leg_joint": 0.928,
                "lf_lower_leg_joint": -1.728,
                "rf_hip_joint": 0.0,
                "rf_upper_leg_joint": 0.928,
                "rf_lower_leg_joint": -1.728,
                "lh_hip_joint": 0.0,
                "lh_upper_leg_joint": 0.928,
                "lh_lower_leg_joint": -1.728,
                "rh_hip_joint": 0.0,
                "rh_upper_leg_joint": 0.928,
                "rh_lower_leg_joint": -1.728,
            },
        ),
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[
                    ".*_hip_joint",
                    ".*_upper_leg_joint",
                    ".*_lower_leg_joint",
                ],
                effort_limit=4.0,
                velocity_limit=10.5,
                stiffness=115.0,
                damping=8.0,
            ),
        },
    )

    # ---- IMU ----
    imu_cfg: ImuCfg = ImuCfg(
        prim_path="/World/envs/env_.*/Robot/imu_link",
        update_period=0.01,
    )

    # ---- scene ----
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=2.0,
        replicate_physics=True,
    )

    # ---- joint names ----
    leg_joint_names = [
        "lf_hip_joint",
        "lf_upper_leg_joint",
        "lf_lower_leg_joint",
        "rf_hip_joint",
        "rf_upper_leg_joint",
        "rf_lower_leg_joint",
        "lh_hip_joint",
        "lh_upper_leg_joint",
        "lh_lower_leg_joint",
        "rh_hip_joint",
        "rh_upper_leg_joint",
        "rh_lower_leg_joint",
    ]

    # ---- trot gait ----
    gait_freq = 1.0  # Hz  (cycle=100 steps, swing=25 steps @ 100Hz control)
    swing_duty = 0.25  # fraction of cycle per foot in swing
    swing_height = 0.022  # target swing clearance (m) for hind feet; increased to prevent swing-foot scraping
    front_swing_height = 0.032  # front feet need taller arc to match hind (longer reach → same height needs more clearance)
    nominal_base_height = (
        0.053  # actual settled height at default joints (test_swing: 53mm)
    )

    # ---- candidate grid ----
    grid_nx = 7  # grid resolution in forward direction
    grid_ny = 3  # grid resolution in lateral direction

    # ---- Raibert gains (velocity-adaptive grid center) ----
    k_v_x = 0.05  # forward velocity feedforward
    k_p_y = 0.06  # lateral drift correction (P), reduced to avoid over-steering swing targets sideways
    k_d_y = 0.05  # lateral velocity damping (D), reduced with k_p_y for calmer lateral placement

    # ---- workspace ellipse ----
    reach_x_front = 0.045
    reach_x_rear = 0.030
    reach_y = 0.015

    # ---- forward-landing guards ----
    # Under forward command, keep swing footholds slightly ahead of liftoff and
    # avoid near-zero dx selections that stall progression.
    min_front_step_x = 0.006
    min_hind_step_x = 0.004
    min_front_offset_x = 0.008
    min_hind_offset_x = 0.007
    forward_select_gain = 0.8  # weight of forward-step preference in candidate tie-breaks

    # ---- stability filter (hysteresis thresholds) ----
    # Loose thresholds: allow most candidates through so the policy has meaningful choices.
    # The reward (r_support) provides the stability gradient; the mask only blocks clearly
    # bad footholds. Tight thresholds (old: enter=+3mm) collapse the valid set to 1
    # candidate, removing most of the learning signal for foothold selection.
    stability_enter_threshold = (
        -0.010
    )  # enter valid when candidate puts COM ≤10mm outside next tri
    stability_exit_threshold = (
        -0.020
    )  # drop out only when 20mm outside (hysteresis gap = 10mm)
    min_valid_candidates = 2  # keep at least this many options to avoid policy entropy collapse

    # ---- IK link lengths ----
    # Measured directly from body frame origins at zero joints (test_foot_geometry.py):
    #   upper_leg_link → lower_leg_link distance = 0.0502 m
    #   lower_leg_link → foot_link distance       = 0.0560 m
    upper_leg_length = 0.0502
    lower_leg_length = 0.0560

    # ---- nominal foot positions in body frame [x, y, z] ----
    # z = -0.0517m (measured body-to-foot-link depth)
    # LF/RF: FK at upper=0.928, lower=-1.728 → foot_rel.x≈0 → foot_x = hip_x
    # LH/RH: FK at upper=0.80,  lower=-1.718 → foot_rel.x≈-0.008 → foot_x = hip_x - 0.008
    #   This places hind feet 8mm BEHIND the hip (traditional quadruped rear stance),
    #   which moves the support-triangle centroid rearward so the COM sits comfortably
    #   inside the triangle (≈25mm margin) during any front-leg swing.
    #   Previously (upper=0.928) hind feet were directly below hips, putting the COM
    #   right on the triangle edge → marginal stability → backward collapse.
    nominal_foot_pos_b = [
        [0.060, 0.043, -0.052],  # LF  (hip_x=0.0601, hip_y=0.0432)
        [0.060, -0.043, -0.052],  # RF
        [-0.059, 0.043, -0.052],  # LH  (hip_x=-0.0589)
        [-0.059, -0.043, -0.052],  # RH
    ]

    # hip joint positions in body frame (for IK origin)
    # = lf_upper_leg_link position at zero joints, measured from test_foot_geometry.py
    # This is the start of the 2-link sagittal chain (upper_leg_joint origin).
    # LF measured: (+0.0601, +0.0432, +0.0171)  RF: mirror y  LH/RH: mirror x
    hip_positions_b = [
        [0.0601, 0.0432, 0.0171],  # LF
        [0.0601, -0.0432, 0.0171],  # RF
        [-0.0589, 0.0432, 0.0171],  # LH
        [-0.0589, -0.0432, 0.0171],  # RH
    ]

    # ---- reward weights (12 terms) ----
    # locomotion
    w_vel_track = 4.0
    vel_track_sigma = 0.15
    w_progress = 6.0   # halved from 11.0 — reduce value loss scale
    w_no_progress = 6.0  # -w * relu(vx_min - vx), active only when command is moving
    min_progress_vx = 0.05  # minimum desired forward speed before penalty
    min_progress_cmd = 0.02  # disable no-progress penalty for near-zero commands
    w_forward = 8.0   # halved from 12.0
    w_backstep = 6.0  # extra penalty for negative swing-step at swing start
    w_lateral = 1.0  # -w * y²
    w_abduction = 2.0  # -w * inward_drift
    # gait quality
    w_tc = 0.2
    w_sl = 0.18
    w_sel_margin = 2.0   # reduced from 3.0
    w_sel_drift = 1.5    # reduced from 2.0
    # posture
    w_height = 20.0   # halved from 30.0
    w_roll = 5.0      # reduced from 8.0
    w_pitch = 1.0
    pitch_target = 0.05
    pitch_max = 0.35
    w_ang = 0.2
    # COM support
    w_support = 1.0
    w_com_fwd = 0.6
    support_margin_scale = (
        0.010
    )
    rear_margin_scale = 0.025

    terminal_reward = -50.0  # was -5.0 (dead); now applied in runner — fall costs ~50 vs ~900 ep reward

    # ---- velocity command ----
    # 固定为单一低速命令，减少速度切换带来的策略扰动。
    cmd_vel_x_range = [0.06, 0.08]

    # ---- stance height feedback ----
    # target_z = ground_z + k_stance_height * (base_height - nominal_base_height)
    # Trot: 2 legs only, needs aggressive height recovery to counter mid-swing sag.
    k_stance_height = 1.4

    # ---- COM-shift controller gains ----
    # com_shift_upper_gain: constant forward offset on stance foot targets (always active)
    # com_shift_swing_boost: extra forward push during swing, peaks at mid-swing (sin)
    #   total offset = (upper_gain + swing_boost * sin(phase*pi)) * cmd_vx
    com_shift_hip_gain = 0.0
    com_shift_upper_gain = 0.25
    com_shift_swing_boost = 0.35  # extra push during swing phase (trot: 2 legs must drive body)
    # Feedback terms to prevent backward collapse in trot:
    #   - vel_err_gain: if vx < cmd_vx, increase stance forward push
    #   - com_lag_gain: if COM is behind stance centroid, increase push
    com_shift_vel_err_gain = 0.14   # m offset per (m/s) forward velocity deficit
    com_shift_com_lag_gain = 1.10   # m offset per m COM-behind-centroid distance
    com_shift_max_offset = 0.038   # cap stance forward target shift (m); slightly reduced so swing pair can unload and lift

    # ---- swing-start safety gate ----
    swing_gate_min_height = (
        0.0  # disabled
    )
    swing_gate_max_attitude = (
        3.14  # disabled
    )

    # ---- reset / termination ----
    max_episode_length = 500
    fall_height_threshold = 0.030  # settled=0.060m, 3cm margin before termination
    # 姿态终止阈值设置为约 31.5°。
    max_attitude_angle = 0.55
    termination_grace_steps = 10
    success_forward_distance = 0.5
    max_lateral_drift = 0.5
    knee_contact_threshold = 0.02  # m; terminate only if lower leg gets within ~8mm of ground

    # ---- debug ----
    debug_ik = False
    debug_swing_lower_min = -1.10  # swing-only: prevent over-straight knee at landing
    # (was -1.60: clipped hind swing legs >26mm forward, causing 11mm short landing)
    debug_swing_knee_flex = 0.28  # extra knee flexion during early swing, faded out before touchdown
    hind_swing_flex_scale = 0.55   # hind legs get this fraction of debug_swing_knee_flex
    debug_swing_hip_abs_max = 0.45  # temporary guard to prevent extreme swing hip ab/adduction

    # ---- hip rotation limit (IK clamp) ----
    # Default hip joints are all 0.0 rad (legs straight out laterally).
    # Clamps all hip servo commands within ±delta of the default to prevent
    # extreme ab/adduction on both swing and stance legs.
    hip_angle_delta = 0.20  # rad ≈ 11°; max hip rotation from neutral

    # ---- knee angle deviation limit (IK clamp) ----
    # knee_angle = acos(cos_knee) is the interior angle between upper and lower leg links.
    # At default joints: lower=-1.728 → knee_angle = π - 1.728 ≈ 81°.
    # Keeps IK output within ±delta of the nominal pose.
    # Trot: 2-leg stance must push harder → wider limit (was 0.15 for 3-leg walk).
    # 0.25 rad ≈ 14°, gives ~14mm extension headroom to recover from 2-leg sag.
    knee_angle_delta = 0.3       # rad ≈ 14°; stance legs — widened for trot 2-leg support
    swing_knee_angle_delta = 0.45  # rad ≈ 37°; swing leg only — more freedom to lift cleanly

    # ---- knee reward ----
    # Penalises measured knee angle (π + lower_leg_joint_pos) deviating from the
    # initial (default) value. Saturates at knee_reward_sigma so extreme deviations
    # don't dominate the reward signal.
    w_knee = 1.5          # reward weight
    knee_reward_sigma = 0.20  # rad ≈ 11°; deviation at which penalty reaches −w_knee


@configclass
class GridActionStandCfg(GridActionEnvCfg):
    """Phase 1: stand + COM-shift training.

    The robot learns to:
      - maintain standing height while the gait cycle runs
      - keep upright posture
      - transfer COM into the support triangle each time a foot lifts
      - avoid stance-foot slip

    No forward velocity command.  Forward rewards zeroed.
    Graduate to GridActionEnvCfg once COM-shift is reliable.
    """

    episode_length_s = 8.0  # longer episodes — robot only needs to stand

    # ---- gait: slower cycle so robot has more time to learn each COM shift ----
    gait_freq = 0.4  # slower cycle: more time to shift COM before each swing

    # ---- velocity command: zero — stand in place ----
    cmd_vel_x_range = [0.0, 0.0]

    # ---- candidate stability: tighter than walk to bias toward safer 3-leg supports ----
    stability_enter_threshold = 0.000
    stability_exit_threshold = -0.008

    # ---- reward weights ----
    # Forward terms — all zeroed
    w_vel_track = 4.0
    w_progress = 0.0
    w_no_progress = 0.0
    w_forward = 0.0

    # Stability terms — strong
    w_height = 80.0  # heavy penalty for sinking
    w_roll = 14.0  # stricter roll suppression during single-leg swing preparation
    w_pitch = 5.0  # stronger pitch shaping during COM transfer
    pitch_target = 0.03  # less forward lean needed for standing than walking
    w_ang = 1.5  # damp roll/pitch oscillation more aggressively
    k_stance_height = 1.1  # slightly stronger height recovery while balancing in place

    # COM-shift: reward COM staying inside stance triangle + forward of centroid
    w_support = 12.0
    w_com_fwd = 8.0  # primary signal for learning forward COM placement
    support_margin_scale = 0.008
    rear_margin_scale = 0.010

    # Gait quality
    w_tc = 1.5  # follow the gait schedule precisely
    w_sl = 1.0  # no stance-foot slip

    # Mild drift penalty — allow small lateral movement, not drift
    w_lateral = 1.0
    w_abduction = 3.0  # stronger in stand phase: feet must stay spread

    # ---- swing-start safety gate: allow waiting briefly for posture recovery ----
    swing_gate_min_height = 0.046
    swing_gate_max_attitude = 0.24

    # ---- termination ----
    success_forward_distance = 999.0  # never succeed by walking — phase 1 has no goal
    max_lateral_drift = 0.3  # tighter: robot should stay roughly in place
    max_episode_length = 400  # 8 s × 100 Hz / decimation
