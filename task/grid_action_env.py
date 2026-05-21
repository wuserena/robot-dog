"""Grid Action environment for Mini Pupper on flat ground.

Finite discrete action space with stability-guided foothold selection.

Current scope:
  1. Flat-ground balance and walking.
  2. Discrete foothold selection with analytical swing-leg IK.

Architecture:
  1. Generate K candidate foot landing positions (Raibert-centered grid)
  2. Score/filter candidates using support-triangle margin heuristics
  3. Policy picks 1 index from the remaining candidates (Categorical)
  4. Bezier swing arc + analytical IK → 12 joint targets → PD controller

Notes:
  - Action is chosen ONCE per swing and latched for the entire swing phase.
  - Actor observation is latched at swing start; critic observation is live.
  - Candidate filtering biases the policy toward stable footholds, but does not
    mathematically guarantee that every selected foothold is dynamically stable.
"""

from __future__ import annotations

import math
import torch
import gymnasium as gym
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import Imu
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .grid_action_env_cfg import GridActionEnvCfg


class GridActionEnv(DirectRLEnv):
    cfg: GridActionEnvCfg

    def __init__(self, cfg: GridActionEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Override action space to Discrete
        self.single_action_space = gym.spaces.Discrete(cfg.K)
        self.action_space = gym.spaces.Discrete(cfg.K)

        K = cfg.K
        N = self.num_envs

        # ---- joint / body indices ----
        # preserve_order=True: return DOF indices in cfg.leg_joint_names order (LF,RF,LH,RH).
        # Default preserve_order=False returns in robot's internal DOF order (URDF: LF,LH,RF,RH),
        # which swaps RF↔LH joints and causes cross-wired IK.
        self._leg_joint_ids, _ = self.robot.find_joints(
            self.cfg.leg_joint_names, preserve_order=True
        )
        foot_names = ["lf_foot_link", "rf_foot_link", "lh_foot_link", "rh_foot_link"]
        raw_ids, found_names = self.robot.find_bodies(foot_names)
        self._foot_body_ids = []
        for name in foot_names:
            idx = found_names.index(name)
            self._foot_body_ids.append(raw_ids[idx])

        # Lower-leg (knee) body IDs in LF, RF, LH, RH order for knee-contact termination.
        knee_names = [
            "lf_lower_leg_link",
            "rf_lower_leg_link",
            "lh_lower_leg_link",
            "rh_lower_leg_link",
        ]
        knee_raw_ids, knee_found_names = self.robot.find_bodies(knee_names)
        self._knee_body_ids = []
        for name in knee_names:
            if name in knee_found_names:
                idx = knee_found_names.index(name)
                self._knee_body_ids.append(knee_raw_ids[idx])

        # ---- constant tensors ----
        self.nominal_foot_pos_b = torch.tensor(
            cfg.nominal_foot_pos_b, dtype=torch.float32, device=self.device
        )
        self.hip_positions_b = torch.tensor(
            cfg.hip_positions_b, dtype=torch.float32, device=self.device
        )
        # hip sign: +1 for left legs, -1 for right legs (IK convention)
        self._hip_sign = torch.tensor([1.0, -1.0, 1.0, -1.0], device=self.device)
        # per-leg forward Raibert scale (hind legs get half)
        self._fwd_scale = torch.tensor([1.0, 1.0, 0.5, 0.5], device=self.device)
        # reach per leg
        self._reach_x = torch.tensor(
            [cfg.reach_x_front, cfg.reach_x_front, cfg.reach_x_rear, cfg.reach_x_rear],
            device=self.device,
        )
        # Trot stance table: maps pair index → 2 stance feet.
        #   pair 0 (LF+RH) swings → stance RF(1) + LH(2)
        #   pair 1 (RF+LH) swings → stance LF(0) + RH(3)
        self._trot_stance_t = torch.tensor(
            [[1, 2], [0, 3]], device=self.device, dtype=torch.long
        )

        # ---- build candidate grid offsets (once) ----
        self._build_candidate_offsets()

        # ---- buffers ----
        self.gait_phase = torch.zeros(N, device=self.device)
        self.desired_contact = torch.zeros(N, 4, device=self.device)
        self.prev_desired_contact = torch.ones(N, 4, device=self.device)
        self.prev_contact = torch.zeros(N, 4, device=self.device)
        self.stance_footholds_w = torch.zeros(N, 4, 3, device=self.device)
        self.liftoff_pos_w = torch.zeros(N, 4, 3, device=self.device)
        self.commands = torch.zeros(N, 3, device=self.device)
        self.actions_joint = torch.zeros(N, 12, device=self.device)  # PD targets

        # swing state
        self.swing_just_started = torch.zeros(N, dtype=torch.bool, device=self.device)
        self.current_swing_foot = torch.zeros(N, dtype=torch.long, device=self.device)
        self.current_swing_pair = torch.zeros(N, dtype=torch.long, device=self.device)
        self.partner_swing_foot = torch.zeros(N, dtype=torch.long, device=self.device)
        self.phase_in_swing = torch.zeros(N, device=self.device)
        self.any_foot_swinging = torch.zeros(N, dtype=torch.bool, device=self.device)

        # candidate buffers
        self.candidates_w = torch.zeros(N, K, 3, device=self.device)
        self.candidates_offset_b = torch.zeros(
            N, K, 2, device=self.device
        )  # dx, dy from shoulder
        self.partner_candidates_w = torch.zeros(N, K, 3, device=self.device)
        self.partner_candidates_offset_b = torch.zeros(N, K, 2, device=self.device)
        self.candidate_margins = torch.zeros(N, K, device=self.device)
        self.valid_mask = torch.ones(N, K, dtype=torch.bool, device=self.device)
        self.prev_valid_mask = torch.ones(N, K, dtype=torch.bool, device=self.device)
        self.current_margin = torch.zeros(N, device=self.device)

        # latched decision
        self.chosen_candidate_idx = torch.zeros(N, dtype=torch.long, device=self.device)
        self.chosen_target_w = torch.zeros(N, 3, device=self.device)
        self.partner_chosen_target_w = torch.zeros(N, 3, device=self.device)
        self.selected_candidate_valid = torch.ones(N, dtype=torch.bool, device=self.device)
        self.selected_candidate_margin = torch.zeros(N, device=self.device)
        self.selected_candidate_offset_b = torch.zeros(N, 2, device=self.device)

        # stance-foot joint targets (held stable across steps, not re-read from physics)
        self.stance_joint_targets = torch.zeros(N, 12, device=self.device)

        # latched actor obs (frozen at swing start)
        obs_actor_dim = cfg.observation_space
        self.latched_obs_actor = torch.zeros(N, obs_actor_dim, device=self.device)
        # live critic obs
        self.obs_critic_buf = torch.zeros(N, cfg.obs_critic_dim, device=self.device)

        print(
            f"[GridAction] K={K}, obs_actor={obs_actor_dim}, obs_critic={cfg.obs_critic_dim}"
        )
        print(f"[GridAction] Foot IDs (LF,RF,LH,RH): {self._foot_body_ids}")
        print(f"[GridAction] Knee IDs (LF,RF,LH,RH): {self._knee_body_ids}")
        print(
            f"[GridAction] Leg joint IDs (LF0-2,RF3-5,LH6-8,RH9-11): {self._leg_joint_ids}"
        )
        # Sanity: joint names at each position
        jnames = [self.robot.joint_names[i] for i in self._leg_joint_ids]
        print(f"[GridAction] Joint names in order: {jnames}")

    # ------------------------------------------------------------------
    # Candidate grid (built once at startup)
    # ------------------------------------------------------------------
    def _build_candidate_offsets(self):
        """Build K grid offsets inside the workspace ellipse for each foot."""
        self.grid_offsets = []  # list of 4 tensors, each (K, 2)
        for i in range(4):
            rx = self._reach_x[i].item()
            ry = self.cfg.reach_y
            offsets = []
            for dx in torch.linspace(-rx, rx, self.cfg.grid_nx):
                for dy in torch.linspace(-ry, ry, self.cfg.grid_ny):
                    if (dx.item() / rx) ** 2 + (dy.item() / ry) ** 2 <= 1.0 + 1e-6:
                        offsets.append([dx.item(), dy.item()])
            # pad / truncate to exactly K
            while len(offsets) < self.cfg.K:
                offsets.append([0.0, 0.0])
            offsets = offsets[: self.cfg.K]
            self.grid_offsets.append(torch.tensor(offsets, device=self.device))
            print(f"  foot {i}: {min(len(offsets), self.cfg.K)} candidates")

    # ------------------------------------------------------------------
    # Candidate generation (at swing start)
    # ------------------------------------------------------------------
    def _generate_candidates(self):
        """Generate K candidates for both feet in the trot pair, in world frame."""
        N = self.num_envs
        K = self.cfg.K
        base_pos = self.robot.data.root_pos_w[:, :3]
        base_quat = self.robot.data.root_quat_w
        v_com = self.robot.data.root_lin_vel_w[:, :3]
        lateral_drift = base_pos[:, 1] - self.scene.env_origins[:, 1]
        ground_z = self.scene.env_origins[:, 2]

        for n_idx in range(N):
            if not self.swing_just_started[n_idx]:
                continue
            pair = self.current_swing_pair[n_idx].item()
            lead_foot = self._trot_pairs[pair][0]
            partner_foot = self._trot_pairs[pair][1]

            for foot_i, (cand_buf, off_buf) in [
                (lead_foot, (self.candidates_w, self.candidates_offset_b)),
                (partner_foot, (self.partner_candidates_w, self.partner_candidates_offset_b)),
            ]:
                si = foot_i
                nominal_b = self.nominal_foot_pos_b[si]  # (3,)
                offsets = self.grid_offsets[si]  # (K, 2)

                ref_vx = 0.5 * (v_com[n_idx, 0].item() + self.commands[n_idx, 0].item())
                raibert_dx = self._fwd_scale[si].item() * self.cfg.k_v_x * ref_vx
                raibert_dy = (
                    -self.cfg.k_p_y * lateral_drift[n_idx].item()
                    - self.cfg.k_d_y * v_com[n_idx, 1].item()
                )

                for k in range(K):
                    cx = nominal_b[0] + raibert_dx + offsets[k, 0]
                    cy = nominal_b[1] + raibert_dy + offsets[k, 1]
                    cz = nominal_b[2]
                    cand_b = torch.tensor([cx, cy, cz], device=self.device)

                    off_buf[n_idx, k, 0] = raibert_dx + offsets[k, 0]
                    off_buf[n_idx, k, 1] = raibert_dy + offsets[k, 1]

                    cand_w = base_pos[n_idx] + quat_apply(
                        base_quat[n_idx].unsqueeze(0), cand_b.unsqueeze(0)
                    ).squeeze(0)
                    cand_w[2] = ground_z[n_idx]
                    cand_buf[n_idx, k] = cand_w

    # ------------------------------------------------------------------
    # Stability margin (point-in-triangle)
    # ------------------------------------------------------------------
    @staticmethod
    def _edge_signed_dist(p1, p2, q):
        """Signed distance from q to directed edge p1→p2 (2D, batch N)."""
        ex = p2[:, 0] - p1[:, 0]
        ey = p2[:, 1] - p1[:, 1]
        qx = q[:, 0] - p1[:, 0]
        qy = q[:, 1] - p1[:, 1]
        cross = ex * qy - ey * qx
        length = torch.sqrt(ex * ex + ey * ey).clamp(min=1e-8)
        return cross / length

    def _point_triangle_margin(self, point_xy, tri_xy):
        """Min signed distance from point to any edge of triangle (batch N).
        Positive = inside, negative = outside."""
        A = tri_xy[:, 0, :]
        B = tri_xy[:, 1, :]
        C = tri_xy[:, 2, :]
        # ensure CCW
        cross_abc = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (
            C[:, 0] - A[:, 0]
        )
        cw = cross_abc < 0
        B_new = torch.where(cw.unsqueeze(1), C, B)
        C_new = torch.where(cw.unsqueeze(1), B, C)
        d1 = self._edge_signed_dist(A, B_new, point_xy)
        d2 = self._edge_signed_dist(B_new, C_new, point_xy)
        d3 = self._edge_signed_dist(C_new, A, point_xy)
        return torch.min(torch.min(d1, d2), d3)

    def _point_quad_margin(self, point_xy, quad_xy):
        """Min signed distance from point to any edge of convex quadrilateral (batch N).
        Vertices must be in CCW order. Positive = inside, negative = outside.

        Args:
            point_xy: (N, 2) query point
            quad_xy: (N, 4, 2) quadrilateral vertices in CCW order
        """
        A, B, C, D = quad_xy[:, 0], quad_xy[:, 1], quad_xy[:, 2], quad_xy[:, 3]
        d1 = self._edge_signed_dist(A, B, point_xy)
        d2 = self._edge_signed_dist(B, C, point_xy)
        d3 = self._edge_signed_dist(C, D, point_xy)
        d4 = self._edge_signed_dist(D, A, point_xy)
        return torch.min(torch.min(d1, d2), torch.min(d3, d4))

    def _compute_candidate_margins(self):
        """Compute stability margin for each candidate pair (trot: quad margin).

        For each candidate index k, builds a quadrilateral from:
          - 2 candidate positions (lead + partner at index k)
          - 2 current stance foot positions
        in CCW order [LF, LH, RH, RF] and computes COM-in-quad margin.
        """
        N = self.num_envs
        K = self.cfg.K
        foot_pos_xy = self.robot.data.body_pos_w[:, self._foot_body_ids, :2]  # (N,4,2)
        com_xy = self.robot.data.root_pos_w[:, :2]

        # foot_to_quad maps foot index → position in CCW quad [LF(0), LH(2), RH(3), RF(1)]
        foot_to_quad = [0, 3, 1, 2]  # foot 0→pos 0, foot 1→pos 3, foot 2→pos 1, foot 3→pos 2

        for k in range(K):
            quad = torch.zeros(N, 4, 2, device=self.device)
            for pair_idx in range(2):
                pair_mask = self.current_swing_pair == pair_idx
                if not pair_mask.any():
                    continue
                lead = self._trot_pairs[pair_idx][0]
                partner = self._trot_pairs[pair_idx][1]
                stance_a = self._trot_stance[pair_idx][0]
                stance_b = self._trot_stance[pair_idx][1]
                # Place candidates and stance feet into CCW-ordered quad
                quad[pair_mask, foot_to_quad[lead], :] = self.candidates_w[pair_mask, k, :2]
                quad[pair_mask, foot_to_quad[partner], :] = self.partner_candidates_w[pair_mask, k, :2]
                quad[pair_mask, foot_to_quad[stance_a], :] = foot_pos_xy[pair_mask, stance_a]
                quad[pair_mask, foot_to_quad[stance_b], :] = foot_pos_xy[pair_mask, stance_b]
            self.candidate_margins[:, k] = self._point_quad_margin(com_xy, quad)

        # Current stability margin: during 2-foot stance, use signed distance
        # from COM to the line between the 2 stance feet.
        pair = self.current_swing_pair  # (N,)
        stance_indices = self._trot_stance_t[pair]  # (N, 2)
        arange_n = torch.arange(N, device=self.device)
        A = foot_pos_xy[arange_n, stance_indices[:, 0]]  # (N, 2)
        B = foot_pos_xy[arange_n, stance_indices[:, 1]]  # (N, 2)
        self.current_margin = self._edge_signed_dist(A, B, com_xy)

    def _update_valid_mask(self):
        """Apply a hysteresis-based stability preference to candidate validity.

        For trot, each candidate index k controls BOTH the lead (front) and partner
        (hind) foot placement.  Validity criteria are applied per-foot and intersected.
        """
        margins = self.candidate_margins
        enter = self.cfg.stability_enter_threshold
        exit_t = self.cfg.stability_exit_threshold
        was_valid = self.prev_valid_mask.clone()
        new_valid = was_valid.clone()
        new_valid[~was_valid & (margins > enter)] = True
        new_valid[was_valid & (margins < exit_t)] = False
        # only update envs where swing just started
        for n_idx in range(self.num_envs):
            if self.swing_just_started[n_idx]:
                allowed_mask = torch.ones(
                    self.cfg.K, dtype=torch.bool, device=self.device
                )
                self.valid_mask[n_idx] = new_valid[n_idx]

                if self.commands[n_idx, 0].item() > 0.02:
                    pair = self.current_swing_pair[n_idx].item()
                    lead_foot = self._trot_pairs[pair][0]
                    partner_foot = self._trot_pairs[pair][1]

                    # Lead foot (front): must not land behind liftoff
                    lead_liftoff_x = self.liftoff_pos_w[n_idx, lead_foot, 0].item()
                    allowed_mask &= self.candidates_w[n_idx, :, 0] >= (lead_liftoff_x + self.cfg.min_front_step_x)
                    # Partner foot (hind): must not land behind liftoff
                    partner_liftoff_x = self.liftoff_pos_w[n_idx, partner_foot, 0].item()
                    allowed_mask &= self.partner_candidates_w[n_idx, :, 0] >= (partner_liftoff_x + self.cfg.min_hind_step_x)

                    # Front leg: keep the step from drifting rearward under forward command.
                    # A slightly positive lower bound prevents the policy from selecting
                    # backward-biased footholds that trigger rear collapse.
                    allowed_mask &= self.candidates_offset_b[n_idx, :, 0] >= self.cfg.min_front_offset_x
                    # Front leg: avoid over-extension (keep some exploration room)
                    allowed_mask &= self.candidates_offset_b[n_idx, :, 0] <= 0.040
                    # Hind leg: require at least a small forward step so the stance pair
                    # keeps driving the trunk ahead instead of letting it sag backward.
                    allowed_mask &= self.partner_candidates_offset_b[n_idx, :, 0] >= self.cfg.min_hind_offset_x

                    # Forward-preference score: keep stability margin as primary term,
                    # but break ties toward larger forward steps.
                    front_dx = self.candidates_offset_b[n_idx, :, 0]
                    hind_dx = self.partner_candidates_offset_b[n_idx, :, 0]
                    fwd_pref = 0.5 * (
                        front_dx / max(self.cfg.reach_x_front, 1e-6)
                        + hind_dx / max(self.cfg.reach_x_rear, 1e-6)
                    )
                    select_scores = self.candidate_margins[n_idx] + self.cfg.forward_select_gain * fwd_pref
                else:
                    select_scores = self.candidate_margins[n_idx]

                self.valid_mask[n_idx] &= allowed_mask

                # Keep a minimum number of options so Categorical entropy does not
                # collapse to zero from masking alone.
                min_k = max(1, int(self.cfg.min_valid_candidates))
                cur_count = int(self.valid_mask[n_idx].sum().item())
                if cur_count < min_k:
                    promote_mask = (self.candidate_margins[n_idx] > exit_t) & allowed_mask
                    if promote_mask.any():
                        promote_scores = select_scores.clone()
                        promote_scores[~promote_mask] = -1e9
                    else:
                        promote_scores = select_scores.clone()
                        promote_scores[~allowed_mask] = -1e9
                    topk = torch.topk(promote_scores, k=min(min_k, self.cfg.K)).indices
                    self.valid_mask[n_idx, topk] = True
        self.prev_valid_mask = self.valid_mask.clone()

        # Always keep at least one fallback candidate.
        for n_idx in range(self.num_envs):
            if not self.valid_mask[n_idx].any():
                allowed_mask = torch.ones(
                    self.cfg.K, dtype=torch.bool, device=self.device
                )
                if self.commands[n_idx, 0].item() > 0.02:
                    pair = self.current_swing_pair[n_idx].item()
                    lead_foot = self._trot_pairs[pair][0]
                    partner_foot = self._trot_pairs[pair][1]
                    lead_liftoff_x = self.liftoff_pos_w[n_idx, lead_foot, 0].item()
                    allowed_mask &= self.candidates_w[n_idx, :, 0] >= (
                        lead_liftoff_x + self.cfg.min_front_step_x
                    )
                    partner_liftoff_x = self.liftoff_pos_w[n_idx, partner_foot, 0].item()
                    allowed_mask &= self.partner_candidates_w[n_idx, :, 0] >= (
                        partner_liftoff_x + self.cfg.min_hind_step_x
                    )
                    allowed_mask &= self.candidates_offset_b[n_idx, :, 0] >= self.cfg.min_front_offset_x
                    allowed_mask &= self.candidates_offset_b[n_idx, :, 0] <= 0.040
                    allowed_mask &= self.partner_candidates_offset_b[n_idx, :, 0] >= self.cfg.min_hind_offset_x
                    front_dx = self.candidates_offset_b[n_idx, :, 0]
                    hind_dx = self.partner_candidates_offset_b[n_idx, :, 0]
                    fwd_pref = 0.5 * (
                        front_dx / max(self.cfg.reach_x_front, 1e-6)
                        + hind_dx / max(self.cfg.reach_x_rear, 1e-6)
                    )
                    select_scores = self.candidate_margins[n_idx] + self.cfg.forward_select_gain * fwd_pref
                else:
                    select_scores = self.candidate_margins[n_idx]
                if allowed_mask.any():
                    masked_scores = select_scores.clone()
                    masked_scores[~allowed_mask] = -1e9
                    best = masked_scores.argmax()
                else:
                    best = select_scores.argmax()
                self.valid_mask[n_idx, best] = True

    # ------------------------------------------------------------------
    # Bezier swing trajectory
    # ------------------------------------------------------------------
    def _bezier_swing_waypoint(self, target_w, liftoff_w, t, swing_height=None):
        """Cubic Bezier swing arc with gentle touchdown.

        Args:
            target_w: (N,3) landing target in world frame
            liftoff_w: (N,3) liftoff position in world frame
            t: (N,) phase in swing 0→1
            swing_height: override clearance (m); defaults to self.cfg.swing_height
        Returns:
            (N,3) current waypoint in world frame
        """
        t = t.unsqueeze(1)

        xy = (1.0 - t) * liftoff_w[:, :2] + t * target_w[:, :2]

        z0 = liftoff_w[:, 2:3]
        z3 = target_w[:, 2:3]
        h = swing_height if swing_height is not None else self.cfg.swing_height

        # Raise the control points high enough that the realised cubic Bezier peak
        # is close to the requested swing clearance instead of only ~45% of it.
        # For symmetric endpoints, midpoint lift is 0.75 * control_lift, so use
        # 4/3 * h here to get an actual peak near h.
        control_lift = (4.0 / 3.0) * h
        z1 = z0 + control_lift
        z2 = z3 + control_lift

        z = (
            ((1 - t) ** 3) * z0
            + 3 * ((1 - t) ** 2) * t * z1
            + 3 * (1 - t) * (t**2) * z2
            + (t**3) * z3
        )

        return torch.cat([xy, z], dim=1)

    # ------------------------------------------------------------------
    # Analytical IK (3-DOF per leg)
    # ------------------------------------------------------------------
    def _leg_ik_batch(self, waypoint_w, foot_idx, is_swing: bool = False):
        """Pure 3-DOF analytical IK.  No swing-specific shaping is applied here;
        callers are responsible for adding swing flex / clamping afterwards.

        Args:
            waypoint_w: (N,3) world-frame target
            foot_idx:   (N,) which foot (0-3)
            is_swing:   if True, uses swing_knee_angle_delta (larger) to allow lift
        Returns:
            (N,3) joint angles [hip, upper, lower]  — raw, unclamped
        """
        N = self.num_envs
        base_pos = self.robot.data.root_pos_w[:, :3]
        base_quat = self.robot.data.root_quat_w

        # world → body frame (tilt-aware)
        relative_w = waypoint_w - base_pos
        waypoint_b = quat_apply_inverse(base_quat, relative_w)  # (N,3)

        l1 = self.cfg.upper_leg_length
        l2 = self.cfg.lower_leg_length

        joints = torch.zeros(N, 3, device=self.device)
        default_joint_targets = self.robot.data.default_joint_pos[:, self._leg_joint_ids]

        for n in range(N):
            si = foot_idx[n].item()
            hip_b = self.hip_positions_b[si]
            foot_rel = waypoint_b[n] - hip_b  # relative to hip joint

            fx = foot_rel[0]
            fy = foot_rel[1]
            fz = foot_rel[2]

            # Hip angle (frontal plane rotation)
            sign = self._hip_sign[si]
            hip = torch.atan2(sign * fy, -fz)

            # Project to sagittal plane
            d_frontal = torch.sqrt(fy**2 + fz**2).clamp(min=0.01)

            # 2-link planar IK
            D_sq = fx**2 + d_frontal**2
            D = torch.sqrt(D_sq).clamp(min=0.01)

            cos_knee = ((l1**2 + l2**2 - D_sq) / (2 * l1 * l2)).clamp(-1.0, 1.0)
            knee_angle = torch.acos(cos_knee)

            # Limit how far the knee angle can deviate from the default (nominal) pose.
            # knee_angle is the interior angle between the two leg links; default ≈ 81°.
            # Clamping here (before lower is derived) is the direct expression of:
            # "don't let the knee look too different from the initial angle".
            knee_angle_default = math.pi + default_joint_targets[n, si * 3 + 2].item()
            delta = self.cfg.swing_knee_angle_delta if is_swing else self.cfg.knee_angle_delta
            knee_angle = knee_angle.clamp(
                min=knee_angle_default - delta,
                max=knee_angle_default + delta,
            )

            lower = knee_angle - math.pi  # ∈ (-π, 0]

            phi = torch.atan2(fx, d_frontal)
            cos_alpha = ((D_sq + l1**2 - l2**2) / (2 * D * l1)).clamp(-1.0, 1.0)
            alpha = torch.acos(cos_alpha)
            upper = phi + alpha

            joints[n, 0] = hip
            joints[n, 1] = upper
            joints[n, 2] = lower

            if self.cfg.debug_ik and n == 0 and is_swing:
                leg_names = ("LF", "RF", "LH", "RH")
                leg_joint_slice = slice(si * 3, si * 3 + 3)
                default_leg = default_joint_targets[n, leg_joint_slice]
                if self.swing_just_started[n] or self.phase_in_swing[n] < 0.08:
                    print(
                        "[IKDBG-swing]"
                        f" leg={leg_names[si]}"
                        f" phase={self.phase_in_swing[n].item():.2f}"
                        f" foot_rel=({fx.item():+.4f},{fy.item():+.4f},{fz.item():+.4f})"
                        f" D={D.item():.4f}"
                        f" -> hip={hip.item():+.3f}"
                        f" upper={upper.item():+.3f}"
                        f" lower={lower.item():+.3f}"
                        f" | default=({default_leg[0].item():+.3f},{default_leg[1].item():+.3f},{default_leg[2].item():+.3f})"
                    )

        return joints

    # ------------------------------------------------------------------
    # Gait schedule
    # ------------------------------------------------------------------
    _phase_offset = [0.00, 0.50, 0.50, 0.00]  # LF, RF, LH, RH  (trot: LF+RH swing together, RF+LH swing together)
    _trot_pairs = [[0, 3], [1, 2]]   # pair 0: LF+RH, pair 1: RF+LH
    _trot_partner = [3, 2]            # partner foot index for pair 0, 1
    _trot_stance = [[1, 2], [0, 3]]   # stance feet when pair 0 or 1 swings
    # CCW vertex ordering for quadrilateral margin: LF(0), LH(2), RH(3), RF(1)
    _quad_order = [0, 2, 3, 1]

    # foot is considered "on ground" when its z is within this height of ground
    _CONTACT_Z_THRESH = 0.012  # 8mm sphere + 4mm margin = 12mm

    def _update_gait_schedule(self):
        """Advance trot gait phase and detect swing-pair transitions.

        Trot gait: LF+RH (pair 0) and RF+LH (pair 1) swing as diagonal pairs.
        Phase offsets: LF=0.0, RF=0.5, LH=0.5, RH=0.0
        """
        old_phase = self.gait_phase.clone()

        self.gait_phase += self.step_dt * self.cfg.gait_freq * 2.0 * math.pi
        self.gait_phase = torch.fmod(self.gait_phase, 2.0 * math.pi)
        eta = self.gait_phase / (2.0 * math.pi)

        for i in range(4):
            foot_eta = torch.fmod(eta - self._phase_offset[i] + 1.0, 1.0)
            self.desired_contact[:, i] = (foot_eta >= self.cfg.swing_duty).float()

        # ---- Swing-start safety gate ----------------------------------------
        # If a pair is about to leave the ground, check that the robot is stable
        # enough to survive on 2 legs.  If not, freeze the phase for that env.
        swing_about_to_start = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        for i in range(4):
            swing_about_to_start |= (self.prev_desired_contact[:, i] > 0.5) & (
                self.desired_contact[:, i] < 0.5
            )

        if swing_about_to_start.any():
            base_height = (
                self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            )
            grav_b = self.imu.data.projected_gravity_b
            attitude = torch.acos((-grav_b[:, 2]).clamp(-1.0, 1.0))

            unsafe = (base_height < self.cfg.swing_gate_min_height) | (
                attitude > self.cfg.swing_gate_max_attitude
            )
            hold = swing_about_to_start & unsafe
            if hold.any():
                self.gait_phase[hold] = old_phase[hold]
                self.desired_contact[hold] = 1.0
                eta = self.gait_phase / (2.0 * math.pi)
        # ---------------------------------------------------------------------

        # Detect which feet are in swing
        swing_mask = self.desired_contact < 0.5  # (N, 4)
        self.any_foot_swinging = swing_mask.any(dim=1)

        # Determine current swing pair: LF(0) swinging -> pair 0, RF(1) swinging -> pair 1
        # During double support (no feet swinging), keep the last active pair.
        pair_0_active = swing_mask[:, 0]  # LF swinging -> pair 0
        pair_1_active = swing_mask[:, 1]  # RF swinging -> pair 1
        self.current_swing_pair = torch.where(
            pair_0_active,
            torch.zeros_like(self.current_swing_pair),
            self.current_swing_pair,
        )
        self.current_swing_pair = torch.where(
            pair_1_active,
            torch.ones_like(self.current_swing_pair),
            self.current_swing_pair,
        )

        # Lead foot = pair index (0=LF, 1=RF), partner via lookup
        self.current_swing_foot = self.current_swing_pair.clone()
        self.partner_swing_foot[:] = 0
        self.partner_swing_foot[self.current_swing_pair == 0] = self._trot_partner[0]
        self.partner_swing_foot[self.current_swing_pair == 1] = self._trot_partner[1]

        # Swing-start detection: detect when a diagonal pair JUST started swinging.
        # Check the lead foot of each pair for the stance->swing transition.
        self.swing_just_started[:] = False
        for pair_idx in range(2):
            lead = self._trot_pairs[pair_idx][0]
            partner = self._trot_pairs[pair_idx][1]
            just_started = (self.prev_desired_contact[:, lead] > 0.5) & (
                self.desired_contact[:, lead] < 0.5
            )
            self.swing_just_started |= just_started
            # Record liftoff position for both feet in pair
            for foot_i in [lead, partner]:
                foot_pos_w = self.robot.data.body_pos_w[:, self._foot_body_ids[foot_i], :]
                self.liftoff_pos_w[:, foot_i, :] = torch.where(
                    just_started.unsqueeze(1), foot_pos_w, self.liftoff_pos_w[:, foot_i, :]
                )

        # Phase in swing (same for both feet in a pair since they share phase offset)
        for n in range(self.num_envs):
            lead = self.current_swing_foot[n].item()
            foot_eta = torch.fmod(eta[n] - self._phase_offset[lead] + 1.0, 1.0).item()
            self.phase_in_swing[n] = min(foot_eta / self.cfg.swing_duty, 1.0)

        self.prev_desired_contact = self.desired_contact.clone()

        # Touchdown detection (per-foot, unchanged from walk gait)
        foot_pos_w_all = self.robot.data.body_pos_w[:, self._foot_body_ids, :]
        ground_z = self.scene.env_origins[:, 2].unsqueeze(1)
        foot_z = foot_pos_w_all[:, :, 2] - ground_z
        current_contact = (foot_z <= self._CONTACT_Z_THRESH).float()
        for i in range(4):
            swing_just_ended = (
                (self.prev_desired_contact[:, i] < 0.5)
                & (self.desired_contact[:, i] > 0.5)
            )
            touchdown = (
                (self.prev_contact[:, i] < 0.5)
                & (current_contact[:, i] > 0.5)
                & (self.desired_contact[:, i] > 0.5)
            ) | (
                swing_just_ended & (current_contact[:, i] > 0.5)
            )
            self.stance_footholds_w[:, i, :] = torch.where(
                touchdown.unsqueeze(1),
                foot_pos_w_all[:, i, :],
                self.stance_footholds_w[:, i, :],
            )
        self.prev_contact = current_contact

    # ------------------------------------------------------------------
    # Build observations
    # ------------------------------------------------------------------
    def _get_stance_centroid_body_xy(self) -> torch.Tensor:
        """Return the current stance-foot centroid expressed in the body frame."""
        base_pos = self.robot.data.root_pos_w[:, :3]
        base_quat = self.robot.data.root_quat_w
        foot_pos_w = self.robot.data.body_pos_w[:, self._foot_body_ids, :]
        stance_mask = self.desired_contact > 0.5

        stance_sum = torch.zeros(self.num_envs, 3, device=self.device)
        stance_count = stance_mask.float().sum(dim=1, keepdim=True).clamp(min=1)
        for i in range(4):
            weight = stance_mask[:, i].float().unsqueeze(1)
            stance_sum += weight * foot_pos_w[:, i, :]

        stance_centroid_w = stance_sum / stance_count
        centroid_b = quat_apply_inverse(base_quat, stance_centroid_w - base_pos)
        return centroid_b[:, :2]

    def _build_obs_actor(self):
        """Build (23 + 4K)-dim actor observation vector. With K=9: 59 dims."""
        gravity_b = self.imu.data.projected_gravity_b
        lin_vel_b = self.imu.data.lin_vel_b
        ang_vel_b = self.imu.data.ang_vel_b
        centroid_b_xy = self._get_stance_centroid_body_xy()

        base_height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        height_err = (base_height - self.cfg.nominal_base_height).unsqueeze(1)  # (N,1)

        # swing pair indicator: mark both feet in the swinging diagonal pair
        onehot = torch.zeros(self.num_envs, 4, device=self.device)
        onehot.scatter_(1, self.current_swing_foot.unsqueeze(1), 1.0)
        onehot.scatter_(1, self.partner_swing_foot.unsqueeze(1), 1.0)

        obs = torch.cat(
            [
                gravity_b,  # 3
                lin_vel_b,  # 3
                ang_vel_b,  # 3
                self.desired_contact,  # 4
                onehot,  # 4
                self.phase_in_swing.unsqueeze(1),  # 1
                self.commands[:, 0:1],  # 1
                self.current_margin.unsqueeze(1),  # 1
                centroid_b_xy,  # 2
                height_err,  # 1
                self.candidates_offset_b[:, :, 0],  # K  (dx)
                self.candidates_offset_b[:, :, 1],  # K  (dy)
                self.candidate_margins,  # K
                self.valid_mask.float(),  # K
            ],
            dim=1,
        )
        return obs  # (N, 23 + 4K)

    def _build_obs_critic(self):
        """Build (obs_actor + 3)-dim critic observation. With K=9: 62 dims."""
        obs_actor = self.latched_obs_actor
        base_pos = self.robot.data.root_pos_w[:, :3]
        base_height = base_pos[:, 2] - self.scene.env_origins[:, 2]

        lateral_drift = (base_pos[:, 1] - self.scene.env_origins[:, 1]).unsqueeze(1)
        height_err = (base_height - self.cfg.nominal_base_height).unsqueeze(1)
        stance_mask = self.desired_contact > 0.5  # (N,4)
        stance_count = stance_mask.float().sum(dim=1, keepdim=True).clamp(min=1)

        # mean stance slip speed
        foot_vel_w = self.robot.data.body_lin_vel_w[:, self._foot_body_ids, :2]
        slip_speed = torch.norm(foot_vel_w, dim=2)  # (N,4)
        stance_slip = (slip_speed * stance_mask.float()).sum(
            dim=1
        ) / stance_count.squeeze(1)

        obs_critic = torch.cat(
            [
                obs_actor,
                lateral_drift,  # 1
                height_err,  # 1
                stance_slip.unsqueeze(1),  # 1
            ],
            dim=1,
        )
        return obs_critic  # (N, 62)

    # ------------------------------------------------------------------
    # RL interface
    # ------------------------------------------------------------------
    def _fix_body_masses(self):
        """Fix phantom body masses in USD before scene cloning."""
        from pxr import UsdPhysics

        stage = self.scene.stage
        phantom_keywords = ("debug", "camera", "optical", "imu", "hokuyo")
        robot_prim_path = self.cfg.robot_cfg.prim_path.replace(
            "/World/envs/env_.*", "/World/envs/env_0"
        )
        count = 0
        for prim in stage.Traverse():
            prim_path = str(prim.GetPath())
            if not prim_path.startswith(robot_prim_path):
                continue
            if not any(kw in prim.GetName() for kw in phantom_keywords):
                continue
            mass_api = UsdPhysics.MassAPI(prim)
            if not mass_api:
                mass_api = UsdPhysics.MassAPI.Apply(prim)
            mass_api.GetMassAttr().Set(0.001)
            count += 1
        if count > 0:
            print(f"[GridAction] Fixed {count} phantom body masses to 0.001 kg")

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.imu = Imu(self.cfg.imu_cfg)
        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=2.0,
                    dynamic_friction=1.5,
                    restitution=0.0,
                )
            ),
        )
        self._fix_body_masses()
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["imu"] = self.imu
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Convert discrete action index -> IK -> 12 joint targets (trot: 2 swing feet)."""
        if actions.dim() > 1:
            action_idx = actions.long().squeeze(-1)
        else:
            action_idx = actions.long()

        # At swing start, validate candidate and fallback to best valid if invalid.
        arange = torch.arange(self.num_envs, device=self.device)
        if self.swing_just_started.any():
            invalid_choice = self.swing_just_started & ~self.valid_mask[arange, action_idx]
            if invalid_choice.any():
                masked_margins = self.candidate_margins.clone()
                masked_margins[~self.valid_mask] = -1e9
                best_valid_idx = masked_margins.argmax(dim=1)
                action_idx = torch.where(invalid_choice, best_valid_idx, action_idx)

            started_idx = action_idx[self.swing_just_started]
            started_env_ids = arange[self.swing_just_started]
            self.selected_candidate_valid[self.swing_just_started] = self.valid_mask[
                started_env_ids, started_idx
            ]
            self.selected_candidate_margin[self.swing_just_started] = (
                self.candidate_margins[started_env_ids, started_idx]
            )
            self.selected_candidate_offset_b[self.swing_just_started] = (
                self.candidates_offset_b[started_env_ids, started_idx]
            )

        # Latch chosen candidate at swing start
        self.chosen_candidate_idx = torch.where(
            self.swing_just_started, action_idx, self.chosen_candidate_idx
        )
        # Update chosen target world positions for BOTH feet in pair
        self.chosen_target_w = self.candidates_w[arange, self.chosen_candidate_idx]
        self.partner_chosen_target_w = self.partner_candidates_w[arange, self.chosen_candidate_idx]

        # ---- Bezier swing for lead foot (front leg in each trot pair) ----
        lead_liftoff = self.liftoff_pos_w[arange, self.current_swing_foot]
        lead_waypoint_w = self._bezier_swing_waypoint(
            self.chosen_target_w, lead_liftoff, self.phase_in_swing,
            swing_height=self.cfg.front_swing_height,
        )
        lead_swing_joints = self._leg_ik_batch(lead_waypoint_w, self.current_swing_foot, is_swing=True)
        swing_phase = self.phase_in_swing
        flex_phase = (1.0 - swing_phase / 0.6).clamp(0.0, 1.0)
        lead_swing_joints[:, 2] = lead_swing_joints[:, 2] - self.cfg.debug_swing_knee_flex * flex_phase
        lead_swing_joints[:, 2] = lead_swing_joints[:, 2].clamp(max=self.cfg.debug_swing_lower_min)

        # ---- Bezier swing for partner foot (hind leg in each trot pair) ----
        # Hind legs use reduced knee flex (shorter limb = same flex lifts foot more)
        partner_liftoff = self.liftoff_pos_w[arange, self.partner_swing_foot]
        partner_waypoint_w = self._bezier_swing_waypoint(
            self.partner_chosen_target_w, partner_liftoff, self.phase_in_swing
        )
        partner_swing_joints = self._leg_ik_batch(partner_waypoint_w, self.partner_swing_foot, is_swing=True)
        hind_flex = self.cfg.debug_swing_knee_flex * self.cfg.hind_swing_flex_scale
        partner_swing_joints[:, 2] = partner_swing_joints[:, 2] - hind_flex * flex_phase
        partner_swing_joints[:, 2] = partner_swing_joints[:, 2].clamp(max=self.cfg.debug_swing_lower_min)

        # ---- Stance IK ----
        ground_z = self.scene.env_origins[:, 2]
        base_height = self.robot.data.root_pos_w[:, 2] - ground_z
        height_err = base_height - self.cfg.nominal_base_height
        cmd_vx = self.commands[:, 0]
        nominal_foot_z = (
            ground_z + self.cfg.nominal_base_height + self.nominal_foot_pos_b[0, 2]
        )
        stance_z = nominal_foot_z + self.cfg.k_stance_height * height_err

        # Phase-dependent stance push: during swing, stance legs push body forward
        # more aggressively.  Peak at mid-swing (phase=0.5) where sag is worst.
        # swing_push_boost goes 0 → 1 → 0 over the swing phase (sin curve).
        swing_push_boost = torch.sin(self.phase_in_swing * math.pi)  # (N,) 0-1-0
        swing_mask = self.any_foot_swinging.float()

        # Feedforward push from command speed
        fwd_ff = self.cfg.com_shift_upper_gain * cmd_vx + (
            self.cfg.com_shift_swing_boost * cmd_vx * swing_push_boost * swing_mask
        )

        # Feedback 1: if robot is slower than commanded, add push during swing.
        vel_x = self.robot.data.root_lin_vel_w[:, 0]
        vel_deficit = torch.relu(cmd_vx - vel_x)
        fwd_vel_fb = self.cfg.com_shift_vel_err_gain * vel_deficit * swing_mask

        # Feedback 2: if COM is behind stance centroid, add push during swing.
        foot_pos_w = self.robot.data.body_pos_w[:, self._foot_body_ids, :]
        stance_mask = (self.desired_contact > 0.5).float()
        stance_count = stance_mask.sum(dim=1).clamp(min=1.0)
        stance_centroid_x = (foot_pos_w[:, :, 0] * stance_mask).sum(dim=1) / stance_count
        com_lag = torch.relu(stance_centroid_x - self.robot.data.root_pos_w[:, 0])
        fwd_com_fb = self.cfg.com_shift_com_lag_gain * com_lag * swing_mask

        # Total forward offset with safety cap.
        fwd_offset = fwd_ff + fwd_vel_fb + fwd_com_fb
        fwd_offset = fwd_offset.clamp(min=0.0, max=self.cfg.com_shift_max_offset)
        self.extras["stance_fwd_offset"] = fwd_offset.mean().item()

        joint_targets = torch.zeros(self.num_envs, 12, device=self.device)

        foot_indices_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        for i in range(4):
            is_stance = self.desired_contact[:, i] > 0.5
            if not is_stance.any():
                continue
            target_w = self.stance_footholds_w[:, i, :].clone()
            target_w[:, 0] = target_w[:, 0] + fwd_offset
            target_w[:, 2] = stance_z
            foot_indices_buf[:] = i
            ik_j = self._leg_ik_batch(target_w, foot_indices_buf)
            sf3 = i * 3
            for j in range(3):
                joint_targets[arange, sf3 + j] = torch.where(
                    is_stance, ik_j[:, j], joint_targets[arange, sf3 + j]
                )

        # Overwrite LEAD swing leg joints
        sf3_lead = self.current_swing_foot * 3
        for j in range(3):
            idx = sf3_lead + j
            joint_targets[arange, idx] = torch.where(
                self.any_foot_swinging, lead_swing_joints[:, j], joint_targets[arange, idx]
            )

        # Overwrite PARTNER swing leg joints
        sf3_partner = self.partner_swing_foot * 3
        for j in range(3):
            idx = sf3_partner + j
            joint_targets[arange, idx] = torch.where(
                self.any_foot_swinging, partner_swing_joints[:, j], joint_targets[arange, idx]
            )

        joint_targets = joint_targets.clamp(-math.pi, math.pi)

        # Hard clamp hip servos
        hip_idx = [0, 3, 6, 9]
        hip_default = self.robot.data.default_joint_pos[:, self._leg_joint_ids][:, hip_idx]
        hip_delta = self.cfg.hip_angle_delta
        joint_targets[:, hip_idx] = joint_targets[:, hip_idx].clamp(
            min=hip_default - hip_delta,
            max=hip_default + hip_delta,
        )

        # Hard clamp lower_leg servos (skip swing legs)
        lower_idx = [2, 5, 8, 11]
        lower_default = self.robot.data.default_joint_pos[:, self._leg_joint_ids][:, lower_idx]
        delta = self.cfg.knee_angle_delta
        for li, joint_col in enumerate(lower_idx):
            foot_i = li
            is_swing_lead = self.any_foot_swinging & (self.current_swing_foot == foot_i)
            is_swing_partner = self.any_foot_swinging & (self.partner_swing_foot == foot_i)
            is_swing_foot = is_swing_lead | is_swing_partner
            clamped = joint_targets[:, joint_col].clamp(
                min=lower_default[:, li] - delta,
                max=lower_default[:, li] + delta,
            )
            joint_targets[:, joint_col] = torch.where(is_swing_foot, joint_targets[:, joint_col], clamped)

        self.actions_joint = joint_targets

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(
            self.actions_joint, joint_ids=self._leg_joint_ids
        )

    def _get_observations(self) -> dict:
        """Update gait, generate candidates at swing start, build obs."""
        # 1. gait schedule + swing detection
        self._update_gait_schedule()

        # 2. at swing start: generate candidates, stability test, mask
        if self.swing_just_started.any():
            self._generate_candidates()
            self._compute_candidate_margins()
            self._update_valid_mask()

            # build and latch actor obs for swing-start envs
            obs_actor = self._build_obs_actor()
            mask = self.swing_just_started.unsqueeze(1).expand_as(obs_actor)
            self.latched_obs_actor = torch.where(
                mask, obs_actor, self.latched_obs_actor
            )

        # 3. always build live critic obs
        self.obs_critic_buf = self._build_obs_critic()

        return {"policy": self.latched_obs_actor}

    def _get_rewards(self) -> torch.Tensor:
        N = self.num_envs
        arange = torch.arange(N, device=self.device)

        # --- locomotion ---
        vel_x = self.robot.data.root_lin_vel_w[:, 0]
        vel_cmd_x = self.commands[:, 0]
        vel_track_err = (vel_x - vel_cmd_x) / self.cfg.vel_track_sigma
        # Gate: reward is 0 when not moving forward, negative when going backward.
        # Old formula 2*exp(-err²)-1 gave +2.4 even at vx=0, enabling standing exploit.
        fwd_gate = (vel_x / torch.clamp(vel_cmd_x, min=1e-3)).clamp(0.0, 1.0)
        r_vel_track = self.cfg.w_vel_track * (
            torch.exp(-(vel_track_err**2)) * fwd_gate          # 0..w when fwd
            - torch.relu(-vel_x / 0.10).clamp(max=1.0)        # penalty for going backward
        )

        vel_x_clamped = vel_x.clamp(min=-0.25, max=0.25)
        r_progress = self.cfg.w_progress * vel_x_clamped
        no_progress = torch.relu(self.cfg.min_progress_vx - vel_x)
        moving_cmd = (vel_cmd_x > self.cfg.min_progress_cmd).float()
        r_no_progress = -self.cfg.w_no_progress * no_progress * moving_cmd

        # Forward reward: average step forward of both feet in the trot pair.
        lead_fi = self.current_swing_foot
        partner_fi = self.partner_swing_foot
        lead_lift_x = self.liftoff_pos_w[arange, lead_fi, 0]
        lead_tgt_x = self.chosen_target_w[:, 0]
        partner_lift_x = self.liftoff_pos_w[arange, partner_fi, 0]
        partner_tgt_x = self.partner_chosen_target_w[:, 0]
        step_fwd_lead = (lead_tgt_x - lead_lift_x) * self.swing_just_started.float()
        step_fwd_partner = (partner_tgt_x - partner_lift_x) * self.swing_just_started.float()
        step_fwd_avg = 0.5 * (step_fwd_lead / self.cfg.reach_x_front + step_fwd_partner / self.cfg.reach_x_rear)
        step_fwd_norm = step_fwd_avg.clamp(min=-1.0, max=1.0)
        r_forward = self.cfg.w_forward * step_fwd_norm
        r_backstep = -self.cfg.w_backstep * torch.relu(-step_fwd_norm)

        selected_margin = self.selected_candidate_margin * self.swing_just_started.float()
        sel_margin_norm = (selected_margin / self.cfg.support_margin_scale).clamp(
            min=-1.0, max=1.0
        )
        r_sel_margin = self.cfg.w_sel_margin * sel_margin_norm

        base_y = self.robot.data.root_pos_w[:, 1] - self.scene.env_origins[:, 1]
        r_lateral = -self.cfg.w_lateral * base_y**2

        selected_dy = (
            self.selected_candidate_offset_b[:, 1] * self.swing_just_started.float()
        )
        outward_step = torch.relu(base_y * selected_dy)
        r_sel_drift = -self.cfg.w_sel_drift * (outward_step / 0.015).clamp(
            min=0.0, max=1.0
        )

        # --- gait quality ---
        foot_pos_w = self.robot.data.body_pos_w[:, self._foot_body_ids, :]
        foot_heights = foot_pos_w[:, :, 2] - self.scene.env_origins[:, 2].unsqueeze(1)
        actual_contact = (foot_heights < self._CONTACT_Z_THRESH).float()
        r_tc = -self.cfg.w_tc * torch.abs(actual_contact - self.desired_contact).sum(
            dim=1
        )

        foot_vel_w = self.robot.data.body_lin_vel_w[:, self._foot_body_ids, :2]
        slip_speed = torch.norm(foot_vel_w, dim=2)
        slip_ratio = (slip_speed / 0.15).clamp(min=0.0, max=2.0)
        r_sl = -self.cfg.w_sl * (actual_contact * slip_ratio.square()).sum(dim=1)

        # --- foot abduction ---
        if self.cfg.w_abduction > 0.0:
            root_pos_w = self.robot.data.root_pos_w[:, :3]
            root_quat_w = self.robot.data.root_quat_w
            foot_pos_w = self.robot.data.body_pos_w[:, self._foot_body_ids, :]
            rel = (foot_pos_w - root_pos_w.unsqueeze(1)).reshape(N * 4, 3)
            foot_pos_b = quat_apply_inverse(
                root_quat_w.unsqueeze(1).expand(-1, 4, -1).reshape(N * 4, 4),
                rel,
            ).reshape(N, 4, 3)
            nominal_y = self.nominal_foot_pos_b[:, 1]
            foot_y_err = (nominal_y.unsqueeze(0) - foot_pos_b[:, :, 1]) * torch.sign(nominal_y).unsqueeze(0)
            foot_y_err = torch.relu(foot_y_err)
            r_abduction = -self.cfg.w_abduction * foot_y_err.mean(dim=1)
        else:
            r_abduction = torch.zeros(N, device=self.device)

        # --- posture ---
        base_height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        r_height = (
            -self.cfg.w_height
            * torch.relu(self.cfg.nominal_base_height - base_height) ** 2
        )

        gravity_b = self.imu.data.projected_gravity_b
        r_roll = -self.cfg.w_roll * gravity_b[:, 1] ** 2

        pitch_deficit = torch.relu(self.cfg.pitch_target - gravity_b[:, 0])
        pitch_excess = torch.relu(gravity_b[:, 0] - self.cfg.pitch_max)
        r_pitch = -self.cfg.w_pitch * (3.0 * pitch_deficit**2 + pitch_excess**2)

        r_ang = -self.cfg.w_ang * (
            self.robot.data.root_ang_vel_b[:, 0] ** 2
            + self.robot.data.root_ang_vel_b[:, 1] ** 2
        )

        # --- COM support: use quadrilateral margin (all 4 foot positions) ---
        if self.cfg.w_support > 0.0 or self.cfg.w_com_fwd > 0.0:
            foot_xy = self.robot.data.body_pos_w[:, self._foot_body_ids, :2]
            com_xy = self.robot.data.root_pos_w[:, :2]

            # Build CCW quad from all 4 feet: [LF(0), LH(2), RH(3), RF(1)]
            live_quad = foot_xy[:, self._quad_order, :]  # (N, 4, 2)
            live_margin = self._point_quad_margin(com_xy, live_quad)

            SAFETY_M = self.cfg.support_margin_scale
            # Support reward is gated: only counts as positive when robot moves
            # forward.  Standing still inside the quad gives 0, not +w_support.
            # This prevents "stand still and collect balance reward" exploitation.
            raw_support = (live_margin / SAFETY_M).clamp(-1.0, 1.0)
            # Penalty part (outside quad, raw < 0) always applies.
            # Bonus part (inside quad, raw > 0) requires both good tracking and
            # meaningful forward speed. This blocks the "stand still inside support"
            # exploitation path.
            vel_quality = torch.exp(-(vel_track_err**2))  # 0..1, reuse from above
            speed_ratio = (vel_x / torch.clamp(vel_cmd_x, min=1e-3)).clamp(0.0, 1.0)
            support_bonus_gate = vel_quality * speed_ratio
            r_support = self.cfg.w_support * torch.where(
                raw_support > 0,
                raw_support * support_bonus_gate,
                raw_support,                # penalty always applies
            )

            centroid_x = foot_xy[:, :, 0].mean(dim=1)
            rear_deficit = torch.relu(centroid_x - com_xy[:, 0])
            REAR_M = self.cfg.rear_margin_scale
            r_com_fwd = -self.cfg.w_com_fwd * (rear_deficit / REAR_M).clamp(0.0, 1.0)
        else:
            r_support = torch.zeros(N, device=self.device)
            r_com_fwd = torch.zeros(N, device=self.device)

        self.extras.update(
            {
                "r_vel_track": r_vel_track.mean().item(),
                "r_progress": r_progress.mean().item(),
                "r_no_progress": r_no_progress.mean().item(),
                "r_forward": r_forward.mean().item(),
                "r_backstep": r_backstep.mean().item(),
                "r_sel_margin": r_sel_margin.mean().item(),
                "r_sel_drift": r_sel_drift.mean().item(),
                "r_lateral": r_lateral.mean().item(),
                "r_tc": r_tc.mean().item(),
                "r_sl": r_sl.mean().item(),
                "r_abduction": r_abduction.mean().item(),
                "r_height": r_height.mean().item(),
                "r_roll": r_roll.mean().item(),
                "r_pitch": r_pitch.mean().item(),
                "r_ang": r_ang.mean().item(),
                "r_support": r_support.mean().item(),
                "r_com_fwd": r_com_fwd.mean().item(),
                "cand_valid_count": self.valid_mask.float().sum(dim=1).mean().item(),
                "cand_margin_mean": self.candidate_margins.mean().item(),
                "cand_margin_max": self.candidate_margins.max(dim=1).values.mean().item(),
                "cand_chosen_dx": self.selected_candidate_offset_b[:, 0].mean().item(),
                "cand_chosen_dy": self.selected_candidate_offset_b[:, 1].mean().item(),
                "cand_chosen_margin": self.selected_candidate_margin.mean().item(),
            }
        )

        return (
            r_vel_track
            + r_progress
            + r_no_progress
            + r_forward
            + r_backstep
            + r_sel_margin
            + r_sel_drift
            + r_lateral
            + r_tc
            + r_sl
            + r_abduction
            + r_height
            + r_roll
            + r_pitch
            + r_ang
            + r_support
            + r_com_fwd
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        in_grace = self.episode_length_buf < self.cfg.termination_grace_steps

        gravity_b = self.imu.data.projected_gravity_b
        cos_angle = (-gravity_b[:, 2]).clamp(-1.0, 1.0)
        attitude_angle = torch.acos(cos_angle)
        attitude_fail = attitude_angle > self.cfg.max_attitude_angle

        base_height = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        height_fail = base_height < self.cfg.fall_height_threshold

        # Knee-on-ground check: terminate only when any lower-leg link reaches near-ground.
        if len(self._knee_body_ids) > 0:
            knee_pos_w = self.robot.data.body_pos_w[:, self._knee_body_ids, :]
            ground_z = self.scene.env_origins[:, 2].unsqueeze(1)
            knee_heights = knee_pos_w[:, :, 2] - ground_z
            knee_on_ground = (
                knee_heights.min(dim=1).values < self.cfg.knee_contact_threshold
            )
        else:
            # If knee links cannot be resolved, disable knee termination safely.
            knee_on_ground = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        base_xy = self.robot.data.root_pos_w[:, :2]
        origin_xy = self.scene.env_origins[:, :2]
        progress_x = base_xy[:, 0] - origin_xy[:, 0]
        reached_goal = progress_x >= self.cfg.success_forward_distance
        drift_y = torch.abs(base_xy[:, 1] - origin_xy[:, 1])
        drifted = (drift_y > self.cfg.max_lateral_drift) & ~in_grace

        fell = (attitude_fail | height_fail | drifted | knee_on_ground) & ~in_grace
        time_out = time_out | reached_goal

        # Debug: print termination details for env 0 when it is about to terminate
        if fell[0] or time_out[0]:
            h0 = base_height[0].item()
            att0 = attitude_angle[0].item() * 57.2958
            dy0 = drift_y[0].item()
            step0 = self.episode_length_buf[0].item()
            print(
                f"[DONE] step={step0:4d}  h={h0 * 1000:6.1f}mm  att={att0:5.1f}°  drift={dy0 * 1000:6.1f}mm"
                f"  grace={in_grace[0].item()}"
                f"  | height_fail={height_fail[0].item()}  att_fail={attitude_fail[0].item()}"
                f"  drift_fail={drifted[0].item()}  knee_fail={knee_on_ground[0].item()}  timeout={time_out[0].item()}"
            )

        self.extras["task_success"] = reached_goal.sum().item()
        # Apply terminal fall penalty directly into extras so runner can add it.
        self.extras["terminal_reward"] = fell.float() * self.cfg.terminal_reward
        return fell, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        n = len(env_ids)
        self.commands[env_ids, 0] = (
            torch.FloatTensor(n)
            .uniform_(self.cfg.cmd_vel_x_range[0], self.cfg.cmd_vel_x_range[1])
            .to(self.device)
        )
        self.commands[env_ids, 1] = 0.0
        self.commands[env_ids, 2] = 0.0

        self.gait_phase[env_ids] = torch.rand(n, device=self.device) * 2.0 * math.pi
        self.desired_contact[env_ids] = 1.0
        self.prev_desired_contact[env_ids] = 1.0
        self.prev_contact[env_ids] = 0.0
        self.swing_just_started[env_ids] = False
        self.phase_in_swing[env_ids] = 0.0
        self.any_foot_swinging[env_ids] = False
        self.current_swing_pair[env_ids] = 0
        self.partner_swing_foot[env_ids] = self._trot_partner[0]
        self.chosen_candidate_idx[env_ids] = 0
        self.selected_candidate_valid[env_ids] = True
        self.selected_candidate_margin[env_ids] = 0.0
        self.selected_candidate_offset_b[env_ids] = 0.0
        self.valid_mask[env_ids] = True
        self.prev_valid_mask[env_ids] = True
        self.current_margin[env_ids] = 0.02
        self.latched_obs_actor[env_ids] = 0.0
        self.candidates_offset_b[env_ids] = 0.0
        self.partner_candidates_offset_b[env_ids] = 0.0
        self.candidate_margins[env_ids] = 0.0
        self.partner_candidates_w[env_ids] = 0.0
        self.partner_chosen_target_w[env_ids] = 0.0

        # Reset robot state
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        default_joint_targets = self.robot.data.default_joint_pos[env_ids, :][
            :, self._leg_joint_ids
        ]
        self.actions_joint[env_ids] = default_joint_targets
        self.stance_joint_targets[env_ids] = default_joint_targets

        # Init stance footholds from reset positions
        base_pos = self.robot.data.root_pos_w[env_ids, :3]
        base_quat = self.robot.data.root_quat_w[env_ids]
        for i in range(4):
            offset = quat_apply(base_quat, self.nominal_foot_pos_b[i].expand(n, -1))
            self.stance_footholds_w[env_ids, i, :] = base_pos + offset
            self.stance_footholds_w[env_ids, i, 2] = self.scene.env_origins[env_ids, 2]
            self.liftoff_pos_w[env_ids, i, :] = self.stance_footholds_w[env_ids, i, :]
            # Start liftoff z slightly above ground so first swing Bezier is geometrically consistent
            self.liftoff_pos_w[env_ids, i, 2] = (
                self.liftoff_pos_w[env_ids, i, 2] + self.cfg.swing_height
            )
