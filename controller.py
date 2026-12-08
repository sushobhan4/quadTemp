"""Closed-loop 50 Hz sensor-only controller implementing `exact_hardcoded/` (zero ML)."""

from __future__ import annotations

import math
import numpy as np

from exact_hardcoded.trajectories import (
    DEFAULT_TUNING,
    FREQ_MAX_HZ,
    FREQ_MIN_HZ,
    clamp,
    compute_eff_alpha,
    evaluate_exact_pose,
    evaluate_ideal_walk_pose,
    target_command_velocities,
)
from hardcoded.robot_spec import SERVO_JOINT_HIGH, SERVO_JOINT_LOW, STAND_CTRL_RAD, clamp_servo_rad

DEFAULT_ACTION_SCALE = np.tile(np.array([1.14, 0.95, 0.95], dtype=np.float64), 4)


class ExactIdealController:
    """Zero-ML analytical IK + IMU + EMA-inverted controller operating strictly from `obs`."""

    obs_dim: int = 32

    def __init__(
        self,
        action_scale: np.ndarray | None = None,
        *,
        ema_comp: bool = True,
        discrete_cmd: bool = True,
        tuning: dict[str, float] | None = None,
    ) -> None:
        if action_scale is None:
            self.action_scale = DEFAULT_ACTION_SCALE.copy()
        else:
            arr = np.asarray(action_scale, dtype=np.float64).reshape(-1)
            self.action_scale = np.tile(arr, 4) if len(arr) == 3 else arr[:12].copy()
        self.ema_comp = bool(ema_comp)
        self.discrete_cmd = bool(discrete_cmd)
        self.stand_ctrl = STAND_CTRL_RAD.copy()
        self.dt = 0.02
        self.tuning: dict[str, float] = dict(DEFAULT_TUNING)
        if tuning is not None:
            self.set_tuning(**tuning)

        self._prev_target_rad = self.stand_ctrl.copy()
        self._int_yaw_rate_err = 0.0
        self._prev_moving = False
        self._walk_elapsed_s = 0.0
        self._last_cmd_sig: tuple[float, float, float, float] | None = None

    def set_tuning(self, **kwargs: float) -> dict[str, float]:
        for k, v in kwargs.items():
            if k in self.tuning:
                self.tuning[k] = float(v)
        return dict(self.tuning)

    def reset_tuning(self) -> dict[str, float]:
        self.tuning = dict(DEFAULT_TUNING)
        return dict(self.tuning)

    def get_tuning(self) -> dict[str, float]:
        return dict(self.tuning)

    def _is_default_tuning(self) -> bool:
        return all(abs(self.tuning[k] - DEFAULT_TUNING[k]) <= 1e-9 for k in DEFAULT_TUNING)

    def reset(self) -> None:
        self._prev_target_rad = self.stand_ctrl.copy()
        self._int_yaw_rate_err = 0.0
        self._prev_moving = False
        self._walk_elapsed_s = 0.0
        self._last_cmd_sig = None

    def _compute_eff_alpha(self, eff_hz: float, moving: bool) -> float:
        return compute_eff_alpha(eff_hz, moving)

    def _apply_ema_precomp(self, q_des: np.ndarray, fa_old: np.ndarray, alpha: float) -> np.ndarray:
        """Invert QuadrupedEnv's 1st-order servo smoothing filter using onboard `fa_old = obs[10:22]`."""
        fa_des = (q_des - self.stand_ctrl) / self.action_scale
        if not self.ema_comp:
            return np.clip(fa_des, -1.0, 1.0)
        raw_act = (fa_des - (1.0 - alpha) * fa_old) / max(1e-4, alpha)
        return np.clip(raw_act, -1.0, 1.0)

    def activate(self, obs: np.ndarray) -> np.ndarray:
        """Compute normalized 12-DOF action `[-1, 1]` strictly from 32-dim `obs`."""
        ob = np.asarray(obs, dtype=np.float64).reshape(-1)
        cvx = clamp(float(ob[0]), -1.0, 1.0)
        cvy = clamp(float(ob[1]), -1.0, 1.0)
        cyaw = clamp(float(ob[2]), -1.0, 1.0)

        roll = clamp(float(ob[3]), -1.0, 1.0) * (0.5 * math.pi)
        pitch = clamp(float(ob[4]), -1.0, 1.0) * (0.5 * math.pi)
        gx = float(ob[5]) * 5.0
        gy = float(ob[6]) * 5.0
        gz = float(ob[7]) * 5.0

        sin_clk = float(ob[8])
        cos_clk = float(ob[9])
        fa_old = ob[10:22]
        yaw_err = float(ob[22]) * 0.15 if len(ob) > 22 else 0.0
        int_yaw_err = float(ob[23]) * 0.12 if len(ob) > 23 else 0.0
        cz = clamp(float(ob[30]), -1.0, 1.0) if len(ob) > 30 else 0.0
        norm_hz = clamp(float(ob[31]), -1.0, 1.0) if len(ob) > 31 else 0.0
        eff_hz = FREQ_MIN_HZ + 0.5 * (norm_hz + 1.0) * (FREQ_MAX_HZ - FREQ_MIN_HZ)

        lin_mag = math.hypot(cvx, cvy)
        if lin_mag > 1.0:
            cvx /= lin_mag
            cvy /= lin_mag
            lin_mag = 1.0
        throttle = min(1.0, max(lin_mag, abs(cyaw)))
        moving = throttle > 0.05

        cmd_sig = (round(cvx, 2), round(cvy, 2), round(cyaw, 2), round(cz, 2))
        if (not moving) or (cmd_sig != self._last_cmd_sig) or (np.max(np.abs(fa_old)) < 1e-4 and abs(sin_clk) < 1e-4 and abs(cos_clk - 1.0) < 1e-4):
            if cmd_sig != self._last_cmd_sig or (moving and not self._prev_moving):
                self._int_yaw_rate_err = 0.0
        if not moving or (np.max(np.abs(fa_old)) < 1e-4 and abs(sin_clk) < 1e-4 and abs(cos_clk - 1.0) < 1e-4):
            self._walk_elapsed_s = 0.0
        self._last_cmd_sig = cmd_sig
        self._prev_moving = moving

        imu_gain = clamp(float(self.tuning.get("imu_gain", 1.0)), 0.0, 2.0)
        roll_trim_rad = math.radians(clamp(float(self.tuning.get("roll_trim_deg", 0.0)), -12.0, 12.0))
        pitch_trim_rad = math.radians(clamp(float(self.tuning.get("pitch_trim_deg", 0.0)), -12.0, 12.0))

        # Closed-loop trunk attitude PD keeping abs(roll), abs(pitch) <= 0.025 rad without integral bias
        roll_comp = clamp((-0.45 * roll - 0.040 * gx) * imu_gain + roll_trim_rad, -0.22, 0.22)
        pitch_comp = clamp((-0.45 * pitch - 0.040 * gy) * imu_gain + pitch_trim_rad, -0.22, 0.22)

        alpha = self._compute_eff_alpha(eff_hz, moving)
        default_tune = self._is_default_tuning()
        active_tuning = None if default_tune else self.tuning

        if not moving:
            has_stand_tune = (
                abs(roll_trim_rad) > 1e-4
                or abs(pitch_trim_rad) > 1e-4
                or abs(self.tuning.get("com_bx_mm", 0.0)) > 1e-4
                or abs(self.tuning.get("com_by_mm", 0.0)) > 1e-4
                or abs(self.tuning.get("stance_width_scale", 1.0) - 1.0) > 1e-4
            )
            if abs(cz) <= 0.02 and not has_stand_tune:
                # Nominal stationary stand: exact zero action matches QuadrupedEnv keyframe
                self._prev_target_rad = self.stand_ctrl.copy()
                return np.zeros(12, dtype=np.float64)
            q_des = evaluate_exact_pose(
                cz,
                roll_comp=roll_trim_rad + 0.45 * (-0.45 * roll - 0.040 * gx) * imu_gain,
                pitch_comp=pitch_trim_rad + 0.45 * (-0.45 * pitch - 0.040 * gy) * imu_gain,
                prev_rad=self._prev_target_rad,
                tuning=active_tuning,
            )
            self._prev_target_rad = q_des.copy()
            return self._apply_ema_precomp(q_des, fa_old, alpha)

        # Normalize unit walk direction matching QuadrupedEnv (preserve continuous throttle when analog)
        if self.discrete_cmd:
            inv_t = 1.0 / max(1e-6, throttle)
            dvx = cvx * inv_t
            dvy = cvy * inv_t
            dlin = math.hypot(dvx, dvy)
            if dlin > 1.0:
                dvx /= dlin
                dvy /= dlin
                dlin = 1.0
            dyaw_raw = clamp(cyaw * inv_t, -1.0, 1.0)
        else:
            dvx = cvx
            dvy = cvy
            dlin = math.hypot(dvx, dvy)
            if dlin > 1.0:
                dvx /= dlin
                dvy /= dlin
                dlin = 1.0
            dyaw_raw = clamp(cyaw, -1.0, 1.0)

        phi0 = (math.atan2(sin_clk, cos_clk) / (2.0 * math.pi)) % 1.0
        eff_cz = clamp(cz, -0.60, 0.75)

        if abs(dyaw_raw) <= 0.05 and dlin > 0.05:
            # Closed-loop IMU heading lock during straight/diagonal walks (no GPS!)
            eff_vyaw_rps = clamp((-2.0 * yaw_err - 1.2 * int_yaw_err - 0.12 * gz) * imu_gain, -0.40, 0.40)
            raw_yaw_cmd = 0.0
        else:
            # Closed-loop gyro yaw-rate tracking during spin or 3-axis mix
            raw_yaw_cmd = dyaw_raw
            _, _, tgt_yaw_r = target_command_velocities(dvx, dvy, dyaw_raw, eff_hz)
            if abs(tgt_yaw_r) > 0.05:
                rate_err = tgt_yaw_r - gz
                turn_sign = 1.0 if tgt_yaw_r >= 0.0 else -1.0
                self._int_yaw_rate_err = clamp(self._int_yaw_rate_err + (rate_err * turn_sign) * self.dt, -0.35, 0.35)
                gain_blend = min(1.0, abs(tgt_yaw_r) / 0.15)
                yaw_gain = clamp(
                    1.0 + gain_blend * (0.35 * (rate_err * turn_sign) / max(0.2, abs(tgt_yaw_r)) + 0.50 * self._int_yaw_rate_err) * imu_gain,
                    0.60,
                    1.80,
                )
                eff_vyaw_rps = tgt_yaw_r * yaw_gain
            else:
                eff_vyaw_rps = tgt_yaw_r

        self._walk_elapsed_s += self.dt
        q_des = evaluate_ideal_walk_pose(
            phi0,
            dvx,
            dvy,
            eff_vyaw_rps,
            raw_yaw_cmd,
            eff_cz,
            eff_hz,
            roll_comp=roll_comp,
            pitch_comp=pitch_comp,
            prev_rad=self._prev_target_rad,
            tuning=active_tuning,
            walk_elapsed_s=self._walk_elapsed_s,
        )
        q_des = np.clip(q_des, SERVO_JOINT_LOW, SERVO_JOINT_HIGH)
        q_des = clamp_servo_rad(q_des, prev_rad=self._prev_target_rad)
        self._prev_target_rad = q_des.copy()
        return self._apply_ema_precomp(q_des, fa_old, alpha)
