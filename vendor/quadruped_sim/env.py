"""Gymnasium-compatible MuJoCo environment for the 12-DOF SG90 quadruped."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from quadruped_sim.stance import REST_DEADBAND, balance_offset
from quadruped_sim.model import DEFAULT_XML_PATH, LEG_NAMES, STAND_LEG_ANGLES, compile_and_save
from quadruped_sim.network import (
    FREQ_NORM_MAX_HZ,
    FREQ_NORM_MIN_HZ,
    GAIT_MAX_HZ,
    GAIT_MIN_HZ,
    compute_gait_cadence_and_dir,
    normalize_gait_hz,
    snap_discrete_cmd,
)
from quadruped_sim.servo_limits import clamp_servo_rad_np

OBS_LABELS = [
    "cmd_vx", "cmd_vy", "cmd_yaw",
    "roll", "pitch",
    "gyro_x", "gyro_y", "gyro_z",
    "sin_clk", "cos_clk",
    "prev_FL_c", "prev_FL_f", "prev_FL_t",
    "prev_FR_c", "prev_FR_f", "prev_FR_t",
    "prev_RL_c", "prev_RL_f", "prev_RL_t",
    "prev_RR_c", "prev_RR_f", "prev_RR_t",
    "yaw_err",
    "int_yaw_err",
    "vx_sin", "vx_cos",
    "vy_sin", "vy_cos",
    "yaw_sin", "yaw_cos",
    "cmd_z",
]

OBS_LABELS_32 = [
    *OBS_LABELS,
    "norm_gait_hz",
]

ACT_LABELS = [
    "FL_coxa", "FL_femur", "FL_tibia",
    "FR_coxa", "FR_femur", "FR_tibia",
    "RL_coxa", "RL_femur", "RL_tibia",
    "RR_coxa", "RR_femur", "RR_tibia",
]


def _quat_scalars_to_rpy(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert MuJoCo scalar-first quaternion scalars to (roll, pitch, yaw) radians."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if sinp > 1.0:
        sinp = 1.0
    elif sinp < -1.0:
        sinp = -1.0
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _quat_to_roll_pitch_yaw(q: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo scalar-first quaternion [w, x, y, z] to (roll, pitch, yaw) radians."""
    return _quat_scalars_to_rpy(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


TARGET_VX_MAX = 0.14
TARGET_VY_MAX = 0.12
TARGET_YAW_MAX = 0.95
SWING_PEAK_MIN_M = 0.015
SWING_PEAK_TARGET_M = 0.020
SWING_PEAK_MAX_M = 0.025
MAX_MOTION_STEP_REWARD = 5.0
MAX_LIFT_STEP_REWARD = 2.0
MAX_STEP_REWARD = MAX_MOTION_STEP_REWARD + MAX_LIFT_STEP_REWARD
MAX_TERMINAL_GAIT_BONUS = 100.0


_EMPTY_INFO: dict = {}
_INV_HALF_PI = 2.0 / math.pi
_INV_12 = 1.0 / 12.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def compute_max_possible_fitness(
    episode_seconds: float,
    dt: float = 0.02,
    reward_version: int = 4,
    task: str = "omni",
) -> dict[str, float | int]:
    """Compute exact analytical upper-bound fitness for one rollout of the given duration."""
    steps = max(1, int(round(float(episode_seconds) / float(dt))))
    dur_scale = (steps / 400.0) if steps >= 30 else 0.0
    if int(reward_version) >= 4:
        max_per_step = MAX_STEP_REWARD
        max_term = MAX_TERMINAL_GAIT_BONUS * dur_scale
    elif task == "rotate_cw":
        max_per_step = 9.334
        max_term = 100.0 * dur_scale
    else:
        max_per_step = 6.104
        max_term = 75.0 * dur_scale
    max_fit = steps * max_per_step + max_term
    return {
        "steps": int(steps),
        "episode_seconds": round(steps * float(dt), 3),
        "max_per_step": round(float(max_per_step), 4),
        "max_terminal_bonus": round(float(max_term), 4),
        "max_fitness": round(float(max_fit), 4),
    }


class QuadrupedEnv(gym.Env):
    """50 Hz MuJoCo environment with SG90 action smoothing, IMU obs, and gait clock."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    # Natural mechanical stroke (radians) around standing pose [coxa, femur, tibia]
    # Expanded femur/tibia stroke (+1.10 / -0.90 rad) allows compact tucked sitting & full tall extension
    ACTION_SCALE = np.tile(np.array([0.55, 0.75, 0.70], dtype=np.float64), 4)
    MIN_STEADY_STD = np.tile(np.array([0.22, 0.15, 0.13], dtype=np.float64), 4)
    STAND_CTRL = np.tile(STAND_LEG_ANGLES, 4)

    def __init__(
        self,
        xml_path: Path = DEFAULT_XML_PATH,
        episode_seconds: float | None = 6.0,
        gait_freq_hz: float = GAIT_MAX_HZ,
        min_gait_freq_hz: float | None = None,
        action_alpha: float = 0.40,
        full_stride_cmd: bool = True,
        randomize: bool = False,
        track_episode_metrics: bool = True,
        fast_eval: bool = False,
        foot_load_feedback: bool = True,
        unrestricted_gait: bool = False,
        imu_delay_max: int = 0,
        prior_track_weight: float = 0.0,
        prior_source: str = "spider_prior",
        score_clearance_cycles: bool = False,
        obs_dim: int = 31,
        discrete_cmd: bool = False,
        gait_freq_range: tuple[float, float] | None = None,
        gait_hz_override: float | None = None,
        action_scale: tuple[float, ...] | list[float] | np.ndarray | None = None,
        alpha_ref_hz: float | None = None,
        clearance_band: bool | None = None,
        tiptoe_shaping: bool | None = None,
        swing_peak_band_m: tuple[float, float, float] | None = None,
    ):
        super().__init__()
        if not Path(xml_path).exists():
            compile_and_save(Path(xml_path))

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.stand_key_id = self.model.key("stand").id
        self._stand_trunk_z = float(self.model.key_qpos[self.stand_key_id, 2])
        self._normal_trunk_z = max(0.045, self._stand_trunk_z - 0.0026)
        self._sit_trunk_z = 0.0230
        self._tall_trunk_z = 0.0858
        self._target_trunk_z = self._normal_trunk_z
        self._fall_trunk_z = max(0.024, self._stand_trunk_z - 0.038)
        self._init_pose_z = 0.0

        self.substeps = 10  # 10 * 0.002s = 0.02s (50 Hz)
        self.dt = float(self.model.opt.timestep) * self.substeps
        self.inv_dt = 1.0 / self.dt
        self.max_steps = (
            int(round(episode_seconds / self.dt))
            if (episode_seconds is not None and episode_seconds > 0)
            else None
        )
        self.gait_freq_hz = float(gait_freq_hz)
        self.obs_dim = int(obs_dim)
        if self.obs_dim not in (30, 31, 32):
            raise ValueError(f"Unsupported obs_dim={self.obs_dim}; expected 30, 31, or 32.")
        self.discrete_cmd = bool(discrete_cmd)
        if gait_freq_range is not None:
            flo, fhi = float(gait_freq_range[0]), float(gait_freq_range[1])
            self.gait_freq_range: tuple[float, float] | None = (min(flo, fhi), max(flo, fhi))
        elif self.obs_dim >= 32:
            self.gait_freq_range = (FREQ_NORM_MIN_HZ, max(FREQ_NORM_MAX_HZ, self.gait_freq_hz))
        else:
            self.gait_freq_range = None
        if self.gait_freq_range is not None:
            self._gait_min_norm_hz, self._gait_max_norm_hz = self.gait_freq_range
            self.min_gait_freq_hz = float(self._gait_min_norm_hz if min_gait_freq_hz is None else min_gait_freq_hz)
            self.gait_freq_hz = max(self.gait_freq_hz, self._gait_max_norm_hz)
        else:
            self._gait_min_norm_hz = FREQ_NORM_MIN_HZ
            self._gait_max_norm_hz = max(FREQ_NORM_MAX_HZ, self.gait_freq_hz)
            self.min_gait_freq_hz = float(
                GAIT_MIN_HZ * (self.gait_freq_hz / GAIT_MAX_HZ) if min_gait_freq_hz is None else min_gait_freq_hz
            )
        self.gait_hz_override = None if gait_hz_override is None else float(gait_hz_override)
        self._explicit_hz_mode = bool(
            self.obs_dim >= 32 or self.gait_hz_override is not None or self.gait_freq_range is not None
        )
        self._alpha_ref_hz = (
            float(alpha_ref_hz)
            if alpha_ref_hz is not None
            else (2.0 if self._explicit_hz_mode else None)
        )
        if self.gait_hz_override is not None:
            self._cmd_gait_hz: float | None = float(
                np.clip(self.gait_hz_override, self._gait_min_norm_hz, self._gait_max_norm_hz)
            )
        elif self._explicit_hz_mode:
            self._cmd_gait_hz = float(np.clip(2.0, self._gait_min_norm_hz, self._gait_max_norm_hz))
        else:
            self._cmd_gait_hz = None

        if action_scale is not None:
            arr_s = np.asarray(action_scale, dtype=np.float64).reshape(-1)
            if len(arr_s) == 3:
                arr_s = np.tile(arr_s, 4)
            elif len(arr_s) != 12:
                raise ValueError(f"Expected 3 or 12 action_scale values, got {len(arr_s)}")
            self.ACTION_SCALE = arr_s.copy()
        else:
            self.ACTION_SCALE = np.array(type(self).ACTION_SCALE, dtype=np.float64, copy=True)

        self.clearance_band = bool(self.obs_dim >= 32 if clearance_band is None else clearance_band)
        self.tiptoe_shaping = bool(self.obs_dim >= 32 if tiptoe_shaping is None else tiptoe_shaping)
        self.action_alpha = float(action_alpha)
        self.full_stride_cmd = bool(full_stride_cmd)
        self.gait_ramp_low: float = float(REST_DEADBAND)
        self._gait_phase: float = 0.0
        self._eff_gait_hz: float = 0.0
        self._eff_action_alpha: float = float(action_alpha)
        self.randomize = randomize
        self.track_episode_metrics = track_episode_metrics
        self.fast_eval = fast_eval
        self.foot_load_feedback = foot_load_feedback
        self.unrestricted_gait = bool(unrestricted_gait)
        self.score_clearance_cycles = bool(score_clearance_cycles or self.clearance_band)
        self._cycle_peaks = np.zeros(4)
        self._cycle_steps = 0
        self._roll_peaks = np.zeros(4)
        self._win_peaks = np.zeros(4)
        self._win_steps = 0
        self.imu_delay_max = max(0, int(imu_delay_max))
        self.prior_track_weight = max(0.0, float(prior_track_weight))
        self.prior_source = str(prior_source or "spider_prior")
        if self.prior_source not in ("spider_prior", "hardcoded_prior"):
            raise ValueError(f"Unsupported prior_source={self.prior_source!r}")
        is_hc = self.prior_source == "hardcoded_prior"
        self.physics_observer = None
        self._swing_peak_min_m = SWING_PEAK_MIN_M
        self._swing_peak_target_m = 0.025 if is_hc else SWING_PEAK_TARGET_M
        self._swing_peak_max_m = 0.036 if is_hc else SWING_PEAK_MAX_M
        self._cycle_min_m = SWING_PEAK_MIN_M
        self._cycle_target_m = SWING_PEAK_TARGET_M
        if swing_peak_band_m is not None:
            lo, target, hi = swing_peak_band_m
            if not (0 < lo <= target <= hi):
                raise ValueError("Expected positive, ordered swing peak limits")
            self._swing_peak_min_m, self._swing_peak_target_m, self._swing_peak_max_m = swing_peak_band_m
            self._cycle_min_m, self._cycle_target_m = lo, target
        self._track_joint_weights = np.tile(
            np.array([1.0, 0.85, 0.85] if is_hc else [1.0, 0.35, 0.35], dtype=np.float64),
            4,
        )
        self._yaw_kick_step = None
        self._yaw_kick_steps = 10
        self._yaw_kick_torque = 0.0
        self._rp_kick_step: int | None = None
        self._rp_kick_steps: int = 10
        self._rp_kick_torque = np.zeros(2, dtype=np.float64)
        self._imu_delay_steps: int = 0
        self._imu_ring = np.zeros((self.imu_delay_max + 1, 6), dtype=np.float64)
        self._imu_ring_pos: int = 0

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)

        self.cmd = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.prev_action = np.zeros(12, dtype=np.float64)
        self.filtered_action = np.zeros(12, dtype=np.float64)
        self._last_ctrl = self.STAND_CTRL.copy()
        self.step_count = 0

        # Cached MuJoCo integer IDs & sensor addresses to eliminate per-step string lookups
        self._floor_geom_id: int = int(self.model.geom("floor").id)
        self._trunk_body_id: int = int(self.model.body("trunk").id)
        self._foot_site_ids = np.array([int(self.model.site(f"{l}_foot_site").id) for l in LEG_NAMES], dtype=np.intp)
        self._touch_adrs = [int(self.model.sensor_adr[self.model.sensor(f"{l}_touch").id]) for l in LEG_NAMES]
        self._imu_quat_adr: int = int(self.model.sensor_adr[self.model.sensor("imu_quat").id])
        self._imu_gyro_adr: int = int(self.model.sensor_adr[self.model.sensor("imu_gyro").id])
        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        self._base_floor_friction = self.model.geom_friction[self._floor_geom_id].copy()
        self._base_trunk_mass = float(self.model.body_mass[self._trunk_body_id])
        self.total_mass = float(np.sum(self.model.body_mass))

        # Pre-allocated step scratch buffers & direct data views
        self._obs_buf = np.zeros(self.obs_dim, dtype=np.float32)
        self._raw_act_buf = np.empty(12, dtype=np.float64)
        self._target_ctrl_buf = np.empty(12, dtype=np.float64)
        self._act_delta_buf = np.empty(12, dtype=np.float64)
        self._prev_trunk_pos = np.empty(3, dtype=np.float64)
        self._sd = self.data.sensordata
        self._trunk_xpos_row = self.data.xpos[self._trunk_body_id]
        self._qpos_joints = self.data.qpos[7:]
        self._qvel_joints = self.data.qvel[6:]
        site_xpos = self.data.site_xpos
        fids = self._foot_site_ids
        self._foot_r0 = site_xpos[int(fids[0])]
        self._foot_r1 = site_xpos[int(fids[1])]
        self._foot_r2 = site_xpos[int(fids[2])]
        self._foot_r3 = site_xpos[int(fids[3])]
        self._pf0x = 0.0
        self._pf0y = 0.0
        self._pf0z = 0.0
        self._pf1x = 0.0
        self._pf1y = 0.0
        self._pf1z = 0.0
        self._pf2x = 0.0
        self._pf2y = 0.0
        self._pf2z = 0.0
        self._pf3x = 0.0
        self._pf3y = 0.0
        self._pf3z = 0.0
        self._ep_hz_sum = 0.0
        self._ep_hz_count = 0
        self._cmd_targets = self._command_targets()

        self._ep_qpos: list[np.ndarray] = []
        self._ep_ctrl: list[np.ndarray] = []
        self._ep_touch: list[list[bool]] = []
        self._ep_x: list[float] = []
        self._ep_y: list[float] = []
        self._ep_yaw: list[float] = []
        self._ep_local_vy: list[float] = []
        self._ep_foot_clear: list[np.ndarray] = []
        self._ep_max_abs_y: float = 0.0
        self._ep_max_abs_yaw: float = 0.0
        self._prev_yaw: float = 0.0
        self._unwrapped_yaw: float = 0.0
        self._ema_yaw_rate: float = 0.0
        self._ema_lin_vx: float = 0.0
        self._ema_lin_vy: float = 0.0
        self._ep_max_pos_drift: float = 0.0
        self._ep_pos_drift: list[float] = []
        self._ep_roll: list[float] = []
        self._ep_pitch: list[float] = []
        self._ep_perp_err: list[float] = []
        self._ep_lin_prog: list[float] = []
        self._ep_gait_prog: list[float] = []
        self._ep_z_err: list[float] = []
        self._ep_leg_drag: list[np.ndarray] = []
        self._ep_max_tilt: float = 0.0
        self._ep_max_perp_err: float = 0.0
        self._prev_foot_pos = np.zeros((4, 3), dtype=np.float64)
        self._ep_max_clearance = np.zeros(4, dtype=np.float64)
        self._balance_offset = 0.0
        self._servo_trim = np.zeros(12, dtype=np.float64)
        self._yaw_kick_step: int | None = None
        self._yaw_kick_steps: int = 10
        self._yaw_kick_torque: float = 0.0
        self._int_yaw_err: float = 0.0

        # Pre-allocated fixed NumPy episode buffers when max_steps is finite
        if track_episode_metrics and self.max_steps is not None:
            n_buf = self.max_steps
            self._arr_qpos = np.empty((n_buf, 12), dtype=np.float64)
            self._arr_ctrl = np.empty((n_buf, 12), dtype=np.float64)
            self._arr_touch = np.empty((n_buf, 4), dtype=np.float64)
            self._arr_clear = np.empty((n_buf, 4), dtype=np.float64)
            self._arr_yaw = np.empty(n_buf, dtype=np.float64)
            self._arr_pos_drift = np.empty(n_buf, dtype=np.float64)
            self._arr_roll = np.empty(n_buf, dtype=np.float64)
            self._arr_pitch = np.empty(n_buf, dtype=np.float64)
            self._arr_perp_err = np.empty(n_buf, dtype=np.float64)
            self._arr_lin_prog = np.empty(n_buf, dtype=np.float64)
            self._arr_gait_prog = np.empty(n_buf, dtype=np.float64)
            self._arr_z_err = np.empty(n_buf, dtype=np.float64)
            self._arr_leg_drag = np.empty((n_buf, 4), dtype=np.float64)
        else:
            self._arr_qpos = None
            self._arr_z_err = None
            self._arr_leg_drag = None

        # Boot-time stationary IMU baseline (no magnetometer; uses 6-axis accel+gyro)
        self._imu_sim_offset = np.zeros(3, dtype=np.float64)
        self._imu_sim_gyro_bias = np.zeros(3, dtype=np.float64)
        self.imu_roll_bias = 0.0
        self.imu_pitch_bias = 0.0
        self.imu_yaw_ref = 0.0
        self.imu_gyro_bias = np.zeros(3, dtype=np.float64)

        # Cache full clean stationary boot MjData & IMU calibration for bit-exact fast resets
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.stand_key_id)
        mujoco.mj_forward(self.model, self.data)
        self.calibrate_imu_baseline(samples=10, keep_yaw_ref=False)
        self._clean_boot_data = mujoco.MjData(self.model)
        mujoco.mj_copyData(self._clean_boot_data, self.model, self.data)
        self._clean_imu_roll_bias = self.imu_roll_bias
        self._clean_imu_pitch_bias = self.imu_pitch_bias
        self._clean_imu_yaw_ref = self.imu_yaw_ref
        self._clean_imu_gyro_bias = self.imu_gyro_bias.copy()

    def _desired_trunk_z(self, cz: float) -> float:
        cz_c = _clamp(cz, -1.0, 1.0)
        if cz_c >= 0.0:
            return self._normal_trunk_z + cz_c * (self._tall_trunk_z - self._normal_trunk_z)
        return self._normal_trunk_z + cz_c * (self._normal_trunk_z - self._sit_trunk_z)

    def set_command(
        self,
        vx: float,
        vy: float = 0.0,
        yaw: float = 0.0,
        z: float | None = None,
        gait_hz: float | None = None,
    ) -> None:
        prev_has_yaw = abs(float(self.cmd[2])) > 0.05
        prev_active = math.hypot(float(self.cmd[0]), float(self.cmd[1])) > 0.05 or prev_has_yaw
        if gait_hz is not None:
            self._cmd_gait_hz = _clamp(float(gait_hz), self._gait_min_norm_hz, self._gait_max_norm_hz)
        if self.discrete_cmd:
            cvx, cvy, cyaw = snap_discrete_cmd(float(vx), float(vy), float(yaw))
        else:
            cvx = float(vx)
            cvx = -1.0 if cvx < -1.0 else (1.0 if cvx > 1.0 else cvx)
            cvy = float(vy)
            cvy = -1.0 if cvy < -1.0 else (1.0 if cvy > 1.0 else cvy)
            cyaw = float(yaw)
            cyaw = -1.0 if cyaw < -1.0 else (1.0 if cyaw > 1.0 else cyaw)
            lin_mag = math.hypot(cvx, cvy)
            if lin_mag > 1.0:
                cvx /= lin_mag
                cvy /= lin_mag
        cz = 0.0 if z is None else float(z)
        cz = -1.0 if cz < -1.0 else (1.0 if cz > 1.0 else cz)
        self.cmd[:] = (cvx, cvy, cyaw, cz)
        self._cmd_targets = self._command_targets()
        new_has_yaw = abs(cyaw) > 0.05
        new_active = math.hypot(cvx, cvy) > 0.05 or new_has_yaw
        if self.step_count > 0 and ((prev_has_yaw and not new_has_yaw) or (prev_active and not new_active)):
            self.rezero_heading()
        if not new_active:
            self._gait_phase = 0.0
        if not ((math.hypot(cvx, cvy) > 0.05) and (not new_has_yaw)):
            self._int_yaw_err = 0.0

    def _command_targets(self) -> tuple[float, float, float, float, float, float]:
        cvx, cvy, cyaw = float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2])
        min_hz = self._gait_min_norm_hz if self._explicit_hz_mode else self.min_gait_freq_hz
        max_hz = self._gait_max_norm_hz if self._explicit_hz_mode else self.gait_freq_hz
        moving, eff_hz, eff_alpha, dvx, dvy, dyaw = compute_gait_cadence_and_dir(
            cvx,
            cvy,
            cyaw,
            max_hz=max_hz,
            min_hz=min_hz,
            base_alpha=self.action_alpha,
            full_stride=self.full_stride_cmd,
            ramp_low=self.gait_ramp_low,
            explicit_hz=self._cmd_gait_hz,
            discrete_cmd=self.discrete_cmd,
            alpha_ref_hz=self._alpha_ref_hz,
        )
        self._eff_gait_hz = eff_hz
        self._eff_action_alpha = eff_alpha
        if not moving:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        raw_lin = math.hypot(dvx, dvy)
        if raw_lin > 1e-6:
            dir_scale = min(1.0, raw_lin) / raw_lin
            ndx = dvx * dir_scale
            ndy = dvy * dir_scale
        else:
            ndx, ndy = 0.0, 0.0
        lin_mag = min(1.0, raw_lin)
        yaw_mag = min(1.0, abs(dyaw))
        co_scale = 1.0 / (1.0 + 0.25 * lin_mag * yaw_mag) if (lin_mag > 0.05 and yaw_mag > 0.05) else 1.0
        if self._explicit_hz_mode:
            vel_scale = (eff_hz / 2.0) if eff_hz <= 2.0 else (1.0 + 0.65 * min(1.0, (eff_hz - 2.0) / 1.5))
        else:
            vel_scale = (eff_hz / max(1e-6, self.gait_freq_hz)) if self.full_stride_cmd else 1.0
        return (
            dvx,
            dvy,
            dyaw,
            ndx * TARGET_VX_MAX * co_scale * vel_scale,
            ndy * TARGET_VY_MAX * co_scale * vel_scale,
            dyaw * TARGET_YAW_MAX * co_scale * vel_scale,
        )

    def _read_raw_imu(self) -> tuple[float, float, float, np.ndarray]:
        sd = self.data.sensordata
        qa = self._imu_quat_adr
        ga = self._imu_gyro_adr
        quat = sd[qa : qa + 4]
        gyro = sd[ga : ga + 3] + self._imu_sim_gyro_bias
        roll, pitch, yaw = _quat_to_roll_pitch_yaw(quat)
        return (
            roll + float(self._imu_sim_offset[0]),
            pitch + float(self._imu_sim_offset[1]),
            _wrap_angle(yaw + float(self._imu_sim_offset[2])),
            gyro,
        )

    def _read_calibrated_imu(self) -> tuple[float, float, float, np.ndarray]:
        roll_raw, pitch_raw, yaw_raw, gyro_raw = self._read_raw_imu()
        return (
            roll_raw - self.imu_roll_bias,
            pitch_raw - self.imu_pitch_bias,
            _wrap_angle(yaw_raw - self.imu_yaw_ref),
            gyro_raw - self.imu_gyro_bias,
        )

    def _read_calibrated_imu_scalars(self) -> tuple[float, float, float, float, float, float]:
        sd = self._sd
        qa = self._imu_quat_adr
        ga = self._imu_gyro_adr
        roll, pitch, yaw = _quat_scalars_to_rpy(
            float(sd[qa]), float(sd[qa + 1]), float(sd[qa + 2]), float(sd[qa + 3])
        )
        imu_off = self._imu_sim_offset
        sim_gb = self._imu_sim_gyro_bias
        cal_gb = self.imu_gyro_bias
        return (
            roll + float(imu_off[0]) - self.imu_roll_bias,
            pitch + float(imu_off[1]) - self.imu_pitch_bias,
            _wrap_angle(_wrap_angle(yaw + float(imu_off[2])) - self.imu_yaw_ref),
            float(sd[ga]) + float(sim_gb[0]) - float(cal_gb[0]),
            float(sd[ga + 1]) + float(sim_gb[1]) - float(cal_gb[1]),
            float(sd[ga + 2]) + float(sim_gb[2]) - float(cal_gb[2]),
        )

    def calibrate_imu_baseline(self, samples: int = 10, keep_yaw_ref: bool = False) -> None:
        """Sample stationary standing IMU values at boot and store them as zero baseline."""
        self.data.ctrl[:] = self.STAND_CTRL
        rolls, pitches, yaws, gyros = [], [], [], []
        for _ in range(max(1, samples)):
            mujoco.mj_step(self.model, self.data)
            r, p, y, g = self._read_raw_imu()
            rolls.append(r)
            pitches.append(p)
            yaws.append(y)
            gyros.append(g)
        self.imu_roll_bias = float(np.mean(rolls))
        self.imu_pitch_bias = float(np.mean(pitches))
        if not keep_yaw_ref:
            self.imu_yaw_ref = float(math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws))))
        self.imu_gyro_bias = np.mean(gyros, axis=0)

    def rezero_heading(self) -> None:
        """Lock current calibrated yaw as the new straight-line reference."""
        _, _, yaw_raw, _ = self._read_raw_imu()
        self.imu_yaw_ref = yaw_raw
        self._int_yaw_err = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None or self.randomize:
            super().reset(seed=seed)

        self.step_count = 0
        if options and "gait_hz" in options and options["gait_hz"] is not None:
            self._cmd_gait_hz = _clamp(float(options["gait_hz"]), self._gait_min_norm_hz, self._gait_max_norm_hz)
        elif self.gait_hz_override is not None:
            self._cmd_gait_hz = _clamp(float(self.gait_hz_override), self._gait_min_norm_hz, self._gait_max_norm_hz)
        elif self.gait_freq_range is not None and self.randomize:
            lo_hz, hi_hz = self.gait_freq_range
            self._cmd_gait_hz = float(self.np_random.uniform(lo_hz, hi_hz))
        elif self._explicit_hz_mode:
            self._cmd_gait_hz = _clamp(2.0, self._gait_min_norm_hz, self._gait_max_norm_hz)
        else:
            self._cmd_gait_hz = None

        if options and "cmd" in options:
            self.set_command(*options["cmd"])
        else:
            self.set_command(1.0, 0.0, 0.0, 0.0)

        self._imu_sim_offset.fill(0.0)
        self._imu_sim_gyro_bias.fill(0.0)
        self._balance_offset = 0.0
        self._servo_trim.fill(0.0)
        self._yaw_kick_step = None
        self._yaw_kick_steps = 10
        self._yaw_kick_torque = 0.0
        self._rp_kick_step = None
        self._rp_kick_steps = 10
        self._rp_kick_torque.fill(0.0)
        has_custom_imu = False
        if options:
            if "imu_offset" in options:
                self._imu_sim_offset[:] = np.asarray(options["imu_offset"], dtype=np.float64)
                has_custom_imu = True
            if "imu_gyro_bias" in options:
                self._imu_sim_gyro_bias[:] = np.asarray(options["imu_gyro_bias"], dtype=np.float64)
                has_custom_imu = True
            if "servo_trim" in options:
                self._servo_trim[:] = np.asarray(options["servo_trim"], dtype=np.float64)
            if "yaw_kick_step" in options:
                self._yaw_kick_step = int(options["yaw_kick_step"])
                self._yaw_kick_steps = int(options.get("yaw_kick_steps", 10))
                self._yaw_kick_torque = float(options.get("yaw_kick_torque", 0.025))
            if "rp_kick_step" in options:
                self._rp_kick_step = int(options["rp_kick_step"])
                self._rp_kick_steps = int(options.get("rp_kick_steps", 10))
                rp_t = options.get("rp_kick_torque", (0.0, 0.0))
                self._rp_kick_torque[:] = np.asarray(rp_t, dtype=np.float64)[:2]

        if (not self.randomize) and (not has_custom_imu):
            mujoco.mj_copyData(self.data, self.model, self._clean_boot_data)
            self.model.geom_friction[self._floor_geom_id] = self._base_floor_friction
            self.model.body_mass[self._trunk_body_id] = self._base_trunk_mass
            self.imu_roll_bias = self._clean_imu_roll_bias
            self.imu_pitch_bias = self._clean_imu_pitch_bias
            self.imu_yaw_ref = self._clean_imu_yaw_ref
            self.imu_gyro_bias[:] = self._clean_imu_gyro_bias
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.stand_key_id)
            self.data.xfrc_applied.fill(0.0)
            self.model.geom_friction[self._floor_geom_id] = self._base_floor_friction
            self.model.body_mass[self._trunk_body_id] = self._base_trunk_mass
            if self.randomize:
                rng = self.np_random
                self.model.geom_friction[self._floor_geom_id, 0] = float(
                    self._base_floor_friction[0] * rng.uniform(0.7, 1.3)
                )
                self.model.body_mass[self._trunk_body_id] = float(
                    self._base_trunk_mass * rng.uniform(0.85, 1.15)
                )
                self.data.qpos[7:] += rng.uniform(-0.04, 0.04, size=12)
                self._imu_sim_offset[:2] = rng.uniform(-0.035, 0.035, size=2)
                self._imu_sim_gyro_bias[:] = rng.uniform(-0.03, 0.03, size=3)
            mujoco.mj_forward(self.model, self.data)
            # Boot stationary baseline calibration while holding standing pose before first step
            self.calibrate_imu_baseline(samples=10, keep_yaw_ref=False)

        self._last_crouch_step = -46
        self._init_pose_z = _clamp(float(options.get("init_pose_z", 0.0)), -1.0, 1.0) if options else 0.0
        if abs(self._init_pose_z) > 0.02:
            pz = self._init_pose_z
            init_fa = np.zeros(12, dtype=np.float64)
            if pz < 0.0:
                s = -pz
                init_fa[1::3] = 0.933 * s
                init_fa[2::3] = -0.786 * s
            else:
                s = pz
                init_fa[1::3] = -0.653 * s
                init_fa[2::3] = 0.700 * s
            pose_ctrl = np.clip(self.STAND_CTRL + self.ACTION_SCALE * init_fa, self._ctrl_low, self._ctrl_high)
            clamp_servo_rad_np(pose_ctrl, self.STAND_CTRL, out=pose_ctrl)
            self.data.qpos[2] = self._desired_trunk_z(pz) + 0.002
            self.data.qpos[7:] = pose_ctrl
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = pose_ctrl
            mujoco.mj_forward(self.model, self.data)
            for _ in range(10 * self.substeps):
                mujoco.mj_step(self.model, self.data)
            self.prev_action[:] = init_fa
            self.filtered_action[:] = init_fa
            self._last_ctrl[:] = pose_ctrl
        else:
            self.prev_action.fill(0.0)
            self.filtered_action.fill(0.0)
            self._last_ctrl[:] = self.STAND_CTRL
        init_r = float(options.get("init_roll", 0.0)) if options else 0.0
        init_p = float(options.get("init_pitch", 0.0)) if options else 0.0
        init_y = float(options.get("init_yaw", 0.0)) if options else 0.0
        if abs(init_r) > 1e-6 or abs(init_p) > 1e-6 or abs(init_y) > 1e-6:
            # Remove prior init_yaw block duplication: apply composed RPY cleanly after settle
            self.data.qpos[3:7] = _rpy_to_quat(init_r, init_p, init_y)
            mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self._gait_phase = float(options["init_gait_phase"]) % (2.0 * math.pi) if (options and "init_gait_phase" in options) else 0.0
        self._int_yaw_err = 0.0
        if self._arr_qpos is None:
            self._ep_qpos.clear()
            self._ep_ctrl.clear()
            self._ep_touch.clear()
            self._ep_x.clear()
            self._ep_y.clear()
            self._ep_yaw.clear()
            self._ep_local_vy.clear()
            self._ep_foot_clear.clear()
            self._ep_pos_drift.clear()
            self._ep_roll.clear()
            self._ep_pitch.clear()
            self._ep_perp_err.clear()
            self._ep_lin_prog.clear()
            self._ep_gait_prog.clear()
            self._ep_z_err.clear()
            self._ep_leg_drag.clear()
        self._ep_max_abs_y = 0.0
        self._ep_max_abs_yaw = 0.0
        _, _, init_cal_yaw, _, _, _ = self._read_calibrated_imu_scalars()
        self._prev_yaw = init_cal_yaw
        self._unwrapped_yaw = init_cal_yaw
        self._ema_yaw_rate = 0.0
        self._ema_lin_vx = 0.0
        self._ema_lin_vy = 0.0
        self._ep_max_pos_drift = 0.0
        self._ep_max_tilt = 0.0
        self._ep_max_perp_err = 0.0
        f0, f1, f2, f3 = self._foot_r0, self._foot_r1, self._foot_r2, self._foot_r3
        self._pf0x, self._pf0y, self._pf0z = float(f0[0]), float(f0[1]), float(f0[2])
        self._pf1x, self._pf1y, self._pf1z = float(f1[0]), float(f1[1]), float(f1[2])
        self._pf2x, self._pf2y, self._pf2z = float(f2[0]), float(f2[1]), float(f2[2])
        self._pf3x, self._pf3y, self._pf3z = float(f3[0]), float(f3[1]), float(f3[2])
        self._ep_hz_sum = 0.0
        self._ep_hz_count = 0
        self._ep_max_clearance.fill(0.0)
        self._cycle_peaks.fill(0.0)
        self._cycle_steps = 0
        self._roll_peaks.fill(0.0)
        self._win_peaks.fill(0.0)
        self._win_steps = 0
        if options and "imu_delay" in options:
            self._imu_delay_steps = max(0, min(self.imu_delay_max, int(options["imu_delay"])))
        elif self.imu_delay_max > 0 and self.randomize:
            self._imu_delay_steps = int(self.np_random.integers(0, self.imu_delay_max + 1))
        else:
            self._imu_delay_steps = 0
        r0, p0, y0, gx0, gy0, gz0 = self._read_calibrated_imu_scalars()
        self._imu_ring[:] = (r0, p0, y0, gx0, gy0, gz0)
        self._imu_ring_pos = 0
        return self._fill_obs(r0, p0, y0, gx0, gy0, gz0), {}

    def _fill_obs(self, roll: float, pitch: float, yaw_err: float, gx: float, gy: float, gz: float) -> np.ndarray:
        vx, vy, vyaw, _, _, _ = self._cmd_targets
        if abs(vyaw) > 0.05:
            # Continuous rotation has no fixed yaw=0 target; zeroing avoids +/-pi wrap jumps.
            yaw_err = 0.0

        moving = 1.0 if (vx * vx + vy * vy + vyaw * vyaw) > 0.0025 else 0.0
        phase = self._gait_phase
        sin_clk = moving * math.sin(phase)
        cos_clk = moving * math.cos(phase)

        ob = self._obs_buf
        ob[0] = vx
        ob[1] = vy
        ob[2] = vyaw
        ob[3] = roll * _INV_HALF_PI
        ob[4] = pitch * _INV_HALF_PI
        ob[5] = _clamp(gx * 0.2, -2.0, 2.0)
        ob[6] = _clamp(gy * 0.2, -2.0, 2.0)
        ob[7] = _clamp(gz * 0.2, -2.0, 2.0)
        ob[8] = sin_clk
        ob[9] = cos_clk
        ob[10:22] = self.filtered_action
        ob[22] = _clamp(yaw_err / 0.15, -1.0, 1.0)
        ob[23] = _clamp(self._int_yaw_err / 0.12, -1.0, 1.0)
        ob[24] = vx * sin_clk
        ob[25] = vx * cos_clk
        ob[26] = vy * sin_clk
        ob[27] = vy * cos_clk
        ob[28] = vyaw * sin_clk
        ob[29] = vyaw * cos_clk
        if self.obs_dim > 30:
            ob[30] = float(self.cmd[3])
        if self.obs_dim > 31:
            ob[31] = (
                normalize_gait_hz(self._eff_gait_hz, self._gait_min_norm_hz, self._gait_max_norm_hz)
                if moving > 0.5
                else 0.0
            )
        return ob.copy()

    def _push_and_read_delayed_imu(self, roll: float, pitch: float, yaw_err: float, gx: float, gy: float, gz: float) -> tuple[float, float, float, float, float, float]:
        if self.imu_delay_max <= 0:
            return roll, pitch, yaw_err, gx, gy, gz
        cap = self.imu_delay_max + 1
        self._imu_ring_pos = (self._imu_ring_pos + 1) % cap
        self._imu_ring[self._imu_ring_pos] = (roll, pitch, yaw_err, gx, gy, gz)
        if self._imu_delay_steps <= 0:
            return roll, pitch, yaw_err, gx, gy, gz
        d_idx = (self._imu_ring_pos - self._imu_delay_steps) % cap
        row = self._imu_ring[d_idx]
        return float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])

    def _get_obs(self) -> np.ndarray:
        roll, pitch, yaw_err, gx, gy, gz = self._read_calibrated_imu_scalars()
        if self.imu_delay_max > 0 and self._imu_delay_steps > 0:
            cap = self.imu_delay_max + 1
            d_idx = (self._imu_ring_pos - self._imu_delay_steps) % cap
            row = self._imu_ring[d_idx]
            return self._fill_obs(float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]))
        return self._fill_obs(roll, pitch, yaw_err, gx, gy, gz)

    def sync_after_behavior(self) -> np.ndarray:
        """Align heading reference and policy memory after handing off from a behavior sequence."""
        self.rezero_heading()
        self.prev_action[:] = self.filtered_action
        return self._get_obs()

    def step(
        self,
        action: np.ndarray | None,
        *,
        behavior_rad: np.ndarray | None = None,
        allow_low_chassis: bool = False,
        fade_balance: bool = True,
    ):
        base_alpha = self.action_alpha
        alpha = self._eff_action_alpha if (behavior_rad is None and self._eff_gait_hz > 0.0) else base_alpha
        fa = self.filtered_action
        tc = self._target_ctrl_buf
        if self.prior_track_weight > 0.0 and behavior_rad is None:
            pre_obs = self._get_obs()
        else:
            pre_obs = None
        step_phase = self._gait_phase
        sin_clk_step = math.sin(step_phase)

        if behavior_rad is None:
            raw_action = self._raw_act_buf
            arr_act = np.asarray(action, dtype=np.float64)
            np.minimum(arr_act, 1.0, out=raw_action)
            np.maximum(raw_action, -1.0, out=raw_action)

            fa *= (1.0 - alpha)
            fa += alpha * raw_action

            np.multiply(self.ACTION_SCALE, fa, out=tc)
            tc += self.STAND_CTRL
            tc += self._servo_trim
            if self.foot_load_feedback and self._eff_gait_hz <= 0.0:
                self._balance_offset = balance_offset(self._balance_offset, self._sd[self._touch_adrs], self.dt)
            else:
                self._balance_offset *= 1.0 - base_alpha
        else:
            rad_arr = np.asarray(behavior_rad, dtype=np.float64)
            np.minimum(rad_arr, self._ctrl_high, out=tc)
            np.maximum(tc, self._ctrl_low, out=tc)
            fa[:] = np.clip((tc - self.STAND_CTRL) / self.ACTION_SCALE, -1.0, 1.0)
            tc += self._servo_trim
            if fade_balance or not self.foot_load_feedback:
                self._balance_offset *= 1.0 - base_alpha
            elif self._eff_gait_hz <= 0.0:
                self._balance_offset = balance_offset(self._balance_offset, self._sd[self._touch_adrs], self.dt)

        tc[1] += self._balance_offset
        tc[10] += self._balance_offset
        tc[4] -= self._balance_offset
        tc[7] -= self._balance_offset
        np.minimum(tc, self._ctrl_high, out=tc)
        np.maximum(tc, self._ctrl_low, out=tc)
        clamp_servo_rad_np(tc, self._last_ctrl, out=tc)
        self._last_ctrl[:] = tc
        self.data.ctrl[:] = tc

        yaw_kick = self._yaw_kick_step
        if yaw_kick is not None:
            if yaw_kick <= self.step_count < (yaw_kick + self._yaw_kick_steps):
                self.data.xfrc_applied[self._trunk_body_id, 5] = self._yaw_kick_torque
            else:
                self.data.xfrc_applied[self._trunk_body_id, 5] = 0.0
        rp_kick = self._rp_kick_step
        if rp_kick is not None:
            if rp_kick <= self.step_count < (rp_kick + self._rp_kick_steps):
                self.data.xfrc_applied[self._trunk_body_id, 3] = float(self._rp_kick_torque[0])
                self.data.xfrc_applied[self._trunk_body_id, 4] = float(self._rp_kick_torque[1])
            else:
                self.data.xfrc_applied[self._trunk_body_id, 3:5] = 0.0

        trunk_xpos = self._trunk_xpos_row
        px0, py0 = float(trunk_xpos[0]), float(trunk_xpos[1])
        model = self.model
        data = self.data
        mj_step = mujoco.mj_step
        observer = self.physics_observer
        for substep in range(self.substeps):
            mj_step(model, data)
            if observer is not None:
                observer(self, substep)
        if yaw_kick is not None:
            data.xfrc_applied[self._trunk_body_id, 5] = 0.0
        if rp_kick is not None:
            data.xfrc_applied[self._trunk_body_id, 3:5] = 0.0
        cx_pos = float(trunk_xpos[0])
        cy_pos = float(trunk_xpos[1])
        cz_pos = float(trunk_xpos[2])

        self.step_count += 1
        if self._eff_gait_hz > 0.0:
            self._gait_phase = (self._gait_phase + 2.0 * math.pi * self._eff_gait_hz * self.dt) % (2.0 * math.pi)
        else:
            self._gait_phase = 0.0

        hypot = math.hypot
        roll, pitch, yaw, gx, gy, gz = self._read_calibrated_imu_scalars()
        dyaw = _wrap_angle(yaw - self._prev_yaw)
        self._unwrapped_yaw += dyaw
        self._prev_yaw = yaw
        inv_dt = self.inv_dt
        world_yaw_rate = dyaw * inv_dt
        self._ema_yaw_rate = 0.08 * world_yaw_rate + 0.92 * self._ema_yaw_rate

        # Transform world displacement into trunk's local heading frame
        vx_w = (cx_pos - px0) * inv_dt
        vy_w = (cy_pos - py0) * inv_dt
        cy, sy = math.cos(yaw), math.sin(yaw)
        local_vx = cy * vx_w + sy * vy_w
        local_vy = -sy * vx_w + cy * vy_w
        self._ema_lin_vx = 0.08 * local_vx + 0.92 * self._ema_lin_vx
        self._ema_lin_vy = 0.08 * local_vy + 0.92 * self._ema_lin_vy

        cvx, cvy, cyaw, target_vx, target_vy, target_yaw = self._cmd_targets
        lin_mag = min(1.0, hypot(cvx, cvy))
        yaw_mag = min(1.0, abs(cyaw))
        target_lin_speed = hypot(target_vx, target_vy)

        abs_y = abs(cy_pos)
        abs_yaw = abs(yaw)
        pos_drift = hypot(cx_pos, cy_pos)
        lin_speed = hypot(local_vx, local_vy)
        if abs_y > self._ep_max_abs_y:
            self._ep_max_abs_y = abs_y
        if abs_yaw > self._ep_max_abs_yaw:
            self._ep_max_abs_yaw = abs_yaw
        if pos_drift > self._ep_max_pos_drift:
            self._ep_max_pos_drift = pos_drift

        has_lin_cmd = lin_mag > 0.05
        has_yaw_cmd = yaw_mag > 0.05
        is_active_cmd = has_lin_cmd or has_yaw_cmd
        cz = float(self.cmd[3])
        has_pose_cmd = (not is_active_cmd) and (abs(cz) > 0.02)
        eff_cz = _clamp(cz, -0.60, 0.75) if is_active_cmd else cz
        desired_z = self._desired_trunk_z(eff_cz)
        self._target_trunk_z = desired_z
        z_err = abs(cz_pos - desired_z)

        # Strong chassis-horizontal constraint across all movements and height poses
        tilt_sq = roll * roll + pitch * pitch
        abs_tilt = math.hypot(roll, pitch)
        tilt_rate_sq = gx * gx + gy * gy
        level_factor = math.exp(-35.0 * tilt_sq)
        if abs_tilt > self._ep_max_tilt:
            self._ep_max_tilt = abs_tilt
        tilt_exc = abs_tilt - 0.030
        height_pen_w = 12.0 if has_pose_cmd else (10.0 if (is_active_cmd and abs(cz) > 0.02) else 8.0)
        droop_exc = max(0.0, desired_z - cz_pos - 0.008) if is_active_cmd else 0.0
        stability_penalty = (
            16.0 * tilt_sq
            + (6.0 * tilt_exc if tilt_exc > 0.0 else 0.0)
            + 0.04 * tilt_rate_sq
            + height_pen_w * z_err
            + 90.0 * droop_exc
        )

        # Smoothness penalty normalized above 2.0 Hz so high-cadence strides aren't shrunk into baby steps
        ad = self._act_delta_buf
        np.subtract(fa, self.prev_action, out=ad)
        action_rate = float(np.dot(ad, ad)) * _INV_12
        hz_rate_scale = 1.0 / max(1.0, (float(self._eff_gait_hz) / 2.0) ** 2)
        smooth_penalty = 0.18 * action_rate * hz_rate_scale
        self.prev_action[:] = fa

        sd = self._sd
        ta = self._touch_adrs
        t0, t1, t2, t3 = float(sd[ta[0]]), float(sd[ta[1]]), float(sd[ta[2]]), float(sd[ta[3]])
        ic0, ic1, ic2, ic3 = t0 > 0.05, t1 > 0.05, t2 > 0.05, t3 > 0.05
        n_stance = int(ic0) + int(ic1) + int(ic2) + int(ic3)

        # Foot-dragging & swing clearance tracking via prebound site row views (zero alloc)
        f0, f1, f2, f3 = self._foot_r0, self._foot_r1, self._foot_r2, self._foot_r3
        f0x, f0y, f0z = float(f0[0]), float(f0[1]), float(f0[2])
        f1x, f1y, f1z = float(f1[0]), float(f1[1]), float(f1[2])
        f2x, f2y, f2z = float(f2[0]), float(f2[1]), float(f2[2])
        f3x, f3y, f3z = float(f3[0]), float(f3[1]), float(f3[2])
        fv0 = hypot(f0x - self._pf0x, f0y - self._pf0y) * inv_dt
        fv1 = hypot(f1x - self._pf1x, f1y - self._pf1y) * inv_dt
        fv2 = hypot(f2x - self._pf2x, f2y - self._pf2y) * inv_dt
        fv3 = hypot(f3x - self._pf3x, f3y - self._pf3y) * inv_dt
        vz_down0 = max(0.0, (self._pf0z - f0z) * inv_dt)
        vz_down1 = max(0.0, (self._pf1z - f1z) * inv_dt)
        vz_down2 = max(0.0, (self._pf2z - f2z) * inv_dt)
        vz_down3 = max(0.0, (self._pf3z - f3z) * inv_dt)
        self._pf0x, self._pf0y, self._pf0z = f0x, f0y, f0z
        self._pf1x, self._pf1y, self._pf1z = f1x, f1y, f1z
        self._pf2x, self._pf2y, self._pf2z = f2x, f2y, f2z
        self._pf3x, self._pf3y, self._pf3z = f3x, f3y, f3z

        fc0 = 0.0 if f0z <= 0.0075 else (f0z - 0.0075)
        fc1 = 0.0 if f1z <= 0.0075 else (f1z - 0.0075)
        fc2 = 0.0 if f2z <= 0.0075 else (f2z - 0.0075)
        fc3 = 0.0 if f3z <= 0.0075 else (f3z - 0.0075)

        if self.track_episode_metrics:
            emc = self._ep_max_clearance
            if not ic0 and fc0 > emc[0]:
                emc[0] = fc0
            if not ic1 and fc1 > emc[1]:
                emc[1] = fc1
            if not ic2 and fc2 > emc[2]:
                emc[2] = fc2
            if not ic3 and fc3 > emc[3]:
                emc[3] = fc3

        # Penalize sliding feet while touching OR skimming < 7 mm above the floor (heavy during movement)
        inv_007 = 1.0 / 0.007
        ng0 = 1.0 if ic0 else _clamp(1.0 - fc0 * inv_007, 0.0, 1.0)
        ng1 = 1.0 if ic1 else _clamp(1.0 - fc1 * inv_007, 0.0, 1.0)
        ng2 = 1.0 if ic2 else _clamp(1.0 - fc2 * inv_007, 0.0, 1.0)
        ng3 = 1.0 if ic3 else _clamp(1.0 - fc3 * inv_007, 0.0, 1.0)
        ld0 = max(0.0, fv0 - 0.018) * ng0
        ld1 = max(0.0, fv1 - 0.018) * ng1
        ld2 = max(0.0, fv2 - 0.018) * ng2
        ld3 = max(0.0, fv3 - 0.018) * ng3
        slip_sum = ld0 + ld1 + ld2 + ld3
        drag_penalty = (4.5 if has_pose_cmd else 18.0) * slip_sum
        if is_active_cmd and n_stance == 4 and (lin_speed > 0.025 or abs(world_yaw_rate) > 0.12):
            # Heavy shuffling/dragging penalty when moving while all 4 feet remain planted
            drag_penalty += 2.2 * min(1.0, max(lin_speed / 0.06, abs(world_yaw_rate) / 0.30))
        if (not self.unrestricted_gait) and is_active_cmd and abs(sin_clk_step) > 0.45 and n_stance == 3 and (lin_speed > 0.020 or abs(world_yaw_rate) > 0.10):
            drag_penalty += 0.35 * min(1.0, max(lin_speed / 0.06, abs(world_yaw_rate) / 0.30))

        perp_err = 0.0
        signed_lin_speed = 0.0
        gait_progress = 0.0

        if has_lin_cmd and not has_yaw_cmd:
            dx = target_vx / max(1e-6, target_lin_speed)
            dy = target_vy / max(1e-6, target_lin_speed)
            signed_lin_speed = dx * local_vx + dy * local_vy
            signed_ema_lin = dx * self._ema_lin_vx + dy * self._ema_lin_vy
            orth_vel = -dy * local_vx + dx * local_vy
            perp_err = abs(-dy * cx_pos + dx * cy_pos)
            if perp_err > self._ep_max_perp_err:
                self._ep_max_perp_err = perp_err
            self._int_yaw_err = _clamp(self._int_yaw_err + yaw * self.dt, -0.25, 0.25)

            path_factor = math.exp(-160.0 * (perp_err * perp_err) - 90.0 * (abs_yaw * abs_yaw))
            lin_active = min(1.0, max(0.0, signed_ema_lin) / max(0.008, min(0.030, 0.70 * target_lin_speed)))
            track_score = max(0.0, 1.0 - abs(signed_ema_lin - target_lin_speed) / max(0.024, 0.85 * target_lin_speed)) * lin_active
            prog_score = min(1.0, signed_lin_speed / max(0.015, target_lin_speed))
            overspeed_lin = max(0.0, signed_ema_lin - 1.22 * target_lin_speed)
            forward_gain = (
                2.0 * track_score * path_factor
                + (3.0 * prog_score * path_factor if prog_score >= 0.0 else 3.0 * prog_score)
            )
            line_penalty = (
                6.5 * perp_err + 6.0 * abs_yaw + 1.5 * abs(orth_vel)
                + 1.5 * abs(world_yaw_rate) + 2.5 * abs(self._int_yaw_err) + 10.0 * overspeed_lin
            )
            gait_progress = min(1.0, max(0.0, signed_ema_lin) / max(0.012, 0.55 * target_lin_speed)) * path_factor
            motion_progress_ratio = gait_progress
        elif has_yaw_cmd and not has_lin_cmd:
            self._int_yaw_err = 0.0
            turn_dir = 1.0 if target_yaw >= 0.0 else -1.0
            target_yaw_mag = abs(target_yaw)
            signed_yaw_speed = world_yaw_rate * turn_dir
            signed_ema_yaw = self._ema_yaw_rate * turn_dir

            inplace_factor = math.exp(-150.0 * (pos_drift * pos_drift))
            yaw_active = min(1.0, max(0.0, signed_ema_yaw) / max(0.04, min(0.12, 0.70 * target_yaw_mag)))
            track_score = max(0.0, 1.0 - abs(signed_ema_yaw - target_yaw_mag) / max(0.16, 0.85 * target_yaw_mag)) * yaw_active
            prog_score = min(1.0, signed_yaw_speed / max(0.10, target_yaw_mag))
            overspeed_yaw = max(0.0, signed_ema_yaw - 1.22 * target_yaw_mag)
            forward_gain = (
                2.0 * track_score * inplace_factor
                + (3.0 * prog_score * inplace_factor if prog_score >= 0.0 else 3.0 * prog_score)
            )
            line_penalty = 10.0 * pos_drift + 1.5 * lin_speed + 1.2 * overspeed_yaw
            gait_progress = min(1.0, max(0.0, signed_ema_yaw) / max(0.08, 0.45 * target_yaw_mag)) * inplace_factor
            motion_progress_ratio = gait_progress
        elif has_lin_cmd and has_yaw_cmd:
            self._int_yaw_err = 0.0
            total_cmd_mag = lin_mag + yaw_mag
            lin_w = lin_mag / total_cmd_mag
            yaw_w = yaw_mag / total_cmd_mag

            dx = target_vx / max(1e-6, target_lin_speed)
            dy = target_vy / max(1e-6, target_lin_speed)
            signed_lin_speed = dx * local_vx + dy * local_vy
            signed_ema_lin = dx * self._ema_lin_vx + dy * self._ema_lin_vy
            orth_vel = -dy * local_vx + dx * local_vy

            turn_dir = 1.0 if target_yaw >= 0.0 else -1.0
            target_yaw_mag = abs(target_yaw)
            signed_yaw_speed = world_yaw_rate * turn_dir
            signed_ema_yaw = self._ema_yaw_rate * turn_dir

            lin_track = max(0.0, 1.0 - abs(signed_ema_lin - target_lin_speed) / max(0.024, 0.85 * target_lin_speed)) * min(1.0, max(0.0, signed_ema_lin) / max(0.008, min(0.025, 0.70 * target_lin_speed)))
            yaw_track = max(0.0, 1.0 - abs(signed_ema_yaw - target_yaw_mag) / max(0.16, 0.85 * target_yaw_mag)) * min(1.0, max(0.0, signed_ema_yaw) / max(0.04, min(0.10, 0.70 * target_yaw_mag)))
            lin_prog = min(1.0, signed_lin_speed / max(0.015, target_lin_speed))
            yaw_prog = min(1.0, signed_yaw_speed / max(0.10, target_yaw_mag))
            overspeed_lin = max(0.0, signed_ema_lin - 1.22 * target_lin_speed)
            overspeed_yaw = max(0.0, signed_ema_yaw - 1.22 * target_yaw_mag)

            track_score = lin_w * lin_track + yaw_w * yaw_track
            prog_score = lin_w * lin_prog + yaw_w * yaw_prog
            forward_gain = 2.0 * track_score + 3.0 * prog_score
            line_penalty = 0.8 * abs(orth_vel) + 10.0 * overspeed_lin + 1.0 * overspeed_yaw

            lin_ready = min(1.0, max(0.0, signed_ema_lin) / max(0.012, 0.55 * target_lin_speed))
            yaw_ready = min(1.0, max(0.0, signed_ema_yaw) / max(0.08, 0.45 * target_yaw_mag))
            gait_progress = min(1.0, math.sqrt(max(0.0, lin_ready * yaw_ready)))
            motion_progress_ratio = gait_progress
        else:
            # Stationary (0, 0, 0, cmd_z): hold requested horizontal height, all 4 feet planted, zero jitter
            self._int_yaw_err = 0.0
            act_l2 = float(np.dot(fa, fa)) * _INV_12
            act_l1 = float(np.abs(fa).sum()) * _INV_12
            jvel_l1 = float(np.abs(self.data.qvel[6:]).sum()) * _INV_12
            idle_pos = math.exp(-2500.0 * (pos_drift * pos_drift))
            idle_vel = math.exp(-300.0 * (lin_speed * lin_speed) - 40.0 * (world_yaw_rate * world_yaw_rate))
            idle_yaw = math.exp(-60.0 * (abs_yaw * abs_yaw))
            idle_level = math.exp(-60.0 * tilt_sq)
            idle_stance = 1.0 if n_stance == 4 else (0.25 if n_stance == 3 else 0.0)
            z_coarse = max(0.0, 1.0 - z_err / 0.040)
            z_fine = math.exp(-((z_err / 0.006) ** 2))
            if has_pose_cmd:
                r0 = hypot(f0x - cx_pos, f0y - cy_pos)
                r1 = hypot(f1x - cx_pos, f1y - cy_pos)
                r2 = hypot(f2x - cx_pos, f2y - cy_pos)
                r3 = hypot(f3x - cx_pos, f3y - cy_pos)
                mean_r_foot = 0.25 * (r0 + r1 + r2 + r3)
                compact_penalty = 0.0
                compact_factor = 1.0
                if cz < -0.10:
                    target_sit_r = 0.142 + cz * (0.142 - 0.132)
                    spread_exc = max(0.0, mean_r_foot - target_sit_r) + 0.5 * max(0.0, max(r0, r1, r2, r3) - (target_sit_r + 0.008))
                    compact_penalty = 60.0 * spread_exc
                    compact_factor = math.exp(-((max(0.0, mean_r_foot - (target_sit_r + 0.006)) / 0.014) ** 2))
                pose_height_score = (0.55 * z_coarse + 0.45 * z_fine) * compact_factor
                pose_still = math.exp(-800.0 * (pos_drift * pos_drift)) * idle_yaw * idle_level * idle_stance
                forward_gain = MAX_STEP_REWARD * pose_still * pose_height_score
                line_penalty = (
                    10.0 * pos_drift
                    + 4.0 * abs_yaw
                    + 1.5 * abs(world_yaw_rate)
                    + 0.4 * jvel_l1
                    + compact_penalty
                )
            else:
                idle_act = math.exp(-8.0 * act_l2)
                still_score = idle_pos * idle_vel * idle_yaw * idle_act * idle_level * idle_stance * z_fine
                forward_gain = MAX_STEP_REWARD * still_score
                line_penalty = (
                    20.0 * pos_drift
                    + 12.0 * lin_speed
                    + 6.0 * abs_yaw
                    + 3.0 * abs(world_yaw_rate)
                    + 2.5 * act_l1
                    + 0.8 * jvel_l1
                )
            motion_progress_ratio = 0.0

        # Reward balanced 4-leg swing clearance + frequency-adaptive gait shape (capped at MAX_LIFT_STEP_REWARD)
        if is_active_cmd:
            self._ep_hz_sum += self._eff_gait_hz
            self._ep_hz_count += 1
            hz_frac = _clamp((self._eff_gait_hz - 0.6) / 2.9, 0.0, 1.0)
            stance_gate = 1.0 if n_stance >= 2 else (0.25 if n_stance == 1 else 0.0)
            if self.clearance_band:
                sw_tgt = self._swing_peak_target_m
                sw_max = self._swing_peak_max_m
                taper_start = max(sw_tgt + 0.001, sw_max - 0.003)

                def _band_l(fc: float, ic: bool) -> float:
                    if ic:
                        return 0.0
                    if fc <= sw_tgt:
                        return max(0.0, min(1.0, (fc - 0.003) / (sw_tgt - 0.003)))
                    return max(0.0, 1.0 - max(0.0, fc - taper_start) / 0.015)

                band_sum = _band_l(fc0, ic0) + _band_l(fc1, ic1) + _band_l(fc2, ic2) + _band_l(fc3, ic3)
                air_step = (
                    0.0 if ic0 else fc0,
                    0.0 if ic1 else fc1,
                    0.0 if ic2 else fc2,
                    0.0 if ic3 else fc3,
                )
                np.maximum(self._roll_peaks * 0.992, air_step, out=self._roll_peaks)
                min_roll_pk = float(np.min(self._roll_peaks))
                max_roll_pk = float(np.max(self._roll_peaks))
                min_lift_frac = _clamp(min_roll_pk / self._cycle_min_m, 0.0, 1.0)
                balance_gate = 0.25 + 0.75 * min_lift_frac
                all_legs_lift_bonus = 0.45 * min_lift_frac

                if self.tiptoe_shaping:
                    run_blend = _clamp((self._eff_gait_hz - 1.25) / 0.55, 0.0, 1.0)
                    pref_tiptoe = 1.0 if n_stance == 3 else (0.45 if n_stance == 2 else 0.0)
                    pref_run = 1.0 if n_stance == 2 else (0.45 if n_stance in (1, 3) else 0.0)
                    gait_match = (1.0 - run_blend) * pref_tiptoe + run_blend * pref_run
                elif self.unrestricted_gait:
                    gait_match = 1.0 if (1 <= n_stance <= 3) else 0.0
                elif sin_clk_step > 0.20:
                    gait_match = 0.25 * ((0 if ic0 else 1) + (1 if ic1 else 0) + (1 if ic2 else 0) + (0 if ic3 else 1))
                elif sin_clk_step < -0.20:
                    gait_match = 0.25 * ((1 if ic0 else 0) + (0 if ic1 else 1) + (0 if ic2 else 1) + (1 if ic3 else 0))
                else:
                    gait_match = 0.5

                lift_prog = max(0.32, motion_progress_ratio) if abs_tilt < 0.28 else motion_progress_ratio
                clearance_bonus = min(
                    MAX_LIFT_STEP_REWARD,
                    (
                        0.55 * band_sum * balance_gate * lift_prog
                        + 0.45 * gait_match * motion_progress_ratio
                        + all_legs_lift_bonus * lift_prog
                    )
                    * level_factor
                    * stance_gate,
                )
                ceil_m = self._swing_peak_max_m + 0.001
                over_pen = (
                    (max(0.0, fc0 - ceil_m) if not ic0 else 0.0)
                    + (max(0.0, fc1 - ceil_m) if not ic1 else 0.0)
                    + (max(0.0, fc2 - ceil_m) if not ic2 else 0.0)
                    + (max(0.0, fc3 - ceil_m) if not ic3 else 0.0)
                )
                spread_tol = 0.006 if self.prior_source == "hardcoded_prior" else 0.004
                spread_exc = max(0.0, (max_roll_pk - min_roll_pk) - spread_tol) if self.step_count > 45 else 0.0
                clearance_bonus -= 24.0 * over_pen + 14.0 * spread_exc
                if self.tiptoe_shaping:
                    soft_w = 1.6 * (1.0 - 0.6 * hz_frac)
                    land_pen = (
                        (max(0.0, vz_down0 - 0.08) if (ic0 or fc0 < 0.005) else 0.0)
                        + (max(0.0, vz_down1 - 0.08) if (ic1 or fc1 < 0.005) else 0.0)
                        + (max(0.0, vz_down2 - 0.08) if (ic2 or fc2 < 0.005) else 0.0)
                        + (max(0.0, vz_down3 - 0.08) if (ic3 or fc3 < 0.005) else 0.0)
                    )
                    clearance_bonus -= soft_w * land_pen
            else:
                sw_sum = (
                    (min(0.0185, max(0.0, fc0 - 0.003)) if not ic0 else 0.0)
                    + (min(0.0185, max(0.0, fc1 - 0.003)) if not ic1 else 0.0)
                    + (min(0.0185, max(0.0, fc2 - 0.003)) if not ic2 else 0.0)
                    + (min(0.0185, max(0.0, fc3 - 0.003)) if not ic3 else 0.0)
                )
                if self.unrestricted_gait:
                    gait_match = 1.0 if (1 <= n_stance <= 3) else 0.0
                elif sin_clk_step > 0.20:
                    gait_match = 0.25 * ((0 if ic0 else 1) + (1 if ic1 else 0) + (1 if ic2 else 0) + (0 if ic3 else 1))
                elif sin_clk_step < -0.20:
                    gait_match = 0.25 * ((1 if ic0 else 0) + (0 if ic1 else 1) + (0 if ic2 else 1) + (1 if ic3 else 0))
                else:
                    gait_match = 0.5
                clearance_bonus = min(
                    MAX_LIFT_STEP_REWARD,
                    (26.0 * min(0.074, sw_sum) + 0.40 * gait_match)
                    * motion_progress_ratio
                    * level_factor
                    * stance_gate,
                )
                if self.step_count > 35:
                    air_win = (0.0 if ic0 else fc0, 0.0 if ic1 else fc1,
                               0.0 if ic2 else fc2, 0.0 if ic3 else fc3)
                    np.maximum(self._win_peaks, air_win, out=self._win_peaks)
                    self._win_steps += 1
                    if self._win_steps >= 85:
                        w_goal = self._cycle_target_m + 0.0005
                        w_def = np.maximum(0.0, w_goal - self._win_peaks) / w_goal
                        clearance_bonus -= float(75.0 * np.max(w_def) + 35.0 * np.sum(w_def))
                        self._win_peaks.fill(0.0)
                        self._win_steps = 0
        else:
            clearance_bonus = 0.0
            self._roll_peaks.fill(0.0)
            self._win_peaks.fill(0.0)
            self._win_steps = 0

        if self.score_clearance_cycles:
            if not is_active_cmd:
                self._cycle_steps = 0
                self._cycle_peaks.fill(0.0)
            elif self._gait_phase < step_phase:
                if self.clearance_band:
                    if self.step_count > 20 and self._cycle_steps > 0:
                        low_def = np.maximum(0.0, self._swing_peak_min_m - self._cycle_peaks) / self._swing_peak_min_m
                        opt_def = np.maximum(0.0, 0.0185 - self._cycle_peaks) / 0.0185
                        hi_exc = np.maximum(0.0, self._cycle_peaks - self._swing_peak_max_m) / 0.015
                        clearance_bonus -= float(
                            12.0 * np.max(low_def)
                            + 5.0 * np.sum(low_def)
                            + 3.0 * np.sum(opt_def)
                            + 5.0 * np.sum(hi_exc)
                        )
                    self._cycle_peaks.fill(0.0)
                    self._cycle_steps = 1
                else:
                    # Only charge completed cycles. A contact sample counts as zero lift.
                    deficit = max(0.0, 1.0 - self._cycle_peaks.min() / self._cycle_target_m)
                    clearance_bonus -= self._cycle_steps * deficit
                    self._cycle_peaks.fill(0.0)
                    self._cycle_steps = 1
            elif self._cycle_steps:
                self._cycle_steps += 1
            if self._cycle_steps:
                airborne = (0.0 if ic0 else fc0, 0.0 if ic1 else fc1,
                            0.0 if ic2 else fc2, 0.0 if ic3 else fc3)
                np.maximum(self._cycle_peaks, airborne, out=self._cycle_peaks)

        if self.track_episode_metrics:
            if self._arr_qpos is not None:
                idx = self.step_count - 1
                self._arr_qpos[idx] = self._qpos_joints
                self._arr_ctrl[idx] = fa
                self._arr_touch[idx, 0] = 1.0 if ic0 else 0.0
                self._arr_touch[idx, 1] = 1.0 if ic1 else 0.0
                self._arr_touch[idx, 2] = 1.0 if ic2 else 0.0
                self._arr_touch[idx, 3] = 1.0 if ic3 else 0.0
                self._arr_clear[idx, 0] = fc0
                self._arr_clear[idx, 1] = fc1
                self._arr_clear[idx, 2] = fc2
                self._arr_clear[idx, 3] = fc3
                self._arr_yaw[idx] = yaw
                self._arr_pos_drift[idx] = pos_drift
                self._arr_roll[idx] = roll
                self._arr_pitch[idx] = pitch
                self._arr_perp_err[idx] = perp_err
                self._arr_lin_prog[idx] = signed_lin_speed
                self._arr_gait_prog[idx] = gait_progress
                self._arr_z_err[idx] = z_err
                self._arr_leg_drag[idx, 0] = ld0
                self._arr_leg_drag[idx, 1] = ld1
                self._arr_leg_drag[idx, 2] = ld2
                self._arr_leg_drag[idx, 3] = ld3
            else:
                self._ep_qpos.append(self.data.qpos[7:].copy())
                self._ep_ctrl.append(fa.copy())
                self._ep_touch.append([ic0, ic1, ic2, ic3])
                self._ep_x.append(cx_pos)
                self._ep_y.append(cy_pos)
                self._ep_yaw.append(yaw)
                self._ep_local_vy.append(local_vy)
                self._ep_foot_clear.append(np.array([fc0, fc1, fc2, fc3], dtype=np.float64))
                self._ep_pos_drift.append(pos_drift)
                self._ep_roll.append(roll)
                self._ep_pitch.append(pitch)
                self._ep_perp_err.append(perp_err)
                self._ep_lin_prog.append(signed_lin_speed)
                self._ep_gait_prog.append(gait_progress)
                self._ep_z_err.append(z_err)
                self._ep_leg_drag.append(np.array([ld0, ld1, ld2, ld3], dtype=np.float64))

        track_bonus = 0.0
        if pre_obs is not None and (is_active_cmd or self.prior_source == "hardcoded_prior"):
            from quadruped_sim.spider_priors import compute_hardcoded_prior_action_np, compute_spider_prior_action_np

            prior_fn = compute_hardcoded_prior_action_np if self.prior_source == "hardcoded_prior" else compute_spider_prior_action_np
            prior_act = prior_fn(pre_obs, stand_ctrl=self.STAND_CTRL, action_scale=self.ACTION_SCALE)
            diff_a = self._raw_act_buf - prior_act
            track_err = float(np.sum(self._track_joint_weights * (diff_a * diff_a)) / np.sum(self._track_joint_weights))
            track_w = self.prior_track_weight if is_active_cmd else (0.5 * self.prior_track_weight)
            track_bonus = track_w * math.exp(-4.0 * track_err) * level_factor

        reward = (
            forward_gain + clearance_bonus + track_bonus
            - line_penalty - stability_penalty - smooth_penalty - drag_penalty
        )

        # Conditional early termination (low sit poses & crouch-to-walk recovery need lower floor threshold)
        if cz < -0.10 or (behavior_rad is not None and allow_low_chassis):
            self._last_crouch_step = self.step_count
        if self.step_count - self._last_crouch_step <= 45 or (self._init_pose_z < -0.10 and self.step_count <= 45):
            step_fall_z = 0.0155
        else:
            step_fall_z = self._fall_trunk_z
        fallen = (abs(roll) > 0.90) or (abs(pitch) > 0.90) or (cz_pos < step_fall_z)
        if fallen:
            remaining_frac = (
                max(0.0, (self.max_steps - self.step_count) / self.max_steps)
                if self.max_steps
                else 1.0
            )
            reward -= 15.0 + 1000.0 * remaining_frac

        terminated = bool(fallen)
        truncated = bool(self.max_steps is not None and self.step_count >= self.max_steps)

        n_ep = self.step_count if (self._arr_qpos is not None) else len(self._ep_ctrl)
        if self.track_episode_metrics and (terminated or truncated) and n_ep >= 30:
            dur_scale = n_ep / 400.0
            warmup = min(15, n_ep // 3)
            ss_w = min(50, n_ep // 3)
            dur_sec = n_ep * self.dt

            if self._arr_qpos is not None:
                ctrl_all = self._arr_ctrl[:n_ep]
                qpos_all = self._arr_qpos[:n_ep]
                touch_all = self._arr_touch[:n_ep]
                clear_all = self._arr_clear[:n_ep]
                roll_all = self._arr_roll[:n_ep]
                pitch_all = self._arr_pitch[:n_ep]
                yaw_all = self._arr_yaw[:n_ep]
                drift_all = self._arr_pos_drift[:n_ep]
                perp_all = self._arr_perp_err[:n_ep]
                lin_prog_all = self._arr_lin_prog[:n_ep]
                gait_prog_all = self._arr_gait_prog[:n_ep]
                z_err_all = self._arr_z_err[:n_ep]
                leg_drag_all = self._arr_leg_drag[:n_ep]
            else:
                ctrl_all = np.asarray(self._ep_ctrl, dtype=np.float64)
                qpos_all = np.asarray(self._ep_qpos, dtype=np.float64)
                touch_all = np.asarray(self._ep_touch, dtype=np.float64)
                clear_all = np.asarray(self._ep_foot_clear, dtype=np.float64)
                roll_all = np.asarray(self._ep_roll, dtype=np.float64)
                pitch_all = np.asarray(self._ep_pitch, dtype=np.float64)
                yaw_all = np.asarray(self._ep_yaw, dtype=np.float64)
                drift_all = np.asarray(self._ep_pos_drift, dtype=np.float64)
                perp_all = np.asarray(self._ep_perp_err, dtype=np.float64)
                lin_prog_all = np.asarray(self._ep_lin_prog, dtype=np.float64)
                gait_prog_all = np.asarray(self._ep_gait_prog, dtype=np.float64)
                z_err_all = np.asarray(self._ep_z_err, dtype=np.float64)
                leg_drag_all = np.asarray(self._ep_leg_drag, dtype=np.float64)

            roll_ss = roll_all[ss_w:]
            pitch_ss = pitch_all[ss_w:]
            rms_tilt = 0.0
            if len(roll_ss) >= 10:
                tilt_ss = np.hypot(roll_ss, pitch_ss)
                rms_tilt = float(np.sqrt(np.mean(tilt_ss ** 2)))
                max_tilt_ss = float(np.max(tilt_ss))
                mean_roll_abs = abs(float(np.mean(roll_ss)))
                mean_pitch_abs = abs(float(np.mean(pitch_ss)))
                reward -= dur_scale * 900.0 * max(0.0, rms_tilt - 0.050)
                reward -= dur_scale * 450.0 * max(0.0, max_tilt_ss - 0.100)
                reward -= dur_scale * 1100.0 * (max(0.0, mean_roll_abs - 0.020) + max(0.0, mean_pitch_abs - 0.020))

            if not is_active_cmd:
                idle_ss_w = min(25, n_ep // 3)
                c_ss = ctrl_all[idle_ss_w:]
                t_ss = touch_all[idle_ss_w:]
                drift_ss = drift_all[idle_ss_w:]
                yaw_ss = yaw_all[idle_ss_w:]
                z_ss = z_err_all[ss_w:]
                max_joint_std = float(np.max(np.std(ctrl_all[ss_w:], axis=0))) if n_ep > ss_w else 0.0
                mean_abs_act = float(np.mean(np.abs(c_ss)))
                rms_act = float(np.sqrt(np.mean(c_ss ** 2)))
                min_duty = float(np.min(np.mean(t_ss, axis=0))) if len(t_ss) > 0 else 0.0
                rms_drift = float(np.sqrt(np.mean(drift_ss ** 2))) if len(drift_ss) > 0 else 0.0
                rms_yaw = float(np.sqrt(np.mean(yaw_ss ** 2))) if len(yaw_ss) > 0 else 0.0
                mean_z_err_ss = float(np.mean(z_ss)) if len(z_ss) > 0 else float(np.mean(z_err_all))

                if has_pose_cmd:
                    reward -= dur_scale * 2200.0 * max(0.0, mean_z_err_ss - 0.003)
                    reward -= dur_scale * 1200.0 * max(0.0, max_joint_std - 0.020)
                    reward -= dur_scale * 2200.0 * max(0.0, rms_drift - 0.006)
                    reward -= dur_scale * 1200.0 * max(0.0, rms_yaw - 0.025)
                    reward -= dur_scale * 1000.0 * max(0.0, rms_tilt - 0.040)
                    reward -= dur_scale * 350.0 * max(0.0, 0.90 - min_duty)

                    pose_term = (
                        math.exp(-((mean_z_err_ss / 0.006) ** 2) - 1800.0 * (rms_drift ** 2) - 80.0 * (rms_tilt ** 2))
                        * max(0.0, min(1.0, min_duty))
                    )
                    reward += dur_scale * MAX_TERMINAL_GAIT_BONUS * min(1.0, pose_term)
                else:
                    reward -= dur_scale * 1200.0 * max(0.0, mean_abs_act - 0.015)
                    reward -= dur_scale * 1500.0 * max(0.0, max_joint_std - 0.010)
                    reward -= dur_scale * 3000.0 * max(0.0, rms_drift - 0.003)
                    reward -= dur_scale * 1500.0 * max(0.0, rms_yaw - 0.015)
                    reward -= dur_scale * 1000.0 * max(0.0, rms_tilt - 0.035)
                    reward -= dur_scale * 350.0 * max(0.0, 0.96 - min_duty)

                    idle_term = (
                        math.exp(-150.0 * (rms_act ** 2) - 2500.0 * (rms_drift ** 2) - 80.0 * (rms_tilt ** 2))
                        * max(0.0, min(1.0, min_duty))
                    )
                    reward += dur_scale * MAX_TERMINAL_GAIT_BONUS * min(1.0, idle_term)
            else:
                spd_frac = max(0.22, min(1.0, max(lin_mag, yaw_mag)))
                eff_min_std = self.MIN_STEADY_STD * spd_frac
                c_arr = ctrl_all[warmup:]
                c_std = np.std(c_arr, axis=0)
                c_mean = np.mean(c_arr, axis=0)

                dead_deficit = np.maximum(0.0, (eff_min_std - c_std) / eff_min_std)
                bias_deficit = np.maximum(0.0, (np.abs(c_mean) - 0.45) / 0.55)
                reward -= dur_scale * 140.0 * float(np.sum(dead_deficit + 0.5 * bias_deficit))

                if has_lin_cmd and not has_yaw_cmd:
                    perp_ss = perp_all[ss_w:]
                    yaw_ss = yaw_all[ss_w:]
                    if len(perp_ss) >= 10:
                        rms_perp = float(np.sqrt(np.mean(perp_ss ** 2)))
                        max_perp_ss = float(np.max(perp_ss))
                        rms_yaw = float(np.sqrt(np.mean(yaw_ss ** 2)))
                        mean_yaw_abs = abs(float(np.mean(yaw_ss)))
                        reward -= dur_scale * 2400.0 * max(0.0, rms_perp - 0.010)
                        reward -= dur_scale * 700.0 * max(0.0, max_perp_ss - 0.020)
                        reward -= dur_scale * 2400.0 * max(0.0, mean_yaw_abs - 0.010)
                        reward -= dur_scale * 1800.0 * max(0.0, rms_yaw - 0.025)
                    reward -= dur_scale * 400.0 * max(0.0, self._ep_max_perp_err - 0.026)
                    reward -= dur_scale * 500.0 * max(0.0, self._ep_max_abs_yaw - 0.045)
                    dx = target_vx / max(1e-6, target_lin_speed)
                    dy = target_vy / max(1e-6, target_lin_speed)
                    dist_along = dx * cx_pos + dy * cy_pos
                    min_dist = 0.30 * target_lin_speed * dur_sec
                    if dist_along < min_dist:
                        reward -= dur_scale * 350.0 * (min_dist - max(0.0, dist_along)) / max(1e-6, min_dist)
                elif has_yaw_cmd and not has_lin_cmd:
                    drift_ss = drift_all[ss_w:]
                    if len(drift_ss) >= 10:
                        rms_drift = float(np.sqrt(np.mean(drift_ss ** 2)))
                        max_drift_ss = float(np.max(drift_ss))
                        final_drift = float(drift_ss[-1])
                        reward -= dur_scale * 2200.0 * max(0.0, rms_drift - 0.012)
                        reward -= dur_scale * 800.0 * max(0.0, max_drift_ss - 0.022)
                        reward -= dur_scale * 1200.0 * max(0.0, final_drift - 0.018)
                    reward -= dur_scale * 400.0 * max(0.0, self._ep_max_pos_drift - 0.030)
                    turn_dir = 1.0 if target_yaw >= 0.0 else -1.0
                    turned_rad = self._unwrapped_yaw * turn_dir
                    min_rot = 0.25 * abs(target_yaw) * dur_sec
                    if turned_rad < min_rot:
                        reward -= dur_scale * 350.0 * (min_rot - max(0.0, turned_rad)) / max(1e-6, min_rot)
                elif has_lin_cmd and has_yaw_cmd:
                    arc_dist = float(np.sum(lin_prog_all)) * self.dt
                    min_arc = 0.25 * target_lin_speed * dur_sec
                    if arc_dist < min_arc:
                        reward -= dur_scale * 220.0 * (min_arc - max(0.0, arc_dist)) / max(1e-6, min_arc)
                    turn_dir = 1.0 if target_yaw >= 0.0 else -1.0
                    turned_rad = self._unwrapped_yaw * turn_dir
                    min_rot = 0.25 * abs(target_yaw) * dur_sec
                    if turned_rad < min_rot:
                        reward -= dur_scale * 220.0 * (min_rot - max(0.0, turned_rad)) / max(1e-6, min_rot)

                duty = np.mean(touch_all, axis=0)
                if self.tiptoe_shaping:
                    mean_ep_hz = (
                        (self._ep_hz_sum / self._ep_hz_count)
                        if self._ep_hz_count > 0
                        else float(self._eff_gait_hz or self.gait_freq_hz)
                    )
                    hz_frac = _clamp((mean_ep_hz - 0.6) / 2.9, 0.0, 1.0)
                    duty_target = 0.76 - 0.24 * hz_frac
                    duty_lo = max(0.28, duty_target - 0.14)
                    duty_hi = min(0.90, duty_target + 0.14)
                    duty_pen = np.sum(np.maximum(0.0, duty_lo - duty) + np.maximum(0.0, duty - duty_hi))
                    reward -= dur_scale * 110.0 * float(duty_pen)
                else:
                    duty_hi = 0.86 if self.unrestricted_gait else 0.78
                    duty_lo = 0.20 if self.unrestricted_gait else 0.22
                    duty_pen = np.sum(np.maximum(0.0, duty_lo - duty) + np.maximum(0.0, duty - duty_hi))
                    reward -= dur_scale * 110.0 * float(duty_pen)

                fc_ss = clear_all[ss_w:]
                t_ss = touch_all[ss_w:]
                ld_ss = leg_drag_all[ss_w:]
                z_ss = z_err_all[ss_w:]
                if len(z_ss) > 0:
                    mean_z_err_walk = float(np.mean(z_ss))
                    if mean_z_err_walk > 0.007:
                        reward -= dur_scale * (1400.0 if self.clearance_band else 1600.0) * (mean_z_err_walk - 0.007)
                mean_swing_deficit = 0.0
                peak_swing_deficit = 0.0
                abs_peak_deficit = 0.0
                worst_peak_deficit = 0.0
                overshoot_exc = 0.0
                swing_mean_target = max(0.0050, 0.009 * spd_frac)
                swing_p90_target = max(0.0155, 0.018 * spd_frac) if self.clearance_band else max(0.0175, 0.020 * spd_frac)
                swing_peak_goal = self._swing_peak_min_m if self.clearance_band else (self._swing_peak_target_m + 0.001)
                swing_w = 130.0 if self.clearance_band else 220.0
                min_sw_ratio = 1.0
                min_p90_ratio = 1.0
                min_peak_m = self._swing_peak_max_m
                max_peak_m = 0.0
                sw_means = []
                n_ss = len(fc_ss)
                use_halves = n_ss >= 80
                h_mid = n_ss // 2
                for i in range(4):
                    sw_mask = t_ss[:, i] < 0.5
                    if np.any(sw_mask):
                        vals = fc_ss[sw_mask, i]
                        mean_sw = float(np.mean(vals))
                        p90_sw = float(np.percentile(vals, 90))
                        if use_halves:
                            m1 = t_ss[:h_mid, i] < 0.5
                            m2 = t_ss[h_mid:, i] < 0.5
                            pk1 = float(np.max(fc_ss[:h_mid, i][m1])) if np.any(m1) else 0.0
                            pk2 = float(np.max(fc_ss[h_mid:, i][m2])) if np.any(m2) else 0.0
                            peak_sw = min(pk1, pk2)
                        else:
                            peak_sw = float(np.max(vals))
                        p95_sw = float(np.percentile(vals, 95))
                    else:
                        mean_sw = 0.0
                        p90_sw = 0.0
                        peak_sw = 0.0
                        p95_sw = 0.0
                    sw_means.append(mean_sw)
                    min_sw_ratio = min(min_sw_ratio, mean_sw / swing_mean_target)
                    min_p90_ratio = min(min_p90_ratio, p90_sw / swing_p90_target)
                    min_peak_m = min(min_peak_m, peak_sw)
                    if peak_sw > max_peak_m:
                        max_peak_m = peak_sw
                    mean_swing_deficit += max(0.0, swing_mean_target - mean_sw) / swing_mean_target
                    peak_swing_deficit += max(0.0, swing_p90_target - p90_sw) / swing_p90_target
                    pk_def = max(0.0, swing_peak_goal - peak_sw) / swing_peak_goal
                    abs_peak_deficit += pk_def
                    if pk_def > worst_peak_deficit:
                        worst_peak_deficit = pk_def
                    if self.clearance_band:
                        overshoot_exc += max(0.0, p95_sw - self._swing_peak_max_m) / 0.015
                reward -= dur_scale * swing_w * (mean_swing_deficit + peak_swing_deficit)
                if self.clearance_band:
                    spread_tol_t = 0.007 if self.prior_source == "hardcoded_prior" else 0.005
                    peak_spread_exc = max(0.0, (max_peak_m - min_peak_m) - spread_tol_t) / 0.015
                    reward -= dur_scale * (95.0 * abs_peak_deficit + 160.0 * worst_peak_deficit + 120.0 * overshoot_exc + 90.0 * peak_spread_exc)
                else:
                    reward -= dur_scale * (180.0 * abs_peak_deficit + 340.0 * worst_peak_deficit)
                # Heavy per-leg worst-lift & floor-drag penalties enforcing all 4 legs lift cleanly >= 20 mm
                if min_sw_ratio < 0.72:
                    reward -= dur_scale * 260.0 * (0.72 - min_sw_ratio) / 0.72
                if len(ld_ss) > 0:
                    mean_ld = np.mean(ld_ss, axis=0)
                    ld_exc = np.maximum(0.0, mean_ld - 0.005) / 0.015
                    reward -= dur_scale * (160.0 * float(np.sum(ld_exc)) + 200.0 * float(np.max(ld_exc)))

                def _corr(a: np.ndarray, b: np.ndarray) -> float:
                    sa, sb = np.std(a), np.std(b)
                    if sa < 1e-4 or sb < 1e-4:
                        return 0.0
                    return float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))

                mean_gait_prog = float(np.mean(gait_prog_all[ss_w:])) if len(gait_prog_all) > ss_w else 0.0
                level_ss = math.exp(-25.0 * (rms_tilt ** 2))
                gait_scale = min(1.0, max(0.0, mean_gait_prog)) * level_ss
                if self.unrestricted_gait:
                    sw_arr = np.asarray(sw_means, dtype=np.float64)
                    sw_spread = float(np.max(sw_arr) - np.min(sw_arr)) / max(1e-4, swing_mean_target)
                    peak_gate = min(1.0, min_peak_m / self._cycle_target_m, min_p90_ratio)
                    gait_shape_score = min(1.0, min_sw_ratio) * peak_gate * max(0.0, 1.0 - 0.5 * sw_spread)
                else:
                    q_arr = qpos_all[warmup:]
                    fl_f, fr_f, rl_f, rr_f = q_arr[:, 1], q_arr[:, 4], q_arr[:, 7], q_arr[:, 10]
                    trot_femur = 0.25 * (_corr(fl_f, rr_f) + _corr(fr_f, rl_f) - _corr(fl_f, fr_f) - _corr(rl_f, rr_f))
                    gait_shape_score = max(0.0, trot_femur)
                reward += dur_scale * MAX_TERMINAL_GAIT_BONUS * gait_scale * gait_shape_score

        dr, dp, dy_err, dgx, dgy, dgz = self._push_and_read_delayed_imu(roll, pitch, yaw, gx, gy, gz)
        if self.fast_eval:
            return self._fill_obs(dr, dp, dy_err, dgx, dgy, dgz), float(reward), terminated, truncated, _EMPTY_INFO

        torques = self.data.actuator_force.copy()
        mech_power = float(np.sum(np.abs(torques * self._qvel_joints)))
        drag_sum = (fv0 if ic0 else 0.0) + (fv1 if ic1 else 0.0) + (fv2 if ic2 else 0.0) + (fv3 if ic3 else 0.0)
        mean_drag = drag_sum / n_stance if n_stance > 0 else 0.0

        info = {
            "t": float(self.step_count * self.dt),
            "x": cx_pos,
            "y": cy_pos,
            "z": cz_pos,
            "local_vx": float(local_vx),
            "local_vy": float(local_vy),
            "yaw_rate": float(gz),
            "world_yaw_rate": float(world_yaw_rate),
            "unwrapped_yaw": float(self._unwrapped_yaw),
            "pos_drift_m": float(pos_drift),
            "max_pos_drift_m": float(self._ep_max_pos_drift),
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "action_rate": action_rate,
            "gait_hz": float(self._eff_gait_hz),
            "norm_gait_hz": float(self._obs_buf[31]) if self.obs_dim > 31 else 0.0,
            "action_alpha": float(alpha),
            "mech_power": mech_power,
            "torque_rms": float(np.sqrt(np.mean(torques ** 2))),
            "foot_touch": [t0, t1, t2, t3],
            "foot_drag_mps": mean_drag,
            "foot_clearance_mm": np.array([fc0 * 1000.0, fc1 * 1000.0, fc2 * 1000.0, fc3 * 1000.0], dtype=np.float64),
            "qpos_joints": self._qpos_joints.copy(),
            "ctrl": self.data.ctrl.copy(),
            "torques": torques,
            "total_mass": self.total_mass,
        }
        return self._fill_obs(dr, dp, dy_err, dgx, dgy, dgz), float(reward), terminated, truncated, info
