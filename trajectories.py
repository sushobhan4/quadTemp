"""Physics-aligned analytical foot trajectories & poses for `exact_hardcoded/` (zero ML)."""

from __future__ import annotations

import math
import numpy as np

from hardcoded.kinematics import STAND_FEET_WORLD, STAND_TRUNK_Z, leg_ik_body
from hardcoded.robot_spec import SERVO_JOINT_HIGH, SERVO_JOINT_LOW, clamp_servo_rad

# Settled QuadrupedEnv geometry (from `quadruped.xml` under gravity)
ENV_NORMAL_TRUNK_Z = 0.058514
ENV_SIT_TRUNK_Z = 0.023000
ENV_TALL_TRUNK_Z = 0.085800
FEET_CENTER_XY = np.mean(STAND_FEET_WORLD[:, :2], axis=0)
STAND_FOOT_RX = STAND_FEET_WORLD[:, 0] - FEET_CENTER_XY[0]
STAND_FOOT_RY = STAND_FEET_WORLD[:, 1] - FEET_CENTER_XY[1]

# Exact target speeds from `QuadrupedEnv` (`TARGET_VX_MAX`, `TARGET_VY_MAX`, `TARGET_YAW_MAX`)
TARGET_VX_MAX = 0.14
TARGET_VY_MAX = 0.12
TARGET_YAW_MAX = 0.95
FREQ_MIN_HZ = 0.60
FREQ_MAX_HZ = 2.00

# Optimal clearance target inside the [15, 25] mm band (20.5 mm peak above 7.23 mm settled floor)
FLOOR_Z_SETTLED = 0.007234
TARGET_SWING_CLEAR_M = 0.0205

# Crawl beat centers: RR(3) -> FR(1) -> RL(2) -> FL(0) (static-stability crawl order)
CRAWL_CENTERS = np.array((0.875, 0.375, 0.625, 0.125), dtype=np.float64)
TROT_CENTERS = np.array((0.25, 0.75, 0.75, 0.25), dtype=np.float64)

DEFAULT_TUNING: dict[str, float] = {
    "lift_scale": 1.0,
    "front_lift_mm": 0.0,
    "rear_lift_mm": 0.0,
    "touchdown_match": 0.0,
    "stride_scale": 1.0,
    "swing_frac_override": 0.0,
    "stance_width_scale": 1.0,
    "com_bx_mm": 0.0,
    "com_by_mm": 0.0,
    "roll_trim_deg": 0.0,
    "pitch_trim_deg": 0.0,
    "imu_gain": 1.0,
}


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def desired_trunk_z(cz: float) -> float:
    """Match `QuadrupedEnv._desired_trunk_z(cz)` to millimeter precision."""
    cz_c = clamp(float(cz), -1.0, 1.0)
    if cz_c >= 0.0:
        return ENV_NORMAL_TRUNK_Z + cz_c * (ENV_TALL_TRUNK_Z - ENV_NORMAL_TRUNK_Z)
    return ENV_NORMAL_TRUNK_Z + cz_c * (ENV_NORMAL_TRUNK_Z - ENV_SIT_TRUNK_Z)


def target_command_velocities(dvx: float, dvy: float, dyaw: float, eff_hz: float) -> tuple[float, float, float]:
    """Compute exact target body-frame velocities `(vx_mps, vy_mps, yaw_rps)` matching `QuadrupedEnv`."""
    raw_lin = math.hypot(dvx, dvy)
    if raw_lin > 1e-6:
        s = min(1.0, raw_lin) / raw_lin
        ndx, ndy = dvx * s, dvy * s
    else:
        ndx, ndy = 0.0, 0.0
    lin_mag = min(1.0, raw_lin)
    yaw_mag = min(1.0, abs(dyaw))
    co_scale = 1.0 / (1.0 + 0.25 * lin_mag * yaw_mag) if (lin_mag > 0.05 and yaw_mag > 0.05) else 1.0
    vel_scale = clamp(eff_hz, 0.0, FREQ_MAX_HZ) / 2.0
    return (
        ndx * TARGET_VX_MAX * co_scale * vel_scale,
        ndy * TARGET_VY_MAX * co_scale * vel_scale,
        dyaw * TARGET_YAW_MAX * co_scale * vel_scale,
    )


def solve_body_ik_exact(
    trunk_pos: np.ndarray,
    roll_comp: float,
    pitch_comp: float,
    feet_world: np.ndarray,
    prev_rad: np.ndarray | None = None,
) -> np.ndarray:
    """Solve 12-DOF hardware-safe IK with inverse Euler trunk tilt leveling."""
    cr, sr = math.cos(roll_comp), math.sin(roll_comp)
    cp, sp = math.cos(pitch_comp), math.sin(pitch_comp)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rot_t = (ry @ rx).T

    q = np.empty(12, dtype=np.float64)
    for idx in range(4):
        p_body = rot_t @ (feet_world[idx] - trunk_pos)
        q[3 * idx : 3 * idx + 3] = leg_ik_body(idx, p_body)
    q = np.clip(q, SERVO_JOINT_LOW, SERVO_JOINT_HIGH)
    return clamp_servo_rad(q, prev_rad=prev_rad)


def evaluate_exact_pose(
    cz: float,
    roll_comp: float,
    pitch_comp: float,
    prev_rad: np.ndarray | None = None,
    *,
    tuning: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute exact zero-drift stationary pose at height `cz in [-1, 1]`."""
    tz = desired_trunk_z(cz)
    feet = STAND_FEET_WORLD.copy()
    feet[:, 2] = FLOOR_Z_SETTLED
    r_scale = 1.0
    if cz < -0.10:
        # Compact radial foot placement within `target_sit_r = 0.132 m` at `sit` (`cz=-1.0`)
        r_scale = 1.0 - 0.085 * (-cz)
        tz += 0.0024 * (-cz)
    elif cz > 0.02:
        r_scale = 1.0 - 0.045 * cz
        tz += 0.0026 * cz
    bx = 0.0
    by = 0.0
    if tuning is not None:
        r_scale *= clamp(float(tuning.get("stance_width_scale", 1.0)), 0.75, 1.35)
        bx = clamp(float(tuning.get("com_bx_mm", 0.0)), -25.0, 25.0) * 1e-3
        by = clamp(float(tuning.get("com_by_mm", 0.0)), -25.0, 25.0) * 1e-3
    if abs(r_scale - 1.0) > 1e-9:
        feet[:, 0] = FEET_CENTER_XY[0] + STAND_FOOT_RX * r_scale
        feet[:, 1] = FEET_CENTER_XY[1] + STAND_FOOT_RY * r_scale
    return solve_body_ik_exact(
        np.array([bx, by, tz], dtype=np.float64),
        roll_comp,
        pitch_comp,
        feet,
        prev_rad=prev_rad,
    )


def _interp_knots(x: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    """Piecewise-linear interpolation clamped at endpoints."""
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / max(1e-9, xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


def _lift_curve_mm(hz: float) -> float:
    """Smooth piecewise-linear swing height compensation (mm) vs stepping frequency."""
    if hz <= 1.50:
        t = max(0.0, (hz - 0.90) / 0.60)
        return 16.50 + t * (28.39432 - 16.50)
    if hz <= 2.20:
        t = (hz - 1.50) / 0.70
        return 28.39432 + t * (29.15441 - 28.39432)
    t = min(1.0, (hz - 2.20) / 1.30)
    return 29.15441 + t * (39.50 - 29.15441)


def compute_eff_alpha(eff_hz: float, moving: bool) -> float:
    """Match `QuadrupedEnv`'s frequency-adaptive 1st-order servo EMA filter factor."""
    if not moving:
        return 0.40
    return clamp(0.40 * (eff_hz / 2.0), 0.12, 0.72)


def evaluate_ideal_walk_pose(
    phi: float,
    dvx: float,
    dvy: float,
    eff_vyaw_rps: float,
    raw_yaw_cmd: float,
    eff_cz: float,
    eff_hz: float,
    roll_comp: float,
    pitch_comp: float,
    *,
    prev_rad: np.ndarray | None = None,
    tuning: dict[str, float] | None = None,
    walk_elapsed_s: float = 1.0,
) -> np.ndarray:
    """Compute calibrated zero-drag 12-DOF target angles at gait cycle `phi in [0, 1)`.

    Uses a smooth crawl (4-beat static support) below 0.80 Hz and a calibrated
    2-beat diagonal trot at >= 0.80 Hz targeting 20 mm swing peaks inside [10, 25] mm.
    """
    hz_c = clamp(eff_hz, FREQ_MIN_HZ, FREQ_MAX_HZ)
    lin_mag = math.hypot(dvx, dvy)
    if lin_mag > 1.0:
        dvx /= lin_mag
        dvy /= lin_mag
    dlin = min(1.0, math.hypot(dvx, dvy))
    throttle = min(1.0, max(dlin, abs(raw_yaw_cmd)))
    vx_t, vy_t, _ = target_command_velocities(dvx, dvy, 0.0 if abs(raw_yaw_cmd) <= 0.05 else raw_yaw_cmd, hz_c)

    roll_use = roll_comp
    pitch_use = pitch_comp

    if hz_c < 0.80:
        centers = CRAWL_CENTERS
        u_cr = clamp((hz_c - 0.60) / 0.20, 0.0, 1.0)
        sw_frac = 0.24 + 0.08 * u_cr
        # Smooth trunk Z & CoM onset avoids unloading FL on RR's first crawl liftoff.
        tz_ramp = min(1.0, max(0.0, walk_elapsed_s) / 0.18)
        bx = 0.0040 * dvx * tz_ramp
        by = (0.0040 * dvy - 0.0030 * raw_yaw_cmd) * tz_ramp
        base_cr = 35.5 + 3.5 * u_cr
        lf_m = max(10.0, base_cr + 4.0 * max(0.0, -dvx) - 1.0 * abs(dvy) - 1.0 * abs(raw_yaw_cmd)) * 1e-3
        lr_m = max(10.0, base_cr - 1.0 - 11.0 * max(0.0, -dvx) - 6.0 * abs(dvy) - 2.0 * abs(raw_yaw_cmd)) * 1e-3
        side_diff_m = (4.0 * dvy - 4.0 * raw_yaw_cmd) * 1e-3
        diag_diff_m = (-3.0 * raw_yaw_cmd) * 1e-3
        tz_add = (0.0028 - 0.0008 * u_cr) * tz_ramp
        lead_f, lead_r = 0.035, 0.045
        k_td, k_lo, p_exp = 0.05, 0.05, 0.45
        sl_lin, sl_yaw = 1.15, 1.10
        st_const_mm, st_sin_mm = 0.0, 1.0
        sway_y = 0.0040 * math.sin(2.0 * math.pi * phi) if abs(dvx) > 0.2 else 0.0
        w_cr0 = max(0.0, 1.0 - max(0.0, walk_elapsed_s) / 0.45)
        fl0_add = 0.0
    else:
        centers = TROT_CENTERS
        u_t = clamp((hz_c - 0.80) / 1.20, 0.0, 1.0)
        u_hz = clamp((hz_c - 0.90) / 2.60, 0.0, 1.0)
        omni_blend = min(1.0, max(abs(dvy), abs(raw_yaw_cmd)))
        sw_straight = (
            _interp_knots(hz_c, (0.80, 1.10, 1.50, 2.00), (0.450, 0.458, 0.474, 0.49323))
            + 0.058 * max(0.0, eff_cz)
        )
        sw_omni = _interp_knots(hz_c, (0.80, 1.20, 1.50, 2.00), (0.450, 0.460, 0.474, 0.493))
        sw_frac = clamp((1.0 - omni_blend) * sw_straight + omni_blend * sw_omni, 0.38, 0.56)

        bx_fwd = _interp_knots(hz_c, (0.80, 1.10, 1.50, 2.00), (0.0130, 0.0185, 0.0212, 0.0220))
        bx_bwd = 0.0190 - 0.0020 * (u_hz - 0.42)
        bx_fwd_omni = 0.0190 - 0.0020 * (u_hz - 0.42)
        bx_fwd_eff = (1.0 - omni_blend) * bx_fwd + omni_blend * bx_fwd_omni
        bx_bwd_eff = bx_bwd

        w0 = max(0.0, 1.0 - max(0.0, walk_elapsed_s) / 0.30) * throttle
        diag_bk = max(0.0, -dvx) * abs(dvy)
        mix_mag = min(1.0, abs(dvx) * abs(dvy) * abs(raw_yaw_cmd) * 2.0)
        frac_bx = (
            0.0014
            * math.sin(math.pi * dlin)
            * (1.0 - omni_blend)
            * (1.0 if dvx >= 0.0 else -1.0)
            * (1.0 - min(1.0, max(0.0, eff_cz)))
        )
        bx = (
            (1.0 - omni_blend) * (-0.0046) + omni_blend * (-0.0042)
            + bx_fwd_eff * max(0.0, dvx)
            - bx_bwd_eff * max(0.0, -dvx)
            + frac_bx
            + 0.0030 * eff_cz * dlin * (1.0 - omni_blend)
            - 0.0028 * abs(raw_yaw_cmd)
            - 0.0110 * dvy * raw_yaw_cmd
            + 0.00425 * diag_bk
            - 0.0040 * w0
        )
        by_lat = _interp_knots(hz_c, (0.80, 1.20, 1.40, 2.00), (0.0129, 0.0135, 0.0151, 0.0161))
        by = (
            by_lat * dvy
            - 0.0007 * raw_yaw_cmd
            - 0.0085 * dvx * raw_yaw_cmd
            + 0.00175 * diag_bk * (-1.0 if dvy >= 0 else 1.0)
        )
        roll_use = roll_comp + math.radians(-0.40 * raw_yaw_cmd)
        pitch_use = pitch_comp + math.radians(0.40 * dvx * dvy * raw_yaw_cmd)

        lf_lin = _interp_knots(hz_c, (0.80, 1.10, 1.50, 2.00), (13.0, 14.9, 22.2, 32.0))
        lr_lin = _interp_knots(hz_c, (0.80, 1.10, 1.50, 2.00), (12.5, 16.3, 28.0, 38.5))
        lf_pure = (
            lf_lin
            + (28.9 - lf_lin) * max(0.0, -dvx)
            - 1.5 * max(0.0, -eff_cz)
            - 4.0 * max(0.0, eff_cz)
        )
        lr_pure = (
            lr_lin
            + (29.0 - lr_lin) * max(0.0, -dvx)
            - 5.5 * max(0.0, -eff_cz)
            + 3.5 * max(0.0, eff_cz)
        )
        omni_base = (
            _interp_knots(hz_c, (0.80, 1.20, 1.50, 2.00), (16.5, 22.0, 28.3, 27.5))
            - 5.7 * abs(dvy)
            - 3.4 * abs(raw_yaw_cmd)
            - 4.25 * diag_bk
            + 1.5 * mix_mag
            + 0.8 * eff_cz
        )
        lf_m = max(10.0, (1.0 - omni_blend) * lf_pure + omni_blend * omni_base) * 1e-3
        lr_m = max(10.0, (1.0 - omni_blend) * lr_pure + omni_blend * (omni_base + 1.2)) * 1e-3
        side_diff_m = (-4.4 * dvy + 3.8 * raw_yaw_cmd) * 1e-3
        diag_diff_m = (-3.0 * dvx * dvy) * 1e-3

        tz_legacy = (
            0.0055
            + u_hz * (0.01281 - 0.0055)
            - 0.0045 * max(0.0, eff_cz)
            + 0.0010 * max(0.0, -eff_cz)
        )
        tz_pure = (
            0.0052
            + u_t * (0.0078 - 0.0052)
            - 0.0045 * max(0.0, eff_cz)
            + 0.0010 * max(0.0, -eff_cz)
        )
        tz_add = (1.0 - omni_blend) * tz_pure + omni_blend * tz_legacy
        lead_f, lead_r = 0.06207, 0.0725
        k_td, k_lo, p_exp = 0.14151, 0.12, 0.27496
        sl_lin = 1.38 if (dvx > 0.0 and omni_blend < 0.2) else 1.25 - 0.10 * (u_hz - 0.42)
        sl_yaw = 1.37721
        st_const_mm, st_sin_mm = 0.0, 0.30
        sway_y = 0.0
        w_cr0 = 0.0
        hz_taper = clamp((1.90 - hz_c) / 0.40, 0.0, 1.0)
        w0_f = max(0.0, 1.0 - max(0.0, walk_elapsed_s) / (0.55 / hz_c)) * throttle * hz_taper
        fl0_add = 3.0 * w0_f

    stance_dur = max(1e-4, (1.0 - sw_frac) / hz_c)
    tz = desired_trunk_z(eff_cz) + tz_add
    if eff_cz < -0.05:
        r_scale = 1.0 - 0.08 * (-eff_cz)
    elif eff_cz > 0.05:
        r_scale = 1.0 - 0.03 * eff_cz
    else:
        r_scale = 1.0

    lift_scale = 1.0
    stride_scale = 1.0
    if tuning is not None:
        sw_ov = float(tuning.get("swing_frac_override", 0.0))
        if sw_ov > 0.05:
            sw_frac = clamp(sw_ov, 0.20, 0.65)
            stance_dur = max(1e-4, (1.0 - sw_frac) / hz_c)
        lift_scale = clamp(float(tuning.get("lift_scale", 1.0)), 0.30, 2.00)
        stride_scale = clamp(float(tuning.get("stride_scale", 1.0)), 0.30, 2.00)
        lf_m += 0.001 * clamp(float(tuning.get("front_lift_mm", 0.0)), -12.0, 12.0)
        lr_m += 0.001 * clamp(float(tuning.get("rear_lift_mm", 0.0)), -12.0, 12.0)
        # Match horizontal swing endpoint velocity to the linear stance sweep.
        match = clamp(float(tuning.get("touchdown_match", 0.0)), 0.0, 1.0)
        endpoint_k = sw_frac / (math.pi * (1.0 - sw_frac))
        k_td += match * (endpoint_k - k_td)
        k_lo += match * (endpoint_k - k_lo)
        r_scale *= clamp(float(tuning.get("stance_width_scale", 1.0)), 0.75, 1.35)
        bx += clamp(float(tuning.get("com_bx_mm", 0.0)), -25.0, 25.0) * 1e-3
        by += clamp(float(tuning.get("com_by_mm", 0.0)), -25.0, 25.0) * 1e-3

    feet = STAND_FEET_WORLD.copy()
    feet[:, 2] = FLOOR_Z_SETTLED
    for idx in range(4):
        lead = lead_f if idx < 2 else lead_r
        phi_eff = (phi + hz_c * (0.02 + lead)) % 1.0
        c0 = (centers[idx] - 0.5 * sw_frac) % 1.0
        lp = (phi_eff - c0) % 1.0

        rx_i = float(STAND_FOOT_RX[idx]) * r_scale
        ry_i = float(STAND_FOOT_RY[idx]) * r_scale
        feet[idx, 0] = FEET_CENTER_XY[0] + rx_i
        feet[idx, 1] = FEET_CENTER_XY[1] + ry_i

        lx_vel = sl_lin * vx_t - sl_yaw * eff_vyaw_rps * ry_i
        ly_vel = sl_lin * vy_t + sl_yaw * eff_vyaw_rps * rx_i
        amp_x = 0.5 * lx_vel * stance_dur * stride_scale
        amp_y = 0.5 * ly_vel * stance_dur * stride_scale
        s_sgn = -1.0 if idx in (0, 2) else +1.0
        d_sgn = +1.0 if idx in (0, 3) else -1.0
        extra_mm = fl0_add if idx == 0 else 0.0
        lift = max(
            0.008,
            ((lf_m if idx < 2 else lr_m) * lift_scale) + s_sgn * side_diff_m + d_sgn * diag_diff_m + extra_mm * 1e-3,
        )

        if lp < sw_frac:
            u = lp / max(1e-6, sw_frac)
            dz = lift * (math.sin(math.pi * u) ** p_exp)
            k_eff = (1.0 - u) * k_lo + u * k_td
            sweep = -math.cos(math.pi * u) - k_eff * math.sin(2.0 * math.pi * u)
        else:
            v = (lp - sw_frac) / max(1e-6, 1.0 - sw_frac)
            dz = -(st_sin_mm * math.sin(math.pi * v) + st_const_mm) * 1e-3
            if idx == 0 and w_cr0 > 0.0:
                dz -= (2.0 * w_cr0) * 1e-3
            sweep = 1.0 - 2.0 * v

        feet[idx, 0] += amp_x * sweep
        feet[idx, 1] += amp_y * sweep
        feet[idx, 2] += dz

    trunk_pos = np.array([bx, by + sway_y, tz], dtype=np.float64)
    return solve_body_ik_exact(trunk_pos, roll_use, pitch_use, feet, prev_rad=prev_rad)
