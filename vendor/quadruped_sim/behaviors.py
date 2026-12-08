"""Expressive keyframe behaviors, analytical leg IK, and toggle/handoff player for the 12-DOF quadruped."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from quadruped_sim.model import LEG_NAMES, STAND_LEG_ANGLES
from quadruped_sim.network import _ACT_MIRROR_PERM, _ACT_MIRROR_SIGN

# Hardware + CAD structural safety bounds in radians matching 180-deg SG90s and 3dModel/*.stl clearances:
# - Coxa hits body_u corner near -0.79 rad (-45 deg) outward, model cap +0.85 rad inner
# - Femur model cap is +-1.20 rad (+-68.8 deg), cleanly inside 180-deg SG90 horn travel
# - Tibia blade clears femur servo inward down to ~-1.15 rad (-66 deg) and extends outward to +1.40 rad
BEHAVIOR_JOINT_LOW = np.tile(np.array([-0.78, -1.20, -1.15], dtype=np.float64), 4)
BEHAVIOR_JOINT_HIGH = np.tile(np.array([+0.85, +1.20, +1.40], dtype=np.float64), 4)

STAND_CTRL_RAD = np.tile(STAND_LEG_ANGLES, 4).astype(np.float64)

# Kinematic constants copied 1:1 from quadruped_sim/model.py
_HIP_XY = np.array(
    [[+0.0355, +0.0355], [+0.0355, -0.0355], [-0.0355, +0.0355], [-0.0355, -0.0355]],
    dtype=np.float64,
)
_HIP_Z = 0.00783
_MOUNT_YAW = np.deg2rad([+45.0, -45.0, +135.0, -135.0])
_Y_SIDE = np.array([+1.0, -1.0, +1.0, -1.0], dtype=np.float64)
_COXA_LEN = 0.02750
_FEMUR_LEN = 0.05587
_TIBIA_LEN = 0.08000
_FOOT_Y_OFF = 0.0036
_FOOT_RADIUS = 0.0070


def clamp_behavior_rad(q_rad: np.ndarray) -> np.ndarray:
    """Clamp 12-DOF joint targets (radians) inside calibrated 180-deg + CAD structural limits."""
    return np.clip(np.asarray(q_rad, dtype=np.float64), BEHAVIOR_JOINT_LOW, BEHAVIOR_JOINT_HIGH)


def mirror_joint_targets(q_rad: np.ndarray) -> np.ndarray:
    """Bilaterally mirror a 12-DOF joint angle vector across the sagittal XZ plane."""
    arr = np.asarray(q_rad, dtype=np.float64)
    return arr[_ACT_MIRROR_PERM] * _ACT_MIRROR_SIGN


def leg_fk_body(leg_idx: int, q3: np.ndarray) -> np.ndarray:
    """Forward kinematics for one leg foot center in the trunk body frame (meters)."""
    c, f, t = float(q3[0]), float(q3[1]), float(q3[2])
    yaw = float(_MOUNT_YAW[leg_idx]) + c
    xl = _COXA_LEN + _FEMUR_LEN * math.cos(f) + _TIBIA_LEN * math.sin(f + t)
    yl = float(_Y_SIDE[leg_idx]) * _FOOT_Y_OFF
    zl = _FEMUR_LEN * math.sin(f) - _TIBIA_LEN * math.cos(f + t)
    return np.array(
        [
            float(_HIP_XY[leg_idx, 0]) + xl * math.cos(yaw) - yl * math.sin(yaw),
            float(_HIP_XY[leg_idx, 1]) + xl * math.sin(yaw) + yl * math.cos(yaw),
            _HIP_Z + zl,
        ],
        dtype=np.float64,
    )


def leg_ik_body(leg_idx: int, p_body: np.ndarray) -> np.ndarray:
    """Exact analytical 3-DOF knee-up inverse kinematics from trunk-frame foot position."""
    dx = float(p_body[0]) - float(_HIP_XY[leg_idx, 0])
    dy = float(p_body[1]) - float(_HIP_XY[leg_idx, 1])
    dz = float(p_body[2]) - _HIP_Z
    dxy = math.hypot(dx, dy)
    yl = float(_Y_SIDE[leg_idx]) * _FOOT_Y_OFF
    xl = math.sqrt(max(1e-8, dxy * dxy - yl * yl))
    yaw = math.atan2(dy, dx) - math.atan2(yl, xl)
    coxa = (yaw - float(_MOUNT_YAW[leg_idx]) + math.pi) % (2.0 * math.pi) - math.pi

    rx = xl - _COXA_LEN
    dist = math.hypot(rx, dz)
    max_reach = (_FEMUR_LEN + _TIBIA_LEN) - 1e-4
    min_reach = abs(_TIBIA_LEN - _FEMUR_LEN) + 1e-4
    if dist > max_reach and dist > 1e-9:
        s = max_reach / dist
        rx *= s
        dz *= s
        dist = max_reach
    elif dist < min_reach and dist > 1e-9:
        s = min_reach / dist
        rx *= s
        dz *= s
        dist = min_reach

    dist2 = rx * rx + dz * dz
    cos_g = max(-1.0, min(1.0, (dist2 + _FEMUR_LEN**2 - _TIBIA_LEN**2) / (2.0 * _FEMUR_LEN * max(1e-9, dist))))
    phi = math.atan2(dz, rx)
    femur = phi + math.acos(cos_g)
    alpha = math.atan2(dz - _FEMUR_LEN * math.sin(femur), rx - _FEMUR_LEN * math.cos(femur))
    tibia = (alpha - femur + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi
    return np.array([coxa, femur, tibia], dtype=np.float64)


def _rot_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


STAND_FEET_BODY = np.array([leg_fk_body(i, STAND_LEG_ANGLES) for i in range(4)], dtype=np.float64)
STAND_TRUNK_Z = _FOOT_RADIUS - float(np.min(STAND_FEET_BODY[:, 2]))  # ~0.05911 m
STAND_FEET_WORLD = STAND_FEET_BODY + np.array([0.0, 0.0, STAND_TRUNK_Z], dtype=np.float64)


def pose_from_trunk_and_feet(
    trunk_pos: tuple[float, float, float] | np.ndarray,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    feet_world: np.ndarray = STAND_FEET_WORLD,
) -> np.ndarray:
    """Compute 12-DOF clamped joint targets placing the trunk at (pos, rpy) over feet_world."""
    tpos = np.asarray(trunk_pos, dtype=np.float64)
    rot = _rot_euler(roll, pitch, yaw)
    q = np.empty(12, dtype=np.float64)
    for idx in range(4):
        p_body = rot.T @ (feet_world[idx] - tpos)
        q[3 * idx : 3 * idx + 3] = leg_ik_body(idx, p_body)
    return clamp_behavior_rad(q)


def _cosine_ease(u: float) -> float:
    uc = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
    return 0.5 * (1.0 - math.cos(math.pi * uc))


@dataclass(frozen=True)
class Keyframe:
    """Single behavior waypoint in joint radians with support mask and transition duration."""

    duration: float
    targets_rad: np.ndarray
    support_mask: tuple[bool, bool, bool, bool] = (True, True, True, True)
    label: str = ""
    allow_low_chassis: bool = False


@dataclass(frozen=True)
class BehaviorSpec:
    """Named expressive keyframe sequence with optional toggle enter/hold/exit phases."""

    id: str
    label: str
    hotkey: str
    keyframes: tuple[Keyframe, ...]
    raises_paw: bool = False
    allow_low_chassis: bool = False
    toggleable: bool = False
    hold_pose: np.ndarray | None = None
    enter_keyframes: tuple[Keyframe, ...] | None = None
    exit_keyframes: tuple[Keyframe, ...] | None = None


def _task_space_frames(
    start_trunk: tuple[float, float, float, float, float, float],
    end_trunk: tuple[float, float, float, float, float, float],
    start_feet: np.ndarray,
    end_feet: np.ndarray,
    duration: float,
    slices: int,
    label: str,
    allow_low_chassis: bool = False,
) -> list[Keyframe]:
    """Sample intermediate IK waypoints so planted feet track the ground smoothly without skid."""
    s_t = np.asarray(start_trunk, dtype=np.float64)
    e_t = np.asarray(end_trunk, dtype=np.float64)
    dt_slice = duration / max(1, slices)
    frames: list[Keyframe] = []
    for k in range(1, slices + 1):
        a = _cosine_ease(k / slices)
        tp = (1.0 - a) * s_t + a * e_t
        fw = (1.0 - a) * start_feet + a * end_feet
        q = pose_from_trunk_and_feet(tp[:3], roll=float(tp[3]), pitch=float(tp[4]), yaw=float(tp[5]), feet_world=fw)
        frames.append(
            Keyframe(
                duration=dt_slice,
                targets_rad=q,
                support_mask=(True, True, True, True),
                label=label,
                allow_low_chassis=allow_low_chassis,
            )
        )
    return frames


def _build_wave_left_keyframes() -> tuple[Keyframe, ...]:
    q_shift = pose_from_trunk_and_feet((-0.018, -0.024, 0.057), roll=+0.04, pitch=-0.04)
    q_lift = q_shift.copy()
    q_lift[0:3] = [0.05, 1.00, 0.55]
    q_wave_out = q_shift.copy()
    q_wave_out[0:3] = [0.55, 1.05, 0.85]
    q_wave_in = q_shift.copy()
    q_wave_in[0:3] = [-0.25, 0.95, 0.35]
    q_hover = q_shift.copy()
    q_hover[0:3] = [0.00, 0.65, 0.15]

    sup3 = (False, True, True, True)
    sup4 = (True, True, True, True)
    return (
        Keyframe(0.45, q_shift, sup4, "shift weight"),
        Keyframe(0.32, clamp_behavior_rad(q_lift), sup3, "lift FL"),
        Keyframe(0.24, clamp_behavior_rad(q_wave_out), sup3, "wave 1"),
        Keyframe(0.24, clamp_behavior_rad(q_wave_in), sup3, "wave 1"),
        Keyframe(0.24, clamp_behavior_rad(q_wave_out), sup3, "wave 2"),
        Keyframe(0.24, clamp_behavior_rad(q_wave_in), sup3, "wave 2"),
        Keyframe(0.24, clamp_behavior_rad(q_hover), sup3, "lower FL"),
        Keyframe(0.32, q_shift, sup4, "place FL"),
        Keyframe(0.12, q_shift, sup4, "settle"),
        Keyframe(0.40, STAND_CTRL_RAD.copy(), sup4, "stand"),
    )


def _mirror_keyframes(frames: tuple[Keyframe, ...], swap_label_lr: bool = True) -> tuple[Keyframe, ...]:
    out = []
    for kf in frames:
        m = kf.support_mask
        sup_mir = (m[1], m[0], m[3], m[2])
        lbl = kf.label
        if swap_label_lr:
            lbl = lbl.replace("FL", "__TMP__").replace("FR", "FL").replace("__TMP__", "FR")
        out.append(
            Keyframe(
                duration=kf.duration,
                targets_rad=clamp_behavior_rad(mirror_joint_targets(kf.targets_rad)),
                support_mask=sup_mir,
                label=lbl,
                allow_low_chassis=kf.allow_low_chassis,
            )
        )
    return tuple(out)


def _build_wiggle_keyframes() -> tuple[Keyframe, ...]:
    sup4 = (True, True, True, True)
    waypoints = [
        (0.32, (0.0, +0.010, 0.056), -0.015, "sway left"),
        (0.42, (0.0, -0.015, 0.055), +0.020, "sway right"),
        (0.42, (0.0, +0.016, 0.055), -0.022, "sway left"),
        (0.42, (0.0, -0.016, 0.055), +0.022, "sway right"),
        (0.38, (0.0, +0.010, 0.056), -0.015, "sway left"),
        (0.32, (0.0, 0.000, STAND_TRUNK_Z), 0.0, "center"),
    ]
    frames: list[Keyframe] = []
    prev_t = (0.0, 0.0, STAND_TRUNK_Z, 0.0, 0.0, 0.0)
    for dur, pos, roll, lbl in waypoints:
        cur_t = (pos[0], pos[1], pos[2], roll, 0.0, 0.0)
        frames.extend(_task_space_frames(prev_t, cur_t, STAND_FEET_WORLD, STAND_FEET_WORLD, dur, 6, lbl))
        prev_t = cur_t
    frames.append(Keyframe(0.12, STAND_CTRL_RAD.copy(), sup4, "stand"))
    return tuple(frames)


def _build_dance_keyframes() -> tuple[Keyframe, ...]:
    sup4 = (True, True, True, True)
    sup_no_fl = (False, True, True, True)
    sup_no_fr = (True, False, True, True)

    q_dip = pose_from_trunk_and_feet((0.0, 0.0, 0.043))
    q_shift_l = pose_from_trunk_and_feet((-0.016, -0.023, 0.054), roll=+0.04, pitch=-0.03)
    q_tap_l_hi = q_shift_l.copy()
    q_tap_l_hi[0:3] = [0.22, 0.95, 0.45]
    tap_l_feet = STAND_FEET_WORLD.copy()
    tap_l_feet[0] = [0.102, 0.106, 0.011]
    q_tap_l_lo = pose_from_trunk_and_feet((-0.016, -0.023, 0.054), roll=+0.04, pitch=-0.03, feet_world=tap_l_feet)

    q_shift_r = mirror_joint_targets(q_shift_l)
    q_tap_r_hi = mirror_joint_targets(q_tap_l_hi)
    q_tap_r_lo = mirror_joint_targets(q_tap_l_lo)

    q_sway_l = pose_from_trunk_and_feet((0.0, +0.018, 0.055), roll=-0.04, yaw=+0.06)
    q_sway_r = pose_from_trunk_and_feet((0.0, -0.018, 0.055), roll=+0.04, yaw=-0.06)

    return (
        Keyframe(0.28, q_dip, sup4, "dip"),
        Keyframe(0.32, q_shift_l, sup4, "shift L"),
        Keyframe(0.20, clamp_behavior_rad(q_tap_l_hi), sup_no_fl, "tap FL up"),
        Keyframe(0.18, clamp_behavior_rad(q_tap_l_lo), sup_no_fl, "tap FL down"),
        Keyframe(0.18, clamp_behavior_rad(q_tap_l_hi), sup_no_fl, "tap FL up"),
        Keyframe(0.26, q_shift_l, sup4, "place FL"),
        Keyframe(0.28, q_dip, sup4, "dip"),
        Keyframe(0.32, q_shift_r, sup4, "shift R"),
        Keyframe(0.20, clamp_behavior_rad(q_tap_r_hi), sup_no_fr, "tap FR up"),
        Keyframe(0.18, clamp_behavior_rad(q_tap_r_lo), sup_no_fr, "tap FR down"),
        Keyframe(0.18, clamp_behavior_rad(q_tap_r_hi), sup_no_fr, "tap FR up"),
        Keyframe(0.26, q_shift_r, sup4, "place FR"),
        Keyframe(0.26, q_sway_l, sup4, "groove left"),
        Keyframe(0.30, q_sway_r, sup4, "groove right"),
        Keyframe(0.24, q_dip, sup4, "bounce"),
        Keyframe(0.32, STAND_CTRL_RAD.copy(), sup4, "stand"),
    )


def _build_horse_sit_parts() -> tuple[np.ndarray, tuple[Keyframe, ...], tuple[Keyframe, ...], tuple[Keyframe, ...]]:
    """Build low-skid horse sit enter/hold/exit keyframes (pinned front feet + tucked hind step-in)."""
    sup4 = (True, True, True, True)
    q_lean_fwd = pose_from_trunk_and_feet((+0.012, 0.0, 0.052), pitch=+0.05)
    feet_sit = np.array(
        [STAND_FEET_WORLD[0], STAND_FEET_WORLD[1], [-0.078, +0.072, 0.007], [-0.078, -0.072, 0.007]],
        dtype=np.float64,
    )
    q_hs_sit = pose_from_trunk_and_feet((-0.012, 0.0, 0.055), pitch=-0.40, feet_world=feet_sit)
    q_hs_hop = q_lean_fwd.copy()
    q_hs_hop[6:9] = [q_hs_sit[6], min(1.20, q_hs_sit[7] + 0.35), max(-1.15, q_hs_sit[8] - 0.15)]
    q_hs_hop[9:12] = [q_hs_sit[9], min(1.20, q_hs_sit[10] + 0.35), max(-1.15, q_hs_sit[11] - 0.15)]

    enter_kfs = (
        Keyframe(0.25, q_lean_fwd, sup4, "shift fwd", True),
        Keyframe(0.18, clamp_behavior_rad(q_hs_hop), (True, True, False, False), "tuck hind", True),
        Keyframe(0.80, q_hs_sit, sup4, "horse sit", True),
        Keyframe(0.25, q_hs_sit, sup4, "hold horse sit", True),
    )
    exit_kfs = (
        Keyframe(0.24, clamp_behavior_rad(q_hs_hop), (True, True, False, False), "untuck hind", True),
        Keyframe(0.28, q_lean_fwd, sup4, "rise", True),
        Keyframe(0.45, STAND_CTRL_RAD.copy(), sup4, "stand", True),
        Keyframe(0.30, STAND_CTRL_RAD.copy(), sup4, "settle", False),
    )
    full_kfs = enter_kfs + (Keyframe(1.00, q_hs_sit, sup4, "hold horse sit", True),) + exit_kfs
    return q_hs_sit, enter_kfs, exit_kfs, full_kfs


def _build_cat_loaf_parts() -> tuple[np.ndarray, tuple[Keyframe, ...], tuple[Keyframe, ...], tuple[Keyframe, ...]]:
    """Build hind-plop-first, front-fold-second under-chassis cat loaf with minimal floor skid."""
    sup4 = (True, True, True, True)
    q_rear_sit = pose_from_trunk_and_feet((-0.010, 0.0, 0.046), pitch=-0.20)
    q_hind_tuck_air = q_rear_sit.copy()
    q_hind_tuck_air[6:9] = [-0.45, +1.05, -1.14]
    q_hind_tuck_air[9:12] = [+0.45, +1.05, -1.14]

    q_hind_plop = pose_from_trunk_and_feet((-0.006, 0.0, 0.041), pitch=-0.16)
    q_hind_plop[6:9] = [-0.45, -0.60, -0.96]
    q_hind_plop[9:12] = [+0.45, -0.60, -0.96]

    q_front_crouch = pose_from_trunk_and_feet((-0.002, 0.0, 0.036), pitch=-0.06)
    q_front_crouch[6:9] = [-0.45, -0.60, -0.96]
    q_front_crouch[9:12] = [+0.45, -0.60, -0.96]

    q_front_tuck_air = q_front_crouch.copy()
    q_front_tuck_air[0:3] = [+0.45, +0.75, -1.14]
    q_front_tuck_air[3:6] = [-0.45, +0.75, -1.14]

    q_loaf = clamp_behavior_rad(
        np.array(
            [+0.45, -0.60, -0.96, -0.45, -0.60, -0.96, -0.45, -0.60, -0.96, +0.45, -0.60, -0.96],
            dtype=np.float64,
        )
    )

    enter_kfs = (
        Keyframe(0.32, q_rear_sit, sup4, "lower hind", True),
        Keyframe(0.18, clamp_behavior_rad(q_hind_tuck_air), (True, True, False, False), "tuck hind", True),
        Keyframe(0.75, clamp_behavior_rad(q_hind_plop), sup4, "hind plop", True),
        Keyframe(0.55, clamp_behavior_rad(q_hind_plop), sup4, "hind seated", True),
        Keyframe(0.26, clamp_behavior_rad(q_front_crouch), sup4, "lean front", True),
        Keyframe(0.18, clamp_behavior_rad(q_front_tuck_air), (False, False, True, True), "tuck front", True),
        Keyframe(1.15, q_loaf, sup4, "cat loaf", True),
        Keyframe(0.25, q_loaf, sup4, "hold loaf", True),
    )
    exit_kfs = (
        Keyframe(0.26, clamp_behavior_rad(q_front_tuck_air), (False, False, True, True), "unfold front", True),
        Keyframe(0.42, clamp_behavior_rad(q_hind_plop), sup4, "front stand", True),
        Keyframe(0.24, clamp_behavior_rad(q_hind_tuck_air), (True, True, False, False), "unfold hind", True),
        Keyframe(0.36, q_rear_sit, sup4, "hind rise", True),
        Keyframe(0.55, STAND_CTRL_RAD.copy(), sup4, "stand", True),
        Keyframe(0.30, STAND_CTRL_RAD.copy(), sup4, "settle", False),
    )
    full_kfs = enter_kfs + (Keyframe(1.00, q_loaf, sup4, "hold loaf", True),) + exit_kfs
    return q_loaf, enter_kfs, exit_kfs, full_kfs


_WAVE_LEFT_KFS = _build_wave_left_keyframes()
_WAVE_RIGHT_KFS = _mirror_keyframes(_WAVE_LEFT_KFS)
_HS_POSE, _HS_ENTER, _HS_EXIT, _HS_FULL = _build_horse_sit_parts()
_LOAF_POSE, _LOAF_ENTER, _LOAF_EXIT, _LOAF_FULL = _build_cat_loaf_parts()

BEHAVIOR_SPECS: dict[str, BehaviorSpec] = {
    "wave_left": BehaviorSpec(
        id="wave_left",
        label="Hello Left (FL)",
        hotkey="1",
        keyframes=_WAVE_LEFT_KFS,
        raises_paw=True,
    ),
    "wave_right": BehaviorSpec(
        id="wave_right",
        label="Hello Right (FR)",
        hotkey="2",
        keyframes=_WAVE_RIGHT_KFS,
        raises_paw=True,
    ),
    "wiggle": BehaviorSpec(
        id="wiggle",
        label="Wiggle",
        hotkey="3",
        keyframes=_build_wiggle_keyframes(),
    ),
    "dance": BehaviorSpec(
        id="dance",
        label="Dance",
        hotkey="4",
        keyframes=_build_dance_keyframes(),
        raises_paw=True,
    ),
    "horse_sit": BehaviorSpec(
        id="horse_sit",
        label="Horse Sit & Rise",
        hotkey="5",
        keyframes=_HS_FULL,
        allow_low_chassis=True,
        toggleable=True,
        hold_pose=_HS_POSE,
        enter_keyframes=_HS_ENTER,
        exit_keyframes=_HS_EXIT,
    ),
    "cat_loaf": BehaviorSpec(
        id="cat_loaf",
        label="Cat Loaf & Rise",
        hotkey="6",
        keyframes=_LOAF_FULL,
        allow_low_chassis=True,
        toggleable=True,
        hold_pose=_LOAF_POSE,
        enter_keyframes=_LOAF_ENTER,
        exit_keyframes=_LOAF_EXIT,
    ),
}

ALL_BEHAVIOR_ORDER: tuple[str, ...] = (
    "wave_left",
    "wave_right",
    "wiggle",
    "dance",
    "horse_sit",
    "cat_loaf",
)


def behavior_duration_seconds(name: str) -> float:
    """Return total playback duration of a named behavior (or all behaviors sequentially)."""
    if name == "all":
        return sum(behavior_duration_seconds(b) for b in ALL_BEHAVIOR_ORDER)
    return float(sum(kf.duration for kf in BEHAVIOR_SPECS[name].keyframes))


class BehaviorPlayer:
    """Tick-driven smooth keyframe player starting directly from current servo state with toggleable sits."""

    def __init__(self):
        self._queue: deque[str] = deque()
        self._active_spec: BehaviorSpec | None = None
        self._frames: list[Keyframe] = []
        self._seg_idx: int = 0
        self._seg_elapsed: float = 0.0
        self._seg_start_rad: np.ndarray = STAND_CTRL_RAD.copy()
        self._last_cmd_rad: np.ndarray = STAND_CTRL_RAD.copy()
        self._cancelling: bool = False
        self._latched_pose: str | None = None
        self._holding: bool = False
        self._saved_return_rad: np.ndarray = STAND_CTRL_RAD.copy()

    @property
    def is_active(self) -> bool:
        return self._active_spec is not None or self._cancelling or self._holding

    @property
    def is_cancelling(self) -> bool:
        return self._cancelling

    @property
    def is_holding(self) -> bool:
        return self._holding

    @property
    def latched_pose(self) -> str | None:
        return self._latched_pose

    @property
    def saved_return_rad(self) -> np.ndarray:
        return self._saved_return_rad.copy()

    @property
    def active_name(self) -> str | None:
        if self._latched_pose is not None:
            return self._latched_pose
        return None if self._active_spec is None else self._active_spec.id

    @property
    def phase_label(self) -> str:
        if self._cancelling:
            return "RETURNING"
        if self._holding and self._latched_pose is not None:
            return f"{BEHAVIOR_SPECS[self._latched_pose].label.upper()} (HOLDING)"
        if self._active_spec is None:
            return "IDLE"
        if 0 <= self._seg_idx < len(self._frames):
            lbl = self._frames[self._seg_idx].label
            return f"{self._active_spec.label.upper()} ({lbl})" if lbl else self._active_spec.label.upper()
        return self._active_spec.label.upper()

    @property
    def allow_low_chassis(self) -> bool:
        if self._cancelling or self._holding:
            return True
        if self._active_spec is None:
            return False
        if self._active_spec.allow_low_chassis:
            return True
        if 0 <= self._seg_idx < len(self._frames):
            return bool(self._frames[self._seg_idx].allow_low_chassis)
        return False

    @property
    def fade_balance(self) -> bool:
        """Disable four-foot load balancer while lifting paws or driving keyframe trajectories."""
        if self._holding:
            return True
        if 0 <= self._seg_idx < len(self._frames):
            return self._frames[self._seg_idx].label != "settle"
        return True

    def reset(self, current_rad: np.ndarray | None = None) -> None:
        self._queue.clear()
        self._active_spec = None
        self._frames.clear()
        self._seg_idx = 0
        self._seg_elapsed = 0.0
        self._cancelling = False
        self._latched_pose = None
        self._holding = False
        base = STAND_CTRL_RAD if current_rad is None else clamp_behavior_rad(current_rad)
        self._seg_start_rad = base.copy()
        self._last_cmd_rad = base.copy()
        self._saved_return_rad = base.copy()

    def start(self, name: str, current_rad: np.ndarray, *, clear_queue: bool = True) -> None:
        """Play a behavior one-shot starting directly from current_rad."""
        if name == "all":
            self.start_sequence(ALL_BEHAVIOR_ORDER, current_rad)
            return
        if name not in BEHAVIOR_SPECS:
            raise ValueError(f"Unknown behavior {name!r}. Expected one of {list(BEHAVIOR_SPECS)} or 'all'.")
        if clear_queue:
            self._queue.clear()
        self._latched_pose = None
        self._holding = False
        self._begin_spec(BEHAVIOR_SPECS[name], clamp_behavior_rad(current_rad), latch=False)

    def start_sequence(self, names: tuple[str, ...] | list[str], current_rad: np.ndarray) -> None:
        if not names:
            return
        self._queue.clear()
        for nm in names[1:]:
            if nm not in BEHAVIOR_SPECS:
                raise ValueError(f"Unknown behavior {nm!r}.")
            self._queue.append(nm)
        self._latched_pose = None
        self._holding = False
        self._begin_spec(BEHAVIOR_SPECS[names[0]], clamp_behavior_rad(current_rad), latch=False)

    def toggle(self, name: str, current_rad: np.ndarray) -> bool:
        """Toggle a toggleable sit pose (horse_sit / cat_loaf) on or off back to last saved pose.

        Returns True when toggling ON (or switching sit modes), False when toggling OFF.
        """
        if name not in BEHAVIOR_SPECS:
            raise ValueError(f"Unknown behavior {name!r}.")
        spec = BEHAVIOR_SPECS[name]
        cur = clamp_behavior_rad(current_rad)
        if not spec.toggleable or spec.enter_keyframes is None or spec.exit_keyframes is None:
            self.start(name, cur)
            return True

        self._queue.clear()
        if self._latched_pose == name and not self._cancelling:
            self._exit_latched(spec, cur, return_rad=self._saved_return_rad)
            return False

        # Save original pose only when entering from upright/standing (preserve across HorseSit <-> CatLoaf switch)
        if self._latched_pose is None and not self._cancelling:
            self._saved_return_rad = cur.copy()
        self._holding = False
        self._latched_pose = name
        self._begin_spec(spec, cur, latch=True)
        return True

    def _begin_spec(self, spec: BehaviorSpec, start_rad: np.ndarray, *, latch: bool) -> None:
        """Begin executing directly from the current servo pose without forcing an intermediate reset."""
        self._active_spec = spec
        self._cancelling = False
        self._holding = False
        self._seg_idx = 0
        self._seg_elapsed = 0.0
        self._seg_start_rad = start_rad.copy()
        self._last_cmd_rad = start_rad.copy()
        if latch and spec.enter_keyframes is not None:
            self._frames = list(spec.enter_keyframes)
        else:
            self._frames = list(spec.keyframes)

    def _build_exit_to_target(self, spec: BehaviorSpec | None, current_rad: np.ndarray, target_rad: np.ndarray) -> list[Keyframe]:
        """Build exit frames from spec (or safe paw drop) terminating cleanly at target_rad."""
        tgt = clamp_behavior_rad(target_rad)
        if spec is not None and spec.exit_keyframes is not None:
            frames = list(spec.exit_keyframes[:-2])
            frames.append(Keyframe(0.55, tgt, (True, True, True, True), "return", True))
            frames.append(Keyframe(0.30, tgt, (True, True, True, True), "settle", False))
            return frames

        q_cur = clamp_behavior_rad(current_rad)
        frames = []
        fl_raised = (q_cur[1] > 0.65) and (q_cur[4] < 0.60)
        fr_raised = (q_cur[4] > 0.65) and (q_cur[1] < 0.60)
        if fl_raised or fr_raised:
            q_grounded = q_cur.copy()
            leg_off = 0 if fl_raised else 3
            q_grounded[leg_off : leg_off + 3] = STAND_LEG_ANGLES
            frames.append(Keyframe(0.26, clamp_behavior_rad(q_grounded), (True, True, True, True), "lower paw", True))
            frames.append(Keyframe(0.10, clamp_behavior_rad(q_grounded), (True, True, True, True), "settle paw", True))
        frames.append(Keyframe(0.36, tgt, (True, True, True, True), "stand", True))
        frames.append(Keyframe(0.22, tgt, (True, True, True, True), "settle", False))
        return frames

    def _exit_latched(self, spec: BehaviorSpec, current_rad: np.ndarray, return_rad: np.ndarray) -> None:
        self._latched_pose = None
        self._holding = False
        self._active_spec = None
        self._cancelling = True
        self._frames = self._build_exit_to_target(spec, current_rad, return_rad)
        self._seg_idx = 0
        self._seg_elapsed = 0.0
        self._seg_start_rad = current_rad.copy()

    def cancel(self, current_rad: np.ndarray | None = None, *, return_to_saved: bool = False) -> None:
        """Return smoothly from current servo state back to saved last pose (or STAND_CTRL_RAD)."""
        if not self.is_active or self._cancelling:
            self._queue.clear()
            return
        self._queue.clear()
        cur = self._last_cmd_rad if current_rad is None else clamp_behavior_rad(current_rad)
        spec = BEHAVIOR_SPECS[self._latched_pose] if self._latched_pose in BEHAVIOR_SPECS else self._active_spec
        target = self._saved_return_rad if (return_to_saved and self._latched_pose is not None) else STAND_CTRL_RAD
        self._latched_pose = None
        self._holding = False
        self._active_spec = None
        self._cancelling = True
        self._frames = self._build_exit_to_target(spec, cur, target)
        self._seg_idx = 0
        self._seg_elapsed = 0.0
        self._seg_start_rad = cur.copy()

    def step(self, dt: float) -> tuple[np.ndarray, bool]:
        """Advance keyframe clock by dt seconds and return (target_rad[12], still_active)."""
        if not self.is_active:
            return STAND_CTRL_RAD.copy(), False

        if self._holding and self._latched_pose is not None:
            pose = BEHAVIOR_SPECS[self._latched_pose].hold_pose
            assert pose is not None
            self._last_cmd_rad = pose.copy()
            return pose.copy(), True

        self._seg_elapsed += float(dt)
        while self._seg_idx < len(self._frames):
            kf = self._frames[self._seg_idx]
            dur = max(1e-4, float(kf.duration))
            if self._seg_elapsed >= dur:
                self._seg_elapsed -= dur
                self._seg_start_rad = kf.targets_rad.copy()
                self._seg_idx += 1
            else:
                alpha = _cosine_ease(self._seg_elapsed / dur)
                cmd = (1.0 - alpha) * self._seg_start_rad + alpha * kf.targets_rad
                self._last_cmd_rad = clamp_behavior_rad(cmd)
                return self._last_cmd_rad.copy(), True

        # Finished entering a toggled sit pose -> latch and hold cleanly!
        if (not self._cancelling) and self._latched_pose is not None:
            self._holding = True
            pose = BEHAVIOR_SPECS[self._latched_pose].hold_pose
            assert pose is not None
            self._last_cmd_rad = pose.copy()
            return pose.copy(), True

        # Finished one-shot frame list -> advance queue if any
        if (not self._cancelling) and self._queue:
            next_name = self._queue.popleft()
            self._begin_spec(BEHAVIOR_SPECS[next_name], self._last_cmd_rad, latch=False)
            return self._last_cmd_rad.copy(), True

        final_rad = self._last_cmd_rad.copy()
        self._active_spec = None
        self._cancelling = False
        self._holding = False
        self._latched_pose = None
        self._frames.clear()
        self._seg_idx = 0
        self._seg_elapsed = 0.0
        return final_rad, False
