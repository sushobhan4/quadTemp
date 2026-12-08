"""Physical SG90 servo bounds and per-side coxa mutual exclusion matching SERVO_LIMITS.md."""

from __future__ import annotations

import math
import numpy as np
import torch

RAD_TO_DEG = 180.0 / math.pi
DEG_TO_RAD = math.pi / 180.0

# Offset from model.py corner mounts (+-45 / +-135 deg) so 90 deg points straight sideways (+-90 deg).
COXA_SIDE_OFFSET_DEG: dict[int, float] = {0: 45.0, 3: -45.0, 6: -45.0, 9: 45.0}

COXA_LIMITS_DEG: dict[int, tuple[float, float]] = {
    0: (0.0, 110.0),   # FL (mirrored: 0..90 out, 90..110 in)
    3: (70.0, 180.0),  # FR (standard: 90..180 out, 70..90 in)
    6: (70.0, 180.0),  # RL (standard: 90..180 out, 70..90 in)
    9: (0.0, 110.0),   # RR (mirrored: 0..90 out, 90..110 in)
}
COXA_SAFE_MIN_DEG = 90.0
FEMUR_MIN_DEG = 50.0
FEMUR_MAX_DEG = 180.0
TIBIA_MIN_DEG = 30.0
TIBIA_MAX_DEG = 180.0

# 90 deg sideways in joint radians: +pi/4 for FL/RR, -pi/4 for FR/RL
COXA_SIDEWAYS_RAD = math.pi / 4.0

_FL_RR_COXA_LOW = -math.pi / 4.0          # 0 deg
_FL_RR_COXA_HIGH = math.radians(65.0)    # 110 deg
_FR_RL_COXA_LOW = -math.radians(65.0)    # 70 deg
_FR_RL_COXA_HIGH = math.pi / 4.0         # 180 deg
_FEMUR_LOW = math.radians(-40.0)         # 50 deg
_FEMUR_HIGH = math.pi / 2.0              # 180 deg
_TIBIA_LOW = math.radians(-60.0)         # 30 deg
_TIBIA_HIGH = math.pi / 2.0              # 180 deg

SERVO_JOINT_LOW = np.array(
    [
        _FL_RR_COXA_LOW, _FEMUR_LOW, _TIBIA_LOW,   # FL
        _FR_RL_COXA_LOW, _FEMUR_LOW, _TIBIA_LOW,   # FR
        _FR_RL_COXA_LOW, _FEMUR_LOW, _TIBIA_LOW,   # RL
        _FL_RR_COXA_LOW, _FEMUR_LOW, _TIBIA_LOW,   # RR
    ],
    dtype=np.float64,
)

SERVO_JOINT_HIGH = np.array(
    [
        _FL_RR_COXA_HIGH, _FEMUR_HIGH, _TIBIA_HIGH,  # FL
        _FR_RL_COXA_HIGH, _FEMUR_HIGH, _TIBIA_HIGH,  # FR
        _FR_RL_COXA_HIGH, _FEMUR_HIGH, _TIBIA_HIGH,  # RL
        _FL_RR_COXA_HIGH, _FEMUR_HIGH, _TIBIA_HIGH,  # RR
    ],
    dtype=np.float64,
)


def rad_to_servo_deg(rad: float, idx: int = 0) -> float:
    """Convert MuJoCo joint angle (radians) to physical 0..180 deg servo scale."""
    offset = COXA_SIDE_OFFSET_DEG.get(idx, 0.0)
    return float(max(0.0, min(180.0, 90.0 + float(rad) * RAD_TO_DEG - offset)))


def servo_deg_to_rad(deg: float, idx: int = 0) -> float:
    """Convert physical 0..180 deg servo angle to MuJoCo joint radians."""
    offset = COXA_SIDE_OFFSET_DEG.get(idx, 0.0)
    return float((max(0.0, min(180.0, float(deg))) - 90.0 + offset) * DEG_TO_RAD)


def clamp_servo_angles_deg(angles_deg: list[float], prev_deg: list[float] | None = None) -> list[float]:
    """Enforce per-joint physical bounds (0..180 deg) and per-side coxa inward mutual exclusion."""
    if len(angles_deg) != 12:
        raise ValueError("Expected 12 servo angles.")
    out = [float(a) for a in angles_deg]
    for leg_base in (0, 3, 6, 9):
        c_lo, c_hi = COXA_LIMITS_DEG[leg_base]
        out[leg_base] = round(max(c_lo, min(c_hi, out[leg_base])), 2)
        out[leg_base + 1] = round(max(FEMUR_MIN_DEG, min(FEMUR_MAX_DEG, out[leg_base + 1])), 2)
        out[leg_base + 2] = round(max(TIBIA_MIN_DEG, min(TIBIA_MAX_DEG, out[leg_base + 2])), 2)

    # Left side: FL (0) inward is > 90, RL (6) inward is < 90
    if out[0] > COXA_SAFE_MIN_DEG and out[6] < COXA_SAFE_MIN_DEG:
        if prev_deg is not None and prev_deg[6] < COXA_SAFE_MIN_DEG <= prev_deg[0]:
            out[0] = COXA_SAFE_MIN_DEG
        elif prev_deg is not None and prev_deg[0] > COXA_SAFE_MIN_DEG >= prev_deg[6]:
            out[6] = COXA_SAFE_MIN_DEG
        elif (out[0] - COXA_SAFE_MIN_DEG) >= (COXA_SAFE_MIN_DEG - out[6]):
            out[6] = COXA_SAFE_MIN_DEG
        else:
            out[0] = COXA_SAFE_MIN_DEG

    # Right side: FR (3) inward is < 90, RR (9) inward is > 90
    if out[3] < COXA_SAFE_MIN_DEG and out[9] > COXA_SAFE_MIN_DEG:
        if prev_deg is not None and prev_deg[9] > COXA_SAFE_MIN_DEG >= prev_deg[3]:
            out[3] = COXA_SAFE_MIN_DEG
        elif prev_deg is not None and prev_deg[3] < COXA_SAFE_MIN_DEG <= prev_deg[9]:
            out[9] = COXA_SAFE_MIN_DEG
        elif (COXA_SAFE_MIN_DEG - out[3]) >= (out[9] - COXA_SAFE_MIN_DEG):
            out[9] = COXA_SAFE_MIN_DEG
        else:
            out[3] = COXA_SAFE_MIN_DEG
    return out


def clamp_servo_rad_np(
    q_rad: np.ndarray,
    prev_rad: np.ndarray | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Enforce per-joint SERVO_LIMITS bounds (radians) and per-side coxa inward mutual exclusion."""
    res = out if out is not None else np.empty(12, dtype=np.float64)
    np.clip(q_rad, SERVO_JOINT_LOW, SERVO_JOINT_HIGH, out=res)

    s90 = COXA_SIDEWAYS_RAD
    # Left side: FL (0) inward > +pi/4, RL (6) inward < -pi/4
    if res[0] > s90 and res[6] < -s90:
        if prev_rad is not None and prev_rad[6] < -s90 and prev_rad[0] <= s90:
            res[0] = s90
        elif prev_rad is not None and prev_rad[0] > s90 and prev_rad[6] >= -s90:
            res[6] = -s90
        elif (res[0] - s90) >= (-s90 - res[6]):
            res[6] = -s90
        else:
            res[0] = s90

    # Right side: FR (3) inward < -pi/4, RR (9) inward > +pi/4
    if res[3] < -s90 and res[9] > s90:
        if prev_rad is not None and prev_rad[9] > s90 and prev_rad[3] >= -s90:
            res[3] = -s90
        elif prev_rad is not None and prev_rad[3] < -s90 and prev_rad[9] <= s90:
            res[9] = s90
        elif (-s90 - res[3]) >= (res[9] - s90):
            res[9] = s90
        else:
            res[3] = -s90
    return res


def clamp_servo_rad_torch(
    q_rad: torch.Tensor,
    prev_rad: torch.Tensor | None = None,
    low_t: torch.Tensor | None = None,
    high_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched PyTorch version of clamp_servo_rad_np supporting shape (..., 12)."""
    lo = low_t if low_t is not None else torch.as_tensor(SERVO_JOINT_LOW, dtype=q_rad.dtype, device=q_rad.device)
    hi = high_t if high_t is not None else torch.as_tensor(SERVO_JOINT_HIGH, dtype=q_rad.dtype, device=q_rad.device)
    res = torch.clamp(q_rad, lo, hi).clone()

    s90 = COXA_SIDEWAYS_RAD
    fl = res[..., 0]
    rl = res[..., 6]
    l_both = (fl > s90) & (rl < -s90)
    if torch.any(l_both):
        if prev_rad is not None:
            p_fl = prev_rad[..., 0]
            p_rl = prev_rad[..., 6]
            rl_first = (p_rl < -s90) & (p_fl <= s90)
            fl_first = (p_fl > s90) & (p_rl >= -s90)
            tie_fl = (fl - s90) >= (-s90 - rl)
            keep_fl = fl_first | ((~rl_first) & tie_fl)
        else:
            keep_fl = (fl - s90) >= (-s90 - rl)
        res[..., 0] = torch.where(l_both & (~keep_fl), torch.full_like(fl, s90), fl)
        res[..., 6] = torch.where(l_both & keep_fl, torch.full_like(rl, -s90), rl)

    fr = res[..., 3]
    rr = res[..., 9]
    r_both = (fr < -s90) & (rr > s90)
    if torch.any(r_both):
        if prev_rad is not None:
            p_fr = prev_rad[..., 3]
            p_rr = prev_rad[..., 9]
            rr_first = (p_rr > s90) & (p_fr >= -s90)
            fr_first = (p_fr < -s90) & (p_rr <= s90)
            tie_fr = (-s90 - fr) >= (rr - s90)
            keep_fr = fr_first | ((~rr_first) & tie_fr)
        else:
            keep_fr = (-s90 - fr) >= (rr - s90)
        res[..., 3] = torch.where(r_both & (~keep_fr), torch.full_like(fr, -s90), fr)
        res[..., 9] = torch.where(r_both & keep_fr, torch.full_like(rr, s90), rr)

    return res
