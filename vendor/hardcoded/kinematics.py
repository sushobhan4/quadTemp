"""Exact analytical 3-DOF forward and inverse kinematics for the 12-DOF quadruped (zero learning)."""

from __future__ import annotations

import math
import numpy as np

from hardcoded.robot_spec import (
    COXA_LEN,
    FEMUR_LEN,
    FOOT_RADIUS,
    FOOT_Y_OFF,
    HIP_XY,
    HIP_Z,
    MOUNT_YAW,
    STAND_LEG_ANGLES,
    TIBIA_LEN,
    Y_SIDE,
    clamp_behavior_rad,
    clamp_servo_rad,
)

MIN_REACH_M = abs(TIBIA_LEN - FEMUR_LEN) + 1e-4
MAX_REACH_M = (FEMUR_LEN + TIBIA_LEN) - 1e-4


def leg_fk_body(leg_idx: int, q3: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Compute foot center [x, y, z] in the trunk body frame (meters) from [coxa, femur, tibia]."""
    c, f, t = float(q3[0]), float(q3[1]), float(q3[2])
    yaw = float(MOUNT_YAW[leg_idx]) + c
    xl = COXA_LEN + FEMUR_LEN * math.cos(f) + TIBIA_LEN * math.sin(f + t)
    yl = float(Y_SIDE[leg_idx]) * FOOT_Y_OFF
    zl = FEMUR_LEN * math.sin(f) - TIBIA_LEN * math.cos(f + t)
    return np.array(
        [
            float(HIP_XY[leg_idx, 0]) + xl * math.cos(yaw) - yl * math.sin(yaw),
            float(HIP_XY[leg_idx, 1]) + xl * math.sin(yaw) + yl * math.cos(yaw),
            HIP_Z + zl,
        ],
        dtype=np.float64,
    )


def all_feet_fk_body(q12: np.ndarray) -> np.ndarray:
    """Compute all four foot centers (4, 3) in the trunk body frame (meters)."""
    arr = np.asarray(q12, dtype=np.float64)
    return np.array([leg_fk_body(i, arr[3 * i : 3 * i + 3]) for i in range(4)], dtype=np.float64)


def is_target_reachable(leg_idx: int, p_body: np.ndarray) -> bool:
    """Check whether trunk-frame foot coordinate p_body lies within exact 3-DOF leg reach."""
    dx = float(p_body[0]) - float(HIP_XY[leg_idx, 0])
    dy = float(p_body[1]) - float(HIP_XY[leg_idx, 1])
    dz = float(p_body[2]) - HIP_Z
    dxy = math.hypot(dx, dy)
    yl = float(Y_SIDE[leg_idx]) * FOOT_Y_OFF
    if dxy <= abs(yl) + 1e-5:
        return False
    xl = math.sqrt(dxy * dxy - yl * yl)
    rx = xl - COXA_LEN
    dist = math.hypot(rx, dz)
    return MIN_REACH_M <= dist <= MAX_REACH_M


def leg_ik_body(leg_idx: int, p_body: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Solve exact analytical 3-DOF knee-up inverse kinematics [coxa, femur, tibia] in radians.

    Given a target foot position p_body = [x, y, z] in the trunk frame:
    1) Solves exact coxa yaw angle accounting for the lateral clevis offset (FOOT_Y_OFF).
    2) Clamps radial distance inside [MIN_REACH_M, MAX_REACH_M] to prevent singularities.
    3) Applies law-of-cosines triangle closure for the knee-up femur and tibia configuration.
    """
    dx = float(p_body[0]) - float(HIP_XY[leg_idx, 0])
    dy = float(p_body[1]) - float(HIP_XY[leg_idx, 1])
    dz = float(p_body[2]) - HIP_Z

    dxy = math.hypot(dx, dy)
    yl = float(Y_SIDE[leg_idx]) * FOOT_Y_OFF
    xl = math.sqrt(max(1e-8, dxy * dxy - yl * yl))
    yaw = math.atan2(dy, dx) - math.atan2(yl, xl)
    coxa = (yaw - float(MOUNT_YAW[leg_idx]) + math.pi) % (2.0 * math.pi) - math.pi

    rx = xl - COXA_LEN
    dist = math.hypot(rx, dz)
    if dist > MAX_REACH_M and dist > 1e-9:
        scale = MAX_REACH_M / dist
        rx *= scale
        dz *= scale
        dist = MAX_REACH_M
    elif dist < MIN_REACH_M and dist > 1e-9:
        scale = MIN_REACH_M / dist
        rx *= scale
        dz *= scale
        dist = MIN_REACH_M

    dist2 = rx * rx + dz * dz
    cos_g = max(
        -1.0,
        min(1.0, (dist2 + FEMUR_LEN * FEMUR_LEN - TIBIA_LEN * TIBIA_LEN) / (2.0 * FEMUR_LEN * max(1e-9, dist))),
    )
    phi = math.atan2(dz, rx)
    femur = phi + math.acos(cos_g)
    alpha = math.atan2(dz - FEMUR_LEN * math.sin(femur), rx - FEMUR_LEN * math.cos(femur))
    tibia = (alpha - femur + 0.5 * math.pi + math.pi) % (2.0 * math.pi) - math.pi
    return np.array([coxa, femur, tibia], dtype=np.float64)


def _rot_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Build ZYX intrinsic Euler rotation matrix R_z(yaw) @ R_y(pitch) @ R_x(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


# Neutral standing geometry derived directly via FK
STAND_FEET_BODY = np.array([leg_fk_body(i, STAND_LEG_ANGLES) for i in range(4)], dtype=np.float64)
STAND_TRUNK_Z = FOOT_RADIUS - float(np.min(STAND_FEET_BODY[:, 2]))  # ~0.05911 m
STAND_FEET_WORLD = STAND_FEET_BODY + np.array([0.0, 0.0, STAND_TRUNK_Z], dtype=np.float64)


def solve_body_ik(
    trunk_pos: tuple[float, float, float] | np.ndarray,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    feet_world: np.ndarray = STAND_FEET_WORLD,
    prev_rad: np.ndarray | None = None,
    strict_servo: bool = True,
) -> np.ndarray:
    """Compute 12-DOF clamped joint targets placing trunk at (trunk_pos, rpy) over feet_world."""
    tpos = np.asarray(trunk_pos, dtype=np.float64)
    fworld = np.asarray(feet_world, dtype=np.float64)
    rot = _rot_euler(roll, pitch, yaw)
    q = np.empty(12, dtype=np.float64)
    for idx in range(4):
        p_body = rot.T @ (fworld[idx] - tpos)
        q[3 * idx : 3 * idx + 3] = leg_ik_body(idx, p_body)
    if strict_servo:
        return clamp_behavior_rad(q, prev_rad=prev_rad)
    return clamp_servo_rad(q, prev_rad=prev_rad)
