"""Stationary foot placement and diagonal load balancing for the Nano quadruped."""

import numpy as np

REST_DEADBAND = 0.05
REST_ACTION_STEP = 0.22
HEIGHT_ACTION_STEP = 0.045
STANCE_REACH_M = 0.045  # Horizontal toe distance from the femur joint
FEMUR_LENGTH_M = 0.05587
TIBIA_LENGTH_M = 0.080
BALANCE_RATE = 0.30  # Radians per second at full diagonal load imbalance
BALANCE_LIMIT = 0.15


def planted_rest_action(obs, math_lib=np):
    previous = obs[..., 10:22]
    height = obs[..., 30:31] if obs.shape[-1] > 30 else obs[..., 0:1] * 0
    up, down = height.clip(0, 1), (-height).clip(0, 1)
    desired = (-0.013 - 0.66 * up + (0.91 + 0.14 * down) * down).clip(-1, 1)
    center = previous[..., 1::3].mean(axis=-1, keepdims=True)
    femur = center + (desired - center).clip(-HEIGHT_ACTION_STEP, HEIGHT_ACTION_STEP)

    # Solve the knee angle for a fixed horizontal footprint as the body rises.
    angle = 0.35 + 0.75 * femur
    sine = (STANCE_REACH_M - FEMUR_LENGTH_M * math_lib.cos(angle)) / TIBIA_LENGTH_M
    knee = math_lib.arcsin(sine.clip(-1, 1)) - angle
    target = previous * 0
    target[..., 1::3] = femur
    target[..., 2::3] = ((knee + 0.20) / 0.70).clip(-1, 1)
    return previous + (target - previous).clip(-REST_ACTION_STEP, REST_ACTION_STEP)


def balance_offset(previous, loads, dt):
    """Retract the heavily loaded diagonal and extend the other by the same angle."""
    difference = loads[..., 0] + loads[..., 3] - loads[..., 1] - loads[..., 2]
    total = loads.sum(axis=-1).clip(1.0, None)
    return (previous + BALANCE_RATE * dt * difference / total).clip(-BALANCE_LIMIT, BALANCE_LIMIT)
