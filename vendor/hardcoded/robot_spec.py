"""Physical dimensions, SG90 servo limits, and pure MuJoCo simulation wrapper (no ML)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XML_PATH = PROJECT_ROOT / "quadruped_sim" / "quadruped.xml"
STL_DIR = PROJECT_ROOT / "3dModel"

LEG_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")
JOINT_LABELS: tuple[str, ...] = (
    "FL_coxa", "FL_femur", "FL_tibia",
    "FR_coxa", "FR_femur", "FR_tibia",
    "RL_coxa", "RL_femur", "RL_tibia",
    "RR_coxa", "RR_femur", "RR_tibia",
)

# Neutral standing angles [coxa, femur, tibia] in radians per leg
STAND_LEG_ANGLES = np.array([0.0, 0.35, -0.20], dtype=np.float64)
STAND_CTRL_RAD = np.tile(STAND_LEG_ANGLES, 4).astype(np.float64)

# Exact CAD kinematic constants matching quadruped_sim/model.py
HIP_XY = np.array(
    [
        [+0.0355, +0.0355],  # FL
        [+0.0355, -0.0355],  # FR
        [-0.0355, +0.0355],  # RL
        [-0.0355, -0.0355],  # RR
    ],
    dtype=np.float64,
)
HIP_Z = 0.00783
MOUNT_YAW = np.deg2rad([+45.0, -45.0, +135.0, -135.0])
Y_SIDE = np.array([+1.0, -1.0, +1.0, -1.0], dtype=np.float64)
COXA_LEN = 0.02750
FEMUR_LEN = 0.05587
TIBIA_LEN = 0.08000
FOOT_Y_OFF = 0.0036
FOOT_RADIUS = 0.0070

# SG90 physical bounds (SERVO_LIMITS.md)
RAD_TO_DEG = 180.0 / math.pi
DEG_TO_RAD = math.pi / 180.0
COXA_SIDE_OFFSET_DEG: dict[int, float] = {0: 45.0, 3: -45.0, 6: -45.0, 9: 45.0}
COXA_SIDEWAYS_RAD = math.pi / 4.0  # 90 deg sideways in joint radians (+pi/4 FL/RR, -pi/4 FR/RL)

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
        _FL_RR_COXA_LOW, _FEMUR_LOW, _TIBIA_LOW,
        _FR_RL_COXA_LOW, _FEMUR_LOW, _TIBIA_LOW,
        _FR_RL_COXA_LOW, _FEMUR_LOW, _TIBIA_LOW,
        _FL_RR_COXA_LOW, _FEMUR_LOW, _TIBIA_LOW,
    ],
    dtype=np.float64,
)
SERVO_JOINT_HIGH = np.array(
    [
        _FL_RR_COXA_HIGH, _FEMUR_HIGH, _TIBIA_HIGH,
        _FR_RL_COXA_HIGH, _FEMUR_HIGH, _TIBIA_HIGH,
        _FR_RL_COXA_HIGH, _FEMUR_HIGH, _TIBIA_HIGH,
        _FL_RR_COXA_HIGH, _FEMUR_HIGH, _TIBIA_HIGH,
    ],
    dtype=np.float64,
)

# Structural STL clearances (plus SG90 limits)
BEHAVIOR_JOINT_LOW = np.maximum(
    SERVO_JOINT_LOW,
    np.tile(np.array([-0.78, -1.20, -1.15], dtype=np.float64), 4),
)
BEHAVIOR_JOINT_HIGH = np.minimum(
    SERVO_JOINT_HIGH,
    np.tile(np.array([+0.85, +1.20, +1.40], dtype=np.float64), 4),
)

_MIRROR_PERM = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.intp)
_MIRROR_SIGN = np.array([-1.0, +1.0, +1.0] * 4, dtype=np.float64)

# Classical 4-foot stationary diagonal load balancer constants
_BALANCE_RATE = 0.30
_BALANCE_LIMIT = 0.15


def rad_to_servo_deg(rad: float, idx: int = 0) -> float:
    """Convert MuJoCo joint angle (radians) to physical 0..180 deg SG90 scale."""
    offset = COXA_SIDE_OFFSET_DEG.get(idx, 0.0)
    return float(max(0.0, min(180.0, 90.0 + float(rad) * RAD_TO_DEG - offset)))


def servo_deg_to_rad(deg: float, idx: int = 0) -> float:
    """Convert physical 0..180 deg SG90 angle to MuJoCo joint radians."""
    offset = COXA_SIDE_OFFSET_DEG.get(idx, 0.0)
    return float((max(0.0, min(180.0, float(deg))) - 90.0 + offset) * DEG_TO_RAD)


def mirror_joint_targets(q_rad: np.ndarray) -> np.ndarray:
    """Bilaterally mirror a 12-DOF joint vector across the sagittal XZ plane."""
    arr = np.asarray(q_rad, dtype=np.float64)
    return arr[_MIRROR_PERM] * _MIRROR_SIGN


def clamp_servo_rad(
    q_rad: np.ndarray,
    prev_rad: np.ndarray | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Enforce SG90 joint bounds and per-side coxa inward mutual exclusion."""
    res = out if out is not None else np.empty(12, dtype=np.float64)
    np.clip(np.asarray(q_rad, dtype=np.float64), SERVO_JOINT_LOW, SERVO_JOINT_HIGH, out=res)

    s90 = COXA_SIDEWAYS_RAD
    # Left side: FL(0) inward > +pi/4, RL(6) inward < -pi/4
    if res[0] > s90 and res[6] < -s90:
        if prev_rad is not None and prev_rad[6] < -s90 and prev_rad[0] <= s90:
            res[0] = s90
        elif prev_rad is not None and prev_rad[0] > s90 and prev_rad[6] >= -s90:
            res[6] = -s90
        elif (res[0] - s90) >= (-s90 - res[6]):
            res[6] = -s90
        else:
            res[0] = s90

    # Right side: FR(3) inward < -pi/4, RR(9) inward > +pi/4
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


def clamp_behavior_rad(q_rad: np.ndarray, prev_rad: np.ndarray | None = None) -> np.ndarray:
    """Clamp 12-DOF joint targets inside structural STL clearances and SG90 servo limits."""
    clipped = np.clip(np.asarray(q_rad, dtype=np.float64), BEHAVIOR_JOINT_LOW, BEHAVIOR_JOINT_HIGH)
    return clamp_servo_rad(clipped, prev_rad=prev_rad)


def _quat_scalars_to_rpy(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def load_mujoco_model(xml_path: Path = DEFAULT_XML_PATH) -> mujoco.MjModel:
    """Load the compiled MuJoCo quadruped XML (or rebuild from 3dModel/*.stl if absent)."""
    if not Path(xml_path).is_file():
        from quadruped_sim.model import compile_and_save

        compile_and_save(Path(xml_path))
    return mujoco.MjModel.from_xml_path(str(xml_path))


class QuadrupedPhysics:
    """Pure MuJoCo 50 Hz physics runner with calibrated IMU, foot sensors, and servo clamps."""

    def __init__(self, xml_path: Path = DEFAULT_XML_PATH, foot_load_feedback: bool = True) -> None:
        self.model = load_mujoco_model(xml_path)
        self.data = mujoco.MjData(self.model)
        self.stand_key_id = int(self.model.key("stand").id)
        self._stand_trunk_z = float(self.model.key_qpos[self.stand_key_id, 2])
        self._fall_trunk_z = max(0.024, self._stand_trunk_z - 0.038)

        self.substeps = 10  # 10 * 0.002s = 0.02s (50 Hz)
        self.dt = float(self.model.opt.timestep) * self.substeps
        self.inv_dt = 1.0 / self.dt
        self.foot_load_feedback = bool(foot_load_feedback)

        self._trunk_body_id = int(self.model.body("trunk").id)
        self._foot_site_ids = np.array([int(self.model.site(f"{l}_foot_site").id) for l in LEG_NAMES], dtype=np.intp)
        self._touch_adrs = [int(self.model.sensor_adr[self.model.sensor(f"{l}_touch").id]) for l in LEG_NAMES]
        self._imu_quat_adr = int(self.model.sensor_adr[self.model.sensor("imu_quat").id])
        self._imu_gyro_adr = int(self.model.sensor_adr[self.model.sensor("imu_gyro").id])
        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        self._last_ctrl = STAND_CTRL_RAD.copy()
        self._balance_offset = 0.0
        self._crouch_grace_until_step = -1
        self.step_count = 0

        self.imu_roll_bias = 0.0
        self.imu_pitch_bias = 0.0
        self.imu_yaw_ref = 0.0
        self.imu_gyro_bias = np.zeros(3, dtype=np.float64)

        self._prev_yaw = 0.0
        self._unwrapped_yaw = 0.0
        self._ema_vx = 0.0
        self._ema_vy = 0.0
        self._ema_yaw_rate = 0.0
        self._prev_foot_pos = np.zeros((4, 3), dtype=np.float64)
        self.max_tilt_rad = 0.0
        self.max_clearance_m = np.zeros(4, dtype=np.float64)

        # Boot baseline snapshot for fast deterministic resets
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.stand_key_id)
        mujoco.mj_forward(self.model, self.data)
        self._calibrate_imu_baseline(samples=10)
        self._clean_boot_data = mujoco.MjData(self.model)
        mujoco.mj_copyData(self._clean_boot_data, self.model, self.data)
        self._clean_roll_bias = self.imu_roll_bias
        self._clean_pitch_bias = self.imu_pitch_bias
        self._clean_yaw_ref = self.imu_yaw_ref
        self._clean_gyro_bias = self.imu_gyro_bias.copy()

    def _read_raw_imu(self) -> tuple[float, float, float, np.ndarray]:
        sd = self.data.sensordata
        qa = self._imu_quat_adr
        ga = self._imu_gyro_adr
        roll, pitch, yaw = _quat_scalars_to_rpy(
            float(sd[qa]), float(sd[qa + 1]), float(sd[qa + 2]), float(sd[qa + 3])
        )
        gyro = np.array([float(sd[ga]), float(sd[ga + 1]), float(sd[ga + 2])], dtype=np.float64)
        return roll, pitch, yaw, gyro

    def _calibrate_imu_baseline(self, samples: int = 10) -> None:
        self.data.ctrl[:] = STAND_CTRL_RAD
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
        self.imu_yaw_ref = float(math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws))))
        self.imu_gyro_bias = np.mean(gyros, axis=0)

    def read_imu(self) -> tuple[float, float, float, float, float, float]:
        """Return calibrated (roll, pitch, yaw_err, gx, gy, gz)."""
        r, p, y, g = self._read_raw_imu()
        return (
            r - self.imu_roll_bias,
            p - self.imu_pitch_bias,
            _wrap_angle(y - self.imu_yaw_ref),
            float(g[0] - self.imu_gyro_bias[0]),
            float(g[1] - self.imu_gyro_bias[1]),
            float(g[2] - self.imu_gyro_bias[2]),
        )

    def rezero_heading(self) -> None:
        """Lock current yaw as the straight-line heading reference."""
        _, _, y, _ = self._read_raw_imu()
        self.imu_yaw_ref = y

    def reset(self, *, init_yaw: float = 0.0) -> dict[str, Any]:
        """Reset robot cleanly to standing keyframe at world origin."""
        mujoco.mj_copyData(self.data, self.model, self._clean_boot_data)
        self.imu_roll_bias = self._clean_roll_bias
        self.imu_pitch_bias = self._clean_pitch_bias
        self.imu_yaw_ref = self._clean_yaw_ref
        self.imu_gyro_bias[:] = self._clean_gyro_bias

        if abs(init_yaw) > 1e-9:
            hy = 0.5 * float(init_yaw)
            self.data.qpos[3:7] = [math.cos(hy), 0.0, 0.0, math.sin(hy)]
            mujoco.mj_forward(self.model, self.data)

        self._last_ctrl[:] = STAND_CTRL_RAD
        self._balance_offset = 0.0
        self._crouch_grace_until_step = -1
        self.step_count = 0
        _, _, cal_yaw, _, _, _ = self.read_imu()
        self._prev_yaw = cal_yaw
        self._unwrapped_yaw = cal_yaw
        self._ema_vx = 0.0
        self._ema_vy = 0.0
        self._ema_yaw_rate = 0.0
        self.max_tilt_rad = 0.0
        self.max_clearance_m.fill(0.0)
        for i, sid in enumerate(self._foot_site_ids):
            self._prev_foot_pos[i] = self.data.site_xpos[int(sid)]
        return self.telemetry()

    def foot_touches(self) -> list[float]:
        """Return vertical foot touch readings [FL, FR, RL, RR] in Newtons."""
        return [float(self.data.sensordata[adr]) for adr in self._touch_adrs]

    def telemetry(self) -> dict[str, Any]:
        """Collect current kinematics, IMU, contact, and velocity telemetry."""
        trunk = self.data.xpos[self._trunk_body_id]
        roll, pitch, yaw, gx, gy, gz = self.read_imu()
        touches = self.foot_touches()
        fpos = np.array([self.data.site_xpos[int(sid)] for sid in self._foot_site_ids], dtype=np.float64)
        clear_mm = np.maximum(0.0, (fpos[:, 2] - (FOOT_RADIUS + 0.0005)) * 1000.0)
        return {
            "t": self.step_count * self.dt,
            "x": float(trunk[0]),
            "y": float(trunk[1]),
            "z": float(trunk[2]),
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "unwrapped_yaw": self._unwrapped_yaw,
            "local_vx": self._ema_vx,
            "local_vy": self._ema_vy,
            "world_yaw_rate": self._ema_yaw_rate,
            "gyro": (gx, gy, gz),
            "foot_touch": touches,
            "foot_clearance_mm": clear_mm,
            "ctrl_rad": self.data.ctrl[:12].copy(),
            "qpos_joints": self.data.qpos[7:19].copy(),
        }

    def step(
        self,
        target_rad: np.ndarray,
        *,
        allow_low_chassis: bool = False,
        fade_balance: bool = True,
    ) -> tuple[bool, dict[str, Any]]:
        """Apply servo-clamped joint targets in radians and advance one 50 Hz physics tick."""
        tc = np.clip(np.asarray(target_rad, dtype=np.float64), self._ctrl_low, self._ctrl_high)

        if fade_balance or not self.foot_load_feedback:
            self._balance_offset *= 0.60
        else:
            loads = np.array([float(self.data.sensordata[a]) for a in self._touch_adrs], dtype=np.float64)
            diff = loads[0] + loads[3] - loads[1] - loads[2]
            tot = max(1.0, float(np.sum(loads)))
            self._balance_offset = max(
                -_BALANCE_LIMIT,
                min(_BALANCE_LIMIT, self._balance_offset + _BALANCE_RATE * self.dt * diff / tot),
            )

        tc[1] += self._balance_offset
        tc[10] += self._balance_offset
        tc[4] -= self._balance_offset
        tc[7] -= self._balance_offset
        np.clip(tc, self._ctrl_low, self._ctrl_high, out=tc)
        clamp_servo_rad(tc, self._last_ctrl, out=tc)
        self._last_ctrl[:] = tc
        self.data.ctrl[:12] = tc

        trunk = self.data.xpos[self._trunk_body_id]
        px0, py0 = float(trunk[0]), float(trunk[1])

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        cx_pos, cy_pos, cz_pos = float(trunk[0]), float(trunk[1]), float(trunk[2])
        roll, pitch, yaw, gx, gy, gz = self.read_imu()
        dyaw = _wrap_angle(yaw - self._prev_yaw)
        self._unwrapped_yaw += dyaw
        self._prev_yaw = yaw

        yaw_rate = dyaw * self.inv_dt
        vx_w = (cx_pos - px0) * self.inv_dt
        vy_w = (cy_pos - py0) * self.inv_dt
        cy_a, sy_a = math.cos(yaw), math.sin(yaw)
        local_vx = cy_a * vx_w + sy_a * vy_w
        local_vy = -sy_a * vx_w + cy_a * vy_w
        self._ema_vx = 0.25 * local_vx + 0.75 * self._ema_vx
        self._ema_vy = 0.25 * local_vy + 0.75 * self._ema_vy
        self._ema_yaw_rate = 0.25 * yaw_rate + 0.75 * self._ema_yaw_rate

        tilt = math.hypot(roll, pitch)
        if tilt > self.max_tilt_rad:
            self.max_tilt_rad = tilt

        touches = [float(self.data.sensordata[a]) for a in self._touch_adrs]
        fpos = np.array([self.data.site_xpos[int(sid)] for sid in self._foot_site_ids], dtype=np.float64)
        for i in range(4):
            clr = max(0.0, float(fpos[i, 2]) - (FOOT_RADIUS + 0.0005))
            if touches[i] <= 0.05 and clr > self.max_clearance_m[i]:
                self.max_clearance_m[i] = clr
            self._prev_foot_pos[i] = fpos[i]

        if allow_low_chassis:
            self._crouch_grace_until_step = self.step_count + 45
        z_floor = 0.0155 if self.step_count <= self._crouch_grace_until_step else self._fall_trunk_z
        fell = (abs(roll) > 0.90) or (abs(pitch) > 0.90) or (cz_pos < z_floor)

        info = {
            "t": self.step_count * self.dt,
            "x": cx_pos,
            "y": cy_pos,
            "z": cz_pos,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "unwrapped_yaw": self._unwrapped_yaw,
            "local_vx": local_vx,
            "local_vy": local_vy,
            "ema_vx": self._ema_vx,
            "ema_vy": self._ema_vy,
            "world_yaw_rate": yaw_rate,
            "ema_yaw_rate": self._ema_yaw_rate,
            "gyro": (gx, gy, gz),
            "foot_touch": touches,
            "foot_clearance_mm": np.maximum(0.0, (fpos[:, 2] - (FOOT_RADIUS + 0.0005)) * 1000.0),
            "ctrl_rad": tc.copy(),
            "qpos_joints": self.data.qpos[7:19].copy(),
        }
        return fell, info
