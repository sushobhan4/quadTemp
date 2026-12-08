"""Standalone Zero-ML Interactive Control Studio for `exact_hardcoded/`.

Serves a clean web interface (`http://127.0.0.1:8785`) with live 3D MuJoCo
rendering, continuous sliders for X/Y velocity, yaw spin, chassis height,
gait frequency (0.60-2.00 Hz), trajectory/IMU tuning sliders, 17 subtrial
presets, IMU push tests, and live linear + angular speed telemetry.
"""

from __future__ import annotations

import collections
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import mimetypes
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse
import webbrowser

import mujoco
import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAINER_ROOT = _REPO_ROOT / "kaggleTrainer"
if str(_TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINER_ROOT))

from exact_hardcoded.controller import DEFAULT_ACTION_SCALE, ExactIdealController
from exact_hardcoded.trajectories import (
    DEFAULT_TUNING,
    FREQ_MAX_HZ,
    FREQ_MIN_HZ,
    clamp,
    target_command_velocities,
)
from exact_hardcoded.gait_metrics import GaitMonitor, LegEvents, PEAK_BAND_M, PEAK_BAND_MM
from hardcoded.robot_spec import rad_to_servo_deg
from quadruped_sim.env import ACT_LABELS, QuadrupedEnv
from quadruped_sim.tasks import FREQ_OMNI_EVAL_SUITE

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8785
WEB_DIR = Path(__file__).resolve().parent / "web"
LEG_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")


class ExactWebSimulator:
    """Thread-safe 50 Hz MuJoCo simulator & live telemetry server state."""

    def __init__(self, width: int = 860, height: int = 510, *, start_showcase: bool = False) -> None:
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._width = int(width)
        self._height = int(height)
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0

        self._playing = True
        self._step_once_req = False
        self._reset_req = False
        self._auto_showcase = bool(start_showcase)
        self._showcase_idx = 0
        self._showcase_step = 0
        self._active_preset = FREQ_OMNI_EVAL_SUITE[0]["id"] if start_showcase else "manual"

        self._cmd_vx = 1.0
        self._cmd_vy = 0.0
        self._cmd_yaw = 0.0
        self._cmd_z = 0.0
        self._gait_hz = 2.00
        self._discrete_cmd = False
        self._follow_robot = True
        self._show_shadows = False
        self._sim_speed = 1.0

        self._tuning: dict[str, float] = dict(DEFAULT_TUNING)

        self._bump_steps_left = 0
        self._bump_torque = [0.0, 0.0, 0.0]
        self._auto_bump = False
        self._last_bump_t = time.monotonic()

        self._cam_azimuth = 135.0
        self._cam_elevation = -22.0
        self._cam_distance = 0.52
        self._cam_pan = [0.0, 0.0, 0.0]
        self._cam_dirty = False

        self._history: collections.deque[dict[str, float]] = collections.deque(maxlen=90)
        self._telemetry: dict[str, Any] = self._build_initial_telemetry()

    def _build_initial_telemetry(self) -> dict[str, Any]:
        return {
            "playing": self._playing,
            "auto_showcase": self._auto_showcase,
            "active_preset": self._active_preset,
            "discrete_cmd": self._discrete_cmd,
            "follow_robot": self._follow_robot,
            "show_shadows": self._show_shadows,
            "sim_speed": self._sim_speed,
            "auto_bump": self._auto_bump,
            "bump_active": False,
            "gait_regime": "2-BEAT TROT",
            "gait_phase": 0.0,
            "step_reward": 0.0,
            "ep_reward": 0.0,
            "fps": 0.0,
            "cmd": {
                "vx": self._cmd_vx,
                "vy": self._cmd_vy,
                "yaw": self._cmd_yaw,
                "z": self._cmd_z,
                "gait_hz": self._gait_hz,
            },
            "tuning": dict(self._tuning),
            "trunk": {
                "x_m": 0.0,
                "y_m": 0.0,
                "z_mm": 58.5,
                "roll_deg": 0.0,
                "pitch_deg": 0.0,
                "yaw_deg": 0.0,
                "vx_mps": 0.0,
                "vy_mps": 0.0,
                "speed_mps": 0.0,
                "vx_cmps": 0.0,
                "vy_cmps": 0.0,
                "speed_cmps": 0.0,
                "yaw_rate_rps": 0.0,
                "yaw_rate_dps": 0.0,
                "roll_rate_dps": 0.0,
                "pitch_rate_dps": 0.0,
                "target_vx_mps": 0.14,
                "target_vy_mps": 0.0,
                "target_speed_mps": 0.14,
                "target_vx_cmps": 14.0,
                "target_vy_cmps": 0.0,
                "target_speed_cmps": 14.0,
                "target_yaw_rps": 0.0,
                "target_yaw_dps": 0.0,
            },
            "feet": [LegEvents().snapshot() for _ in LEG_NAMES],
            "peak_band_mm": PEAK_BAND_MM,
            "foot_clear_mm": [0.0, 0.0, 0.0, 0.0],
            "touch": [True, True, True, True],
            "servo_deg": [90.0] * 12,
            "act_labels": list(ACT_LABELS),
            "presets": [
                {
                    "id": sp["id"],
                    "cmd": list(sp["cmd"]),
                    "gait_hz": clamp(float(sp.get("gait_hz", 2.0)), FREQ_MIN_HZ, FREQ_MAX_HZ),
                }
                for sp in FREQ_OMNI_EVAL_SUITE
            ],
            "history": [],
        }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def get_snapshot_jpeg(self) -> bytes | None:
        with self._frame_cond:
            return self._latest_jpeg

    def wait_next_frame(self, last_seq: int, timeout: float = 0.8) -> tuple[int, bytes | None]:
        with self._frame_cond:
            if self._frame_seq == last_seq and not self._stop_event.is_set():
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            out = json.loads(json.dumps(self._telemetry))
            out["history"] = list(self._history)
            return out

    def apply_control(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "playing" in body:
                self._playing = bool(body["playing"])
            if body.get("step_once"):
                self._playing = False
                self._step_once_req = True
            if body.get("reset"):
                self._reset_req = True
                self._bump_steps_left = 0

            if "auto_showcase" in body:
                self._auto_showcase = bool(body["auto_showcase"])
                if self._auto_showcase:
                    self._showcase_idx = 0
                    self._showcase_step = 0
                    self._apply_preset_locked(FREQ_OMNI_EVAL_SUITE[0])
                else:
                    self._active_preset = "manual"

            if "subtrial_id" in body:
                sid = str(body["subtrial_id"])
                if sid == "manual":
                    self._auto_showcase = False
                    self._active_preset = "manual"
                else:
                    matches = [sp for sp in FREQ_OMNI_EVAL_SUITE if sp["id"] == sid]
                    if matches:
                        self._auto_showcase = False
                        self._apply_preset_locked(matches[0])
                        self._reset_req = True

            if "discrete_cmd" in body:
                self._discrete_cmd = bool(body["discrete_cmd"])
            if "follow_robot" in body:
                self._follow_robot = bool(body["follow_robot"])
                self._cam_dirty = True
            if "show_shadows" in body:
                self._show_shadows = bool(body["show_shadows"])
                self._cam_dirty = True
            if "sim_speed" in body:
                self._sim_speed = clamp(float(body["sim_speed"]), 0.20, 2.00)
            if "auto_bump" in body:
                self._auto_bump = bool(body["auto_bump"])

            cmd = body.get("cmd")
            if isinstance(cmd, dict):
                self._auto_showcase = False
                self._active_preset = "manual"
                if "vx" in cmd:
                    self._cmd_vx = clamp(float(cmd["vx"]), -1.0, 1.0)
                if "vy" in cmd:
                    self._cmd_vy = clamp(float(cmd["vy"]), -1.0, 1.0)
                if "yaw" in cmd:
                    self._cmd_yaw = clamp(float(cmd["yaw"]), -1.0, 1.0)
                if "z" in cmd:
                    self._cmd_z = clamp(float(cmd["z"]), -1.0, 1.0)
                if "gait_hz" in cmd:
                    self._gait_hz = clamp(float(cmd["gait_hz"]), FREQ_MIN_HZ, FREQ_MAX_HZ)

            if body.get("reset_tuning"):
                self._tuning = dict(DEFAULT_TUNING)
            tuning = body.get("tuning")
            if isinstance(tuning, dict):
                for key in DEFAULT_TUNING:
                    if key in tuning:
                        self._tuning[key] = float(tuning[key])

            cam = body.get("camera")
            if isinstance(cam, dict):
                if cam.get("reset"):
                    self._cam_azimuth = 135.0
                    self._cam_elevation = -22.0
                    self._cam_distance = 0.52
                    self._cam_pan = [0.0, 0.0, 0.0]
                if "azimuth" in cam:
                    self._cam_azimuth = float(cam["azimuth"])
                if "elevation" in cam:
                    self._cam_elevation = clamp(float(cam["elevation"]), -85.0, -3.0)
                if "distance" in cam:
                    self._cam_distance = clamp(float(cam["distance"]), 0.22, 2.20)
                if "delta_azimuth" in cam:
                    self._cam_azimuth = (self._cam_azimuth + float(cam["delta_azimuth"])) % 360.0
                if "delta_elevation" in cam:
                    self._cam_elevation = clamp(self._cam_elevation + float(cam["delta_elevation"]), -85.0, -3.0)
                if "delta_distance" in cam:
                    self._cam_distance = clamp(self._cam_distance + float(cam["delta_distance"]), 0.22, 2.20)
                if "delta_pan" in cam and isinstance(cam["delta_pan"], (list, tuple)) and len(cam["delta_pan"]) >= 2:
                    az_r = math.radians(self._cam_azimuth)
                    right_x = -math.sin(az_r)
                    right_y = math.cos(az_r)
                    fwd_x = math.cos(az_r)
                    fwd_y = math.sin(az_r)
                    dx_s = float(cam["delta_pan"][0]) * self._cam_distance
                    dy_s = float(cam["delta_pan"][1]) * self._cam_distance
                    self._cam_pan[0] = clamp(self._cam_pan[0] + right_x * dx_s + fwd_x * dy_s, -0.6, 0.6)
                    self._cam_pan[1] = clamp(self._cam_pan[1] + right_y * dx_s + fwd_y * dy_s, -0.6, 0.6)
                self._cam_dirty = True

            bump = body.get("bump")
            if bump:
                tmap = {
                    "roll_pos": [0.024, 0.0, 0.0],
                    "roll_neg": [-0.024, 0.0, 0.0],
                    "pitch_pos": [0.0, 0.024, 0.0],
                    "pitch_neg": [0.0, -0.024, 0.0],
                    "yaw_pos": [0.0, 0.0, 0.020],
                    "yaw_neg": [0.0, 0.0, -0.020],
                }
                if str(bump) in tmap:
                    self._bump_torque = list(tmap[str(bump)])
                    self._bump_steps_left = 10

            self._telemetry["playing"] = self._playing
            self._telemetry["auto_showcase"] = self._auto_showcase
            self._telemetry["active_preset"] = self._active_preset
            self._telemetry["discrete_cmd"] = self._discrete_cmd
            self._telemetry["follow_robot"] = self._follow_robot
            self._telemetry["show_shadows"] = self._show_shadows
            self._telemetry["sim_speed"] = self._sim_speed
            self._telemetry["auto_bump"] = self._auto_bump
            self._telemetry["cmd"] = {
                "vx": self._cmd_vx,
                "vy": self._cmd_vy,
                "yaw": self._cmd_yaw,
                "z": self._cmd_z,
                "gait_hz": self._gait_hz,
            }
            self._telemetry["tuning"] = dict(self._tuning)

        return self.get_state()

    def _apply_preset_locked(self, sp: dict[str, Any]) -> None:
        self._active_preset = str(sp["id"])
        cmd = sp["cmd"]
        self._cmd_vx = float(cmd[0])
        self._cmd_vy = float(cmd[1])
        self._cmd_yaw = float(cmd[2])
        self._cmd_z = float(cmd[3]) if len(cmd) > 3 else 0.0
        self._gait_hz = clamp(float(sp.get("gait_hz", 2.0)), FREQ_MIN_HZ, FREQ_MAX_HZ)

    def _run_loop(self) -> None:
        env = QuadrupedEnv(
            episode_seconds=None,
            obs_dim=32,
            discrete_cmd=False,
            full_stride_cmd=False,
            gait_freq_range=(FREQ_MIN_HZ, FREQ_MAX_HZ),
            clearance_band=True,
            swing_peak_band_m=PEAK_BAND_M,
            tiptoe_shaping=True,
            action_scale=DEFAULT_ACTION_SCALE.copy(),
            prior_track_weight=0.0,
            randomize=False,
            fast_eval=False,
        )
        env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), self._width)
        env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), self._height)

        ctrl = ExactIdealController(action_scale=DEFAULT_ACTION_SCALE, ema_comp=True, discrete_cmd=False)
        monitor = GaitMonitor(env)
        env.physics_observer = monitor
        renderer = mujoco.Renderer(env.model, height=self._height, width=self._width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        bump_rng = np.random.default_rng(2026)

        with self._lock:
            init_opts = {
                "cmd": (self._cmd_vx, self._cmd_vy, self._cmd_yaw, self._cmd_z),
                "gait_hz": self._gait_hz,
            }
        obs, info = env.reset(options=init_opts)

        def _render_jpeg(shadows: bool) -> bytes:
            with self._lock:
                az = self._cam_azimuth
                el = self._cam_elevation
                dist = self._cam_distance
                pan = list(self._cam_pan)
                follow = self._follow_robot
            env.model.light_castshadow[:] = 1 if shadows else 0
            tpos = env.data.xpos[env._trunk_body_id]
            cam.azimuth = az
            cam.elevation = el
            cam.distance = dist
            cam.lookat[0] = (float(tpos[0]) if follow else 0.0) + pan[0]
            cam.lookat[1] = (float(tpos[1]) if follow else 0.0) + pan[1]
            cam.lookat[2] = 0.055 + pan[2]
            renderer.update_scene(env.data, camera=cam)
            rgb = renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=82)
            return buf.getvalue()

        with self._frame_cond:
            self._latest_jpeg = _render_jpeg(self._show_shadows)
            self._frame_seq += 1
            self._frame_cond.notify_all()

        ep_reward = 0.0
        fps_t0 = time.perf_counter()
        fps_count = 0
        fps_val = 0.0
        prev_time = time.perf_counter()

        try:
            while not self._stop_event.is_set():
                loop_start = time.perf_counter()
                with self._lock:
                    playing = self._playing
                    step_once = self._step_once_req
                    self._step_once_req = False
                    reset_req = self._reset_req
                    self._reset_req = False
                    cam_dirty = self._cam_dirty
                    self._cam_dirty = False
                    shadows = self._show_shadows
                    sim_speed = self._sim_speed
                    auto_showcase = self._auto_showcase
                    auto_bump = self._auto_bump
                    discrete = self._discrete_cmd

                    if auto_showcase and (playing or step_once) and self._showcase_step >= 250:
                        self._showcase_idx = (self._showcase_idx + 1) % len(FREQ_OMNI_EVAL_SUITE)
                        self._showcase_step = 0
                        self._apply_preset_locked(FREQ_OMNI_EVAL_SUITE[self._showcase_idx])
                        reset_req = True

                    vx = self._cmd_vx
                    vy = self._cmd_vy
                    yaw = self._cmd_yaw
                    cz = self._cmd_z
                    hz = self._gait_hz
                    preset_id = self._active_preset
                    tune_copy = dict(self._tuning)

                    if (playing or step_once) and auto_bump and (time.monotonic() - self._last_bump_t) >= 2.8:
                        self._last_bump_t = time.monotonic()
                        ax = int(bump_rng.integers(0, 3))
                        sgn = float(bump_rng.choice([-1.0, 1.0]))
                        if self._bump_steps_left <= 0:
                            self._bump_torque = [
                                sgn * 0.022 if ax == 0 else 0.0,
                                sgn * 0.022 if ax == 1 else 0.0,
                                sgn * 0.018 if ax == 2 else 0.0,
                            ]
                            self._bump_steps_left = 10

                    if (playing or step_once) and self._bump_steps_left > 0:
                        b_tx, b_ty, b_tz = self._bump_torque
                        self._bump_steps_left -= 1
                        b_active = True
                    else:
                        b_tx, b_ty, b_tz = 0.0, 0.0, 0.0
                        b_active = False

                if reset_req:
                    monitor.reset()
                    with self._lock:
                        self._telemetry["feet"] = [leg.snapshot() for leg in monitor.legs]
                    ctrl.reset()
                    env.discrete_cmd = discrete
                    ctrl.discrete_cmd = discrete
                    obs, info = env.reset(options={"cmd": (vx, vy, yaw, cz), "gait_hz": hz})
                    ep_reward = 0.0
                    with self._lock:
                        self._showcase_step = 0
                        self._history.clear()
                    jpg = _render_jpeg(shadows)
                    with self._frame_cond:
                        self._latest_jpeg = jpg
                        self._frame_seq += 1
                        self._frame_cond.notify_all()

                if not playing and not step_once:
                    if cam_dirty:
                        jpg = _render_jpeg(shadows)
                        with self._frame_cond:
                            self._latest_jpeg = jpg
                            self._frame_seq += 1
                            self._frame_cond.notify_all()
                    time.sleep(0.04)
                    prev_time = time.perf_counter()
                    continue

                env.discrete_cmd = discrete
                ctrl.discrete_cmd = discrete
                ctrl.set_tuning(**tune_copy)
                env.set_command(vx, vy, yaw, z=cz, gait_hz=hz)
                obs = env._get_obs()

                if b_active:
                    env.data.xfrc_applied[env._trunk_body_id, 3:6] = (b_tx, b_ty, b_tz)
                else:
                    env.data.xfrc_applied[env._trunk_body_id, 3:6] = 0.0

                act = ctrl.activate(obs)
                obs, rew, term, _trunc, info = env.step(act)
                ep_reward += float(rew)

                if term:
                    monitor.reset()
                    ctrl.reset()
                    obs, info = env.reset(options={"cmd": (vx, vy, yaw, cz), "gait_hz": hz})
                    ep_reward = 0.0

                jpg = _render_jpeg(shadows)
                with self._frame_cond:
                    self._latest_jpeg = jpg
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

                fps_count += 1
                now_t = time.perf_counter()
                if (now_t - fps_t0) >= 0.5:
                    fps_val = fps_count / max(1e-6, now_t - fps_t0)
                    fps_count = 0
                    fps_t0 = now_t

                lvx = float(info.get("local_vx", 0.0))
                lvy = float(info.get("local_vy", 0.0))
                yr_rps = float(info.get("world_yaw_rate", 0.0))
                spd = math.hypot(lvx, lvy)
                moving_now = max(math.hypot(vx, vy), abs(yaw)) > 0.05
                if not moving_now:
                    tvx, tvy, tyaw_r = 0.0, 0.0, 0.0
                    regime = "STAND"
                else:
                    if discrete:
                        dvx_d = 1.0 if vx > 0.05 else (-1.0 if vx < -0.05 else 0.0)
                        dvy_d = 1.0 if vy > 0.05 else (-1.0 if vy < -0.05 else 0.0)
                        dl_d = math.hypot(dvx_d, dvy_d)
                        if dl_d > 1.0:
                            dvx_d /= dl_d
                            dvy_d /= dl_d
                        dyaw_d = 1.0 if yaw > 0.05 else (-1.0 if yaw < -0.05 else 0.0)
                        tvx, tvy, tyaw_r = target_command_velocities(dvx_d, dvy_d, dyaw_d, hz)
                    else:
                        tvx, tvy, tyaw_r = target_command_velocities(vx, vy, yaw, hz)
                    regime = "4-BEAT CRAWL" if hz < 0.80 else "2-BEAT TROT"
                t_spd = math.hypot(tvx, tvy)

                servo_deg = [round(rad_to_servo_deg(float(env.data.ctrl[i]), i), 1) for i in range(12)]
                q_rpy = info
                fc_mm = [round(float(x), 1) for x in info.get("foot_clearance_mm", [0.0] * 4)]
                tc = [bool(float(x) > 0.05) for x in info.get("foot_touch", [1.0] * 4)]
                gx_dps = math.degrees(float(obs[5]) * 5.0)
                gy_dps = math.degrees(float(obs[6]) * 5.0)

                hist_pt = {
                    "vx": round(lvx, 4),
                    "vy": round(lvy, 4),
                    "speed": round(spd, 4),
                    "yaw_rps": round(yr_rps, 4),
                    "tvx": round(tvx, 4),
                    "tvy": round(tvy, 4),
                    "tyaw_rps": round(tyaw_r, 4),
                }

                with self._lock:
                    if auto_showcase:
                        self._showcase_step += 1
                    self._history.append(hist_pt)
                    self._telemetry = {
                        "playing": self._playing,
                        "auto_showcase": self._auto_showcase,
                        "active_preset": preset_id,
                        "discrete_cmd": self._discrete_cmd,
                        "follow_robot": self._follow_robot,
                        "show_shadows": self._show_shadows,
                        "sim_speed": self._sim_speed,
                        "auto_bump": self._auto_bump,
                        "bump_active": b_active,
                        "gait_regime": regime,
                        "gait_phase": round(float(info.get("gait_phase", 0.0)), 3),
                        "step_reward": round(float(rew), 2),
                        "ep_reward": round(ep_reward, 1),
                        "fps": round(fps_val, 1),
                        "cmd": {
                            "vx": vx,
                            "vy": vy,
                            "yaw": yaw,
                            "z": cz,
                            "gait_hz": hz,
                        },
                        "tuning": dict(tune_copy),
                        "trunk": {
                            "x_m": round(float(q_rpy.get("x", 0.0)), 3),
                            "y_m": round(float(q_rpy.get("y", 0.0)), 3),
                            "z_mm": round(float(q_rpy.get("z", 0.0585)) * 1000.0, 1),
                            "roll_deg": round(math.degrees(float(q_rpy.get("roll", 0.0))), 2),
                            "pitch_deg": round(math.degrees(float(q_rpy.get("pitch", 0.0))), 2),
                            "yaw_deg": round(math.degrees(float(q_rpy.get("yaw", 0.0))), 1),
                            "vx_mps": round(lvx, 4),
                            "vy_mps": round(lvy, 4),
                            "speed_mps": round(spd, 4),
                            "vx_cmps": round(lvx * 100.0, 2),
                            "vy_cmps": round(lvy * 100.0, 2),
                            "speed_cmps": round(spd * 100.0, 2),
                            "yaw_rate_rps": round(yr_rps, 3),
                            "yaw_rate_dps": round(math.degrees(yr_rps), 1),
                            "roll_rate_dps": round(gx_dps, 1),
                            "pitch_rate_dps": round(gy_dps, 1),
                            "target_vx_mps": round(tvx, 4),
                            "target_vy_mps": round(tvy, 4),
                            "target_speed_mps": round(t_spd, 4),
                            "target_vx_cmps": round(tvx * 100.0, 2),
                            "target_vy_cmps": round(tvy * 100.0, 2),
                            "target_speed_cmps": round(t_spd * 100.0, 2),
                            "target_yaw_rps": round(tyaw_r, 3),
                            "target_yaw_dps": round(math.degrees(tyaw_r), 1),
                        },
                        "feet": [leg.snapshot() for leg in monitor.legs],
                        "peak_band_mm": PEAK_BAND_MM,
                        "foot_clear_mm": fc_mm,
                        "touch": tc,
                        "servo_deg": servo_deg,
                        "act_labels": list(ACT_LABELS),
                        "presets": self._telemetry["presets"],
                    }

                dt_target = env.dt / max(0.20, sim_speed)
                elapsed = time.perf_counter() - loop_start
                rem = dt_target - elapsed
                if rem > 0.001:
                    time.sleep(rem)
                prev_time = time.perf_counter()
                _ = prev_time
        finally:
            renderer.close()
            env.close()


def _make_handler(sim: ExactWebSimulator) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/state":
                self._send_json(HTTPStatus.OK, sim.get_state())
                return

            if path == "/sim_snapshot.jpg":
                jpg = sim.get_snapshot_jpeg()
                if jpg is None:
                    self._send_bytes(HTTPStatus.SERVICE_UNAVAILABLE, "text/plain", b"Warming renderer...")
                else:
                    self._send_bytes(HTTPStatus.OK, "image/jpeg", jpg)
                return

            if path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        seq, jpg = sim.wait_next_frame(last_seq, timeout=1.0)
                        if jpg is None or seq == last_seq:
                            continue
                        last_seq = seq
                        hdr = (
                            f"--FRAME\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(hdr)
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return

            rel = "index.html" if path == "/" else path.lstrip("/")
            fpath = (WEB_DIR / rel).resolve()
            try:
                fpath.relative_to(WEB_DIR.resolve())
            except ValueError:
                self._send_bytes(HTTPStatus.FORBIDDEN, "text/plain", b"Forbidden")
                return
            if not fpath.is_file():
                self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")
                return
            mime, _ = mimetypes.guess_type(str(fpath))
            self._send_bytes(HTTPStatus.OK, mime or "application/octet-stream", fpath.read_bytes())

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/control":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                clen = 0
            raw = self.rfile.read(max(0, min(clen, 1_048_576)))
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return
            state = sim.apply_control(body if isinstance(body, dict) else {})
            self._send_json(HTTPStatus.OK, state)

    return Handler


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    start_showcase: bool = False,
) -> tuple[ThreadingHTTPServer, ExactWebSimulator]:
    """Create and start background simulator + HTTP server (for interactive or test use)."""
    sim = ExactWebSimulator(start_showcase=start_showcase)
    sim.start()
    httpd = ThreadingHTTPServer((host, int(port)), _make_handler(sim))
    httpd.daemon_threads = True
    return httpd, sim


def run_web_studio(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
    start_showcase: bool = False,
    duration: float = 0.0,
) -> None:
    """Serve interactive Exact Hardcoded Control Studio with sliders + 3D stream."""
    httpd, sim = create_server(host=host, port=port, start_showcase=start_showcase)
    actual_port = httpd.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"[EXACT HARDCODED STUDIO] Serving interactive 3D sliders + speed telemetry at {url}")
    print("[EXACT HARDCODED STUDIO] Press Ctrl+C in this window to stop.")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        if duration > 0.0:
            srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            srv_thread.start()
            time.sleep(float(duration))
            httpd.shutdown()
        else:
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        sim.stop()
