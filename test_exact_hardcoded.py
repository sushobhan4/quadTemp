"""Comprehensive zero-ML, hardware-safety, and benchmark tests for `exact_hardcoded`."""

from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
import threading
import time
import unittest
from urllib.request import Request, urlopen

import numpy as np

from exact_hardcoded import ExactIdealController, benchmark_subtrials
from exact_hardcoded.controller import DEFAULT_ACTION_SCALE
from exact_hardcoded.gait_metrics import GaitMonitor, LegEvents, PEAK_BAND_MM
from exact_hardcoded.sim import _build_env, run_viewer
from exact_hardcoded.trajectories import evaluate_ideal_walk_pose, target_command_velocities
from hardcoded.robot_spec import (
    COXA_SIDEWAYS_RAD,
    SERVO_JOINT_HIGH,
    SERVO_JOINT_LOW,
    STAND_CTRL_RAD,
)
from kaggleTrainer.quadruped_sim.env import QuadrupedEnv


class ExactHardcodedZeroMLTest(unittest.TestCase):
    def test_no_machine_learning_dependencies_in_package(self):
        pkg_dir = Path(__file__).resolve().parent
        for py_file in pkg_dir.glob("*.py"):
            if py_file.name.startswith("test_"):
                continue
            txt = py_file.read_text(encoding="utf-8")
            for token in (
                "import torch",
                "import neat",
                "import gymnasium",
                "sklearn",
                "tensorflow",
                "import jax",
                "pickle.load",
                ".pkl",
                ".pt",
                ".qnn",
            ):
                self.assertNotIn(token, txt, f"Found learning/checkpoint reference {token!r} in {py_file.name}")

        # Verify controller + trajectories import zero ML or gym libraries in an isolated Python process
        check_code = (
            "import sys; "
            "from exact_hardcoded.controller import ExactIdealController; "
            "ExactIdealController(); "
            "bad = [m for m in ('torch','neat','gymnasium','sklearn','tensorflow','jax') "
            "if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
            "assert not bad, bad"
        )
        proc = subprocess.run(
            [sys.executable, "-c", check_code],
            cwd=str(pkg_dir.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Unexpected ML import in controller: {proc.stderr}")


class ExactHardcodedSensorContractTest(unittest.TestCase):
    def test_sensor_only_determinism_and_action_bounds(self):
        ctrl = ExactIdealController()
        self.assertEqual(ctrl.obs_dim, 32)

        obs_seq = []
        rng = np.random.default_rng(42)
        for step in range(40):
            obs = np.zeros(32, dtype=np.float64)
            obs[0] = 1.0  # forward cmd
            obs[3] = 0.03 * np.sin(step * 0.15)  # roll
            obs[4] = -0.02 * np.cos(step * 0.15)  # pitch
            obs[5:8] = rng.normal(0.0, 0.05, size=3)
            phase = (step * 0.08) % (2.0 * np.pi)
            obs[8] = np.sin(phase)
            obs[9] = np.cos(phase)
            obs[10:22] = rng.uniform(-0.3, 0.3, size=12)
            obs[30] = 0.0
            obs[31] = 1.0  # maximum cadence (2 Hz)
            obs_seq.append(obs)

        ctrl.reset()
        run_a = [ctrl.activate(obs).copy() for obs in obs_seq]
        ctrl.reset()
        run_b = [ctrl.activate(obs).copy() for obs in obs_seq]

        for act_a, act_b in zip(run_a, run_b):
            self.assertEqual(act_a.shape, (12,))
            self.assertTrue(np.all(np.isfinite(act_a)))
            self.assertTrue(np.all(act_a >= -1.0 - 1e-12))
            self.assertTrue(np.all(act_a <= 1.0 + 1e-12))
            np.testing.assert_array_equal(act_a, act_b)


class ExactHardcodedHardwareSafetyTest(unittest.TestCase):
    def test_sg90_limits_and_coxa_mutual_exclusion_across_modes(self):
        env = QuadrupedEnv(
            episode_seconds=5.0,
            obs_dim=32,
            discrete_cmd=True,
            gait_freq_range=(0.6, 2.0),
            clearance_band=True,
            tiptoe_shaping=True,
            action_scale=DEFAULT_ACTION_SCALE.copy(),
            prior_track_weight=0.0,
            randomize=False,
            fast_eval=False,
        )
        ctrl = ExactIdealController(
            action_scale=env.ACTION_SCALE,
            ema_comp=True,
            discrete_cmd=True,
        )

        np.testing.assert_allclose(DEFAULT_ACTION_SCALE, env.ACTION_SCALE, atol=1e-9)

        test_cases = (
            (0.0, 0.0, 0.0, 0.0, 2.0),    # stand
            (0.0, 0.0, 0.0, 1.0, 2.0),    # tall
            (0.0, 0.0, 0.0, -1.0, 2.0),   # sit
            (1.0, 0.0, 0.0, 0.0, 0.60),   # fwd_slow
            (1.0, 0.0, 0.0, 0.0, 2.00),   # fwd
            (1.0, 0.0, 0.0, 0.0, 3.50),   # fwd_fast
            (0.0, 1.0, 0.0, 0.0, 2.00),   # left
            (0.0, 0.0, 1.0, 0.0, 2.00),   # ccw
        )
        try:
            for dvx, dvy, dyaw, cz, hz in test_cases:
                obs, _ = env.reset(options={"cmd": (dvx, dvy, dyaw, cz), "gait_hz": hz})
                ctrl.reset()
                for step in range(90):
                    action = ctrl.activate(obs)
                    obs, _rew, term, trunc, _info = env.step(action)
                    q = env.data.qpos[7:19]
                    self.assertFalse(term, f"Fell at step {step} for {(dvx, dvy, dyaw, cz, hz)}")
                    self.assertTrue(
                        np.all(q >= SERVO_JOINT_LOW - 0.05),
                        f"Joint below SG90 low for {(dvx, dvy, dyaw, cz, hz)}: {q}",
                    )
                    self.assertTrue(
                        np.all(q <= SERVO_JOINT_HIGH + 0.05),
                        f"Joint above SG90 high for {(dvx, dvy, dyaw, cz, hz)}: {q}",
                    )
                    # Coxa mutual exclusion on left (FL & RL) and right (FR & RR)
                    self.assertFalse(q[0] > COXA_SIDEWAYS_RAD + 1e-4 and q[6] < -COXA_SIDEWAYS_RAD - 1e-4)
                    self.assertFalse(q[3] < -COXA_SIDEWAYS_RAD - 1e-4 and q[9] > COXA_SIDEWAYS_RAD + 1e-4)
                    if trunc:
                        break

            # Verify stand target stays close to hardware STAND_CTRL_RAD
            obs, _ = env.reset(options={"cmd": (0.0, 0.0, 0.0, 0.0), "gait_hz": 2.0})
            ctrl.reset()
            for _ in range(40):
                obs, *_ = env.step(ctrl.activate(obs))
            self.assertLess(float(np.max(np.abs(env.data.qpos[7:19] - STAND_CTRL_RAD))), 0.08)
        finally:
            env.close()


class ExactHardcodedSuiteAndViewerTest(unittest.TestCase):
    def test_headless_showcase_runs_cleanly(self):
        out = run_viewer(showcase=True, duration=2.0, headless=True)
        self.assertGreaterEqual(out["steps"], 100)
        self.assertGreater(out["final_z"], 0.020)

    def test_full_17_subtrial_benchmark_meets_targets(self):
        summary = benchmark_subtrials(verbose=False)
        by_id = {row["id"]: row for row in summary["subtrials"]}

        self.assertEqual(len(by_id), 17)
        self.assertEqual(summary["falls"], 0)
        self.assertGreaterEqual(by_id["stand"]["reward"], 1800.0)
        self.assertGreaterEqual(by_id["tall"]["reward"], 1700.0)
        self.assertGreaterEqual(by_id["sit"]["reward"], 1600.0)
        self.assertGreaterEqual(by_id["fwd_slow"]["reward"], 900.0)
        self.assertGreaterEqual(by_id["fwd"]["reward"], 250.0)
        self.assertGreaterEqual(summary["mean_reward"], 300.0)
        self.assertGreater(summary["composite_fitness"], -600.0)


class ExactHardcodedWebStudioTest(unittest.TestCase):
    def test_analog_throttle_and_tuning_sliders_modulate_actions(self):
        ctrl = ExactIdealController(discrete_cmd=False)
        obs_half = np.zeros(32, dtype=np.float64)
        obs_half[0] = 0.40
        obs_half[8] = 0.8
        obs_half[9] = 0.6
        obs_half[31] = 0.0

        obs_full = obs_half.copy()
        obs_full[0] = 1.00

        ctrl.reset()
        a_half = ctrl.activate(obs_half)
        ctrl.reset()
        a_full = ctrl.activate(obs_full)
        self.assertGreater(float(np.linalg.norm(a_full - a_half)), 0.05)

        ctrl.reset()
        ctrl.set_tuning(lift_scale=1.5, stride_scale=1.4, pitch_trim_deg=4.0, imu_gain=1.3)
        a_tuned = ctrl.activate(obs_full)
        self.assertGreater(float(np.linalg.norm(a_tuned - a_full)), 0.05)
        ctrl.reset_tuning()

    def test_web_studio_serves_ui_sliders_and_live_speed_telemetry(self):
        from exact_hardcoded.web_studio import create_server

        httpd, sim = create_server(host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        srv = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv.start()
        try:
            # Wait for initial MuJoCo OpenGL Renderer warmup & first JPEG tick (up to 10s)
            for _ in range(200):
                try:
                    with urlopen(f"{base}/sim_snapshot.jpg", timeout=2.0) as r:
                        jpg = r.read()
                    if jpg.startswith(b"\xff\xd8"):
                        break
                except Exception:
                    pass
                time.sleep(0.05)

            with urlopen(f"{base}/", timeout=2.0) as r:
                html = r.read().decode("utf-8")
            self.assertIn("Exact Hardcoded Control Studio", html)
            self.assertIn('id="rng-hz"', html)
            self.assertIn('id="m-yr"', html)
            self.assertIn("10–25 mm band", html)
            self.assertIn("20 mm target", html)
            for gid in ("sel-gamepad", "btn-gp-cal", "chk-gp-enable", "cur-fl", "peak-fl", "slip-fl", "miss-fl"):
                self.assertIn(f'id="{gid}"', html)

            with urlopen(f"{base}/app.js", timeout=2.0) as r:
                app_js = r.read().decode("utf-8")
            for gp_tok in ("gamepadconnected", "gamepaddisconnected", "getGamepads", "zeroCommandFromGamepad"):
                self.assertIn(gp_tok, app_js)

            with urlopen(f"{base}/sim_snapshot.jpg", timeout=2.0) as r:
                jpg = r.read()
            self.assertTrue(jpg.startswith(b"\xff\xd8"))

            # Update gait frequency, velocity command, and tuning sliders via /api/control
            req = Request(
                f"{base}/api/control",
                data=json.dumps({
                    "cmd": {"vx": 0.8, "vy": 0.0, "yaw": 0.7, "z": 0.15, "gait_hz": 2.4},
                    "tuning": {"lift_scale": 1.25, "stride_scale": 1.15, "com_bx_mm": 2.0},
                    "bump": "yaw_pos",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=2.0) as r:
                st = json.loads(r.read().decode("utf-8"))

            self.assertAlmostEqual(st["cmd"]["gait_hz"], 2.0, places=2)
            self.assertAlmostEqual(st["cmd"]["vx"], 0.8, places=2)
            self.assertAlmostEqual(st["cmd"]["yaw"], 0.7, places=2)
            self.assertAlmostEqual(st["tuning"]["lift_scale"], 1.25, places=2)

            time.sleep(0.45)
            with urlopen(f"{base}/api/state", timeout=2.0) as r:
                st2 = json.loads(r.read().decode("utf-8"))
            tr = st2["trunk"]
            for key in (
                "vx_mps", "vy_mps", "speed_mps", "vx_cmps", "vy_cmps", "speed_cmps",
                "yaw_rate_rps", "yaw_rate_dps", "target_vx_mps", "target_vx_cmps",
                "target_yaw_rps", "target_yaw_dps",
            ):
                self.assertIn(key, tr)
            self.assertEqual(st2.get("peak_band_mm"), list(PEAK_BAND_MM))
            self.assertEqual(len(st2.get("feet", [])), 4)
            for leg_stat in st2["feet"]:
                for fk in ("peak_mm", "slip_mm", "missed", "chatter_count", "swings", "stances"):
                    self.assertIn(fk, leg_stat)
            self.assertGreater(abs(tr["yaw_rate_rps"]) + tr["speed_mps"], 0.01)
            self.assertGreaterEqual(len(st2.get("history", [])), 5)
        finally:
            httpd.shutdown()
            httpd.server_close()
            sim.stop()


class ExactHardcodedGaitMetricsAndAnalogTest(unittest.TestCase):
    def test_leg_events_peak_band_chatter_missing_and_boundary(self):
        leg = LegEvents(retain=True)
        dt = 0.002

        # Initial incomplete stance at start (boundary event excluded), then brief 12 ms chatter unload inside stance,
        # then one completed 18 mm swing (in band), then completed loaded stance with 2.0 mm slip,
        # then one out-of-band 7 mm swing, then incomplete trailing stance (excluded by close_boundary).
        t = 0.0
        # 1) Start boundary stance (40 ms)
        for i in range(20):
            leg.sample(t, dt, 0.1 + 0.002 * i, True, 0.0, 0.0, 1.0, foot_xy=(0.0, 0.0))
            t += dt
        # 2) Valid swing #1 reaching 18 mm (60 ms)
        for i in range(30):
            pk = 18.0 * np.sin(np.pi * (i + 0.5) / 30.0)
            leg.sample(t, dt, 0.4 + 0.004 * i, False, float(pk), 0.0, 0.0, foot_xy=(0.01, 0.0))
            t += dt
        # 3) Loaded stance with a 12 ms (6 step) contact-spring chatter drop inside it, total 2.0 mm slip
        for i in range(35):
            loaded = not (12 <= i < 18)  # 6 * 2 ms = 12 ms <= CHATTER_MAX_S (18.5 ms)
            x = (0.002 * i / 35.0)
            slip = 2.0 / 29.0 if loaded else 0.0
            leg.sample(t, dt, 0.7 + 0.004 * i, loaded, 0.0 if loaded else 0.2, slip, 1.0 if loaded else 0.0, foot_xy=(x, 0.0))
            t += dt
        # 4) Out-of-band swing #2 reaching 7 mm (40 ms)
        for i in range(20):
            pk = 7.0 * np.sin(np.pi * (i + 0.5) / 20.0)
            leg.sample(t, dt, 0.3 + 0.004 * i, False, float(pk), 0.0, 0.0, foot_xy=(0.02, 0.0))
            t += dt
        # 5) Trailing boundary stance (30 ms) closed at boundary
        for i in range(15):
            leg.sample(t, dt, 0.8 + 0.004 * i, True, 0.0, 0.0, 1.0, foot_xy=(0.02, 0.0))
            t += dt
        leg.close_boundary()

        snap = leg.snapshot()
        self.assertEqual(snap["swings"], 2)
        self.assertEqual(snap["stances"], 1)
        self.assertEqual(snap["outside"], 1)
        self.assertGreaterEqual(snap["chatter_count"], 1)
        self.assertLessEqual(snap["chatter_max_ms"], 18.5)
        self.assertGreaterEqual(snap["raw_transitions"], 2)
        self.assertGreaterEqual(snap["boundary_events"], 2)
        self.assertAlmostEqual(snap["slip_worst_mm"], 2.0, delta=0.25)
        self.assertGreater(snap["site_slide_worst_mm"], 1.0)
        self.assertTrue(len(leg.raw_transitions or []) >= 2)

        # Missing swing check: full wrapped cycle while always planted
        miss_leg = LegEvents()
        for cycle in range(3):
            for k in range(20):
                miss_leg.sample(t, dt, k / 20.0, True, 0.0, 0.0, 1.0, foot_xy=(0.0, 0.0))
                t += dt
        self.assertGreaterEqual(miss_leg.missed, 1)

        # Missing stance check: full wrapped cycle while always airborne
        air_leg = LegEvents()
        for cycle in range(3):
            for k in range(20):
                air_leg.sample(t, dt, k / 20.0, False, 16.0, 0.0, 0.0, foot_xy=(0.0, 0.0))
                t += dt
        self.assertGreaterEqual(air_leg.no_stance, 1)

    def test_planted_vs_slipping_contact_measurement_in_mujoco(self):
        # Verify stationary standing measures near-zero slip & zero misses; walking measures real swings & bounded slip
        env = _build_env(analog=True)
        try:
            ctrl = ExactIdealController(action_scale=DEFAULT_ACTION_SCALE, ema_comp=True, discrete_cmd=False)
            mon = GaitMonitor(env)
            env.physics_observer = mon
            obs, _ = env.reset(seed=7000, options={"cmd": [0.0, 0.0, 0.0, 0.0], "gait_hz": 0.0})
            for _ in range(150):
                act = ctrl.activate(obs)
                obs, _, _, _, _ = env.step(act)
            mon.finalize()
            stand_sum = mon.summary(moving=False, fell=False)
            self.assertEqual(stand_sum["total_swings"], 0)
        finally:
            env.close()

        env2 = _build_env(analog=True)
        try:
            ctrl2 = ExactIdealController(action_scale=DEFAULT_ACTION_SCALE, ema_comp=True, discrete_cmd=False)
            mon2 = GaitMonitor(env2)
            env2.physics_observer = mon2
            obs, _ = env2.reset(seed=7000, options={"cmd": [1.0, 0.0, 0.0, 0.0], "gait_hz": 1.6})
            for _ in range(300):
                act = ctrl2.activate(obs)
                obs, _, term, trunc, _ = env2.step(act)
                if term or trunc:
                    break
            mon2.finalize()
            fwd_sum = mon2.summary(moving=True, fell=False)
            self.assertGreater(fwd_sum["total_swings"], 0)
            self.assertEqual(fwd_sum["missed_swings"], 0)
            self.assertIsNotNone(fwd_sum["slip_median_mm"])
        finally:
            env2.close()

    def test_cadence_clamping_and_proportional_analog_commands(self):
        # Cadence clamped to [0.60, 2.00] Hz in gait trajectory evaluation
        q_low = evaluate_ideal_walk_pose(0.42, 1.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0, walk_elapsed_s=1.0)
        q_060 = evaluate_ideal_walk_pose(0.42, 1.0, 0.0, 0.0, 0.0, 0.0, 0.60, 0.0, 0.0, walk_elapsed_s=1.0)
        q_hi = evaluate_ideal_walk_pose(0.42, 1.0, 0.0, 0.0, 0.0, 0.0, 3.00, 0.0, 0.0, walk_elapsed_s=1.0)
        q_200 = evaluate_ideal_walk_pose(0.42, 1.0, 0.0, 0.0, 0.0, 0.0, 2.00, 0.0, 0.0, walk_elapsed_s=1.0)
        np.testing.assert_allclose(q_low, q_060, atol=1e-6)
        np.testing.assert_allclose(q_hi, q_200, atol=1e-6)

        # Analog proportional scaling (0.25, 0.50, 1.00) preserves exact linearity vs quantized +/-1
        t25 = target_command_velocities(0.25, 0.0, 0.0, 1.50)
        t50 = target_command_velocities(0.50, 0.0, 0.0, 1.50)
        t100 = target_command_velocities(1.00, 0.0, 0.0, 1.50)
        self.assertAlmostEqual(t50[0], 2.0 * t25[0], places=6)
        self.assertAlmostEqual(t100[0], 2.0 * t50[0], places=6)

        y25 = target_command_velocities(0.0, 0.0, -0.25, 1.50)
        y50 = target_command_velocities(0.0, 0.0, -0.50, 1.50)
        y100 = target_command_velocities(0.0, 0.0, -1.00, 1.50)
        self.assertAlmostEqual(y50[2], 2.0 * y25[2], places=6)
        self.assertAlmostEqual(y100[2], 2.0 * y50[2], places=6)

        # Closed-loop fractional throttle vs full throttle forward progress in MuJoCo
        speeds = []
        for vx_cmd in (-0.60, 0.25, 0.75):
            env = _build_env(analog=True)
            try:
                ctrl = ExactIdealController(action_scale=DEFAULT_ACTION_SCALE, ema_comp=True, discrete_cmd=False)
                obs, _ = env.reset(seed=7100, options={"cmd": [float(vx_cmd), 0.0, 0.0, 0.0], "gait_hz": 1.40})
                vxs = []
                for step_i in range(250):
                    act = ctrl.activate(obs)
                    obs, _, term, trunc, info = env.step(act)
                    if step_i >= 100:
                        vxs.append(float(info["local_vx"]))
                    if term or trunc:
                        break
                speeds.append(float(np.mean(vxs)))
            finally:
                env.close()
        self.assertLess(speeds[0], -0.02)
        self.assertGreater(speeds[1], 0.008)
        self.assertGreater(speeds[2], speeds[1] + 0.015)


if __name__ == "__main__":
    unittest.main()
