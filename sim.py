"""Interactive 3D MuJoCo viewer & 17-subtrial evaluator for `exact_hardcoded/` (zero ML)."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAINER_ROOT = _REPO_ROOT / "kaggleTrainer"
if str(_TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINER_ROOT))

from exact_hardcoded.controller import DEFAULT_ACTION_SCALE, ExactIdealController
from exact_hardcoded.trajectories import FREQ_MIN_HZ, FREQ_MAX_HZ
from quadruped_sim.env import QuadrupedEnv, compute_max_possible_fitness
from quadruped_sim.tasks import FREQ_OMNI_EVAL_SUITE
from exact_hardcoded.gait_metrics import GaitMonitor, PEAK_BAND_M

LEG_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")


def _build_env(*, fast_eval: bool = False, analog: bool = False, seconds: float = 5.0) -> QuadrupedEnv:
    asc = DEFAULT_ACTION_SCALE.copy()
    return QuadrupedEnv(
        episode_seconds=seconds,
        obs_dim=32,
        discrete_cmd=not analog,
        full_stride_cmd=not analog,
        swing_peak_band_m=PEAK_BAND_M,
        gait_freq_range=(FREQ_MIN_HZ, FREQ_MAX_HZ),
        clearance_band=True,
        tiptoe_shaping=True,
        action_scale=asc,
        prior_track_weight=0.0,
        randomize=False,
        fast_eval=fast_eval,
    )


def benchmark_subtrials(
    subtrial_name: str | None = None,
    *,
    analog: bool = False,
    seconds: float = 5.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run deterministic 17-subtrial (or single-subtrial) evaluation on `QuadrupedEnv`."""
    env = _build_env(fast_eval=False, analog=analog, seconds=seconds)
    ctrl = ExactIdealController(action_scale=DEFAULT_ACTION_SCALE, ema_comp=True, discrete_cmd=not analog)
    max_fit = float(compute_max_possible_fitness(seconds, dt=0.02, task="omni")["max_fitness"])
    n_steps = max(1, int(round(seconds / 0.02)))

    suites = list(FREQ_OMNI_EVAL_SUITE)
    if subtrial_name is not None:
        suites = [sp for sp in suites if sp["id"] == subtrial_name]
        if not suites:
            valid = ", ".join(sp["id"] for sp in FREQ_OMNI_EVAL_SUITE)
            env.close()
            raise ValueError(f"Unknown subtrial {subtrial_name!r}. Valid IDs: {valid}")

    rows: list[dict[str, Any]] = []
    falls = 0
    gait_failures = 0
    monitor = GaitMonitor(env)
    env.physics_observer = monitor
    try:
        for sp in suites:
            monitor.reset()
            ctrl.reset()
            opts: dict[str, Any] = {"cmd": sp["cmd"]}
            if "gait_hz" in sp:
                opts["gait_hz"] = sp["gait_hz"]
            obs, _ = env.reset(options=opts)
            tot_r = 0.0
            steps = 0
            fell = False
            vxs, vys, yrs, tilts, drags = [], [], [], [], []
            for _ in range(n_steps):
                act = ctrl.activate(obs)
                obs, rew, term, trunc, info = env.step(act)
                tot_r += float(rew)
                steps += 1
                vxs.append(float(info["local_vx"]))
                vys.append(float(info["local_vy"]))
                yrs.append(float(info["world_yaw_rate"]))
                tilts.append(math.degrees(math.hypot(float(info["roll"]), float(info["pitch"]))))
                drags.append(float(info["foot_drag_mps"]))
                if term:
                    fell = True
                    break
                if trunc:
                    break
            monitor.finalize()
            cmd_t = sp["cmd"]
            moving = max(math.hypot(float(cmd_t[0]), float(cmd_t[1])), abs(float(cmd_t[2]))) > 0.05
            gsum = monitor.summary(moving=moving, fell=fell)
            if fell:
                falls += 1
            if not gsum["passes"]:
                gait_failures += 1
            fc_ss = env._arr_clear[min(50, steps // 3) : steps]
            t_ss = env._arr_touch[min(50, steps // 3) : steps]
            h_mid = max(1, len(fc_ss) // 2)
            pks = []
            for i in range(4):
                m1 = t_ss[:h_mid, i] < 0.5
                m2 = t_ss[h_mid:, i] < 0.5
                p1 = float(np.max(fc_ss[:h_mid, i][m1])) * 1e3 if np.any(m1) else 0.0
                p2 = float(np.max(fc_ss[h_mid:, i][m2])) if np.any(m2) else 0.0
                pks.append(round(min(p1, p2 * 1e3 if np.any(m2) else 0.0), 1))
            rows.append(
                {
                    "id": sp["id"],
                    "reward": float(tot_r),
                    "steps": steps,
                    "fell": fell,
                    "peaks_mm": pks,
                    "feet": gsum["legs"],
                    "gait_summary": gsum,
                    "mean_vx": float(np.mean(vxs)),
                    "mean_vy": float(np.mean(vys)),
                    "mean_yr": float(np.mean(yrs)),
                    "mean_tilt_deg": float(np.mean(tilts)),
                    "mean_drag": float(np.mean(drags)),
                }
            )
            if verbose:
                pk_rng = (
                    f"{gsum['peak_min_mm']:.1f}..{gsum['peak_max_mm']:.1f}mm"
                    if gsum["peak_min_mm"] is not None
                    else "planted"
                )
                slp_str = (
                    f"slip={gsum['slip_median_mm']:.2f}/{gsum['slip_worst_mm']:.2f}mm"
                    if gsum["slip_median_mm"] is not None
                    else "slip=-"
                )
                status = "FELL" if fell else ("PASS" if gsum["passes"] else f"FAIL(out={gsum['outside_band']},miss={gsum['missed_swings']})")
                print(
                    f"  {sp['id']:<11} rew={tot_r:+7.1f}/{max_fit:.0f} "
                    f"pks={pks} ev={pk_rng:<14} {slp_str:<18} "
                    f"v=({np.mean(vxs):+.3f},{np.mean(vys):+.3f},{np.mean(yrs):+.2f}) "
                    f"tilt={np.mean(tilts):4.2f}deg {status}"
                )

        if subtrial_name is None:
            mean_r = float(np.mean([r["reward"] for r in rows]))
            min_r = float(np.min([r["reward"] for r in rows]))
            comp = 0.5 * mean_r + 0.5 * min_r
        else:
            comp = rows[0]["reward"]
            mean_r = comp
            min_r = comp

        if verbose:
            print(
                f"\nCOMPOSITE = {comp:+.2f} / {max_fit:.2f} ({100.0 * comp / max_fit:.1f}%) "
                f"| MEAN = {mean_r:+.2f} | MIN = {min_r:+.2f} | FALLS = {falls}/{len(rows)} "
                f"| GAIT_PASS = {len(rows) - gait_failures}/{len(rows)}"
            )
    finally:
        env.close()

    return {
        "composite_fitness": comp,
        "mean_reward": mean_r,
        "min_reward": min_r,
        "max_possible_fitness": max_fit,
        "falls": falls,
        "gait_failures": gait_failures,
        "subtrials": rows,
    }


def _sleep_until(target_t: float) -> None:
    rem = target_t - time.perf_counter()
    if rem > 0.004:
        time.sleep(rem - 0.003)
    while time.perf_counter() < target_t:
        pass


class _ChaseCam:
    def __init__(self, distance: float = 0.65, elevation: float = -26.0, azimuth: float = 135.0) -> None:
        self.distance = distance
        self.elevation = elevation
        self.default_azimuth = azimuth
        self.follow_pos = True
        self._sx = 0.0
        self._sy = 0.0
        self._sz = 0.058

    def reset(self, cam: Any, x: float = 0.0, y: float = 0.0, z: float = 0.058) -> None:
        self._sx, self._sy, self._sz = float(x), float(y), float(z)
        cam.lookat[:] = [self._sx, self._sy, self._sz]
        cam.distance = self.distance
        cam.elevation = self.elevation
        cam.azimuth = self.default_azimuth

    def update(self, cam: Any, x: float, y: float, z: float) -> None:
        if not self.follow_pos:
            return
        nx = 0.85 * self._sx + 0.15 * float(x)
        ny = 0.85 * self._sy + 0.15 * float(y)
        nz = 0.85 * self._sz + 0.15 * float(z)
        cam.lookat[0] += nx - self._sx
        cam.lookat[1] += ny - self._sy
        cam.lookat[2] += nz - self._sz
        self._sx, self._sy, self._sz = nx, ny, nz


class _KeyboardState:
    def __init__(self, initial_hz: float = 2.0, initial_z: float = 0.0) -> None:
        self.held: set[int] = set()
        self.hz = float(np.clip(initial_hz, FREQ_MIN_HZ, FREQ_MAX_HZ))
        self.cmd_z = float(np.clip(initial_z, -1.0, 1.0))
        self.showcase_toggle = False
        self.reset_req = False
        self.stand_req = False
        self.follow_toggle = False
        self.center_req = False
        self.shadow_toggle = False

    def on_key(self, glfw_mod: Any, win: Any, key: int, action: int) -> None:
        if action == glfw_mod.PRESS:
            self.held.add(key)
            if key == glfw_mod.KEY_ESCAPE:
                glfw_mod.set_window_should_close(win, True)
            elif key in (glfw_mod.KEY_M, glfw_mod.KEY_TAB):
                self.showcase_toggle = True
            elif key in (glfw_mod.KEY_R, glfw_mod.KEY_BACKSPACE):
                self.reset_req = True
            elif key == glfw_mod.KEY_SPACE:
                self.stand_req = True
            elif key == glfw_mod.KEY_F:
                self.follow_toggle = True
            elif key == glfw_mod.KEY_C:
                self.center_req = True
            elif key == glfw_mod.KEY_V:
                self.shadow_toggle = True
            elif key == glfw_mod.KEY_X:
                self.cmd_z = 0.0
            elif key == glfw_mod.KEY_LEFT_BRACKET:
                self.hz = float(np.clip(round(self.hz - 0.15, 2), FREQ_MIN_HZ, FREQ_MAX_HZ))
            elif key == glfw_mod.KEY_RIGHT_BRACKET:
                self.hz = float(np.clip(round(self.hz + 0.15, 2), FREQ_MIN_HZ, FREQ_MAX_HZ))
        elif action == glfw_mod.RELEASE:
            self.held.discard(key)

    def poll_cmd(self, glfw_mod: Any, dt: float) -> tuple[float, float, float, float]:
        vx = (1.0 if glfw_mod.KEY_W in self.held else 0.0) - (1.0 if glfw_mod.KEY_S in self.held else 0.0)
        vy = (1.0 if glfw_mod.KEY_A in self.held else 0.0) - (1.0 if glfw_mod.KEY_D in self.held else 0.0)
        vyaw = (1.0 if glfw_mod.KEY_LEFT in self.held else 0.0) - (1.0 if glfw_mod.KEY_RIGHT in self.held else 0.0)
        dz = ((1.0 if (glfw_mod.KEY_E in self.held or glfw_mod.KEY_UP in self.held) else 0.0)
              - (1.0 if (glfw_mod.KEY_Q in self.held or glfw_mod.KEY_DOWN in self.held) else 0.0))
        if abs(dz) > 0.0:
            self.cmd_z = float(np.clip(self.cmd_z + dz * 1.1 * dt, -1.0, 1.0))
        lin = math.hypot(vx, vy)
        if lin > 1.0:
            vx /= lin
            vy /= lin
        return float(vx), float(vy), float(vyaw), float(self.cmd_z)


def run_viewer(
    *,
    subtrial_name: str | None = None,
    showcase: bool = False,
    hz: float = 2.0,
    z: float = 0.0,
    duration: float = 0.0,
    headless: bool = False,
) -> dict[str, Any]:
    """Run live 50 Hz closed-loop MuJoCo simulation in interactive 3D GLFW or headless mode."""
    env = _build_env(fast_eval=False)
    ctrl = ExactIdealController(action_scale=DEFAULT_ACTION_SCALE, ema_comp=True)
    suites = list(FREQ_OMNI_EVAL_SUITE)
    if subtrial_name is not None:
        matches = [i for i, sp in enumerate(suites) if sp["id"] == subtrial_name]
        if not matches:
            env.close()
            raise ValueError(f"Unknown subtrial {subtrial_name!r}")
        suite_idx = matches[0]
    else:
        suite_idx = 0

    def _reset_to(sp: dict[str, Any] | None = None, cmd_override: list[float] | None = None, hz_override: float | None = None) -> np.ndarray:
        ctrl.reset()
        if sp is not None:
            opts: dict[str, Any] = {"cmd": sp["cmd"]}
            if "gait_hz" in sp:
                opts["gait_hz"] = sp["gait_hz"]
        else:
            opts = {"cmd": cmd_override or [0.0, 0.0, 0.0, float(z)], "gait_hz": float(hz_override if hz_override is not None else hz)}
        obs, _ = env.reset(options=opts)
        return obs

    if showcase or subtrial_name is not None:
        obs = _reset_to(sp=suites[suite_idx])
        active_label = suites[suite_idx]["id"]
    else:
        obs = _reset_to(cmd_override=[0.0, 0.0, 0.0, float(z)], hz_override=hz)
        active_label = "MANUAL"

    if headless:
        max_steps = 250 if duration <= 0.0 else int(round(max(1.0, duration) / env.dt))
        tot_r = 0.0
        steps = 0
        try:
            for s in range(max_steps):
                if showcase and s > 0 and s % 250 == 0:
                    suite_idx = (suite_idx + 1) % len(suites)
                    obs = _reset_to(sp=suites[suite_idx])
                act = ctrl.activate(obs)
                obs, r, term, trunc, info = env.step(act)
                tot_r += float(r)
                steps += 1
                if term or (trunc and not showcase):
                    break
            return {"steps": steps, "reward": tot_r, "mode": active_label, "final_z": float(info["z"])}
        finally:
            env.close()

    import glfw
    import mujoco

    if not glfw.init():
        env.close()
        raise RuntimeError("Failed to initialize GLFW.")

    win = glfw.create_window(1280, 760, "Exact Hardcoded Ideal Locomotion (Zero ML)", None, None)
    if not win:
        glfw.terminate()
        env.close()
        raise RuntimeError("Failed to create GLFW window.")

    kbd = _KeyboardState(initial_hz=hz, initial_z=z)
    showcase_active = bool(showcase)
    if subtrial_name is not None and not showcase:
        showcase_active = False

    mouse_btn = {"left": False, "right": False, "lx": 0.0, "ly": 0.0}
    step_in_item = 0
    step_idx = 0

    try:
        glfw.make_context_current(win)
        glfw.swap_interval(1)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        chase = _ChaseCam()
        chase.reset(cam, 0.0, 0.0, 0.058)

        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[1] = 1
        opt.geomgroup[2] = 1
        opt.geomgroup[3] = 0
        scn = mujoco.MjvScene(env.model, maxgeom=2000)
        scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        con = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_150)

        glfw.set_key_callback(win, lambda w, k, _s, a, _m: kbd.on_key(glfw, w, k, a))

        def _on_mouse_btn(_w, btn, act, _m):
            pressed = act == glfw.PRESS
            if btn == glfw.MOUSE_BUTTON_LEFT:
                mouse_btn["left"] = pressed
            elif btn == glfw.MOUSE_BUTTON_RIGHT:
                mouse_btn["right"] = pressed
            x, y = glfw.get_cursor_pos(win)
            mouse_btn["lx"], mouse_btn["ly"] = x, y

        def _on_cursor(_w, x, y):
            dx, dy = x - mouse_btn["lx"], y - mouse_btn["ly"]
            mouse_btn["lx"], mouse_btn["ly"] = x, y
            if not (mouse_btn["left"] or mouse_btn["right"]):
                return
            _, h = glfw.get_window_size(win)
            h = max(1, h)
            act_m = mujoco.mjtMouse.mjMOUSE_ROTATE_H if mouse_btn["left"] else mujoco.mjtMouse.mjMOUSE_MOVE_H
            mujoco.mjv_moveCamera(env.model, act_m, dx / h, dy / h, scn, cam)

        glfw.set_mouse_button_callback(win, _on_mouse_btn)
        glfw.set_cursor_pos_callback(win, _on_cursor)
        glfw.set_scroll_callback(win, lambda _w, _xo, yo: mujoco.mjv_moveCamera(env.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yo, scn, cam))

        max_steps = None if duration <= 0.0 else int(round(max(1.0, duration) / env.dt))
        next_t = time.perf_counter()
        ep_reward = 0.0
        info: dict[str, Any] = {"x": 0.0, "y": 0.0, "z": 0.058, "local_vx": 0.0, "local_vy": 0.0, "world_yaw_rate": 0.0, "roll": 0.0, "pitch": 0.0, "foot_touch": [1.0]*4, "foot_clearance_mm": np.zeros(4), "gait_hz": hz}

        while not glfw.window_should_close(win):
            if max_steps is not None and step_idx >= max_steps:
                break
            now_t = time.perf_counter()
            if now_t > next_t + 0.10:
                next_t = now_t

            glfw.poll_events()
            vx_k, vy_k, vyaw_k, z_k = kbd.poll_cmd(glfw, env.dt)
            if kbd.stand_req:
                kbd.stand_req = False
                showcase_active = False
                kbd.held.clear()
                obs = _reset_to(cmd_override=[0.0, 0.0, 0.0, z_k], hz_override=kbd.hz)
                ep_reward = 0.0
            if kbd.showcase_toggle:
                kbd.showcase_toggle = False
                showcase_active = not showcase_active
                if showcase_active:
                    obs = _reset_to(sp=suites[suite_idx])
                    step_in_item = 0
                    ep_reward = 0.0
            if kbd.reset_req:
                kbd.reset_req = False
                obs = _reset_to(sp=suites[suite_idx] if showcase_active else None, cmd_override=[vx_k, vy_k, vyaw_k, z_k], hz_override=kbd.hz)
                chase.reset(cam, 0.0, 0.0, 0.058)
                step_in_item = 0
                ep_reward = 0.0
            if kbd.follow_toggle:
                kbd.follow_toggle = False
                chase.follow_pos = not chase.follow_pos
            if kbd.center_req:
                kbd.center_req = False
                chase.reset(cam, info["x"], info["y"], info["z"])
            if kbd.shadow_toggle:
                kbd.shadow_toggle = False
                scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0 if scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] else 1

            # Manual WASD interrupts showcase smoothly
            if showcase_active and (abs(vx_k) > 0.05 or abs(vy_k) > 0.05 or abs(vyaw_k) > 0.05):
                showcase_active = False
                active_label = "MANUAL"

            if not showcase_active and subtrial_name is None:
                env.set_command(vx_k, vy_k, vyaw_k, z=z_k, gait_hz=kbd.hz)
                obs = env._get_obs()
                active_label = "MANUAL"
            elif showcase_active:
                active_label = f"SHOWCASE {suite_idx + 1}/{len(suites)}: {suites[suite_idx]['id']}"

            act = ctrl.activate(obs)
            obs, rew, term, trunc, info = env.step(act)
            ep_reward += float(rew)
            step_in_item += 1
            step_idx += 1

            if term or (showcase_active and (trunc or step_in_item >= 250)):
                if showcase_active:
                    suite_idx = (suite_idx + 1) % len(suites)
                    obs = _reset_to(sp=suites[suite_idx])
                    step_in_item = 0
                    ep_reward = 0.0
                elif term:
                    obs = _reset_to(sp=suites[suite_idx] if subtrial_name else None, cmd_override=[vx_k, vy_k, vyaw_k, z_k], hz_override=kbd.hz)
                    step_in_item = 0
                    ep_reward = 0.0

            chase.update(cam, info["x"], info["y"], info["z"])
            fb_w, fb_h = glfw.get_framebuffer_size(win)
            viewport = mujoco.MjrRect(0, 0, max(1, fb_w), max(1, fb_h))
            mujoco.mjv_updateScene(env.model, env.data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
            mujoco.mjr_render(viewport, scn, con)

            fc = info["foot_clearance_mm"]
            tc = info["foot_touch"]
            ftag = " ".join(f"{nm}:{'ON' if t > 0.05 else f'{c:4.1f}'}" for nm, t, c in zip(LEG_NAMES, tc, fc))
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport,
                "EXACT HARDCODED IDEAL LOCOMOTION (ZERO ML | SENSOR-ONLY)\n"
                "WASD: Walk/Strafe | L/R Arrows: Yaw | Q/E (Up/Dn): Height | X: Zero Z\n"
                "[/]: Freq (0.6-2.0Hz) | M/Tab: Auto-Showcase | Space: Stand | F: Follow | C: Cam | R: Reset | Esc: Exit",
                "",
                con,
            )
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                viewport,
                f"MODE: {active_label}  R={ep_reward:+.1f}\n"
                f"z={info['z']*1e3:4.1f}mm  v=({info['local_vx']:+.2f},{info['local_vy']:+.2f})  "
                f"yr={info['world_yaw_rate']:+.2f}  hz={info['gait_hz']:.2f}  "
                f"tilt={math.degrees(math.hypot(info['roll'], info['pitch'])):3.1f}deg\n"
                f"FEET [{ftag}]",
                "",
                con,
            )
            glfw.swap_buffers(win)
            next_t += env.dt
            _sleep_until(next_t)
    finally:
        glfw.destroy_window(win)
        glfw.terminate()
        env.close()

    return {"steps": step_idx, "mode": active_label}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m exact_hardcoded",
        description="Zero-ML sensor-realistic ideal locomotion controller & interactive Web/3D studio.",
    )
    parser.add_argument("--web", action="store_true", help="Launch interactive Web Control Studio with sliders & 3D stream (default).")
    parser.add_argument("--glfw", action="store_true", help="Launch native GLFW desktop window instead of Web Control Studio.")
    parser.add_argument("--port", type=int, default=8785, help="Port for Web Control Studio (default: 8785).")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host for Web Control Studio (default: 127.0.0.1).")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open browser in Web Control Studio.")
    parser.add_argument("--benchmark", action="store_true", help="Evaluate all 17 FREQ_OMNI_EVAL_SUITE subtrials and print composite fitness.")
    parser.add_argument("--analog", action="store_true", help="Run benchmark in analog continuous-throttle mode (discrete_cmd=False).")
    parser.add_argument("--subtrial", type=str, default=None, help="Specific subtrial id (e.g. fwd, fwd_slow, sit, tall, stand, left, cw).")
    parser.add_argument("--showcase", action="store_true", help="Cycle through all 17 evaluation subtrials continuously in 3D.")
    parser.add_argument("--hz", type=float, default=2.0, help="Initial gait frequency Hz [0.6..2.0] in manual mode.")
    parser.add_argument("--z", type=float, default=0.0, help="Initial height command [-1.0..1.0] in manual mode.")
    parser.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0 = open until closed).")
    parser.add_argument("--headless", action="store_true", help="Run simulation without opening GLFW window.")
    args = parser.parse_args(argv)

    if args.benchmark:
        benchmark_subtrials(subtrial_name=args.subtrial, analog=bool(args.analog), verbose=True)
        return 0

    use_web = bool(args.web) or (not args.glfw and not args.headless and args.subtrial is None)
    if use_web and not args.glfw:
        from exact_hardcoded.web_studio import run_web_studio

        run_web_studio(
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            start_showcase=bool(args.showcase),
            duration=args.duration,
        )
        return 0

    run_viewer(
        subtrial_name=args.subtrial,
        showcase=args.showcase,
        hz=args.hz,
        z=args.z,
        duration=args.duration,
        headless=args.headless,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
