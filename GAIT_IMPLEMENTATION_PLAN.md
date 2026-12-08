# Analog walking and turning on level ground

## What the robot should do

With body height and direction held constant, pushing the stick farther should increase progress in the commanded direction. At full forward throttle, the first performance goal is to beat the measured 10.1 cm/s baseline **while meeting the foot requirements**. For pure rotation, pushing the yaw stick farther should increase the angular speed in the requested direction while keeping the body near its starting point. Compare distance or angle over equal time intervals.

Use 0.60–2.00 Hz for moving gaits. The existing Web Studio selects cadence independently of stick deflection. Keep that behavior so the operator can use short, slow steps at a selected cadence. Full stick requests the highest speed available for that direction, cadence and height. The attainable speed can differ between forward walking, strafing and turning.

For every completed swing of every leg, use **10–25 mm measured peak clearance**, aiming for **20 mm**. During stance, the loaded foot should stay planted. At rest, sitting or holding a pose, all feet may stay down. Walking at a low or tall body height is still walking and must meet both foot requirements.

## Why the existing settings need work

These are simulated full-forward results at 2 Hz. Measurements cover the final four seconds of five-second runs. The peak ranges summarize per-foot maxima in cycle-length windows. The contact metric averages horizontal foot-site speed while the touch sensor is active.

| Stride scale | Lift scale | Forward speed | Peak lift range | Mean foot speed in contact |
|---:|---:|---:|---:|---:|
| 1.0 | 1.0 | 10.1 cm/s | 10.1–21.8 mm | 14.4 mm/s |
| 1.2 | 1.0 | 11.4 cm/s | 6.8–25.6 mm | 15.5 mm/s |
| 1.6 | 1.0 | 12.6 cm/s | 5.8–25.6 mm | 19.4 mm/s |

The 1.2 setting demonstrates enough speed for an initial trial, but at least one leg undershoots the proposed clearance floor and another exceeds the ceiling. A global lift increase would also raise the command for the leg that already overshoots. The baseline window measurements likewise leave open whether every individual swing passes.

## 1. Measure each swing and stance before changing the trajectory

**Files:** `sim.py` (`benchmark_subtrials`), `web_studio.py`. Put the shared measurement logic in one place so the benchmark and studio report the same result.

1. For FL, FR, RL and RR, record the gait phase, foot clearance, horizontal foot position, touch signal and simulation time at each observation. The environment already computes clearance from foot-site height above a 7.5 mm reference and uses a touch threshold of 0.05. Use the same geometry and units for comparisons. Use world positions only for evaluation. The controller can keep its existing 32-value onboard observation.
2. Track each leg's expected swing from the trajectory phase and its measured liftoff and touchdown from the touch signal. Save the highest measured clearance between liftoff and touchdown. Flag an expected swing with no liftoff, a foot that stays airborne through its next expected stance, or repeated ground contact during a swing. Merge brief sensor chatter only after measuring its duration and retain the raw transitions for inspection. Exclude incomplete boundary events from peak statistics and report their count.
3. For each continuous loaded stance, sum the horizontal distance between consecutive samples while both samples are in contact. Report millimeters per stance for each leg, including the median, 95th percentile and worst event. Summing distances catches a foot that slides out and back. Also record duration and contact force so a brief touchdown and a sustained loaded slide can be distinguished.
4. Foot-site motion is a proxy for sole slip. A rounded foot can roll while its site moves. For a wear assessment, use MuJoCo contact-point tangential speed relative to the floor, integrated over loaded contact, preferably at physics-substep resolution. Validate the measurement on a planted foot and on a deliberately translated test contact. Use that baseline plus hardware measurement resolution to set an explicit slip tolerance. Until then report measured slip in millimeters and leave the wear criterion unverified.
5. Add these results beside the existing reward and half-window peak summaries. Record missed swings and falls as failures even if other legs produce good peaks. Keep startup, stopping and reversals visible in their own results.

## 2. Keep throttle proportional through the whole input path

**Files:** `web/app.js`, `web_studio.py`, `controller.py`, `trajectories.py`, `sim.py`.

- The Web Studio already defaults to analog commands. Its environment now uses `discrete_cmd=False` and `full_stride_cmd=False`. Preserve stick magnitude through `ExactIdealController.activate` and `target_command_velocities`. Keep the existing radial limit for diagonal input and preserve the sign of yaw. Retain the existing rest deadband and test just above and below it.
- For a physical gamepad connected to the Studio computer, add an input adapter in `web/app.js` that reads the selected gamepad axes, calibrates center and axis signs, and sends normalized forward, lateral and yaw values through the same command endpoint as the sliders. Confirm the axis mapping on the actual controller. On disconnect, send zero motion. For an onboard receiver, implement that mapping at the receiver instead. The hardware interface is still to be selected.
- Exercise analog mode explicitly in the benchmark. `sim._build_env` currently uses discrete commands and the benchmark controller defaults to discrete mode. Construct the analog environment and controller with matching settings for fractional-throttle tests. Retain the existing discrete suite as a regression check. Verify both target speed and measured speed at each throttle.

## 3. Correct clearance and stance timing, then increase stride

**Files:** `trajectories.py` (`evaluate_ideal_walk_pose`, `solve_body_ik_exact`), `controller.py` (`activate` and servo precompensation).

1. Start at default stride, neutral height and 2 Hz. For each leg, compare requested foot height, achievable height from the limited IK target, measured height, and contact timing over the same swing. Record when joint limits, per-step servo limits or action bounds clip the command. This identifies whether the shortfall originates in the foot path, joint reach, or actuator tracking.
2. Tune the existing front and rear lift terms separately using the measured error from 20 mm. Check the lateral correction for both strafe signs and the yaw correction for both turn signs. Calibrate crawl and trot independently, especially just below and at the 0.80 Hz switch. Add leg-specific correction only where repeated measurements show a consistent residual. Keep 10–25 mm as a limit on the **measured** swing peak. The commanded IK amplitude can differ.
3. Inspect horizontal foot motion at first contact and just before liftoff. During a steady stance, the intended foot velocity relative to the body must cancel body translation and the local velocity from yaw. For a leg at body coordinates `(x, y)`, the planar stance target is approximately `(-vx + yaw_rate*y, -vy - yaw_rate*x)` in body axes. Compare it with the current stance sweep. Adjust stance duration, touchdown retraction and phase lead where the foot lands moving across the floor or begins its forward swing while still loaded.
4. Increase stride in small increments at fixed cadence. At 2 Hz, 10.1 cm/s corresponds to about 50.5 mm of body advance per gait cycle. A first trial goal of 11 cm/s needs about 55 mm per cycle. Measure actual body advance and the extra slip at each increment. Reject settings where speed rises through sliding or where a leg loses clearance. Preserve joint limits throughout.
5. Repeat for backward, lateral, diagonal, yaw and mixed commands at low, neutral and tall walking heights. If a direction or height runs out of leg reach, reduce its maximum requested stride or yaw rate and retest. Publish the highest passing speed for that condition. No single stride or lift multiplier has been verified for the whole range.

## 4. Make the display and scoring match the requirement

**Files:** `web_studio.py`, `web/app.js`, `web/index.html`, `web/style.css`, `README.md`.

Display current clearance and the last completed swing peak separately for each leg. Draw the 10–25 mm band and 20 mm target on the peak display. A planted foot at zero clearance is normal. Add loaded slip in mm per stance and mark missing swings explicitly. Keep target and measured linear speed in cm/s and angular speed in degrees/s.

The shared simulator in `../kaggleTrainer/quadruped_sim/env.py` has its own clearance reward thresholds, including a 15 mm minimum. Keep the exact-controller acceptance thresholds in one configuration used by its benchmark and Studio. If reward shaping is used to select parameters, pass the exact-controller band explicitly into the environment and audit the reward branches that use module constants directly. Preserve existing defaults for other trainer users. Report speed, clearance and slip separately from aggregate reward.

## 5. Verify the operating range

| Test dimension | Proposed coverage |
|---|---|
| Cadence | Sweep 0.60–2.00 Hz in 0.05 Hz steps. Add 0.79 and 0.81 Hz around the gait switch. |
| Analog input | Rest, just below and above deadband, then 25%, 50%, 75% and 100% magnitude. |
| Direction | Forward, backward, both strafes, four diagonals, both pure turns and combined translation with both yaw signs. |
| Height | Neutral, the existing low and tall walking presets, and the supported moving-height limits. |
| Transitions | Start, stop, reverse, change turn direction, change cadence across 0.80 Hz and release the stick. |
| Duration | As an initial protocol, collect at least ten complete steady cycles per case after settling. At 0.6 Hz these cycles alone take about 16.7 seconds. Retain transient measurements separately. |

For translation, record signed progress along the commanded direction, sideways drift and body heading. For pure turns, record signed angular speed, accumulated angle and unwanted translation. For combined commands, report both components. At fixed direction and height verify that increasing throttle produces increasing steady speed within measurement repeatability. At fixed throttle, compare cadence settings over equal time windows. Report any plateau or reversal. A finite sweep supports claims for the sampled conditions.

Run the existing regression commands from the **Quadruped repository root**:

```powershell
py -3.13 -m unittest exact_hardcoded.test_exact_hardcoded
py -3.13 -m exact_hardcoded --benchmark
```

Add automated cases in `test_exact_hardcoded.py` for event measurement, missing swings, cadence clamping, fractional translation and yaw, and signed progress. Run the longer analog sweep separately and save the failing leg, command, cadence, height and event for each failure.

**Completion criterion:** publish the fastest tested forward setting above 10.1 cm/s that passes every measured swing, the agreed loaded-slip tolerance and the stability checks. Publish equivalent measured limits for other directions and turns. Verify the selected settings on the physical robot with the intended floor and foot material, using a scale in the camera view to measure planted-foot movement. Until those measurements exist, 12.6 cm/s is a demonstrated simulation speed and the maximum wear-compatible speed remains open.
