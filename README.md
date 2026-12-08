# `exact_hardcoded` — Zero-ML Sensor-Realistic Ideal Quadruped Control Studio

Pure analytical IK + IMU closed-loop locomotion controller (zero neural networks, zero machine learning, zero GPS/world-position cheating) reading only `QuadrupedEnv`'s 32-dim onboard `obs` vector.

## Quick Start

```powershell
# Launch interactive Web Control Studio (http://127.0.0.1:8785) with ALL sliders,
# Gait Frequency controller (0.60–2.00 Hz), and live linear/angular speed telemetry:
start_exact_hardcoded.bat

# Or via Python 3.13:
py -3.13 -m exact_hardcoded                         # Web Control Studio (port 8785)
py -3.13 -m exact_hardcoded --web --showcase        # Web Studio starting in 17-subtrial showcase
py -3.13 -m exact_hardcoded --benchmark             # Print all 17 FREQ_OMNI_EVAL_SUITE scores
py -3.13 -m exact_hardcoded --benchmark --analog    # Benchmark plus analog range & event telemetry
py -3.13 -m exact_hardcoded --glfw --showcase       # Native GLFW 3D window showcase
py -3.13 -m exact_hardcoded --glfw --subtrial fwd   # Native GLFW window on a single subtrial
```

## Web Studio Controls (`http://127.0.0.1:8785`)
- **Command & Gait Sliders**: Continuous analog or discrete `cmd_vx`, `cmd_vy`, `cmd_yaw` (`-1..+1`), persistent height `cmd_z` (`23–85.8 mm`), and **Gait Frequency** (`0.60–2.00 Hz`, clamped to range, switching Crawl `< 0.80 Hz` <-> Trot `>= 0.80 Hz`)
- **Trajectory & IMU Tuning Sliders**: Foot swing lift scale, stride length scale, manual swing duty override, stance width scale, CoM X/Y shift, roll/pitch trim, IMU stabilizer gain, and playback speed (`0.25x–1.50x`)
- **Speed & Angular Speed Telemetry**: Live target and measured linear speeds (`vx`, `vy`, `|v|` in **cm/s** and `m/s`) and `ωz` yaw rate (in **°/s** and `rad/s`), roll/pitch gyro rates (`°/s`), real-time target-vs-actual velocity SVG chart, per-leg current clearance (`Planted` vs flight `mm`) and last completed swing peak inside the **10–25 mm band** (**20 mm** target line), loaded contact slip (`mm/stance`), missing swing (`missed`) indicator, and 12 SG90 servo angles
- **Gamepad / Mouse / Keyboard**: HTML5 Gamepad API adapter with controller selector, axis mapping & invert checkboxes, center calibration, deadzone shaping, and automatic zero command on disconnect; plus mouse orbit/pan/zoom and optional `WASD / Arrows / Q-E / [ ]` keyboard drive
