"""Task registry for standalone locomotion policies and dormant policy preservation."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = PROJECT_ROOT / "runs"

DEFAULT_TASK = "omni"
SPECIALIST_SKILLS = ("fwd", "bwd", "left", "right", "cw", "ccw", "pose")

OMNI_EVAL_SUITE: list[dict] = [
    {"id": "fwd", "label": "Forward", "cmd": (1.0, 0.0, 0.0, 0.0)},
    {"id": "bwd", "label": "Backward", "cmd": (-1.0, 0.0, 0.0, 0.0)},
    {"id": "left", "label": "Strafe Left", "cmd": (0.0, 1.0, 0.0, 0.0)},
    {"id": "right", "label": "Strafe Right", "cmd": (0.0, -1.0, 0.0, 0.0)},
    {"id": "cw", "label": "Rotate CW", "cmd": (0.0, 0.0, -1.0, 0.0)},
    {"id": "ccw", "label": "Rotate CCW", "cmd": (0.0, 0.0, 1.0, 0.0)},
    {"id": "diag_fr", "label": "Diag Fwd+Right", "cmd": (0.7071, -0.7071, 0.0, 0.0)},
    {"id": "diag_br", "label": "Diag Bwd+Right", "cmd": (-0.7071, -0.7071, 0.0, 0.0)},
    {"id": "mix_3d", "label": "3-Axis Mix", "cmd": (0.6, -0.5, -0.6, 0.0)},
    {"id": "fwd_slow", "label": "Forward 25%", "cmd": (0.25, 0.0, 0.0, 0.0)},
    {"id": "fwd_med", "label": "Forward 55%", "cmd": (0.55, 0.0, 0.0, 0.0)},
    {"id": "cw_med", "label": "Rotate CW 50%", "cmd": (0.0, 0.0, -0.50, 0.0)},
    {"id": "sit", "label": "Sit Low", "cmd": (0.0, 0.0, 0.0, -1.0)},
    {"id": "tall", "label": "Standup Tall", "cmd": (0.0, 0.0, 0.0, 1.0)},
    {"id": "stand", "label": "Still Stand", "cmd": (0.0, 0.0, 0.0, 0.0)},
]

FREQ_OMNI_EVAL_SUITE: list[dict] = [
    {"id": "fwd_slow", "label": "Tip-Toe Forward (0.6 Hz)", "cmd": (1.0, 0.0, 0.0, 0.0), "gait_hz": 0.60},
    {"id": "fwd_tiptoe", "label": "Tip-Toe Forward (1.1 Hz)", "cmd": (1.0, 0.0, 0.0, 0.0), "gait_hz": 1.10},
    {"id": "fwd", "label": "Nominal Forward (2.0 Hz)", "cmd": (1.0, 0.0, 0.0, 0.0), "gait_hz": 2.00},
    {"id": "fwd_fast", "label": "Fast Run Forward (3.5 Hz)", "cmd": (1.0, 0.0, 0.0, 0.0), "gait_hz": 3.50},
    {"id": "bwd", "label": "Backward (2.0 Hz)", "cmd": (-1.0, 0.0, 0.0, 0.0), "gait_hz": 2.00},
    {"id": "left", "label": "Strafe Left (1.2 Hz)", "cmd": (0.0, 1.0, 0.0, 0.0), "gait_hz": 1.20},
    {"id": "right", "label": "Strafe Right (2.8 Hz)", "cmd": (0.0, -1.0, 0.0, 0.0), "gait_hz": 2.80},
    {"id": "cw", "label": "Rotate CW (1.5 Hz)", "cmd": (0.0, 0.0, -1.0, 0.0), "gait_hz": 1.50},
    {"id": "ccw", "label": "Rotate CCW (2.5 Hz)", "cmd": (0.0, 0.0, 1.0, 0.0), "gait_hz": 2.50},
    {"id": "diag_fr", "label": "Diag Fwd+Right (1.8 Hz)", "cmd": (1.0, -1.0, 0.0, 0.0), "gait_hz": 1.80},
    {"id": "diag_br", "label": "Diag Bwd+Right (0.9 Hz)", "cmd": (-1.0, -1.0, 0.0, 0.0), "gait_hz": 0.90},
    {"id": "mix_3d", "label": "3-Axis Discrete Mix (2.2 Hz)", "cmd": (1.0, -1.0, -1.0, 0.0), "gait_hz": 2.20},
    {"id": "fwd_low", "label": "Low Crouch Walk (1.5 Hz)", "cmd": (1.0, 0.0, 0.0, -0.55), "gait_hz": 1.50},
    {"id": "fwd_tall", "label": "Tall High Walk (1.5 Hz)", "cmd": (1.0, 0.0, 0.0, 0.65), "gait_hz": 1.50},
    {"id": "sit", "label": "Sit Low", "cmd": (0.0, 0.0, 0.0, -1.0)},
    {"id": "tall", "label": "Standup Tall", "cmd": (0.0, 0.0, 0.0, 1.0)},
    {"id": "stand", "label": "Still Stand", "cmd": (0.0, 0.0, 0.0, 0.0)},
]

TASK_SPECS: dict[str, dict] = {
    "omni": {
        "label": "All Movements + Mixtures + Height (Omni)",
        "cmd": (1.0, 0.0, 0.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "omni",
        "dormant": False,
    },
    "fwd": {
        "label": "Forward Specialist (0.15..1.00 Speed)",
        "cmd": (1.0, 0.0, 0.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "fwd",
        "dormant": False,
        "symmetric": True,
    },
    "bwd": {
        "label": "Backward Specialist (0.15..1.00 Speed)",
        "cmd": (-1.0, 0.0, 0.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "bwd",
        "dormant": False,
        "symmetric": True,
    },
    "left": {
        "label": "Strafe Left Specialist (0.15..1.00 Speed)",
        "cmd": (0.0, 1.0, 0.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "left",
        "dormant": False,
        "symmetric": False,
    },
    "right": {
        "label": "Strafe Right Specialist (0.15..1.00 Speed)",
        "cmd": (0.0, -1.0, 0.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "right",
        "dormant": False,
        "symmetric": False,
    },
    "cw": {
        "label": "Clockwise Rotation Specialist (0.15..1.00 Speed)",
        "cmd": (0.0, 0.0, -1.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "cw",
        "dormant": False,
        "symmetric": False,
    },
    "ccw": {
        "label": "Counter-Clockwise Rotation Specialist (0.15..1.00 Speed)",
        "cmd": (0.0, 0.0, 1.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "ccw",
        "dormant": False,
        "symmetric": False,
    },
    "pose": {
        "label": "Chassis Height & Stance Specialist (Sit/Tall/Stand)",
        "cmd": (0.0, 0.0, 0.0, -1.0),
        "dir": RUNS_ROOT / "policies" / "pose",
        "dormant": False,
        "symmetric": True,
    },
    "rotate_cw": {
        "label": "Clockwise Rotation (Standalone)",
        "cmd": (0.0, 0.0, -1.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "rotate_cw",
        "dormant": False,
    },
    "forward": {
        "label": "Forward Straight Walk (Dormant)",
        "cmd": (1.0, 0.0, 0.0, 0.0),
        "dir": RUNS_ROOT / "policies" / "forward",
        "dormant": True,
    },
}


def get_task_spec(task: str) -> dict:
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown task {task!r}. Expected one of: {list(TASK_SPECS)}")
    return TASK_SPECS[task]


def get_task_dir(task: str) -> Path:
    spec = get_task_spec(task)
    d: Path = spec["dir"]
    if task == "forward" and not d.exists() and (RUNS_ROOT / "neat").exists():
        return RUNS_ROOT / "neat"
    return d
