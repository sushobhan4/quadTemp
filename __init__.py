"""Exact zero-ML ideal locomotion controller & benchmark viewer."""

from pathlib import Path
import sys

_VENDOR_DIR = str(Path(__file__).resolve().parent / "vendor")
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)

from exact_hardcoded.controller import ExactIdealController

__all__ = ["ExactIdealController", "benchmark_subtrials"]


def __getattr__(name: str):
    if name == "benchmark_subtrials":
        from exact_hardcoded.sim import benchmark_subtrials

        return benchmark_subtrials
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
