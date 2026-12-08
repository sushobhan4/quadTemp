"""Exact zero-ML ideal locomotion controller & benchmark viewer."""

from exact_hardcoded.controller import ExactIdealController

__all__ = ["ExactIdealController", "benchmark_subtrials"]


def __getattr__(name: str):
    if name == "benchmark_subtrials":
        from exact_hardcoded.sim import benchmark_subtrials

        return benchmark_subtrials
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
