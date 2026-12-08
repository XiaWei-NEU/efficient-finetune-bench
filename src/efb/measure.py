"""Timing, GPU memory, cost, and environment capture.

torch is imported inside functions so the pure helpers stay testable on CPU.
"""
from __future__ import annotations

import json
import platform
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

GB = 1024 ** 3


def reset_peak_memory() -> None:
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_memory_gb() -> dict:
    import torch

    return {
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / GB, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / GB, 3),
    }


@contextmanager
def timer():
    box = {}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - start


def cost_usd(seconds: float, hourly_usd: float | None) -> float | None:
    if hourly_usd is None:
        return None
    return round(seconds / 3600 * hourly_usd, 4)


def percent_reduction(baseline: float | None, value: float | None) -> float | None:
    if baseline in (None, 0) or value is None:
        return None
    return round((baseline - value) / baseline * 100, 1)


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty list")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def environment() -> dict:
    env = {"python": platform.python_version()}
    for pkg in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "unsloth", "datasets"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    try:
        import torch

        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        env["gpu"] = None
    return env


def write_json(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path
