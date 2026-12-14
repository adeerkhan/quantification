"""Invariance gate: physical symmetries a light-curve representation must obey.

A representation is only meaningful if it describes the *shape* of the light, not
the units it was recorded in. Four symmetries should hold exactly (or within
sampling tolerance):

* time dilation - t -> alpha * t (redshift, different cadence)
* time shift    - t -> t + c
* amplitude     - y -> a * y + b, a > 0 (distance, zeropoint)
* decimation    - keeping every k-th sample (different survey cadence)

A feature set that changes under any of these is measuring the observation, not
the object. ``check_invariance`` runs the gate and reports the worst deviation
per transform, so a failure is a bug report rather than a modelling opinion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

FeatureFn = Callable[[np.ndarray, np.ndarray], list[float]]


@dataclass
class Transform:
    name: str
    apply: Callable[[np.ndarray, np.ndarray, np.random.Generator], tuple[np.ndarray, np.ndarray]]
    tolerance: float = 1e-6


@dataclass
class InvarianceReport:
    feature_name: str
    per_transform: dict[str, dict] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(v["passed"] for v in self.per_transform.values())

    def summary(self) -> str:
        bad = [k for k, v in self.per_transform.items() if not v["passed"]]
        return "PASS" if not bad else "FAIL: " + ", ".join(bad)


def _time_dilation(t, y, rng):
    return t * 2.0, y


def _time_compression(t, y, rng):
    return t * 0.37, y


def _time_shift(t, y, rng):
    return t + 137.0, y


def _amplitude_affine(t, y, rng):
    return t, 1000.0 * y + 50.0


def _amplitude_mirror_free(t, y, rng):
    return t, 0.001 * y


def _decimate(t, y, rng):
    idx = np.arange(0, t.size, 2)
    return t[idx], y[idx]


def _repeat(t, y, rng):
    return np.repeat(t, 2), np.repeat(y, 2)


DEFAULT_TRANSFORMS = [
    Transform("time_dilation_x2", _time_dilation, 1e-6),
    Transform("time_compression_x0.37", _time_compression, 1e-6),
    Transform("time_shift_+137d", _time_shift, 1e-6),
    Transform("amplitude_1000x+50", _amplitude_affine, 1e-6),
    Transform("amplitude_0.001x", _amplitude_mirror_free, 1e-6),
    Transform("decimate_every_2nd", _decimate, 0.25),
    Transform("repeat_each_point", _repeat, 1e-3),
]


def check_invariance(
    fn: FeatureFn,
    curves: list[tuple[np.ndarray, np.ndarray]],
    name: str = "features",
    transforms: list[Transform] | None = None,
    seed: int = 0,
) -> InvarianceReport:
    """Run every transform on every curve and measure the worst deviation."""
    transforms = transforms or DEFAULT_TRANSFORMS
    rng = np.random.default_rng(seed)
    report = InvarianceReport(feature_name=name)
    for tr in transforms:
        deviations = []
        for t, y in curves:
            base = np.asarray(fn(t, y), dtype=float)
            tt, yy = tr.apply(t, y, rng)
            if tt.size < 8:
                continue
            val = np.asarray(fn(tt, yy), dtype=float)
            if val.shape != base.shape:
                deviations.append(np.inf)
                continue
            scale = max(float(np.max(np.abs(base))), 1e-12)
            deviations.append(float(np.max(np.abs(val - base)) / scale))
        worst = float(np.max(deviations)) if deviations else np.inf
        report.per_transform[tr.name] = {
            "worst_relative_deviation": worst,
            "tolerance": tr.tolerance,
            "passed": bool(worst <= tr.tolerance),
            "n_curves": len(deviations),
        }
    return report
