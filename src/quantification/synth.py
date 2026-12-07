"""Synthetic light curves with a 'near' and a 'far' observing regime.

Four classes share one generation grammar:

  periodic  - smooth pulsation (two harmonics)
  eclipsing - periodic sharp primary/secondary dips
  transient - single fast-rise, slow-decay event (supernova-like)
  irregular - stochastic variability (a few slow sinusoids)

The 'far' regime imitates distant light: the same physics observed with a
redshift stretch, dimming, extra noise and sparser sampling, while the
observing window is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASSES = ("periodic", "eclipsing", "transient", "irregular")


@dataclass
class LightCurve:
    t: np.ndarray
    y: np.ndarray
    label: int
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return CLASSES[self.label]


def _phase_distance(phase: np.ndarray, center: float) -> np.ndarray:
    d = np.abs(phase - center) % 1.0
    return np.minimum(d, 1.0 - d)


def _periodic(t: np.ndarray, rng: np.random.Generator, stretch: float):
    period = rng.uniform(2.0, 8.0) * stretch
    amp = rng.uniform(0.08, 0.25)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    y = (
        1.0
        + amp * np.sin(2.0 * np.pi * t / period + phase)
        + 0.35 * amp * np.sin(4.0 * np.pi * t / period + rng.uniform(0.0, 2.0 * np.pi))
    )
    return y, {"period": period}


def _eclipsing(t: np.ndarray, rng: np.random.Generator, stretch: float):
    period = rng.uniform(2.0, 8.0) * stretch
    depth = rng.uniform(0.25, 0.55)
    w1 = rng.uniform(0.02, 0.05)
    w2 = w1 * rng.uniform(1.0, 1.6)
    depth2 = depth * rng.uniform(0.10, 0.35)
    phase = (t / period + rng.uniform(0.0, 1.0)) % 1.0
    d1 = _phase_distance(phase, 0.0)
    d2 = _phase_distance(phase, 0.5)
    y = (
        1.0
        - depth * np.exp(-0.5 * (d1 / w1) ** 2)
        - depth2 * np.exp(-0.5 * (d2 / w2) ** 2)
    )
    return y, {"period": period}


def _transient(t: np.ndarray, rng: np.random.Generator, stretch: float):
    t0 = rng.uniform(0.15, 0.65) * float(t.max())
    rise = rng.uniform(0.5, 3.0) * stretch
    decay = rng.uniform(6.0, 20.0) * stretch
    amp = rng.uniform(0.5, 1.5)
    dt = np.maximum(t - t0, 0.0)
    y = 1.0 + amp * (1.0 - np.exp(-dt / rise)) * np.exp(-dt / decay) * (t >= t0)
    return y, {"t0": t0}


def _irregular(t: np.ndarray, rng: np.random.Generator, stretch: float):
    y = np.ones_like(t)
    for _ in range(4):
        freq = rng.uniform(0.02, 0.15) / stretch
        amp = rng.uniform(0.02, 0.08)
        y += amp * np.sin(2.0 * np.pi * freq * t + rng.uniform(0.0, 2.0 * np.pi))
    return y, {}


_MAKERS = (_periodic, _eclipsing, _transient, _irregular)


def generate_curve(label: int, rng: np.random.Generator, regime: str = "near") -> LightCurve:
    span = rng.uniform(30.0, 60.0)
    n = int(rng.uniform(300, 700))
    t = np.sort(rng.uniform(0.0, span, size=n))
    t = t[np.concatenate([[True], np.diff(t) > 1e-3])]

    if regime == "far":
        z = rng.uniform(0.1, 0.4)
        dim = rng.uniform(1.2, 1.8)
        noise_mult = rng.uniform(1.8, 2.8)
        thin = rng.uniform(0.55, 0.8)
    elif regime == "near":
        z, dim, noise_mult, thin = 0.0, 1.0, 1.0, 1.0
    else:
        raise ValueError(f"unknown regime: {regime!r}")

    signal, meta = _MAKERS[label](t, rng, 1.0 + z)
    y = 1.0 + (signal - 1.0) / dim
    sigma = rng.uniform(0.01, 0.02) * noise_mult
    y = y + rng.normal(0.0, sigma, size=t.size)

    if thin < 1.0:
        mask = rng.random(t.size) < thin
        mask[[0, -1]] = True
        t, y = t[mask], y[mask]

    meta.update(regime=regime, z=z, dim=dim, sigma=sigma, span=span)
    return LightCurve(t, y, label, meta)


def generate_cohort(n_per_class: int, regime: str = "near", seed: int = 0) -> list[LightCurve]:
    rng = np.random.default_rng(seed)
    curves: list[LightCurve] = []
    for label in range(len(CLASSES)):
        for _ in range(n_per_class):
            curves.append(generate_curve(label, rng, regime))
    rng.shuffle(curves)
    return curves
