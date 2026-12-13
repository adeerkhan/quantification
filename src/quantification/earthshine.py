"""Toy Earth-light: disk-integrated spectra of a rotating, patchy planet.

The observer sees a sphere whose surface is a mixture of ocean, land,
vegetation and cloud patches, each with its own six-band reflectance spectrum.
As the planet spins, different patches rotate into view, so the light curve is
a noisy, multi-band projection of the planet's *content* - the Earth-light
thought experiment the project is aimed at, in miniature.

Ground-truth content is the class mixture; the task is to recover it from the
light curve (and from its event graph at a node budget).
"""

from __future__ import annotations

import numpy as np

# Six bands, u g r i z Y-like. Vegetation has the red edge (dark in r, bright in
# i/z); ocean is blue; clouds are grey and bright; land is a warm continuum.
SPECTRA = {
    "ocean": [0.06, 0.12, 0.28, 0.34, 0.32, 0.18],
    "land": [0.24, 0.30, 0.42, 0.46, 0.50, 0.52],
    "vegetation": [0.08, 0.18, 0.12, 0.44, 0.52, 0.34],
    "cloud": [0.86, 0.87, 0.88, 0.87, 0.86, 0.85],
}

PLANETS = {
    "earth-like": {"ocean": 0.52, "land": 0.20, "vegetation": 0.20, "cloud": 0.08},
    "ocean world": {"ocean": 0.88, "land": 0.05, "vegetation": 0.00, "cloud": 0.07},
    "desert": {"ocean": 0.05, "land": 0.78, "vegetation": 0.05, "cloud": 0.12},
    "vegetated": {"ocean": 0.18, "land": 0.12, "vegetation": 0.60, "cloud": 0.10},
    "cloudy": {"ocean": 0.30, "land": 0.10, "vegetation": 0.10, "cloud": 0.50},
}

CLASSES = tuple(PLANETS)


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0**0.5) * i
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]


def simulate_planet(
    kind: str,
    rng: np.random.Generator,
    n_patches: int = 150,
    n_steps: int = 720,
    days: float = 15.0,
    period: float = 1.0,
    noise: float = 0.01,
    patchiness: float = 0.0,
    cloud_cover: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (t in days, flux[n_steps, 6]) for one planet of class ``kind``.

    ``patchiness`` controls only the *spatial arrangement* of the surface types,
    not their counts: 0 is a well-mixed surface, 1 puts every type in one
    contiguous region. The mean spectrum is therefore identical across
    patchiness levels, and only the rotation modulation differs.

    ``cloud_cover`` adds time-variable clouds: each day, every patch is
    independently covered by cloud with that probability and then uncovered
    again the next day. This is the non-stationary case that makes surface
    retrieval hard (Teinturier et al. 2022).
    """
    mix = PLANETS[kind]
    names = list(mix)
    counts = np.array([mix[k] for k in names])
    counts = np.floor(counts / counts.sum() * n_patches).astype(int)
    counts[int(np.argmax(counts))] += n_patches - int(counts.sum())
    multiset = np.repeat(names, counts)

    normals = _fibonacci_sphere(n_patches)
    if patchiness > 0:
        axis = rng.normal(size=3)
        order = np.argsort(normals @ axis)
        assignment = np.empty(n_patches, dtype=multiset.dtype)
        assignment[order] = multiset  # contiguous blocks = clustered types
        perm = rng.permutation(multiset)
        n_mix = int(round((1.0 - patchiness) * n_patches))
        swap = rng.choice(n_patches, n_mix, replace=False)
        assignment[swap] = perm[swap]
    else:
        assignment = rng.permutation(multiset)
    spec = np.array([SPECTRA[t] for t in assignment])  # (P, 6)

    # geometry drawn before any cloud randomness so clear and cloudy runs with
    # the same seed describe the same planet
    tilt = rng.uniform(0.0, np.pi / 3.0)
    phase = rng.uniform(0.0, 2.0 * np.pi)

    t = np.linspace(0.0, days, n_steps)
    if cloud_cover > 0:
        # per-day cloud masks: (n_days, P, 6) spectra
        day = np.clip(np.floor(t).astype(int), 0, int(np.ceil(days)))
        n_days = int(day.max()) + 1
        specs = np.repeat(spec[None, :, :], n_days, axis=0)
        cloud = np.asarray(SPECTRA["cloud"])
        for d in range(n_days):
            mask = rng.random(n_patches) < cloud_cover
            specs[d, mask] = cloud
        day_spec = specs[day]  # (T, P, 6)
    else:
        day_spec = np.broadcast_to(spec[None, :, :], (n_steps, n_patches, spec.shape[1]))

    tilt = rng.uniform(0.0, np.pi / 3.0)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    theta = 2.0 * np.pi * t / period + phase

    # spin about z, observer along x, spin axis tilted toward the observer
    x = normals[None, :, 0] * np.cos(theta)[:, None] - normals[None, :, 1] * np.sin(theta)[:, None]
    z = np.broadcast_to(normals[:, 2], x.shape)
    vis = np.clip(x * np.cos(tilt) + z * np.sin(tilt), 0.0, None)  # (T, P), Lambertian

    flux = np.einsum("tp,tpc->tc", vis, day_spec) / (vis.sum(axis=1, keepdims=True) + 1e-12)
    flux *= rng.uniform(0.9, 1.1)
    flux += rng.normal(0.0, noise, size=flux.shape)
    return t, flux
