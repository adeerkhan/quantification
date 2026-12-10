#!/usr/bin/env python3
"""Fetch dense Kepler light curves for GCVS-labeled variable stars.

A second real survey with the same label source as the TESS set (GCVS via
HEASARC TAP), for a cross-survey transfer test. One to two quarters per star,
saved as CSV with a manifest, resumable and disk-capped like ``fetch_tess.py``.

Usage:  uv run python scripts/fetch_kepler.py [max_stars]
"""

from __future__ import annotations

import csv
import shutil
import socket
import sys
import warnings
from pathlib import Path

import numpy as np
import pyvo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/kepler"
SCRATCH = Path("/tmp/opencode/kepler_dl")
TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap"
MAX_MAG = 13.0
MAX_QUARTERS = 2
# Kepler field centre ~ (290.67, +44.5), a generous box
BOX = "ra BETWEEN 285.5 AND 295.5 AND dec BETWEEN 39.5 AND 49.5"
socket.setdefaulttimeout(120)


def catalog(max_stars: int) -> list[dict]:
    tap = pyvo.dal.TAPService(TAP)
    q = (
        "SELECT name, ra, dec, variability_type, max_mag, period FROM gcvs "
        f"WHERE {BOX} AND max_mag < {MAX_MAG} AND max_mag > 0"
    )
    table = tap.search(q, maxrec=max_stars)
    return [
        {
            "name": str(row["name"]).strip(),
            "ra": float(row["ra"]),
            "dec": float(row["dec"]),
            "gcvs_type": str(row["variability_type"]).strip(),
            "max_mag": float(row["max_mag"]),
            "period": float(row["period"]) if row["period"] else np.nan,
        }
        for row in table
    ]


def _plain(a) -> np.ndarray:
    data = np.array(np.asarray(getattr(a, "unmasked", a), dtype=float), copy=True)
    mask = getattr(a, "mask", None)
    if mask is not None:
        data[np.asarray(mask, dtype=bool)] = np.nan
    return data


def _write_manifest(manifest: list[dict]) -> None:
    if not manifest:
        return
    with (OUT / "manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)


def main() -> None:
    max_stars = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    warnings.filterwarnings("ignore")
    import lightkurve as lk
    from astropy.coordinates import SkyCoord

    rows = catalog(max_stars)
    print(f"{len(rows)} catalog stars", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    if (OUT / "manifest.csv").exists():
        with (OUT / "manifest.csv").open() as fh:
            manifest = list(csv.DictReader(fh))
        for r in manifest:
            r["quarter"] = int(r["quarter"])
    done = {r["name"] for r in manifest}

    for k, row in enumerate(rows):
        if row["name"] in done:
            continue
        target = SkyCoord(row["ra"], row["dec"], unit="deg")
        try:
            found = lk.search_lightcurve(target, mission="Kepler", exptime=1800)
        except Exception as exc:  # noqa: BLE001
            print(f"[{k}] {row['name']}: search failed ({exc})", flush=True)
            continue
        if len(found) == 0:
            print(f"[{k}] {row['name']}: no Kepler long-cadence data", flush=True)
            continue
        seen = set()
        for item in found:
            quarter = int(item.mission[0].split()[-1])
            if quarter in seen:
                continue
            seen.add(quarter)
            try:
                lc = item.download(download_dir=str(SCRATCH))
            except TypeError:
                lc = item.download()
            except Exception:  # noqa: BLE001
                continue
            finally:
                shutil.rmtree(SCRATCH, ignore_errors=True)
            lc = lc.remove_nans().normalize()
            if len(lc) < 100:
                continue
            time = _plain(lc.time.value if hasattr(lc.time, "value") else lc.time)
            flux = _plain(lc.flux)
            ok = np.isfinite(time) & np.isfinite(flux)
            if ok.sum() < 100:
                continue
            path = OUT / f"{row['name'].replace(' ', '_')}_q{quarter}.csv"
            np.savetxt(path, np.c_[time[ok], flux[ok]], delimiter=",", header="time,flux", comments="")
            try:  # a truncated write must never enter the dataset
                np.loadtxt(path, delimiter=",", skiprows=1)
            except Exception:  # noqa: BLE001
                path.unlink(missing_ok=True)
                continue
            manifest.append({**row, "quarter": quarter, "file": str(path.relative_to(ROOT)), "n": int(ok.sum())})
            _write_manifest(manifest)
            print(f"[{k}] {row['name']} q{quarter}: {int(ok.sum())} points", flush=True)
            if len(seen) >= MAX_QUARTERS:
                break
    print(f"manifest holds {len(manifest)} Kepler light curves -> {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
