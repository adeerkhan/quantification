#!/usr/bin/env python3
"""Fetch the wider GCVS-labelled Kepler field for the C1a power test.

``fetch_kepler.py`` uses a narrow box and mag < 13 and yields 42 usable stars,
which leaves the Kepler replication underpowered. This variant widens the field
and the magnitude limit (285 mappable catalog stars) while keeping the same
label source, cadence, quarter cap and resumable CSV layout. It writes to a
separate directory so the original corpus is untouched.

Usage:  uv run python scripts/fetch_kepler_wide.py [max_stars]
"""

from __future__ import annotations

import csv
import re
import shutil
import socket
import sys
import warnings
from pathlib import Path

import numpy as np
import pyvo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/kepler_wide"
SCRATCH = Path("/tmp/opencode/kepler_wide_dl")
TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap"
BOX = "ra BETWEEN 280 AND 300 AND dec BETWEEN 35 AND 53"
MAX_MAG = 14.5
MAX_QUARTERS = 2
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
    max_stars = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    warnings.filterwarnings("ignore")
    import lightkurve as lk
    from astropy.coordinates import SkyCoord

    rows = catalog(max_stars)
    print(f"{len(rows)} catalog stars", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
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
            continue
        seen = set()
        for item in found:
            match = re.search(r"\d+", str(item.mission[0]))
            if match is None:
                continue
            quarter = int(match.group())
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
            try:
                np.loadtxt(path, delimiter=",", skiprows=1)
            except Exception:  # noqa: BLE001
                path.unlink(missing_ok=True)
                continue
            manifest.append({**row, "quarter": quarter,
                             "file": str(path.relative_to(ROOT)), "n": int(ok.sum())})
            _write_manifest(manifest)
            print(f"[{k}] {row['name']} q{quarter}: {int(ok.sum())} points", flush=True)
            if len(seen) >= MAX_QUARTERS:
                break
    print(f"manifest holds {len(manifest)} wide Kepler curves -> {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
