#!/usr/bin/env python3
"""Fetch a balanced Kepler eclipsing-binary cohort for the C1a power test.

The narrow GCVS Kepler field yields only 42 usable stars, which leaves the C1a
bootstrap underpowered. The Kepler Eclipsing Binary Catalog has thousands of
in-field systems with morphology labels (D = detached, SD = semi-detached,
OC = overcontact). This script builds a balanced three-class cohort from a
VizieR-sourced copy of that catalog and downloads up to two long-cadence
quarters per system, in the same CSV/manifest layout as ``fetch_kepler.py``.

Catalog provenance: Kirk et al. 2016, AJ 151, 68 (Kepler EB Catalog VII);
VizieR copy mirrored at huggingface.co/datasets/juliensimon/kepler-eclipsing-binaries
(vizier-scientific-use licence), read through the datasets-server row API so no
parquet dependency is needed. Light curves come from MAST via lightkurve.

Usage:  uv run python scripts/fetch_kepler_eb.py [per_class]
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import socket
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/kepler_eb"
SCRATCH = Path("/tmp/opencode/kepler_eb_dl")
DATASET = "juliensimon/kepler-eclipsing-binaries"
API = ("https://datasets-server.huggingface.co/rows?dataset=" + DATASET
       + "&config=default&split=train&offset={}&length=100")
LABELS = {"D": "Detached", "SD": "Semi-detached", "OC": "Overcontact"}
MAX_MAG = 15.0
MAX_QUARTERS = 2
SEED = 0
socket.setdefaulttimeout(120)


def catalog(per_class: int) -> list[dict]:
    rows: list[dict] = []
    for offset in range(0, 2300, 100):
        with urllib.request.urlopen(API.format(offset), timeout=30) as response:
            page = json.load(response)
        rows.extend(item["row"] for item in page["rows"])
        if len(page["rows"]) < 100:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "catalog_all.csv"
    with raw.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_class: dict[str, list[dict]] = {c: [] for c in LABELS}
    for r in rows:
        code = str(r["bincl"]).strip()
        if code not in LABELS:
            continue
        if r["kepler_mag"] is None or r["kepler_mag"] >= MAX_MAG:
            continue
        if r["ra_deg"] is None or r["dec_deg"] is None or r["kic_id"] is None:
            continue
        by_class[code].append(r)

    rng = np.random.default_rng(SEED)
    selected: list[dict] = []
    for code, label in LABELS.items():
        group = by_class[code]
        order = rng.permutation(len(group))
        for i in order[:per_class]:
            r = group[i]
            selected.append({
                "name": f"KIC {int(r['kic_id'])}",
                "kic": int(r["kic_id"]),
                "ra": float(r["ra_deg"]),
                "dec": float(r["dec_deg"]),
                "class": label,
                "period": float(r["period_days"]) if r["period_days"] else np.nan,
                "kepler_mag": float(r["kepler_mag"]),
            })
    rng.shuffle(selected)
    with (OUT / "catalog.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(f"catalog: {len(rows)} systems, selected {len(selected)} "
          f"({ {c: len(group[:per_class]) for c, group in by_class.items()} })", flush=True)
    return selected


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
    per_class = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    warnings.filterwarnings("ignore")
    import lightkurve as lk
    from astropy.coordinates import SkyCoord

    rows = catalog(per_class)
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
        except Exception:  # noqa: BLE001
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
            path = OUT / f"KIC_{row['kic']}_q{quarter}.csv"
            np.savetxt(path, np.c_[time[ok], flux[ok]], delimiter=",",
                       header="time,flux", comments="")
            try:
                np.loadtxt(path, delimiter=",", skiprows=1)
            except Exception:  # noqa: BLE001
                path.unlink(missing_ok=True)
                continue
            manifest.append({**row, "quarter": quarter,
                             "file": str(path.relative_to(ROOT)), "n": int(ok.sum())})
            _write_manifest(manifest)
            if len(seen) >= MAX_QUARTERS:
                break
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(rows)} targeted, {len(manifest)} curves", flush=True)
    print(f"manifest holds {len(manifest)} EB curves -> {OUT / 'manifest.csv'}", flush=True)


if __name__ == "__main__":
    main()
