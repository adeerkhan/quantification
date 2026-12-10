#!/usr/bin/env python3
"""Fetch dense TESS light curves for GCVS-labeled variable stars.

Labels come from the GCVS catalog via HEASARC TAP (Simbad/Vizier are not
reachable from this environment), so the class of every star is catalogued,
not remembered. One light curve per star per sector is saved as CSV, with a
manifest recording the class, coordinates and GCVS type.

Usage:  uv run python scripts/fetch_tess.py [n_per_class]
"""

from __future__ import annotations

import shutil
import socket
import sys
import warnings
from pathlib import Path

import numpy as np
import pyvo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/tess"
SCRATCH = Path("/tmp/opencode/tess_dl")
TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap"
socket.setdefaulttimeout(120)

# GCVS variability types grouped into the classes we compare.
CLASS_QUERIES = {
    "Cepheid": "variability_type LIKE 'DCEP%'",
    "RR Lyrae": "variability_type LIKE 'RRAB%'",
    "Eclipsing": "variability_type LIKE 'EA%'",
    "Mira": "variability_type = 'M'",
    "Delta Sct": "variability_type LIKE 'DSCT%'",
}
MAX_MAG = 11.5
MAX_SECTORS = 2


def catalog(n_per_class: int) -> list[dict]:
    tap = pyvo.dal.TAPService(TAP)
    rows = []
    for cls, cond in CLASS_QUERIES.items():
        query = (
            "SELECT name, ra, dec, variability_type, max_mag, period FROM gcvs "
            f"WHERE {cond} AND max_mag < {MAX_MAG} AND max_mag > 0"
        )
        try:
            table = tap.search(query, maxrec=n_per_class)
        except Exception as exc:  # noqa: BLE001 - report and try the next class
            print(f"  {cls}: TAP failed ({exc})")
            continue
        for row in table:
            rows.append(
                {
                    "class": cls,
                    "name": str(row["name"]).strip(),
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "gcvs_type": str(row["variability_type"]).strip(),
                    "max_mag": float(row["max_mag"]),
                    "period": float(row["period"]) if row["period"] else np.nan,
                }
            )
    return rows


def _plain(a) -> np.ndarray:
    """Astropy masked column -> plain float array with NaN where masked."""
    data = np.array(np.asarray(getattr(a, "unmasked", a), dtype=float), copy=True)
    mask = getattr(a, "mask", None)
    if mask is not None:
        data[np.asarray(mask, dtype=bool)] = np.nan
    return data


def _write_manifest(manifest: list[dict]) -> None:
    """Persist after every download so a cancelled run still resumes."""
    if not manifest:
        return
    import csv

    with (OUT / "manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)


def main() -> None:
    n_per_class = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    warnings.filterwarnings("ignore")
    import lightkurve as lk
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    rows = catalog(n_per_class)
    print(f"{len(rows)} catalog stars")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.csv"
    manifest = []
    if manifest_path.exists():
        import csv as _csv

        with manifest_path.open() as fh:
            manifest = list(_csv.DictReader(fh))
        manifest = [{k: (float(v) if k in ("ra", "dec", "max_mag", "period") else int(v) if k in ("sector", "n") else v) for k, v in r.items()} for r in manifest]
    done = {(r["name"], r["sector"]) for r in manifest}
    # recover files a cancelled run wrote but never recorded
    cat_by_name = {row["name"]: row for row in rows}
    for path in sorted(OUT.rglob("*.csv")):
        if path.name == "manifest.csv" or "_s" not in path.stem:
            continue
        name, sector = path.stem.rsplit("_s", 1)
        name = name.replace("_", " ")
        if name not in cat_by_name or not sector.isdigit() or (name, int(sector)) in done:
            continue
        with path.open() as fh:
            n = sum(1 for _ in fh) - 1
        manifest.append({**cat_by_name[name], "sector": int(sector), "file": str(path.relative_to(ROOT)), "n": n})
        done.add((name, int(sector)))
    _write_manifest(manifest)
    print(f"resuming with {len(done)} curves already on disk", flush=True)
    for k, row in enumerate(rows):
        if sum(1 for n, _ in done if n == row["name"]) >= MAX_SECTORS:
            continue
        target = SkyCoord(row["ra"], row["dec"], unit="deg")
        try:
            found = lk.search_lightcurve(target, mission="TESS", exptime=120)
        except Exception as exc:  # noqa: BLE001
            print(f"[{k}] {row['name']}: search failed ({exc})", flush=True)
            continue
        if len(found) == 0:
            print(f"[{k}] {row['name']}: no TESS 120s data", flush=True)
            continue
        seen = set()
        for item in found:
            sector = int(item.mission[0].split()[-1])
            if sector in seen:
                continue
            seen.add(sector)
            if (row["name"], sector) in done:
                continue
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
            fname = f"{row['name'].replace(' ', '_')}_s{sector}.csv"
            path = OUT / row["class"].replace(" ", "_") / fname
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(
                path,
                np.c_[time[ok], flux[ok]],
                delimiter=",",
                header="time,flux",
                comments="",
            )
            try:  # a truncated write (full disk) must never enter the dataset
                np.loadtxt(path, delimiter=",", skiprows=1)
            except Exception:  # noqa: BLE001
                path.unlink(missing_ok=True)
                print(f"[{k}] {row['name']} s{sector}: corrupt write, skipped", flush=True)
                continue
            manifest.append({**row, "sector": sector, "file": str(path.relative_to(ROOT)), "n": int(ok.sum())})
            _write_manifest(manifest)
            print(f"[{k}] {row['name']} s{sector}: {int(ok.sum())} points", flush=True)
            if len(seen) >= MAX_SECTORS:
                break

    print(f"manifest holds {len(manifest)} light curves -> {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
