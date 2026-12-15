"""Load the raw PhysioNet 2019 .psv files into one hourly DataFrame.

Run as ``python -m src.load`` to write ``data/processed/hourly.parquet``.

Added columns (see docs/data.md, "Processed data contract"):
    patient_id        file stem, e.g. "p000001"
    hospital          "A" or "B" (categorical)
    hour              0-based row index within the patient's record
    septic_patient    patient ever has SepsisLabel = 1
    onset_iculos      ICULOS of the first positive row + 6 (NaN if non-septic);
                      decision 0004 explains why ICULOS and not the row index
    positive_at_entry SepsisLabel = 1 already in the first recorded row
                      (onset may be earlier than observed; decision 0005)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config

HOSPITAL_DTYPE = pd.CategoricalDtype(categories=list(config.HOSPITAL_DIRS), ordered=False)


def load_patient(path: Path, hospital: str) -> pd.DataFrame:
    """Read one patient's .psv file, check its header and add id/label columns.

    Raises:
        ValueError: if the header differs from ``config.RAW_COLUMNS``.
    """
    df = pd.read_csv(path, sep="|")
    if list(df.columns) != config.RAW_COLUMNS:
        raise ValueError(f"{path.name}: unexpected header {list(df.columns)}")

    df = df.astype({c: np.float32 for c in config.MEASURED + config.STATIC})
    df = df.astype({config.TIME_COL: np.int16, config.LABEL_COL: np.int8})
    df.insert(0, "patient_id", path.stem)
    df.insert(1, "hospital", pd.Categorical([hospital] * len(df), dtype=HOSPITAL_DTYPE))
    df.insert(2, "hour", np.arange(len(df), dtype=np.int16))
    return add_patient_labels(df)


def add_patient_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add septic_patient, onset_iculos and positive_at_entry for ONE patient's rows.

    These are patient-level descriptors for EDA, splitting (stratification) and
    evaluation (utility score, lead time). They use the whole stay, so they must
    never be used as model features.
    """
    labels = df[config.LABEL_COL].to_numpy()
    septic = bool(labels.any())
    if septic:
        first_pos = int(np.argmax(labels))  # labels are non-decreasing (verified)
        onset = float(df[config.TIME_COL].iloc[first_pos] + config.LABEL_SHIFT_HOURS)
    else:
        onset = np.nan
    df["septic_patient"] = septic
    df["onset_iculos"] = np.float32(onset)
    df["positive_at_entry"] = bool(septic and labels[0] == 1)
    return df


def find_patient_files(raw_dir: Path) -> dict[str, list[Path]]:
    """Return the sorted .psv paths for each hospital, searching ``raw_dir`` recursively."""
    return {
        hospital: sorted(raw_dir.rglob(f"{folder}/*.psv"))
        for hospital, folder in config.HOSPITAL_DIRS.items()
    }


def load_all(
    raw_dir: Path = config.RAW_DIR,
    expected: dict[str, int] = config.EXPECTED_PATIENTS,
    progress: bool = False,
) -> pd.DataFrame:
    """Load every patient of every hospital into one DataFrame sorted by hospital, patient, hour.

    Raises:
        ValueError: if a hospital's file count differs from ``expected``.
    """
    files = find_patient_files(raw_dir)
    for hospital, paths in files.items():
        if len(paths) != expected[hospital]:
            raise ValueError(
                f"Hospital {hospital}: found {len(paths)} files, expected {expected[hospital]}"
            )

    frames = [
        load_patient(path, hospital)
        for hospital, paths in files.items()
        for path in tqdm(paths, desc=f"Hospital {hospital}", disable=not progress)
    ]
    df = pd.concat(frames, ignore_index=True)
    df["patient_id"] = df["patient_id"].astype("category")
    return df


def main() -> None:
    """Build data/processed/hourly.parquet and print a short summary."""
    t0 = time.perf_counter()
    df = load_all(progress=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.HOURLY_PARQUET, index=False)
    print(f"Wrote {config.HOURLY_PARQUET} in {time.perf_counter() - t0:.0f} s")

    t0 = time.perf_counter()
    df = pd.read_parquet(config.HOURLY_PARQUET)
    print(f"Re-read in {time.perf_counter() - t0:.1f} s; {len(df):,} rows, "
          f"{df.memory_usage(deep=True).sum() / 1e6:.0f} MB in memory")
    patients = df.groupby("patient_id", observed=True).first()
    print(patients.groupby("hospital", observed=True).agg(
        patients=("septic_patient", "size"),
        septic=("septic_patient", "sum"),
        positive_at_entry=("positive_at_entry", "sum"),
    ))


if __name__ == "__main__":
    main()
