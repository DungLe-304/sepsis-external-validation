"""Patient-level splits (decision 0010; AGENTS.md hard constraint 2).

Per hospital, independently: an 80/20 train/test split of patients stratified by
``septic_patient``, then 5-fold StratifiedGroupKFold on the training patients
(groups = patient). Every split is made on the one-row-per-patient table, so all hours
of a patient always land on the same side.

Run ``python -m src.splits`` to write ``data/processed/splits.parquet`` and
``results/tables/split_summary.csv``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src import config
from src.eda import patient_table

SPLITS_COLUMNS = ["patient_id", "hospital", "septic_patient", "split", "fold"]
TEST_FOLD = -1


def make_splits(
    patients: pd.DataFrame,
    test_size: float = 0.2,
    n_folds: int = 5,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Assign each patient to ``split`` "train"/"test" and a CV ``fold``.

    Args:
        patients: one row per patient with ``patient_id``, ``hospital``, ``septic_patient``
            (e.g. :func:`src.eda.patient_table`).

    Returns:
        ``SPLITS_COLUMNS``, sorted by hospital and patient. ``fold`` is 0..n_folds-1 for
        training patients and -1 for test patients. Each hospital is split on its own
        and sorted by patient first, so the result does not depend on row order or on
        the other hospital.
    """
    parts = []
    for hospital in sorted(patients["hospital"].astype(str).unique()):
        hosp = patients.loc[patients["hospital"].astype(str) == hospital, SPLITS_COLUMNS[:3]].copy()
        hosp["patient_id"] = hosp["patient_id"].astype(str)
        hosp["hospital"] = hospital
        hosp["septic_patient"] = hosp["septic_patient"].astype(bool)
        hosp = hosp.sort_values("patient_id").reset_index(drop=True)

        train_idx, test_idx = train_test_split(
            hosp.index, test_size=test_size, stratify=hosp["septic_patient"], random_state=seed
        )
        hosp["split"] = "train"
        hosp.loc[test_idx, "split"] = "test"
        hosp["fold"] = np.int8(TEST_FOLD)

        train = hosp.loc[np.sort(train_idx)]
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (_, val) in enumerate(
            cv.split(train, train["septic_patient"], groups=train["patient_id"])
        ):
            hosp.loc[train.index[val], "fold"] = fold
        parts.append(hosp)

    return pd.concat(parts, ignore_index=True)[SPLITS_COLUMNS]


def split_summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Patients, septic patients and septic % per hospital x split x fold."""
    out = (
        splits.groupby(["hospital", "split", "fold"])
        .agg(patients=("patient_id", "size"), septic=("septic_patient", "sum"))
        .reset_index()
    )
    out["septic_pct"] = 100 * out["septic"] / out["patients"]
    return out


def main(
    hourly_path: Path = config.HOURLY_PARQUET,
    splits_path: Path = config.SPLITS_PARQUET,
    tables_dir: Path = config.TABLES_DIR,
) -> None:
    """Write splits.parquet and split_summary.csv, and print the summary."""
    columns = ["patient_id", "hospital", "hour", config.TIME_COL,
               "septic_patient", "onset_iculos", "positive_at_entry"]
    splits = make_splits(patient_table(pd.read_parquet(hourly_path, columns=columns)))
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(splits_path, index=False)

    summary = split_summary(splits)
    tables_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables_dir / "split_summary.csv", index=False)
    print(f"Wrote {splits_path} ({len(splits):,} patients) and {tables_dir / 'split_summary.csv'}")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
