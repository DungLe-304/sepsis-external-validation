"""Tests for src/load.py: raw .psv files -> one hourly DataFrame with patient labels.

Synthetic patients are written to a temporary folder with the real 41-column
header, so every expected value below is derived by hand.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.load import load_all, load_patient


def write_patient(
    raw_dir: Path,
    hospital: str,
    patient_id: str,
    iculos: list[int],
    labels: list[int],
    hr: list[float] | None = None,
) -> Path:
    """Write one synthetic patient file in the PhysioNet layout and return its path."""
    n = len(iculos)
    df = pd.DataFrame(np.nan, index=range(n), columns=config.RAW_COLUMNS)
    df["HR"] = hr if hr is not None else [80.0 + i for i in range(n)]
    df["Age"], df["Gender"], df["HospAdmTime"] = 65.0, 1, -2.5
    df["ICULOS"] = iculos
    df["SepsisLabel"] = labels
    folder = raw_dir / "training" / config.HOSPITAL_DIRS[hospital]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{patient_id}.psv"
    df.to_csv(path, sep="|", index=False, na_rep="NaN")
    return path


# ---- load_patient ------------------------------------------------------------

def test_load_patient_adds_patient_id_hospital_and_zero_based_hour(tmp_path):
    path = write_patient(tmp_path, "A", "p000007", iculos=[1, 2, 3], labels=[0, 0, 0])
    df = load_patient(path, "A")
    assert list(df["patient_id"]) == ["p000007"] * 3
    assert list(df["hospital"]) == ["A"] * 3
    assert list(df["hour"]) == [0, 1, 2]
    assert list(df["HR"]) == [80.0, 81.0, 82.0]


def test_hour_is_row_index_not_iculos_when_record_starts_late(tmp_path):
    # 37% of hospital A records start after ICULOS 1; hour must not be ICULOS - 1.
    path = write_patient(tmp_path, "A", "p000001", iculos=[5, 6, 7], labels=[0, 0, 0])
    df = load_patient(path, "A")
    assert list(df["hour"]) == [0, 1, 2]
    assert list(df["ICULOS"]) == [5, 6, 7]


def test_load_patient_rejects_unexpected_header(tmp_path):
    path = write_patient(tmp_path, "B", "p100001", iculos=[1, 2], labels=[0, 0])
    text = path.read_text().replace("Lactate", "Lactic", 1)
    path.write_text(text)
    with pytest.raises(ValueError, match="header"):
        load_patient(path, "B")


def test_onset_is_first_positive_iculos_plus_six(tmp_path):
    # ICULOS 5..14, label turns on at ICULOS 9 -> onset = 9 + 6 = 15 (not row 4 + 6 = 10).
    path = write_patient(tmp_path, "A", "p000002", iculos=list(range(5, 15)),
                         labels=[0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    df = load_patient(path, "A")
    assert df["septic_patient"].all()
    assert (df["onset_iculos"] == 15).all()
    assert not df["positive_at_entry"].any()


def test_non_septic_patient_has_nan_onset_and_no_flags(tmp_path):
    path = write_patient(tmp_path, "B", "p100002", iculos=[1, 2, 3], labels=[0, 0, 0])
    df = load_patient(path, "B")
    assert not df["septic_patient"].any()
    assert df["onset_iculos"].isna().all()
    assert not df["positive_at_entry"].any()


def test_patient_positive_in_first_row_is_flagged_positive_at_entry(tmp_path):
    # Label already 1 in the first recorded row: true onset may be earlier (left-censored).
    path = write_patient(tmp_path, "B", "p100003", iculos=[3, 4, 5], labels=[1, 1, 1])
    df = load_patient(path, "B")
    assert df["positive_at_entry"].all()
    assert (df["onset_iculos"] == 9).all()  # 3 + 6


def test_measurements_are_float32_and_hospital_is_categorical(tmp_path):
    path = write_patient(tmp_path, "A", "p000003", iculos=[1, 2], labels=[0, 0])
    df = load_patient(path, "A")
    assert all(df[c].dtype == np.float32 for c in config.MEASURED)
    assert isinstance(df["hospital"].dtype, pd.CategoricalDtype)


# ---- load_all ----------------------------------------------------------------

def test_load_all_combines_both_hospitals(tmp_path):
    write_patient(tmp_path, "A", "p000001", iculos=[1, 2], labels=[0, 0])
    write_patient(tmp_path, "A", "p000002", iculos=[1, 2, 3], labels=[0, 1, 1])
    write_patient(tmp_path, "B", "p100001", iculos=[2, 3], labels=[0, 0])
    df = load_all(tmp_path, expected={"A": 2, "B": 1})
    assert len(df) == 7
    assert df.groupby("hospital", observed=True)["patient_id"].nunique().to_dict() == {"A": 2, "B": 1}
    assert df.loc[df["patient_id"] == "p000002", "onset_iculos"].iloc[0] == 8  # 2 + 6


def test_load_all_raises_when_patient_count_differs_from_expected(tmp_path):
    write_patient(tmp_path, "A", "p000001", iculos=[1], labels=[0])
    write_patient(tmp_path, "B", "p100001", iculos=[1], labels=[0])
    with pytest.raises(ValueError, match="A"):
        load_all(tmp_path, expected={"A": 2, "B": 1})


def test_load_all_rows_are_sorted_by_patient_then_hour(tmp_path):
    write_patient(tmp_path, "B", "p100001", iculos=[1, 2], labels=[0, 0])
    write_patient(tmp_path, "A", "p000002", iculos=[1, 2], labels=[0, 0])
    write_patient(tmp_path, "A", "p000001", iculos=[1, 2], labels=[0, 0])
    df = load_all(tmp_path, expected={"A": 2, "B": 1})
    assert list(df["patient_id"]) == ["p000001"] * 2 + ["p000002"] * 2 + ["p100001"] * 2
    assert list(df["hour"]) == [0, 1, 0, 1, 0, 1]


# ---- real data (skipped when not downloaded) ----------------------------------

@pytest.mark.skipif(not (config.RAW_DIR / "training").exists(), reason="raw data not downloaded")
def test_real_data_has_expected_patient_counts():
    for hospital, folder in config.HOSPITAL_DIRS.items():
        n = sum(1 for _ in (config.RAW_DIR / "training" / folder).glob("*.psv"))
        assert n == config.EXPECTED_PATIENTS[hospital]
