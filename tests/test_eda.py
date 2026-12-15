"""Tests for src/eda.py: patient summaries, missingness and standardized mean differences.

All expected values are computed by hand from the tiny frames below.
"""
import math

import numpy as np
import pandas as pd
import pytest

from src.eda import (
    hospital_overview,
    label_rate_by_iculos,
    record_length_summary,
    missingness_by_hospital,
    patient_table,
    smd,
    smd_table,
)


def hourly(rows: list[tuple]) -> pd.DataFrame:
    """Build a minimal hourly frame: (patient_id, hospital, ICULOS, SepsisLabel, HR)."""
    df = pd.DataFrame(rows, columns=["patient_id", "hospital", "ICULOS", "SepsisLabel", "HR"])
    df["hour"] = df.groupby("patient_id").cumcount()
    first_pos = df[df["SepsisLabel"] == 1].groupby("patient_id")["ICULOS"].min()
    df["septic_patient"] = df["patient_id"].isin(first_pos.index)
    df["onset_iculos"] = df["patient_id"].map(first_pos + 6)
    first_label = df.groupby("patient_id")["SepsisLabel"].transform("first")
    df["positive_at_entry"] = first_label == 1
    return df


@pytest.fixture
def toy() -> pd.DataFrame:
    return hourly([
        # A: p1 non-septic, 3 rows from ICULOS 1
        ("p1", "A", 1, 0, 80.0), ("p1", "A", 2, 0, np.nan), ("p1", "A", 3, 0, 90.0),
        # A: p2 septic from ICULOS 6, record starts late (ICULOS 5)
        ("p2", "A", 5, 0, 100.0), ("p2", "A", 6, 1, np.nan),
        # B: p3 positive at entry (ICULOS 1), 2 rows
        ("p3", "B", 1, 1, np.nan), ("p3", "B", 2, 1, np.nan),
    ])


# ---- patient_table ------------------------------------------------------------

def test_patient_table_has_one_row_per_patient_with_stay_descriptors(toy):
    pt = patient_table(toy).set_index("patient_id")
    assert list(pt.index) == ["p1", "p2", "p3"]
    assert pt.loc["p1", "n_hours"] == 3
    assert pt.loc["p2", "first_iculos"] == 5
    assert pt.loc["p2", "last_iculos"] == 6
    assert pt.loc["p2", "onset_iculos"] == 12  # 6 + 6
    assert bool(pt.loc["p3", "positive_at_entry"]) is True
    assert pt.loc["p3", "hospital"] == "B"


# ---- hospital_overview --------------------------------------------------------

def test_hospital_overview_counts_patients_rows_and_prevalence(toy):
    ov = hospital_overview(toy)
    assert ov.loc["A", "patients"] == 2
    assert ov.loc["A", "rows"] == 5
    assert ov.loc["A", "septic_patients"] == 1
    assert ov.loc["A", "septic_patient_pct"] == pytest.approx(50.0)
    assert ov.loc["A", "positive_row_pct"] == pytest.approx(20.0)  # 1 of 5 rows
    assert ov.loc["A", "late_start_patients"] == 1                  # p2 starts at ICULOS 5
    assert ov.loc["B", "positive_at_entry"] == 1
    assert ov.loc["B", "positive_row_pct"] == pytest.approx(100.0)


def test_hospital_overview_counts_early_onset_within_first_12_icu_hours(toy):
    # p2 onset = 12 (counts, boundary inclusive); p3 onset = 1 + 6 = 7 (counts)
    df = pd.concat([toy, hourly([("p4", "B", 10, 1, 70.0)])], ignore_index=True)  # p4 onset 16: no
    ov = hospital_overview(df)
    assert ov.loc["A", "early_onset_patients"] == 1
    assert ov.loc["B", "early_onset_patients"] == 1


# ---- missingness_by_hospital --------------------------------------------------

def test_missingness_by_hospital_is_row_fraction_missing(toy):
    miss = missingness_by_hospital(toy, ["HR"])
    assert miss.loc["HR", "A"] == pytest.approx(2 / 5)  # p1 row 2, p2 row 2
    assert miss.loc["HR", "B"] == pytest.approx(1.0)


# ---- smd ----------------------------------------------------------------------

def test_smd_matches_hand_computed_value():
    # means 1 and 3, sample variances 2 and 2 -> (1 - 3) / sqrt(2) = -1.4142
    assert smd(np.array([0.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(-math.sqrt(2))


def test_smd_ignores_missing_values():
    assert smd(np.array([0.0, 2.0, np.nan]), np.array([np.nan, 2.0, 4.0])) == pytest.approx(-math.sqrt(2))


def test_smd_is_nan_when_one_group_has_no_observations():
    # e.g. EtCO2 is never recorded in hospital A
    assert math.isnan(smd(np.array([np.nan, np.nan]), np.array([30.0, 35.0])))


# ---- smd_table ----------------------------------------------------------------

def test_smd_table_uses_patient_level_medians_not_rows():
    # A patient medians: p1 = median(10,10,10,100) = 10, p2 = 20  -> mean 15, var 50
    # B patient medians: p3 = 30, p4 = 40                         -> mean 35, var 50
    # SMD = (15 - 35) / sqrt(50) = -2.828; a row-level mean for A would be 30 instead.
    df = hourly([
        ("p1", "A", 1, 0, 10.0), ("p1", "A", 2, 0, 10.0), ("p1", "A", 3, 0, 10.0), ("p1", "A", 4, 0, 100.0),
        ("p2", "A", 1, 0, 20.0),
        ("p3", "B", 1, 0, 30.0),
        ("p4", "B", 1, 0, 40.0),
    ])
    tab = smd_table(df, ["HR"])
    assert tab.loc["HR", "mean_A"] == pytest.approx(15.0)
    assert tab.loc["HR", "mean_B"] == pytest.approx(35.0)
    assert tab.loc["HR", "smd"] == pytest.approx(-20 / math.sqrt(50))
    assert tab.loc["HR", "n_patients_A"] == 2


# ---- record_length_summary -----------------------------------------------------

def test_record_length_summary_splits_by_hospital_and_sepsis_status(toy):
    s = record_length_summary(toy).set_index(["hospital", "septic_patient"])
    assert s.loc[("A", False), "patients"] == 1
    assert s.loc[("A", False), "min_hours"] == 3
    assert s.loc[("A", True), "max_hours"] == 2
    # p2: last ICULOS 6, onset 12 -> record ends 6 h before onset
    assert s.loc[("A", True), "end_minus_onset_median"] == -6
    assert math.isnan(s.loc[("A", False), "end_minus_onset_median"])
    assert s.loc[("A", False), "pct_le_60h"] == pytest.approx(100.0)


# ---- label_rate_by_iculos (Phase 2 Task 7, decision 0006) -----------------------
def test_label_rate_by_iculos(toy):
    # Bins are (lo, hi], as in decision 0006: "0-12" = ICULOS 1..12.
    # A: ICULOS 1, 2, 3 | 5, 6 (6 positive) | none. B: ICULOS 1, 2 (both positive).
    out = label_rate_by_iculos(toy, edges=(0, 3, 6, 400))
    assert list(out.columns) == ["hospital", "iculos_bin", "rows", "positive_rows", "positive_pct"]
    assert out["hospital"].tolist() == ["A", "A", "A", "B", "B", "B"]
    assert out["iculos_bin"].tolist() == ["0-3", "3-6", "6-400"] * 2
    assert out["rows"].tolist() == [3, 2, 0, 2, 0, 0]
    assert out["positive_rows"].tolist() == [0, 1, 0, 2, 0, 0]
    pct = out["positive_pct"]
    assert pct.iloc[[0, 1, 3]].tolist() == [0.0, 50.0, 100.0]
    assert pct.iloc[[2, 4, 5]].isna().all()  # empty bins: no rate


def test_label_rate_by_iculos_default_bins(toy):
    out = label_rate_by_iculos(toy)
    assert out["iculos_bin"].unique().tolist() == [
        "0-12", "12-24", "24-36", "36-48", "48-60", "60-72", "72-120", "120-400"
    ]
    assert out["rows"].sum() == len(toy)


def test_label_rate_by_iculos_rejects_iculos_outside_edges(toy):
    with pytest.raises(ValueError):
        label_rate_by_iculos(toy, edges=(0, 3))   # ICULOS 5, 6 > 3
    with pytest.raises(ValueError):
        label_rate_by_iculos(toy, edges=(1, 400))  # ICULOS 1 is not > 1
