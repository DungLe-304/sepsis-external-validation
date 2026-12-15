"""Tests for src/clean.py: fixed cleaning rules (decisions 0007, 0008)."""
import numpy as np
import pandas as pd
import pytest

from src.clean import clean


def frame(**cols) -> pd.DataFrame:
    """Hourly-like frame: given columns plus hospital (default A) and a plausible Age."""
    df = pd.DataFrame(cols)
    if "hospital" not in df:
        df["hospital"] = "A"
    if "Age" not in df:
        df["Age"] = 60.0
    return df


def test_values_outside_range_become_nan():
    out, _ = clean(frame(Temp=[37.0, 50.0, 20.0]))
    assert out["Temp"].tolist()[0] == 37.0
    assert out["Temp"].iloc[1:].isna().all()


def test_bounds_are_inclusive():
    out, _ = clean(frame(FiO2=[0.20, 1.00]))
    assert out["FiO2"].tolist() == [0.20, 1.00]


def test_ionized_calcium_cluster_becomes_nan():
    out, _ = clean(frame(Calcium=[1.17, 8.4]))
    assert np.isnan(out["Calcium"].iloc[0])
    assert out["Calcium"].iloc[1] == 8.4


def test_one_sided_bounds():
    out, _ = clean(frame(HCO3=[0.0, 55.0], Resp=[100.0, 1.0]))
    assert np.isnan(out["HCO3"].iloc[0]) and out["HCO3"].iloc[1] == 55.0
    assert np.isnan(out["Resp"].iloc[0]) and out["Resp"].iloc[1] == 1.0


def test_existing_nan_is_not_counted():
    _, report = clean(frame(Temp=[np.nan, 37.0]))
    assert report.set_index(["variable", "hospital"]).loc[("Temp", "A"), "n_set_nan"] == 0


def test_age_capped_at_89():
    out, report = clean(frame(Temp=[37.0, 37.0], Age=[95.0, 60.0]))
    assert out["Age"].tolist() == [89.0, 60.0]
    assert report.set_index(["variable", "hospital"]).loc[("Age", "A"), "n_capped"] == 1


def test_report_counts_per_hospital():
    df = frame(Temp=[37.0, 50.0, 10.0, 99.0], hospital=["A", "B", "B", "A"])
    _, report = clean(df)
    r = report.set_index(["variable", "hospital"])
    assert r.loc[("Temp", "B"), "n_set_nan"] == 2
    assert r.loc[("Temp", "A"), "n_set_nan"] == 1


def test_input_frame_not_modified():
    df = frame(Temp=[50.0], Age=[95.0])
    clean(df)
    assert df["Temp"].iloc[0] == 50.0 and df["Age"].iloc[0] == 95.0


def test_skip_leaves_variable_uncorrected():
    out, report = clean(frame(Calcium=[1.17, 8.4], Temp=[50.0, 37.0]), skip=("Calcium",))
    assert out["Calcium"].tolist() == [1.17, 8.4]
    assert np.isnan(out["Temp"].iloc[0])
    assert "Calcium" not in set(report["variable"])


def test_dtype_preserved():
    df = frame(Temp=np.array([37.0, 50.0], dtype=np.float32))
    out, _ = clean(df)
    assert out["Temp"].dtype == np.float32
