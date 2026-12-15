"""Unit tests for src/features.py (Phase 2 plan, Tasks 2–3)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import last_values, measurement_features, rolling_vitals


def patient(pid: str, iculos: range, **values: list[float]) -> pd.DataFrame:
    """One patient's rows; every measured variable not given is all-NaN."""
    n = len(iculos)
    df = pd.DataFrame({
        "patient_id": pid,
        "hospital": "A",
        "hour": np.arange(n, dtype=np.int16),
        config.TIME_COL: np.array(iculos, dtype=np.int16),
    })
    for var in config.MEASURED:
        df[var] = np.asarray(values.get(var, [np.nan] * n), dtype=np.float32)
    return df


def two_patients() -> pd.DataFrame:
    """Patient 1 has HR 100 at its last row; patient 2 never has HR."""
    p1 = patient("p1", range(1, 4), HR=[80.0, 90.0, 100.0])
    p2 = patient("p2", range(1, 4))
    return pd.concat([p1, p2], ignore_index=True)


def test_output_columns_dtype_and_index():
    df = patient("p1", range(1, 4), HR=[80.0, np.nan, 100.0])
    df.index = [10, 11, 12]
    last = last_values(df)
    meas = measurement_features(df)
    assert list(last.columns) == [f"{v}__last" for v in config.MEASURED]
    assert list(meas.columns) == (
        [f"{v}__hours_since" for v in config.MEASURED]
        + [f"{v}__count24h" for v in config.MEASURED]
    )
    for out in (last, meas):
        assert out.index.equals(df.index)
        assert (out.dtypes == np.float32).all()


def test_last_value_carries_forward_within_patient():
    df = patient("p1", range(1, 5), HR=[np.nan, 80.0, np.nan, 90.0])
    assert last_values(df)["HR__last"].tolist()[1:] == [80.0, 80.0, 90.0]
    assert np.isnan(last_values(df)["HR__last"].iloc[0])


def test_ffill_does_not_cross_patients():
    out = last_values(two_patients())
    assert out["HR__last"].iloc[2] == 100.0
    assert out["HR__last"].iloc[3:].isna().all()


def test_measurement_features_do_not_cross_patients():
    out = measurement_features(two_patients())
    assert out["HR__hours_since"].iloc[3:].isna().all()
    assert (out["HR__count24h"].iloc[3:] == 0).all()


def test_count24h_does_not_cross_patients():
    # Patient 1 is longer than the 24-row window, so a lag that ignores patient
    # boundaries would subtract patient 1's counts from patient 2's rows.
    p1 = patient("p1", range(1, 31), HR=[70.0] * 30)
    p2 = patient("p2", range(1, 6))
    out = measurement_features(pd.concat([p1, p2], ignore_index=True))["HR__count24h"]
    assert out.iloc[29] == 24
    assert (out.iloc[30:] == 0).all()


def test_hours_since_uses_iculos_and_caps_at_48():
    iculos = range(5, 61)  # record starts late, at ICULOS 5
    hr = [np.nan] * len(iculos)
    hr[0] = 80.0
    out = measurement_features(patient("p1", iculos, HR=hr))["HR__hours_since"]
    at = dict(zip(iculos, out))
    assert at[5] == 0.0
    assert at[30] == 25.0
    assert at[52] == 47.0
    assert at[53] == 48.0
    assert at[60] == 48.0  # 55 h, capped


def test_hours_since_nan_before_first_observation():
    df = patient("p1", range(1, 6), HR=[np.nan, np.nan, 80.0, np.nan, np.nan])
    out = measurement_features(df)["HR__hours_since"]
    assert out.iloc[:2].isna().all()
    assert out.iloc[2:].tolist() == [0.0, 1.0, 2.0]


def test_never_measured_variable_is_nan_and_zero_count():
    out = measurement_features(patient("p1", range(1, 4)))
    assert out["EtCO2__hours_since"].isna().all()
    assert (out["EtCO2__count24h"] == 0).all()


def test_count24h_counts_last_24_rows():
    iculos = range(5, 35)  # 30 rows, record starts at ICULOS 5
    out = measurement_features(patient("p1", iculos, HR=[70.0] * 30))["HR__count24h"]
    assert out.iloc[4] == 5    # row 5
    assert out.iloc[23] == 24  # row 24
    assert out.iloc[29] == 24  # row 30: only the last 24 rows count


def test_count24h_ignores_missing_values():
    hr = [70.0, np.nan, 70.0, np.nan]
    out = measurement_features(patient("p1", range(1, 5), HR=hr))["HR__count24h"]
    assert out.tolist() == [1.0, 1.0, 2.0, 2.0]


# --- rolling_vitals (Task 3) --------------------------------------------------
STATS = ("mean", "min", "max", "std", "slope")


def at_row(df: pd.DataFrame, row: int, col: str) -> float:
    """Value of ``col`` at 1-based ``row`` of rolling_vitals(df)."""
    return float(rolling_vitals(df)[col].iloc[row - 1])


def test_rolling_columns_order_and_dtype():
    out = rolling_vitals(patient("p1", range(1, 4), HR=[80.0, 90.0, 100.0]))
    assert list(out.columns) == [
        f"{v}__{s}{w}h" for v in config.VITALS for w in (6, 12) for s in STATS
    ]
    assert len(out.columns) == 80
    assert (out.dtypes == np.float32).all()


def test_rolling_mean_min_max_over_observed_values():
    df = patient("p1", range(1, 4), HR=[80.0, np.nan, 100.0])
    assert at_row(df, 3, "HR__mean6h") == 90.0
    assert at_row(df, 3, "HR__min6h") == 80.0
    assert at_row(df, 3, "HR__max6h") == 100.0


def test_slope_matches_hand_value():
    assert at_row(patient("p1", range(1, 4), HR=[80.0, 90.0, 100.0]), 3, "HR__slope6h") == 10.0
    # Observed points only: (1, 80) and (3, 100).
    assert at_row(patient("p1", range(1, 4), HR=[80.0, np.nan, 100.0]), 3, "HR__slope6h") == 10.0
    # Least squares, not last minus first: points (1, 80), (2, 90), (3, 110) give 15.
    assert at_row(patient("p1", range(1, 4), HR=[80.0, 90.0, 110.0]), 3, "HR__slope6h") == pytest.approx(15.0)
    # Record starting late: the slope is the same against ICULOS 5..7.
    assert at_row(patient("p1", range(5, 8), HR=[80.0, 90.0, 100.0]), 3, "HR__slope6h") == 10.0


def test_std_is_sample_std():
    df = patient("p1", range(1, 4), HR=[80.0, 90.0, 100.0])
    assert at_row(df, 3, "HR__std6h") == pytest.approx(10.0)


def test_std_and_slope_nan_with_one_observation():
    df = patient("p1", range(1, 5), HR=[np.nan, 80.0, np.nan, np.nan])
    out = rolling_vitals(df)
    assert out[["HR__std6h", "HR__slope6h", "HR__std12h", "HR__slope12h"]].isna().all().all()
    assert out["HR__mean6h"].iloc[1:].tolist() == [80.0, 80.0, 80.0]
    one_row = rolling_vitals(patient("p1", range(1, 2), HR=[80.0]))
    assert np.isnan(one_row["HR__std6h"].iloc[0]) and np.isnan(one_row["HR__slope6h"].iloc[0])
    assert one_row["HR__mean6h"].iloc[0] == 80.0


def test_window_drops_old_values():
    df = patient("p1", range(1, 9), HR=[200.0] + [80.0] * 7)
    assert at_row(df, 6, "HR__max6h") == 200.0  # rows 1..6
    assert at_row(df, 8, "HR__max6h") == 80.0   # rows 3..8
    assert at_row(df, 8, "HR__max12h") == 200.0


def test_rolling_does_not_cross_patients():
    p1 = patient("p1", range(1, 31), HR=[70.0 + i for i in range(30)])
    p2 = patient("p2", range(1, 6), HR=[np.nan, np.nan, 100.0, np.nan, np.nan])
    out = rolling_vitals(pd.concat([p1, p2], ignore_index=True))
    p2_out = out.iloc[30:]
    assert p2_out.filter(like="HR__").iloc[:2].isna().all().all()
    assert p2_out["HR__mean12h"].iloc[2:].tolist() == [100.0, 100.0, 100.0]
    assert p2_out[["HR__std12h", "HR__slope12h"]].isna().all().all()


def test_unmeasured_variable_gives_all_nan_without_warning():
    df = patient("p1", range(1, 15), HR=[80.0] * 14)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = rolling_vitals(df)
    assert out.filter(like="EtCO2__").isna().all().all()
