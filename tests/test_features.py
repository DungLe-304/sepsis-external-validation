"""Unit tests for src/features.py (Phase 2 plan, Task 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.features import last_values, measurement_features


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
