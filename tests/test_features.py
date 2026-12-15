"""Unit tests for src/features.py (Phase 2 plan, Tasks 2–5)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import (
    ID_COLUMNS,
    build_all,
    build_features,
    clinical_scores,
    feature_group,
    feature_sources,
    last_values,
    main,
    measurement_features,
    rolling_vitals,
    select_features,
    static_features,
)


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


# --- static features, scores, assembly and selection (Task 4) ------------------
def raw(pid: str, iculos: range, unit=(1.0, 0.0), **values: list[float]) -> pd.DataFrame:
    """A raw hourly patient as in hourly.parquet: measurements, statics and labels."""
    df = patient(pid, iculos, **values)
    df["Age"] = np.float32(60)
    df["Gender"] = np.float32(1)
    df["Unit1"], df["Unit2"] = np.float32(unit[0]), np.float32(unit[1])
    df["HospAdmTime"] = np.float32(-10)
    df[config.LABEL_COL] = np.int8(0)
    df["septic_patient"] = False
    df["onset_iculos"] = np.float32(np.nan)
    df["positive_at_entry"] = False
    return df


def last_frame(**values: float) -> pd.DataFrame:
    """One row of ``<var>__last`` columns; variables not given are NaN."""
    row = {f"{v}__last": np.float32(values.get(v, np.nan)) for v in config.MEASURED}
    return pd.DataFrame([row])


def test_unit_flags():
    rows = pd.concat([
        raw("p1", range(1, 2), unit=(1.0, 0.0)),
        raw("p2", range(1, 2), unit=(0.0, 1.0)),
        raw("p3", range(1, 2), unit=(np.nan, np.nan)),
    ], ignore_index=True)
    out = static_features(rows)
    assert list(out.columns) == [
        "Age", "Gender", "HospAdmTime", "unit__micu", "unit__sicu", "unit__unknown"
    ]
    assert out[["unit__micu", "unit__sicu", "unit__unknown"]].values.tolist() == [
        [1, 0, 0], [0, 1, 0], [0, 0, 1]
    ]
    assert (out.dtypes == np.float32).all()


def test_unit_unknown_is_in_measurement_group():
    assert feature_group("unit__unknown") == "measurement"
    assert feature_group("unit__micu") == "static"
    assert feature_group("unit__sicu") == "static"


def test_feature_group_of_each_family():
    expected = {
        "HR__last": "last", "Bilirubin_direct__last": "last",
        "HR__hours_since": "measurement", "WBC__count24h": "measurement",
        "HR__slope12h": "rolling", "SBP__mean6h": "rolling",
        "Age": "static", "Gender": "static", "HospAdmTime": "static",
        "score__sirs": "score", "ICULOS": "time",
    }
    assert {c: feature_group(c) for c in expected} == expected
    with pytest.raises(ValueError):
        feature_group("septic_patient")


def test_sirs_counts_met_criteria():
    assert clinical_scores(last_frame(Temp=38.5, HR=95, Resp=18))["score__sirs"].iloc[0] == 2
    # Thresholds are strict: exactly 38 / 90 / 20 / 12 do not count.
    assert clinical_scores(last_frame(Temp=38, HR=90, Resp=20, WBC=12))["score__sirs"].iloc[0] == 0
    # PaCO2 < 32 meets the respiratory criterion; WBC < 4 meets the WBC criterion.
    assert clinical_scores(last_frame(PaCO2=31, WBC=3.5))["score__sirs"].iloc[0] == 2
    assert clinical_scores(last_frame(Temp=35.5, HR=120, Resp=25, WBC=15))["score__sirs"].iloc[0] == 4


def test_qsofa_partial():
    assert clinical_scores(last_frame(Resp=22, SBP=100))["score__qsofa_partial"].iloc[0] == 2
    assert clinical_scores(last_frame(Resp=21, SBP=101))["score__qsofa_partial"].iloc[0] == 0
    assert clinical_scores(last_frame())["score__qsofa_partial"].iloc[0] == 0


def test_shock_index_nan_when_sbp_zero_or_missing():
    scores = clinical_scores(pd.concat([
        last_frame(HR=100, SBP=125), last_frame(HR=100, SBP=0), last_frame(HR=100)
    ], ignore_index=True))
    si = scores["score__shock_index"]
    assert si.iloc[0] == pytest.approx(0.8)
    assert si.iloc[1:].isna().all()
    assert (scores.dtypes == np.float32).all()


def test_build_features_columns_and_dtypes():
    df = raw("p1", range(1, 4), HR=[80.0, 90.0, 100.0])
    out = build_features(df)
    assert list(out.columns[: len(ID_COLUMNS)]) == ID_COLUMNS
    assert len(out.columns) == len(ID_COLUMNS) + 191
    assert out[config.TIME_COL].dtype == np.int16
    assert out[config.LABEL_COL].dtype == np.int8
    assert (out.drop(columns=ID_COLUMNS).dtypes == np.float32).all()


def test_build_features_cleans_and_can_skip_calcium():
    df = raw("p1", range(1, 3), Calcium=[1.17, np.nan], Temp=[50.0, 37.0])
    out = build_features(df)
    assert out["Calcium__last"].isna().all()
    assert np.isnan(out["Temp__last"].iloc[0]) and out["Temp__last"].iloc[1] == 37.0
    kept = build_features(df, skip=("Calcium",))
    assert kept["Calcium__last"].tolist() == pytest.approx([1.17, 1.17])


def test_build_features_sorts_by_patient_and_hour():
    df = pd.concat([
        raw("p2", range(1, 3), HR=[50.0, np.nan]),
        raw("p1", range(1, 4), HR=[80.0, np.nan, 100.0]),
    ], ignore_index=True)
    shuffled = df.sample(frac=1.0, random_state=config.SEED)
    out = build_features(shuffled)
    assert out["patient_id"].tolist() == ["p1"] * 3 + ["p2"] * 2
    assert out["hour"].tolist() == [0, 1, 2, 0, 1]
    assert out["HR__last"].tolist() == [80.0, 80.0, 100.0, 50.0, 50.0]


def test_default_selection_excludes_iculos_and_whole_stay_columns():
    cols = build_features(raw("p1", range(1, 3))).columns
    selected = select_features(cols)
    for col in ["ICULOS", "septic_patient", "onset_iculos", "positive_at_entry",
                "SepsisLabel", "patient_id", "hospital", "hour"]:
        assert col not in selected
    assert len(selected) == 191
    assert "ICULOS" in select_features(cols, drop_groups=())
    assert len(select_features(cols, drop_groups=())) == 192


def test_select_features_rejects_unknown_columns():
    with pytest.raises(ValueError):
        select_features(["HR__last", "some_new_column"])


def test_select_vitals_only():
    cols = build_features(raw("p1", range(1, 3))).columns
    selected = select_features(cols, variables=config.VITALS)
    assert selected
    for col in selected:
        assert feature_group(col) == "static" or set(feature_sources(col)) <= set(config.VITALS)
    assert "score__shock_index" in selected and "score__qsofa_partial" in selected
    assert "score__sirs" not in selected  # SIRS uses WBC and PaCO2 (labs)
    assert "unit__unknown" not in selected  # measurement group, not derived from vitals


def test_drop_measurement_group():
    cols = build_features(raw("p1", range(1, 3))).columns
    selected = select_features(cols, drop_groups=("time", "measurement"))
    assert not [c for c in selected if c.endswith(("__hours_since", "__count24h"))]
    assert "unit__unknown" not in selected
    assert "unit__micu" in selected
    assert len(selected) == 191 - 69


# --- build script (Task 5) ------------------------------------------------------
def two_hospitals() -> pd.DataFrame:
    """Hospital B rows first, so the per-hospital build has to restore the order."""
    a = raw("p000001", range(1, 5), HR=[80.0, np.nan, 90.0, np.nan], Calcium=[1.1, 8.5, np.nan, np.nan])
    b = raw("p100001", range(3, 6), HR=[np.nan, 70.0, 75.0])
    b["hospital"] = "B"
    return pd.concat([b, a], ignore_index=True)


def test_build_all_matches_single_build():
    df = two_hospitals()
    pd.testing.assert_frame_equal(
        build_all(df).reset_index(drop=True), build_features(df).reset_index(drop=True)
    )


def test_main_writes_features_and_cleaning_report(tmp_path):
    hourly = tmp_path / "hourly.parquet"
    two_hospitals().to_parquet(hourly, index=False)
    features_path = tmp_path / "features.parquet"
    main(hourly_path=hourly, features_path=features_path, tables_dir=tmp_path / "tables")

    out = pd.read_parquet(features_path)
    assert out.shape == (7, len(ID_COLUMNS) + 191)
    assert (out.drop(columns=ID_COLUMNS).dtypes == np.float32).all()
    report = pd.read_csv(tmp_path / "tables" / "cleaning_report.csv")
    calcium_a = report[(report["variable"] == "Calcium") & (report["hospital"] == "A")]
    assert calcium_a["n_set_nan"].tolist() == [1]
