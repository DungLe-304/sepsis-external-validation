"""Tests for src/utility.py against the official 2019 scoring code (decision 0017).

The reference implementation is vendored, unmodified, in tests/reference/
(commit 467c49b). It works on 0-based row index; src/utility.py works on
ICULOS - onset_iculos (decision 0004). The two must agree to 1e-9.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.utility import (
    best_threshold,
    normalized_utility,
    patient_utilities,
    row_utilities,
    utility_curve,
)
from tests.reference.evaluate_sepsis_score import (
    compute_prediction_utility,
    evaluate_sepsis_score,
)

TOL = 1e-9


def synthetic_cohort(n: int, seed: int = config.SEED) -> pd.DataFrame:
    """Patients with lengths 8-60, half septic, some positive at the first row,
    and records starting at ICULOS 1 or 50 (late start)."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n):
        length = int(rng.integers(8, 61))
        start = 1 if i % 2 == 0 else 50
        label = np.zeros(length, dtype=np.int8)
        onset = np.nan
        if i % 3 != 0:  # two thirds septic
            # first positive row: 0 for every 5th patient, else anywhere
            first = 0 if i % 5 == 0 else int(rng.integers(0, length))
            label[first:] = 1
            onset = start + first + config.LABEL_SHIFT_HOURS
        parts.append(pd.DataFrame({
            "patient_id": f"p{i:04d}",
            "hour": np.arange(length, dtype=np.int16),
            config.TIME_COL: np.arange(start, start + length, dtype=np.int16),
            config.LABEL_COL: label,
            "onset_iculos": np.float32(onset),
        }))
    return pd.concat(parts, ignore_index=True)


def official_per_patient(meta: pd.DataFrame, alert: np.ndarray) -> pd.Series:
    out = {}
    for pid, idx in meta.groupby("patient_id", sort=False).indices.items():
        labels = meta[config.LABEL_COL].to_numpy()[idx]
        out[pid] = compute_prediction_utility(labels, alert[idx].astype(int))
    return pd.Series(out)


def write_psv(meta: pd.DataFrame, alert: np.ndarray, root: Path) -> tuple[Path, Path]:
    labels_dir, preds_dir = root / "labels", root / "predictions"
    labels_dir.mkdir()
    preds_dir.mkdir()
    for pid, idx in meta.groupby("patient_id", sort=False).indices.items():
        lab = meta[config.LABEL_COL].to_numpy()[idx]
        pred = alert[idx].astype(int)
        pd.DataFrame({"SepsisLabel": lab}).to_csv(labels_dir / f"{pid}.psv", sep="|", index=False)
        pd.DataFrame({"PredictedProbability": pred.astype(float), "PredictedLabel": pred}).to_csv(
            preds_dir / f"{pid}.psv", sep="|", index=False)
    return labels_dir, preds_dir


def random_alerts(meta: pd.DataFrame, seed: int = config.SEED) -> np.ndarray:
    return np.random.default_rng(seed + 1).random(len(meta)) < 0.3


def test_matches_official_per_patient():
    meta = synthetic_cohort(300)
    alert = random_alerts(meta)
    ours = patient_utilities(meta, alert)["observed"]
    ref = official_per_patient(meta, alert)
    np.testing.assert_allclose(ours.loc[ref.index].to_numpy(), ref.to_numpy(), atol=TOL, rtol=0)


def test_matches_official_normalized(tmp_path):
    meta = synthetic_cohort(300)
    alert = random_alerts(meta)
    labels_dir, preds_dir = write_psv(meta, alert, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = evaluate_sepsis_score(str(labels_dir), str(preds_dir))[-1]
    assert abs(normalized_utility(patient_utilities(meta, alert)) - ref) < TOL


@pytest.mark.skipif(not config.HOURLY_PARQUET.exists(), reason="hourly.parquet not built")
def test_matches_official_real_patients(tmp_path):
    cols = ["patient_id", "hour", config.TIME_COL, config.LABEL_COL, "septic_patient", "onset_iculos"]
    df = pd.read_parquet(config.HOURLY_PARQUET, columns=cols)
    df["patient_id"] = df["patient_id"].astype(str)
    pts = df.groupby("patient_id")["septic_patient"].first()
    rng = np.random.default_rng(config.SEED)
    chosen = np.concatenate([
        rng.choice(pts.index[pts].to_numpy(), 15, replace=False),
        rng.choice(pts.index[~pts].to_numpy(), 15, replace=False),
    ])
    meta = df[df["patient_id"].isin(chosen)].sort_values(["patient_id", "hour"]).reset_index(drop=True)
    alert = random_alerts(meta)
    ours = patient_utilities(meta, alert)["observed"]
    ref = official_per_patient(meta, alert)
    np.testing.assert_allclose(ours.loc[ref.index].to_numpy(), ref.to_numpy(), atol=TOL, rtol=0)

    labels_dir, preds_dir = write_psv(meta, alert, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_norm = evaluate_sepsis_score(str(labels_dir), str(preds_dir))[-1]
    assert abs(normalized_utility(patient_utilities(meta, alert)) - ref_norm) < TOL


def test_best_is_one_inaction_is_zero():
    meta = synthetic_cohort(100)
    dt = meta[config.TIME_COL].to_numpy(float) - meta["onset_iculos"].to_numpy(float)
    best_alert = (dt >= -12) & (dt <= 3)  # NaN comparisons are False
    assert abs(normalized_utility(patient_utilities(meta, best_alert)) - 1.0) < TOL
    never = np.zeros(len(meta), dtype=bool)
    assert abs(normalized_utility(patient_utilities(meta, never))) < TOL


def test_row_utilities_shapes_and_nonseptic_values():
    meta = synthetic_cohort(30)
    u_pos, u_neg = row_utilities(meta)
    assert u_pos.shape == u_neg.shape == (len(meta),)
    nonseptic = meta["onset_iculos"].isna().to_numpy()
    assert np.all(u_pos[nonseptic] == config.UTILITY["u_fp"])
    assert np.all(u_neg[nonseptic] == config.UTILITY["u_tn"])


@pytest.mark.parametrize("kind", ["integer", "float_ties"])
def test_curve_equals_bruteforce_with_ties(kind):
    meta = synthetic_cohort(120)
    rng = np.random.default_rng(7)
    if kind == "integer":
        scores = rng.integers(0, 5, len(meta)).astype(np.float32)
    else:
        scores = rng.choice(rng.random(40), len(meta)).astype(np.float32)
    thr, norm, unnorm = utility_curve(meta, scores)
    assert np.all(np.diff(thr) > 0), "thresholds ascending and distinct"
    for t, n_val, u_val in zip(thr, norm, unnorm):
        per = patient_utilities(meta, scores >= t)
        assert abs(normalized_utility(per) - n_val) < TOL
        assert abs((per["observed"].sum() - per["inaction"].sum()) - u_val) < 1e-7


def test_curve_includes_never_alert():
    meta = synthetic_cohort(50)
    scores = np.random.default_rng(3).random(len(meta)).astype(np.float32)
    thr, norm, unnorm = utility_curve(meta, scores)
    assert math.isinf(thr[-1]) and thr[-1] > 0
    assert norm[-1] == 0.0 and unnorm[-1] == 0.0

    nonseptic = meta[meta["onset_iculos"].isna()].reset_index(drop=True)
    s = np.random.default_rng(4).random(len(nonseptic)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no RuntimeWarning from a division by zero
        assert best_threshold(nonseptic, s) == math.inf


def test_best_threshold_matches_curve_argmax_and_prefers_higher_tau():
    meta = synthetic_cohort(150)
    scores = np.random.default_rng(5).integers(0, 4, len(meta)).astype(np.float32)
    thr, norm, _ = utility_curve(meta, scores)
    best = best_threshold(meta, scores)
    assert norm[thr == best][0] == pytest.approx(np.nanmax(norm), abs=TOL)
    # Exact tie: τ = 1 alerts only septic rows after the window (utility 0 either way),
    # so it ties with never alert; τ = 0 adds false alarms. The tie must go to +inf.
    dt = meta[config.TIME_COL].to_numpy(float) - meta["onset_iculos"].to_numpy(float)
    nonseptic = np.isnan(dt)
    after = ~nonseptic & (dt > 3)
    assert after.any()
    sub = meta[nonseptic | after].reset_index(drop=True)
    tie_scores = np.where(after[nonseptic | after], 1.0, 0.0).astype(np.float32)
    thr_s, _, unnorm_s = utility_curve(sub, tie_scores)
    assert unnorm_s[thr_s == 1.0][0] == 0.0 and unnorm_s[0] < 0
    assert best_threshold(sub, tie_scores) == math.inf


def test_normalized_utility_nan_when_denominator_zero():
    meta = synthetic_cohort(60)
    nonseptic = meta[meta["onset_iculos"].isna()].reset_index(drop=True)
    alert = np.ones(len(nonseptic), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(normalized_utility(patient_utilities(nonseptic, alert)))


def test_normalized_utility_patient_weights():
    meta = synthetic_cohort(40)
    alert = random_alerts(meta)
    per = patient_utilities(meta, alert)
    w = np.ones(len(per))
    assert normalized_utility(per, w) == pytest.approx(normalized_utility(per), abs=TOL)
    w2 = np.r_[2.0, np.ones(len(per) - 1)]
    doubled = pd.concat([per, per.iloc[[0]]])
    assert normalized_utility(per, w2) == pytest.approx(normalized_utility(doubled), abs=TOL)


def test_float64_scores_rejected():
    meta = synthetic_cohort(10)
    with pytest.raises(TypeError):
        utility_curve(meta, np.zeros(len(meta), dtype=np.float64))
    with pytest.raises(TypeError):
        best_threshold(meta, np.zeros(len(meta), dtype=np.float64))


def test_nan_scores_rejected():
    meta = synthetic_cohort(10)
    scores = np.zeros(len(meta), dtype=np.float32)
    scores[0] = np.nan
    with pytest.raises(ValueError):
        utility_curve(meta, scores)
