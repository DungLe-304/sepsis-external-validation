"""Tests for src/evaluate.py (decision 0017 metric definitions)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config
from src.evaluate import (
    MetricEngine,
    alert_metrics,
    calibration,
    compute_metrics,
    discrimination,
    reliability_table,
)
from tests.test_utility import synthetic_cohort


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@pytest.fixture
def calib_data():
    rng = np.random.default_rng(config.SEED)
    p = rng.beta(1, 15, 20_000)
    y = (rng.random(len(p)) < np.clip(1.4 * p + 0.01, 0, 1)).astype(float)  # miscalibrated
    w = rng.integers(0, 4, len(p)).astype(float)
    return y, p, w


@pytest.mark.parametrize("weighted", [False, True])
def test_calibration_matches_statsmodels(calib_data, weighted):
    y, p, w = calib_data
    w = w if weighted else np.ones_like(y)
    o = _logit(p)
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=o,
                  freq_weights=w).fit(tol=1e-12)
    slope = sm.GLM(y, sm.add_constant(o), family=sm.families.Binomial(),
                   freq_weights=w).fit(tol=1e-12)
    ours = calibration(y, p, w if weighted else None)
    assert ours["cal_intercept"] == pytest.approx(citl.params[0], abs=1e-6)
    assert ours["cal_slope"] == pytest.approx(slope.params[1], abs=1e-6)
    assert ours["cal_intercept_dist"] == pytest.approx(abs(citl.params[0]), abs=1e-6)
    assert ours["cal_slope_dist"] == pytest.approx(abs(slope.params[1] - 1), abs=1e-6)
    assert ours["brier"] == pytest.approx(np.average((p - y) ** 2, weights=w), abs=1e-12)


def test_calibration_slope_near_zero_converges():
    """Uninformative scores with widely spread logits: plain Newton from slope 1
    diverges here; the damped fit must match statsmodels without overflow."""
    import warnings
    rng = np.random.default_rng(1)
    p = rng.random(1500)
    y = (rng.random(1500) < 0.46).astype(float)
    ref = sm.GLM(y, sm.add_constant(_logit(p)), family=sm.families.Binomial()).fit(tol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = calibration(y, p)
    assert out["cal_slope"] == pytest.approx(ref.params[1], abs=1e-6)


def test_perfectly_calibrated_slope_one():
    rng = np.random.default_rng(config.SEED)
    p = rng.beta(1, 10, 200_000)
    y = (rng.random(len(p)) < p).astype(float)
    out = calibration(y, p)
    assert abs(out["cal_slope"] - 1) < 0.05
    assert abs(out["cal_intercept"]) < 0.05


@pytest.mark.parametrize("weighted", [False, True])
def test_discrimination_matches_sklearn(weighted):
    rng = np.random.default_rng(11)
    y = (rng.random(5000) < 0.05).astype(float)
    s = np.round(rng.random(5000) + y * 0.3, 2).astype(np.float32)  # ties included
    w = rng.integers(0, 3, 5000).astype(float) if weighted else None
    out = discrimination(y, s, w)
    # scikit-learn computes in float32 for float32 input (3e-9 off the exact rational
    # value on this data); a float64 copy has the same ranking.
    s64 = s.astype(np.float64)
    assert out["auroc"] == pytest.approx(roc_auc_score(y, s64, sample_weight=w), abs=1e-12)
    assert out["auprc"] == pytest.approx(average_precision_score(y, s64, sample_weight=w), abs=1e-12)
    assert out["prevalence"] == pytest.approx(np.average(y, weights=w), abs=1e-12)


def hand_cohort() -> tuple[pd.DataFrame, np.ndarray]:
    """P1 septic (onset ICULOS 10), P2 and P3 non-septic; 24 rows = 1 patient-day."""
    p1 = pd.DataFrame({"patient_id": "p1", config.TIME_COL: np.arange(1, 11),
                       config.LABEL_COL: (np.arange(1, 11) >= 4).astype(int), "onset_iculos": 10.0})
    p2 = pd.DataFrame({"patient_id": "p2", config.TIME_COL: np.arange(1, 6),
                       config.LABEL_COL: 0, "onset_iculos": np.nan})
    p3 = pd.DataFrame({"patient_id": "p3", config.TIME_COL: np.arange(1, 10),
                       config.LABEL_COL: 0, "onset_iculos": np.nan})
    meta = pd.concat([p1, p2, p3], ignore_index=True)
    alert = np.zeros(len(meta), dtype=bool)
    alert[[2, 3, 6]] = True          # P1 at ICULOS 3, 4 (one episode) and 7 (second episode)
    alert[[10, 14]] = True           # P2 at ICULOS 1 (first row) and 5
    return meta, alert


def test_alert_metrics_hand_example():
    meta, alert = hand_cohort()
    out = alert_metrics(meta, alert)
    assert out["patient_sensitivity"] == 1.0
    assert out["median_lead_h"] == 7.0               # onset 10 - first alert ICULOS 3
    assert out["alerts_per_100_pd"] == pytest.approx(400.0)   # 4 episodes / 1 patient-day
    assert out["false_alarm_patient_pct"] == pytest.approx(50.0)
    assert out["alert_precision"] == pytest.approx(2 / 5)


def test_alert_outside_window_not_counted_as_detection():
    meta, _ = hand_cohort()
    alert = np.zeros(len(meta), dtype=bool)
    # P1 rows have dt = ICULOS - 10 in [-9, 0]: all inside the window. Use a later onset.
    meta.loc[meta.patient_id == "p1", "onset_iculos"] = 30.0   # dt in [-29, -20]: too early
    alert[0] = True
    out = alert_metrics(meta, alert)
    assert out["patient_sensitivity"] == 0.0
    assert math.isnan(out["median_lead_h"])


def duplicated(meta: pd.DataFrame, w_pat: pd.Series) -> pd.DataFrame:
    parts = []
    for pid, g in meta.groupby("patient_id", sort=False):
        for k in range(int(w_pat[pid])):
            parts.append(g.assign(patient_id=f"{pid}_{k}"))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("is_probability", [True, False])
def test_weights_equal_duplication(is_probability):
    meta = synthetic_cohort(80)
    rng = np.random.default_rng(3)
    scores = (rng.beta(1, 8, len(meta)) + 0.2 * meta[config.LABEL_COL]).clip(0, 1).astype(np.float32)
    if not is_probability:
        scores = np.round(scores * 4).astype(np.float32)
    ids = meta["patient_id"].unique()
    w_pat = pd.Series(rng.integers(1, 4, len(ids)), index=ids)   # >= 1 so every patient survives
    w_row = meta["patient_id"].map(w_pat).to_numpy(float)
    thr = float(np.quantile(scores, 0.8))
    weighted = compute_metrics(meta, scores, thr, is_probability, w=w_row)
    dup = duplicated(meta, w_pat)
    dup_scores = np.concatenate([scores[g] for pid, g in meta.groupby("patient_id", sort=False).indices.items()
                                 for _ in range(int(w_pat[pid]))])
    plain = compute_metrics(dup, dup_scores, thr, is_probability)
    assert weighted.keys() == plain.keys()
    for k in weighted:
        if math.isnan(plain[k]):
            assert math.isnan(weighted[k]), k
        else:
            assert weighted[k] == pytest.approx(plain[k], abs=1e-6), k


def test_single_class_gives_nan():
    y = np.zeros(100)
    s = np.linspace(0, 1, 100).astype(np.float32)
    d = discrimination(y, s)
    assert math.isnan(d["auroc"]) and math.isnan(d["auprc"])
    c = calibration(y, np.full(100, 0.1))
    assert math.isnan(c["cal_intercept"]) and math.isnan(c["cal_slope"])


def test_rule_scores_have_no_calibration():
    meta = synthetic_cohort(30)
    scores = np.random.default_rng(1).integers(0, 4, len(meta)).astype(np.float32)
    out = compute_metrics(meta, scores, 2.0, is_probability=False)
    for k in ("brier", "cal_intercept", "cal_slope", "cal_intercept_dist", "cal_slope_dist"):
        assert math.isnan(out[k])
    assert not math.isnan(out["auroc"])


def test_never_alert_threshold():
    meta = synthetic_cohort(30)
    scores = np.random.default_rng(1).random(len(meta)).astype(np.float32)
    out = compute_metrics(meta, scores, math.inf, is_probability=True)
    assert out["utility"] == 0.0
    assert out["alerts_per_100_pd"] == 0.0 and out["patient_sensitivity"] == 0.0
    assert math.isnan(out["alert_precision"])


def test_engine_rejects_unsorted_meta():
    meta = synthetic_cohort(5).sample(frac=1, random_state=0)
    with pytest.raises(ValueError):
        MetricEngine(meta, np.zeros(len(meta), np.float32), 0.5, True)


def test_row_weights_must_be_constant_within_patient():
    meta = synthetic_cohort(5)
    w = np.ones(len(meta))
    w[1] = 2
    with pytest.raises(ValueError):
        compute_metrics(meta, np.zeros(len(meta), np.float32), 0.5, True, w=w)


def test_reliability_table():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(float)
    tab = reliability_table(y, p, n_bins=10)
    assert list(tab.columns) == ["bin", "mean_pred", "obs_rate", "n"]
    assert len(tab) == 10 and tab["n"].sum() == 1000
    assert tab["mean_pred"].is_monotonic_increasing


# --- Code-review fixes (Task 8) ------------------------------------------------------------
def test_newton_singular_hessian_returns_none():
    from src.evaluate import _newton

    rng = np.random.default_rng(0)
    y = (rng.random(100) < 0.3).astype(float)
    X = np.ones((100, 2))                         # two identical columns: exactly singular Hessian
    assert _newton(X, np.zeros(100), y, np.ones(100), np.zeros(2)) is None


def test_newton_failed_line_search_is_not_convergence(monkeypatch):
    from src import evaluate

    calls = iter([0.0])                            # first call: starting log-likelihood

    def fake_loglik(eta, y, w):
        return next(calls, -1.0)                   # every trial step looks worse

    monkeypatch.setattr(evaluate, "_loglik", fake_loglik)
    rng = np.random.default_rng(0)
    y = (rng.random(100) < 0.3).astype(float)
    X = np.column_stack([np.ones(100), rng.normal(size=100)])
    assert evaluate._newton(X, np.zeros(100), y, np.ones(100), np.zeros(2)) is None
