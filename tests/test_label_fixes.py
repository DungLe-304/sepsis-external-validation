"""Tests for src/label_fixes.py and evaluate.fit_recalibration (decisions 0018, 0019)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score

from src import config
from src.evaluate import calibration, fit_recalibration
from src.label_fixes import (
    apply_fix,
    budget_ids,
    eligible_patients,
    fit_fix,
    fit_local_n,
    fit_pooled_n,
    nested_draws,
    weighted_logloss,
)
from src.utility import best_threshold


def synthetic_rows(n_pat: int, seed: int, a: float = -0.5, b: float = 0.7, rows: int = 20,
                   septic_frac: float = 0.3) -> tuple[pd.DataFrame, np.ndarray]:
    """Patients with true risk expit(a + b·logit p) for model score p; septic patients
    get a label run so utility and patient counts are defined."""
    rng = np.random.default_rng(seed)
    parts, scores = [], []
    for i in range(n_pat):
        septic = rng.random() < septic_frac
        p = expit(rng.normal(-3.5 + 1.5 * septic, 1.2, rows))
        y = (rng.random(rows) < expit(a + b * logit(p))).astype(np.int8) if septic else np.zeros(rows, np.int8)
        if septic and y.sum() == 0:
            y[-1] = 1
        if septic:                                    # label is a run from the first positive
            first = int(np.argmax(y))
            y[first:] = 1
        onset = 1 + int(np.argmax(y)) + config.LABEL_SHIFT_HOURS if septic else np.nan
        parts.append(pd.DataFrame({
            "patient_id": f"p{i:05d}", "hour": np.arange(rows), config.TIME_COL: np.arange(1, rows + 1),
            config.LABEL_COL: y, "septic_patient": septic, "onset_iculos": onset,
            "positive_at_entry": bool(y[0] == 1)}))
        scores.append(p)
    return pd.concat(parts, ignore_index=True), np.concatenate(scores).astype(np.float32)


def test_fit_recalibration_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    p = expit(rng.normal(-2, 1.5, 200_000))
    y = (rng.random(len(p)) < expit(-0.5 + 0.7 * logit(p))).astype(float)
    a, b = fit_recalibration(y, p, "int_slope")
    assert a == pytest.approx(-0.5, abs=0.02) and b == pytest.approx(0.7, abs=0.02)
    a1, b1 = fit_recalibration(y, p, "int")
    assert b1 == 1.0
    q = expit(a1 + logit(p))
    assert calibration(y, q)["cal_intercept"] == pytest.approx(0.0, abs=1e-8)


def test_recalibration_keeps_auroc():
    meta, s = synthetic_rows(300, 1)
    fix = fit_fix("recal_int_slope", meta, s, tau_s=0.05)
    assert fix["b"] > 0 and not fix["fallback"]
    s2, tau = apply_fix(fix, s)
    y = meta[config.LABEL_COL]
    assert roc_auc_score(y, s2) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert tau == 0.05                                 # recalibration keeps τ_S


def test_threshold_identity():
    """Recalibrate (b > 0) then re-choose τ == threshold-only, on a separate evaluation set."""
    meta_n, s_n = synthetic_rows(400, 2)
    meta_e, s_e = synthetic_rows(400, 3)
    thr = fit_fix("threshold", meta_n, s_n, tau_s=0.5)
    for arm in ("recal_int", "recal_int_slope"):
        fix = fit_fix(arm, meta_n, s_n, tau_s=0.5)
        assert fix["b"] > 0
        tau_rec = best_threshold(meta_n, apply_fix(fix, s_n)[0])
        alerts_rec = apply_fix(fix, s_e)[0] >= tau_rec
        alerts_thr = s_e >= thr["tau"]
        assert np.array_equal(alerts_rec, alerts_thr), arm


def test_nonpositive_slope_falls_back_to_intercept_only():
    meta, s = synthetic_rows(400, 4)
    flipped = (1 - s).astype(np.float32)               # scores anti-correlated with risk -> b < 0
    fix = fit_fix("recal_int_slope", meta, flipped, tau_s=0.2)
    assert fix["slope_fallback"] and fix["b"] == 1.0 and not fix["fallback"]
    a_int, _ = fit_recalibration(meta[config.LABEL_COL].to_numpy(), flipped, "int")
    assert fix["a"] == pytest.approx(a_int)


@pytest.mark.parametrize("arm", config.LABEL_FIX_ARMS)
def test_no_septic_draw_falls_back_for_every_fix(arm):
    meta, s = synthetic_rows(60, 5, septic_frac=0.0)
    fix = fit_fix(arm, meta, s, tau_s=0.123)
    assert fix["fallback"] and fix["n_septic"] == 0 and fix["tau"] == 0.123
    s2, tau = apply_fix(fix, s)
    assert np.array_equal(s2, s) and tau == 0.123     # imported model unchanged -> gain 0


def _splits(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    return pd.DataFrame({"patient_id": [f"b{i:05d}" for i in range(n)], "hospital": "B",
                         "septic_patient": rng.random(n) < 0.06,
                         "split": np.where(np.arange(n) < 200, "test", "train"),
                         "fold": np.where(np.arange(n) < 200, -1, np.arange(n) % 5)})


def test_nested_draws_properties():
    sp = _splits()
    perms = nested_draws(sp, "B", eval_fold=2, n_draws=3)
    test_ids = set(sp.loc[sp.split == "test", "patient_id"])
    fold2 = set(sp.loc[(sp.split == "train") & (sp.fold == 2), "patient_id"])
    for perm in perms:
        assert set(perm) == set(eligible_patients(sp, "B", 2))
        assert not set(perm) & (test_ids | fold2)
        assert set(budget_ids(perm, 50)) <= set(budget_ids(perm, 200)) <= set(budget_ids(perm, "all"))
    assert not np.array_equal(perms[0], perms[1])
    again = nested_draws(sp, "B", eval_fold=2, n_draws=3)
    assert all(np.array_equal(x, y) for x, y in zip(perms, again))
    full = nested_draws(sp, "B", eval_fold=None, n_draws=1)[0]
    assert len(full) == 800 and not set(full) & test_ids
    with pytest.raises(ValueError):
        budget_ids(perms[0], 10_000)


def test_test20_draw_seeds_are_2027_plus_d():
    """Decision 0020: test20 permutations of the full target 80% use seeds 2027 + d."""
    sp = _splits()
    ids = eligible_patients(sp, "B", None)
    for d, perm in enumerate(nested_draws(sp, "B", eval_fold=None, n_draws=3)):
        assert np.array_equal(perm, np.random.default_rng(config.SEED + d).permutation(ids))


def test_draws_are_not_stratified():
    sp = _splits(20_000)
    sept = set(sp.loc[sp.septic_patient, "patient_id"])
    shares = [np.mean([pid in sept for pid in budget_ids(p, 250)])
              for p in nested_draws(sp, "B", eval_fold=0, n_draws=40)]
    assert np.std(shares) > 0.005                    # prevalence varies by draw


def test_local_n_requires_ten_septic():
    meta, s = synthetic_rows(60, 6, septic_frac=0.1)
    meta = meta.copy()
    keep = meta.groupby("patient_id")["septic_patient"].first()
    few = keep[keep].index[: config.LOCAL_N_MIN_SEPTIC - 1].tolist() + keep[~keep].index.tolist()
    sub = meta[meta.patient_id.isin(few)].reset_index(drop=True)
    X = np.random.default_rng(0).normal(size=(len(sub), 3)).astype(np.float32)
    params = {"num_leaves": 4, "min_child_samples": 5, "colsample_bytree": 1.0, "reg_lambda": 0.0}
    assert fit_local_n(X, sub, params, seed=1) is None
    meta2, _ = synthetic_rows(120, 7, septic_frac=0.4)
    X2 = np.column_stack([meta2[config.LABEL_COL] + np.random.default_rng(1).normal(0, 1, len(meta2))]).astype(np.float32)
    model = fit_local_n(X2, meta2, params, seed=1)
    assert model is not None and 1 <= model.n_estimators <= config.MAX_TREES


def test_pooled_n_is_unweighted_concat():
    rng = np.random.default_rng(2)
    Xs, ys = rng.normal(size=(300, 2)).astype(np.float32), rng.integers(0, 2, 300)
    Xn, yn = rng.normal(size=(50, 2)).astype(np.float32), rng.integers(0, 2, 50)
    params = {"num_leaves": 4, "min_child_samples": 5, "colsample_bytree": 1.0, "reg_lambda": 0.0}
    m = fit_pooled_n(Xs, ys, Xn, yn, params, n_iter=7)
    assert m.n_estimators == 7 and m.booster_.num_trees() == 7
    from src.models import make_lgbm
    ref = make_lgbm(params | {"n_estimators": 7}).fit(np.vstack([Xs, Xn]), np.r_[ys, yn])
    assert np.array_equal(m.predict_proba(Xs), ref.predict_proba(Xs))


def test_weighted_logloss_matches_sklearn():
    meta, s = synthetic_rows(50, 8)
    y = meta[config.LABEL_COL].to_numpy()
    assert weighted_logloss(meta, s) == pytest.approx(log_loss(y, s.astype(float)), rel=1e-9)
    w = np.zeros(50); w[0] = 2.0
    first = meta.patient_id == "p00000"
    assert weighted_logloss(meta, s, w) == pytest.approx(log_loss(y[first], s[first].astype(float), labels=[0, 1]), rel=1e-9)
