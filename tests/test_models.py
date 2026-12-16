"""Tests for src/models.py (decision 0014)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from src import config
from src.models import (
    MODEL_NAMES,
    RULES,
    fit_logreg,
    lgbm_configs,
    make_lgbm,
    make_logreg,
    predict_scores,
)


def toy(n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=n) > 1.2).astype(int)
    X[rng.random(n) < 0.3, 1] = np.nan          # column 1 has missing values
    return X, y


def test_logreg_train_allnan_column_predicts_on_other_hospital():
    X, y = toy()
    X_a = X.copy()
    X_a[:, 3] = np.nan                           # never measured at "hospital A" (like EtCO2)
    X_b, _ = toy(seed=1)                         # column 3 observed at "hospital B"
    pipe = fit_logreg(make_logreg(1.0), X_a, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p_a = predict_scores(pipe, X_a)
        p_b = predict_scores(pipe, X_b)
    assert p_b.dtype == np.float32
    assert np.isfinite(p_b).all() and len(p_b) == len(X_b)
    width = lambda Z: pipe[:-1].transform(Z).shape[1]
    assert width(X_a) == width(X_b)
    assert np.isfinite(p_a).all()


def test_logreg_adds_indicators_only_for_train_missing_columns():
    X, y = toy()
    pipe = fit_logreg(make_logreg(1.0), X, y)
    imputer = pipe.named_steps["impute"]
    assert list(imputer.indicator_.features_) == [1]
    assert pipe[:-1].transform(X).shape[1] == 4 + 1


def test_logreg_is_l2_without_class_weight():
    lr = make_logreg(0.1).named_steps["lr"]
    assert lr.l1_ratio == 0.0
    assert lr.alpha == pytest.approx(1 / 0.1)
    assert lr.class_weight is None
    assert lr.max_iter == config.LR_MAX_ITER


def test_make_logreg_emits_no_deprecation_warning():
    X, y = toy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        fit_logreg(make_logreg(1e-2), X, y)


def test_fit_logreg_convergence_warning_raises():
    X, y = toy()
    with pytest.raises(ConvergenceWarning):
        fit_logreg(make_logreg(1.0, max_iter=1), X, y)


def test_lr_c_grid_values():
    assert config.LR_C_GRID == (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def test_lgbm_deterministic():
    X, y = toy(5000)
    params = lgbm_configs()[0] | {"n_estimators": 50}
    p1 = make_lgbm(params).fit(X, y).predict_proba(X)[:, 1]
    p2 = make_lgbm(params).fit(X, y).predict_proba(X)[:, 1]
    assert np.array_equal(p1, p2)


def test_lgbm_fixed_params_reach_booster():
    X, y = toy()
    booster = make_lgbm({"n_estimators": 5, "num_leaves": 15}).fit(X, y).booster_
    p = booster.params
    assert p["deterministic"] is True and p["force_row_wise"] is True
    assert p["random_state"] == config.SEED and p["num_threads"] == config.LGBM_THREADS
    assert p["num_leaves"] == 15 and p["objective"] == "binary"


def test_lgbm_configs_fixed_and_seeded():
    a, b = lgbm_configs(), lgbm_configs()
    assert a == b and len(a) == config.LGBM_N_CONFIGS
    assert len({tuple(sorted(c.items())) for c in a}) == len(a)
    for c in a:
        assert set(c) == set(config.LGBM_GRID)
        assert all(c[k] in config.LGBM_GRID[k] for k in c)


def test_no_class_weight():
    m = make_lgbm({})
    assert m.class_weight is None
    params = m.get_params()
    assert "scale_pos_weight" not in params and not params.get("is_unbalance", False)


def test_model_names_and_rules():
    assert MODEL_NAMES == ("sirs", "qsofa", "logreg", "lgbm")
    assert RULES == {"sirs": "score__sirs", "qsofa": "score__qsofa_partial"}
