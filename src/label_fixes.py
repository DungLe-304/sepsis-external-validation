"""Phase 4 label-based fixes, nested label-budget draws, and the training-based budget
arms (decisions 0018, 0019).

Fixes (fitted on the rows of n labelled target patients, applied to the imported model's
scores):

- ``threshold``: τ = ``best_threshold`` on the n patients' imported scores;
- ``recal_int``: logit p' = a + logit p, keeping the source threshold τ_S;
- ``recal_int_slope``: logit p' = a + b·logit p, keeping τ_S. A fitted b <= 0 is not
  applied: the draw falls back to intercept-only (``slope_fallback``).

**Fallback rule:** a fix that cannot be fitted (no septic patient in the draw, or a
recalibration fit that does not converge) leaves the imported model unchanged, with τ_S
(gain 0). The draw is kept in every mean and counted (``fallback``).

**Threshold identity:** with b > 0, recalibrating and then re-choosing the threshold on
the recalibrated sample gives the same alerts as ``threshold`` (up to float32 ties), so
that route is not a separate arm.
"""
from __future__ import annotations

import math
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold

from src import config
from src.evaluate import _logit, fit_recalibration
from src.models import make_lgbm
from src.utility import best_threshold

Budget = int | Literal["all"]


# --- Fixes ------------------------------------------------------------------------------
def n_septic_patients(meta: pd.DataFrame) -> int:
    return int(meta.groupby("patient_id", sort=False)["septic_patient"].first().sum())


def fit_fix(arm: str, meta_n: pd.DataFrame, scores_n: np.ndarray, tau_s: float) -> dict:
    """Fit one label fix on the n labelled patients. Returns
    ``dict(arm, a, b, tau, slope_fallback, fallback, n_septic)``."""
    if arm not in config.LABEL_FIX_ARMS:
        raise ValueError(f"unknown label fix {arm!r}")
    y = meta_n[config.LABEL_COL].to_numpy()
    fix = dict(arm=arm, a=0.0, b=1.0, tau=float(tau_s), slope_fallback=False, fallback=False,
               n_septic=n_septic_patients(meta_n))
    if fix["n_septic"] == 0 or y.sum() == 0:
        fix["fallback"] = True                       # every fix, threshold included (Tony, 0019)
        return fix
    p = np.asarray(scores_n, dtype=np.float32)
    if arm == "threshold":
        fix["tau"] = float(best_threshold(meta_n, p))
        return fix
    a, b = fit_recalibration(y, p, "int" if arm == "recal_int" else "int_slope")
    if arm == "recal_int_slope" and not math.isnan(b) and b <= 0:
        fix["slope_fallback"] = True                 # never apply a non-positive slope
        a, b = fit_recalibration(y, p, "int")
    if math.isnan(a):
        fix["fallback"] = True
        return fix
    fix["a"], fix["b"] = float(a), float(b)
    return fix


def apply_fix(fix: dict, scores: np.ndarray) -> tuple[np.ndarray, float]:
    """(scores', τ) for a fitted fix. Threshold and fallback keep the scores unchanged."""
    s = np.asarray(scores, dtype=np.float32)
    if fix["fallback"] or fix["arm"] == "threshold":
        return s, fix["tau"]
    return expit(fix["a"] + fix["b"] * _logit(s)).astype(np.float32), fix["tau"]


# --- Draws ------------------------------------------------------------------------------
def eligible_patients(splits: pd.DataFrame, hospital: str, eval_fold: int | None) -> np.ndarray:
    """Sorted training patients of ``hospital`` outside ``eval_fold`` (all 80% if None).
    Test patients are never eligible."""
    sp = splits[(splits["hospital"].astype(str) == hospital) & (splits["split"] == "train")]
    if eval_fold is not None:
        sp = sp[sp["fold"] != eval_fold]
    return np.sort(sp["patient_id"].astype(str).to_numpy())


def nested_draws(splits: pd.DataFrame, hospital: str, eval_fold: int | None, n_draws: int,
                 seed: int = config.SEED) -> list[np.ndarray]:
    """One random permutation per draw d of the eligible patients (simple random, not
    stratified). Fold-anchored draws (80% exploration) are seeded with (seed, k + 1, d);
    test20 draws (``eval_fold=None``, the full target 80%) with ``seed + d``, as written
    in decision 0020. Budget n is the prefix ``[:n]``, so draws are nested across budgets
    and shared across fixes."""
    ids = eligible_patients(splits, hospital, eval_fold)
    if eval_fold is None:
        return [np.random.default_rng(seed + d).permutation(ids) for d in range(n_draws)]
    return [np.random.default_rng([seed, int(eval_fold) + 1, d]).permutation(ids) for d in range(n_draws)]


def budget_ids(perm: np.ndarray, n: Budget) -> np.ndarray:
    if n == "all":
        return perm
    if n > len(perm):
        raise ValueError(f"budget {n} exceeds the {len(perm)} eligible patients")
    return perm[:n]


# --- Training-based budget arms -----------------------------------------------------------
def fit_local_n(X: np.ndarray, meta: pd.DataFrame, params: dict, seed: int):
    """LightGBM on the n target patients only (decision 0019). Trees: early stopping in an
    inner 5-fold StratifiedGroupKFold over the n patients, median best iteration, refit on
    all n. Returns None (-> fallback to the imported model) below
    ``config.LOCAL_N_MIN_SEPTIC`` septic patients."""
    if n_septic_patients(meta) < config.LOCAL_N_MIN_SEPTIC:
        return None
    y = meta[config.LABEL_COL].to_numpy()
    groups = meta["patient_id"].astype(str).to_numpy()
    strat = meta["septic_patient"].astype(int).to_numpy()
    cv = StratifiedGroupKFold(n_splits=config.LOCAL_N_INNER_FOLDS, shuffle=True, random_state=seed)
    iters = []
    for fit, val in cv.split(X, strat, groups):
        m = make_lgbm(params | {"n_estimators": config.MAX_TREES})
        m.fit(X[fit], y[fit], eval_X=(X[val],), eval_y=(y[val],), eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(config.ES_ROUNDS, verbose=False)])
        iters.append(max(1, int(m.best_iteration_ or 1)))
    return make_lgbm(params | {"n_estimators": int(np.median(iters))}).fit(X, y)


def fit_pooled_n(X_src: np.ndarray, y_src: np.ndarray, X_n: np.ndarray, y_n: np.ndarray,
                 params: dict, n_iter: int):
    """Pooled LightGBM on source 80% + n target patients: frozen pooled params and n_iter,
    **unweighted** (decision 0018)."""
    X = np.concatenate([X_src, X_n])
    y = np.concatenate([y_src, y_n])
    return make_lgbm(params | {"n_estimators": int(n_iter)}).fit(X, y)


# --- Metrics -------------------------------------------------------------------------------
def weighted_logloss(meta: pd.DataFrame, p: np.ndarray, w_pat: np.ndarray | None = None) -> float:
    """Row-level log-loss with patient weights (bootstrap multiplicities; None = 1 each).
    Patients are weighted in order of first appearance, as in ``MetricEngine``."""
    codes, _ = pd.factorize(meta["patient_id"].astype(str), sort=False)
    w = np.ones(len(meta)) if w_pat is None else np.asarray(w_pat, dtype=np.float64)[codes]
    y = meta[config.LABEL_COL].to_numpy(np.float64)
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1 - 1e-15)
    return float(-np.dot(w, y * np.log(q) + (1 - y) * np.log1p(-q)) / w.sum())
