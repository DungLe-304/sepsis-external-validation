"""Model factories for Phase 3 (decision 0014).

- Rule baselines: ``score__sirs`` and ``score__qsofa_partial`` used directly as risk
  scores (nothing is fitted).
- Logistic regression: median imputation with missingness indicators, scaling, L2.
  Fitted on training folds only; ``fit_logreg`` turns a ConvergenceWarning into an
  error so a non-converged model can never be used silently.
- LightGBM: deterministic, seeded, fixed thread count, no class weights.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config

MODEL_NAMES = ("sirs", "qsofa", "logreg", "lgbm")
RULES = {"sirs": "score__sirs", "qsofa": "score__qsofa_partial"}
PROBABILITY_MODELS = ("logreg", "lgbm")


def make_logreg(C: float, max_iter: int = config.LR_MAX_ITER) -> Pipeline:
    """Median imputation + indicators → standardisation → L2 logistic regression.

    ``C`` is the inverse regularisation strength of decision 0014. scikit-learn 1.10
    deprecates ``C``, so it is passed as ``alpha = 1 / C`` (identical fit).
    All-NaN training columns are dropped by the imputer (``keep_empty_features=False``);
    their indicator column is kept, so the output width is the same at any hospital.
    """
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=False)),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(alpha=1.0 / C, l1_ratio=0.0, solver="lbfgs", max_iter=max_iter)),
    ])


def fit_logreg(pipe: Pipeline, X, y) -> Pipeline:
    """Fit with ``ConvergenceWarning`` raised as an error (decision 0014)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        # Expected for variables never measured at a hospital (e.g. EtCO2 in A).
        warnings.filterwarnings("ignore", message="Skipping features without any observed values")
        pipe.fit(X, y)
    return pipe


def make_lgbm(params: dict) -> lgb.LGBMClassifier:
    """``config.LGBM_FIXED`` merged with ``params`` (a grid configuration, n_estimators)."""
    return lgb.LGBMClassifier(**(config.LGBM_FIXED | params))


def lgbm_configs() -> list[dict]:
    """The ``LGBM_N_CONFIGS`` grid configurations, sampled with the project seed."""
    sampler = ParameterSampler(config.LGBM_GRID, n_iter=config.LGBM_N_CONFIGS, random_state=config.SEED)
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in sorted(c.items())} for c in sampler]


def predict_scores(model, X) -> np.ndarray:
    """Positive-class probabilities as float32 (the dtype thresholds and saved
    predictions use; decision 0015)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping features without any observed values")
        return model.predict_proba(X)[:, 1].astype(np.float32)
