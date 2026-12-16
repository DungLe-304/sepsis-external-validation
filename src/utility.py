"""PhysioNet/CinC Challenge 2019 normalised utility score, vectorised (decision 0017).

Each row has two possible utilities: ``u_pos`` if it is predicted positive and
``u_neg`` if not. They depend only on whether the patient is septic and on
``dt = ICULOS - onset_iculos``, which equals the official code's ``t - t_sepsis``
because ICULOS has no gaps within a record (decision 0004). With them:

- a patient's observed utility is the sum of ``u_pos`` over alerting rows plus
  ``u_neg`` over the rest;
- the utility of every threshold comes from one sort and one cumulative sum.

``tests/test_utility.py`` checks this module against the vendored official code.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src import config

PATIENT = "patient_id"


def _dt(meta: pd.DataFrame) -> np.ndarray:
    """ICULOS - onset_iculos per row; NaN for non-septic patients."""
    return meta[config.TIME_COL].to_numpy(np.float64) - meta["onset_iculos"].to_numpy(np.float64)


def row_utilities(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """``(u_pos, u_neg)``: each row's utility if predicted positive / negative.

    Needs ``ICULOS`` and ``onset_iculos`` (NaN = non-septic patient). Follows the
    piecewise-linear definition of ``compute_prediction_utility`` in the official code.
    """
    c = config.UTILITY
    dt_early, dt_opt, dt_late = c["dt_early"], c["dt_optimal"], c["dt_late"]
    m1 = c["max_u_tp"] / (dt_opt - dt_early)
    b1 = -m1 * dt_early
    m2 = -c["max_u_tp"] / (dt_late - dt_opt)
    b2 = -m2 * dt_late
    m3 = c["min_u_fn"] / (dt_late - dt_opt)
    b3 = -m3 * dt_opt

    dt = _dt(meta)
    septic = ~np.isnan(dt)
    u_pos = np.full(len(dt), c["u_fp"], dtype=np.float64)
    u_neg = np.full(len(dt), c["u_tn"], dtype=np.float64)

    early = septic & (dt <= dt_opt)                    # reward ramps up; a miss costs 0
    mid = septic & (dt > dt_opt) & (dt <= dt_late)     # reward ramps down; a miss costs more
    after = septic & (dt > dt_late)                    # outside the scoring window
    u_pos[early] = np.maximum(m1 * dt[early] + b1, c["u_fp"])
    u_neg[early] = 0.0
    u_pos[mid] = m2 * dt[mid] + b2
    u_neg[mid] = m3 * dt[mid] + b3
    u_pos[after] = 0.0
    u_neg[after] = 0.0
    return u_pos, u_neg


def _patient_codes(meta: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
    """Integer code per row and the patient IDs, in order of first appearance."""
    codes, uniques = pd.factorize(meta[PATIENT].astype(str), sort=False)
    return codes, pd.Index(uniques, name=PATIENT)


def patient_utilities(meta: pd.DataFrame, alert: np.ndarray) -> pd.DataFrame:
    """Per patient: ``observed`` (with ``alert``), ``best`` and ``inaction`` utility.

    ``best`` alerts exactly when ``ICULOS - onset_iculos`` is in [dt_early, dt_late]
    (septic patients only); ``inaction`` never alerts.
    """
    alert = np.asarray(alert, dtype=bool)
    if len(alert) != len(meta):
        raise ValueError("alert must have one value per row of meta")
    u_pos, u_neg = row_utilities(meta)
    dt = _dt(meta)
    c = config.UTILITY
    with np.errstate(invalid="ignore"):
        best_alert = (dt >= c["dt_early"]) & (dt <= c["dt_late"])
    codes, ids = _patient_codes(meta)
    n = len(ids)
    return pd.DataFrame({
        "observed": np.bincount(codes, np.where(alert, u_pos, u_neg), n),
        "best": np.bincount(codes, np.where(best_alert, u_pos, u_neg), n),
        "inaction": np.bincount(codes, u_neg, n),
    }, index=ids)


def normalized_utility(per_patient: pd.DataFrame, weights: np.ndarray | None = None) -> float:
    """``(Σw·observed − Σw·inaction) / (Σw·best − Σw·inaction)``.

    ``weights`` are per patient (bootstrap multiplicities). Returns NaN when the
    denominator is 0, i.e. the cohort has no septic patient.
    """
    w = np.ones(len(per_patient)) if weights is None else np.asarray(weights, dtype=np.float64)
    inaction = float(np.dot(w, per_patient["inaction"].to_numpy()))
    denom = float(np.dot(w, per_patient["best"].to_numpy())) - inaction
    if denom == 0:
        return math.nan
    return (float(np.dot(w, per_patient["observed"].to_numpy())) - inaction) / denom


def _check_scores(meta: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.dtype != np.float32:
        raise TypeError(f"scores must be float32 (the saved dtype), got {scores.dtype}")
    if len(scores) != len(meta):
        raise ValueError("scores must have one value per row of meta")
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN")
    return scores


def utility_curve(meta: pd.DataFrame, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Utility of the rule "alert if score ≥ τ" for every distinct score, plus never alert.

    Returns ``(thresholds, normalised, unnormalised)``, thresholds ascending, the last
    one ``+inf`` (never alert). ``unnormalised`` is the numerator
    ``Σ observed − Σ inaction`` (0 for never alert); ``normalised`` divides it by
    ``Σ best − Σ inaction`` and is NaN when that is 0.
    """
    scores = _check_scores(meta, scores)
    u_pos, u_neg = row_utilities(meta)
    per = patient_utilities(meta, np.zeros(len(meta), dtype=bool))
    denom = float(per["best"].sum() - per["inaction"].sum())

    order = np.argsort(-scores, kind="stable")          # descending scores
    s_sorted = scores[order]
    gain = np.cumsum((u_pos - u_neg)[order])            # numerator when the top k rows alert
    ends = np.r_[np.flatnonzero(s_sorted[1:] != s_sorted[:-1]), len(s_sorted) - 1]
    thresholds = s_sorted[ends].astype(np.float64)[::-1]
    unnorm = gain[ends][::-1]

    thresholds = np.r_[thresholds, math.inf]
    unnorm = np.r_[unnorm, 0.0]
    norm = np.full(len(unnorm), math.nan) if denom == 0 else unnorm / denom
    return thresholds, norm, unnorm


def best_threshold(meta: pd.DataFrame, scores: np.ndarray) -> float:
    """Threshold τ maximising utility of "alert if score ≥ τ"; ``math.inf`` = never alert.

    The argmax is taken on the unnormalised utility, which has the same argmax as the
    normalised one whenever its denominator is positive, and needs no division on a
    cohort without septic patients. Ties go to the higher τ (fewer alerts).
    """
    thresholds, _, unnorm = utility_curve(meta, scores)
    best = np.flatnonzero(unnorm == unnorm.max())[-1]   # ascending τ: last = highest
    return float(thresholds[best])
