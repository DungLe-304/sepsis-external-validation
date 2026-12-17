"""Discrimination, calibration, utility and alert metrics (decision 0017).

All metrics accept bootstrap weights. A patient-level bootstrap gives every row of a
patient the same weight (the patient's multiplicity in the resample), so
:class:`MetricEngine` takes one weight per patient. Everything that does not depend
on the weights (score ranking, per-patient utilities, alert episodes) is computed
once in its constructor; each call then only forms weighted sums.

``meta`` must hold the rows of each patient together and in ICULOS order, with the
columns ``patient_id``, ``ICULOS``, ``SepsisLabel`` and ``onset_iculos``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import expit

from src import config
from src.utility import normalized_utility, patient_utilities

PATIENT = "patient_id"
P_CLIP = 1e-6
CAL_KEYS = ("brier", "cal_intercept", "cal_slope", "cal_intercept_dist", "cal_slope_dist")
METRIC_KEYS = (
    "auroc", "auprc", "prevalence", *CAL_KEYS, "utility",
    "patient_sensitivity", "median_lead_h", "alerts_per_100_pd",
    "false_alarm_patient_pct", "alert_precision",
)


# --- Discrimination ------------------------------------------------------------
class _Ranking:
    """Scores sorted once (descending) with the ends of each tie group."""

    def __init__(self, y: np.ndarray, scores: np.ndarray):
        order = np.argsort(-np.asarray(scores), kind="stable")
        s = np.asarray(scores)[order]
        self.order = order
        self.y = np.asarray(y, dtype=np.float64)[order]
        self.ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]

    def auc_ap(self, w_sorted: np.ndarray) -> tuple[float, float]:
        """Weighted AUROC (trapezoid) and average precision, as scikit-learn defines them."""
        tp = np.cumsum(w_sorted * self.y)[self.ends]
        fp = np.cumsum(w_sorted * (1.0 - self.y))[self.ends]
        if tp[-1] <= 0 or fp[-1] <= 0:
            return math.nan, math.nan
        tpr = np.r_[0.0, tp / tp[-1]]
        fpr = np.r_[0.0, fp / fp[-1]]
        auroc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            precision = tp / (tp + fp)
        precision = np.nan_to_num(precision)   # groups with zero total weight add no recall
        auprc = float(np.sum(np.diff(tpr) * precision))
        return auroc, auprc


def discrimination(y: np.ndarray, scores: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    """Row-level AUROC, AUPRC (average precision) and prevalence; NaN if one class only."""
    y = np.asarray(y, dtype=np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=np.float64)
    rank = _Ranking(y, scores)
    auroc, auprc = rank.auc_ap(w[rank.order])
    return {"auroc": auroc, "auprc": auprc, "prevalence": float(np.dot(w, y) / w.sum())}


# --- Calibration ---------------------------------------------------------------
def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def _loglik(eta: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.dot(w, y * eta - np.logaddexp(0.0, eta)))


def _newton(X: np.ndarray, offset: np.ndarray, y: np.ndarray, w: np.ndarray, beta: np.ndarray,
            tol: float = 1e-10, max_iter: int = 100) -> np.ndarray | None:
    """Weighted logistic regression of y on X (plus a fixed offset) by Newton-Raphson
    with step halving on the log-likelihood (concave, so this converges where plain
    Newton can diverge). Returns None if it does not converge: a singular Hessian or a
    line search that finds no acceptable step counts as non-convergence."""
    ll = _loglik(offset + X @ beta, y, w)
    for _ in range(max_iter):
        mu = expit(offset + X @ beta)
        grad = X.T @ (w * (y - mu))
        hess = (X * (w * mu * (1 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return None
        for _ in range(60):
            new_ll = _loglik(offset + X @ (beta + step), y, w)
            if new_ll >= ll - 1e-12 * abs(ll):
                break
            step = step / 2
        else:
            return None
        beta, ll = beta + step, new_ll
        if np.max(np.abs(step)) < tol:
            return beta
    return None


def _calibration_fits(y: np.ndarray, o: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Calibration-in-the-large intercept a (logit P(y) = a + logit(p)) and slope b
    (logit P(y) = a + b*logit(p)). NaN if only one class has weight or no convergence."""
    pos = float(np.dot(w, y))
    if pos <= 0 or pos >= w.sum():
        return math.nan, math.nan
    ones = np.ones((len(y), 1))
    citl = _newton(ones, o, y, w, np.zeros(1))
    null_logit = math.log(pos / (w.sum() - pos))
    slope = _newton(np.column_stack([ones[:, 0], o]), np.zeros_like(o), y, w, np.array([null_logit, 0.0]))
    a = math.nan if citl is None else float(citl[0])
    b = math.nan if slope is None else float(slope[1])
    return a, b


def fit_recalibration(y: np.ndarray, p: np.ndarray, kind: str,
                      w: np.ndarray | None = None) -> tuple[float, float]:
    """Recalibration coefficients (a, b) for logit p' = a + b * logit p (Phase 4,
    decision 0018), fitted by the same weighted Newton-Raphson as :func:`calibration`.

    ``kind="int"``: intercept only (b = 1, logit p as offset). ``kind="int_slope"``:
    intercept and slope. Returns (nan, nan) if only one class has weight or the fit
    does not converge.
    """
    y = np.asarray(y, dtype=np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=np.float64)
    o = _logit(p)
    pos = float(np.dot(w, y))
    if pos <= 0 or pos >= w.sum():
        return math.nan, math.nan
    ones = np.ones((len(y), 1))
    if kind == "int":
        beta = _newton(ones, o, y, w, np.zeros(1))
        return (math.nan, math.nan) if beta is None else (float(beta[0]), 1.0)
    if kind == "int_slope":
        start = np.array([math.log(pos / (w.sum() - pos)), 0.0])
        beta = _newton(np.column_stack([ones[:, 0], o]), np.zeros_like(o), y, w, start)
        return (math.nan, math.nan) if beta is None else (float(beta[0]), float(beta[1]))
    raise ValueError(f"kind must be 'int' or 'int_slope', got {kind!r}")


def calibration(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    """Brier score, calibration-in-the-large intercept, calibration slope, and their
    distances from ideal (|intercept|, |slope - 1|). p is clipped to [1e-6, 1 - 1e-6]
    for the logit."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=np.float64)
    a, b = _calibration_fits(y, _logit(p), w)
    return {
        "brier": float(np.dot(w, (p - y) ** 2) / w.sum()),
        "cal_intercept": a,
        "cal_slope": b,
        "cal_intercept_dist": abs(a),
        "cal_slope_dist": abs(b - 1),
    }


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Quantile bins of p with mean predicted risk, observed rate and row count."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    bins = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
    tab = (pd.DataFrame({"bin": bins, "p": p, "y": y})
           .groupby("bin").agg(mean_pred=("p", "mean"), obs_rate=("y", "mean"), n=("y", "size"))
           .reset_index())
    return tab


# --- All metrics for one (meta, scores, threshold) ---------------------------------
def _check_sorted(meta: pd.DataFrame, codes: np.ndarray) -> None:
    """Rows of each patient must be contiguous and in increasing ICULOS order."""
    new_patient = np.r_[True, codes[1:] != codes[:-1]]
    if new_patient.sum() != codes.max() + 1:
        raise ValueError("rows of each patient must be contiguous")
    t = meta[config.TIME_COL].to_numpy()
    if np.any(np.diff(t)[~new_patient[1:]] <= 0):
        raise ValueError("rows must be in increasing ICULOS order within each patient")


class MetricEngine:
    """Metrics for fixed rows, scores and threshold under varying patient weights.

    ``engine(w_pat)`` returns :data:`METRIC_KEYS`; ``w_pat`` has one weight per
    patient in order of first appearance (``engine.patient_ids``); ``None`` = 1 each.
    """

    def __init__(self, meta: pd.DataFrame, scores: np.ndarray, threshold: float, is_probability: bool):
        scores = np.asarray(scores)
        if len(scores) != len(meta):
            raise ValueError("scores must have one value per row of meta")
        codes, ids = pd.factorize(meta[PATIENT].astype(str), sort=False)
        _check_sorted(meta, codes)
        self.codes, self.patient_ids, self.n_pat = codes, pd.Index(ids, name=PATIENT), len(ids)
        self.is_probability = is_probability
        n = self.n_pat

        y = meta[config.LABEL_COL].to_numpy(np.float64)
        self.y = y
        self.rank = _Ranking(y, scores)
        self.rows = np.bincount(codes, minlength=n).astype(np.float64)
        self.pos_rows = np.bincount(codes, y, n)
        if is_probability:
            self.p = scores.astype(np.float64)
            self.o = _logit(self.p)
            self.sq_err = np.bincount(codes, (self.p - y) ** 2, n)

        alert = scores >= threshold
        self.utilities = patient_utilities(meta, alert)

        # Alerts: episodes (0->1 transitions, first row counts), window hits, lead time.
        new_patient = np.r_[True, codes[1:] != codes[:-1]]
        prev_alert = np.r_[False, alert[:-1]] & ~new_patient
        self.episodes = np.bincount(codes, alert & ~prev_alert, n)
        self.alerts = np.bincount(codes, alert, n)
        self.true_alerts = np.bincount(codes, alert & (y == 1), n)

        onset = meta["onset_iculos"].to_numpy(np.float64)
        iculos = meta[config.TIME_COL].to_numpy(np.float64)
        dt = iculos - onset
        c = config.UTILITY
        with np.errstate(invalid="ignore"):
            in_window = alert & (dt >= c["dt_early"]) & (dt <= c["dt_late"])
        self.septic = np.bincount(codes, ~np.isnan(onset), n) > 0
        self.detected = np.bincount(codes, in_window, n) > 0
        lead = np.full(n, np.nan)
        hit_rows = np.flatnonzero(in_window)
        first_hit = pd.Series(hit_rows).groupby(codes[hit_rows]).first()
        lead[first_hit.index.to_numpy()] = onset[first_hit.to_numpy()] - iculos[first_hit.to_numpy()]
        self.lead = lead
        self.any_alert = self.alerts > 0

    def __call__(self, w_pat: np.ndarray | None = None) -> dict[str, float]:
        w = np.ones(self.n_pat) if w_pat is None else np.asarray(w_pat, dtype=np.float64)
        w_row = w[self.codes]
        out: dict[str, float] = {}

        auroc, auprc = self.rank.auc_ap(w_row[self.rank.order])
        total_rows = float(np.dot(w, self.rows))
        out.update(auroc=auroc, auprc=auprc, prevalence=float(np.dot(w, self.pos_rows)) / total_rows)

        if self.is_probability:
            a, b = _calibration_fits(self.y, self.o, w_row)
            out.update(brier=float(np.dot(w, self.sq_err)) / total_rows, cal_intercept=a, cal_slope=b,
                       cal_intercept_dist=abs(a), cal_slope_dist=abs(b - 1))
        else:
            out.update({k: math.nan for k in CAL_KEYS})

        out["utility"] = normalized_utility(self.utilities, w)
        out.update(self._alert_metrics(w, total_rows))
        return {k: out[k] for k in METRIC_KEYS}

    def _alert_metrics(self, w: np.ndarray, total_rows: float) -> dict[str, float]:
        septic_w = float(np.dot(w, self.septic))
        non_w = float(np.dot(w, ~self.septic))
        alerts_w = float(np.dot(w, self.alerts))
        hit = self.detected & self.septic & (w > 0)
        if hit.any():
            if not np.allclose(w[hit], np.round(w[hit])):
                raise ValueError("median lead time needs integer patient weights")
            median_lead = float(np.median(np.repeat(self.lead[hit], np.round(w[hit]).astype(int))))
        else:
            median_lead = math.nan
        return {
            "patient_sensitivity": float(np.dot(w, self.detected & self.septic)) / septic_w if septic_w else math.nan,
            "median_lead_h": median_lead,
            "alerts_per_100_pd": 100.0 * float(np.dot(w, self.episodes)) / (total_rows / 24.0),
            "false_alarm_patient_pct": 100.0 * float(np.dot(w, self.any_alert & ~self.septic)) / non_w if non_w else math.nan,
            "alert_precision": float(np.dot(w, self.true_alerts)) / alerts_w if alerts_w else math.nan,
        }

    def patient_weights_from_rows(self, w_row: np.ndarray) -> np.ndarray:
        """One weight per patient from row weights; raises if they vary within a patient."""
        w_row = np.asarray(w_row, dtype=np.float64)
        w_pat = np.zeros(self.n_pat)
        w_pat[self.codes] = w_row
        if not np.array_equal(w_pat[self.codes], w_row):
            raise ValueError("row weights must be constant within each patient")
        return w_pat


def compute_metrics(meta: pd.DataFrame, scores: np.ndarray, threshold: float,
                    is_probability: bool, w: np.ndarray | None = None) -> dict[str, float]:
    """All metrics of decision 0017 at the rule "alert if score ≥ threshold".

    ``w`` are row weights, constant within each patient (patient bootstrap).
    Calibration metrics are NaN when ``is_probability`` is False (rule baselines).
    """
    engine = MetricEngine(meta, scores, threshold, is_probability)
    w_pat = None if w is None else engine.patient_weights_from_rows(w)
    return engine(w_pat)


def alert_metrics(meta: pd.DataFrame, alert: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    """Patient sensitivity, median lead time, alert episodes per 100 patient-days,
    % non-septic patients with an alert, and row-level alert precision."""
    alert = np.asarray(alert, dtype=bool)
    engine = MetricEngine(meta, alert.astype(np.float32), 0.5, is_probability=False)
    w_pat = np.ones(engine.n_pat) if w is None else engine.patient_weights_from_rows(w)
    return engine._alert_metrics(w_pat, float(np.dot(w_pat, engine.rows)))
