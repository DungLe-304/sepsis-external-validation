"""Patient-level bootstrap: CIs, paired and unpaired differences (decision 0017).

Patients are resampled with replacement; every row of a patient carries the
patient's multiplicity as its weight, so rows are never resampled on their own.
Draws depend only on the number of patients, their order of first appearance and
the seed. Every model scored on the same test frame therefore gets the same draws,
and differences between them are paired.

Differences are always ``first − second``.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd

from src.evaluate import METRIC_KEYS, MetricEngine

CI_LEVEL = 95.0


def _patient_draws(n_patients: int, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Per replicate: how many times each patient is drawn (sums to n_patients)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients).astype(np.float64)


def patient_weight_draws(patient_ids: np.ndarray, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Row weights per replicate: each row gets its patient's multiplicity."""
    codes, uniques = pd.factorize(pd.Series(patient_ids).astype(str), sort=False)
    for w_pat in _patient_draws(len(uniques), n_boot, seed):
        yield w_pat[codes]


def _summarise(point: dict[str, float], reps: np.ndarray, value_col: str) -> pd.DataFrame:
    """Percentile CI per metric over the replicates where the metric is finite."""
    rows = []
    lo_q, hi_q = (100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2
    for j, metric in enumerate(METRIC_KEYS):
        col = reps[:, j]
        valid = col[np.isfinite(col)]
        lo, hi = (np.percentile(valid, [lo_q, hi_q]) if len(valid) else (np.nan, np.nan))
        rows.append({"metric": metric, value_col: point[metric], "ci_low": float(lo),
                     "ci_high": float(hi), "n_valid": int(len(valid))})
    return pd.DataFrame(rows)


def _replicates(engine: MetricEngine, n_boot: int, seed: int) -> np.ndarray:
    return np.array([[r[k] for k in METRIC_KEYS]
                     for r in (engine(w) for w in _patient_draws(engine.n_pat, n_boot, seed))])


def bootstrap_metrics(meta: pd.DataFrame, scores: np.ndarray, threshold: float,
                      is_probability: bool, n_boot: int, seed: int) -> pd.DataFrame:
    """Point estimate and 95% percentile CI for every metric.

    Columns: ``metric, value, ci_low, ci_high, n_valid``.
    """
    engine = MetricEngine(meta, scores, threshold, is_probability)
    return _summarise(engine(), _replicates(engine, n_boot, seed), "value")


def _check_aligned(meta_1: pd.DataFrame, meta_2: pd.DataFrame) -> None:
    """Both frames must list the same (patient_id, ICULOS) rows in the same order."""
    if len(meta_1) != len(meta_2):
        raise ValueError("paired frames have different numbers of rows")
    same_ids = np.array_equal(meta_1["patient_id"].astype(str).to_numpy(),
                              meta_2["patient_id"].astype(str).to_numpy())
    same_t = np.array_equal(meta_1["ICULOS"].to_numpy(), meta_2["ICULOS"].to_numpy())
    if not (same_ids and same_t):
        raise ValueError("paired frames must have identical (patient_id, ICULOS) order")


def paired_difference(meta_1: pd.DataFrame, scores_1: np.ndarray, thr_1: float, prob_1: bool,
                      meta_2: pd.DataFrame, scores_2: np.ndarray, thr_2: float, prob_2: bool,
                      n_boot: int, seed: int) -> pd.DataFrame:
    """Metric(model 1) − metric(model 2) on the same patients, same draws for both.

    Raises ``ValueError`` unless ``meta_1`` and ``meta_2`` have identical
    ``(patient_id, ICULOS)`` order. Columns: ``metric, diff, ci_low, ci_high, n_valid``.
    """
    _check_aligned(meta_1, meta_2)
    e1 = MetricEngine(meta_1, scores_1, thr_1, prob_1)
    e2 = MetricEngine(meta_2, scores_2, thr_2, prob_2)
    p1, p2 = e1(), e2()
    point = {k: p1[k] - p2[k] for k in METRIC_KEYS}
    reps = np.array([[a[k] - b[k] for k in METRIC_KEYS]
                     for a, b in ((e1(w), e2(w)) for w in _patient_draws(e1.n_pat, n_boot, seed))])
    return _summarise(point, reps, "diff")


def unpaired_difference(meta_1: pd.DataFrame, scores_1: np.ndarray, thr_1: float,
                        meta_2: pd.DataFrame, scores_2: np.ndarray, thr_2: float,
                        is_probability: bool, n_boot: int, seed: int) -> pd.DataFrame:
    """Metric(frame 1) − metric(frame 2) for different patient sets, resampled
    independently (seeds ``seed`` and ``seed + 1``).

    Columns: ``metric, diff, ci_low, ci_high, n_valid``.
    """
    e1 = MetricEngine(meta_1, scores_1, thr_1, is_probability)
    e2 = MetricEngine(meta_2, scores_2, thr_2, is_probability)
    p1, p2 = e1(), e2()
    point = {k: p1[k] - p2[k] for k in METRIC_KEYS}
    reps = _replicates(e1, n_boot, seed) - _replicates(e2, n_boot, seed + 1)
    return _summarise(point, reps, "diff")
