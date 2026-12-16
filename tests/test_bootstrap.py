"""Tests for src/bootstrap.py: patient-level resampling and differences (decision 0017)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.bootstrap import (
    bootstrap_metrics,
    paired_difference,
    patient_weight_draws,
    unpaired_difference,
)
from tests.test_utility import synthetic_cohort


def scored_cohort(n: int = 120, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    meta = synthetic_cohort(n)
    rng = np.random.default_rng(seed)
    s = (rng.beta(1, 6, len(meta)) + 0.3 * meta[config.LABEL_COL]).clip(0, 1).astype(np.float32)
    return meta, s


def test_rows_of_a_patient_share_weight():
    meta = synthetic_cohort(40)
    ids = meta["patient_id"].to_numpy()
    for w in patient_weight_draws(ids, n_boot=20, seed=1):
        per_patient = pd.Series(w).groupby(ids).nunique()
        assert (per_patient == 1).all()
        assert pd.Series(w).groupby(ids).first().sum() == len(np.unique(ids))  # n patients drawn


def test_draws_reproducible():
    ids = synthetic_cohort(30)["patient_id"].to_numpy()
    a = list(patient_weight_draws(ids, 10, seed=5))
    b = list(patient_weight_draws(ids, 10, seed=5))
    c = list(patient_weight_draws(ids, 10, seed=6))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))


def test_paired_identical_models_zero_width():
    meta, s = scored_cohort()
    out = paired_difference(meta, s, 0.5, True, meta, s.copy(), 0.5, True, n_boot=50, seed=1)
    finite = out.dropna(subset=["diff"])
    assert (finite["diff"] == 0).all()
    assert (finite["ci_low"] == 0).all() and (finite["ci_high"] == 0).all()


def test_ci_contains_point_estimate():
    meta, s = scored_cohort(200)
    out = bootstrap_metrics(meta, s, 0.5, True, n_boot=200, seed=2).set_index("metric")
    for m in ("auroc", "auprc", "utility", "brier", "cal_slope"):
        assert out.loc[m, "ci_low"] <= out.loc[m, "value"] <= out.loc[m, "ci_high"], m
    assert (out["n_valid"] <= 200).all()


def test_no_septic_replicate_is_nan_and_counted():
    meta = synthetic_cohort(15)
    septic = meta.groupby("patient_id")["onset_iculos"].first().notna()
    keep = list(septic[~septic].index[:4]) + list(septic[septic].index[:1])
    meta = meta[meta["patient_id"].isin(keep)].reset_index(drop=True)
    s = np.random.default_rng(0).random(len(meta)).astype(np.float32)
    out = bootstrap_metrics(meta, s, 0.5, True, n_boot=200, seed=3).set_index("metric")
    assert 0 < out.loc["auroc", "n_valid"] < 200      # (4/5)^5 = 33% of resamples lack the septic patient
    assert np.isfinite(out.loc["auroc", "ci_low"]) and np.isfinite(out.loc["auroc", "ci_high"])
    assert out.loc["alerts_per_100_pd", "n_valid"] == 200


def test_paired_rejects_misaligned_frames():
    meta, s = scored_cohort(30)
    order = meta.groupby("patient_id", sort=False).ngroup()
    shuffled = meta.assign(_o=-order).sort_values(["_o", "hour"], kind="stable").drop(columns="_o")
    with pytest.raises(ValueError):
        paired_difference(meta, s, 0.5, True, shuffled.reset_index(drop=True), s, 0.5, True, n_boot=5, seed=0)
    with pytest.raises(ValueError):
        paired_difference(meta, s, 0.5, True, meta.iloc[:-1], s[:-1], 0.5, True, n_boot=5, seed=0)


def test_paired_difference_sign_is_first_minus_second():
    meta, s_good = scored_cohort(150, seed=0)
    s_bad = np.random.default_rng(9).random(len(meta)).astype(np.float32)
    out = paired_difference(meta, s_good, 0.5, True, meta, s_bad, 0.5, True, n_boot=100, seed=4)
    auroc = out.set_index("metric").loc["auroc"]
    assert auroc["diff"] > 0 and auroc["ci_low"] > 0


def test_unpaired_uses_independent_draws():
    meta, s = scored_cohort(150)
    out = unpaired_difference(meta, s, 0.5, meta, s, 0.5, True, n_boot=100, seed=7).set_index("metric")
    assert out.loc["auroc", "diff"] == 0.0
    assert out.loc["auroc", "ci_low"] < 0 < out.loc["auroc", "ci_high"]
