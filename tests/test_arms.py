"""Tests for src/arms.py: arm feature sets and the no_missing donor imputer (decision 0022)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.arms import (
    DonorImputer,
    UNIT_FLAGS,
    arm_features,
    donor_pool_sizes,
    measurement_features,
    missingness_detectability,
    vars_to_drop,
)
from src.features import build_features, clinical_scores, feature_group
from tests.test_no_leakage import synthetic_patients


@pytest.fixture(scope="module")
def feature_frame() -> pd.DataFrame:
    """Realistic feature columns from build_features on 120 synthetic patients."""
    return build_features(pd.concat(synthetic_patients(n=120, seed=7), ignore_index=True)).reset_index(drop=True)


@pytest.fixture(scope="module")
def nm(feature_frame):
    """no_missing design: X, meta, feats; fit on the first 80 patients, apply to the rest."""
    feats = arm_features("no_missing", list(feature_frame.columns))
    X = feature_frame[feats].to_numpy(np.float32)
    drop = vars_to_drop(X, feats, min_pool=5)
    feats = arm_features("no_missing", list(feature_frame.columns), drop_vars=drop)
    X = feature_frame[feats].to_numpy(np.float32)
    meta = feature_frame[["patient_id", "hour", config.TIME_COL]]
    pids = meta["patient_id"].unique()
    fit = meta["patient_id"].isin(pids[:80]).to_numpy()
    imp = DonorImputer(seed=config.SEED).fit(X[fit], meta[fit], feats)
    return X, meta, feats, fit, imp


# --- feature sets ---------------------------------------------------------------------
def test_feature_set_sizes(feature_frame):
    cols = list(feature_frame.columns)
    default = arm_features("default", cols)
    assert len(default) == 191 and config.TIME_COL not in default        # H2 denominator (0021)
    assert len(measurement_features(default)) == 71
    assert len(arm_features("vitals_only", cols)) == 111
    no_unit = arm_features("no_unit", cols)
    assert set(default) - set(no_unit) == set(UNIT_FLAGS) and len(no_unit) == 188
    assert arm_features("iculos", cols) == [c for c in cols if c in set(default) | {config.TIME_COL}]


def test_no_missing_columns(feature_frame):
    feats = arm_features("no_missing", list(feature_frame.columns), drop_vars=("EtCO2",))
    assert not any(c.startswith("EtCO2__") for c in feats)
    assert not any(c.startswith("unit__") for c in feats)
    assert all(feature_group(c) != "measurement" for c in feats)
    assert {"score__sirs", "score__qsofa_partial", "score__shock_index"} <= set(feats)


def test_never_observed_variable_is_dropped(feature_frame):
    feats = arm_features("no_missing", list(feature_frame.columns))
    X = feature_frame[feats].to_numpy(np.float32).copy()
    X[:, [i for i, c in enumerate(feats) if c.startswith("EtCO2__")]] = np.nan   # like hospital A
    assert donor_pool_sizes(X, feats)["EtCO2"] == 0
    assert "EtCO2" in vars_to_drop(X, feats)


# --- imputer -----------------------------------------------------------------------
def _col(feats, name):
    return feats.index(name)


def test_no_nan_and_order_invariants(nm):
    X, meta, feats, fit, imp = nm
    out = imp.transform(X, meta)
    assert not np.isnan(out).any()
    for v in config.VITALS:
        if f"{v}__last" not in feats:
            continue
        g = {f"{s}{w}": out[:, _col(feats, f"{v}__{s}{w}h")] for s in ("mean", "min", "max") for w in (6, 12)}
        for w in (6, 12):
            assert (g[f"min{w}"] <= g[f"mean{w}"]).all() and (g[f"mean{w}"] <= g[f"max{w}"]).all()
        assert (g["min12"] <= g["min6"]).all() and (g["max6"] <= g["max12"]).all()


def test_observed_values_bit_identical(nm):
    X, meta, feats, fit, imp = nm
    out = imp.transform(X, meta)
    for i, c in enumerate(feats):
        if c.endswith("__last") or c in ("Age", "Gender", "HospAdmTime"):
            obs = ~np.isnan(X[:, i])
            assert np.array_equal(out[obs, i].view(np.uint32), X[obs, i].view(np.uint32)), c
    for v in config.VITALS:
        if f"{v}__last" not in feats:
            continue
        for w in (6, 12):
            dense = ~np.isnan(X[:, _col(feats, f"{v}__std{w}h")])              # >= 2 observations
            for s in ("mean", "min", "max", "std", "slope"):
                j = _col(feats, f"{v}__{s}{w}h")
                assert np.array_equal(out[dense, j].view(np.uint32), X[dense, j].view(np.uint32)), (v, s, w)


def test_rule_b_mean_equals_own_last(nm):
    X, meta, feats, fit, imp = nm
    out = imp.transform(X, meta)
    hits = 0
    for v in config.VITALS:
        if f"{v}__last" not in feats:
            continue
        last, mean6 = _col(feats, f"{v}__last"), _col(feats, f"{v}__mean6h")
        rows = ~np.isnan(X[:, last]) & np.isnan(X[:, mean6])
        hits += rows.sum()
        assert np.array_equal(out[rows, mean6], X[rows, last])
    assert hits > 0


def test_conflict_filled_6h_inside_observed_12h(nm):
    X, meta, feats, fit, imp = nm
    out = imp.transform(X, meta)
    hits = 0
    for v in config.VITALS:
        if f"{v}__last" not in feats:
            continue
        s6, s12 = _col(feats, f"{v}__std6h"), _col(feats, f"{v}__std12h")
        rows = ~np.isnan(X[:, _col(feats, f"{v}__last")]) & np.isnan(X[:, s6]) & ~np.isnan(X[:, s12])
        hits += rows.sum()
        mn12, mx12 = _col(feats, f"{v}__min12h"), _col(feats, f"{v}__max12h")
        assert np.array_equal(out[rows, mn12], X[rows, mn12]) and np.array_equal(out[rows, mx12], X[rows, mx12])
        for s in ("min", "max", "mean"):
            j = _col(feats, f"{v}__{s}6h")
            assert (out[rows, j] >= out[rows, mn12]).all() and (out[rows, j] <= out[rows, mx12]).all()
    assert hits > 0


def test_rule_a_copies_one_donor_block(nm):
    X, meta, feats, fit, imp = nm
    out = imp.transform(X, meta)
    v = next(v for v in config.VITALS if f"{v}__last" in feats
             and np.isnan(X[~fit, _col(feats, f"{v}__last")]).any())
    cols = [f"{v}__last"] + [f"{v}__{s}{w}h" for w in (6, 12) for s in ("mean", "min", "max", "std", "slope")]
    idx = [_col(feats, c) for c in cols]
    never = np.isnan(X[:, idx[0]]) & ~fit
    pool = {tuple(r) for r in imp.donors[v]}
    blocks = out[np.ix_(never, idx)]
    assert all(tuple(r) in pool for r in blocks)
    per_patient = pd.DataFrame(blocks).groupby(meta.loc[never, "patient_id"].to_numpy()).nunique()
    assert (per_patient <= 1).all().all()                                    # one donor per stay


def test_independent_of_row_order_and_other_patients(nm):
    X, meta, feats, fit, imp = nm
    full = imp.transform(X, meta)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(X))
    shuffled = imp.transform(X[order], meta.iloc[order].reset_index(drop=True))
    assert np.array_equal(shuffled, full[order])
    one = meta["patient_id"] == meta["patient_id"].iloc[-1]
    alone = imp.transform(X[one.to_numpy()], meta[one].reset_index(drop=True))
    assert np.array_equal(alone, full[one.to_numpy()])


def test_seed_changes_donors(nm):
    X, meta, feats, fit, imp = nm
    a = imp.transform(X, meta)
    b = imp.with_seed(config.SEED + 1).transform(X, meta)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, imp.with_seed(config.SEED).transform(X, meta))


def test_scores_recomputed_from_imputed_values(nm):
    X, meta, feats, fit, imp = nm
    out = imp.transform(X, meta)
    last = pd.DataFrame({f"{v}__last": out[:, _col(feats, f"{v}__last")] if f"{v}__last" in feats else np.nan
                         for v in ("Temp", "HR", "Resp", "SBP", "PaCO2", "WBC")})
    expected = clinical_scores(last)
    for c in ("score__sirs", "score__qsofa_partial", "score__shock_index"):
        assert np.allclose(out[:, _col(feats, c)], expected[c].to_numpy(np.float32), equal_nan=True)
    # an imputed WBC of 15 counts as met (raw NaN counted as not met)
    wbc = _col(feats, "WBC__last")
    rows = np.isnan(X[:, wbc])
    probe = X[rows][:1].copy()
    imp2 = imp.with_seed(config.SEED)
    imp2.donors = dict(imp.donors, WBC=np.full_like(imp.donors["WBC"], 15.0))
    probe_out = imp2.transform(probe, meta[rows].iloc[:1].reset_index(drop=True))
    assert probe_out[0, wbc] == 15.0
    names = ("Temp", "HR", "Resp", "SBP", "PaCO2", "WBC")
    last_out = pd.DataFrame({f"{v}__last": probe_out[:, _col(feats, f"{v}__last")] for v in names})
    without_wbc = last_out.assign(WBC__last=np.nan)
    sirs = probe_out[0, _col(feats, "score__sirs")]
    assert sirs == clinical_scores(last_out)["score__sirs"].iloc[0]
    assert sirs == clinical_scores(without_wbc)["score__sirs"].iloc[0] + 1     # WBC > 12 counted as met


def test_fit_uses_only_given_rows(nm):
    X, meta, feats, fit, imp = nm
    hr = [_col(feats, "HR__last")]
    fit_vals = set(X[fit][:, hr[0]][~np.isnan(X[fit][:, hr[0]])].tolist())
    assert set(imp.donors["HR"][:, 0].tolist()) <= fit_vals


def test_persistence_roundtrip(nm, tmp_path):
    X, meta, feats, fit, imp = nm
    imp.to_file(tmp_path / "imp.npz")
    back = DonorImputer.from_file(tmp_path / "imp.npz")
    assert np.array_equal(back.transform(X, meta), imp.transform(X, meta))


def test_detectability_runs(nm):
    X, meta, feats, fit, imp = nm
    out = imp.transform(X, meta)
    tab = missingness_detectability(out, X, feats, fit, ~fit)
    assert {"variable", "target", "auroc", "n_pos_eval"} <= set(tab.columns)
    assert set(tab["target"]) == {"last_never", "win6_sparse"}
