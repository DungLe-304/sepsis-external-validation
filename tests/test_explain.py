"""Tests for src/explain.py: OOF SHAP, patient averaging, subgroups (decision 0023)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src import config, explain, explore
from src.evaluate import MetricEngine
from src.guards import phase4_dirs, write_manifest
from src.train import output_dirs


def test_group_of_unit_flags():
    assert explain.group_of("unit__micu") == "unit" == explain.group_of("unit__sicu")
    assert explain.group_of("unit__unknown") == "measurement"
    assert explain.group_of("HR__hours_since") == "measurement"
    assert explain.group_of("HR__last") == "last"


def test_shap_rows_sum_to_margin(frozen_project):
    X, meta, _ = explain.own_design("A", dev=False)
    booster = explain.frozen_booster("A", dev=False)
    c = explain.shap_values(booster, X)
    assert c.shape == (len(X), X.shape[1] + 1)
    assert np.allclose(c.sum(axis=1), booster.predict(X, raw_score=True), atol=1e-9)


def test_oof_explainer_uses_the_fold_model_that_excludes_each_patient(frozen_project):
    X, meta, _ = explain.own_design("B", dev=False)
    models = explain.oof_fold_models("B", False, X, meta)
    c = explain.oof_explainer(models, X, meta, False)(np.arange(len(X)))
    saved = explore.local_oof("lgbm", "B", meta, False)
    assert np.allclose(expit(c.sum(axis=1)), saved, atol=1e-6)


def test_oof_fold_models_detect_mismatch(frozen_project):
    path = output_dirs(False)["predictions"] / "oof_lgbm_A.parquet"
    df = pd.read_parquet(path)
    df["score"] = (df["score"] * 0.9).astype(np.float32)
    df.to_parquet(path, index=False)
    X, meta, _ = explain.own_design("A", dev=False)
    with pytest.raises(RuntimeError, match="do not reproduce the saved OOF"):
        explain.oof_fold_models("A", False, X, meta)


def test_patient_mean_before_cross_patient_mean(monkeypatch):
    monkeypatch.setattr(explain, "CHUNK_ROWS", 7)              # patients span chunk borders
    meta = pd.DataFrame({"patient_id": ["p1"] * 100 + ["p2"] * 2})
    vals = np.r_[np.ones(100), np.full(2, 3.0)]
    means, absm = explain.patient_mean_shap(meta, np.ones(102, bool),
                                            lambda i: np.column_stack([vals[i], -vals[i]]), ["HR__last"])
    assert means.loc["p1", "HR__last"] == pytest.approx(1) and means.loc["p2", "HR__last"] == pytest.approx(3)
    assert absm.loc["p2", "bias"] == pytest.approx(3)
    tab = explain.summarise(means, absm, {"all": pd.Series(True, index=means.index)}, {}, ["HR__last"])
    feat = tab[(tab.level == "feature") & (tab.name == "HR__last")].iloc[0]
    assert feat["mean_shap"] == pytest.approx(2.0)           # not the row-weighted 104/102
    assert feat["n_patients"] == 2


def test_missed_vs_detected_matches_patient_sensitivity(frozen_project):
    rec = explore.phase3_record("lgbm", "A", False)
    X, meta = explore.target_design("B", False, rec["features"])
    s = explore.phase3_scores("lgbm", "A", X, False)
    tau = float(np.quantile(s, 0.7))
    det = explain.missed_vs_detected(meta, s, tau)
    assert det.mean() == pytest.approx(MetricEngine(meta, s, tau, True)()["patient_sensitivity"])
    assert len(det) == meta.groupby("patient_id")["septic_patient"].first().sum()


def test_test_patients_refused(frozen_project, monkeypatch):
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    test_id = str(sp.loc[sp.split == "test", "patient_id"].iloc[0])
    monkeypatch.setattr(explore, "load_design", lambda h, which, patients=None, features=None: (
        np.zeros((1, 1), np.float32), pd.DataFrame({"patient_id": [test_id], "hour": [0], "fold": [0]})))
    with pytest.raises(RuntimeError, match="test20"):
        explain.own_design("A", dev=False)


def test_end_to_end(frozen_project):
    write_manifest()
    tables = explain.run(dev=False)
    dirs = phase4_dirs(False)
    for name in ("p4_shap_top_features", "p4_shap_a2b", "p4_shap_b2a"):
        assert (dirs["tables"] / f"{name}.csv").exists()
    for name in ("shap_top_features", "shap_a2b", "shap_b2a"):
        assert (dirs["figures"] / f"{name}.png").stat().st_size > 0
    top = tables["p4_shap_top_features"]
    assert set(top["source"]) == {"A", "B"}
    for h in ("A", "B"):
        t = top[top.source == h]
        assert list(t["rank"]) == list(range(1, len(t) + 1)) and t["mean_abs_shap"].is_monotonic_decreasing
    a2b = tables["p4_shap_a2b"]
    assert set(a2b["outcome"]) == {"missed", "detected"} and set(a2b["timing"]) == {"all", "early", "later"}
    n = a2b[(a2b.level == "group") & (a2b.name == "last")].set_index("subgroup")["n_patients"]
    assert n["missed|all"] + n["detected|all"] == n["missed|early"] + n["missed|later"] + \
        n["detected|early"] + n["detected|later"]
    b2a = tables["p4_shap_b2a"]
    assert set(b2a["cohort"]) == {"A80 non-septic (imported)", "B80 non-septic (own)"}
