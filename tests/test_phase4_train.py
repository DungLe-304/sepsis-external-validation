"""Tests for src/phase4_train.py (decisions 0018, 0020, 0022), on the synthetic project."""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src import arms, config
from src.guards import check_phase3_untouched, phase4_dirs, write_manifest
from src.models import make_lgbm
from src.phase4_train import arm_design, tune_and_freeze_arm
from src.train import cv_masks
from src.utility import best_threshold


@pytest.fixture
def p4_project(frozen_project):
    """Frozen Phase 3 synthetic project plus its manifest."""
    write_manifest()
    return frozen_project


def test_pooled_folds_are_union_of_hospital_folds(p4_project):
    X, meta, feats, _ = arm_design(config.POOLED, "AB", dev=False)
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    for k in range(5):
        expected = set(sp.loc[(sp.split == "train") & (sp.fold == k), "patient_id"])
        assert set(meta.loc[meta.fold == k, "patient_id"]) == expected
    assert set(meta["hospital"]) == {"A", "B"} and set(meta["split"]) == {"train"}


def test_pooled_thresholds_per_hospital_and_unweighted(p4_project):
    rec = tune_and_freeze_arm(config.POOLED, "AB", "lgbm")
    oof = pd.read_parquet(phase4_dirs(False)["predictions"] / "oof_lgbm_pooled_AB.parquet")
    for h in ("A", "B"):
        sub = oof[oof.hospital == h].reset_index(drop=True)
        assert rec["thresholds"][h] == best_threshold(sub, sub["score"].to_numpy(np.float32))
        assert rec["internal_oof_auroc"][h] == pytest.approx(rec["oof_metrics"][h]["auroc"])
    X, meta, feats, _ = arm_design(config.POOLED, "AB", dev=False)
    saved = lgb.Booster(model_file=str(phase4_dirs(False)["models"] / "lgbm_pooled_AB.txt"))
    ref = make_lgbm(rec["params"] | {"n_estimators": rec["n_iter"]}).fit(X, meta[config.LABEL_COL].to_numpy())
    assert np.allclose(saved.predict(X), ref.predict_proba(X)[:, 1])        # unweighted refit


def test_pooled_es_split_stratified_by_hospital(p4_project):
    X, meta, _, _ = arm_design(config.POOLED, "AB", dev=False)
    for fit, es, val in cv_masks(meta, (0, 1, 2, 3, 4), True, es_strata=("hospital", "septic_patient")):
        assert set(meta.loc[es, "hospital"]) == {"A", "B"}


def test_no_missing_imputer_fitted_on_fit_rows_only(p4_project, monkeypatch):
    seen: list[set] = []
    orig = arms.DonorImputer.fit

    def spy(self, X, meta, feats):
        seen.append(set(meta["patient_id"]))
        return orig(self, X, meta, feats)

    monkeypatch.setattr(arms.DonorImputer, "fit", spy)
    rec = tune_and_freeze_arm("no_missing", "A")
    assert "EtCO2" in rec["drop_vars"] and not any(c.startswith("EtCO2") for c in rec["features"])
    X, meta, _, _ = arm_design("no_missing", "A", dev=False)
    n_cfg = len(config.LGBM_GRID["num_leaves"])
    masks = list(cv_masks(meta, (0, 1, 2, 3, 4), True))
    for c in range(n_cfg):
        for k, (fit, es, val) in enumerate(masks):
            assert seen[c * 5 + k] == set(meta.loc[fit, "patient_id"])
    assert seen[-1] == set(meta["patient_id"])                                  # final refit: all training rows
    assert rec["imputer_sha256"]


@pytest.mark.parametrize("arm", ["vitals_only", "no_unit", "iculos"])
def test_outputs_only_in_phase4_dirs(p4_project, arm):
    rec = tune_and_freeze_arm(arm, "B")
    d = phase4_dirs(False)
    assert (d["frozen"] / f"lgbm_{arm}_B.json").exists()
    assert (d["predictions"] / f"oof_lgbm_{arm}_B.parquet").exists()
    assert (d["tables"] / "p4_cv_summary.csv").exists()
    check_phase3_untouched()
    assert rec["post_phase3"] and rec["threshold"] == rec["thresholds"]["B"]
    if arm == "iculos":
        assert config.TIME_COL in rec["features"]


def test_dev_mode_writes_to_dev_dirs(p4_project):
    tune_and_freeze_arm("no_unit", "A", dev=True)
    assert (phase4_dirs(True)["frozen"] / "lgbm_no_unit_A.json").exists()
    assert not (phase4_dirs(False)["frozen"] / "lgbm_no_unit_A.json").exists()


def test_refuses_after_logged_phase4_eval(p4_project):
    d = phase4_dirs(False)["frozen"]
    d.mkdir(parents=True, exist_ok=True)
    (d / config.P4_EVAL_LOG).write_text(json.dumps({"runs": [{"dev": False, "status": "completed"}]}))
    with pytest.raises(RuntimeError, match="already been run"):
        tune_and_freeze_arm("no_unit", "A")


def test_refuses_if_phase3_artifact_changed(p4_project):
    target = config.FROZEN_DIR / "lgbm_B.json"
    target.write_text(target.read_text() + " ")
    with pytest.raises(RuntimeError, match="lgbm_B.json"):
        tune_and_freeze_arm("no_unit", "B")


def test_pooled_logreg(p4_project):
    rec = tune_and_freeze_arm(config.POOLED, "AB", "logreg")
    assert set(rec["thresholds"]) == {"A", "B"} and rec["model"] == "logreg"
    assert (phase4_dirs(False)["models"] / "logreg_pooled_AB.joblib").exists()
    with pytest.raises(ValueError):
        tune_and_freeze_arm("no_unit", "A", "logreg")
