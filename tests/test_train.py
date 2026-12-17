"""Tests for src/train.py: CV, tuning, OOF threshold and freezing (decision 0015).
All on the synthetic project of tests/conftest.py."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from src import config
from src.models import MODEL_NAMES
from src.train import (
    FROZEN_KEYS,
    cv_masks,
    grid_edge,
    inner_es_patients,
    load_design,
    select_config,
    tune_and_freeze,
)
from src.utility import best_threshold


def splits_table() -> pd.DataFrame:
    return pd.read_parquet(config.SPLITS_PARQUET)


def test_train_mode_never_loads_test_patients(synthetic_project):
    sp = splits_table()
    test_ids = set(sp.loc[sp.split == "test", "patient_id"])
    for h in ("A", "B"):
        X, meta = load_design(h, "train")
        assert len(X) == len(meta) and X.dtype == np.float32
        assert set(meta["split"]) == {"train"}
        assert not (set(meta["patient_id"]) & test_ids)
        assert set(meta["hospital"].astype(str)) == {h}
    frozen = tune_and_freeze("lgbm", "A")
    oof = pd.read_parquet(config.PREDICTIONS_DIR / "oof_lgbm_A.parquet")
    assert not (set(oof["patient_id"]) & test_ids)
    assert frozen["n_train_patients"] == int(((sp.hospital == "A") & (sp.split == "train")).sum())


def test_dev_mode_never_loads_test_patients(synthetic_project):
    sp = splits_table()
    test_ids = set(sp.loc[sp.split == "test", "patient_id"])
    frozen = tune_and_freeze("logreg", "B", dev=True)
    oof = pd.read_parquet(config.PREDICTIONS_DIR / "dev" / "oof_logreg_B.parquet")
    assert not (set(oof["patient_id"]) & test_ids)
    assert set(oof["fold"]) <= {0, 1, 2, 3}                 # fold 4 is the stand-in test
    n_train_b = int(((sp.hospital == "B") & (sp.split == "train")).sum())
    assert frozen["n_train_patients"] < n_train_b
    assert (config.DEV_DIR / "frozen" / "logreg_B.json").exists()
    assert not (config.FROZEN_DIR / "logreg_B.json").exists()


def test_inner_es_split_is_patient_level_and_disjoint_from_heldout_fold(synthetic_project):
    _, meta = load_design("A", "train")
    es = inner_es_patients(meta, 0.10, config.SEED)
    per_patient = pd.Series(es).groupby(meta["patient_id"].to_numpy()).nunique()
    assert (per_patient == 1).all()
    pts = meta.groupby("patient_id")[["septic_patient"]].first().assign(es=pd.Series(es).groupby(meta["patient_id"].to_numpy()).first())
    for flag, g in pts.groupby("septic_patient"):
        assert g["es"].sum() >= 1 and g["es"].mean() == pytest.approx(0.10, abs=0.06)
    for fit, es_mask, val in cv_masks(meta, folds=[0, 1, 2, 3, 4], early_stopping=True):
        assert not (fit & val).any() and not (es_mask & val).any() and not (fit & es_mask).any()
        val_ids = set(meta.loc[val, "patient_id"])
        assert not (val_ids & set(meta.loc[fit | es_mask, "patient_id"]))


def test_oof_covers_every_training_row_once(synthetic_project):
    _, meta = load_design("B", "train")
    count = np.zeros(len(meta), dtype=int)
    for _, _, val in cv_masks(meta, folds=[0, 1, 2, 3, 4], early_stopping=False):
        count += val
    assert (count == 1).all()
    tune_and_freeze("lgbm", "B")
    oof = pd.read_parquet(config.PREDICTIONS_DIR / "oof_lgbm_B.parquet")
    assert len(oof) == len(meta) and oof["score"].notna().all()


def test_selection_uses_logloss():
    summary = pd.DataFrame({
        "config_id": [0, 0, 1, 1],
        "fold": [0, 1, 0, 1],
        "logloss": [0.30, 0.30, 0.25, 0.27],     # config 1 has the lower log-loss
        "auprc": [0.60, 0.62, 0.40, 0.41],       # config 0 has the higher AUPRC
        "auroc": [0.80, 0.81, 0.70, 0.71],
    })
    assert select_config(summary) == 1


def test_grid_edge_flagged():
    grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    assert grid_edge(1e-4, grid) and grid_edge(1.0, grid)
    assert not grid_edge(1e-2, grid)
    assert not grid_edge(0.1, (0.1,))                    # a one-value grid has no edge to flag


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_frozen_json_has_required_keys(synthetic_project, model):
    frozen = tune_and_freeze(model, "A")
    on_disk = json.loads((config.FROZEN_DIR / f"{model}_A.json").read_text())
    assert set(FROZEN_KEYS) <= set(on_disk)
    assert on_disk["model"] == model and on_disk["hospital"] == "A"
    assert len(on_disk["train_ids_sha256"]) == 64
    assert on_disk == json.loads(json.dumps(frozen))
    text = (config.FROZEN_DIR / f"{model}_A.json").read_text()
    sp = splits_table()
    assert not any(pid in text for pid in sp["patient_id"])     # no patient IDs in committed files


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_threshold_from_float32_oof_not_refit(synthetic_project, model):
    frozen = tune_and_freeze(model, "B")
    oof = pd.read_parquet(config.PREDICTIONS_DIR / f"oof_{model}_B.parquet")
    assert oof["score"].dtype == np.float32
    thr = best_threshold(oof, oof["score"].to_numpy())
    stored = math.inf if frozen["never_alert"] else frozen["threshold"]
    assert thr == stored
    assert np.array_equal(oof["score"].to_numpy() >= stored, oof["alert"].to_numpy())


def test_cv_summary_and_reliability_written(synthetic_project):
    tune_and_freeze("logreg", "A")
    tune_and_freeze("lgbm", "A")
    cv = pd.read_csv(config.TABLES_DIR / "cv_summary.csv")
    assert set(cv["model"]) == {"logreg", "lgbm"}
    assert cv.groupby("model")["chosen"].sum().eq(1).all()
    assert {"mean_logloss", "sd_logloss", "mean_auroc", "mean_auprc", "at_grid_edge"} <= set(cv.columns)
    assert (config.TABLES_DIR / "oof_reliability_logreg_A.csv").exists()
    tune_and_freeze("logreg", "A")                                   # rerun replaces, not duplicates
    assert len(pd.read_csv(config.TABLES_DIR / "cv_summary.csv")) == len(cv)


# --- Code-review fixes (Task 8) ------------------------------------------------------------
def test_frozen_json_records_model_file_hash(synthetic_project):
    from src.train import file_sha256

    lg = tune_and_freeze("lgbm", "A")
    assert lg["model_sha256"] == file_sha256(config.MODELS_DIR / "lgbm_A.txt")
    assert tune_and_freeze("sirs", "A")["model_sha256"] is None


def test_refuses_to_refreeze_after_final_eval(synthetic_project):
    config.FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    (config.FROZEN_DIR / "final_eval_run.json").write_text(
        json.dumps({"runs": [{"dev": False, "status": "completed"}]}))
    with pytest.raises(RuntimeError, match="final evaluation"):
        tune_and_freeze("sirs", "A")
    tune_and_freeze("sirs", "A", dev=True)       # dev runs are separate and stay allowed


# --- Phase 4 hooks (Task 2): no behaviour change for Phase 3 ----------------------
from src.train import cv_oof  # noqa: E402


def _inner_es_phase3(meta: pd.DataFrame, frac: float, seed: int) -> np.ndarray:
    """The Phase 3 implementation, kept verbatim to prove the default is unchanged."""
    pts = meta.groupby("patient_id", sort=True)["septic_patient"].first()
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for _, ids in pts.groupby(pts.to_numpy()).groups.items():
        ids = np.sort(np.asarray(ids, dtype=str))
        k = max(1, round(frac * len(ids))) if len(ids) > 1 else 0
        chosen.extend(rng.choice(ids, size=k, replace=False))
    return meta["patient_id"].isin(set(chosen)).to_numpy()


def test_inner_es_default_unchanged(synthetic_project):
    for h in ("A", "B"):
        _, meta = load_design(h, "train")
        for seed in (config.SEED, config.SEED + 3):
            assert np.array_equal(inner_es_patients(meta, 0.10, seed), _inner_es_phase3(meta, 0.10, seed))


def test_inner_es_strata_hospital(synthetic_project):
    _, ma = load_design("A", "train")
    _, mb = load_design("B", "train")
    meta = pd.concat([ma, mb], ignore_index=True)
    es = inner_es_patients(meta, 0.2, config.SEED, strata=("hospital", "septic_patient"))
    pts = meta.assign(es=es).groupby("patient_id").agg(h=("hospital", "first"), s=("septic_patient", "first"),
                                                         es=("es", "first"))
    pts["h"] = pts["h"].astype(str)
    for _, g in pts.groupby(["h", "s"]):
        assert g["es"].sum() >= 1 and g["es"].mean() == pytest.approx(0.2, abs=0.08)


def test_load_design_custom_features(synthetic_project):
    X, meta = load_design("A", "train", features=["HR__last", config.TIME_COL])
    assert X.shape[1] == 2
    assert np.array_equal(X[:, 1], meta[config.TIME_COL].to_numpy(np.float32))


def _lgbm_params(frozen_dir) -> dict:
    return json.loads((frozen_dir / "lgbm_A.json").read_text())["params"]


def test_cv_oof_identity_prep_matches_default(frozen_project):
    X, meta = load_design("A", "train")
    params = _lgbm_params(config.FROZEN_DIR)
    base, it0, _ = cv_oof("lgbm", params, X, meta, (0, 1, 2, 3, 4))
    same, it1, _ = cv_oof("lgbm", params, X, meta, (0, 1, 2, 3, 4), prep=lambda Xf, mf: (lambda Xp, mp: Xp))
    assert np.array_equal(base, same) and it0 == it1


def test_cv_oof_prep_fitted_on_fit_rows_only(synthetic_project):
    X, meta = load_design("B", "train")
    seen: list[set] = []

    def spy(X_fit, meta_fit):
        seen.append(set(meta_fit["patient_id"]))
        return lambda Xp, mp: Xp

    cv_oof("lgbm", {"num_leaves": 4, "min_child_samples": 5, "colsample_bytree": 1.0, "reg_lambda": 0.0},
           X, meta, (0, 1, 2, 3, 4), prep=spy)
    assert len(seen) == 5
    for k, (fit, es, val) in enumerate(cv_masks(meta, (0, 1, 2, 3, 4), early_stopping=True)):
        assert seen[k] == set(meta.loc[fit, "patient_id"])
        assert not seen[k] & set(meta.loc[es | val, "patient_id"])


def test_cv_oof_return_models_reproduces_oof(frozen_project):
    X, meta = load_design("A", "train")
    oof, _, _, models = cv_oof("lgbm", _lgbm_params(config.FROZEN_DIR), X, meta, (0, 1, 2, 3, 4),
                               return_models=True)
    saved = pd.read_parquet(config.PREDICTIONS_DIR / "oof_lgbm_A.parquet")
    assert np.array_equal(oof, saved["score"].to_numpy(np.float32))
    fold = meta["fold"].to_numpy()
    for k, m in enumerate(models):
        assert np.array_equal(m.predict_proba(X[fold == k])[:, 1].astype(np.float32), oof[fold == k])
