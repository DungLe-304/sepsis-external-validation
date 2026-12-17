"""Tests for src/guards.py: the Phase 3 manifest and the no-test-patient guard (decision 0020)."""
from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.guards import (
    assert_no_test_patients,
    check_phase3_untouched,
    phase3_manifest,
    phase4_dirs,
    write_manifest,
)


def test_manifest_covers_phase3_artifacts(frozen_project):
    man = phase3_manifest()
    names = {k.rsplit("/", 1)[-1] for k in man}
    assert {"lgbm_A.json", "cv_summary.csv", "lgbm_A.txt", "oof_lgbm_A.parquet"} <= names
    assert not any("/dev/" in k or "/phase4/" in k for k in man)


def test_manifest_detects_change(frozen_project):
    path = write_manifest()
    check_phase3_untouched(path)                      # unchanged: passes
    target = config.FROZEN_DIR / "lgbm_A.json"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="lgbm_A.json"):
        check_phase3_untouched(path)


def test_manifest_detects_added_and_missing_files(frozen_project):
    path = write_manifest()
    (config.TABLES_DIR / "p4_sneaky.csv").write_text("x\n")
    with pytest.raises(RuntimeError, match="p4_sneaky.csv"):
        check_phase3_untouched(path)
    (config.TABLES_DIR / "p4_sneaky.csv").unlink()
    (config.PREDICTIONS_DIR / "oof_lgbm_B.parquet").unlink()
    with pytest.raises(RuntimeError, match="oof_lgbm_B.parquet"):
        check_phase3_untouched(path)


def test_phase4_outputs_do_not_count_as_phase3(frozen_project):
    path = write_manifest()
    for d in phase4_dirs(dev=False).values():
        d.mkdir(parents=True, exist_ok=True)
        (d / "x.parquet").write_text("x")
    check_phase3_untouched(path)
    assert all("phase4" in str(d) for d in phase4_dirs(dev=True).values())


def test_assert_no_test_patients_raises(synthetic_project):
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    train_id = sp.loc[sp.split == "train", "patient_id"].iloc[0]
    test_id = sp.loc[sp.split == "test", "patient_id"].iloc[0]
    assert_no_test_patients(pd.DataFrame({"patient_id": [train_id]}))
    with pytest.raises(RuntimeError, match="test20"):
        assert_no_test_patients(pd.DataFrame({"patient_id": [train_id, test_id]}))


def test_committed_only_ignores_gitignored_files_but_not_tables(frozen_project):
    """A fresh clone has the committed results but no models and no predictions."""
    path = write_manifest()
    for p in [*config.MODELS_DIR.glob("lgbm_*"), *config.PREDICTIONS_DIR.glob("*.parquet")]:
        p.unlink()
    with pytest.raises(RuntimeError, match="missing"):
        check_phase3_untouched(path)                  # the full check stays strict
    check_phase3_untouched(path, committed_only=True)
    target = config.TABLES_DIR / "cv_summary.csv"
    target.write_text(target.read_text() + "\n")
    with pytest.raises(RuntimeError, match="cv_summary.csv"):
        check_phase3_untouched(path, committed_only=True)
