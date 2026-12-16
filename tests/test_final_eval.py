"""Tests for src/final_eval.py: the single test-set run (decisions 0013, 0015-0017).
All on the frozen synthetic project of tests/conftest.py."""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd
import pytest

from src import config
from src import final_eval as fe
from src.final_eval import (
    cohort_mask,
    dev_checks,
    h1_verdict,
    recompute_metrics,
    run_final_eval,
    training_ids,
)
from src.models import MODEL_NAMES
from src.train import ids_sha256

N_BOOT = 10


def tables_dir(dev: bool):
    return config.DEV_DIR / "tables" if dev else config.TABLES_DIR


def test_refuses_without_complete_frozen_set(frozen_project):
    (config.FROZEN_DIR / "qsofa_B.json").unlink()
    with pytest.raises(RuntimeError, match="frozen"):
        run_final_eval(n_boot=N_BOOT)


def test_refuses_on_parquet_hash_mismatch(frozen_project):
    df = pd.read_parquet(config.FEATURES_PARQUET)
    df.loc[0, "Temp__last"] = np.float32(40.0)
    df.to_parquet(config.FEATURES_PARQUET, index=False)
    with pytest.raises(RuntimeError, match="sha256"):
        run_final_eval(n_boot=N_BOOT)


def test_training_ids_hash_mismatch_raises(frozen_project):
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    frozen = json.loads((config.FROZEN_DIR / "lgbm_A.json").read_text())
    ids = training_ids(sp, "A", frozen["train_ids_sha256"])
    assert ids_sha256(ids) == frozen["train_ids_sha256"]
    # swap one training and one test patient of A
    a_train = sp.index[(sp.hospital == "A") & (sp.split == "train")][0]
    a_test = sp.index[(sp.hospital == "A") & (sp.split == "test")][0]
    sp.loc[[a_train, a_test], "split"] = ["test", "train"]
    with pytest.raises(RuntimeError, match="training IDs"):
        training_ids(sp, "A", frozen["train_ids_sha256"])
    sp.to_parquet(config.SPLITS_PARQUET, index=False)
    with pytest.raises(RuntimeError):
        run_final_eval(n_boot=N_BOOT)


def test_no_scored_patient_in_models_training_set(frozen_project, monkeypatch):
    run_final_eval(n_boot=N_BOOT)
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    for model in MODEL_NAMES:
        for h in ("A", "B"):
            pred = pd.read_parquet(config.PREDICTIONS_DIR / f"test_{model}_{h}.parquet")
            train = set(sp.loc[(sp.hospital == h) & (sp.split == "train"), "patient_id"])
            assert not (set(pred["patient_id"]) & train)

    real = fe.training_ids

    def planted(splits, hosp, sha, dev=False):
        ids = real(splits, hosp, sha, dev)
        other = "B" if hosp == "A" else "A"
        return ids | {splits.loc[(splits.hospital == other) & (splits.split == "test"), "patient_id"].iloc[0]}

    monkeypatch.setattr(fe, "training_ids", planted)
    with pytest.raises(RuntimeError, match="overlap"):
        run_final_eval(n_boot=N_BOOT, force=True, reason="test: planted overlap")


def test_whole_only_for_external_cells(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    for model in MODEL_NAMES:
        for h, other in (("A", "B"), ("B", "A")):
            pred = pd.read_parquet(config.PREDICTIONS_DIR / f"test_{model}_{h}.parquet")
            own = pred[pred["hospital"] == h]
            assert set(own["test_set"]) == {"test20"} and set(own["split"]) == {"test"}
            assert set(pred.loc[pred["hospital"] == other, "test_set"]) == {"test20", "whole"}
        m = pd.read_csv(tables_dir(False) / f"metrics_{model}.csv")
        assert set(m.loc[m.setting == "internal", "test_set"]) == {"test20"}
        assert set(m.loc[m.setting == "external", "test_set"]) == {"test20", "whole"}


def test_refuses_rerun_without_force(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    with pytest.raises(RuntimeError, match="already"):
        run_final_eval(n_boot=N_BOOT)


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_force_requires_reason(frozen_project, reason):
    run_final_eval(n_boot=N_BOOT)
    with pytest.raises(ValueError, match="reason"):
        run_final_eval(n_boot=N_BOOT, force=True, reason=reason)


def test_force_reason_logged(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    run_final_eval(n_boot=N_BOOT, force=True, reason="fixed a bug in X")
    log = json.loads((config.FROZEN_DIR / "final_eval_run.json").read_text())
    assert len(log["runs"]) == 2
    assert log["runs"][0]["reason"] is None and log["runs"][1]["reason"] == "fixed a bug in X"
    assert {"timestamp_utc", "git_commit", "n_boot"} <= set(log["runs"][1])


def _toy_meta() -> pd.DataFrame:
    rows = []
    for pid, first_pos in (("s_entry", 0), ("s_row5", 5), ("s_row6", 6), ("non", None)):
        n = 12
        label = np.zeros(n, int)
        if first_pos is not None:
            label[first_pos:] = 1
        rows.append(pd.DataFrame({
            "patient_id": pid, "hour": np.arange(n), config.TIME_COL: np.arange(1, n + 1),
            config.LABEL_COL: label, "septic_patient": first_pos is not None,
            "positive_at_entry": first_pos == 0,
            "onset_iculos": np.nan if first_pos is None else first_pos + 1 + 6,
        }))
    return pd.concat(rows, ignore_index=True)


def test_s1_s2_remove_only_flagged_septic_patients():
    meta = _toy_meta()
    kept = lambda c: set(meta.loc[cohort_mask(meta, c), "patient_id"])
    assert kept("all") == {"s_entry", "s_row5", "s_row6", "non"}
    assert kept("S1") == {"s_row5", "s_row6", "non"}
    assert kept("S2") == {"s_row6", "non"}


def test_s2_boundary_row5_excluded_row6_kept():
    meta = _toy_meta()
    s2 = cohort_mask(meta, "S2")
    assert not s2[meta.patient_id == "s_row5"].any()
    assert s2[meta.patient_id == "s_row6"].all()


def test_differences_have_all_cohorts_for_both_contrasts(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    d = pd.read_csv(tables_dir(False) / "differences.csv")
    for contrast in ("imported_vs_local", "same_model_drop"):
        sub = d[d.contrast == contrast]
        for model in MODEL_NAMES:
            for direction in ("A->B", "B->A"):
                got = set(sub.loc[(sub.model == model) & (sub.direction == direction), "cohort"])
                assert got == {"all", "S1", "S2"}, (contrast, model, direction)
    assert d.loc[d.contrast == "imported_vs_local", "paired"].all()
    assert not d.loc[d.contrast == "same_model_drop", "paired"].any()
    prim = d[d.primary_metric]
    assert set(prim["metric"]) == {"auroc"}
    assert set(prim["contrast"]) == {"imported_vs_local", "same_model_drop"}
    mvm = d[d.contrast == "model_vs_model"]
    assert set(mvm["cohort"]) == {"all"} and mvm["paired"].all() and len(mvm) > 0


def _h1_tables(imp_int_ci, imp_slope_ci, imp_dist, loc_dist, auroc_loss, model="lgbm"):
    """Metrics/differences for direction A->B (imported = A model on B, local = B model on B)."""
    rows = []
    for train, (int_ci, slope_ci, dist) in (("A", (imp_int_ci, imp_slope_ci, imp_dist)),
                                             ("B", ((-0.01, 0.01), (0.99, 1.01), loc_dist))):
        base = dict(model=model, train_hosp=train, test_hosp="B", test_set="test20", cohort="all")
        rows += [base | dict(metric="cal_intercept", value=np.mean(int_ci), ci_low=int_ci[0], ci_high=int_ci[1]),
                 base | dict(metric="cal_slope", value=np.mean(slope_ci), ci_low=slope_ci[0], ci_high=slope_ci[1]),
                 base | dict(metric="cal_intercept_dist", value=dist[0], ci_low=np.nan, ci_high=np.nan),
                 base | dict(metric="cal_slope_dist", value=dist[1], ci_low=np.nan, ci_high=np.nan)]
    metrics = pd.DataFrame(rows)
    diffs = pd.DataFrame([dict(model=model, contrast="imported_vs_local", direction="A->B", cohort="all",
                               metric="auroc", diff=auroc_loss)])
    return metrics, diffs


@pytest.mark.parametrize("case, expected", [
    # (imported intercept CI, slope CI, imported (|a|, |b-1|), local (|a|, |b-1|), AUROC loss)
    (((0.2, 0.5), (0.9, 1.1), (0.35, 0.0), (0.05, 0.0), 0.02), dict(a=True, b=True, c=True, s=True)),
    (((0.2, 0.5), (0.9, 1.1), (0.35, 0.0), (0.05, 0.0), 0.06), dict(a=True, b=True, c=False, s=False)),
    (((-0.1, 0.2), (0.8, 1.1), (0.05, 0.05), (0.01, 0.01), 0.01), dict(a=False, b=False, c=True, s=False)),
    # slope meets (a) but fails (b); intercept meets both -> supported via intercept
    (((0.2, 0.5), (0.5, 0.8), (0.35, 0.10), (0.05, 0.20), 0.01), dict(a=True, b=True, c=True, s=True)),
    # slope meets (a) but fails (b); intercept fails (a) -> not supported
    (((-0.1, 0.2), (0.5, 0.8), (0.05, 0.10), (0.01, 0.20), 0.01), dict(a=True, b=False, c=True, s=False)),
])
def test_h1_verdict_rule(case, expected):
    metrics, diffs = _h1_tables(*case)
    v = h1_verdict(metrics, diffs)
    row = v[(v.model == "lgbm") & (v.direction == "A->B") & (v.cohort == "all")].iloc[0]
    assert (row.criterion_a, row.criterion_b, row.criterion_c, row.supported) == \
        (expected["a"], expected["b"], expected["c"], expected["s"])
    assert row.auroc_loss == pytest.approx(case[4])


def test_h1_verdict_models(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    v = pd.read_csv(tables_dir(False) / "h1_verdict.csv")
    assert set(v["model"]) == {"lgbm", "logreg"}
    assert v.loc[v.model == "lgbm", "primary_model"].all()
    assert not v.loc[v.model == "logreg", "primary_model"].any()
    assert len(v) == 2 * 2 * 3        # models x directions x cohorts


def test_saved_predictions_reproduce_alerts(frozen_project):
    # make one model never alert: its frozen threshold becomes null / never_alert
    path = config.FROZEN_DIR / "qsofa_A.json"
    rec = json.loads(path.read_text())
    rec.update(threshold=None, never_alert=True)
    path.write_text(json.dumps(rec))
    run_final_eval(n_boot=N_BOOT)
    for model in MODEL_NAMES:
        for h in ("A", "B"):
            rec = json.loads((config.FROZEN_DIR / f"{model}_{h}.json").read_text())
            thr = math.inf if rec["never_alert"] else rec["threshold"]
            pred = pd.read_parquet(config.PREDICTIONS_DIR / f"test_{model}_{h}.parquet")
            assert pred["score"].dtype == np.float32
            assert np.array_equal(pred["score"].to_numpy() >= thr, pred["alert"].to_numpy())
    assert not pd.read_parquet(config.PREDICTIONS_DIR / "test_qsofa_A.parquet")["alert"].any()


def test_recompute_from_predictions_matches_run(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    tables = recompute_metrics(n_boot=N_BOOT)
    for name, df in tables.items():
        on_disk = pd.read_csv(tables_dir(False) / f"{name}.csv")
        pd.testing.assert_frame_equal(df.reset_index(drop=True), on_disk, check_dtype=False, atol=1e-12)


def test_no_patient_ids_in_committed_outputs(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    ids = pd.read_parquet(config.SPLITS_PARQUET)["patient_id"].tolist()
    for path in (config.FROZEN_DIR.parent).rglob("*"):
        if path.is_file():
            text = path.read_text()
            assert not any(pid in text for pid in ids), path


def test_dev_mode_uses_fold4_standin_only_and_prints_checks_only(frozen_project, capsys):
    run_final_eval(n_boot=N_BOOT, dev=True)
    out = capsys.readouterr().out
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    test_ids = set(sp.loc[sp.split == "test", "patient_id"])
    for model in MODEL_NAMES:
        for h in ("A", "B"):
            pred = pd.read_parquet(config.PREDICTIONS_DIR / "dev" / f"test_{model}_{h}.parquet")
            assert not (set(pred["patient_id"]) & test_ids)
            own = pred[pred["hospital"] == h]
            assert set(own["fold"]) == {4}
    checks = dev_checks(config.DEV_DIR)
    assert checks["passed"].all(), checks[~checks["passed"]]
    # only check names and pass/fail are printed: no metric values (no decimal numbers)
    assert re.search(r"\d\.\d", out) is None, out
    assert all(line.startswith(("Dev checks:", "  [PASS]", "  [FAIL]")) for line in out.strip().splitlines())
    assert not (config.TABLES_DIR / "metrics_lgbm.csv").exists()
    run_final_eval(n_boot=N_BOOT, dev=True)    # dev runs may be repeated


# --- Code-review fixes (Task 8) ------------------------------------------------------------
def test_crashed_run_is_logged_and_blocks_rerun(frozen_project, monkeypatch):
    """A run that scores the test sets and then crashes still counts as a run."""
    def boom(*args, **kwargs):
        raise RuntimeError("simulated crash while building tables")

    real_build_tables = fe.build_tables
    monkeypatch.setattr(fe, "build_tables", boom)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_final_eval(n_boot=N_BOOT)
    log = json.loads((config.FROZEN_DIR / "final_eval_run.json").read_text())
    assert len(log["runs"]) == 1 and log["runs"][0]["status"] == "started"
    monkeypatch.setattr(fe, "build_tables", real_build_tables)
    with pytest.raises(RuntimeError, match="already"):
        run_final_eval(n_boot=N_BOOT)


def test_completed_run_marked_completed(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    log = json.loads((config.FROZEN_DIR / "final_eval_run.json").read_text())
    assert [r["status"] for r in log["runs"]] == ["completed"]


@pytest.mark.parametrize("model", ["lgbm", "logreg"])
def test_refuses_model_file_not_matching_frozen_record(frozen_project, model):
    path = config.MODELS_DIR / (f"{model}_A.txt" if model == "lgbm" else f"{model}_A.joblib")
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="model file"):
        run_final_eval(n_boot=N_BOOT)


def test_recompute_refuses_changed_threshold(frozen_project):
    run_final_eval(n_boot=N_BOOT)
    path = config.FROZEN_DIR / "lgbm_A.json"
    rec = json.loads(path.read_text())
    saved = pd.read_parquet(config.PREDICTIONS_DIR / "test_lgbm_A.parquet")["alert"]
    # flip the alerts: a threshold above every score if any saved alert is on, else below every score
    rec.update(never_alert=False, threshold=2.0 if saved.any() else -1.0)
    path.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="alert"):
        recompute_metrics(n_boot=N_BOOT)
