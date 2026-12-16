"""The single test-set evaluation (decisions 0013, 0015, 0016, 0017).

Scores each frozen model (4 models x 2 training hospitals) on:
- its own hospital's held-out 20% (internal cell, ``test20`` only);
- the other hospital's held-out 20% (external, ``test20``);
- the whole other hospital (external, ``whole``; never the training hospital's).

Before any scoring it checks three things:
- the frozen set is complete;
- the parquet files match the frozen sha256 values;
- each model's training IDs, rebuilt from ``splits.parquet``, match the frozen hash
  and do not overlap the patients it is about to score.

Row-level predictions are saved; every table is then built from those predictions
alone (``build_tables``), so ``recompute_metrics`` can rebuild them without retraining.

A second real run needs ``--force`` with a non-empty ``--reason``; the reason is
logged in ``results/frozen/final_eval_run.json``. Dev mode uses training patients
only (decision 0015), may be repeated, and prints only pass/fail checks.

Run: ``python -m src.final_eval [--dev] [--n-boot N] [--force --reason "..."]``
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.bootstrap import bootstrap_metrics, paired_difference, unpaired_difference
from src.evaluate import reliability_table
from src.models import MODEL_NAMES, PROBABILITY_MODELS, RULES, predict_scores
from src.train import (
    DEV_CV_FOLDS,
    DEV_STANDIN_FOLD,
    FINAL_EVAL_LOG,
    HOSPITALS,
    dev_patients,
    feature_names,
    file_sha256,
    git_commit,
    ids_sha256,
    load_design,
    output_dirs,
)

COHORTS = ("all", "S1", "S2")
S2_MIN_ROWS = 6            # S2 excludes septic patients whose first positive row index is < 6
H1_MODELS = {"lgbm": True, "logreg": False}   # model -> primary for the H1 verdict
H1_AUROC_MARGIN = 0.05
RUN_LOG = FINAL_EVAL_LOG
ID_COLS_OUT = ["patient_id", "hospital", "hour", config.TIME_COL, config.LABEL_COL,
               "septic_patient", "onset_iculos", "positive_at_entry", "split", "fold"]


def other(h: str) -> str:
    return "B" if h == "A" else "A"


# --- Cohorts ---------------------------------------------------------------------
def cohort_mask(meta: pd.DataFrame, cohort: Literal["all", "S1", "S2"]) -> np.ndarray:
    """Rows kept in a cohort (decision 0016). S1 drops positive-at-entry septic
    patients; S2 drops septic patients whose first positive row index (``hour``) is < 6.
    Non-septic patients are always kept."""
    if cohort == "all":
        return np.ones(len(meta), dtype=bool)
    if cohort == "S1":
        return ~(meta["septic_patient"].to_numpy(bool) & meta["positive_at_entry"].to_numpy(bool))
    if cohort == "S2":
        pos = meta[meta[config.LABEL_COL] == 1]
        first_row = pos.groupby("patient_id")["hour"].min()
        early = set(first_row.index[first_row < S2_MIN_ROWS])
        return ~meta["patient_id"].isin(early).to_numpy()
    raise ValueError(f"unknown cohort {cohort!r}")


# --- Guards ------------------------------------------------------------------------
def load_frozen(frozen_dir: Path, check_hashes: bool = True) -> dict[tuple[str, str], dict]:
    """All 8 frozen records; raises if any is missing or the parquet hashes changed."""
    records = {}
    missing = []
    for h in HOSPITALS:
        for m in MODEL_NAMES:
            path = frozen_dir / f"{m}_{h}.json"
            if not path.exists():
                missing.append(path.name)
                continue
            records[(m, h)] = json.loads(path.read_text())
    if missing:
        raise RuntimeError(f"incomplete frozen set in {frozen_dir}: missing {', '.join(missing)}")
    if check_hashes:
        current = {"features_sha256": file_sha256(config.FEATURES_PARQUET),
                   "splits_sha256": file_sha256(config.SPLITS_PARQUET)}
        for key, rec in records.items():
            for field, value in current.items():
                if rec[field] != value:
                    raise RuntimeError(f"{field} of {key} does not match the current parquet file "
                                       "(data changed since the freeze)")
    return records


def training_ids(splits: pd.DataFrame, hospital: str, expected_sha256: str, dev: bool = False) -> set[str]:
    """A model's training patient IDs rebuilt from ``splits.parquet`` and verified
    against the frozen hash (decision 0015)."""
    sp = splits[splits["hospital"].astype(str) == hospital]
    if dev:
        pts = dev_patients(hospital, splits)
        ids = set(sp.loc[sp["patient_id"].isin(pts) & sp["fold"].isin(DEV_CV_FOLDS), "patient_id"])
    else:
        ids = set(sp.loc[sp["split"] == "train", "patient_id"])
    if ids_sha256(ids) != expected_sha256:
        raise RuntimeError(f"training IDs of hospital {hospital} do not match the frozen hash")
    return ids


def _check_no_overlap(scored: pd.Series, train_ids: set[str], label: str) -> None:
    overlap = set(scored.astype(str)) & train_ids
    if overlap:
        raise RuntimeError(f"{label}: {len(overlap)} scored patients overlap the model's training set")


# --- Scoring ---------------------------------------------------------------------------
def _frames(dev: bool) -> dict[tuple[str, str], tuple[np.ndarray, pd.DataFrame]]:
    """(hospital, test_set) -> (X, meta). Dev: fold-4 stand-in and the dev subsample."""
    frames = {}
    for h in HOSPITALS:
        if dev:
            X, meta = load_design(h, "train", patients=dev_patients(h))
            standin = (meta["fold"] == DEV_STANDIN_FOLD).to_numpy()
            frames[(h, "test20")] = (X[standin], meta[standin].reset_index(drop=True))
            frames[(h, "whole")] = (X, meta)
        else:
            frames[(h, "test20")] = load_design(h, "test")
            frames[(h, "whole")] = load_design(h, "all")
    return frames


def _threshold(rec: dict) -> float:
    return math.inf if rec["never_alert"] else float(rec["threshold"])


def _model_path(model: str, hospital: str, models_dir: Path) -> Path | None:
    if model in RULES:
        return None
    return models_dir / (f"lgbm_{hospital}.txt" if model == "lgbm" else f"logreg_{hospital}.joblib")


def _check_model_file(model: str, hospital: str, rec: dict, models_dir: Path) -> None:
    """The model file must be the one its frozen record was written for."""
    path = _model_path(model, hospital, models_dir)
    if path is not None and file_sha256(path) != rec["model_sha256"]:
        raise RuntimeError(f"model file {path.name} does not match the sha256 in its frozen record; "
                           "refreeze before evaluating")


def _score(model: str, hospital: str, X: np.ndarray, models_dir: Path, feats: list[str]) -> np.ndarray:
    if model in RULES:
        return X[:, feats.index(RULES[model])].astype(np.float32)
    path = _model_path(model, hospital, models_dir)
    if model == "lgbm":
        return lgb.Booster(model_file=str(path)).predict(X).astype(np.float32)
    return predict_scores(joblib.load(path), X)


def score_all(frozen: dict, dev: bool) -> dict[tuple[str, str], pd.DataFrame]:
    """Predictions per (model, training hospital), with the overlap guard."""
    dirs = output_dirs(dev)
    feats = feature_names()
    splits = pd.read_parquet(config.SPLITS_PARQUET)
    frames = _frames(dev)
    preds = {}
    for (model, h), rec in frozen.items():
        if rec["features"] != feats:
            raise RuntimeError(f"feature list of {model}_{h} differs from features.parquet")
        _check_model_file(model, h, rec, dirs["models"])
        train_ids = training_ids(splits, h, rec["train_ids_sha256"], dev)
        thr = _threshold(rec)
        parts = []
        for test_hosp, test_set in ((h, "test20"), (other(h), "test20"), (other(h), "whole")):
            X, meta = frames[(test_hosp, test_set)]
            _check_no_overlap(meta["patient_id"], train_ids, f"{model}_{h} on {test_hosp} {test_set}")
            s = _score(model, h, X, dirs["models"], feats)
            parts.append(meta[ID_COLS_OUT].assign(score=s, alert=s >= thr, test_set=test_set))
        preds[(model, h)] = pd.concat(parts, ignore_index=True)
    return preds


# --- Tables ------------------------------------------------------------------------------
def _cell(pred: pd.DataFrame, test_hosp: str, test_set: str, cohort: str) -> tuple[pd.DataFrame, np.ndarray]:
    sub = pred[(pred["hospital"].astype(str) == test_hosp) & (pred["test_set"] == test_set)].reset_index(drop=True)
    keep = cohort_mask(sub, cohort)
    sub = sub[keep].reset_index(drop=True)
    return sub, sub["score"].to_numpy(np.float32)


def _cells(h: str):
    """(test_hosp, test_set, setting, cohorts) for a model trained at h."""
    return ((h, "test20", "internal", COHORTS), (other(h), "test20", "external", COHORTS),
            (other(h), "whole", "external", ("all",)))


def _metrics_table(preds, frozen, n_boot: int, seed: int) -> dict[str, pd.DataFrame]:
    out = {}
    for model in MODEL_NAMES:
        rows = []
        for h in HOSPITALS:
            rec = frozen[(model, h)]
            for test_hosp, test_set, setting, cohorts in _cells(h):
                for cohort in cohorts:
                    meta, s = _cell(preds[(model, h)], test_hosp, test_set, cohort)
                    bm = bootstrap_metrics(meta, s, _threshold(rec), model in PROBABILITY_MODELS, n_boot, seed)
                    pts = meta.groupby("patient_id")["septic_patient"].first()
                    prevalence = float(bm.loc[bm["metric"] == "prevalence", "value"].iloc[0])
                    rows.append(bm.assign(model=model, train_hosp=h, test_hosp=test_hosp, test_set=test_set,
                                          cohort=cohort, setting=setting, n_patients=len(pts),
                                          n_septic=int(pts.sum()), prevalence=prevalence))
        cols = ["model", "train_hosp", "test_hosp", "test_set", "cohort", "setting", "metric", "value",
                "ci_low", "ci_high", "n_valid", "n_patients", "n_septic", "prevalence"]
        out[f"metrics_{model}"] = pd.concat(rows, ignore_index=True)[cols]
    return out


def _differences_table(preds, frozen, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []

    def add(df, **kw):
        rows.append(df.assign(**kw))

    for model in MODEL_NAMES:
        prob = model in PROBABILITY_MODELS
        for src in HOSPITALS:
            dst = other(src)
            for cohort in COHORTS:
                # Primary: local (trained at dst) minus imported (trained at src), same patients.
                m_loc, s_loc = _cell(preds[(model, dst)], dst, "test20", cohort)
                m_imp, s_imp = _cell(preds[(model, src)], dst, "test20", cohort)
                d = paired_difference(m_loc, s_loc, _threshold(frozen[(model, dst)]), prob,
                                      m_imp, s_imp, _threshold(frozen[(model, src)]), prob, n_boot, seed)
                add(d, model=model, contrast="imported_vs_local", direction=f"{src}->{dst}", cohort=cohort,
                    comparison=f"local {dst} - imported {src}", paired=True)
                # Secondary: same model, internal minus external (different patients).
                m_int, s_int = _cell(preds[(model, src)], src, "test20", cohort)
                thr = _threshold(frozen[(model, src)])
                d = unpaired_difference(m_int, s_int, thr, m_imp, s_imp, thr, prob, n_boot, seed)
                add(d, model=model, contrast="same_model_drop", direction=f"{src}->{dst}", cohort=cohort,
                    comparison=f"internal {src} - external {dst}", paired=False)

    for h in HOSPITALS:
        better_rule = max(RULES, key=lambda r: frozen[(r, h)]["oof_metrics"]["utility"] or -math.inf)
        for test_hosp in HOSPITALS:
            m_g, s_g = _cell(preds[("lgbm", h)], test_hosp, "test20", "all")
            for rival in ("logreg", better_rule):
                m_r, s_r = _cell(preds[(rival, h)], test_hosp, "test20", "all")
                d = paired_difference(m_g, s_g, _threshold(frozen[("lgbm", h)]), True,
                                      m_r, s_r, _threshold(frozen[(rival, h)]), rival in PROBABILITY_MODELS,
                                      n_boot, seed)
                add(d, model="lgbm", contrast="model_vs_model", direction=f"{h}->{test_hosp}", cohort="all",
                    comparison=f"lgbm - {rival}", paired=True)

    out = pd.concat(rows, ignore_index=True)
    out["primary_metric"] = (out["metric"] == "auroc") & out["contrast"].isin(["imported_vs_local", "same_model_drop"])
    cols = ["model", "contrast", "direction", "cohort", "comparison", "metric", "diff", "ci_low", "ci_high",
            "n_valid", "paired", "primary_metric"]
    return out[cols]


def h1_verdict(metrics: pd.DataFrame, differences: pd.DataFrame) -> pd.DataFrame:
    """Pre-specified H1 rule (decision 0017), per model, direction and cohort.

    Imported = model trained at src scored on dst's test20; local = same model type
    trained at dst on the same patients. Supported iff (a) the imported intercept CI
    excludes 0 or slope CI excludes 1, (b) on such a measure the imported model is
    further from ideal than the local one (point estimates), and (c) the AUROC loss
    (local − imported) is < 0.05.
    """
    def get(model, train, dst, cohort, metric, col="value"):
        r = metrics[(metrics["model"] == model) & (metrics["train_hosp"] == train) & (metrics["test_hosp"] == dst)
                    & (metrics["test_set"] == "test20") & (metrics["cohort"] == cohort) & (metrics["metric"] == metric)]
        return float(r[col].iloc[0]) if len(r) else math.nan

    rows = []
    for model, primary in H1_MODELS.items():
        for src in HOSPITALS:
            dst = other(src)
            for cohort in COHORTS:
                # Undefined measures (NaN) never meet a criterion: comparisons with NaN are False.
                a_int = (get(model, src, dst, cohort, "cal_intercept", "ci_low") > 0
                         or get(model, src, dst, cohort, "cal_intercept", "ci_high") < 0)
                a_slope = (get(model, src, dst, cohort, "cal_slope", "ci_low") > 1
                           or get(model, src, dst, cohort, "cal_slope", "ci_high") < 1)
                b_int = get(model, src, dst, cohort, "cal_intercept_dist") > get(model, dst, dst, cohort, "cal_intercept_dist")
                b_slope = get(model, src, dst, cohort, "cal_slope_dist") > get(model, dst, dst, cohort, "cal_slope_dist")
                d = differences[(differences["model"] == model) & (differences["contrast"] == "imported_vs_local")
                                & (differences["direction"] == f"{src}->{dst}") & (differences["cohort"] == cohort)
                                & (differences["metric"] == "auroc")]
                loss = float(d["diff"].iloc[0]) if len(d) else math.nan
                crit_a = bool(a_int or a_slope)
                crit_b = bool((a_int and b_int) or (a_slope and b_slope))
                crit_c = bool(loss < H1_AUROC_MARGIN)
                rows.append({"model": model, "primary_model": primary, "direction": f"{src}->{dst}",
                             "cohort": cohort, "criterion_a": crit_a,
                             "a_measure": "+".join(n for n, f in (("intercept", a_int), ("slope", a_slope)) if f) or "none",
                             "criterion_b": crit_b, "criterion_c": crit_c, "auroc_loss": loss,
                             "supported": crit_a and crit_b and crit_c})
    return pd.DataFrame(rows)


def _reliability_tables(preds) -> dict[str, pd.DataFrame]:
    out = {}
    for model in PROBABILITY_MODELS:
        parts = []
        for h in HOSPITALS:
            for test_hosp in (h, other(h)):
                meta, s = _cell(preds[(model, h)], test_hosp, "test20", "all")
                parts.append(reliability_table(meta[config.LABEL_COL].to_numpy(), s)
                             .assign(model=model, train_hosp=h, test_hosp=test_hosp))
        out[f"reliability_{model}"] = pd.concat(parts, ignore_index=True)
    return out


def build_tables(preds: dict, frozen: dict, n_boot: int, seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Every output table, from saved predictions and frozen thresholds only."""
    tables = _metrics_table(preds, frozen, n_boot, seed)
    tables["differences"] = _differences_table(preds, frozen, n_boot, seed)
    metrics_all = pd.concat([tables[f"metrics_{m}"] for m in MODEL_NAMES], ignore_index=True)
    tables["h1_verdict"] = h1_verdict(metrics_all, tables["differences"])
    tables.update(_reliability_tables(preds))
    return tables


def _load_predictions(dev: bool) -> dict[tuple[str, str], pd.DataFrame]:
    pred_dir = output_dirs(dev)["predictions"]
    return {(m, h): pd.read_parquet(pred_dir / f"test_{m}_{h}.parquet") for h in HOSPITALS for m in MODEL_NAMES}


def recompute_metrics(n_boot: int, dev: bool = False, seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Rebuild every table from the saved predictions (no features, no models)."""
    frozen = load_frozen(output_dirs(dev)["frozen"], check_hashes=False)
    preds = _load_predictions(dev)
    for (m, h), pred in preds.items():   # the frozen thresholds must still produce the saved alerts
        if not np.array_equal(pred["score"].to_numpy() >= _threshold(frozen[(m, h)]), pred["alert"].to_numpy()):
            raise RuntimeError(f"saved alerts of {m}_{h} do not match its frozen threshold; "
                               "the frozen records changed after the final evaluation")
    return build_tables(preds, frozen, n_boot, seed)


# --- Dev checks -------------------------------------------------------------------------
def dev_checks(dev_dir: Path) -> pd.DataFrame:
    """Pass/fail checks on the dev-run outputs. No metric values are reported."""
    tables_dir, frozen_dir = dev_dir / "tables", dev_dir / "frozen"
    checks: list[tuple[str, bool]] = []
    files = {m: tables_dir / f"metrics_{m}.csv" for m in MODEL_NAMES}
    checks.append(("metrics table written for every model", all(p.exists() for p in files.values())))
    if not all(p.exists() for p in files.values()):
        return pd.DataFrame(checks, columns=["check", "passed"])
    metrics = pd.concat([pd.read_csv(p) for p in files.values()], ignore_index=True)

    expected = {(h, t, s, c) for h in HOSPITALS for (t, s, _, cs) in _cells(h) for c in cs}
    cells_ok = all({tuple(r) for r in metrics.loc[metrics.model == m, ["train_hosp", "test_hosp", "test_set", "cohort"]]
                    .drop_duplicates().itertuples(index=False)} == expected for m in MODEL_NAMES)
    checks.append(("every expected cell present (internal test20 x 3 cohorts, external test20 x 3 + whole)", cells_ok))

    defined = (metrics["n_septic"] > 0) & (metrics["n_patients"] > metrics["n_septic"])
    disc = metrics[defined & metrics["metric"].isin(["auroc", "auprc"])]["value"]
    checks.append(("discrimination finite and within [0, 1] where both classes exist",
                   bool(disc.notna().all() and disc.between(0, 1).all())))
    util = metrics[defined & (metrics["metric"] == "utility")]["value"]
    checks.append(("utility finite and at most 1 where septic patients exist", bool(util.notna().all() and (util <= 1).all())))
    cal = metrics[defined & metrics["model"].isin(PROBABILITY_MODELS)
                  & metrics["metric"].isin(["brier", "cal_intercept", "cal_slope"])]["value"]
    checks.append(("calibration finite for probability models", bool(cal.notna().all())))
    both = metrics[["ci_low", "ci_high"]].dropna()
    checks.append(("CI bounds ordered", bool((both["ci_low"] <= both["ci_high"] + 1e-12).all())))

    diff_path = tables_dir / "differences.csv"
    ok = diff_path.exists()
    if ok:
        d = pd.read_csv(diff_path)
        for contrast in ("imported_vs_local", "same_model_drop"):
            for m in MODEL_NAMES:
                for direction in ("A->B", "B->A"):
                    got = set(d.loc[(d.contrast == contrast) & (d.model == m) & (d.direction == direction), "cohort"])
                    ok &= got == set(COHORTS)
        ok &= set(d.loc[d.primary_metric, "metric"]) == {"auroc"}
    checks.append(("both RQ1 contrasts present for every model, direction and cohort; primary metric flagged", bool(ok)))

    h1_path = tables_dir / "h1_verdict.csv"
    h1_ok = h1_path.exists() and set(pd.read_csv(h1_path)["model"]) == set(H1_MODELS) \
        and len(pd.read_csv(h1_path)) == len(H1_MODELS) * 2 * len(COHORTS)
    checks.append(("H1 table built (lgbm primary, logreg secondary; 2 directions x 3 cohorts)", bool(h1_ok)))

    splits = pd.read_parquet(config.SPLITS_PARQUET)
    test_ids = set(splits.loc[splits["split"] == "test", "patient_id"])
    frozen = load_frozen(frozen_dir, check_hashes=False)
    disjoint, no_test = True, True
    for (m, h), rec in frozen.items():
        pred_ids = set(pd.read_parquet(config.PREDICTIONS_DIR / "dev" / f"test_{m}_{h}.parquet",
                                       columns=["patient_id"])["patient_id"])
        disjoint &= not (pred_ids & training_ids(splits, h, rec["train_ids_sha256"], dev=True))
        no_test &= not (pred_ids & test_ids)
    checks.append(("scored patients disjoint from each model's training patients", bool(disjoint)))
    checks.append(("no split == test patient loaded", bool(no_test)))

    ids = splits["patient_id"].astype(str).tolist()
    clean = all(not any(pid in p.read_text() for pid in ids)
                for d_ in (tables_dir, frozen_dir) for p in d_.glob("*") if p.is_file())
    checks.append(("no patient IDs in results/dev tables or frozen records", clean))
    return pd.DataFrame(checks, columns=["check", "passed"])


# --- Runner ---------------------------------------------------------------------------------
def run_final_eval(n_boot: int = 1000, dev: bool = False, force: bool = False,
                   reason: str | None = None, seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Score the frozen models once, save predictions, write every table, log the run."""
    dirs = output_dirs(dev)
    if force and (reason is None or not reason.strip()):
        raise ValueError("--force requires a non-empty --reason")
    log_path = dirs["frozen"] / RUN_LOG
    log = json.loads(log_path.read_text()) if log_path.exists() else {"runs": []}
    if log["runs"] and not dev and not force:
        raise RuntimeError("the final evaluation has already been run; a rerun needs --force "
                           "with a written --reason (decision 0015)")

    frozen = load_frozen(dirs["frozen"])
    # Log the run before any test patient is scored, so a run that crashes later still
    # counts and a rerun needs --force with a reason (decision 0015).
    log["runs"].append({"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "git_commit": git_commit(), "n_boot": n_boot, "dev": dev,
                        "reason": reason.strip() if force else None, "status": "started"})
    log_path.write_text(json.dumps(log, indent=2) + "\n")

    preds = score_all(frozen, dev)
    dirs["predictions"].mkdir(parents=True, exist_ok=True)
    for (m, h), df in preds.items():
        df.to_parquet(dirs["predictions"] / f"test_{m}_{h}.parquet", index=False)

    tables = build_tables(preds, frozen, n_boot, seed)
    dirs["tables"].mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(dirs["tables"] / f"{name}.csv", index=False)

    log["runs"][-1]["status"] = "completed"
    log_path.write_text(json.dumps(log, indent=2) + "\n")

    if dev:
        checks = dev_checks(config.DEV_DIR)
        print("Dev checks:")
        for row in checks.itertuples(index=False):
            print(f"  [{'PASS' if row.passed else 'FAIL'}] {row.check}")
    else:
        print(f"Wrote {len(tables)} tables to {dirs['tables']} and predictions to {dirs['predictions']}.")
        if force:
            print(f"Forced rerun; reason logged in {log_path}: {reason.strip()}")
            print("Copy this reason into today's devlog (decision 0015).")
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Single test-set evaluation of the frozen Phase 3 models.")
    parser.add_argument("--dev", action="store_true", help="development run (training patients only)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--force", action="store_true", help="rerun the real evaluation (needs --reason)")
    parser.add_argument("--reason", type=str, default=None)
    args = parser.parse_args(argv)
    run_final_eval(n_boot=args.n_boot, dev=args.dev, force=args.force, reason=args.reason)


if __name__ == "__main__":
    main()
