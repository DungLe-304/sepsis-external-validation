"""Phase 4: tune and freeze the retrained arms and the pooled models (decisions 0018-0022).

Post-Phase 3 analyses. Uses only ``split == "train"`` patients (the 80% splits); the same
grid, early stopping, log-loss selection and float32 OOF threshold as Phase 3
(decision 0015), with outputs in the Phase 4 locations (``src.guards.phase4_dirs``).

- Arms ``no_missing``, ``vitals_only``, ``no_unit``, ``iculos``: LightGBM per hospital.
  ``no_missing`` drops the variables whose complete-donor pool on the source training
  rows is below ``config.DONOR_POOL_MIN`` and fits the donor imputer on the fit rows of
  each CV fold (and on all training rows for the refit).
- ``pooled``: LightGBM and LR on A80 + B80, unweighted; fold k = A fold k ∪ B fold k;
  early-stopping split stratified by hospital and septic status; one threshold per
  hospital from the pooled OOF scores of that hospital's patients.

Dev mode (decision 0020): a 20% training subsample per hospital, folds 0-3 as CV;
only timings are printed. The Phase 3 manifest is checked at start and end.

Run: ``python -m src.phase4_train [--dev] [--arms ...] [--models ...] [--hospitals ...]``
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src import config
from src.arms import DonorImputer, arm_features, imputer_prep, vars_to_drop
from src.evaluate import compute_metrics, discrimination
from src.guards import assert_no_test_patients, check_phase3_untouched, phase4_dirs
from src.models import PROBABILITY_MODELS, fit_logreg, lgbm_configs, make_lgbm, make_logreg
from src.train import (
    CV_FOLDS,
    DEV_C_GRID,
    DEV_CV_FOLDS,
    DEV_LGBM_CONFIGS,
    _jsonable,
    _log,
    cv_oof,
    dev_patients,
    file_sha256,
    git_commit,
    grid_edge,
    ids_sha256,
    load_design,
    select_config,
)
from src.utility import best_threshold

HOSPITALS = ("A", "B")
POOLED_STRATA = ("hospital", "septic_patient")


def _refuse_after_phase4_eval(frozen_dir) -> None:
    log = frozen_dir / config.P4_EVAL_LOG
    if log.exists() and any(not r.get("dev") for r in json.loads(log.read_text()).get("runs", [])):
        raise RuntimeError("the Phase 4 test20 evaluation has already been run; refreezing Phase 4 "
                           "models now would change what was evaluated (decision 0020)")


def arm_design(arm: str, hospital: str, dev: bool) -> tuple[np.ndarray, pd.DataFrame, list[str], tuple[str, ...]]:
    """X, meta, feature list and dropped variables for an arm on its training patients.

    ``hospital`` is ``"A"``/``"B"``, or ``"AB"`` for pooled. Dev keeps folds 0-3 of the
    20% subsample (fold 4 is the stand-in test set)."""
    hosps = HOSPITALS if hospital == "AB" else (hospital,)
    base = "default" if arm == config.POOLED else arm
    feats, drop = arm_features(base), ()
    parts = []
    for h in hosps:
        X, meta = load_design(h, "train", patients=dev_patients(h) if dev else None, features=feats)
        parts.append((X, meta.assign(hospital=meta["hospital"].astype(str))))
    X = np.concatenate([p[0] for p in parts]) if len(parts) > 1 else parts[0][0]
    meta = pd.concat([p[1] for p in parts], ignore_index=True) if len(parts) > 1 else parts[0][1]
    if dev:
        keep = meta["fold"].isin(DEV_CV_FOLDS).to_numpy()
        X, meta = X[keep], meta[keep].reset_index(drop=True)
    assert_no_test_patients(meta)
    if arm == "no_missing":
        drop = vars_to_drop(X, feats)
        if drop:
            kept = arm_features("no_missing", drop_vars=drop)
            X = X[:, [feats.index(c) for c in kept]]
            feats = kept
    return X, meta, feats, drop


def _candidates(model_name: str, dev: bool) -> list[dict]:
    if model_name == "logreg":
        return [{"C": c} for c in (DEV_C_GRID if dev else config.LR_C_GRID)]
    return lgbm_configs()[:DEV_LGBM_CONFIGS] if dev else lgbm_configs()


def tune_and_freeze_arm(arm: str, hospital: str, model_name: str = "lgbm", dev: bool = False) -> dict:
    """Tune (CV), choose the threshold(s) on OOF scores, refit on all training patients,
    and write the frozen record, model file, imputer, OOF predictions and CV summary."""
    if (arm == config.POOLED) != (hospital == "AB"):
        raise ValueError("pooled runs on hospital 'AB'; other arms on 'A' or 'B'")
    if arm != config.POOLED and model_name != "lgbm":
        raise ValueError("retrained arms are LightGBM only (decision 0018)")
    t0 = time.perf_counter()
    dirs = phase4_dirs(dev)
    if not dev:
        _refuse_after_phase4_eval(dirs["frozen"])
    check_phase3_untouched()
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    X, meta, feats, drop = arm_design(arm, hospital, dev)
    y = meta[config.LABEL_COL].to_numpy()
    folds = DEV_CV_FOLDS if dev else CV_FOLDS
    prep = imputer_prep(config.SEED, feats) if arm == "no_missing" else None
    strata = POOLED_STRATA if arm == config.POOLED else ("septic_patient",)
    tag = f"{model_name}_{arm}_{hospital}"
    _log(f"{tag}{' (dev)' if dev else ''}: {meta['patient_id'].nunique():,} patients, {len(meta):,} rows, "
         f"{len(feats)} features", t0)

    candidates = _candidates(model_name, dev)
    results, tables = [], []
    for cid, cand in enumerate(candidates):
        oof_c, iters, fold_tab = cv_oof(model_name, cand, X, meta, folds, prep=prep, es_strata=strata)
        results.append((oof_c, iters))
        tables.append(fold_tab.assign(config_id=cid))
        _log(f"  config {cid + 1}/{len(candidates)} done", t0)
    fold_table = pd.concat(tables, ignore_index=True)
    best = select_config(fold_table)
    params = candidates[best]
    oof, iters = results[best]
    oof = oof.astype(np.float32)

    imputer_path = None
    X_fit = X
    if arm == "no_missing":
        imp = DonorImputer(seed=config.SEED).fit(X, meta, feats)
        imputer_path = dirs["models"] / f"imputer_{tag}.npz"
        imp.to_file(imputer_path)
        X_fit = imp.transform(X, meta)
    n_iter, at_edge = None, None
    if model_name == "logreg":
        at_edge = grid_edge(params["C"], DEV_C_GRID if dev else config.LR_C_GRID)
        model = fit_logreg(make_logreg(params["C"]), X_fit, y)
        model_path = dirs["models"] / f"{tag}.joblib"
        joblib.dump(model, model_path)
    else:
        n_iter = int(np.median(iters))
        model = make_lgbm(params | {"n_estimators": n_iter}).fit(X_fit, y)     # unweighted
        model_path = dirs["models"] / f"{tag}.txt"
        model.booster_.save_model(str(model_path))
    del X_fit
    _log("  refit on all training patients done", t0)

    # Thresholds (per hospital for pooled) and OOF metrics, as in Phase 3.
    hosp_of = meta["hospital"].astype(str).to_numpy()
    thresholds, oof_metrics, internal_auroc = {}, {}, {}
    for h in sorted(set(hosp_of)):
        m = hosp_of == h
        mh = meta[m].reset_index(drop=True)
        thresholds[h] = best_threshold(mh, oof[m])
        oof_metrics[h] = compute_metrics(mh, oof[m], thresholds[h], model_name in PROBABILITY_MODELS)
        oof_metrics[h]["logloss"] = log_loss(y[m], oof[m].astype(np.float64), labels=[0, 1])
        internal_auroc[h] = discrimination(y[m], oof[m])["auroc"]

    alert = oof >= pd.Series(hosp_of).map(thresholds).to_numpy(np.float64)
    meta.assign(score=oof, alert=alert).to_parquet(dirs["predictions"] / f"oof_{tag}.parquet", index=False)

    agg = fold_table.groupby("config_id").agg(
        mean_logloss=("logloss", "mean"), sd_logloss=("logloss", "std"),
        mean_auroc=("auroc", "mean"), mean_auprc=("auprc", "mean")).reset_index()
    agg["params"] = [json.dumps(_jsonable(c), sort_keys=True) for c in candidates]
    agg["chosen"] = agg["config_id"] == best
    cv_path = dirs["tables"] / "p4_cv_summary.csv"
    rows = agg.assign(model=model_name, arm=arm, hospital=hospital, stage="explore80", post_phase3=True)
    if cv_path.exists():
        old = pd.read_csv(cv_path)
        rows = pd.concat([old[~((old["model"] == model_name) & (old["arm"] == arm) & (old["hospital"] == hospital))],
                          rows], ignore_index=True)
    rows.to_csv(cv_path, index=False)

    single = hospital if hospital != "AB" else None
    frozen = _jsonable({
        "model": model_name, "arm": arm, "hospital": hospital, "dev": dev, "post_phase3": True,
        "params": params, "n_iter": n_iter, "at_grid_edge": at_edge,
        "threshold": thresholds[single] if single else None,
        "thresholds": thresholds,
        "never_alert": {h: math.isinf(t) for h, t in thresholds.items()},
        "features": feats, "drop_vars": list(drop),
        "oof_metrics": oof_metrics, "internal_oof_auroc": internal_auroc,
        "train_ids_sha256": ids_sha256(meta["patient_id"].unique()),
        "n_train_patients": int(meta["patient_id"].nunique()), "git_commit": git_commit(),
        "features_sha256": file_sha256(config.FEATURES_PARQUET),
        "splits_sha256": file_sha256(config.SPLITS_PARQUET),
        "model_sha256": file_sha256(model_path),
        "imputer_sha256": None if imputer_path is None else file_sha256(imputer_path),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    out = dirs["frozen"] / f"{tag}.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(frozen, indent=2) + "\n")
    tmp.replace(out)
    check_phase3_untouched()
    _log(f"  frozen{' (dev)' if dev else ''}: {tag}", t0)
    if not dev:
        print("  internal OOF AUROC: " + ", ".join(f"{h} {a:.4f}" for h, a in internal_auroc.items()), flush=True)
    return frozen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune and freeze the Phase 4 arms (post-Phase 3).")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--arms", nargs="+", default=[*config.ARMS, config.POOLED],
                        choices=[*config.ARMS, config.POOLED])
    parser.add_argument("--models", nargs="+", default=["lgbm", "logreg"], choices=["lgbm", "logreg"],
                        help="models for the pooled arm (other arms are LightGBM only)")
    parser.add_argument("--hospitals", nargs="+", default=list(HOSPITALS), choices=HOSPITALS)
    args = parser.parse_args(argv)
    for arm in args.arms:
        if arm == config.POOLED:
            for model_name in args.models:
                tune_and_freeze_arm(arm, "AB", model_name, dev=args.dev)
        else:
            for h in args.hospitals:
                tune_and_freeze_arm(arm, h, "lgbm", dev=args.dev)


if __name__ == "__main__":
    main()
