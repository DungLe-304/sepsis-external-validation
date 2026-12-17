"""Cross-validation, tuning, threshold selection and freezing (decisions 0014-0015).

Uses only the training hospital's ``split == "train"`` patients. For each model and
training hospital:

1. **CV.** Out-of-fold (OOF) predictions over the 5 folds. LightGBM early-stops on
   log-loss over an inner 10% patient split of the training folds; the held-out fold
   is never used for early stopping.
2. **Selection.** The configuration with the lowest mean per-fold log-loss is chosen.
3. **Threshold.** OOF scores are cast to float32, and the threshold is chosen by utility
   over every distinct score plus "never alert".
4. **Refit and freeze.** The model is refit on the full 80% (LightGBM with the median
   best iteration). It is frozen with a JSON record that holds no patient IDs, only a
   hash of the sorted training IDs.

Rule baselines (SIRS, partial qSOFA) are not fitted: their threshold is chosen on
the whole 80%.

**Dev mode** (decision 0015) uses a random 20% of training patients per hospital,
with fold 4 as the test stand-in and folds 0-3 as CV. Outputs go to separate
folders, and only timings are printed.

Run: ``python -m src.train [--dev] [--models ...] [--hospitals ...]``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src import config
from src.evaluate import compute_metrics, discrimination, reliability_table
from src.features import ID_COLUMNS, select_features
from src.models import (
    MODEL_NAMES,
    PROBABILITY_MODELS,
    RULES,
    fit_logreg,
    lgbm_configs,
    make_lgbm,
    make_logreg,
    predict_scores,
)
from src.utility import best_threshold

HOSPITALS = ("A", "B")
CV_FOLDS = (0, 1, 2, 3, 4)
DEV_CV_FOLDS = (0, 1, 2, 3)
DEV_STANDIN_FOLD = 4
DEV_FRACTION = 0.20
DEV_LGBM_CONFIGS = 2
DEV_C_GRID = (0.1,)
META_COLUMNS = [*ID_COLUMNS, "split", "fold"]
FROZEN_KEYS = (
    "model", "hospital", "dev", "params", "threshold", "never_alert", "n_iter", "at_grid_edge",
    "features", "oof_metrics", "train_ids_sha256", "n_train_patients", "git_commit",
    "features_sha256", "splits_sha256", "model_sha256", "created_utc",
)
FINAL_EVAL_LOG = "final_eval_run.json"   # run log of src/final_eval.py, in the frozen directory


# --- Data ----------------------------------------------------------------------
def feature_names(features_path: Path | None = None) -> list[str]:
    """Model feature columns of features.parquet (ICULOS excluded, decision 0006)."""
    import pyarrow.parquet as pq

    path = features_path or config.FEATURES_PARQUET
    return select_features(pq.read_schema(path).names)


def load_design(hospital: str, which: Literal["train", "test", "all"],
                patients: set[str] | None = None,
                features: list[str] | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Feature matrix (float32) and meta frame for one hospital.

    ``which`` selects patients by ``split``; ``patients`` restricts further. ``features``
    chooses the columns of X (default: :func:`feature_names`; Phase 4 arms pass their
    own list, which may include ``ICULOS``). Meta holds the identifier/label columns
    plus ``split`` and ``fold``, sorted by patient and hour.
    """
    if which not in ("train", "test", "all"):
        raise ValueError(f"which must be train, test or all, got {which!r}")
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    sp = sp[sp["hospital"].astype(str) == hospital]
    if which != "all":
        sp = sp[sp["split"] == which]
    if patients is not None:
        sp = sp[sp["patient_id"].isin(patients)]
    feats = feature_names() if features is None else list(features)
    df = pd.read_parquet(config.FEATURES_PARQUET, columns=ID_COLUMNS + [c for c in feats if c not in ID_COLUMNS],
                         filters=[("hospital", "==", hospital)])
    df["patient_id"] = df["patient_id"].astype(str)
    df = df[df["patient_id"].isin(set(sp["patient_id"]))]
    df = df.merge(sp[["patient_id", "split", "fold"]], on="patient_id", how="left", validate="many_to_one")
    df = df.sort_values(["patient_id", "hour"], kind="stable").reset_index(drop=True)
    X = df[feats].to_numpy(np.float32)
    return X, df[META_COLUMNS]


def dev_patients(hospital: str, splits: pd.DataFrame | None = None) -> set[str]:
    """Random 20% of the hospital's training patients (seed 2027) for the dev run."""
    sp = pd.read_parquet(config.SPLITS_PARQUET) if splits is None else splits
    ids = np.sort(sp.loc[(sp["hospital"].astype(str) == hospital) & (sp["split"] == "train"), "patient_id"].to_numpy())
    rng = np.random.default_rng(config.SEED)
    return set(rng.choice(ids, size=max(1, round(DEV_FRACTION * len(ids))), replace=False))


# --- CV --------------------------------------------------------------------------
def inner_es_patients(meta: pd.DataFrame, frac: float, seed: int,
                      strata: tuple[str, ...] = ("septic_patient",)) -> np.ndarray:
    """Row mask of an inner early-stopping split: ``frac`` of patients, stratified by
    the patient-level columns in ``strata`` (default ``septic_patient``; Phase 4 pooled
    training adds ``hospital``), at least one patient per stratum, chosen with ``seed``.
    Strata are visited in sorted order, so the default reproduces Phase 3 exactly."""
    pts = meta.groupby("patient_id", sort=True)[list(strata)].first()
    keys = pd.Series(list(zip(*(pts[c].astype(str) if c == "hospital" else pts[c] for c in strata))),
                     index=pts.index)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for key in sorted(set(keys)):
        ids = np.sort(np.asarray(keys.index[keys.map(lambda k: k == key).to_numpy()], dtype=str))
        k = max(1, round(frac * len(ids))) if len(ids) > 1 else 0
        chosen.extend(rng.choice(ids, size=k, replace=False))
    return meta["patient_id"].isin(set(chosen)).to_numpy()


def cv_masks(meta: pd.DataFrame, folds: tuple[int, ...] | list[int], early_stopping: bool,
             es_strata: tuple[str, ...] = ("septic_patient",)) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per held-out fold: (fit rows, early-stopping rows, held-out rows).

    Only rows whose fold is in ``folds`` take part. The early-stopping rows are an
    inner patient split of the non-held-out folds (empty if ``early_stopping`` is False).
    """
    fold = meta["fold"].to_numpy()
    in_cv = np.isin(fold, list(folds))
    for k in folds:
        val = fold == k
        train = in_cv & ~val
        es = np.zeros(len(meta), dtype=bool)
        if early_stopping:
            es[train] = inner_es_patients(meta[train], config.ES_INNER_FRAC, config.SEED + k, es_strata)
        yield train & ~es, es, val


def _fit_predict(model_name: str, params: dict, X_fit: np.ndarray, y_fit: np.ndarray,
                 X_es: np.ndarray, y_es: np.ndarray, X_val: np.ndarray):
    """Fit on the fit rows (LightGBM early-stops on the ES rows); return
    (held-out scores, best iteration or None, fitted model)."""
    if model_name == "logreg":
        model = fit_logreg(make_logreg(params["C"]), X_fit, y_fit)
        return predict_scores(model, X_val), None, model
    model = make_lgbm(params | {"n_estimators": config.MAX_TREES})
    model.fit(X_fit, y_fit, eval_X=(X_es,), eval_y=(y_es,), eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(config.ES_ROUNDS, verbose=False)])
    return predict_scores(model, X_val), int(model.best_iteration_), model


def cv_oof(model_name: str, params: dict, X: np.ndarray, meta: pd.DataFrame,
           folds: tuple[int, ...], prep=None, return_models: bool = False,
           es_strata: tuple[str, ...] = ("septic_patient",)):
    """OOF float32 scores (NaN outside ``folds``), best iterations (LightGBM), and a
    per-fold table with log-loss, AUROC and AUPRC.

    ``prep`` (Phase 4): ``prep(X_fit, meta_fit) -> transform``, called once per fold on
    the fit rows only; ``transform(X_part, meta_part)`` is then applied to the fit,
    early-stopping and held-out rows (e.g. the no_missing donor imputer, fitted on the
    fit rows only, constraint 5). ``return_models`` adds the list of fold models as a
    fourth return value (used for out-of-fold SHAP, decision 0023).
    """
    y = meta[config.LABEL_COL].to_numpy()
    oof = np.full(len(meta), np.nan, dtype=np.float32)
    iters, rows, models = [], [], []
    for k, (fit, es, val) in zip(folds, cv_masks(meta, folds, early_stopping=model_name == "lgbm",
                                                 es_strata=es_strata)):
        X_fit, X_es, X_val = X[fit], X[es], X[val]
        if prep is not None:
            transform = prep(X_fit, meta[fit])
            X_fit, X_es, X_val = (transform(X_fit, meta[fit]), transform(X_es, meta[es]),
                                  transform(X_val, meta[val]))
        scores, best, model = _fit_predict(model_name, params, X_fit, y[fit], X_es, y[es], X_val)
        oof[val] = scores
        if best is not None:
            iters.append(best)
        models.append(model)
        d = discrimination(y[val], scores)
        rows.append({"fold": k, "logloss": log_loss(y[val], scores.astype(np.float64), labels=[0, 1]),
                     "auroc": d["auroc"], "auprc": d["auprc"]})
    if return_models:
        return oof, iters, pd.DataFrame(rows), models
    return oof, iters, pd.DataFrame(rows)


def select_config(fold_table: pd.DataFrame) -> int:
    """Configuration with the lowest mean per-fold log-loss (ties: lowest id)."""
    means = fold_table.groupby("config_id")["logloss"].mean()
    return int(means[means == means.min()].index.min())


def grid_edge(value: float, grid: tuple[float, ...]) -> bool:
    """True if ``value`` is the smallest or largest of a grid with more than one value."""
    return len(grid) > 1 and value in (min(grid), max(grid))


# --- Freezing --------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(ids) -> str:
    """sha256 of the sorted, newline-joined patient IDs (decision 0015)."""
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def git_commit() -> str:
    """HEAD commit, with ``-dirty`` if tracked files have uncommitted changes."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=config.ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def output_dirs(dev: bool) -> dict[str, Path]:
    """Where frozen records, tables, model files and predictions go."""
    if dev:
        return {"frozen": config.DEV_DIR / "frozen", "tables": config.DEV_DIR / "tables",
                "models": config.MODELS_DIR / "dev", "predictions": config.PREDICTIONS_DIR / "dev"}
    return {"frozen": config.FROZEN_DIR, "tables": config.TABLES_DIR,
            "models": config.MODELS_DIR, "predictions": config.PREDICTIONS_DIR}


def _update_cv_summary(path: Path, rows: pd.DataFrame, model: str, hospital: str) -> None:
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["model"] == model) & (old["hospital"] == hospital))]
        rows = pd.concat([old, rows], ignore_index=True)
    rows.sort_values(["model", "hospital", "config_id"]).to_csv(path, index=False)


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _log(msg: str, t0: float) -> None:
    print(f"[{time.perf_counter() - t0:7.1f} s] {msg}", flush=True)


def _refuse_after_final_eval(frozen_dir: Path) -> None:
    """Once the real final evaluation is logged, the frozen set must not change: new
    records would no longer match the saved test predictions (decision 0015)."""
    log_path = frozen_dir / FINAL_EVAL_LOG
    if log_path.exists() and any(not r.get("dev", False) for r in json.loads(log_path.read_text())["runs"]):
        raise RuntimeError(f"the final evaluation is already logged in {log_path}; refreezing would "
                           "invalidate its predictions (decision 0015)")


def tune_and_freeze(model_name: str, hospital: str, dev: bool = False) -> dict:
    """Tune (CV), choose the threshold on OOF scores, refit on the training patients,
    and write the frozen record, model file, OOF predictions and tables."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"unknown model {model_name!r}")
    t0 = time.perf_counter()
    dirs = output_dirs(dev)
    if not dev:
        _refuse_after_final_eval(dirs["frozen"])
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    X, meta = load_design(hospital, "train", patients=dev_patients(hospital) if dev else None)
    folds = DEV_CV_FOLDS if dev else CV_FOLDS
    in_train = meta["fold"].isin(folds).to_numpy()          # dev: fold 4 is held back
    X, meta = X[in_train], meta[in_train].reset_index(drop=True)
    y = meta[config.LABEL_COL].to_numpy()
    feats = feature_names()
    _log(f"{model_name} {hospital}{' (dev)' if dev else ''}: {meta['patient_id'].nunique():,} patients, "
         f"{len(meta):,} rows", t0)

    params: dict = {}
    n_iter: int | None = None
    at_edge: bool | None = None
    cv_rows = pd.DataFrame()
    model = None

    if model_name in RULES:
        oof = X[:, feats.index(RULES[model_name])].astype(np.float32)
        params = {"score_column": RULES[model_name]}
    else:
        if model_name == "logreg":
            candidates = [{"C": c} for c in (DEV_C_GRID if dev else config.LR_C_GRID)]
        else:
            candidates = lgbm_configs()[:DEV_LGBM_CONFIGS] if dev else lgbm_configs()
        results, tables = [], []
        for cid, cand in enumerate(candidates):
            oof_c, iters, fold_tab = cv_oof(model_name, cand, X, meta, folds)
            results.append((oof_c, iters))
            tables.append(fold_tab.assign(config_id=cid))
            _log(f"  config {cid + 1}/{len(candidates)} done", t0)
        fold_table = pd.concat(tables, ignore_index=True)
        best = select_config(fold_table)
        params = candidates[best]
        oof, iters = results[best]
        if model_name == "logreg":
            grid = DEV_C_GRID if dev else config.LR_C_GRID
            at_edge = grid_edge(params["C"], grid)
            model = fit_logreg(make_logreg(params["C"]), X, y)
        else:
            n_iter = int(np.median(iters))
            model = make_lgbm(params | {"n_estimators": n_iter}).fit(X, y)
        agg = fold_table.groupby("config_id").agg(
            mean_logloss=("logloss", "mean"), sd_logloss=("logloss", "std"),
            mean_auroc=("auroc", "mean"), mean_auprc=("auprc", "mean")).reset_index()
        agg["params"] = [json.dumps(_jsonable(c), sort_keys=True) for c in candidates]
        agg["chosen"] = agg["config_id"] == best
        agg["at_grid_edge"] = agg["chosen"] & bool(at_edge)
        cv_rows = agg.assign(model=model_name, hospital=hospital)
        _log(f"  refit on all training patients done", t0)

    oof = oof.astype(np.float32)
    threshold = best_threshold(meta, oof)
    is_prob = model_name in PROBABILITY_MODELS
    oof_metrics = compute_metrics(meta, oof, threshold, is_prob)
    oof_metrics["logloss"] = log_loss(y, oof.astype(np.float64), labels=[0, 1]) if is_prob else math.nan

    pred = meta.assign(score=oof, alert=oof >= threshold)
    pred.to_parquet(dirs["predictions"] / f"oof_{model_name}_{hospital}.parquet", index=False)
    if is_prob:
        reliability_table(y, oof).to_csv(dirs["tables"] / f"oof_reliability_{model_name}_{hospital}.csv", index=False)
    if not cv_rows.empty:
        _update_cv_summary(dirs["tables"] / "cv_summary.csv", cv_rows, model_name, hospital)
    # The model file is written just before its frozen record, and the record stores the
    # file's sha256, so final_eval can detect a model file that no longer matches it.
    model_path = None
    if model_name == "lgbm":
        model_path = dirs["models"] / f"lgbm_{hospital}.txt"
        model.booster_.save_model(str(model_path))
    elif model_name == "logreg":
        model_path = dirs["models"] / f"logreg_{hospital}.joblib"
        joblib.dump(model, model_path)

    frozen = _jsonable({
        "model": model_name, "hospital": hospital, "dev": dev, "params": params,
        "threshold": threshold, "never_alert": math.isinf(threshold), "n_iter": n_iter,
        "at_grid_edge": at_edge, "features": feats, "oof_metrics": oof_metrics,
        "train_ids_sha256": ids_sha256(meta["patient_id"].unique()),
        "n_train_patients": int(meta["patient_id"].nunique()), "git_commit": git_commit(),
        "features_sha256": file_sha256(config.FEATURES_PARQUET),
        "splits_sha256": file_sha256(config.SPLITS_PARQUET),
        "model_sha256": None if model_path is None else file_sha256(model_path),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    out = dirs["frozen"] / f"{model_name}_{hospital}.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(frozen, indent=2) + "\n")
    tmp.replace(out)                                  # atomic: never a half-written record
    _log(f"  frozen{' (dev)' if dev else ''}: {model_name}_{hospital}", t0)
    if not dev:   # dev mode shows no metric values (decision 0015)
        m = oof_metrics
        print(f"  OOF: logloss {m['logloss']:.4f}  AUROC {m['auroc']:.4f}  AUPRC {m['auprc']:.4f}  "
              f"utility {m['utility']:.4f}  threshold {threshold}"
              + (f"  C at grid edge" if at_edge else ""), flush=True)
    return frozen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune, threshold and freeze Phase 3 models.")
    parser.add_argument("--dev", action="store_true", help="development run on a 20%% training subsample")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--hospitals", nargs="+", default=list(HOSPITALS), choices=HOSPITALS)
    args = parser.parse_args(argv)
    for hospital in args.hospitals:
        for model_name in args.models:
            tune_and_freeze(model_name, hospital, dev=args.dev)


if __name__ == "__main__":
    main()
