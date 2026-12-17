"""Phase 4 exploration on the 80% splits (decisions 0019-0022). Post-Phase 3 analyses.

Everything here uses ``split == "train"`` patients only; test20 is never loaded
(``assert_no_test_patients`` on every design). Parts:

- **budgets:** label fixes (``threshold``, ``recal_int``, ``recal_int_slope``) at budgets
  250 / 1,000 / 4,000 / all, fold-anchored with nested shared draws; plus ``pooled_n``
  and ``local_n`` (LightGBM, AUROC only). Fallback draws enter as gain 0.
- **arms:** retrained arms and pooled training on the target 80% vs the Phase 3 imported
  and local models (paired bootstrap), cohorts all/S1/S2 for pooled and no_missing,
  no_missing at 5 imputation seeds, and the gap differences used by H2 (ii).
- **calcium:** A→B with uncorrected Calcium (decision 0008), evaluation only.
- **detectability:** how well imputed values can be told apart (decision 0022).
- **h2:** the H2 verdict (needs ``p4_shap_top_features.csv`` from ``src.explain``).
- **freeze:** label-fix records for test20 (n = all and n = 1,000 x 50 draws) and the
  pre-specified test20 plan.

Dev mode (decision 0020): Phase 3 dev models, the 20% subsample (folds 0-3); budgets
larger than the eligible pool are skipped; only timings and pass/fail are printed.

Run: ``python -m src.explore [--dev] [--parts budgets arms calcium detectability h2 freeze]``
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.arms import DonorImputer, arm_features, measurement_features, missingness_detectability
from src.bootstrap import _patient_draws, paired_difference
from src.evaluate import METRIC_KEYS, MetricEngine, _Ranking
from src.final_eval import _check_model_file, _score, _threshold, cohort_mask
from src.guards import assert_no_test_patients, check_phase3_untouched, phase4_dirs
from src.phase4_train import _refuse_after_phase4_eval
from src.label_fixes import (
    apply_fix,
    budget_ids,
    fit_fix,
    fit_local_n,
    fit_pooled_n,
    nested_draws,
    weighted_logloss,
)
from src.models import PROBABILITY_MODELS
from src.train import CV_FOLDS, DEV_CV_FOLDS, _log, dev_patients, file_sha256, ids_sha256, load_design, output_dirs

DIRECTIONS = (("A", "B"), ("B", "A"))
COHORTS = ("all", "S1", "S2")
PRIMARY = {"threshold": "utility", "recal_int": "brier", "recal_int_slope": "brier",
           "pooled_n": "auroc", "local_n": "auroc"}
GAIN_KEYS = (*METRIC_KEYS, "logloss")


def _d(src: str, tgt: str) -> str:
    return f"{src}->{tgt}"


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence([config.SEED, *parts]).generate_state(1)[0])


def _tag(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(stage="explore80", post_phase3=True)


# --- Loading --------------------------------------------------------------------------
def explore_splits(dev: bool) -> pd.DataFrame:
    """Training patients only (dev: the 20% subsample, folds 0-3)."""
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    sp = sp[sp["split"] == "train"].assign(patient_id=lambda d: d["patient_id"].astype(str))
    if dev:
        keep = set().union(*(dev_patients(h, pd.read_parquet(config.SPLITS_PARQUET)) for h in ("A", "B")))
        sp = sp[sp["patient_id"].isin(keep) & sp["fold"].isin(DEV_CV_FOLDS)]
    return sp


def eval_folds(dev: bool) -> tuple[int, ...]:
    return DEV_CV_FOLDS if dev else CV_FOLDS


def target_design(h: str, dev: bool, features: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    X, meta = load_design(h, "train", patients=dev_patients(h) if dev else None, features=features)
    if dev:
        keep = meta["fold"].isin(DEV_CV_FOLDS).to_numpy()
        X, meta = X[keep], meta[keep].reset_index(drop=True)
    assert_no_test_patients(meta)
    return X, meta


def phase3_record(model: str, h: str, dev: bool) -> dict:
    return json.loads((output_dirs(dev)["frozen"] / f"{model}_{h}.json").read_text())


def phase3_scores(model: str, src: str, X: np.ndarray, dev: bool) -> np.ndarray:
    """Frozen Phase 3 model of ``src`` scored on X (its model file is hash-checked)."""
    rec = phase3_record(model, src, dev)
    d = output_dirs(dev)["models"]
    _check_model_file(model, src, rec, d)
    return _score(model, src, X, d, rec["features"])


def _aligned(meta: pd.DataFrame, pred: pd.DataFrame, label: str) -> np.ndarray:
    if not (np.array_equal(pred["patient_id"].astype(str).to_numpy(), meta["patient_id"].astype(str).to_numpy())
            and np.array_equal(pred["hour"].to_numpy(), meta["hour"].to_numpy())):
        raise RuntimeError(f"{label}: saved predictions are not aligned with the design rows")
    return pred["score"].to_numpy(np.float32)


def local_oof(model: str, tgt: str, meta: pd.DataFrame, dev: bool) -> np.ndarray:
    """Phase 3 local model's OOF scores on the target 80% (an honest local reference)."""
    pred = pd.read_parquet(output_dirs(dev)["predictions"] / f"oof_{model}_{tgt}.parquet")
    return _aligned(meta, pred, f"oof_{model}_{tgt}")


def p4_threshold(rec: dict, h: str) -> float:
    """Threshold of a Phase 4 record for hospital ``h`` (inf when it never alerts)."""
    return math.inf if rec["never_alert"][h] else float(rec["thresholds"][h])


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(_Ranking(np.asarray(y, dtype=np.float64), s).auc_ap(np.ones(len(s)))[0])


def phase4_record(name: str, dev: bool) -> dict:
    return json.loads((phase4_dirs(dev)["frozen"] / f"{name}.json").read_text())


def phase4_oof(name: str, meta: pd.DataFrame, dev: bool) -> np.ndarray:
    pred = pd.read_parquet(phase4_dirs(dev)["predictions"] / f"oof_{name}.parquet")
    return _aligned(meta, pred, f"oof_{name}")


def arm_scores(arm: str, src: str, tgt: str, dev: bool,
               seeds: tuple[int, ...] = (config.SEED,)) -> tuple[dict[int, np.ndarray], pd.DataFrame, float]:
    """A Phase 4 arm model of ``src`` scored on the target 80%: ({imputation seed: scores},
    meta, τ). Model and imputer files are hash-checked; seeds matter for no_missing only."""
    name = f"lgbm_{arm}_{src}"
    rec = phase4_record(name, dev)
    d = phase4_dirs(dev)["models"]
    path = d / f"{name}.txt"
    if file_sha256(path) != rec["model_sha256"]:
        raise RuntimeError(f"{path.name} does not match its frozen record")
    X, meta = target_design(tgt, dev, rec["features"])
    booster = lgb.Booster(model_file=str(path))
    if arm != "no_missing":
        return {config.SEED: booster.predict(X).astype(np.float32)}, meta, p4_threshold(rec, src)
    imp_path = d / f"imputer_{name}.npz"
    if file_sha256(imp_path) != rec["imputer_sha256"]:
        raise RuntimeError(f"{imp_path.name} does not match its frozen record")
    imp = DonorImputer.from_file(imp_path)
    out = {s: booster.predict(imp.with_seed(s).transform(X, meta)).astype(np.float32) for s in seeds}
    return out, meta, p4_threshold(rec, src)


# --- Metrics --------------------------------------------------------------------------
def metrics(meta: pd.DataFrame, s: np.ndarray, tau: float, prob: bool = True) -> dict[str, float]:
    out = MetricEngine(meta, s, tau, prob)()
    out["logloss"] = weighted_logloss(meta, s) if prob else np.nan
    return out


def _sub(meta: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    return meta[mask].reset_index(drop=True)


# --- Budget curves ----------------------------------------------------------------------
def budget_cases(splits: pd.DataFrame, tgt: str, folds: tuple[int, ...], n_draws: int,
                 budgets: tuple) -> Iterator[tuple[int, int, object, np.ndarray]]:
    """(eval fold k, draw d, budget n, drawn patient IDs); budgets above the eligible
    pool are skipped (dev only). Drawn IDs never include fold k.

    At n = "all" every permutation of fold k holds the same patients, so only d = 0 is
    used: one repeat per fold (decision 0019, amended 2026-12-17)."""
    for k in folds:
        for d, perm in enumerate(nested_draws(splits, tgt, k, n_draws)):
            for n in budgets:
                if n == "all" and d > 0:
                    continue
                if n != "all" and n > len(perm):
                    continue
                yield k, d, n, budget_ids(perm, n)


def budget_curves(model: str, src: str, tgt: str, dev: bool,
                  pooled_all: dict | None = None) -> pd.DataFrame:
    """One row per (fold, draw, budget, arm) with gains vs the imported model on fold k.

    ``pooled_all`` (LightGBM only) receives the fold-anchored 'all' pooled scores
    {fold: scores on fold k rows} for :func:`arm_results`."""
    rec_s = phase3_record(model, src, dev)
    tau_s = _threshold(rec_s)
    prob = model in PROBABILITY_MODELS
    X, meta = target_design(tgt, dev, rec_s["features"])
    s_imp = phase3_scores(model, src, X, dev)
    splits = explore_splits(dev)
    pid = meta["patient_id"].astype(str)
    folds = eval_folds(dev)
    ev_mask = {k: (meta["fold"] == k).to_numpy() for k in folds}
    ev_meta = {k: _sub(meta, ev_mask[k]) for k in folds}
    base = {k: metrics(ev_meta[k], s_imp[ev_mask[k]], tau_s, prob) for k in folds}
    rows = []

    def record(k, d, n, arm, ids, m, fix, extra=None):
        row = {"model": model, "direction": _d(src, tgt), "fold": k, "draw": d, "budget": str(n), "arm": arm,
               "n_patients_draw": len(ids), "n_septic_draw": int(fix.get("n_septic", -1)),
               "fallback": bool(fix.get("fallback", False)), "slope_fallback": bool(fix.get("slope_fallback", False)),
               "a": fix.get("a"), "b": fix.get("b"), "tau": fix.get("tau")}
        row |= {f"gain_{key}": (m[key] - base[k][key]) if m is not None else 0.0
                for key in (GAIN_KEYS if arm in config.LABEL_FIX_ARMS else ("auroc",))}
        rows.append(row | (extra or {}))

    for k, d, n, ids in budget_cases(splits, tgt, folds, config.DRAWS_PER_FOLD_CHEAP, config.BUDGETS):
        drawn = pid.isin(set(ids)).to_numpy()
        assert not (drawn & ev_mask[k]).any(), "a drawn patient is in the evaluation fold"
        mn = _sub(meta, drawn)
        for arm in config.LABEL_FIX_ARMS:
            fix = fit_fix(arm, mn, s_imp[drawn], tau_s)
            if fix["fallback"]:
                record(k, d, n, arm, ids, None, fix)                 # imported unchanged: gain 0
                continue
            s2, tau = apply_fix(fix, s_imp[ev_mask[k]])
            record(k, d, n, arm, ids, metrics(ev_meta[k], s2, tau, prob), fix)

    if model != "lgbm":
        return _tag(pd.DataFrame(rows))
    pooled_path = phase4_dirs(dev)["frozen"] / "lgbm_pooled_AB.json"
    rec_pool = json.loads(pooled_path.read_text()) if pooled_path.exists() else None
    rec_t = phase3_record("lgbm", tgt, dev)
    y = meta[config.LABEL_COL].to_numpy()
    X_src = y_src = None
    if rec_pool is not None:
        X_src, meta_src = target_design(src, dev, rec_pool["features"])
        y_src = meta_src[config.LABEL_COL].to_numpy()
        if rec_pool["features"] != rec_s["features"]:
            raise RuntimeError("pooled and imported feature lists differ")
    all_cache: dict[int, np.ndarray] = {}
    for k, d, n, ids in budget_cases(splits, tgt, folds, config.DRAWS_PER_FOLD_FIT, config.BUDGETS):
        drawn = pid.isin(set(ids)).to_numpy()
        mn = _sub(meta, drawn)
        n_sep = int(mn.groupby("patient_id")["septic_patient"].first().sum())
        if rec_pool is not None:
            if n == "all" and k in all_cache:
                s_pool = all_cache[k]
            else:
                mdl = fit_pooled_n(X_src, y_src, X[drawn], y[drawn], rec_pool["params"], rec_pool["n_iter"])
                s_pool = mdl.predict_proba(X[ev_mask[k]])[:, 1].astype(np.float32)
                if n == "all":
                    all_cache[k] = s_pool
            m = {"auroc": auroc(y[ev_mask[k]], s_pool)}
            record(k, d, n, "pooled_n", ids, m, {"n_septic": n_sep})
        local = fit_local_n(X[drawn], mn, rec_t["params"], seed=_seed(k, d, 0 if n == "all" else int(n)))
        if local is None:
            record(k, d, n, "local_n", ids, None, {"n_septic": n_sep, "fallback": True})
        else:
            s_loc = local.predict_proba(X[ev_mask[k]])[:, 1].astype(np.float32)
            m = {"auroc": auroc(y[ev_mask[k]], s_loc)}
            record(k, d, n, "local_n", ids, m, {"n_septic": n_sep}, {"n_trees": int(local.n_estimators)})
    if pooled_all is not None:
        pooled_all.update(all_cache)
    return _tag(pd.DataFrame(rows))


def summarise_curves(draws: pd.DataFrame) -> pd.DataFrame:
    """Spread across repeats (never called a CI). Label fixes below "all" (50 repeats):
    mean, median, 2.5/97.5 percentiles. pooled_n / local_n (10 repeats) and every arm at
    "all" (5 repeats, one per fold): mean, median, min, max and every point. local_n
    twice: fallback included and fitted draws only (with n_fitted). ``n_nan`` counts
    repeats whose gain is undefined (e.g. a non-converged calibration fit); they are
    left out of that row's summary and counted, never dropped silently."""
    out = []
    gain_cols = [c for c in draws.columns if c.startswith("gain_")]
    for (model, direction, arm, budget), g in draws.groupby(["model", "direction", "arm", "budget"], sort=False):
        variants = [("fallback_included", g)]
        if arm == "local_n":
            variants.append(("fitted_only", g[~g["fallback"]]))
        recorded = gain_cols if arm in config.LABEL_FIX_ARMS else ["gain_auroc"]   # fitted arms: AUROC only
        for variant, gg in variants:
            for col in recorded:
                v_all = gg[col].to_numpy(float)
                v = v_all[np.isfinite(v_all)]
                row = {"model": model, "direction": direction, "arm": arm, "budget": budget, "variant": variant,
                       "metric": col[5:], "primary": PRIMARY.get(arm) == col[5:], "n_repeats": len(gg),
                       "n_nan": int(len(v_all) - len(v)),
                       "n_fitted": int((~g["fallback"]).sum()), "n_fallback": int(g["fallback"].sum()),
                       "n_slope_fallback": int(g["slope_fallback"].sum()),
                       "mean": v.mean() if v.size else np.nan, "median": np.median(v) if v.size else np.nan}
                if arm in config.LABEL_FIX_ARMS and budget != "all":
                    row |= {"spread_p2_5": np.percentile(v, 2.5) if v.size else np.nan,
                            "spread_p97_5": np.percentile(v, 97.5) if v.size else np.nan}
                else:
                    row |= {"spread_min": v.min() if v.size else np.nan, "spread_max": v.max() if v.size else np.nan,
                            "points": json.dumps([round(float(x), 6) for x in v])}
                out.append(row)
    return _tag(pd.DataFrame(out))


# --- Arms ---------------------------------------------------------------------------------
def paired_gap_difference(meta: pd.DataFrame, s_imp_arm: np.ndarray, s_loc_arm: np.ndarray,
                          s_imp_def: np.ndarray, s_loc_def: np.ndarray, n_boot: int, seed: int) -> dict:
    """AUROC gap difference (default gap − arm gap; gap = local − imported) and the arm's
    imported AUROC − the default imported AUROC, on the same patients and the same
    bootstrap draws. Returns point, CI and n_valid for both."""
    y = meta[config.LABEL_COL].to_numpy(np.float64)
    codes, uniq = pd.factorize(meta["patient_id"].astype(str), sort=False)
    ranks = [_Ranking(y, s) for s in (s_imp_arm, s_loc_arm, s_imp_def, s_loc_def)]

    def both(w_row):
        ia, la, idf, ldf = (r.auc_ap(w_row[r.order])[0] for r in ranks)
        return (ldf - idf) - (la - ia), ia - idf

    point = both(np.ones(len(y)))
    reps = np.array([both(w[codes]) for w in _patient_draws(len(uniq), n_boot, seed)])
    out = {}
    for j, name in enumerate(("gap_diff", "imported_auroc_diff")):
        r = reps[:, j][~np.isnan(reps[:, j])]
        out |= {name: point[j], f"{name}_ci_low": float(np.percentile(r, 2.5)) if r.size else np.nan,
                f"{name}_ci_high": float(np.percentile(r, 97.5)) if r.size else np.nan, f"{name}_n_valid": int(r.size)}
    return out


def _paired_rows(meta, s1, t1, s2, t2, n_boot, seed, **labels) -> list[dict]:
    d = paired_difference(meta, s1, t1, True, meta, s2, t2, True, n_boot, seed)
    return [labels | r for r in d.to_dict("records")]


def arm_results(src: str, tgt: str, dev: bool, pooled_all: dict | None) -> tuple[pd.DataFrame, dict]:
    """Arms on the target 80% vs the Phase 3 imported (gain) and local models.
    Returns (rows, H2 gap stats for no_missing)."""
    rec_s, rec_t = phase3_record("lgbm", src, dev), phase3_record("lgbm", tgt, dev)
    tau_s, tau_t = _threshold(rec_s), _threshold(rec_t)
    X, meta = target_design(tgt, dev, rec_s["features"])
    s_imp = phase3_scores("lgbm", src, X, dev)
    s_loc = local_oof("lgbm", tgt, meta, dev)
    nb, direction = config.EXPLORE_N_BOOT, _d(src, tgt)
    rows: list[dict] = []
    h2: dict = {}
    for arm in config.ARMS:
        if not (phase4_dirs(dev)["frozen"] / f"lgbm_{arm}_{src}.json").exists():
            continue
        seeds = config.IMPUTATION_SEEDS if arm == "no_missing" else (config.SEED,)
        rec_arm = phase4_record(f"lgbm_{arm}_{src}", dev)
        rows.append({"direction": direction, "arm": arm, "cohort": "all", "comparison": "internal_oof_auroc",
                     "metric": "auroc", "diff": rec_arm["internal_oof_auroc"][src]})
        by_seed, meta_arm, tau_arm = arm_scores(arm, src, tgt, dev, seeds)
        if not (np.array_equal(meta_arm["patient_id"].to_numpy(), meta["patient_id"].to_numpy())
                and np.array_equal(meta_arm["hour"].to_numpy(), meta["hour"].to_numpy())):
            raise RuntimeError("arm and default designs are not aligned")
        for seed, s_arm in by_seed.items():
            primary_seed = seed == config.SEED
            cohorts = COHORTS if arm == "no_missing" and primary_seed else ("all",)
            for cohort in cohorts:
                keep = cohort_mask(meta, cohort)
                mc = _sub(meta, keep)
                lab = dict(direction=direction, arm=arm, cohort=cohort, imputation_seed=seed,
                           primary_seed=primary_seed)
                rows += _paired_rows(mc, s_arm[keep], tau_arm, s_imp[keep], tau_s, nb, config.SEED,
                                     comparison="arm_vs_imported", **lab)
                if cohort == "all" and primary_seed:
                    rows += _paired_rows(mc, s_arm[keep], tau_arm, s_loc[keep], tau_t, nb, config.SEED,
                                         comparison="arm_vs_local", **lab)
            if primary_seed:
                s_arm_loc = phase4_oof(f"lgbm_{arm}_{tgt}", meta, dev)
                n_boot = config.H2_N_BOOT if arm == "no_missing" else nb
                g = paired_gap_difference(meta, s_arm, s_arm_loc, s_imp, s_loc, n_boot, config.SEED)
                rows.append({"direction": direction, "arm": arm, "cohort": "all", "comparison": "gap_difference",
                             "metric": "auroc", "diff": g["gap_diff"], "ci_low": g["gap_diff_ci_low"],
                             "ci_high": g["gap_diff_ci_high"], "n_valid": g["gap_diff_n_valid"]})
                if arm == "no_missing":
                    h2 = g
    if pooled_all:
        rec_pool = phase4_record("lgbm_pooled_AB", dev)
        s_pool = np.full(len(meta), np.nan, dtype=np.float32)
        for k, s in pooled_all.items():
            s_pool[(meta["fold"] == k).to_numpy()] = s
        if np.isnan(s_pool).any():
            raise RuntimeError("pooled fold-anchored scores do not cover the target 80%")
        tau_p = p4_threshold(rec_pool, tgt)
        rows.append({"direction": direction, "arm": "pooled", "cohort": "all", "comparison": "internal_oof_auroc",
                     "metric": "auroc", "diff": rec_pool["internal_oof_auroc"][src]})
        for cohort in COHORTS:
            keep = cohort_mask(meta, cohort)
            mc = _sub(meta, keep)
            lab = dict(direction=direction, arm="pooled", cohort=cohort)
            rows += _paired_rows(mc, s_pool[keep], tau_p, s_imp[keep], tau_s, nb, config.SEED,
                                 comparison="arm_vs_imported", **lab)
            if cohort == "all":
                rows += _paired_rows(mc, s_pool[keep], tau_p, s_loc[keep], tau_t, nb, config.SEED,
                                     comparison="arm_vs_local", **lab)
    return _tag(pd.DataFrame(rows)), h2


# --- Calcium and detectability --------------------------------------------------------------
def calcium_sensitivity(dev: bool) -> pd.DataFrame:
    """A→B with uncorrected Calcium (B features rebuilt in memory) vs corrected, on B80."""
    from src.features import build_features

    rec = phase3_record("lgbm", "A", dev)
    X, meta = target_design("B", dev, rec["features"])
    s_cor = phase3_scores("lgbm", "A", X, dev)
    hourly = pd.read_parquet(config.HOURLY_PARQUET, filters=[("hospital", "==", "B")])
    hourly = hourly[hourly["patient_id"].astype(str).isin(set(meta["patient_id"].astype(str)))]
    unc = build_features(hourly, skip=("Calcium",))
    unc = unc.assign(patient_id=unc["patient_id"].astype(str))
    unc = meta[["patient_id", "hour"]].assign(patient_id=meta["patient_id"].astype(str)).merge(
        unc, on=["patient_id", "hour"], how="left", validate="one_to_one")
    X_unc = unc[rec["features"]].to_numpy(np.float32)
    other_cols = [i for i, c in enumerate(rec["features"]) if not c.startswith("Calcium__")]
    if not np.array_equal(X_unc[:, other_cols], X[:, other_cols], equal_nan=True):
        raise RuntimeError("rebuilt B features differ from features.parquet outside the Calcium columns")
    s_unc = phase3_scores("lgbm", "A", X_unc, dev)
    tau = _threshold(rec)
    rows = _paired_rows(meta, s_unc, tau, s_cor, tau, config.EXPLORE_N_BOOT, config.SEED,
                        direction="A->B", comparison="uncorrected_vs_corrected_calcium")
    return _tag(pd.DataFrame(rows))


def detectability(dev: bool) -> pd.DataFrame:
    from src.phase4_train import arm_design

    parts = []
    folds = eval_folds(dev)
    for h in ("A", "B"):
        X, meta, feats, _ = arm_design("no_missing", h, dev)
        ev = (meta["fold"] == folds[-1]).to_numpy()
        imp = DonorImputer(seed=config.SEED).fit(X[~ev], _sub(meta, ~ev), feats)
        tab = missingness_detectability(imp.transform(X, meta), X, feats, ~ev, ev)
        parts.append(tab.assign(source=h))
    return _tag(pd.concat(parts, ignore_index=True))


# --- H2 ------------------------------------------------------------------------------------
def h2_verdict(shap_top: pd.DataFrame, gaps: dict[str, dict], default_feats: list[str] | None = None) -> pd.DataFrame:
    """H2 per direction (decision 0021). ``shap_top``: columns source, feature,
    mean_abs_shap (OOF, own 80%); ``gaps``: direction -> :func:`paired_gap_difference`
    output for no_missing."""
    default = arm_features("default") if default_feats is None else default_feats
    meas = set(measurement_features(default))
    feature_share = len(meas) / len(default)
    rows = []
    for src, tgt in DIRECTIONS:
        d = _d(src, tgt)
        t = shap_top[shap_top["source"] == src].sort_values("mean_abs_shap", ascending=False)
        top = t.head(config.H2_TOP_K)["feature"].tolist()
        n_meas = sum(f in meas for f in top)
        share = t.loc[t["feature"].isin(meas), "mean_abs_shap"].sum() / t["mean_abs_shap"].sum()
        g = gaps.get(d, {})
        v_i = n_meas >= config.H2_MIN_MEASUREMENT
        v_ii = bool(g) and g["gap_diff_ci_low"] > 0 and g["imported_auroc_diff"] >= 0
        rows.append({"direction": d, "source_model": src, "measurement_top10": n_meas,
                     "shap_share": share, "feature_share": feature_share, "n_default_features": len(default),
                     **{k: g.get(k, np.nan) for k in ("gap_diff", "gap_diff_ci_low", "gap_diff_ci_high",
                                                      "imported_auroc_diff", "imported_auroc_diff_ci_low",
                                                      "imported_auroc_diff_ci_high")},
                     "verdict_i": v_i, "verdict_ii": v_ii, "verdict_combined": v_i and v_ii})
    return _tag(pd.DataFrame(rows))


# --- Freeze ---------------------------------------------------------------------------------
def freeze_label_fixes(model: str, src: str, tgt: str, dev: bool) -> dict:
    """Label fixes for test20, fitted on the full target 80%: n = all (one fit) and
    n = 1,000 from 50 nested permutations (seed 2027, draw d). No IDs, only hashes."""
    rec_s = phase3_record(model, src, dev)
    tau_s = _threshold(rec_s)
    X, meta = target_design(tgt, dev, rec_s["features"])
    s_imp = phase3_scores(model, src, X, dev)
    pid = meta["patient_id"].astype(str)
    perms = nested_draws(explore_splits(dev), tgt, None, config.N_DRAWS_TEST20)
    fixes = []
    for n in config.TEST20_BUDGETS:
        draws = [(None, perms[0])] if n == "all" else list(enumerate(perms))
        for d, perm in draws:
            if n != "all" and n > len(perm):
                continue
            ids = budget_ids(perm, n)
            drawn = pid.isin(set(ids)).to_numpy()
            for arm in config.LABEL_FIX_ARMS:
                f = fit_fix(arm, _sub(meta, drawn), s_imp[drawn], tau_s)
                fixes.append(f | {"budget": str(n), "draw": d, "n_patients": len(ids), "ids_sha256": ids_sha256(ids)})
    out = {"model": model, "direction": _d(src, tgt), "dev": dev, "post_phase3": True, "tau_s": tau_s,
           "imported_model_sha256": rec_s.get("model_sha256"), "seed": config.SEED,
           "draw_rule": "permutation of target split=='train' with default_rng(2027 + d); budget = prefix",
           "n_draws_test20": config.N_DRAWS_TEST20, "fixes": fixes,
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = phase4_dirs(dev)["frozen"] / f"label_fixes_{model}_{src}2{tgt}.json"
    path.write_text(json.dumps(out, indent=2, default=float) + "\n")
    return out


def test20_plan() -> dict:
    """The pre-specified test20 comparisons (decision 0020)."""
    comps = []
    for src, tgt in DIRECTIONS:
        d = _d(src, tgt)
        def c(cid, tier, model, arm, budget, metric):
            comps.append({"comparison_id": f"{d}:{cid}", "tier": tier, "model": model, "direction": d,
                          "arm": arm, "budget": budget, "metric": metric, "reference": "imported"})
        c("H-1", "headline", "lgbm", "pooled", "all", "auroc")
        c("H-2", "headline", "lgbm", "threshold", "1000", "utility")
        c("S-1", "secondary", "lgbm", "no_missing", "none", "auroc")
        c("S-2", "secondary", "lgbm", "vitals_only", "none", "auroc")
        c("S-3", "secondary", "lgbm", "threshold", "all", "utility")
        for i, (arm, budget) in enumerate([("recal_int", "all"), ("recal_int", "1000"),
                                           ("recal_int_slope", "all"), ("recal_int_slope", "1000")]):
            c(f"S-{4 + i}", "secondary", "lgbm", arm, budget, "brier")
            c(f"S-{4 + i}L", "secondary", "lgbm", arm, budget, "logloss")
        for arm, budget, metric in [("threshold", "1000", "utility"), ("threshold", "all", "utility"),
                                    ("recal_int", "1000", "brier"), ("recal_int_slope", "1000", "brier"),
                                    ("pooled", "all", "auroc")]:
            c(f"LR-{arm}-{budget}", "secondary", "logreg", arm, budget, metric)
    return {"post_phase3": True, "cohort": "all", "n_boot": 1000, "multiplicity": "none (unadjusted 95% CIs)",
            "also_secondary": ["all other metrics per arm", "pooled vs local", "internal test20 AUROC of "
                               "no_missing, vitals_only, pooled", "recalibrated intercept and slope",
                               "no_missing 5-seed range"],
            "h3": "decision 0021: verdict_i (recal_int_slope n=1000), verdict_ii (pooled), combined",
            "comparisons": comps}


def freeze_test20_plan(dev: bool) -> Path:
    path = phase4_dirs(dev)["frozen"] / "test20_plan.json"
    path.write_text(json.dumps(test20_plan(), indent=2) + "\n")
    return path


# --- Main -------------------------------------------------------------------------------------
PARTS = ("budgets", "arms", "calcium", "detectability", "h2", "freeze")


def run(dev: bool = False, parts: tuple[str, ...] = PARTS) -> dict[str, pd.DataFrame]:
    t0 = time.perf_counter()
    check_phase3_untouched()
    dirs = phase4_dirs(dev)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}
    pooled_all: dict[str, dict] = {_d(s, t): {} for s, t in DIRECTIONS}
    gaps: dict[str, dict] = {}
    if "budgets" in parts:
        draws = []
        for model in ("lgbm", "logreg"):
            for src, tgt in DIRECTIONS:
                draws.append(budget_curves(model, src, tgt, dev, pooled_all[_d(src, tgt)] if model == "lgbm" else None))
                _log(f"budgets {model} {_d(src, tgt)} done", t0)
        tables["p4_explore_budget_draws"] = pd.concat(draws, ignore_index=True)
        tables["p4_explore_budget_curves"] = summarise_curves(tables["p4_explore_budget_draws"])
    if "arms" in parts:
        res = []
        for src, tgt in DIRECTIONS:
            r, g = arm_results(src, tgt, dev, pooled_all[_d(src, tgt)] or None)
            res.append(r)
            gaps[_d(src, tgt)] = g
            _log(f"arms {_d(src, tgt)} done", t0)
        tables["p4_explore_arms"] = pd.concat(res, ignore_index=True)
        (dirs["frozen"] / "h2_gaps.json").write_text(json.dumps(gaps, indent=2, default=float) + "\n")
    if "calcium" in parts and config.HOURLY_PARQUET.exists():
        tables["p4_explore_calcium"] = calcium_sensitivity(dev)
        _log("calcium done", t0)
    if "detectability" in parts:
        tables["p4_missingness_detectability"] = detectability(dev)
        _log("detectability done", t0)
    if "h2" in parts:
        shap_path = dirs["tables"] / "p4_shap_top_features.csv"
        gaps_path = dirs["frozen"] / "h2_gaps.json"
        if shap_path.exists() and gaps_path.exists():
            tables["h2_verdict"] = h2_verdict(pd.read_csv(shap_path), json.loads(gaps_path.read_text()))
        else:
            print("h2: skipped (run src.explain and the arms part first)", flush=True)
    for name, df in tables.items():
        df.to_csv(dirs["tables"] / f"{name}.csv", index=False)
    if "freeze" in parts:
        if not dev:
            _refuse_after_phase4_eval(dirs["frozen"])      # never refreeze what test20 evaluated
        for model in ("lgbm", "logreg"):
            for src, tgt in DIRECTIONS:
                freeze_label_fixes(model, src, tgt, dev)
        freeze_test20_plan(dev)
        _log("label fixes and test20 plan frozen", t0)
    check_phase3_untouched()
    _log(f"wrote {len(tables)} tables to {dirs['tables']}", t0)
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 4 exploration on the 80% splits (post-Phase 3).")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    args = parser.parse_args(argv)
    run(args.dev, tuple(args.parts))


if __name__ == "__main__":
    main()
