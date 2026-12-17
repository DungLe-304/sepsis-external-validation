"""Phase 4 single test20 evaluation (decisions 0020, 0021). Post-Phase 3.

The only Phase 4 module that loads ``split == "test"`` patients. It scores the
pre-specified comparisons in ``test20_plan.json`` once, following the run-log pattern of
``src/final_eval.py``: the run is logged as ``started`` before any test patient is
scored, and a rerun needs ``--force`` with a written ``--reason``.

Before scoring it checks:
- the Phase 3 manifest (``src.guards``) and every model / imputer hash;
- every fitting set (Phase 3 imported and local, Phase 4 arms, pooled, and the rebuilt
  label-fix draws) for overlap with test20;
- that the Phase 3 imported models rescored here equal the saved Phase 3 test20 scores.

Comparisons (gain = arm − Phase 3 imported model, same target test20 patients, paired
patient bootstrap, B = 1,000, cohort ``all``, no multiplicity correction):
- n = all and the retrained arms: :func:`src.bootstrap.paired_difference` (+ log-loss).
- n = 1,000: :func:`draw_averaged_difference`, the mean over 50 draws; a fallback draw is
  the imported model (gain 0). The CI excludes draw-to-draw variation (decision 0020).

Dev mode: the fold-4 stand-in of the 20% subsample replaces test20; no test patient is
read. Run: ``python -m src.phase4_eval [--dev] [--n-boot 1000] [--force --reason "..."]``
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit

from src import config
from src.arms import DonorImputer
from src.bootstrap import CI_LEVEL, _patient_draws, bootstrap_metrics, paired_difference
from src.evaluate import _logit, _newton, MetricEngine
from src.explore import DIRECTIONS, explore_splits, p4_threshold
from src.final_eval import _check_model_file, _score, _threshold, load_frozen, training_ids
from src.guards import check_phase3_untouched, heldout_test_ids, phase4_dirs
from src.label_fixes import apply_fix, budget_ids, nested_draws
from src.models import predict_scores
from src.train import (DEV_CV_FOLDS, DEV_STANDIN_FOLD, dev_patients, file_sha256, git_commit, ids_sha256,
                       load_design, output_dirs)
from src.utility import normalized_utility

DRAW_METRICS = ("utility", "brier", "logloss", "cal_intercept", "cal_slope", "patient_sensitivity",
                "false_alarm_patient_pct", "alerts_per_100_pd")
LEVEL_METRICS = ("cal_intercept", "cal_slope")


def _d(src: str, tgt: str) -> str:
    return f"{src}->{tgt}"


def _ci(reps: np.ndarray) -> tuple[float, float, int]:
    v = reps[np.isfinite(reps)]
    if not v.size:
        return math.nan, math.nan, 0
    lo, hi = np.percentile(v, [(100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2])
    return float(lo), float(hi), int(v.size)


# --- Per-patient pieces -------------------------------------------------------------------
def _codes(meta: pd.DataFrame) -> tuple[np.ndarray, int]:
    codes, ids = pd.factorize(meta["patient_id"].astype(str), sort=False)
    return codes, len(ids)


def _patient_logloss(meta: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    """Per-patient sum of row log-losses (clipped as in ``weighted_logloss``)."""
    codes, n = _codes(meta)
    y = meta[config.LABEL_COL].to_numpy(np.float64)
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1 - 1e-15)
    return np.bincount(codes, -(y * np.log(q) + (1 - y) * np.log1p(-q)), n)


def paired_logloss_difference(meta: pd.DataFrame, s1: np.ndarray, s2: np.ndarray, n_boot: int,
                              seed: int) -> dict:
    """Log-loss(1) − log-loss(2) with the same patient draws as ``paired_difference``."""
    codes, n = _codes(meta)
    rows = np.bincount(codes, minlength=n).astype(np.float64)
    diff = _patient_logloss(meta, s1) - _patient_logloss(meta, s2)
    reps = np.array([np.dot(w, diff) / np.dot(w, rows) for w in _patient_draws(n, n_boot, seed)])
    lo, hi, nv = _ci(reps)
    return {"metric": "logloss", "diff": float(diff.sum() / rows.sum()), "ci_low": lo, "ci_high": hi, "n_valid": nv}


def _citl_with_offsets(y: np.ndarray, off: np.ndarray, w: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Calibration-in-the-large intercepts, one per row of ``off`` (draws x rows):
    α_d solving Σ w (y − expit(α_d + off_d)) = 0, by vectorised 1-D Newton (concave).
    NaN for a draw that does not converge (e.g. a degenerate Hessian)."""
    keep = w > 0
    y, off, w = y[keep], off[:, keep], w[keep]
    pos = float(np.dot(w, y))
    if pos <= 0 or pos >= w.sum():
        return np.full(len(off), np.nan)
    alpha = np.where(np.isfinite(start), start, 0.0).astype(np.float64)
    done = np.zeros(len(off), dtype=bool)
    failed = np.zeros(len(off), dtype=bool)
    for _ in range(100):
        mu = expit(alpha[:, None] + off)
        g = (w * (y - mu)).sum(axis=1)
        h = (w * mu * (1 - mu)).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = g / h
        failed |= ~np.isfinite(step) & ~done
        step = np.where(done | failed, 0.0, np.clip(np.nan_to_num(step), -5, 5))
        alpha = alpha + step
        done |= (np.abs(step) < 1e-10) & ~failed
        if (done | failed).all():
            break
    return np.where(done, alpha, np.nan)


def _slopes_with_offsets(y: np.ndarray, O: np.ndarray, w: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Calibration slopes, one per row of ``O`` (draws x rows): s_d from the weighted
    logistic fit logit P(y) = c_d + s_d · O_d, by batched 2-D Newton from ``start``
    (draws x 2, columns c, s). NaN for a draw that does not converge or whose Hessian
    is singular (as ``evaluate._newton``)."""
    keep = w > 0
    y, O, w = y[keep], O[:, keep], w[keep]
    pos = float(np.dot(w, y))
    if pos <= 0 or pos >= w.sum():
        return np.full(len(O), np.nan)
    beta = np.where(np.isfinite(start), start, 0.0).astype(np.float64)
    done = np.zeros(len(O), dtype=bool)
    failed = np.zeros(len(O), dtype=bool)
    for _ in range(100):
        mu = expit(beta[:, :1] + beta[:, 1:] * O)
        r = w * (y - mu)
        v = w * mu * (1 - mu)
        g0, g1 = r.sum(1), (r * O).sum(1)
        h00, h01, h11 = v.sum(1), (v * O).sum(1), (v * O * O).sum(1)
        det = h00 * h11 - h01 ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.column_stack([(h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det])
        failed |= ~np.isfinite(step).all(1) & ~done
        step = np.where((done | failed)[:, None], 0.0, np.nan_to_num(step))
        big = np.abs(step).max(1, keepdims=True)
        step = np.where(big > 5, step * 5 / np.maximum(big, 5), step)      # damp far-off steps
        beta = beta + step
        done |= (np.abs(step).max(1) < 1e-10) & ~failed
        if (done | failed).all():
            break
    return np.where(done, beta[:, 1], np.nan)


class DrawAverage:
    """Draw-averaged metrics of the label fixes applied to the imported scores, under
    patient bootstrap weights. Every metric in :data:`DRAW_METRICS` is a mean over draws.

    Linear metrics (utility, Brier, log-loss, sensitivity, false alarms, alert episodes)
    use per-patient sums averaged over draws (exact: the denominators do not depend on the
    draw). Calibration: a draw that leaves the scores unchanged (threshold, fallback) has
    the imported intercept and slope. A recalibrated draw's intercept and slope are fitted
    on its actual logit p' (clipped as in ``MetricEngine``) by batched Newton over draws,
    started from the identity logit p' = a_d + b_d · logit p, so they equal what
    ``MetricEngine`` gives for that draw's scores."""

    def __init__(self, meta: pd.DataFrame, s_imp: np.ndarray, fixes: list[dict]):
        if not fixes:
            raise ValueError("no label-fix draws to average")
        self.meta, self.fixes = meta, fixes
        self.codes, n = _codes(meta)
        self.y = meta[config.LABEL_COL].to_numpy(np.float64)
        self.o = _logit(np.asarray(s_imp, dtype=np.float64))
        self.rows = np.bincount(self.codes, minlength=n).astype(np.float64)
        sq, ll, obs, det, fa, ep = (np.zeros(n) for _ in range(6))
        o_fix, a_fix, b_fix = [], [], []
        for fix in fixes:
            s, tau = apply_fix(fix, s_imp)
            e = MetricEngine(meta, s, tau, True)
            sq += e.sq_err
            ll += _patient_logloss(meta, s)
            obs += e.utilities["observed"].to_numpy()
            det += e.detected & e.septic
            fa += e.any_alert & ~e.septic
            ep += e.episodes
            if not fix["fallback"] and fix["arm"] != "threshold":
                o_d = e.o
                o_fix.append(o_d)
                a_fix.append(fix["a"])
                b_fix.append(fix["b"])
        k = len(fixes)
        self.sq, self.ll, self.det, self.fa, self.ep = sq / k, ll / k, det / k, fa / k, ep / k
        self.util = e.utilities.assign(observed=obs / k)
        self.septic = e.septic
        self.n_draws, self.n_unchanged = k, k - len(o_fix)
        self.o_fix = np.array(o_fix) if o_fix else np.zeros((0, len(self.o)))
        self.a_fix, self.b_fix = np.array(a_fix), np.array(b_fix)

    def _imported_fits(self, w_row: np.ndarray) -> tuple[float, float, float]:
        """Imported CITL intercept α, and slope-model intercept c and slope β (as in
        ``evaluate._calibration_fits``)."""
        y, o = self.y, self.o
        pos = float(np.dot(w_row, y))
        if pos <= 0 or pos >= w_row.sum():
            return math.nan, math.nan, math.nan
        ones = np.ones((len(y), 1))
        citl = _newton(ones, o, y, w_row, np.zeros(1))
        sl = _newton(np.column_stack([ones[:, 0], o]), np.zeros_like(o), y, w_row,
                     np.array([math.log(pos / (w_row.sum() - pos)), 0.0]))
        return (math.nan if citl is None else float(citl[0]),
                *((math.nan, math.nan) if sl is None else (float(sl[0]), float(sl[1]))))

    def per_draw_calibration(self, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(intercepts, slopes), one per draw (unchanged draws first), under patient
        weights ``w``; NaN where a fit did not converge."""
        w = np.ones(len(self.rows)) if w is None else np.asarray(w, dtype=np.float64)
        w_row = w[self.codes]
        alpha, c, beta = self._imported_fits(w_row)
        icpts = [alpha] * self.n_unchanged
        slopes = [beta] * self.n_unchanged
        if len(self.o_fix):
            icpts += list(_citl_with_offsets(self.y, self.o_fix, w_row, alpha - self.a_fix))
            start = np.column_stack([c - beta * self.a_fix / self.b_fix, beta / self.b_fix])
            slopes += list(_slopes_with_offsets(self.y, self.o_fix, w_row, start))
        return np.array(icpts, dtype=float), np.array(slopes, dtype=float)

    def __call__(self, w: np.ndarray | None = None) -> dict[str, float]:
        """Draw-averaged metrics. Intercept and slope are plain means over all draws: one
        non-converged draw makes them NaN (never a mean of the remaining draws)."""
        n = len(self.rows)
        w = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
        tot = float(np.dot(w, self.rows))
        icpts, slopes = self.per_draw_calibration(w)
        septic_w, non_w = float(np.dot(w, self.septic)), float(np.dot(w, ~self.septic))
        return {
            "utility": normalized_utility(self.util, w),
            "brier": float(np.dot(w, self.sq)) / tot,
            "logloss": float(np.dot(w, self.ll)) / tot,
            "cal_intercept": float(np.mean(icpts)),
            "cal_slope": float(np.mean(slopes)),
            "patient_sensitivity": float(np.dot(w, self.det)) / septic_w if septic_w else math.nan,
            "false_alarm_patient_pct": 100.0 * float(np.dot(w, self.fa)) / non_w if non_w else math.nan,
            "alerts_per_100_pd": 100.0 * float(np.dot(w, self.ep)) / (tot / 24.0),
        }


def draw_averaged_difference(meta: pd.DataFrame, s_imp: np.ndarray, tau_s: float, fixes: list[dict],
                             n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(differences, levels). Differences: draw-averaged metric − imported metric for
    :data:`DRAW_METRICS`, with the patient-bootstrap CI (same draws as
    ``paired_difference``). Levels: the draw-averaged recalibrated and the imported
    intercept and slope, with CIs (for ``h3_verdict``).

    Non-converged calibration fits are never dropped silently (decision 0021, 2026-12-17):
    - point estimate: a mean over all draws, so NaN if any draw fails on the test sample;
      ``n_nonconverged`` counts those draws;
    - CI: a bootstrap replicate in which any draw fails is NaN and excluded from the
      percentiles; ``n_boot_excluded`` = n_boot − n_valid counts them;
    - ``spread_p2_5`` / ``spread_p97_5``: descriptive 2.5–97.5 percentile range of the
      per-draw recalibrated intercept and slope on the original test sample (not a CI),
      over the converged draws, with ``n_nonconverged`` next to it."""
    arm = DrawAverage(meta, s_imp, fixes)
    imp = MetricEngine(meta, s_imp, tau_s, True)
    imp_ll = _patient_logloss(meta, s_imp)

    def both(w):
        ww = np.ones(imp.n_pat) if w is None else w
        b = imp(w)
        b["logloss"] = float(np.dot(ww, imp_ll)) / float(np.dot(ww, imp.rows))
        return arm(w), b

    pa, pb = both(None)
    reps = [both(w) for w in _patient_draws(imp.n_pat, n_boot, seed)]
    diffs, levels = [], []
    for m in DRAW_METRICS:
        lo, hi, nv = _ci(np.array([a[m] - b[m] for a, b in reps]))
        diffs.append({"metric": m, "diff": pa[m] - pb[m], "ci_low": lo, "ci_high": hi, "n_valid": nv})
    per_draw = dict(zip(LEVEL_METRICS, arm.per_draw_calibration(None)))
    for m in LEVEL_METRICS:
        v = per_draw[m]
        ok = v[np.isfinite(v)]
        spread = np.percentile(ok, [2.5, 97.5]) if ok.size else (math.nan, math.nan)
        for who, point, j in (("fixed", pa[m], 0), ("imported", pb[m], 1)):
            lo, hi, nv = _ci(np.array([r[j][m] for r in reps]))
            row = {"metric": m, "model": who, "value": point, "ci_low": lo, "ci_high": hi, "n_valid": nv,
                   "n_boot_excluded": n_boot - nv}
            if who == "fixed":
                row |= {"n_draws": len(v), "n_nonconverged": int(len(v) - ok.size),
                        "spread_p2_5": float(spread[0]), "spread_p97_5": float(spread[1])}
            else:
                row |= {"n_nonconverged": int(not math.isfinite(point))}
            levels.append(row)
    return pd.DataFrame(diffs), pd.DataFrame(levels)


# --- Frames and guards --------------------------------------------------------------------
class Frames:
    """test20 (dev: fold-4 stand-in of the 20% subsample) per (hospital, feature list)."""

    def __init__(self, dev: bool):
        self.dev, self._cache = dev, {}

    def get(self, h: str, feats: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
        key = (h, tuple(feats))
        if key not in self._cache:
            if self.dev:
                X, meta = load_design(h, "train", patients=dev_patients(h), features=feats)
                keep = (meta["fold"] == DEV_STANDIN_FOLD).to_numpy()
                X, meta = X[keep], meta[keep].reset_index(drop=True)
                if set(meta["patient_id"]) & heldout_test_ids():
                    raise RuntimeError("dev run reached a test20 patient")
            else:
                X, meta = load_design(h, "test", features=feats)
            self._cache[key] = (X, meta)
        return self._cache[key]

    def ids(self, h: str, feats: list[str]) -> set[str]:
        return set(self.get(h, feats)[1]["patient_id"].astype(str))


def _no_overlap(fit_ids: set[str], test_ids: set[str], label: str) -> None:
    bad = fit_ids & test_ids
    if bad:
        raise RuntimeError(f"{label}: {len(bad)} fitting patients are in test20")


def phase4_training_ids(splits: pd.DataFrame, rec: dict, dev: bool) -> set[str]:
    """Training IDs of a Phase 4 arm or pooled record, verified against its hash."""
    hosps = ("A", "B") if rec["hospital"] == "AB" else (rec["hospital"],)
    ids: set[str] = set()
    for h in hosps:
        sp = splits[splits["hospital"].astype(str) == h]
        if dev:
            sp = sp[sp["patient_id"].isin(dev_patients(h, splits)) & sp["fold"].isin(DEV_CV_FOLDS)]
        else:
            sp = sp[sp["split"] == "train"]
        ids |= set(sp["patient_id"].astype(str))
    if ids_sha256(ids) != rec["train_ids_sha256"]:
        raise RuntimeError(f"training IDs of {rec['model']}_{rec['arm']}_{rec['hospital']} do not match its hash")
    return ids


def label_fix_draw_ids(rec: dict, tgt: str, dev: bool) -> set[str]:
    """Rebuild every label-fix draw, check each against its stored hash, return the union."""
    perms = nested_draws(explore_splits(dev), tgt, None, rec["n_draws_test20"])
    union: set[str] = set()
    for f in rec["fixes"]:
        n = f["budget"] if f["budget"] == "all" else int(f["budget"])
        ids = budget_ids(perms[0 if f["draw"] is None else f["draw"]], n)
        if ids_sha256(ids) != f["ids_sha256"]:
            raise RuntimeError(f"label-fix draw {f['arm']} n={f['budget']} d={f['draw']} does not match its hash")
        union |= set(map(str, ids))
    return union


# --- Scoring -----------------------------------------------------------------------------------
def score_p4(rec: dict, X: np.ndarray, meta: pd.DataFrame, models_dir: Path,
             seeds: tuple[int, ...] = (config.SEED,)) -> dict[int, np.ndarray]:
    """Scores of a Phase 4 record ({imputation seed: scores}); hashes checked."""
    tag = f"{rec['model']}_{rec['arm']}_{rec['hospital']}"
    path = models_dir / f"{tag}{'.txt' if rec['model'] == 'lgbm' else '.joblib'}"
    if file_sha256(path) != rec["model_sha256"]:
        raise RuntimeError(f"{path.name} does not match its frozen record")
    if rec["model"] == "logreg":
        return {config.SEED: predict_scores(joblib.load(path), X)}
    booster = lgb.Booster(model_file=str(path))
    if rec["arm"] != "no_missing":
        return {config.SEED: booster.predict(X).astype(np.float32)}
    imp_path = models_dir / f"imputer_{tag}.npz"
    if file_sha256(imp_path) != rec["imputer_sha256"]:
        raise RuntimeError(f"{imp_path.name} does not match its frozen record")
    imp = DonorImputer.from_file(imp_path)
    return {s: booster.predict(imp.with_seed(s).transform(X, meta)).astype(np.float32) for s in seeds}


def check_rescored(pred_dir: Path, model: str, src: str, tgt: str, meta: pd.DataFrame, s: np.ndarray,
                   required: bool) -> bool:
    """The Phase 3 imported model rescored here must equal its saved test20 scores."""
    path = pred_dir / f"test_{model}_{src}.parquet"
    if not path.exists():
        if required:
            raise RuntimeError(f"{path.name} is missing; the Phase 3 test20 scores are needed for the rescore check")
        return False
    saved = pd.read_parquet(path)
    saved = saved[(saved["test_set"] == "test20") & (saved["hospital"].astype(str) == tgt)]
    saved = saved.assign(patient_id=saved["patient_id"].astype(str)).sort_values(["patient_id", "hour"])
    if not (np.array_equal(saved["patient_id"].to_numpy(), meta["patient_id"].astype(str).to_numpy())
            and np.array_equal(saved["hour"].to_numpy(), meta["hour"].to_numpy())
            and np.array_equal(saved["score"].to_numpy(np.float32), s)):
        raise RuntimeError(f"{model}_{src} rescored on {tgt} test20 differs from the saved Phase 3 scores")
    return True


# --- H3 ------------------------------------------------------------------------------------
def h3_verdict(comparisons: pd.DataFrame, metrics: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
    """H3 per direction (decision 0021, LightGBM), with the 2026-12-17 sign clarification:
    Brier "gain" is read as an improvement, i.e. a lower Brier.

    (i) ``recal_int_slope`` at n = 1,000: Brier difference CI entirely below 0, recalibrated
        intercept CI covers 0, slope CI covers 1.
    (ii) ``pooled``: AUROC-gain CI entirely above 0, Brier difference (arm − imported) ≤ 0.

    The pooled Brier difference is not a test20-plan comparison of its own; it comes from
    the same paired bootstrap as H-1, in ``metrics`` (comparison ``vs_imported``).
    """
    rows = []
    for src, tgt in DIRECTIONS:
        d = _d(src, tgt)
        c = comparisons[(comparisons["model"] == "lgbm") & (comparisons["direction"] == d)]
        rs = c[(c["arm"] == "recal_int_slope") & (c["budget"] == "1000") & (c["metric"] == "brier")]
        pa = c[(c["arm"] == "pooled") & (c["metric"] == "auroc")]
        pb = metrics[(metrics["model"] == "lgbm") & (metrics["direction"] == d) & (metrics["arm"] == "pooled")
                     & (metrics["comparison"] == "vs_imported") & (metrics["metric"] == "brier")
                     ].rename(columns={"diff": "gain"})
        lv = levels[(levels["model_type"] == "lgbm") & (levels["direction"] == d)
                    & (levels["arm"] == "recal_int_slope") & (levels["budget"] == "1000")]

        def level(metric, who):
            r = lv[(lv["metric"] == metric) & (lv["model"] == who)]
            return r.iloc[0] if len(r) else None

        ri, rsl = level("cal_intercept", "fixed"), level("cal_slope", "fixed")
        ii, isl = level("cal_intercept", "imported"), level("cal_slope", "imported")
        n_nc = {name: int(r["n_nonconverged"]) if r is not None and pd.notna(r.get("n_nonconverged")) else 0
                for name, r in (("intercept", ri), ("slope", rsl))}
        flagged = any(n_nc.values())
        v_ii = bool(len(pa) == 1 and len(pb) == 1 and pa["ci_low"].iloc[0] > 0 and pb["gain"].iloc[0] <= 0)
        if flagged:                    # never decide (i) from the remaining draws (0021, 2026-12-17)
            v_i, combined = pd.NA, (pd.NA if v_ii else False)
            flag = (f"flagged: {n_nc['intercept']} intercept / {n_nc['slope']} slope fit(s) of the "
                    f"{int(ri['n_draws'])} draws did not converge on the test sample; verdict (i) not computed")
        else:
            v_i = bool(len(rs) == 1 and ri is not None and rsl is not None
                       and rs["ci_high"].iloc[0] < 0 and ri["ci_low"] <= 0 <= ri["ci_high"]
                       and rsl["ci_low"] <= 1 <= rsl["ci_high"])
            combined, flag = v_i and v_ii, ""
        row = {"direction": d, "verdict_i": v_i, "verdict_ii": v_ii, "verdict_combined": combined,
               "verdict_i_flag": flag, "recal_n_nonconverged_intercept": n_nc["intercept"],
               "recal_n_nonconverged_slope": n_nc["slope"]}
        for name, frame in (("recal_brier", rs), ("pooled_auroc", pa), ("pooled_brier", pb)):
            for k in ("gain", "ci_low", "ci_high"):
                row[f"{name}_{k}"] = frame[k].iloc[0] if len(frame) else math.nan
        for name, r in (("recal_intercept", ri), ("recal_slope", rsl),
                        ("imported_intercept", ii), ("imported_slope", isl)):
            for k in ("value", "ci_low", "ci_high", "n_boot_excluded"):
                row[f"{name}_{k}"] = r[k] if r is not None and k in r else math.nan
        for name, r in (("recal_intercept", ri), ("recal_slope", rsl)):   # descriptive, not a CI
            for k in ("spread_p2_5", "spread_p97_5", "n_draws"):
                row[f"{name}_{k}"] = r[k] if r is not None else math.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    for col in ("verdict_i", "verdict_ii", "verdict_combined"):
        out[col] = out[col].astype("boolean")
    out["wording"] = "a CI covering 0 (intercept) or 1 (slope) is compatible with good calibration, not proof of it"
    return out.assign(stage="test20", post_phase3=True)


# --- Runner --------------------------------------------------------------------------------
def _diff_rows(meta, s_arm, tau_arm, s_imp, tau_s, n_boot, seed) -> pd.DataFrame:
    d = paired_difference(meta, s_arm, tau_arm, True, meta, s_imp, tau_s, True, n_boot, seed)
    return pd.concat([d, pd.DataFrame([paired_logloss_difference(meta, s_arm, s_imp, n_boot, seed)])],
                     ignore_index=True)


def run_phase4_eval(n_boot: int = 1000, dev: bool = False, force: bool = False, reason: str | None = None,
                    seed: int = config.SEED) -> dict[str, pd.DataFrame]:
    """Score the pre-specified test20 comparisons once; write tables; log the run."""
    dirs, p3 = phase4_dirs(dev), output_dirs(dev)
    if force and (reason is None or not reason.strip()):
        raise ValueError("--force requires a non-empty --reason")
    log_path = dirs["frozen"] / config.P4_EVAL_LOG
    log = json.loads(log_path.read_text()) if log_path.exists() else {"runs": []}
    if log["runs"] and not dev and not force:
        raise RuntimeError("the Phase 4 test20 evaluation has already been run; a rerun needs --force "
                           "with a written --reason (decision 0020)")
    check_phase3_untouched()

    # Frozen inputs and their hashes, before anything is scored.
    plan = json.loads((dirs["frozen"] / "test20_plan.json").read_text())
    p3_frozen = load_frozen(p3["frozen"])
    p4 = {name: json.loads((dirs["frozen"] / f"{name}.json").read_text())
          for name in [f"lgbm_{a}_{h}" for a in ("no_missing", "vitals_only") for h in ("A", "B")]
          + ["lgbm_pooled_AB", "logreg_pooled_AB"]}
    fixes = {(m, s, t): json.loads((dirs["frozen"] / f"label_fixes_{m}_{s}2{t}.json").read_text())
             for m in ("lgbm", "logreg") for s, t in DIRECTIONS}
    for (m, s, t), rec in fixes.items():
        if rec["imported_model_sha256"] != p3_frozen[(m, s)]["model_sha256"]:
            raise RuntimeError(f"label fixes {m} {s}->{t} were fitted for a different imported model")
    for (m, h), rec in p3_frozen.items():
        if m in ("lgbm", "logreg"):
            _check_model_file(m, h, rec, p3["models"])

    log["runs"].append({"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "git_commit": git_commit(), "n_boot": n_boot, "dev": dev,
                        "reason": reason.strip() if force else None, "status": "started"})
    dirs["frozen"].mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2) + "\n")

    # Overlap guard: every fitting set vs test20.
    splits = pd.read_parquet(config.SPLITS_PARQUET)
    frames = Frames(dev)
    default_feats = p3_frozen[("lgbm", "A")]["features"]
    test_ids = {h: frames.ids(h, default_feats) for h in ("A", "B")}
    for (m, h), rec in p3_frozen.items():
        ids = training_ids(splits, h, rec["train_ids_sha256"], dev)
        for t in ("A", "B"):
            _no_overlap(ids, test_ids[t], f"Phase 3 {m}_{h}")
    for name, rec in p4.items():
        ids = phase4_training_ids(splits, rec, dev)
        for t in ("A", "B"):
            _no_overlap(ids, test_ids[t], f"Phase 4 {name}")
    for (m, s, t), rec in fixes.items():
        _no_overlap(label_fix_draw_ids(rec, t, dev), test_ids[t], f"label fixes {m} {s}->{t}")

    comp_rows, metric_rows, level_rows, score_cols = [], [], [], {}
    plan_c = pd.DataFrame(plan["comparisons"])
    rescored = 0
    for src, tgt in DIRECTIONS:
        d = _d(src, tgt)
        for model in ("lgbm", "logreg"):
            rec_s, rec_t = p3_frozen[(model, src)], p3_frozen[(model, tgt)]
            X, meta = frames.get(tgt, rec_s["features"])
            s_imp = _score(model, src, X, p3["models"], rec_s["features"])
            s_loc = _score(model, tgt, X, p3["models"], rec_t["features"])
            rescored += check_rescored(p3["predictions"], model, src, tgt, meta, s_imp, required=not dev)
            tau_s, tau_t = _threshold(rec_s), _threshold(rec_t)
            score_cols[(tgt, f"imported_{model}")] = s_imp
            todo = plan_c[(plan_c["direction"] == d) & (plan_c["model"] == model)]
            results: dict[tuple[str, str], tuple[pd.DataFrame, dict]] = {}

            def add_metrics(arm, budget, table, extra=None):
                for r in table.to_dict("records"):
                    metric_rows.append({"model": model, "direction": d, "arm": arm, "budget": budget,
                                        "comparison": "vs_imported"} | r | (extra or {}))

            for arm, budget in sorted(set(zip(todo["arm"], todo["budget"]))):
                info: dict = {"n_draws": 1, "n_fallback": 0, "n_slope_fallback": 0}
                if arm in config.LABEL_FIX_ARMS:
                    fx = [f for f in fixes[(model, src, tgt)]["fixes"] if f["arm"] == arm and f["budget"] == budget]
                    info = {"n_draws": len(fx), "n_fallback": sum(f["fallback"] for f in fx),
                            "n_slope_fallback": sum(f["slope_fallback"] for f in fx)}
                    if budget == "all":
                        s2, tau2 = apply_fix(fx[0], s_imp)
                        table = _diff_rows(meta, s2, tau2, s_imp, tau_s, n_boot, seed)
                        lv = (bootstrap_metrics(meta, s2, tau2, True, n_boot, seed) if arm != "threshold"
                              else pd.DataFrame(columns=["metric"]))
                        for m in (LEVEL_METRICS if arm != "threshold" else ()):
                            r = lv[lv["metric"] == m].iloc[0]
                            level_rows.append({"model_type": model, "direction": d, "arm": arm, "budget": budget,
                                               "metric": m, "model": "fixed", "value": r["value"],
                                               "ci_low": r["ci_low"], "ci_high": r["ci_high"], "n_valid": r["n_valid"],
                                               "n_boot_excluded": n_boot - int(r["n_valid"]), "n_draws": 1,
                                               "n_nonconverged": int(not np.isfinite(r["value"]))})
                    else:
                        table, lv = draw_averaged_difference(meta, s_imp, tau_s, fx, n_boot, seed)
                        info["n_nonconverged_cal"] = int(lv.loc[lv["model"] == "fixed", "n_nonconverged"].max())
                        for r in lv.to_dict("records"):
                            level_rows.append({"model_type": model, "direction": d, "arm": arm,
                                               "budget": budget} | r)
                elif arm == config.POOLED:
                    rec = p4[f"{model}_pooled_AB"]
                    Xp, mp = frames.get(tgt, rec["features"])
                    s_pool = score_p4(rec, Xp, mp, dirs["models"])[config.SEED]
                    tau_p = p4_threshold(rec, tgt)
                    score_cols[(tgt, f"pooled_{model}")] = s_pool
                    table = _diff_rows(meta, s_pool, tau_p, s_imp, tau_s, n_boot, seed)
                    vs_loc = _diff_rows(meta, s_pool, tau_p, s_loc, tau_t, n_boot, seed)
                    for r in vs_loc.to_dict("records"):
                        metric_rows.append({"model": model, "direction": d, "arm": arm, "budget": budget,
                                            "comparison": "vs_local"} | r)
                else:                                              # no_missing / vitals_only (lgbm)
                    rec = p4[f"lgbm_{arm}_{src}"]
                    Xa, ma = frames.get(tgt, rec["features"])
                    seeds = config.IMPUTATION_SEEDS if arm == "no_missing" else (config.SEED,)
                    by_seed = score_p4(rec, Xa, ma, dirs["models"], seeds)
                    tau_a = p4_threshold(rec, src)
                    score_cols[(tgt, f"{arm}_{model}")] = by_seed[config.SEED]
                    table = _diff_rows(meta, by_seed[config.SEED], tau_a, s_imp, tau_s, n_boot, seed)
                    if len(by_seed) > 1:
                        pts = [MetricEngine(meta, s, tau_a, True)()["auroc"] for s in by_seed.values()]
                        ref = MetricEngine(meta, s_imp, tau_s, True)()["auroc"]
                        info |= {"seed_range_min": min(pts) - ref, "seed_range_max": max(pts) - ref,
                                 "n_seeds": len(pts)}
                results[(arm, budget)] = (table, info)
                add_metrics(arm, budget, table, info)

            for row in todo.to_dict("records"):
                table, info = results[(row["arm"], row["budget"])]
                r = table[table["metric"] == row["metric"]].iloc[0]
                comp_rows.append(row | {"gain": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                        "n_valid": r["n_valid"]} | info)

    # Internal test20 AUROC of the retrained arms on their own hospital.
    for name in ("lgbm_no_missing_A", "lgbm_no_missing_B", "lgbm_vitals_only_A", "lgbm_vitals_only_B",
                 "lgbm_pooled_AB"):
        rec = p4[name]
        for h in (("A", "B") if rec["hospital"] == "AB" else (rec["hospital"],)):
            Xh, mh = frames.get(h, rec["features"])
            s = score_p4(rec, Xh, mh, dirs["models"])[config.SEED]
            bm = bootstrap_metrics(mh, s, p4_threshold(rec, h), True, n_boot, seed)
            r = bm[bm["metric"] == "auroc"].iloc[0]
            metric_rows.append({"model": "lgbm", "direction": f"{h}->{h}", "arm": rec["arm"], "budget": "none",
                                "comparison": "internal_test20", "metric": "auroc", "diff": r["value"],
                                "ci_low": r["ci_low"], "ci_high": r["ci_high"], "n_valid": r["n_valid"]})

    tag = dict(stage="test20", post_phase3=True)
    comparisons = pd.DataFrame(comp_rows).assign(**tag)
    levels = pd.DataFrame(level_rows).assign(**tag)
    metrics = pd.DataFrame(metric_rows).assign(**tag)
    tables = {"p4_test20_comparisons": comparisons, "p4_test20_metrics": metrics,
              "p4_test20_levels": levels, "h3_verdict": h3_verdict(comparisons, metrics, levels)}
    missing = set(plan_c["comparison_id"]) - set(comparisons["comparison_id"])
    if missing or len(comparisons) != len(plan_c):
        raise RuntimeError(f"comparisons do not match test20_plan.json: missing {sorted(missing)}")
    dirs["tables"].mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(dirs["tables"] / f"{name}.csv", index=False)
    dirs["predictions"].mkdir(parents=True, exist_ok=True)
    for h in ("A", "B"):
        _, meta = frames.get(h, default_feats)
        cols = {k[1]: v for k, v in score_cols.items() if k[0] == h}
        meta[["patient_id", "hour", config.LABEL_COL]].assign(**cols).to_parquet(
            dirs["predictions"] / f"test20_scores_{h}.parquet", index=False)

    check_phase3_untouched()
    log["runs"][-1]["status"] = "completed"
    log_path.write_text(json.dumps(log, indent=2) + "\n")
    print(f"Phase 4 test20 evaluation{' (dev)' if dev else ''}: {len(comparisons)} comparisons, "
          f"rescore check on {rescored} imported model(s), tables in {dirs['tables']}", flush=True)
    if force:
        print(f"Forced rerun; reason logged in {log_path}: {reason.strip()}. Copy it into today's devlog.")
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 4 single test20 evaluation (post-Phase 3).")
    parser.add_argument("--dev", action="store_true", help="fold-4 stand-in; no test patient is read")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--force", action="store_true", help="rerun the real evaluation (needs --reason)")
    parser.add_argument("--reason", type=str, default=None)
    args = parser.parse_args(argv)
    run_phase4_eval(n_boot=args.n_boot, dev=args.dev, force=args.force, reason=args.reason)


if __name__ == "__main__":
    main()
