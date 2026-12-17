"""Tests for src/phase4_eval.py: draw-averaged differences, H3, guards, the test20 run
(decisions 0020, 0021). End-to-end on the synthetic project."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import config, explore, phase4_eval
from src.bootstrap import paired_difference
from src.evaluate import calibration
from src.guards import phase4_dirs, write_manifest
from src.label_fixes import apply_fix, fit_fix
from src.phase4_eval import (DRAW_METRICS, DrawAverage, _citl_with_offsets, _no_overlap,
                             draw_averaged_difference, h3_verdict, paired_logloss_difference)
from src.phase4_train import tune_and_freeze_arm
from src.train import load_design


# --- Draw averaging -----------------------------------------------------------------------
@pytest.fixture
def scored(synthetic_project):
    """Target meta (hospital B, training patients) and a miscalibrated probability score."""
    _, meta = load_design("B", "train", features=["HR__last"])
    rng = np.random.default_rng(3)
    y = meta[config.LABEL_COL].to_numpy()
    s = np.clip(0.15 + 0.35 * y + rng.normal(0, 0.15, len(y)), 0.01, 0.99).astype(np.float32)
    return meta, s


def _fix(meta, s, arm, tau=0.4, a=None, b=None):
    f = fit_fix(arm, meta, s, tau)
    if a is not None:
        f |= {"a": a, "b": b}
    return f


@pytest.mark.parametrize("arm", ["threshold", "recal_int", "recal_int_slope"])
def test_one_draw_equals_paired_difference(scored, arm):
    meta, s = scored
    fix = _fix(meta, s, arm)
    assert not fix["fallback"]
    diff, _ = draw_averaged_difference(meta, s, 0.4, [fix], n_boot=20, seed=5)
    s2, tau2 = apply_fix(fix, s)
    ref = paired_difference(meta, s2, tau2, True, meta, s, 0.4, True, 20, 5).set_index("metric")
    ref.loc["logloss"] = pd.Series(paired_logloss_difference(meta, s2, s, 20, 5)).drop("metric")
    got = diff.set_index("metric")
    for m in DRAW_METRICS:
        tol = 1e-5 if m.startswith("cal_") else 1e-10
        for k in ("diff", "ci_low", "ci_high"):
            assert got.loc[m, k] == pytest.approx(ref.loc[m, k], abs=tol), (m, k)


def test_fallback_draw_enters_as_zero_gain(scored):
    meta, s = scored
    good = _fix(meta, s, "recal_int")
    fallback = {**good, "fallback": True, "a": 0.0, "b": 1.0, "tau": 0.4}
    one, _ = draw_averaged_difference(meta, s, 0.4, [good], n_boot=10, seed=1)
    two, _ = draw_averaged_difference(meta, s, 0.4, [good, fallback], n_boot=10, seed=1)
    for m in ("brier", "logloss", "utility", "patient_sensitivity"):
        assert two.set_index("metric").loc[m, "diff"] == pytest.approx(
            one.set_index("metric").loc[m, "diff"] / 2, abs=1e-12)


def test_slope_identity_and_intercept(scored):
    meta, s = scored
    rng = np.random.default_rng(0)
    w = rng.integers(0, 3, meta["patient_id"].nunique()).astype(float)
    fixes = [_fix(meta, s, "recal_int_slope", a=a, b=b) for a, b in ((-0.3, 0.6), (0.2, 1.4), (0.1, 1.0))]
    da = DrawAverage(meta, s, fixes)(w)
    codes = pd.factorize(meta["patient_id"].astype(str), sort=False)[0]
    y = meta[config.LABEL_COL].to_numpy()
    direct = [calibration(y, apply_fix(f, s)[0], w[codes]) for f in fixes]
    assert da["cal_slope"] == pytest.approx(np.mean([c["cal_slope"] for c in direct]), abs=1e-6)
    assert da["cal_intercept"] == pytest.approx(np.mean([c["cal_intercept"] for c in direct]), abs=1e-6)


def test_calibration_exact_near_clip_bounds(scored):
    """Draws with p' near 1 (float32 rounding) or beyond the clip bounds: intercept and
    slope equal a direct fit on the recalibrated scores."""
    meta, s = scored
    s_hi = s.copy()
    s_hi[:5] = np.float32(0.9999)
    ok = _fix(meta, s_hi, "recal_int_slope", a=0.5, b=1.1)
    clipped = _fix(meta, s_hi, "recal_int_slope", a=0.0, b=3.0)     # 0.9999 -> beyond 1 - 1e-6
    da = DrawAverage(meta, s_hi, [ok, clipped])
    w = np.ones(meta["patient_id"].nunique())
    codes = pd.factorize(meta["patient_id"].astype(str), sort=False)[0]
    y = meta[config.LABEL_COL].to_numpy()
    for key in ("cal_slope", "cal_intercept"):
        direct = np.mean([calibration(y, apply_fix(f, s_hi)[0], w[codes])[key] for f in (ok, clipped)])
        assert da(w)[key] == pytest.approx(direct, abs=1e-8)


def test_citl_with_offsets_solves_score_equation():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.3).astype(float)
    off = rng.normal(0, 1, (3, 500))
    w = rng.integers(0, 3, 500).astype(float)
    alpha = _citl_with_offsets(y, off, w, np.zeros(3))
    from scipy.special import expit
    for d in range(3):
        assert abs(np.dot(w, y - expit(alpha[d] + off[d]))) < 1e-8


# --- H3 ----------------------------------------------------------------------------------
def _h3_inputs(rs_ci_high=-0.001, icpt=(-0.1, 0.1), slope=(0.9, 1.1), auc_lo=0.01, pooled_brier=-0.001, nc=0):
    comps, levels, metrics = [], [], []
    for d in ("A->B", "B->A"):
        comps += [
            {"model": "lgbm", "direction": d, "arm": "recal_int_slope", "budget": "1000", "metric": "brier",
             "diff": -0.002, "ci_low": -0.004, "ci_high": rs_ci_high},
            {"model": "lgbm", "direction": d, "arm": "pooled", "budget": "all", "metric": "auroc",
             "diff": 0.03, "ci_low": auc_lo, "ci_high": 0.05},
]
        metrics.append({"model": "lgbm", "direction": d, "arm": "pooled", "budget": "all",
                        "comparison": "vs_imported", "metric": "brier", "diff": pooled_brier,
                        "ci_low": -0.01, "ci_high": 0.01})
        for who, ic, sl in (("fixed", icpt, slope), ("imported", (0.05, 0.2), (0.7, 0.8))):
            extra = ({"n_draws": 50, "n_nonconverged": nc, "spread_p2_5": -1.0, "spread_p97_5": 1.0,
                      "n_boot_excluded": 0} if who == "fixed" else {"n_nonconverged": 0, "n_boot_excluded": 0})
            levels += [{"model_type": "lgbm", "direction": d, "arm": "recal_int_slope", "budget": "1000",
                        "metric": "cal_intercept", "model": who, "value": sum(ic) / 2, "ci_low": ic[0],
                        "ci_high": ic[1]} | extra,
                       {"model_type": "lgbm", "direction": d, "arm": "recal_int_slope", "budget": "1000",
                        "metric": "cal_slope", "model": who, "value": sum(sl) / 2, "ci_low": sl[0],
                        "ci_high": sl[1]} | extra]
    return pd.DataFrame(comps).rename(columns={"diff": "gain"}), pd.DataFrame(metrics), pd.DataFrame(levels)


@pytest.mark.parametrize("kw,v_i,v_ii", [
    ({}, True, True),
    ({"rs_ci_high": 0.001}, False, True),            # Brier CI crosses 0
    ({"icpt": (0.01, 0.2)}, False, True),            # intercept CI excludes 0
    ({"slope": (1.01, 1.2)}, False, True),           # slope CI excludes 1
    ({"auc_lo": -0.001}, True, False),               # AUROC CI crosses 0
    ({"pooled_brier": 0.0005}, True, False),         # pooled worsens Brier
])
def test_h3_verdicts(kw, v_i, v_ii):
    v = h3_verdict(*_h3_inputs(**kw))
    assert (v["verdict_i"] == v_i).all() and (v["verdict_ii"] == v_ii).all()
    assert (v["verdict_combined"] == (v_i and v_ii)).all()
    assert {"imported_intercept_value", "imported_slope_ci_low", "recal_slope_ci_high"} <= set(v.columns)


def test_h3_i_flagged_when_a_draw_does_not_converge():
    v = h3_verdict(*_h3_inputs(nc=1))
    assert v["verdict_i"].isna().all() and (v["verdict_ii"] == True).all()  # noqa: E712
    assert v["verdict_combined"].isna().all()
    assert v["verdict_i_flag"].str.startswith("flagged").all()
    assert (v["recal_n_nonconverged_slope"] == 1).all()
    v = h3_verdict(*_h3_inputs(nc=1, auc_lo=-0.01))
    assert (v["verdict_combined"] == False).all()                         # noqa: E712  (ii) fails anyway
    v = h3_verdict(*_h3_inputs())
    assert (v["verdict_i_flag"] == "").all()
    assert {"recal_intercept_spread_p2_5", "recal_slope_spread_p97_5", "recal_slope_n_draws"} <= set(v.columns)


def test_calibration_spread_across_draws(scored):
    meta, s = scored
    fixes = [_fix(meta, s, "recal_int_slope", a=a, b=b) for a, b in ((-0.3, 0.6), (0.2, 1.4), (0.1, 0.9), (0, 1.2))]
    _, lv = draw_averaged_difference(meta, s, 0.4, fixes, n_boot=5, seed=1)
    y = meta[config.LABEL_COL].to_numpy()
    for m in ("cal_intercept", "cal_slope"):
        direct = [calibration(y, apply_fix(f, s)[0])[m] for f in fixes]
        r = lv[(lv.metric == m) & (lv.model == "fixed")].iloc[0]
        assert r["spread_p2_5"] == pytest.approx(np.percentile(direct, 2.5), abs=1e-7)
        assert r["spread_p97_5"] == pytest.approx(np.percentile(direct, 97.5), abs=1e-7)
        assert r["n_draws"] == 4 and r["n_nonconverged"] == 0
        assert r["value"] == pytest.approx(np.mean(direct), abs=1e-7)


def test_nonconverged_draw_never_dropped_silently(scored, monkeypatch):
    meta, s = scored
    fixes = [_fix(meta, s, "recal_int_slope", a=a, b=b) for a, b in ((-0.3, 0.6), (0.2, 1.4), (0.1, 0.9))]
    orig = phase4_eval._slopes_with_offsets

    def one_fails(*a, **k):
        out = orig(*a, **k)
        out[1] = np.nan
        return out
    monkeypatch.setattr(phase4_eval, "_slopes_with_offsets", one_fails)
    diff, lv = draw_averaged_difference(meta, s, 0.4, fixes, n_boot=8, seed=1)
    r = lv[(lv.metric == "cal_slope") & (lv.model == "fixed")].iloc[0]
    assert np.isnan(r["value"])                          # not the mean of the 2 remaining draws
    assert r["n_nonconverged"] == 1 and r["n_valid"] == 0 and r["n_boot_excluded"] == 8
    assert np.isfinite(r["spread_p2_5"])                 # descriptive, over converged draws, count beside it
    d = diff.set_index("metric")
    assert np.isnan(d.loc["cal_slope", "diff"]) and d.loc["cal_slope", "n_valid"] == 0
    assert np.isfinite(d.loc["brier", "diff"])           # other metrics unaffected


def test_overlap_guard():
    _no_overlap({"a", "b"}, {"c"}, "x")
    with pytest.raises(RuntimeError, match="test20"):
        _no_overlap({"a", "b"}, {"b"}, "x")


# --- End to end --------------------------------------------------------------------------
SMALL = dict(TEST20_BUDGETS=(10, "all"), N_DRAWS_TEST20=3, IMPUTATION_SEEDS=(2027, 2028))


def _small_plan(monkeypatch):
    orig = explore.test20_plan

    def plan():
        p = orig()
        for c in p["comparisons"]:
            if c["budget"] == "1000":
                c["budget"] = "10"
        return p
    monkeypatch.setattr(explore, "test20_plan", plan)


def _prepare(dev: bool, monkeypatch):
    for k, v in SMALL.items():
        monkeypatch.setattr(config, k, v)
    _small_plan(monkeypatch)
    for arm in ("no_missing", "vitals_only"):
        for h in ("A", "B"):
            tune_and_freeze_arm(arm, h, "lgbm", dev=dev)
    for model in ("lgbm", "logreg"):
        tune_and_freeze_arm(config.POOLED, "AB", model, dev=dev)
    explore.run(dev=dev, parts=("freeze",))


@pytest.fixture
def evaluated(frozen_project, monkeypatch):
    from src.final_eval import run_final_eval

    run_final_eval(n_boot=5)                       # Phase 3 test20 scores for the rescore check
    write_manifest()
    _prepare(False, monkeypatch)
    tables = phase4_eval.run_phase4_eval(n_boot=5)
    return frozen_project, tables


def test_end_to_end_matches_plan_and_logs(evaluated):
    _, tables = evaluated
    dirs = phase4_dirs(False)
    plan = pd.DataFrame(json.loads((dirs["frozen"] / "test20_plan.json").read_text())["comparisons"])
    comps = pd.read_csv(dirs["tables"] / "p4_test20_comparisons.csv", dtype={"budget": str})
    assert sorted(comps["comparison_id"]) == sorted(plan["comparison_id"])
    assert comps["stage"].eq("test20").all() and comps["post_phase3"].all()
    lf = comps[comps.arm.isin(config.LABEL_FIX_ARMS) & (comps.budget == "10")]
    assert (lf["n_draws"] == 3).all()
    nm = comps[comps.arm == "no_missing"]
    assert (nm["n_seeds"] == 2).all() and (nm["seed_range_min"] <= nm["seed_range_max"]).all()
    h3 = tables["h3_verdict"]
    assert list(h3["direction"]) == ["A->B", "B->A"]
    assert h3[["pooled_auroc_gain", "pooled_brier_gain"]].notna().all().all()   # both inputs of (ii) found
    met = tables["p4_test20_metrics"]
    assert {"vs_imported", "vs_local", "internal_test20"} <= set(met["comparison"])
    lv = tables["p4_test20_levels"]
    assert lv[["n_nonconverged", "n_boot_excluded"]].notna().all().all()      # every level row counts failures
    log = json.loads((dirs["frozen"] / config.P4_EVAL_LOG).read_text())
    assert [r["status"] for r in log["runs"]] == ["completed"]


def test_rerun_refused_and_force_needs_reason(evaluated):
    with pytest.raises(RuntimeError, match="already been run"):
        phase4_eval.run_phase4_eval(n_boot=5)
    with pytest.raises(ValueError, match="reason"):
        phase4_eval.run_phase4_eval(n_boot=5, force=True, reason=" ")
    with pytest.raises(RuntimeError, match="already been run"):
        tune_and_freeze_arm("vitals_only", "A", "lgbm")            # no refreeze after test20
    with pytest.raises(RuntimeError, match="already been run"):
        explore.run(dev=False, parts=("freeze",))                  # label fixes and plan stay frozen


def test_rescore_mismatch_raises(frozen_project, monkeypatch):
    from src.final_eval import run_final_eval

    run_final_eval(n_boot=5)
    write_manifest()
    _prepare(False, monkeypatch)
    orig = phase4_eval._score
    monkeypatch.setattr(phase4_eval, "_score", lambda *a: orig(*a) * np.float32(0.999))
    with pytest.raises(RuntimeError, match="differs from the saved Phase 3"):
        phase4_eval.run_phase4_eval(n_boot=5)


def test_tampered_label_fix_draw_raises(frozen_project, monkeypatch):
    from src.final_eval import run_final_eval

    run_final_eval(n_boot=5)
    write_manifest()
    _prepare(False, monkeypatch)
    path = phase4_dirs(False)["frozen"] / "label_fixes_lgbm_A2B.json"
    rec = json.loads(path.read_text())
    rec["fixes"][-1]["ids_sha256"] = "0" * 64
    path.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="does not match its hash"):
        phase4_eval.run_phase4_eval(n_boot=5)


def test_dev_run_reads_no_test_patient(frozen_project, monkeypatch):
    write_manifest()
    _prepare(True, monkeypatch)
    orig = phase4_eval.load_design

    def guarded(h, which, patients=None, features=None):
        assert which != "test", "dev run asked for test patients"
        return orig(h, which, patients=patients, features=features)

    monkeypatch.setattr(phase4_eval, "load_design", guarded)
    tables = phase4_eval.run_phase4_eval(n_boot=5, dev=True)
    assert len(tables["p4_test20_comparisons"]) > 0
    assert (phase4_dirs(True)["tables"] / "h3_verdict.csv").exists()


def test_batched_fits_give_nan_only_for_the_degenerate_draw():
    rng = np.random.default_rng(2)
    y = (rng.random(400) < 0.3).astype(float)
    good = rng.normal(0, 1, 400)
    flat = np.full(400, 800.0)                      # saturated: mu = 1 everywhere, Hessian 0
    O, w = np.vstack([good, flat]), np.ones(400)
    with np.errstate(all="raise"):
        s = phase4_eval._slopes_with_offsets(y, O, w, np.zeros((2, 2)))
        a = _citl_with_offsets(y, O, w, np.zeros(2))
    assert np.isfinite(s[0]) and np.isnan(s[1])
    assert np.isfinite(a[0]) and np.isnan(a[1])
    ref = calibration(y, expit_(good), w)
    assert s[0] == pytest.approx(ref["cal_slope"], abs=1e-8) and a[0] == pytest.approx(ref["cal_intercept"], abs=1e-8)


def expit_(o):
    from scipy.special import expit
    return expit(o)
