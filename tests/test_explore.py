"""Tests for src/explore.py: 80% exploration, gap difference, H2 rule, freeze (decisions
0019-0022). End-to-end on the synthetic project with small budgets and boots."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config, explore
from src.arms import arm_features
from src.final_eval import COHORTS as P3_COHORTS
from src.guards import phase4_dirs, write_manifest
from src.label_fixes import nested_draws
from src.phase4_train import tune_and_freeze_arm


# --- Gap difference -------------------------------------------------------------------
def _tiny(n_pat: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pat):
        septic = i % 3 == 0
        for h in range(5):
            rows.append({"patient_id": f"p{i:03d}", "hour": h, config.LABEL_COL: int(septic and h >= 2)})
    meta = pd.DataFrame(rows)
    y = meta[config.LABEL_COL].to_numpy()
    s = [np.clip(0.3 * y + rng.normal(0.3, sd, len(y)), 0.001, 0.999).astype(np.float32)
         for sd in (0.3, 0.1, 0.25, 0.05)]
    return meta, y, s


def test_paired_gap_difference_point_and_ci():
    meta, y, (ia, la, idf, ldf) = _tiny()
    g = explore.paired_gap_difference(meta, ia, la, idf, ldf, n_boot=50, seed=1)
    auc = lambda s: roc_auc_score(y, s)
    assert g["gap_diff"] == pytest.approx((auc(ldf) - auc(idf)) - (auc(la) - auc(ia)), abs=1e-9)
    assert g["imported_auroc_diff"] == pytest.approx(auc(ia) - auc(idf), abs=1e-9)
    for k in ("gap_diff", "imported_auroc_diff"):
        assert g[f"{k}_ci_low"] <= g[k] <= g[f"{k}_ci_high"]
        assert 0 < g[f"{k}_n_valid"] <= 50


def test_paired_gap_difference_zero_when_arm_equals_default():
    meta, _, (ia, la, _, _) = _tiny()
    g = explore.paired_gap_difference(meta, ia, la, ia, la, n_boot=20, seed=1)
    assert g["gap_diff"] == 0 and g["gap_diff_ci_low"] == 0 == g["gap_diff_ci_high"]


# --- H2 rule ------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def default_feats():
    from src.features import build_features
    from tests.test_no_leakage import synthetic_patients

    cols = build_features(pd.concat(synthetic_patients(n=5, seed=1), ignore_index=True)).columns
    return arm_features("default", list(cols))


def _shap_top(default_feats, n_meas: int) -> pd.DataFrame:
    from src.arms import measurement_features

    meas = measurement_features(default_feats)
    other = [c for c in default_feats if c not in set(meas)]
    rows = []
    for src in ("A", "B"):
        top = meas[:n_meas] + other[:10 - n_meas]
        rest = other[10 - n_meas:15]
        rows += [{"source": src, "feature": f, "mean_abs_shap": 1.0 - 0.01 * i} for i, f in enumerate(top)]
        rows += [{"source": src, "feature": f, "mean_abs_shap": 0.1} for f in rest]
    return pd.DataFrame(rows)


def _gaps(ci_low: float, imp_diff: float) -> dict:
    g = {"gap_diff": 0.02, "gap_diff_ci_low": ci_low, "gap_diff_ci_high": 0.05,
         "imported_auroc_diff": imp_diff, "imported_auroc_diff_ci_low": -0.01, "imported_auroc_diff_ci_high": 0.01}
    return {"A->B": g, "B->A": g}


def test_h2_denominator_is_191_without_iculos(default_feats):
    assert len(default_feats) == 191 and "ICULOS" not in default_feats
    v = explore.h2_verdict(_shap_top(default_feats, 5), _gaps(0.01, 0.0), default_feats)
    assert (v["n_default_features"] == 191).all()
    assert v["feature_share"].iloc[0] == pytest.approx(71 / 191)


@pytest.mark.parametrize("n_meas,expected", [(5, True), (4, False)])
def test_h2_i_cutoff_at_five(default_feats, n_meas, expected):
    v = explore.h2_verdict(_shap_top(default_feats, n_meas), _gaps(0.01, 0.0), default_feats)
    assert (v["measurement_top10"] == n_meas).all()
    assert (v["verdict_i"] == expected).all()
    assert (v["verdict_combined"] == expected).all()


@pytest.mark.parametrize("ci_low,imp_diff,expected", [(0.01, 0.0, True), (0.01, -0.001, False),
                                                      (0.0, 0.01, False), (-0.01, 0.01, False)])
def test_h2_ii_requires_ci_above_zero_and_imported_not_below(default_feats, ci_low, imp_diff, expected):
    v = explore.h2_verdict(_shap_top(default_feats, 6), _gaps(ci_low, imp_diff), default_feats)
    assert (v["verdict_ii"] == expected).all()
    assert (v["verdict_combined"] == expected).all()


def test_h2_ii_false_without_gaps(default_feats):
    v = explore.h2_verdict(_shap_top(default_feats, 6), {}, default_feats)
    assert not v["verdict_ii"].any()


# --- Draw / evaluation separation ------------------------------------------------------------
def test_budget_rows_never_evaluated_on_their_own_draw(synthetic_project):
    sp = explore.explore_splits(dev=False)
    assert set(sp["split"]) == {"train"}
    cases = list(explore.budget_cases(sp, "B", (0, 1, 2, 3, 4), 3, (10, 30, "all")))
    all_cases = [(k, d) for k, d, n, _ in cases if n == "all"]
    assert sorted(all_cases) == [(k, 0) for k in range(5)]        # one repeat per fold at "all"
    assert sum(n == 10 for _, _, n, _ in cases) == 15
    for k, d, n, ids in cases:
        fold_k = set(sp.loc[(sp.hospital.astype(str) == "B") & (sp.fold == k), "patient_id"].astype(str))
        assert not set(ids) & fold_k
        assert len(ids) == (n if n != "all" else len(nested_draws(sp, "B", k, 1)[0]))
        assert set(sp.loc[sp.patient_id.astype(str).isin(ids), "hospital"].astype(str)) == {"B"}


def test_budgets_above_pool_are_skipped():
    sp = pd.DataFrame({"patient_id": [f"p{i}" for i in range(20)], "hospital": "A",
                       "split": "train", "fold": [i % 5 for i in range(20)]})
    budgets = {n for _, _, n, _ in explore.budget_cases(sp, "A", (0,), 1, (10, 30, "all"))}
    assert budgets == {10, "all"}


def test_cohorts_match_phase3():
    assert explore.COHORTS == P3_COHORTS


def test_target_design_refuses_test_patients(synthetic_project, monkeypatch):
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    test_id = str(sp.loc[sp.split == "test", "patient_id"].iloc[0])

    def leaky(h, which, patients=None, features=None):
        meta = pd.DataFrame({"patient_id": [test_id], "hour": [0], "fold": [0]})
        return np.zeros((1, 1), np.float32), meta

    monkeypatch.setattr(explore, "load_design", leaky)
    with pytest.raises(RuntimeError, match="test20"):
        explore.target_design("A", False, ["HR__last"])


# --- End to end -------------------------------------------------------------------------------
@pytest.fixture
def explored(frozen_project, monkeypatch):
    """All Phase 4 arms frozen on the synthetic project, then explore run with small
    budgets (calcium and detectability need the full feature set: covered elsewhere)."""
    write_manifest()
    for arm in config.ARMS:
        for h in ("A", "B"):
            tune_and_freeze_arm(arm, h, "lgbm")
    tune_and_freeze_arm(config.POOLED, "AB", "lgbm")
    for name, value in dict(BUDGETS=(10, 30, "all"), TEST20_BUDGETS=(30, "all"), DRAWS_PER_FOLD_CHEAP=2,
                            DRAWS_PER_FOLD_FIT=1, N_DRAWS_TEST20=3, EXPLORE_N_BOOT=5, H2_N_BOOT=5,
                            LOCAL_N_MIN_SEPTIC=3, IMPUTATION_SEEDS=(2027, 2028)).items():
        monkeypatch.setattr(config, name, value)
    dirs = phase4_dirs(False)
    shap = pd.DataFrame([{"source": s, "feature": f, "mean_abs_shap": 1.0 / (i + 1)}
                         for s in ("A", "B") for i, f in enumerate(arm_features("default"))])
    dirs["tables"].mkdir(parents=True, exist_ok=True)
    shap.to_csv(dirs["tables"] / "p4_shap_top_features.csv", index=False)
    tables = explore.run(dev=False, parts=("budgets", "arms", "h2", "freeze"))
    return frozen_project, tables, dirs


def test_summary_keeps_a_row_whose_repeats_are_all_undefined():
    base = {"model": "lgbm", "direction": "A->B", "arm": "recal_int_slope", "budget": "250",
            "fallback": False, "slope_fallback": False}
    draws = pd.DataFrame([base | {"gain_brier": -0.01 * i, "gain_cal_slope": np.nan} for i in range(4)])
    out = explore.summarise_curves(draws).set_index("metric")
    r = out.loc["cal_slope"]
    assert r["n_nan"] == r["n_repeats"] == 4
    assert np.isnan(r["mean"]) and np.isnan(r["spread_p2_5"]) and np.isnan(r["spread_p97_5"])
    assert out.loc["brier", "n_nan"] == 0 and np.isfinite(out.loc["brier", "spread_p2_5"])


def test_end_to_end_budget_tables(explored):
    _, tables, dirs = explored
    draws = pd.read_csv(dirs["tables"] / "p4_explore_budget_draws.csv")
    assert set(draws.loc[draws.model == "lgbm", "arm"]) == {*config.LABEL_FIX_ARMS, "pooled_n", "local_n"}
    assert set(draws.loc[draws.model == "logreg", "arm"]) == set(config.LABEL_FIX_ARMS)
    assert set(draws["direction"]) == {"A->B", "B->A"}
    gains = [c for c in draws.columns if c.startswith("gain_")]
    fb = draws[draws["fallback"]]
    assert (fb[gains].fillna(0) == 0).all().all()                    # fallback = imported: gain 0
    sized = draws[draws.budget != "all"]
    assert (sized["n_patients_draw"] == sized["budget"].astype(int)).all()
    assert draws["stage"].eq("explore80").all() and draws["post_phase3"].all()
    # label fixes: 5 folds x 2 draws per budget, 1 per fold at "all"; fitted arms: 5 folds x 1 draw
    n = draws.groupby(["model", "direction", "arm", "budget"]).size()
    thr = n.xs("threshold", level="arm")
    assert (thr.xs("all", level="budget") == 5).all() and (thr.drop("all", level="budget") == 10).all()
    assert (n.xs("local_n", level="arm") == 5).all()

    curves = tables["p4_explore_budget_curves"]
    assert not any("ci" in c for c in curves.columns)
    lf = curves[curves.arm.isin(config.LABEL_FIX_ARMS)]
    at_all, below = lf[lf.budget == "all"], lf[lf.budget != "all"]
    assert at_all["spread_p2_5"].isna().all() and at_all["spread_min"].notna().all()
    assert at_all["points"].map(lambda p: len(json.loads(p))).le(5).all()
    assert below["spread_p2_5"].notna().all() and below["spread_min"].isna().all()
    assert (at_all["n_repeats"] == 5).all() and (below["n_repeats"] == 10).all()
    assert "n_nan" in curves.columns
    assert set(curves.loc[curves.arm.isin(["pooled_n", "local_n"]), "metric"]) == {"auroc"}
    assert (curves.loc[curves.arm.isin(config.LABEL_FIX_ARMS)].groupby(["model", "direction", "arm", "budget"])
            .size() == len(explore.GAIN_KEYS)).all()                   # every recorded metric kept
    assert {"spread_p2_5", "spread_p97_5", "spread_min", "spread_max"} <= set(curves.columns)
    loc = curves[curves.arm == "local_n"]
    assert set(loc["variant"]) == {"fallback_included", "fitted_only"}
    assert set(curves.loc[curves.arm != "local_n", "variant"]) == {"fallback_included"}
    prim = curves[curves.primary]
    assert set(zip(prim.arm, prim.metric)) == {("threshold", "utility"), ("recal_int", "brier"),
                                               ("recal_int_slope", "brier"), ("pooled_n", "auroc"),
                                               ("local_n", "auroc")}
    # a label-fix row at budget 'all' with the same fold patients: gain computed (not fallback)
    assert (draws.loc[(draws.budget == "all") & draws.arm.isin(config.LABEL_FIX_ARMS), "fallback"] == False).all()  # noqa: E712


def test_end_to_end_arms_table(explored):
    _, tables, _ = explored
    arms_t = tables["p4_explore_arms"]
    cohorts = arms_t.groupby("arm")["cohort"].agg(set)
    assert cohorts["pooled"] == set(P3_COHORTS) and cohorts["no_missing"] == set(P3_COHORTS)
    for arm in ("vitals_only", "no_unit", "iculos"):
        assert cohorts[arm] == {"all"}
    nm = arms_t[(arms_t.arm == "no_missing") & (arms_t.comparison == "arm_vs_imported") & (arms_t.cohort == "all")]
    assert set(nm["imputation_seed"]) == {2027, 2028}
    assert set(arms_t.loc[arms_t.arm == "no_missing", "comparison"]) >= {
        "arm_vs_imported", "arm_vs_local", "gap_difference", "internal_oof_auroc"}
    assert arms_t["post_phase3"].all()


def test_end_to_end_h2_and_freeze(explored):
    root, tables, dirs = explored
    h2 = tables["h2_verdict"]
    assert list(h2["direction"]) == ["A->B", "B->A"]
    assert {"verdict_i", "verdict_ii", "verdict_combined", "shap_share", "feature_share"} <= set(h2.columns)
    sp = pd.read_parquet(config.SPLITS_PARQUET)
    for model in ("lgbm", "logreg"):
        for s, t in (("A", "B"), ("B", "A")):
            path = dirs["frozen"] / f"label_fixes_{model}_{s}2{t}.json"
            rec = json.loads(path.read_text())
            text = path.read_text()
            assert not any(pid in text for pid in sp["patient_id"].astype(str))     # hashes only
            fx = pd.DataFrame(rec["fixes"])
            assert set(fx["arm"]) == set(config.LABEL_FIX_ARMS)
            assert (fx[fx.budget == "30"].groupby("arm").size() == 3).all()
            assert (fx[fx.budget == "all"].groupby("arm").size() == 1).all()
            assert rec["post_phase3"]
    plan = json.loads((dirs["frozen"] / "test20_plan.json").read_text())
    comps = pd.DataFrame(plan["comparisons"])
    assert (comps[comps.tier == "headline"].groupby("direction").size() == 2).all()
    assert comps["comparison_id"].is_unique
