"""Tests for src/phase4_report.py: the RQ3 table and figures built from committed tables."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import config, phase4_report as rep

TABLES = config.P4_RESULTS_DIR / "tables"


@pytest.fixture(scope="module")
def tabs():
    return rep.load_tables(TABLES)


@pytest.fixture(scope="module")
def rq3(tabs):
    return rep.rq3_table(tabs)


def _texts(fig) -> str:
    out = [t.get_text() for t in fig.findobj(plt.Text)]
    return "\n".join(out)


def test_headline_rows_come_first_in_plan_order(rq3, tabs):
    plan = tabs["comparisons"]
    head = plan[plan.tier == "headline"]
    assert rq3["comparison_id"].head(4).tolist() == ["A->B:H-1", "B->A:H-1", "A->B:H-2", "B->A:H-2"]
    assert (rq3["tier"].head(4) == "headline").all() and (rq3["tier"] == "headline").sum() == len(head) == 4


def test_every_planned_comparison_kept_once_with_its_values(rq3, tabs):
    planned = rq3[rq3.tier.isin(["headline", "secondary"])].set_index("comparison_id")
    c = tabs["comparisons"].set_index("comparison_id")
    assert planned.index.is_unique and set(planned.index) == set(c.index) and len(c) == 36
    for k, src in (("value", "gain"), ("low", "ci_low"), ("high", "ci_high")):
        assert np.array_equal(planned.loc[c.index, k].to_numpy(), c[src].to_numpy())


def test_every_row_is_labelled(rq3):
    assert rq3["stage"].isin(["test20", "explore80"]).all() and rq3["post_phase3"].eq(True).all()
    assert rq3[["role", "interval", "target_labels", "reference"]].notna().all().all()
    # draw spreads are never called a CI; n-patient refits are exploratory only
    b = rq3[rq3.tier == "exploratory_budget"]
    assert (b["stage"] == "explore80").all() and b["interval"].str.contains("not a CI").all()
    assert set(rq3.loc[rq3.arm.isin(["pooled_n", "local_n"]), "stage"]) == {"explore80"}


def test_roles(rq3):
    assert set(rq3.loc[rq3.arm.isin(["iculos", "no_unit"]), "role"]) == {"ablation"}
    assert set(rq3.loc[rq3.arm == "local_n", "role"]) == {"reference"}
    pooled = rq3[rq3.arm == "pooled"]
    assert pooled["target_labels"].str.startswith("all").all()         # not a low-label fix
    assert {"imported", "local"} <= set(pooled["reference"])


def test_tradeoff_rows_present(rq3):
    t = rq3[(rq3.tier == "tradeoff") & (rq3.arm == "threshold")]
    assert set(t["metric"]) == set(rep.TRADEOFF_METRICS) and (t["stage"] == "test20").all()
    assert len(t) == 2 * 2 * len(rep.TRADEOFF_METRICS)                # 2 directions x 2 budgets


def test_budget_figure_labels_the_spread(tabs):
    fig = rep.plot_budget_curves(tabs["curves"])
    txt = _texts(fig)
    assert "not a confidence interval" in txt and "explore80" in txt and "ost-Phase 3" in txt
    assert len(fig.axes) == 6
    plt.close(fig)


def test_budget_figure_plots_the_table_values(tabs):
    fig = rep.plot_budget_curves(tabs["curves"])
    c = tabs["curves"]
    r = c[(c.model == "lgbm") & (c.direction == "B->A") & (c.arm == "pooled_n") & (c.metric == "auroc")]
    ax = next(a for a in fig.axes if a.get_gid() == "auroc|B->A")
    line = next(ln for ln in ax.lines if ln.get_gid() == "median|pooled_n")
    want = r.set_index("budget").loc[list(rep.BUDGETS), "median"].to_numpy()
    assert np.allclose(line.get_ydata(), want)
    plt.close(fig)


def test_clipped_spread_is_announced(tabs):
    """A spread that runs past the axis must be written on the panel."""
    fig = rep.plot_budget_curves(tabs["curves"])
    ax = next(a for a in fig.axes if a.get_gid() == "brier|A->B")
    c = tabs["curves"]
    top = c[(c.model == "lgbm") & (c.direction == "A->B") & (c.arm == "recal_int_slope") & (c.metric == "brier")
            & (c.budget == "250")]["spread_p97_5"].iloc[0] * 1e3
    assert top > ax.get_ylim()[1]
    assert any(f"{top:.1f}" in t.get_text() for t in ax.texts)
    plt.close(fig)


def test_shap_title_says_union(tabs):
    from src.explain import plot_top_features
    fig = plot_top_features(tabs["shap_top"])
    n = len(fig.axes[0].get_yticks())
    title = fig.axes[0].get_title()
    assert n == 24 and "nion" in title and "top 15" in title and "24" in title
    assert "ost-Phase 3" in _texts(fig) and "explore80" in _texts(fig)
    plt.close(fig)


def test_brier_axis_says_change_not_gain(tabs):
    """Lower Brier is better, so a negative "gain" would be confusing."""
    fig = rep.plot_budget_curves(tabs["curves"])
    txt = _texts(fig)
    assert "Brier change" in txt and "Brier gain" not in txt
    plt.close(fig)


def test_run_works_on_a_fresh_clone(tmp_path, monkeypatch):
    """No models and no predictions: the committed tables are enough."""
    import shutil
    shutil.copytree(config.P4_RESULTS_DIR, tmp_path / "phase4", ignore=shutil.ignore_patterns("dev"))
    monkeypatch.setattr(config, "P4_RESULTS_DIR", tmp_path / "phase4")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "no_models")
    monkeypatch.setattr(config, "PREDICTIONS_DIR", tmp_path / "no_predictions")
    want = (TABLES / "rq3_results.csv").read_bytes()
    rep.run()
    assert (tmp_path / "phase4" / "tables" / "rq3_results.csv").read_bytes() == want
