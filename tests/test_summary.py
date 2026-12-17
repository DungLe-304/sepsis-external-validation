"""Tests for src/summary.py: the README figure and table, built from committed tables."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import config, summary


@pytest.fixture(scope="module")
def tab():
    return summary.summary_table()


def _row(tab, direction, metric, quantity):
    r = tab[(tab.direction == direction) & (tab.metric == metric) & (tab.quantity == quantity)]
    assert len(r) == 1, (direction, metric, quantity)
    return r.iloc[0]


def test_levels_equal_the_phase3_table(tab):
    m = pd.read_csv(config.TABLES_DIR / "metrics_lgbm.csv")
    m = m[(m.test_set == "test20") & (m.cohort == "all")]
    for d, src, tgt in (("A->B", "A", "B"), ("B->A", "B", "A")):
        for quantity, train in (("imported", src), ("local", tgt)):
            want = m[(m.train_hosp == train) & (m.test_hosp == tgt) & (m.metric == "auroc")].iloc[0]
            got = _row(tab, d, "auroc", quantity)
            assert (got.value, got.ci_low, got.ci_high) == (want.value, want.ci_low, want.ci_high)


def test_pooled_level_agrees_with_both_paired_differences(tab):
    for d in summary.DIRECTIONS:
        for metric in summary.METRICS:
            lv = {q: _row(tab, d, metric, q).value for q in ("imported", "pooled", "local")}
            assert np.isclose(lv["pooled"] - lv["imported"], _row(tab, d, metric, "pooled - imported").value)
            assert np.isclose(lv["pooled"] - lv["local"], _row(tab, d, metric, "pooled - local").value)


def test_pooled_levels_have_a_ci_only_where_one_was_computed(tab):
    p = tab[tab.quantity == "pooled"].set_index(["direction", "metric"])
    assert p.xs("auroc", level="metric")[["ci_low", "ci_high"]].notna().all().all()
    assert p.drop("auroc", level="metric")[["ci_low", "ci_high"]].isna().all().all()


def test_patient_counts_are_whole_patients(tab):
    c = tab[tab.unit == "patients"]
    assert len(c) == 4
    assert np.allclose(c["value"], c["value"].round(), atol=1e-6)
    assert (c["value"].abs() <= c["n_group"]).all()


def test_figure_shows_both_hospitals_and_all_models(tab):
    fig = summary.plot_auroc(tab)
    txt = "\n".join(t.get_text() for t in fig.findobj(plt.Text))
    assert len(fig.axes) == 2
    for word in ("Imported", "Pooled", "Local", "Hospital A", "Hospital B", "95%"):
        assert word in txt
    plt.close(fig)


def test_run_writes_only_to_the_summary_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SUMMARY_DIR", tmp_path / "summary")
    summary.run()
    assert {p.name for p in (tmp_path / "summary").iterdir()} == {"summary_results.csv", "auroc_by_hospital.png"}
