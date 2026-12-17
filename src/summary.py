"""README figure and table, built only from committed tables.

Loads no patient data and no model, and scores nothing, so it runs on a fresh clone.
Reads ``results/tables/`` and ``results/phase4/tables/``; writes to ``results/summary/``
(not ``results/tables/``, where a new file would trip the Phase 3 manifest check):
- ``summary_results.csv``: LightGBM on ``test20``, imported vs pooled vs local;
- ``auroc_by_hospital.png``: the main README figure.

Run: ``python -m src.summary``
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.guards import phase4_dirs
from src.plots import TEXT, TEXT_MUTED, apply_style

DIRECTIONS = ("A->B", "B->A")     # source hospital -> test hospital
METRICS = ("auroc", "utility", "patient_sensitivity", "false_alarm_patient_pct")
UNITS = {"auroc": "score", "utility": "score", "patient_sensitivity": "fraction", "false_alarm_patient_pct": "percent"}
COLUMNS = ["direction", "test_hospital", "metric", "quantity", "value", "ci_low", "ci_high", "unit", "n_group",
           "source", "stage", "post_phase3"]
ROWS = (("imported", "Imported", "trained at the other hospital"),
        ("pooled", "Pooled", "trained on both hospitals"),
        ("local", "Local", "trained at this hospital"))


def _one(df: pd.DataFrame, **where) -> pd.Series:
    """The single row matching ``where``; anything else is an error."""
    for col, val in where.items():
        df = df[df[col] == val]
    if len(df) != 1:
        raise ValueError(f"expected 1 row for {where}, found {len(df)}")
    return df.iloc[0]


def summary_table() -> pd.DataFrame:
    """Levels, paired differences and patient counts, one row each.

    The pooled AUROC level has its own CI in the Phase 4 table. For the other metrics only
    the pooled - imported difference was bootstrapped, so the pooled level is imported +
    difference and has no CI. Patient counts are the differences times the group size.
    """
    p4 = phase4_dirs(dev=False)["tables"]
    level = pd.read_csv(config.TABLES_DIR / "metrics_lgbm.csv").query("test_set == 'test20' and cohort == 'all'")
    diff3 = pd.read_csv(config.TABLES_DIR / "differences.csv").query(
        "model == 'lgbm' and cohort == 'all' and contrast == 'imported_vs_local'")
    pooled = pd.read_csv(p4 / "p4_test20_metrics.csv").query("model == 'lgbm' and arm == 'pooled'")

    rows = []
    for d in DIRECTIONS:
        src, tgt = d[0], d[-1]

        def add(metric, quantity, value, low=np.nan, high=np.nan, unit=None, n=np.nan, source="", post=False):
            rows.append(dict(direction=d, test_hospital=tgt, metric=metric, quantity=quantity, value=value,
                             ci_low=low, ci_high=high, unit=unit or UNITS[metric], n_group=n, source=source,
                             stage="test20", post_phase3=post))

        for m in METRICS:
            imp = _one(level, train_hosp=src, test_hosp=tgt, metric=m)
            loc = _one(level, train_hosp=tgt, test_hosp=tgt, metric=m)
            gap = _one(diff3, direction=d, metric=m)
            vs_imp = _one(pooled, direction=d, comparison="vs_imported", metric=m)
            vs_loc = _one(pooled, direction=d, comparison="vs_local", metric=m)
            add(m, "imported", imp["value"], imp["ci_low"], imp["ci_high"], source="metrics_lgbm.csv")
            if m == "auroc":
                lv = _one(pooled, direction=f"{tgt}->{tgt}", comparison="internal_test20", metric=m)
                add(m, "pooled", lv["diff"], lv["ci_low"], lv["ci_high"], source="p4_test20_metrics.csv", post=True)
            else:
                add(m, "pooled", imp["value"] + vs_imp["diff"], source="imported + difference", post=True)
            add(m, "local", loc["value"], loc["ci_low"], loc["ci_high"], source="metrics_lgbm.csv")
            add(m, "local - imported", gap["diff"], gap["ci_low"], gap["ci_high"], source="differences.csv")
            for name, r in (("pooled - imported", vs_imp), ("pooled - local", vs_loc)):
                add(m, name, r["diff"], r["ci_low"], r["ci_high"], source="p4_test20_metrics.csv", post=True)

        n_septic = int(imp["n_septic"])
        n_other = int(imp["n_patients"]) - n_septic
        for metric, count, n, scale in (("patient_sensitivity", "septic_patients_detected", n_septic, 1),
                                        ("false_alarm_patient_pct", "nonseptic_patients_alerted", n_other, 100)):
            change = _one(pooled, direction=d, comparison="vs_imported", metric=metric)["diff"]
            add(count, "pooled - imported", change / scale * n, unit="patients", n=n,
                source="p4_test20_metrics.csv", post=True)
    return pd.DataFrame(rows)[COLUMNS]


def plot_auroc(tab: pd.DataFrame) -> plt.Figure:
    """AUROC with 95% CI of the three models, one panel per test hospital. Colour is the
    hospital whose patients are scored; the model is named on its row."""
    apply_style()
    t = tab[tab["metric"] == "auroc"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.75), sharex=True, sharey=True)
    for ax, tgt in zip(axes, ("A", "B")):
        for y, (quantity, _, _) in enumerate(ROWS):
            r = _one(t, test_hospital=tgt, quantity=quantity)
            color = config.HOSPITAL_COLORS[tgt]
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r["value"], y, "o", color=color, ms=9, mec="white", mew=1.5, zorder=3)
            ax.annotate(f"{r['value']:.3f}", (r["value"], y), xytext=(0, 8), textcoords="offset points", ha="center",
                        va="bottom", fontsize=9, color=TEXT)
        ax.set_title(f"Tested on Hospital {tgt} patients", loc="left", pad=10)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlim(0.70, 0.90)
        ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90])
        ax.set_xlabel("AUROC (axis starts at 0.70)", color=TEXT_MUTED)
    axes[0].set_yticks(range(len(ROWS)), [f"{name}\n{note}" for _, name, note in ROWS], color=TEXT)
    axes[0].set_ylim(len(ROWS) - 0.55, -0.6)            # imported at the top
    fig.text(0.01, 0.01, "LightGBM, held-out 20% of each hospital's patients. Dots: estimate. Lines: 95% patient-bootstrap CI.",
             ha="left", va="bottom", fontsize=8, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
    return fig


def run() -> pd.DataFrame:
    config.SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    tab = summary_table()
    tab.to_csv(config.SUMMARY_DIR / "summary_results.csv", index=False)
    fig = plot_auroc(tab)
    fig.savefig(config.SUMMARY_DIR / "auroc_by_hospital.png", dpi=config.FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote summary_results.csv ({len(tab)} rows) and auroc_by_hospital.png to {config.SUMMARY_DIR}")
    return tab


if __name__ == "__main__":
    run()
