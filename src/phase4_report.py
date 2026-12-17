"""Phase 4 results table and figures, built only from the committed tables (Task 13).

Reads ``results/phase4/tables/*.csv``; loads no patient data and no model, and scores
nothing. Writes:
- ``results/phase4/tables/rq3_results.csv``: every RQ3 row, headline comparisons first;
- ``results/phase4/figures/p4_budget_curves.png``: label-budget curves on the 80% splits
  (decision 0019; bands are the spread across draws, not a confidence interval);
- ``results/phase4/figures/shap_top_features.png``: redrawn from ``p4_shap_top_features.csv``.

Every row and figure carries its stage (``test20`` or ``explore80``); all of it is
post-Phase 3. Run: ``python -m src.phase4_report``
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.explain import plot_top_features
from src.guards import check_phase3_untouched, phase4_dirs
from src.plots import NEUTRAL, TEXT, TEXT_MUTED, apply_style

DIRECTIONS = ("A->B", "B->A")
BUDGETS = ("250", "1000", "4000", "all")
PRIMARY = {"pooled_n": "auroc", "local_n": "auroc", "threshold": "utility",
           "recal_int": "brier", "recal_int_slope": "brier"}
TRADEOFF_METRICS = ("patient_sensitivity", "false_alarm_patient_pct", "alerts_per_100_pd")
ROLES = {"iculos": "ablation", "no_unit": "ablation", "local_n": "reference"}
FILES = {"comparisons": "p4_test20_comparisons", "metrics": "p4_test20_metrics",
         "curves": "p4_explore_budget_curves", "arms": "p4_explore_arms", "shap_top": "p4_shap_top_features"}
COLUMNS = ["tier", "stage", "comparison_id", "model", "arm", "role", "target_labels", "budget", "direction",
           "metric", "reference", "estimate", "value", "low", "high", "interval", "n_repeats", "post_phase3"]

# Arm colours: not the hospital colours, which stay reserved for A and B. Each panel's
# pair passes the colour-blind checks on white.
ARM_STYLE = {"pooled_n": ("#6a4ce2", "o", "pooled_n: source 80% + n target patients"),
             "local_n": ("#008a17", "s", "local_n: n target patients only (reference)"),
             "threshold": (NEUTRAL, "o", "threshold: new threshold"),
             "recal_int": ("#b5487a", "o", "recal_int: intercept only"),
             "recal_int_slope": ("#8a6d00", "s", "recal_int_slope: intercept + slope")}
ROWS = (("auroc", ("pooled_n", "local_n"), "AUROC gain\n(higher is better)", 1.0, None),
        ("utility", ("threshold",), "Utility gain\n(higher is better)", 1.0, None),
        ("brier", ("recal_int", "recal_int_slope"), "Brier change × 1,000\n(lower is better)", 1e3, (-0.65, 0.85)))


def load_tables(tables_dir: Path) -> dict[str, pd.DataFrame]:
    """The committed Phase 4 tables used here; ``budget`` stays text ("none" is kept)."""
    out = {}
    for key, name in FILES.items():
        df = pd.read_csv(tables_dir / f"{name}.csv", dtype={"budget": str})
        out[key] = df
    return out


# --- RQ3 table ------------------------------------------------------------------------
def _labels(budget: str, stage: str) -> str:
    """Target labels an arm needs, in words."""
    if budget == "none":
        return "none"
    if budget == "all":
        return "all (target 80%)" if stage == "test20" else "all (4 of the 5 target folds)"
    return f"{int(budget):,} patients"


def _ci_text(n_boot: int) -> str:
    return f"95% patient-bootstrap CI (B = {n_boot:,}, unadjusted)"


def rq3_table(tabs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long table of every RQ3 result. Order: headline, secondary (both in plan order),
    pooled vs local, threshold trade-off, 80% label budgets, 80% ablations."""
    parts = []
    c = tabs["comparisons"].copy()
    c["suffix"] = c["comparison_id"].str.split(":").str[1]
    order = {s: i for i, s in enumerate(c["suffix"].drop_duplicates())}
    c = c.assign(_t=c["tier"].map({"headline": 0, "secondary": 1}), _s=c["suffix"].map(order),
                 _d=c["direction"].map(DIRECTIONS.index)).sort_values(["_t", "_s", "_d"])
    parts.append(c.rename(columns={"gain": "value", "ci_low": "low", "ci_high": "high"})
                 .assign(estimate=np.where(c["budget"] == "1000", "mean over 50 draws", "point"),
                         interval=_ci_text(1000), n_repeats=c["n_draws"]))

    m = tabs["metrics"].rename(columns={"diff": "value", "ci_low": "low", "ci_high": "high"})
    loc = m[(m["arm"] == "pooled") & (m["comparison"] == "vs_local") & m["metric"].isin(["auroc", "utility"])]
    parts.append(loc.assign(tier="pooled_vs_local", reference="local", estimate="point", interval=_ci_text(1000),
                            n_repeats=1))
    trade = m[(m["model"] == "lgbm") & (m["arm"] == "threshold") & (m["comparison"] == "vs_imported")
              & m["metric"].isin(TRADEOFF_METRICS)]
    parts.append(trade.assign(tier="tradeoff", reference="imported", interval=_ci_text(1000),
                              estimate=np.where(trade["budget"] == "1000", "mean over 50 draws", "point"),
                              n_repeats=trade["n_draws"]))

    b = tabs["curves"]
    b = b[(b["model"] == "lgbm") & (b["variant"] == "fallback_included") & (b["metric"] == b["arm"].map(PRIMARY))]
    pct = b["spread_p2_5"].notna()
    parts.append(b.assign(
        tier="exploratory_budget", reference="imported", estimate="median of draws", value=b["median"],
        low=b["spread_p2_5"].where(pct, b["spread_min"]), high=b["spread_p97_5"].where(pct, b["spread_max"]),
        interval=np.where(pct, "spread across draws (2.5-97.5 percentiles), not a CI",
                          "spread across draws (min-max), not a CI")))

    a = tabs["arms"]
    a = a[a["arm"].isin(["iculos", "no_unit"]) & (a["cohort"] == "all") & (a["comparison"] == "arm_vs_imported")
          & (a["metric"] == "auroc")]
    parts.append(a.rename(columns={"diff": "value", "ci_low": "low", "ci_high": "high"})
                 .assign(tier="exploratory_ablation", model="lgbm", budget="none", reference="imported",
                         estimate="point", interval=_ci_text(200), n_repeats=1))

    out = pd.concat(parts, ignore_index=True)
    out["budget"] = out["budget"].fillna("none")
    out["role"] = out["arm"].map(ROLES).fillna("fix")
    out["target_labels"] = [_labels(b, s) for b, s in zip(out["budget"], out["stage"])]
    return out[COLUMNS]


# --- Figure ------------------------------------------------------------------------------
def plot_budget_curves(curves: pd.DataFrame) -> plt.Figure:
    """Gain vs number of labelled target patients, one row per measure, one column per
    direction. Line: median over draws. Band: 2.5-97.5 percentiles of the 50 draws (label
    fixes) or min-max of the 10 draws (pooled_n, local_n). At "all" there is one repeat
    per fold: 5 points and their min-max, drawn apart from the band."""
    apply_style()
    c = curves[(curves["model"] == "lgbm") & (curves["variant"] == "fallback_included")]
    x = np.arange(len(BUDGETS))
    fig, axes = plt.subplots(3, 2, figsize=(7.4, 8.2), sharex=True, sharey="row")
    for i, (metric, arms, ylabel, scale, ylim) in enumerate(ROWS):
        for j, d in enumerate(DIRECTIONS):
            ax = axes[i, j]
            ax.set_gid(f"{metric}|{d}")
            ax.axhline(0, color="#8c8c8c", lw=1.2, zorder=1.9)          # 0 = imported model
            if ylim:
                ax.set_ylim(*ylim)
            for k, arm in enumerate(arms):
                color, marker, label = ARM_STYLE[arm]
                off = (k - (len(arms) - 1) / 2) * 0.16
                r = c[(c["direction"] == d) & (c["arm"] == arm) & (c["metric"] == metric)].set_index("budget")
                r = r.loc[list(BUDGETS)]
                pct = r["spread_p2_5"].notna()
                lo = (r["spread_p2_5"].where(pct, r["spread_min"]) * scale).to_numpy()
                hi = (r["spread_p97_5"].where(pct, r["spread_max"]) * scale).to_numpy()
                med = (r["median"] * scale).to_numpy()
                ax.fill_between(x[:3] + off, lo[:3], hi[:3], color=color, alpha=0.13, lw=0, zorder=2)
                ax.plot([x[3] + off] * 2, [lo[3], hi[3]], color=color, lw=1.2, alpha=0.6, zorder=2)
                for xi, p in zip(x, r["points"]):
                    if isinstance(p, str):
                        v = np.array(json.loads(p)) * scale
                        ax.scatter(np.full(len(v), xi + off), v, s=9, color=color, alpha=0.45, lw=0, zorder=3)
                line, = ax.plot(x + off, med, color=color, lw=2, marker=marker, ms=6, mec="white", mew=1.2,
                                zorder=4, label=label)
                line.set_gid(f"median|{arm}")
                if ylim:
                    for xi, top in zip(x, hi):
                        if top > ylim[1]:
                            ax.annotate(f"spread reaches {top:+.1f}", (xi + off, ylim[1]), xytext=(6, -3),
                                        textcoords="offset points", ha="left", va="top", fontsize=7, color=TEXT_MUTED)
                n_fb = int(r["n_fallback"].iloc[0])
                if n_fb:
                    ax.annotate(f"{n_fb} of {int(r['n_repeats'].iloc[0])} local_n draws at n = 250\n"
                                "fell back to the imported model", (x[0] + off, lo[0]), xytext=(12, 2),
                                textcoords="offset points", ha="left", va="bottom", fontsize=7, color=TEXT_MUTED)
            if i == 0:
                ax.set_title(f"{d[0]}→{d[-1]}: {d[0]}'s model on {d[-1]}'s patients", fontsize=9, pad=8)
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.grid(axis="x", visible=False)
            ax.set_xlim(-0.35, 3.35)
            ax.set_xticks(x, ["250", "1,000", "4,000", "all\n(4 folds)"])
        axes[i, 1].legend(loc="best" if metric != "auroc" else "lower right", fontsize=7, labelcolor=TEXT)
    for ax in axes[2]:
        ax.set_xlabel("Labelled target patients")
    fig.suptitle("Gain over the imported LightGBM model by number of target labels\n"
                 "explore80: 80% splits only, post-Phase 3, exploratory", fontsize=10.5, fontweight="bold",
                 color=TEXT, y=0.99)
    fig.text(0.02, 0.005,
             "Shaded bands and thin bars show the spread across draws, not a confidence interval. Line: median. 0 = imported. "
             "\nLabel fixes: 2.5–97.5 percentiles of 50 draws. pooled_n and local_n: every draw (dots) and the min–max "
             "of 10 draws.\nAt 'all': one repeat per fold (5 dots) and their min–max. The spread mixes draw and evaluation-fold noise.\n"
             "pooled_n and local_n are optimistic: their hyperparameters were tuned on data "
             "that include the evaluation fold.",
             ha="left", va="bottom", fontsize=7, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1.0), h_pad=1.6)
    return fig


def run() -> pd.DataFrame:
    check_phase3_untouched(committed_only=True)
    dirs = phase4_dirs(dev=False)
    tabs = load_tables(dirs["tables"])
    table = rq3_table(tabs)
    table.to_csv(dirs["tables"] / "rq3_results.csv", index=False)
    for name, fig in (("p4_budget_curves", plot_budget_curves(tabs["curves"])),
                      ("shap_top_features", plot_top_features(tabs["shap_top"]))):
        fig.savefig(dirs["figures"] / f"{name}.png", dpi=config.FIG_DPI, bbox_inches="tight")
        plt.close(fig)
    check_phase3_untouched(committed_only=True)
    print(f"Wrote rq3_results.csv ({len(table)} rows) and 2 figures under {dirs['tables'].parent}")
    return table


if __name__ == "__main__":
    run()
