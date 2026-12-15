"""Matplotlib figures for the EDA / dataset-shift analysis.

Conventions: hospital colours from ``config.HOSPITAL_COLORS`` (colour-blind-safe pair,
validated), thin marks, hairline grid, dashed reference lines labelled with their value,
English labels, saved at ``config.FIG_DPI``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

TEXT = "#333333"
TEXT_MUTED = "#6b6b6b"
GRID = "#e6e6e6"
NEUTRAL = "#4d4d4d"


def apply_style() -> None:
    """Set a quiet, report-ready matplotlib style."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": config.FIG_DPI,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "legend.frameon": False,
    })


def save(fig: plt.Figure, name: str) -> Path:
    """Save ``fig`` as results/figures/<name>.png at 300 dpi and return the path."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    return path


def _hospital_legend(ax: plt.Axes, **kwargs) -> None:
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=c, label=f"Hospital {h}")
               for h, c in config.HOSPITAL_COLORS.items()]
    ax.legend(handles=handles, **kwargs)


def plot_missingness(miss: pd.DataFrame) -> plt.Figure:
    """Dumbbell plot: % of hourly rows missing per variable, hospital A vs B.

    ``miss``: output of ``eda.missingness_by_hospital`` (fractions; index = variable).
    Variables are sorted by the A - B difference so hospital-specific measurement
    practice stands out at the top and bottom.
    """
    m = (100 * miss).assign(diff=lambda d: d["A"] - d["B"]).sort_values("diff")
    y = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(6.2, 0.2 * len(m) + 1.2))
    # A and B dots sit slightly above/below the row line so near-equal values stay visible.
    offset = {"A": -0.17, "B": 0.17}
    for yi, (a, b) in zip(y, m[["A", "B"]].to_numpy()):
        ax.plot([a, b], [yi + offset["A"], yi + offset["B"]], color=GRID, lw=2, zorder=1)
    for h, c in config.HOSPITAL_COLORS.items():
        ax.scatter(m[h], y + offset[h], s=24, color=c, edgecolor="white", linewidth=1, zorder=3)
    ax.set_yticks(y, m.index)  # sorted ascending, so A-more-missing variables sit at the top
    ax.set_xlim(-2, 102)
    ax.set_xlabel("Hourly rows with value missing (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Missingness by variable and hospital", pad=24)
    _hospital_legend(ax, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.3)
    return fig


def plot_smd(tab: pd.DataFrame, threshold: float = 0.1) -> plt.Figure:
    """Love plot of standardized mean differences (A - B) on patient-level medians.

    Variables with no data in one hospital (SMD = NaN) are listed in a footnote.
    """
    t = tab.dropna(subset=["smd"]).sort_values("smd")
    missing = tab.index[tab["smd"].isna()].tolist()
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(6.2, 0.2 * len(t) + 1.4))
    for x in (-threshold, threshold):
        ax.axvline(x, color=TEXT_MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.axvline(0, color=TEXT_MUTED, lw=0.8, zorder=1)
    ax.scatter(t["smd"], y, s=28, color=NEUTRAL, edgecolor="white", linewidth=1, zorder=3)
    ax.text(threshold, len(t) - 0.2, f" |SMD| = {threshold}", color=TEXT_MUTED, fontsize=8, va="bottom")
    ax.set_yticks(y, t.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Standardized mean difference, A − B (patient-level medians)")
    ax.set_title("Distribution shift between hospitals")
    if missing:
        fig.text(0.01, -0.01, "Not shown (no data in one hospital): " + ", ".join(missing),
                 color=TEXT_MUTED, fontsize=8, ha="left", va="top")
    return fig


def plot_stay_distributions(pt: pd.DataFrame) -> plt.Figure:
    """Three small multiples per hospital: recorded hours, first ICULOS, onset ICULOS (septic).

    Step histograms normalised to % of each hospital's patients, so hospitals of
    different size are comparable.
    """
    septic = pt[pt["septic_patient"]]
    # (column, title, x label, data, bin edges, cut-off). Values >= cut-off are set to the
    # cut-off, so the last bin, which starts at the cut-off, holds exactly the stated overflow.
    panels = [
        ("n_hours", "Length of record", "Hours recorded (≥ 100 in last bin)", pt,
         np.arange(0, 104, 2), 100),
        ("first_iculos", "Record start", "ICULOS of first row (≥ 25 in last bin)", pt,
         np.arange(0.5, 26.5, 1), 25),
        ("onset_iculos", "Sepsis onset (septic patients)", "Onset ICULOS (≥ 150 in last bin)", septic,
         np.arange(0, 156, 3), 150),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9))
    for ax, (col, title, xlabel, data, bins, cutoff) in zip(axes, panels):
        for h, c in config.HOSPITAL_COLORS.items():
            v = data.loc[data["hospital"] == h, col].clip(upper=cutoff)
            if len(v) == 0:  # e.g. a sub-cohort with no septic patients in one hospital
                continue
            w = np.full(len(v), 100 / len(v))
            ax.hist(v, bins=bins, weights=w, histtype="step", lw=1.6, color=c)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, color=TEXT_MUTED)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% of the hospital's patients")
    handles = [plt.Line2D([], [], lw=1.6, color=c, label=f"Hospital {h}")
               for h, c in config.HOSPITAL_COLORS.items()]
    axes[1].legend(handles=handles, loc="upper right")
    fig.tight_layout()
    return fig
