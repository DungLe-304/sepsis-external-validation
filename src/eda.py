"""Descriptive statistics for the Phase 1 EDA and dataset-shift analysis (hospital A vs B).

All functions take the hourly frame produced by ``src.load`` and return small tables;
``notebooks/01_eda.ipynb`` only calls them and plots the results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOSPITALS = ["A", "B"]
# "Septic at/near ICU admission": onset within the first 12 ICU hours
# (= SepsisLabel already 1 by ICULOS 6). Descriptive cut-off for EDA (decision 0005).
EARLY_ONSET_ICULOS = 12


def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: hospital, recorded hours, first/last ICULOS and label descriptors."""
    g = df.groupby("patient_id", observed=True, sort=True)
    out = g.agg(
        hospital=("hospital", "first"),
        n_hours=("hour", "size"),
        first_iculos=("ICULOS", "min"),
        last_iculos=("ICULOS", "max"),
        septic_patient=("septic_patient", "first"),
        onset_iculos=("onset_iculos", "first"),
        positive_at_entry=("positive_at_entry", "first"),
    )
    out["hospital"] = out["hospital"].astype(str)
    return out.reset_index()


def hospital_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Cohort summary per hospital (index = hospital).

    Columns: patients, rows, median and IQR of recorded hours, septic patients (n, %),
    positive rows (%), positive_at_entry, early_onset_patients (onset ICULOS <= 12),
    late_start_patients (first ICULOS > 1),
    median onset ICULOS among septic patients.
    """
    pt = patient_table(df)
    rows = []
    for hosp, p in pt.groupby("hospital", sort=True):
        h_rows = df[df["hospital"] == hosp]
        septic = p[p["septic_patient"]]
        rows.append({
            "hospital": hosp,
            "patients": len(p),
            "rows": len(h_rows),
            "hours_median": p["n_hours"].median(),
            "hours_q1": p["n_hours"].quantile(0.25),
            "hours_q3": p["n_hours"].quantile(0.75),
            "septic_patients": len(septic),
            "septic_patient_pct": 100 * len(septic) / len(p),
            "positive_row_pct": 100 * h_rows["SepsisLabel"].mean(),
            "positive_at_entry": int(p["positive_at_entry"].sum()),
            "early_onset_patients": int((septic["onset_iculos"] <= EARLY_ONSET_ICULOS).sum()),
            "late_start_patients": int((p["first_iculos"] > 1).sum()),
            "onset_iculos_median": septic["onset_iculos"].median(),
        })
    return pd.DataFrame(rows).set_index("hospital")


def record_length_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Record length per hospital x sepsis status, to expose how the records were cut.

    Columns: patients, min/median/max recorded hours, % of records <= 60 h, and for
    septic patients the median of (last ICULOS - onset ICULOS), i.e. where the record
    ends relative to onset. Record length that depends on the label is a potential
    shortcut for any model that sees ICULOS or "hours so far".
    """
    pt = patient_table(df)
    pt["end_minus_onset"] = pt["last_iculos"] - pt["onset_iculos"]
    out = pt.groupby(["hospital", "septic_patient"], sort=True).agg(
        patients=("n_hours", "size"),
        min_hours=("n_hours", "min"),
        median_hours=("n_hours", "median"),
        max_hours=("n_hours", "max"),
        pct_le_60h=("n_hours", lambda n: 100 * (n <= 60).mean()),
        end_minus_onset_median=("end_minus_onset", "median"),
    )
    return out.reset_index()


def missingness_by_hospital(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Fraction of hourly rows with a missing value, per variable (rows) and hospital (columns)."""
    miss = df[cols].isna().groupby(df["hospital"].astype(str)).mean().T
    return miss[[h for h in HOSPITALS if h in miss.columns]]


def smd(a: np.ndarray, b: np.ndarray) -> float:
    """Standardized mean difference (mean_a - mean_b) / sqrt((var_a + var_b) / 2).

    NaNs are ignored; sample variances (ddof=1). Returns NaN if either group has
    fewer than two observations or both variances are zero.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    if pooled == 0:
        return float("nan")
    return float((a.mean() - b.mean()) / pooled)


def smd_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """SMD between hospitals A and B for each variable, on patient-level medians.

    Each patient contributes the median of their observed values, so long stays and
    frequently measured patients do not dominate. Patients with no observation of a
    variable are excluded for that variable (their absence is covered by the
    missingness analysis).
    """
    medians = df.groupby("patient_id", observed=True)[cols].median()
    hosp = df.groupby("patient_id", observed=True)["hospital"].first().astype(str)
    rows = []
    for c in cols:
        a = medians.loc[hosp == "A", c].to_numpy()
        b = medians.loc[hosp == "B", c].to_numpy()
        rows.append({
            "variable": c,
            "mean_A": np.nanmean(a) if np.isfinite(a).any() else np.nan,
            "mean_B": np.nanmean(b) if np.isfinite(b).any() else np.nan,
            "n_patients_A": int(np.isfinite(a).sum()),
            "n_patients_B": int(np.isfinite(b).sum()),
            "smd": smd(a, b),
        })
    return pd.DataFrame(rows).set_index("variable")
