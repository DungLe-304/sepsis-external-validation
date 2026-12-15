"""Hourly feature construction (Phase 2; plan docs/superpowers/plans/2026-12-15-phase2-features-splits.md).

Every function takes the cleaned hourly frame **sorted by** ``patient_id, hour`` and
returns a float32 frame row-aligned with its index. A feature at hour t uses only that
patient's rows with ICULOS <= t (AGENTS.md hard constraint 1): only forward fills,
cumulative sums and trailing windows, always grouped by patient. This is checked by
``tests/test_no_leakage.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

PATIENT = "patient_id"


def last_values(df: pd.DataFrame) -> pd.DataFrame:
    """Last observed value of each measured variable (forward fill within patient).

    NaN until the variable is first observed for that patient.
    """
    last = df[config.MEASURED].groupby(df[PATIENT], sort=False).ffill()
    return last.add_suffix("__last").astype(np.float32)


def measurement_features(df: pd.DataFrame) -> pd.DataFrame:
    """Measurement-process features for each measured variable.

    - ``<var>__hours_since``: ICULOS minus the ICULOS of the last observation, capped at
      ``config.HOURS_SINCE_CAP``; NaN if not yet observed.
    - ``<var>__count24h``: observations in the last ``config.COUNT_WINDOW`` rows,
      including the current one.
    """
    groups = df[PATIENT]
    observed = df[config.MEASURED].notna()
    iculos = df[config.TIME_COL].to_numpy(dtype=np.float32)

    obs_time = pd.DataFrame(
        np.where(observed, iculos[:, None], np.nan),
        index=df.index, columns=config.MEASURED,
    )
    last_obs_time = obs_time.groupby(groups, sort=False).ffill()
    hours_since = last_obs_time.rsub(iculos, axis=0).clip(upper=config.HOURS_SINCE_CAP)

    # Trailing count = cumulative count now minus cumulative count COUNT_WINDOW rows ago.
    cum = observed.astype(np.int32).groupby(groups, sort=False).cumsum()
    lagged = cum.groupby(groups, sort=False).shift(config.COUNT_WINDOW, fill_value=0)
    count = cum - lagged

    return pd.concat(
        [hours_since.add_suffix("__hours_since"), count.add_suffix("__count24h")], axis=1
    ).astype(np.float32)


ROLLING_STATS = ("mean", "min", "max", "std", "slope")


def _grouped_rolling(frame: pd.DataFrame, groups: pd.Series, window: int):
    """Trailing ``window``-row rolling object over ``frame``, restarted for each patient."""
    return frame.groupby(groups, sort=False).rolling(window, min_periods=1)


def _back_to_rows(result: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Drop the patient level that groupby-rolling adds and restore the row order."""
    return result.droplevel(0).reindex(index)


def rolling_vitals(df: pd.DataFrame, windows: tuple[int, ...] = (6, 12)) -> pd.DataFrame:
    """Trailing-window statistics of each vital sign over its **observed** values.

    For each vital in ``config.VITALS`` and each window w (rows = hours), the columns
    ``<var>__mean{w}h``, ``__min{w}h``, ``__max{w}h``, ``__std{w}h`` and ``__slope{w}h``.
    Mean, min and max need one observation in the window; std (sample, ddof=1) and the
    least-squares slope against ICULOS need two. The slope uses
    ``(nΣtx − ΣtΣx) / (nΣt² − (Σt)²)`` over the observed points only.
    Computed in float64, returned as float32.
    """
    groups = df[PATIENT]
    x = df[config.VITALS].astype(np.float64)
    observed = x.notna()
    t = df[config.TIME_COL].to_numpy(dtype=np.float64)

    # Per-point terms of the slope sums; missing points contribute 0.
    t_obs = observed.mul(t, axis=0)
    x0 = x.fillna(0.0)
    terms = pd.concat(
        {
            "n": observed.astype(np.float64),
            "t": t_obs,
            "tt": t_obs.mul(t, axis=0),
            "x": x0,
            "tx": x0.mul(t, axis=0),
        },
        axis=1,
    )

    columns: dict[str, pd.Series] = {}
    for w in windows:
        roll = _grouped_rolling(x, groups, w)
        mean = _back_to_rows(roll.mean(), df.index)
        low = _back_to_rows(roll.min(), df.index)
        high = _back_to_rows(roll.max(), df.index)
        std = _back_to_rows(roll.std(), df.index)
        sums = _back_to_rows(_grouped_rolling(terms, groups, w).sum(), df.index)

        n = sums["n"]
        enough = n >= 2
        numerator = n * sums["tx"] - sums["t"] * sums["x"]
        denominator = (n * sums["tt"] - sums["t"] ** 2).where(enough)
        slope = numerator / denominator

        stats = {"mean": mean, "min": low, "max": high, "std": std.where(enough), "slope": slope}
        for var in config.VITALS:
            for stat in ROLLING_STATS:
                columns[f"{var}__{stat}{w}h"] = stats[stat][var]

    order = [f"{v}__{s}{w}h" for v in config.VITALS for w in windows for s in ROLLING_STATS]
    return pd.DataFrame(columns, index=df.index)[order].astype(np.float32)
