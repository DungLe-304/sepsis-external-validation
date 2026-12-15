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
