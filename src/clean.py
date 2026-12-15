"""Fixed cleaning rules for the hourly data (decisions 0007 and 0008).

Values that are impossible in their stated unit become NaN (treated as not measured);
nothing is clipped. Age is capped at ``config.AGE_CAP`` in every hospital. The rules
are fixed in advance and not fitted to any data, so they can be applied identically to
the training and the external hospital.

Run ``python -m src.clean`` to write ``results/tables/cleaning_report.csv``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def clean(df: pd.DataFrame, skip: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply ``config.PLAUSIBLE_RANGES`` and the Age cap to a copy of ``df``.

    Args:
        df: hourly frame with a ``hospital`` column (raw values).
        skip: variables to leave uncorrected (e.g. ``("Calcium",)`` for the
            unit-mix sensitivity analysis in decision 0008).

    Returns:
        (cleaned copy, report) where report has one row per variable x hospital with
        columns ``variable, hospital, n_set_nan, n_capped``.
    """
    out = df.copy()
    hospital = out["hospital"].astype(str)
    rows = []

    for var, (low, high) in config.PLAUSIBLE_RANGES.items():
        if var in skip or var not in out:
            continue
        values = out[var]
        bad = pd.Series(False, index=out.index)
        if low is not None:
            bad |= values < low
        if high is not None:
            bad |= values > high
        out.loc[bad, var] = np.nan
        for h, n in bad.groupby(hospital).sum().items():
            rows.append({"variable": var, "hospital": h, "n_set_nan": int(n), "n_capped": 0})

    if "Age" not in skip and "Age" in out:
        capped = out["Age"] > config.AGE_CAP
        out.loc[capped, "Age"] = config.AGE_CAP
        for h, n in capped.groupby(hospital).sum().items():
            rows.append({"variable": "Age", "hospital": h, "n_set_nan": 0, "n_capped": int(n)})

    report = pd.DataFrame(rows, columns=["variable", "hospital", "n_set_nan", "n_capped"])
    return out, report


def main() -> None:
    """Clean hourly.parquet and write the per-variable, per-hospital report."""
    df = pd.read_parquet(config.HOURLY_PARQUET)
    _, report = clean(df)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / "cleaning_report.csv"
    report.to_csv(path, index=False)
    print(f"Wrote {path}")
    print(report.pivot(index="variable", columns="hospital", values=["n_set_nan", "n_capped"]))


if __name__ == "__main__":
    main()
