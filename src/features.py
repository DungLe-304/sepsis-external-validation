"""Hourly feature construction (Phase 2; plan docs/superpowers/plans/2026-12-15-phase2-features-splits.md).

Every function takes the cleaned hourly frame **sorted by** ``patient_id, hour`` and
returns a float32 frame row-aligned with its index. A feature at hour t uses only that
patient's rows with ICULOS <= t (AGENTS.md hard constraint 1): only forward fills,
cumulative sums and trailing windows, always grouped by patient. This is checked by
``tests/test_no_leakage.py``.

Run ``python -m src.features`` to write ``data/processed/features.parquet`` and
``results/tables/cleaning_report.csv``.
"""
from __future__ import annotations

import re
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.clean import clean

PATIENT = "patient_id"

# Identifier and label columns carried through to features.parquet. They are never
# features, except ICULOS, which is also the (excluded-by-default) "time" feature.
ID_COLUMNS = [
    PATIENT, "hospital", "hour", config.TIME_COL, config.LABEL_COL,
    "septic_patient", "onset_iculos", "positive_at_entry",
]
STATIC_FEATURES = ["Age", "Gender", "HospAdmTime", "unit__micu", "unit__sicu"]
UNIT_UNKNOWN = "unit__unknown"  # measurement group (decision 0009)
# Source variables of each score, used by select_features(variables=...).
SCORE_SOURCES = {
    "score__shock_index": ("HR", "SBP"),
    "score__sirs": ("Temp", "HR", "Resp", "PaCO2", "WBC"),
    "score__qsofa_partial": ("Resp", "SBP"),
}
FEATURE_GROUPS = ("last", "measurement", "rolling", "static", "score", "time")
_ROLLING_STAT = re.compile(r"(mean|min|max|std|slope)\d+h")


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


def static_features(df: pd.DataFrame) -> pd.DataFrame:
    """Patient-level features: Age (already capped by ``clean``), Gender, HospAdmTime and
    the ICU-unit flags ``unit__micu``, ``unit__sicu``, ``unit__unknown`` (decision 0009).

    In the data, (Unit1, Unit2) is (1, 0), (0, 1) or missing as a block.
    """
    return pd.DataFrame({
        "Age": df["Age"],
        "Gender": df["Gender"],
        "HospAdmTime": df["HospAdmTime"],
        "unit__micu": df["Unit1"].eq(1),
        "unit__sicu": df["Unit2"].eq(1),
        UNIT_UNKNOWN: df["Unit1"].isna() & df["Unit2"].isna(),
    }, index=df.index).astype(np.float32)


def clinical_scores(last: pd.DataFrame) -> pd.DataFrame:
    """Bedside scores from the ``<var>__last`` columns of :func:`last_values`.

    - ``score__shock_index`` = HR / SBP; NaN if SBP is missing or not positive.
    - ``score__sirs`` (0–4): Temp > 38 or < 36; HR > 90; Resp > 20 or PaCO2 < 32;
      WBC > 12 or < 4. A missing component counts as not met.
    - ``score__qsofa_partial`` (0–2): Resp >= 22; SBP <= 100. Mentation is not recorded.
    """
    def v(name: str) -> pd.Series:
        return last[f"{name}__last"]

    temp, hr, resp, sbp = v("Temp"), v("HR"), v("Resp"), v("SBP")
    paco2, wbc = v("PaCO2"), v("WBC")
    def met(cond: pd.Series) -> pd.Series:
        return cond.astype(np.float32)  # NaN comparisons are False, i.e. not met

    sirs = (
        met((temp > 38) | (temp < 36))
        + met(hr > 90)
        + met((resp > 20) | (paco2 < 32))
        + met((wbc > 12) | (wbc < 4))
    )
    qsofa = met(resp >= 22) + met(sbp <= 100)
    shock = hr / sbp.where(sbp > 0)
    return pd.DataFrame({
        "score__shock_index": shock,
        "score__sirs": sirs,
        "score__qsofa_partial": qsofa,
    }, index=last.index).astype(np.float32)


def build_features(df: pd.DataFrame, skip: tuple[str, ...] = ()) -> pd.DataFrame:
    """Full hourly feature table from the **raw** hourly frame.

    Cleans with :func:`src.clean.clean` (``skip`` is passed on, e.g. ``("Calcium",)``
    for the unit-mix sensitivity analysis, decision 0008), sorts by patient and hour,
    and returns ``ID_COLUMNS`` followed by the 191 float32 feature columns.
    """
    cleaned, _ = clean(df, skip=skip)
    cleaned = cleaned.sort_values([PATIENT, "hour"], kind="stable")
    last = last_values(cleaned)
    return pd.concat([
        cleaned[ID_COLUMNS],
        last,
        measurement_features(cleaned),
        rolling_vitals(cleaned),
        static_features(cleaned),
        clinical_scores(last),
    ], axis=1)


def feature_group(col: str) -> str:
    """Feature group of a column: one of ``FEATURE_GROUPS``.

    Raises ValueError for anything that is not a feature (identifiers, labels,
    whole-stay columns, unknown names), so nothing unexpected can slip into a model.
    """
    if col == config.TIME_COL:
        return "time"
    if col == UNIT_UNKNOWN:
        return "measurement"
    if col in STATIC_FEATURES:
        return "static"
    if col in SCORE_SOURCES:
        return "score"
    source, _, stat = col.rpartition("__")
    if source in config.MEASURED:
        if stat == "last":
            return "last"
        if stat in ("hours_since", "count24h"):
            return "measurement"
    if source in config.VITALS and _ROLLING_STAT.fullmatch(stat):
        return "rolling"
    raise ValueError(f"not a feature column: {col!r}")


def feature_sources(col: str) -> tuple[str, ...]:
    """Raw variables a feature is computed from (e.g. ``("HR", "SBP")`` for the shock index)."""
    group = feature_group(col)
    if col in SCORE_SOURCES:
        return SCORE_SOURCES[col]
    if col in (UNIT_UNKNOWN, "unit__micu", "unit__sicu"):
        return ("Unit1", "Unit2")
    if group in ("static", "time"):
        return (col,)
    return (col.rpartition("__")[0],)


def select_features(
    columns: Iterable[str],
    drop_groups: tuple[str, ...] = ("time",),
    variables: list[str] | None = None,
) -> list[str]:
    """Model feature columns, in order.

    Identifier and label columns are skipped; any other non-feature column raises.
    ``drop_groups`` removes whole groups (default: ICULOS, decision 0006).
    ``variables`` keeps only features whose sources are all in it; ``static`` and
    ``time`` features are not restricted by it (``time`` is controlled by
    ``drop_groups``). Phase 4 uses ``variables=config.VITALS`` for the vitals-only model.
    """
    unknown = set(drop_groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")
    allowed = None if variables is None else set(variables)
    selected = []
    for col in columns:
        if col in ID_COLUMNS and col != config.TIME_COL:
            continue
        group = feature_group(col)
        if group in drop_groups:
            continue
        if (allowed is not None and group not in ("static", "time")
                and not set(feature_sources(col)) <= allowed):
            continue
        selected.append(col)
    return selected


def build_all(df: pd.DataFrame, skip: tuple[str, ...] = ()) -> pd.DataFrame:
    """:func:`build_features` run one hospital at a time to limit peak memory.

    Rows come out sorted by patient and hour, as from a single ``build_features`` call.
    """
    parts = [
        build_features(df[df["hospital"] == hospital], skip=skip)
        for hospital in sorted(df["hospital"].astype(str).unique())
    ]
    return pd.concat(parts).sort_values([PATIENT, "hour"], kind="stable")


def main(
    hourly_path: Path = config.HOURLY_PARQUET,
    features_path: Path = config.FEATURES_PARQUET,
    tables_dir: Path = config.TABLES_DIR,
) -> None:
    """Build features.parquet from hourly.parquet, write the cleaning report, and print
    the build time, shape, file size and NaN fraction per feature group."""
    t0 = time.perf_counter()
    df = pd.read_parquet(hourly_path)
    report = clean(df)[1]  # keep only the report; the cleaned copy is freed at once
    tables_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(tables_dir / "cleaning_report.csv", index=False)

    features = build_all(df)
    del df
    features_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(features_path, index=False)
    elapsed = time.perf_counter() - t0

    cols = select_features(features.columns, drop_groups=())
    groups = pd.Series({c: feature_group(c) for c in cols})
    nan_frac = features[cols].isna().mean().groupby(groups).mean()
    print(f"Wrote {features_path} in {elapsed:.0f} s "
          f"({features_path.stat().st_size / 1e6:.0f} MB on disk)")
    print(f"Shape: {features.shape[0]:,} rows x {features.shape[1]} columns "
          f"({len(ID_COLUMNS)} identifier/label + {len(cols) - 1} features; ICULOS doubles as 'time')")
    print("Mean NaN fraction per feature group:")
    print(nan_frac.round(3).to_string())


if __name__ == "__main__":
    main()
