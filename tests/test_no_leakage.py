"""Leakage harness (AGENTS.md hard constraint 1).

A feature function passes if, for every hour t, its output on rows with ICULOS <= t
does not depend on any row with ICULOS > t. Two checks per (patient, t):

(a) truncation: running on the full record and on the rows up to t gives the same
    values for those rows;
(b) perturbation: replacing every measured value after t with random numbers or NaN
    leaves the rows up to t unchanged.

(a) catches backward fill and centered windows; (b) also catches whole-stay
statistics computed over values that are present in both runs.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import build_features, last_values, measurement_features, rolling_vitals

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]


def synthetic_patient(rng: np.random.Generator, pid: int, start: int, length: int) -> pd.DataFrame:
    """One patient's hourly rows with a seeded random missingness pattern.

    Each variable gets an observation probability from {0, 0.1, 0.5, 0.9}, so some
    variables are never measured, as EtCO2 in hospital A.
    """
    data: dict[str, object] = {
        "patient_id": f"p{pid:03d}",
        "hospital": "A",
        "hour": np.arange(length, dtype=np.int16),
        config.TIME_COL: np.arange(start, start + length, dtype=np.int16),
    }
    for var in config.MEASURED:
        p_obs = rng.choice([0.0, 0.1, 0.5, 0.9])
        values = rng.normal(50.0, 10.0, length).astype(np.float32)
        values[rng.random(length) >= p_obs] = np.nan
        data[var] = values
    unit = [(1.0, 0.0), (0.0, 1.0), (np.nan, np.nan)][int(rng.integers(0, 3))]
    data.update({
        "Age": np.float32(rng.integers(18, 100)),
        "Gender": np.float32(rng.integers(0, 2)),
        "Unit1": np.float32(unit[0]),
        "Unit2": np.float32(unit[1]),
        "HospAdmTime": np.float32(-rng.integers(0, 100)),
        config.LABEL_COL: np.zeros(length, dtype=np.int8),
        "septic_patient": False,
        "onset_iculos": np.float32(np.nan),
        "positive_at_entry": False,
    })
    return pd.DataFrame(data)


def synthetic_patients(n: int = 20, seed: int = config.SEED) -> list[pd.DataFrame]:
    """``n`` patients with record starts 1..10 and lengths 8..40 rows."""
    rng = np.random.default_rng(seed)
    return [
        synthetic_patient(rng, pid, int(rng.integers(1, 11)), int(rng.integers(8, 41)))
        for pid in range(n)
    ]


def assert_no_future_leak(
    fn: FeatureFn, patient_df: pd.DataFrame, t: int, rng: np.random.Generator
) -> None:
    """Assert that ``fn``'s output on rows with ICULOS <= t ignores rows after t."""
    past = patient_df[config.TIME_COL] <= t
    expected = fn(patient_df)[past]

    truncated = fn(patient_df[past])
    pd.testing.assert_frame_equal(truncated, expected, obj=f"truncated at t={t}")

    perturbed = patient_df.copy()
    future = ~past.to_numpy()
    n_future = int(future.sum())
    for var in config.MEASURED:
        noise = rng.normal(0.0, 1000.0, n_future).astype(np.float32)
        noise[rng.random(n_future) < 0.5] = np.nan
        perturbed.loc[future, var] = noise
    pd.testing.assert_frame_equal(fn(perturbed)[past], expected, obj=f"perturbed after t={t}")


@pytest.mark.parametrize(
    "fn",
    [last_values, measurement_features, rolling_vitals, build_features],
    ids=lambda f: f.__name__,
)
def test_no_future_leak(fn: FeatureFn) -> None:
    rng = np.random.default_rng(config.SEED + 1)
    for patient in synthetic_patients():
        for t in patient[config.TIME_COL]:
            assert_no_future_leak(fn, patient, int(t), rng)


# --- Real data (Phase 2 plan, Task 5) --------------------------------------------
@pytest.fixture(scope="module")
def real_sample() -> tuple[pd.DataFrame, list[str]]:
    """30 real patients: per hospital 5 septic + 10 non-septic (seed 2027)."""
    if not config.HOURLY_PARQUET.exists():
        pytest.skip("data/processed/hourly.parquet not built (python -m src.load)")
    df = pd.read_parquet(config.HOURLY_PARQUET)
    patients = df.groupby("patient_id", observed=True)[["hospital", "septic_patient"]].first()
    rng = np.random.default_rng(config.SEED)
    chosen: list[str] = []
    for hospital in ("A", "B"):
        for septic, k in ((True, 5), (False, 10)):
            pool = patients.index[(patients["hospital"] == hospital)
                                  & (patients["septic_patient"] == septic)]
            chosen += [str(pid) for pid in rng.choice(pool, k, replace=False)]
    return df[df["patient_id"].isin(chosen)], chosen


def test_real_data_no_leak_sample(real_sample) -> None:
    df, chosen = real_sample
    assert len(set(chosen)) == 30
    rng = np.random.default_rng(config.SEED)
    for pid in chosen:
        patient = df[df["patient_id"] == pid]
        cuts = rng.choice(patient[config.TIME_COL].to_numpy(), size=min(3, len(patient)),
                          replace=False)
        for t in cuts:
            assert_no_future_leak(build_features, patient, int(t), rng)


# --- Phase 4 donor imputer (decision 0022) ------------------------------------------
def test_donor_imputer_no_future_leak() -> None:
    """Imputed values at hour t ignore the patient's rows after t (constraint 1)."""
    from src.arms import DonorImputer, arm_features, vars_to_drop

    donors = build_features(pd.concat(synthetic_patients(n=60, seed=11), ignore_index=True))
    feats = arm_features("no_missing", list(donors.columns))
    feats = arm_features("no_missing", list(donors.columns),
                         drop_vars=vars_to_drop(donors[feats].to_numpy(np.float32), feats, min_pool=1))
    imp = DonorImputer().fit(donors[feats].to_numpy(np.float32), donors, feats)

    def imputed(df: pd.DataFrame) -> pd.DataFrame:
        f = build_features(df)
        return pd.DataFrame(imp.transform(f[feats].to_numpy(np.float32), f), index=f.index, columns=feats)

    rng = np.random.default_rng(config.SEED + 2)
    for patient in synthetic_patients(n=6, seed=12):
        for t in patient[config.TIME_COL].to_numpy()[::3]:
            assert_no_future_leak(imputed, patient, int(t), rng)
