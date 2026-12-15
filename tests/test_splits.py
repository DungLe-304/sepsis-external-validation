"""Tests for src/splits.py: patient-level train/test split and CV folds (decision 0010)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.splits import main, make_splits, split_summary


def patients(n_per_hospital: int = 500, septic_rate: float = 0.08) -> pd.DataFrame:
    """Synthetic patient table: two hospitals, a fixed share of septic patients each."""
    rows = []
    for h, hospital in enumerate(("A", "B")):
        n_septic = round(n_per_hospital * septic_rate)
        for i in range(n_per_hospital):
            rows.append({
                "patient_id": f"p{h}{i:05d}",
                "hospital": hospital,
                "septic_patient": i < n_septic,
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def splits() -> pd.DataFrame:
    return make_splits(patients())


def test_output_columns_and_types(splits):
    assert list(splits.columns) == ["patient_id", "hospital", "septic_patient", "split", "fold"]
    assert len(splits) == 1000
    assert set(splits["split"]) == {"train", "test"}
    assert splits["patient_id"].map(type).eq(str).all()
    assert splits["septic_patient"].dtype == bool


def test_no_patient_in_two_splits(splits):
    assert splits["patient_id"].is_unique
    train = set(splits.loc[splits["split"] == "train", "patient_id"])
    test = set(splits.loc[splits["split"] == "test", "patient_id"])
    assert not train & test


def test_test_fraction_is_20_percent_per_hospital(splits):
    for _, hosp in splits.groupby("hospital"):
        assert abs((hosp["split"] == "test").sum() - 0.2 * len(hosp)) <= 1


def test_stratified_septic_rate(splits):
    for _, hosp in splits.groupby("hospital"):
        test = hosp[hosp["split"] == "test"]
        assert abs(test["septic_patient"].mean() - hosp["septic_patient"].mean()) <= 0.01
    # One seed can pass by luck without stratification; ten seeds cannot.
    for seed in range(10):
        for _, hosp in make_splits(patients(), seed=seed).groupby("hospital"):
            n_test_septic = (hosp["septic_patient"] & (hosp["split"] == "test")).sum()
            assert abs(n_test_septic - 0.2 * hosp["septic_patient"].sum()) <= 1


def test_test_patients_have_fold_minus_one(splits):
    assert (splits.loc[splits["split"] == "test", "fold"] == -1).all()


def test_folds_partition_train_patients(splits):
    for _, hosp in splits.groupby("hospital"):
        train = hosp[hosp["split"] == "train"]
        assert sorted(train["fold"].unique()) == [0, 1, 2, 3, 4]
        sizes = train["fold"].value_counts()
        assert sizes.sum() == len(train)  # disjoint and covering: one fold per patient
        assert (abs(sizes - 0.2 * len(train)) <= 1).all()


def test_folds_are_stratified(splits):
    for _, hosp in splits.groupby("hospital"):
        train = hosp[hosp["split"] == "train"]
        rates = train.groupby("fold")["septic_patient"].mean()
        assert (abs(rates - train["septic_patient"].mean()) <= 0.015).all()


def test_splits_are_per_hospital(splits):
    for hospital, hosp in splits.groupby("hospital"):
        alone = make_splits(patients().query("hospital == @hospital"))
        pd.testing.assert_frame_equal(
            alone.reset_index(drop=True), hosp.reset_index(drop=True)
        )
    for _, group in splits.groupby(["split", "fold"]):
        assert group["hospital"].nunique() == 2  # both hospitals present, never pooled
        assert all(abs(n - group.groupby("hospital").size().mean()) <= 1
                   for n in group.groupby("hospital").size())


def test_deterministic_with_seed(splits):
    pd.testing.assert_frame_equal(make_splits(patients()), splits)
    other = make_splits(patients(), seed=config.SEED + 1)
    assert not other["split"].equals(splits["split"])


def test_split_summary_counts(splits):
    summary = split_summary(splits)
    assert list(summary.columns) == ["hospital", "split", "fold", "patients", "septic", "septic_pct"]
    assert summary["patients"].sum() == 1000
    test_a = summary[(summary["hospital"] == "A") & (summary["split"] == "test")].iloc[0]
    assert test_a["patients"] == 100
    assert test_a["septic"] == 8
    assert test_a["septic_pct"] == pytest.approx(8.0)


def test_main_writes_splits_and_summary(tmp_path):
    rows = []
    for pid, hospital, septic in [("p000001", "A", True), ("p000002", "A", False),
                                  ("p100001", "B", False)] + [
            (f"p0{i:05d}", "A", i % 3 == 0) for i in range(3, 40)] + [
            (f"p1{i:05d}", "B", i % 3 == 0) for i in range(2, 40)]:
        for hour in range(3):
            rows.append({"patient_id": pid, "hospital": hospital, "hour": hour,
                         "ICULOS": hour + 1, "septic_patient": septic,
                         "onset_iculos": np.nan, "positive_at_entry": False})
    hourly = tmp_path / "hourly.parquet"
    pd.DataFrame(rows).to_parquet(hourly, index=False)

    main(hourly_path=hourly, splits_path=tmp_path / "splits.parquet",
         tables_dir=tmp_path / "tables")
    out = pd.read_parquet(tmp_path / "splits.parquet")
    assert len(out) == 78 and out["patient_id"].is_unique
    assert (tmp_path / "tables" / "split_summary.csv").exists()


def test_real_split_counts():
    if not config.HOURLY_PARQUET.exists():
        pytest.skip("data/processed/hourly.parquet not built (python -m src.load)")
    from src.eda import patient_table

    real = make_splits(patient_table(pd.read_parquet(config.HOURLY_PARQUET)))
    test_sizes = real[real["split"] == "test"].groupby("hospital").size()
    assert 4067 <= test_sizes["A"] <= 4068
    assert test_sizes["B"] == 4000
    assert len(real) == sum(config.EXPECTED_PATIENTS.values())
