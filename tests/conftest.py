"""Shared fixtures: a small synthetic project (features.parquet + splits.parquet) with
every output path redirected to a temporary folder (Phase 3 Tasks 6-7)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.splits import make_splits

SYNTH_FEATURES = ["HR__last", "HR__hours_since", "Temp__last", "EtCO2__last",
                  "score__sirs", "score__qsofa_partial", "Age"]


def write_synthetic_project(root: Path, n_per_hospital: int = 150, seed: int = 0) -> tuple[Path, Path]:
    """Two hospitals; label signal in HR__last; EtCO2 never measured in A.
    Some records start late (ICULOS 30) and some septic patients are positive at entry."""
    rng = np.random.default_rng(seed)
    parts, patients = [], []
    for hospital in ("A", "B"):
        for i in range(n_per_hospital):
            pid = f"{hospital.lower()}{i:05d}"
            length = int(rng.integers(10, 31))
            start = 30 if i % 7 == 0 else 1
            septic = rng.random() < 0.3
            label = np.zeros(length, dtype=np.int8)
            onset = np.nan
            if septic:
                first = 0 if i % 11 == 0 else int(rng.integers(0, length))
                label[first:] = 1
                onset = start + first + config.LABEL_SHIFT_HOURS
            iculos = np.arange(start, start + length)
            hr = 80 + 20 * label + rng.normal(0, 8, length)
            hr[rng.random(length) < 0.1] = np.nan
            frame = pd.DataFrame({
                "patient_id": pid, "hospital": hospital,
                "hour": np.arange(length, dtype=np.int16), config.TIME_COL: iculos.astype(np.int16),
                config.LABEL_COL: label, "septic_patient": septic,
                "onset_iculos": np.float32(onset), "positive_at_entry": bool(label[0] == 1),
                "HR__last": hr, "HR__hours_since": rng.integers(0, 3, length).astype(float),
                "Temp__last": 37 + rng.normal(0, 0.5, length),
                "EtCO2__last": np.nan if hospital == "A" else 35 + rng.normal(0, 3, length),
                "score__sirs": (np.nan_to_num(hr) > 95).astype(float) + rng.integers(0, 2, length),
                "score__qsofa_partial": rng.integers(0, 3, length).astype(float),
                "Age": float(rng.integers(20, 90)),
            })
            parts.append(frame)
            patients.append({"patient_id": pid, "hospital": hospital, "septic_patient": septic})
    feats = pd.concat(parts, ignore_index=True)
    for col in SYNTH_FEATURES:
        feats[col] = feats[col].astype(np.float32)
    feats["patient_id"] = feats["patient_id"].astype("category")
    feats["hospital"] = feats["hospital"].astype("category")
    features_path, splits_path = root / "features.parquet", root / "splits.parquet"
    feats.to_parquet(features_path, index=False)
    make_splits(pd.DataFrame(patients)).to_parquet(splits_path, index=False)
    return features_path, splits_path


def patch_config(mp: pytest.MonkeyPatch, root: Path) -> None:
    """Point every data/output path at ``root`` and use a tiny tuning grid."""
    mp.setattr(config, "FEATURES_PARQUET", root / "features.parquet")
    mp.setattr(config, "SPLITS_PARQUET", root / "splits.parquet")
    mp.setattr(config, "PREDICTIONS_DIR", root / "predictions")
    mp.setattr(config, "MODELS_DIR", root / "models")
    mp.setattr(config, "FROZEN_DIR", root / "results" / "frozen")
    mp.setattr(config, "TABLES_DIR", root / "results" / "tables")
    mp.setattr(config, "DEV_DIR", root / "results" / "dev")
    mp.setattr(config, "P4_RESULTS_DIR", root / "results" / "phase4")
    mp.setattr(config, "LGBM_GRID", {"num_leaves": [4, 8], "min_child_samples": [5],
                                     "colsample_bytree": [1.0], "reg_lambda": [0.0]})
    mp.setattr(config, "LGBM_N_CONFIGS", 2)
    mp.setattr(config, "MAX_TREES", 40)
    mp.setattr(config, "ES_ROUNDS", 5)
    mp.setattr(config, "LR_C_GRID", (0.1, 1.0))


@pytest.fixture
def synthetic_project(tmp_path, monkeypatch):
    """Synthetic data plus config redirected to tmp_path and a tiny tuning grid."""
    write_synthetic_project(tmp_path)
    patch_config(monkeypatch, tmp_path)
    return tmp_path


@pytest.fixture(scope="session")
def _frozen_template(tmp_path_factory) -> Path:
    """Synthetic project with all 4 models x 2 hospitals frozen, in normal and dev mode.
    Built once per session; tests get a copy (``frozen_project``)."""
    from src.models import MODEL_NAMES
    from src.train import tune_and_freeze

    root = tmp_path_factory.mktemp("frozen_template")
    write_synthetic_project(root)
    with pytest.MonkeyPatch.context() as mp:
        patch_config(mp, root)
        for dev in (False, True):
            for hospital in ("A", "B"):
                for model in MODEL_NAMES:
                    tune_and_freeze(model, hospital, dev=dev)
    return root


@pytest.fixture
def frozen_project(_frozen_template, tmp_path, monkeypatch):
    """A private copy of the frozen synthetic project, with config pointed at it."""
    import shutil

    root = tmp_path / "project"
    shutil.copytree(_frozen_template, root)
    patch_config(monkeypatch, root)
    return root
