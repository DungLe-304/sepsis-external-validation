"""Phase 4 arm feature sets and the no_missing donor imputer (decisions 0018, 0022).

Feature sets
------------
``arm_features(arm)`` returns the model columns of each arm:

- ``default``: the Phase 3 set (191 columns, no ICULOS; decision 0006);
- ``no_missing``: default minus the 69 ``measurement`` columns and ``unit__micu`` /
  ``unit__sicu``, minus every column of the variables in ``drop_vars`` (variables never
  observed in the source, or with too few complete donor rows);
- ``vitals_only``: ``select_features(variables=VITALS)`` (111 columns);
- ``no_unit``: default minus the 3 unit flags;
- ``iculos``: default plus ICULOS.

Donor imputation (no_missing)
-----------------------------
A variable's *block* is ``v__last`` plus, for vitals, its 10 rolling columns. For each
(patient, variable) one *donor* row is drawn from the training rows whose block is
complete; the choice is a seeded hash of (seed, patient_id, variable), so it is constant
over the stay, independent of row order and of other patients, and uses no later rows.

Per row and window: (a) ``v__last`` NaN -> the whole block is copied from the donor;
(b) last observed, window empty -> the donor window is shifted so its mean equals the
patient's own last value; (c) one observation in the window -> shifted so its mean equals
that value; (d) >= 2 observations -> kept. Only filled values change: windows with >= 2
observations and observed ``__last`` values stay bit-identical. Filled min/max are
clipped to the donor pool's range and kept around the mean; a filled 6h window is clipped
into an observed 12h window, and a filled 12h window is widened to contain the 6h one.
Static columns with NaN get one-column donor blocks; the three scores are recomputed from
the imputed ``__last`` values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config
from src.features import ROLLING_STATS, SCORE_SOURCES, clinical_scores, feature_group, select_features

UNIT_FLAGS = ("unit__micu", "unit__sicu", "unit__unknown")
WINDOWS = (6, 12)
ARM_NAMES = ("default", "no_missing", "vitals_only", "no_unit", "iculos")
_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


# --- Feature sets ------------------------------------------------------------------
def _columns(columns: list[str] | None) -> list[str]:
    return list(columns) if columns is not None else pq.read_schema(config.FEATURES_PARQUET).names


def measurement_features(feats: list[str]) -> list[str]:
    """The measurement features of H2: the ``measurement`` group plus the MICU/SICU flags."""
    return [c for c in feats if feature_group(c) == "measurement" or c in UNIT_FLAGS]


def variable_of(col: str) -> str | None:
    """Measured variable a ``__last`` / measurement / rolling column belongs to, else None."""
    source, _, _ = col.rpartition("__")
    return source if source in config.MEASURED else None


def arm_features(arm: str, columns: list[str] | None = None, drop_vars: tuple[str, ...] = ()) -> list[str]:
    """Model columns of ``arm`` (see the module docstring), in features.parquet order."""
    cols = _columns(columns)
    default = select_features(cols)
    if arm == "default":
        return default
    if arm == "no_missing":
        drop = set(measurement_features(default))
        return [c for c in default if c not in drop and variable_of(c) not in set(drop_vars)]
    if arm == "vitals_only":
        return select_features(cols, variables=config.VITALS)
    if arm == "no_unit":
        return [c for c in default if c not in UNIT_FLAGS]
    if arm == "iculos":
        return select_features(cols, drop_groups=())
    raise ValueError(f"unknown arm {arm!r}")


# --- Blocks --------------------------------------------------------------------------
def _rolling(var: str, w: int) -> list[str]:
    return [f"{var}__{s}{w}h" for s in ROLLING_STATS]


def _blocks(feats: list[str]) -> dict[str, list[str]]:
    """Variable -> its block columns present in ``feats``; static NaN-able columns get
    one-column blocks. Scores are excluded (recomputed)."""
    blocks: dict[str, list[str]] = {}
    present = set(feats)
    for var in config.MEASURED:
        if f"{var}__last" not in present:
            continue
        cols = [f"{var}__last"]
        if var in config.VITALS:
            roll = [c for w in WINDOWS for c in _rolling(var, w)]
            n_present = len(set(roll) & present)
            if n_present == len(roll):
                cols += roll
            elif n_present:
                raise ValueError(f"{var}: incomplete rolling window columns")
        blocks[var] = cols
    for c in feats:
        if variable_of(c) is None and c not in SCORE_SOURCES and c != config.TIME_COL:
            blocks[c] = [c]
    return blocks


def _complete(X: np.ndarray, idx: list[int]) -> np.ndarray:
    """Rows where every column of the block is observed (vitals: >= 2 obs per window,
    because std is NaN below 2 observations)."""
    return ~np.isnan(X[:, idx]).any(axis=1)


def donor_pool_sizes(X: np.ndarray, feats: list[str]) -> dict[str, int]:
    """Number of complete donor rows per measured variable (0 = never observed)."""
    pos = {c: i for i, c in enumerate(feats)}
    out = {}
    for var, cols in _blocks(feats).items():
        if var in config.MEASURED:
            out[var] = int(_complete(X, [pos[c] for c in cols]).sum())
    return out


def vars_to_drop(X: np.ndarray, feats: list[str], min_pool: int | None = None) -> tuple[str, ...]:
    """Variables whose complete-donor pool is smaller than ``min_pool`` (default
    ``config.DONOR_POOL_MIN``); includes variables never observed in ``X``."""
    m = config.DONOR_POOL_MIN if min_pool is None else min_pool
    return tuple(v for v, n in donor_pool_sizes(X, feats).items() if n < m)


# --- Hashing -------------------------------------------------------------------------
def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15)) & _MASK64
        x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _MASK64
        x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _MASK64
        return x ^ (x >> np.uint64(31))


def _patient_hash(ids: np.ndarray) -> np.ndarray:
    return pd.util.hash_array(np.asarray(ids, dtype=object), hash_key="phase4donor00000",
                              categorize=False).astype(np.uint64)


def _var_key(name: str) -> np.uint64:
    return np.uint64(pd.util.hash_array(np.array([name], dtype=object), hash_key="phase4variable00")[0])


# --- Imputer -------------------------------------------------------------------------
@dataclass
class DonorImputer:
    """Joint donor imputation for the no_missing arm (decision 0022)."""

    seed: int = config.SEED
    feats: list[str] = field(default_factory=list)
    donors: dict[str, np.ndarray] = field(default_factory=dict)      # block -> (m, len(cols)) float32
    ranges: dict[str, np.ndarray] = field(default_factory=dict)      # block -> (2, len(cols)) min/max

    def fit(self, X: np.ndarray, meta: pd.DataFrame, feats: list[str]) -> "DonorImputer":
        """Store the complete donor rows of every block, from the given rows only."""
        self.feats = list(feats)
        pos = {c: i for i, c in enumerate(feats)}
        self.donors, self.ranges = {}, {}
        for name, cols in _blocks(feats).items():
            idx = [pos[c] for c in cols]
            pool = X[_complete(X, idx)][:, idx].astype(np.float32)
            if len(pool) == 0:
                raise ValueError(f"no complete donor rows for {name!r}; drop it from the arm first")
            self.donors[name] = pool
            self.ranges[name] = np.vstack([pool.min(axis=0), pool.max(axis=0)])
        return self

    def with_seed(self, seed: int) -> "DonorImputer":
        """The same donor pools with another imputation seed (scoring seeds 2027-2031)."""
        return DonorImputer(seed=seed, feats=self.feats, donors=self.donors, ranges=self.ranges)

    def donor_index(self, patient_ids: np.ndarray, name: str) -> np.ndarray:
        """Donor row per patient for block ``name``: a seeded hash of (seed, patient, block)."""
        key = _splitmix64(np.array([np.uint64(self.seed) ^ _var_key(name)], dtype=np.uint64))[0]
        h = _splitmix64(_patient_hash(patient_ids) ^ key)
        return (h % np.uint64(len(self.donors[name]))).astype(np.int64)

    def transform(self, X: np.ndarray, meta: pd.DataFrame, feats: list[str] | None = None) -> np.ndarray:
        """Imputed copy of X (float32). Only NaN-derived (filled) values change."""
        feats = self.feats if feats is None else list(feats)
        if feats != self.feats:
            raise ValueError("transform columns differ from the fitted columns")
        pos = {c: i for i, c in enumerate(feats)}
        out = np.array(X, dtype=np.float32, copy=True)
        codes, uniq = pd.factorize(meta["patient_id"].astype(str), sort=False)
        for name, cols in _blocks(feats).items():
            idx = [pos[c] for c in cols]
            D = self.donors[name][self.donor_index(uniq.to_numpy(), name)[codes]]   # (n, len(cols))
            last = X[:, idx[0]]
            never = np.isnan(last)
            out[np.ix_(never, idx)] = D[never]                                     # rule (a)
            if name in config.VITALS and len(idx) == 1 + 5 * len(WINDOWS):
                self._windows(X, out, D, idx, never, name)
        self._scores(out, pos)
        return out

    def _windows(self, X, out, D, idx, never, name) -> None:
        """Rules (b)/(c), clipping, and cross-window consistency for one vital."""
        lo, hi = self.ranges[name]
        filled = {}
        for wi, _ in enumerate(WINDOWS):
            j = 1 + 5 * wi                                   # block offset: mean, min, max, std, slope
            c_mean, c_min, c_max, c_std, c_slope = (idx[j + s] for s in range(5))
            mean, std = X[:, c_mean], X[:, c_std]
            fill = ~never & np.isnan(std)                    # < 2 observations in the window
            target = np.where(np.isnan(mean), X[:, idx[0]], mean)[fill]   # (b) own last, (c) the obs
            delta = target - D[fill, j]
            new_min = np.clip(D[fill, j + 1] + delta, lo[j + 1], hi[j + 1])
            new_max = np.clip(D[fill, j + 2] + delta, lo[j + 2], hi[j + 2])
            out[fill, c_mean] = target
            out[fill, c_min] = np.minimum(new_min, target)
            out[fill, c_max] = np.maximum(new_max, target)
            out[fill, c_std] = D[fill, j + 3]
            out[fill, c_slope] = D[fill, j + 4]
            filled[wi] = fill
        # Cross-window order min12 <= min6 <= max6 <= max12, adjusting filled windows only.
        mn6, mx6, mn12, mx12 = idx[2], idx[3], idx[7], idx[8]
        only6 = filled[0] & ~filled[1]                       # observed 12h: clip the filled 6h
        out[only6, mn6] = np.clip(out[only6, mn6], out[only6, mn12], out[only6, mx12])
        out[only6, mx6] = np.clip(out[only6, mx6], out[only6, mn12], out[only6, mx12])
        f12 = filled[1]                                      # filled 12h: widen it
        out[f12, mn12] = np.minimum(out[f12, mn12], out[f12, mn6])
        out[f12, mx12] = np.maximum(out[f12, mx12], out[f12, mx6])

    @staticmethod
    def _scores(out: np.ndarray, pos: dict[str, int]) -> None:
        """Recompute the scores present in the columns from the imputed ``__last`` values."""
        wanted = [c for c in SCORE_SOURCES if c in pos]
        if not wanted:
            return
        nan = np.full(len(out), np.nan, np.float32)      # a dropped variable counts as not met
        last = pd.DataFrame({f"{v}__last": out[:, pos[f"{v}__last"]] if f"{v}__last" in pos else nan
                             for v in ("Temp", "HR", "Resp", "SBP", "PaCO2", "WBC")})
        scores = clinical_scores(last)
        for c in wanted:
            out[:, pos[c]] = scores[c].to_numpy(np.float32)

    # --- persistence ---
    def to_file(self, path: Path) -> None:
        arrays = {f"donor::{k}": v for k, v in self.donors.items()}
        arrays |= {f"range::{k}": v for k, v in self.ranges.items()}
        np.savez(path, seed=np.int64(self.seed), feats=np.array(self.feats, dtype=object), **arrays)

    @classmethod
    def from_file(cls, path: Path) -> "DonorImputer":
        z = np.load(path, allow_pickle=True)
        donors = {k.split("::", 1)[1]: z[k] for k in z.files if k.startswith("donor::")}
        ranges = {k.split("::", 1)[1]: z[k] for k in z.files if k.startswith("range::")}
        return cls(seed=int(z["seed"]), feats=list(z["feats"]), donors=donors, ranges=ranges)


def imputer_prep(seed: int = config.SEED, feats: list[str] | None = None):
    """``cv_oof`` prep callback: fit a DonorImputer on the fit rows, return its transform."""
    def prep(X_fit: np.ndarray, meta_fit: pd.DataFrame):
        imp = DonorImputer(seed=seed).fit(X_fit, meta_fit, feats)
        return lambda Xp, mp: imp.transform(Xp, mp)
    return prep


# --- Detectability ---------------------------------------------------------------------
def missingness_detectability(X_imp: np.ndarray, X_raw: np.ndarray, feats: list[str],
                              train: np.ndarray, evaluate: np.ndarray,
                              max_rows: int = 200_000, seed: int = config.SEED) -> pd.DataFrame:
    """How well a small LightGBM predicts, from the imputed features, that a value was
    imputed: per variable, target ``last_never`` (rule a) and, for vitals, ``win6_sparse``
    (< 2 observations in the 6h window). Columns: variable, target, auroc, n_pos_eval."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    pos = {c: i for i, c in enumerate(feats)}
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(train)
    if len(tr) > max_rows:
        tr = np.sort(rng.choice(tr, size=max_rows, replace=False))
    ev = np.flatnonzero(evaluate)
    rows = []
    for var in config.MEASURED:
        if f"{var}__last" not in pos:
            continue
        targets = {"last_never": np.isnan(X_raw[:, pos[f"{var}__last"]])}
        if var in config.VITALS:
            targets["win6_sparse"] = np.isnan(X_raw[:, pos[f"{var}__std6h"]])
        for name, y in targets.items():
            ytr, yev = y[tr], y[ev]
            auc = np.nan
            if 0 < ytr.sum() < len(ytr) and 0 < yev.sum() < len(yev):
                clf = lgb.LGBMClassifier(**config.DETECT_PARAMS, learning_rate=0.1, random_state=seed,
                                         n_jobs=config.LGBM_THREADS, verbose=-1, deterministic=True,
                                         force_row_wise=True)
                clf.fit(X_imp[tr], ytr)
                auc = float(roc_auc_score(yev, clf.predict_proba(X_imp[ev])[:, 1]))
            rows.append({"variable": var, "target": name, "auroc": auc, "n_pos_eval": int(yev.sum())})
    return pd.DataFrame(rows)
