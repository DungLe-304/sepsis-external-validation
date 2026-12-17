"""Phase 4 focused SHAP explanation on the 80% splits (decision 0023). Post-Phase 3.

Exact TreeSHAP from LightGBM (``pred_contrib=True``, log-odds scale), summed by group.

- **Out-of-fold rule:** on its own hospital, each patient is explained by the CV fold
  model that did not see it. The 5 fold models of the frozen Phase 3 config are refitted
  and must reproduce the saved ``oof_lgbm_{h}.parquet`` scores. Target-hospital analyses
  use the frozen Phase 3 models, which never saw those patients.
- **Patient averaging:** SHAP is averaged over the relevant rows within each patient
  first, then across patients, so every patient counts once.
- **A→B:** A model on B-80% septic patients, rows with ICULOS − onset in [−12, 3];
  missed vs detected at τ_A, split into early-septic (excluded from S2) and later.
- **B→A:** B model on A-80% non-septic patients, alerted vs not alerted at τ_B; compared
  with B's OOF fold models on B-80% non-septic patients.
- **Global:** mean |SHAP| ranking per source model (OOF, own 80%) → ``p4_shap_top_features.csv``
  (input to the H2 verdict in ``src.explore``).

Caveats (also in the report): LightGBM routes NaN in ``__last`` down a learned default
branch and SHAP credits that to the ``__last`` feature, so the measurement group's share
understates the role of missingness; SHAP describes the model, not causes.

Run: ``python -m src.explain [--dev]``
"""
from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.arms import UNIT_FLAGS, measurement_features
from src.evaluate import MetricEngine
from src.explore import local_oof, phase3_record, target_design
from src.features import feature_group
from src.final_eval import S2_MIN_ROWS, _check_model_file, _threshold, cohort_mask
from src.guards import check_phase3_untouched, phase4_dirs
from src.plots import GRID, TEXT_MUTED, apply_style
from src.train import CV_FOLDS, DEV_CV_FOLDS, _log, cv_oof, output_dirs

WINDOW = (-12, 3)                         # ICULOS − onset, A→B analysis rows
GROUPS = ("last", "measurement", "unit", "rolling", "static", "score")
OOF_ATOL = 1e-6
CHUNK_ROWS = 100_000


def group_of(feature: str) -> str:
    """SHAP group: the Phase 2 feature group, with the ICU-unit flags (unit__micu,
    unit__sicu) as their own "unit" group; ``unit__unknown`` stays in "measurement"."""
    if feature in UNIT_FLAGS and feature != "unit__unknown":
        return "unit"
    return feature_group(feature)


# --- SHAP -------------------------------------------------------------------------------
def shap_values(model, X: np.ndarray) -> np.ndarray:
    """(rows, features + 1) contributions on the log-odds scale; last column = bias.
    ``model``: a ``lgb.Booster`` or a fitted ``LGBMClassifier`` (its best iteration)."""
    if isinstance(model, lgb.Booster):
        return model.predict(X, pred_contrib=True)
    return model.booster_.predict(X, pred_contrib=True, num_iteration=model.best_iteration_)


def patient_mean_shap(meta: pd.DataFrame, rows: np.ndarray, explain, feats: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(mean SHAP, mean |SHAP|) per patient over the selected rows (index = patient_id,
    columns = features + "bias"). ``explain(row_index) -> contributions`` is called in
    chunks so the full row x feature matrix is never held at once."""
    idx = np.flatnonzero(rows)
    codes, ids = pd.factorize(meta["patient_id"].astype(str).to_numpy()[idx], sort=False)
    n, p = len(ids), len(feats) + 1
    s, a = np.zeros((n, p)), np.zeros((n, p))
    for start in range(0, len(idx), CHUNK_ROWS):
        sl = slice(start, start + CHUNK_ROWS)
        c = explain(idx[sl])
        s += pd.DataFrame(c).groupby(codes[sl]).sum().reindex(range(n), fill_value=0).to_numpy()
        a += pd.DataFrame(np.abs(c)).groupby(codes[sl]).sum().reindex(range(n), fill_value=0).to_numpy()
    cnt = np.bincount(codes, minlength=n)[:, None]
    cols = [*feats, "bias"]
    return (pd.DataFrame(s / cnt, index=pd.Index(ids, name="patient_id"), columns=cols),
            pd.DataFrame(a / cnt, index=pd.Index(ids, name="patient_id"), columns=cols))


def missed_vs_detected(meta: pd.DataFrame, scores: np.ndarray, tau: float) -> pd.Series:
    """Per septic patient: True if detected (an alert in the utility window), as in
    ``patient_sensitivity``."""
    e = MetricEngine(meta, scores, tau, True)
    return pd.Series(e.detected[e.septic], index=e.patient_ids[e.septic], name="detected")


def alerted(meta: pd.DataFrame, scores: np.ndarray, tau: float) -> pd.Series:
    """Per patient: True if any row alerts at τ."""
    return (pd.Series(np.asarray(scores) >= tau).groupby(meta["patient_id"].astype(str).to_numpy(), sort=False)
            .any().rename("alerted"))


# --- Models ----------------------------------------------------------------------------
def own_design(h: str, dev: bool) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    rec = phase3_record("lgbm", h, dev)
    X, meta = target_design(h, dev, rec["features"])
    return X, meta, rec["features"]


def oof_fold_models(h: str, dev: bool, X: np.ndarray, meta: pd.DataFrame) -> list:
    """Refit the frozen Phase 3 LightGBM config's CV fold models; their OOF scores must
    equal the saved Phase 3 OOF (else raise)."""
    rec = phase3_record("lgbm", h, dev)
    folds = DEV_CV_FOLDS if dev else CV_FOLDS
    oof, _, _, models = cv_oof("lgbm", rec["params"], X, meta, folds, return_models=True)
    saved = local_oof("lgbm", h, meta, dev)
    dev_max = float(np.nanmax(np.abs(oof - saved)))
    if not dev_max <= OOF_ATOL:
        raise RuntimeError(f"refitted fold models of lgbm_{h} do not reproduce the saved OOF "
                           f"(max |diff| {dev_max:.2e})")
    return models


def oof_explainer(models: list, X: np.ndarray, meta: pd.DataFrame, dev: bool):
    """explain(row_index): each row by the fold model that held its fold out."""
    folds = DEV_CV_FOLDS if dev else CV_FOLDS
    fold = meta["fold"].to_numpy()

    def explain(idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx), X.shape[1] + 1))
        for k, m in zip(folds, models):
            sel = fold[idx] == k
            if sel.any():
                out[sel] = shap_values(m, X[idx[sel]])
        return out
    return explain


def frozen_booster(h: str, dev: bool) -> lgb.Booster:
    rec = phase3_record("lgbm", h, dev)
    d = output_dirs(dev)["models"]
    _check_model_file("lgbm", h, rec, d)
    return lgb.Booster(model_file=str(d / f"lgbm_{h}.txt"))


# --- Tables ------------------------------------------------------------------------------
def summarise(means: pd.DataFrame, abs_means: pd.DataFrame, members: dict[str, pd.Series], labels: dict,
              feats: list[str]) -> pd.DataFrame:
    """Long table: per subgroup, group- and feature-level mean SHAP and mean |SHAP|
    across patients (patients weighted equally)."""
    groups = pd.Series({f: group_of(f) for f in feats})
    rows = []
    for name, mask in members.items():
        ids = mask[mask.astype(bool)].index
        m, a = means.loc[means.index.intersection(ids)], abs_means.loc[abs_means.index.intersection(ids)]
        n = len(m)
        gm = m[feats].T.groupby(groups).sum().T.mean() if n else pd.Series(dtype=float)
        ga = a[feats].T.groupby(groups).sum().T.mean() if n else pd.Series(dtype=float)
        for g in GROUPS:
            rows.append({**labels, "subgroup": name, "level": "group", "name": g, "n_patients": n,
                         "mean_shap": gm.get(g, np.nan), "mean_abs_shap": ga.get(g, np.nan)})
        for f in feats:
            rows.append({**labels, "subgroup": name, "level": "feature", "name": f, "group": group_of(f),
                         "n_patients": n, "mean_shap": m[f].mean() if n else np.nan,
                         "mean_abs_shap": a[f].mean() if n else np.nan})
    return pd.DataFrame(rows)


def a2b(dev: bool) -> pd.DataFrame:
    """A model on B-80% septic patients, rows in the onset window; missed vs detected."""
    rec = phase3_record("lgbm", "A", dev)
    X, meta = target_design("B", dev, rec["features"])
    booster = frozen_booster("A", dev)
    s = booster.predict(X).astype(np.float32)
    det = missed_vs_detected(meta, s, _threshold(rec))
    early = pd.Series(~cohort_mask(meta, "S2"), index=meta.index).groupby(
        meta["patient_id"].astype(str).to_numpy(), sort=False).any()
    dt = meta[config.TIME_COL].to_numpy(float) - meta["onset_iculos"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        rows = meta["septic_patient"].to_numpy(bool) & (dt >= WINDOW[0]) & (dt <= WINDOW[1])
    means, absm = patient_mean_shap(meta, rows, lambda i: shap_values(booster, X[i]), rec["features"])
    det = det.reindex(means.index)
    early = early.reindex(means.index)
    members = {}
    for timing, sel in (("all", pd.Series(True, index=means.index)), ("early", early), ("later", ~early)):
        members[f"missed|{timing}"] = ~det & sel
        members[f"detected|{timing}"] = det & sel
    out = summarise(means, absm, members, {"direction": "A->B", "model": "lgbm_A", "cohort": "B80 septic"},
                    rec["features"])
    out[["outcome", "timing"]] = out["subgroup"].str.split("|", expand=True)
    return out


def b2a(dev: bool, own: tuple[np.ndarray, pd.DataFrame, list]) -> pd.DataFrame:
    """B model on A-80% non-septic patients (alerted vs not) and B's OOF fold models on
    B-80% non-septic patients."""
    rec = phase3_record("lgbm", "B", dev)
    tau = _threshold(rec)
    X, meta = target_design("A", dev, rec["features"])
    booster = frozen_booster("B", dev)
    s = booster.predict(X).astype(np.float32)
    non = ~meta["septic_patient"].to_numpy(bool)
    means, absm = patient_mean_shap(meta, non, lambda i: shap_values(booster, X[i]), rec["features"])
    al = alerted(meta, s, tau).reindex(means.index)
    parts = [summarise(means, absm, {"alerted": al, "not_alerted": ~al,
                                               "all": pd.Series(True, index=means.index)},
                       {"direction": "B->A", "model": "lgbm_B", "cohort": "A80 non-septic (imported)"},
                       rec["features"])]
    Xb, mb, models = own
    non_b = ~mb["septic_patient"].to_numpy(bool)
    sb = local_oof("lgbm", "B", mb, dev)
    means, absm = patient_mean_shap(mb, non_b, oof_explainer(models, Xb, mb, dev), rec["features"])
    al = alerted(mb, sb, tau).reindex(means.index)
    parts.append(summarise(means, absm, {"alerted": al, "not_alerted": ~al,
                                                   "all": pd.Series(True, index=means.index)},
                           {"direction": "B->A", "model": "lgbm_B OOF folds", "cohort": "B80 non-septic (own)"},
                           rec["features"]))
    return pd.concat(parts, ignore_index=True)


def top_features(h: str, dev: bool, own: tuple[np.ndarray, pd.DataFrame, list]) -> pd.DataFrame:
    """Mean |SHAP| per feature for source model h on its own 80%, out of fold, every
    patient once. All features, ranked."""
    X, meta, models = own
    feats = phase3_record("lgbm", h, dev)["features"]
    _, absm = patient_mean_shap(meta, np.ones(len(meta), bool), oof_explainer(models, X, meta, dev), feats)
    meas = set(measurement_features(feats))
    t = absm[feats].mean().rename("mean_abs_shap").rename_axis("feature").reset_index()
    t = t.assign(source=h, group=t["feature"].map(group_of), is_measurement=t["feature"].isin(meas),
                 n_patients=len(absm)).sort_values("mean_abs_shap", ascending=False)
    return t.assign(rank=np.arange(1, len(t) + 1))


# --- Figures -------------------------------------------------------------------------------
def _caption(fig, text: str) -> None:
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=7, color=TEXT_MUTED, wrap=True)


def plot_top_features(top: pd.DataFrame, k: int = 15) -> plt.Figure:
    """Dumbbell: mean |SHAP| of the union of each model's top-k features, A vs B model."""
    apply_style()
    piv = top.pivot(index="feature", columns="source", values="mean_abs_shap")
    keep = set().union(*(top[top.source == h].nsmallest(k, "rank")["feature"] for h in ("A", "B")))
    piv = piv.loc[sorted(keep, key=lambda f: piv.loc[f].max())]
    meas = set(top.loc[top.is_measurement, "feature"])
    y = np.arange(len(piv))
    fig, ax = plt.subplots(figsize=(6.2, 0.22 * len(piv) + 1.4))
    for yi, (a, b) in zip(y, piv[["A", "B"]].to_numpy()):
        ax.plot([a, b], [yi, yi], color=GRID, lw=2, zorder=1)
    for h, marker in (("A", "o"), ("B", "s")):
        ax.scatter(piv[h], y, s=26, marker=marker, color=config.HOSPITAL_COLORS[h], edgecolor="white",
                   linewidth=1, zorder=3, label=f"Hospital {h} model (out of fold, own 80%)")
    ax.set_yticks(y, [f"{f} *" if f in meas else f for f in piv.index])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP| per patient (log-odds)")
    ax.set_title(f"Union of each model's top {k} features by mean |SHAP| ({len(piv)} features)", pad=22)
    ax.legend(loc="lower right", fontsize=7)
    _caption(fig, "* measurement feature (time since / count of measurements, unit flags). "
                  "explore80: 80% splits only, post-Phase 3. SHAP describes the model, not causes.")
    return fig


def _group_dots(ax, tab: pd.DataFrame, series: list[tuple[str, str, str, bool]], title: str) -> None:
    g = tab[tab.level == "group"]
    y = np.arange(len(GROUPS))
    off = np.linspace(-0.22, 0.22, len(series))
    ax.axvline(0, color=TEXT_MUTED, lw=0.8, ls="--")
    for (sub, label, color, filled), o in zip(series, off):
        r = g[g.subgroup == sub].set_index("name").reindex(GROUPS)
        n = int(r["n_patients"].iloc[0]) if len(r) and r["n_patients"].notna().any() else 0
        ax.scatter(r["mean_shap"], y + o, s=30, color=color if filled else "white", edgecolor=color,
                   linewidth=1.4, zorder=3, label=f"{label} (n = {n:,})")
    ax.set_yticks(y, GROUPS)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean SHAP per patient (log-odds; > 0 pushes risk up)")
    ax.set_title(title, pad=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)   # outside: never covers a dot


def plot_a2b(tab: pd.DataFrame) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    t = tab[tab.subgroup.isin(["missed|all", "detected|all", "missed|early", "missed|later"])]
    c = config.HOSPITAL_COLORS["A"]
    _group_dots(ax, t, [("detected|all", "Detected", c, True), ("missed|all", "Missed", c, False),
                        ("missed|early", "Missed, early-septic", TEXT_MUTED, True),
                        ("missed|later", "Missed, later", TEXT_MUTED, False)],
                "A→B: hospital A model on B septic patients, onset window")
    _caption(fig, "Rows with ICULOS − onset in [−12, 3] h; detection at A's threshold. Post-Phase 3; "
                  "NaN routing is credited to __last features, so 'measurement' understates missingness.")
    return fig


def plot_b2a(tab: pd.DataFrame) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    imp = tab[tab.cohort.str.startswith("A80")]
    own = tab[tab.cohort.str.startswith("B80")]
    t = pd.concat([imp.assign(subgroup="imp_" + imp.subgroup), own.assign(subgroup="own_" + own.subgroup)])
    cb = config.HOSPITAL_COLORS["B"]
    _group_dots(ax, t, [("imp_alerted", "A non-septic, alerted", cb, True),
                        ("imp_not_alerted", "A non-septic, not alerted", cb, False),
                        ("own_alerted", "B non-septic (own, OOF), alerted", TEXT_MUTED, True),
                        ("own_not_alerted", "B non-septic (own, OOF), not alerted", TEXT_MUTED, False)],
                "B→A: hospital B model on non-septic patients")
    _caption(fig, "Alerted = any hour at or above B's threshold. Post-Phase 3 analysis on the 80% splits; "
                  "SHAP describes the model, not causes.")
    return fig


# --- Main ------------------------------------------------------------------------------------
def run(dev: bool = False) -> dict[str, pd.DataFrame]:
    t0 = time.perf_counter()
    check_phase3_untouched()
    dirs = phase4_dirs(dev)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    own = {}
    for h in ("A", "B"):
        X, meta, _ = own_design(h, dev)
        own[h] = (X, meta, oof_fold_models(h, dev, X, meta))
        _log(f"OOF fold models of lgbm_{h} refitted; saved OOF reproduced", t0)
    top = pd.concat([top_features(h, dev, own[h]) for h in ("A", "B")], ignore_index=True)
    _log("global SHAP ranking done", t0)
    t_a2b = a2b(dev)
    _log("A->B SHAP done", t0)
    t_b2a = b2a(dev, own["B"])
    _log("B->A SHAP done", t0)
    tables = {"p4_shap_top_features": top, "p4_shap_a2b": t_a2b, "p4_shap_b2a": t_b2a}
    for name, df in tables.items():
        df.assign(stage="explore80", post_phase3=True).to_csv(dirs["tables"] / f"{name}.csv", index=False)
    for name, fig in (("shap_top_features", plot_top_features(top)), ("shap_a2b", plot_a2b(t_a2b)),
                      ("shap_b2a", plot_b2a(t_b2a))):
        fig.savefig(dirs["figures"] / f"{name}.png", dpi=config.FIG_DPI, bbox_inches="tight")
        plt.close(fig)
    check_phase3_untouched()
    _log(f"wrote 3 tables and 3 figures under {dirs['tables'].parent}", t0)
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 4 SHAP explanation on the 80% splits (post-Phase 3).")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args(argv)
    run(args.dev)


if __name__ == "__main__":
    main()
