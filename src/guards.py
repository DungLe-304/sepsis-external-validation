"""Phase 4 guards (decision 0020).

- **Phase 3 manifest:** the sha256 of every Phase 3 artifact (frozen records, tables,
  model files and saved predictions). Every Phase 4 runner checks it at start and end,
  so a Phase 4 run cannot silently change or add a Phase 3 file.
- **No test patients:** every Phase 4 module except ``src/phase4_eval.py`` calls
  :func:`assert_no_test_patients` on what it loads.
- **Output folders:** :func:`phase4_dirs` gives the Phase 4 locations, derived from
  ``config`` at call time (so tests can redirect them).

Run ``python -m src.guards --write`` once to (re)write the manifest, e.g. on a new
machine after regenerating Phase 3.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src import config


def phase4_dirs(dev: bool) -> dict[str, Path]:
    """Where Phase 4 frozen records, tables, figures, model files and predictions go."""
    res = config.P4_RESULTS_DIR / "dev" if dev else config.P4_RESULTS_DIR
    models = config.MODELS_DIR / "phase4"
    preds = config.PREDICTIONS_DIR / "phase4"
    return {"frozen": res / "frozen", "tables": res / "tables", "figures": res / "figures",
            "models": models / "dev" if dev else models, "predictions": preds / "dev" if dev else preds}


def manifest_path() -> Path:
    return config.P4_RESULTS_DIR / config.PHASE3_MANIFEST_NAME


def _phase3_files() -> list[Path]:
    """Phase 3 artifacts: everything directly in the frozen and tables folders, plus the
    top-level model files and saved predictions (dev and phase4 subfolders excluded)."""
    files: list[Path] = []
    for d in (config.FROZEN_DIR, config.TABLES_DIR):
        files += [p for p in d.iterdir() if p.is_file()] if d.exists() else []
    if config.MODELS_DIR.exists():
        files += [p for p in config.MODELS_DIR.iterdir() if p.is_file() and p.suffix in (".txt", ".joblib")]
    if config.PREDICTIONS_DIR.exists():
        files += [p for p in config.PREDICTIONS_DIR.iterdir() if p.is_file() and p.suffix == ".parquet"]
    return sorted(files)


def _key(p: Path) -> str:
    try:
        return p.relative_to(config.ROOT).as_posix()
    except ValueError:    # tests: project root redirected to a temporary folder
        return p.as_posix()


def phase3_manifest() -> dict[str, str]:
    """sha256 of every Phase 3 artifact, keyed by path relative to the project root."""
    from src.train import file_sha256

    return {_key(p): file_sha256(p) for p in _phase3_files()}


def write_manifest(path: Path | None = None) -> Path:
    path = path or manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(phase3_manifest(), indent=2, sort_keys=True) + "\n")
    return path


def check_phase3_untouched(path: Path | None = None, committed_only: bool = False) -> None:
    """Raise ``RuntimeError`` naming every Phase 3 artifact that changed, disappeared or
    was added since the manifest was written.

    ``committed_only``: check the frozen records and tables but not the gitignored model
    files and predictions, which a fresh clone does not have. Only for scripts that read
    nothing but committed tables; training and evaluation runners use the full check.
    """
    path = path or manifest_path()
    if not path.exists():
        raise RuntimeError(f"Phase 3 manifest missing: {path} (run python -m src.guards --write)")
    saved = json.loads(path.read_text())
    now = phase3_manifest()
    if committed_only:
        keep = tuple(f"{_key(d)}/" for d in (config.FROZEN_DIR, config.TABLES_DIR))
        saved, now = ({k: v for k, v in m.items() if k.startswith(keep)} for m in (saved, now))
    changed = sorted(k for k in saved.keys() & now.keys() if saved[k] != now[k])
    missing = sorted(saved.keys() - now.keys())
    added = sorted(now.keys() - saved.keys())
    if changed or missing or added:
        raise RuntimeError(f"Phase 3 artifacts differ from the manifest: changed={changed}, "
                           f"missing={missing}, added={added}")


def heldout_test_ids(splits: pd.DataFrame | None = None) -> set[str]:
    sp = pd.read_parquet(config.SPLITS_PARQUET) if splits is None else splits
    return set(sp.loc[sp["split"] == "test", "patient_id"].astype(str))


def assert_no_test_patients(meta: pd.DataFrame, splits: pd.DataFrame | None = None) -> None:
    """Raise ``RuntimeError`` if any ``split == "test"`` patient is in ``meta``."""
    bad = set(meta["patient_id"].astype(str)) & heldout_test_ids(splits)
    if bad:
        raise RuntimeError(f"{len(bad)} test20 patient(s) reached a Phase 4 module that must "
                           "never load them (decision 0020)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write or check the Phase 3 artifact manifest.")
    parser.add_argument("--write", action="store_true", help="(re)write the manifest")
    args = parser.parse_args(argv)
    if args.write:
        print(f"Wrote {write_manifest()}")
    else:
        check_phase3_untouched()
        print("Phase 3 artifacts match the manifest.")


if __name__ == "__main__":
    main()
