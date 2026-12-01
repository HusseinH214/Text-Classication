"""Grid search with cross-validation on the training data only. The test set is never scored.

Run from the repo root (about 25 minutes on the full data):
    python -m src.tune
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_score

from src import config
from src.data import load_csv, prepare
from src.model import build_pipeline

# Every combination of these values is scored, per model.
SEARCH_SPACE = {
    "logreg": {
        "features": ["word", "word_char"],
        "sublinear_tf": [False, True],
        "C": [1.0, 3.0, 10.0, 30.0],
    },
    "linear_svc": {
        "features": ["word", "word_char"],
        "sublinear_tf": [False, True],
        "C": [0.1, 0.3, 1.0],
    },
}


def run_search(
    X: pd.Series, y: pd.Series, search_space: dict, n_splits: int = config.CV_FOLDS
) -> list[dict]:
    """Cross-validate every combination; return results sorted best first."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    results = []
    for name, grid in search_space.items():
        for params in ParameterGrid(grid):
            start = time.perf_counter()
            scores = cross_val_score(
                build_pipeline(name, **params),
                X,
                y,
                cv=cv,
                scoring="f1_macro",
                n_jobs=config.TUNE_N_JOBS,
            )
            result = {
                "model": name,
                **params,
                "cv_macro_f1": round(float(scores.mean()), 4),
                "cv_std": round(float(scores.std()), 4),
                "seconds": round(time.perf_counter() - start, 1),
            }
            results.append(result)
            print(
                f"{name:>10}  {params}  macro-F1 {result['cv_macro_f1']:.4f}"
                f" ± {result['cv_std']:.4f}  ({result['seconds']}s)",
                flush=True,
            )
    return sorted(results, key=lambda r: r["cv_macro_f1"], reverse=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune models with cross-validation.")
    parser.add_argument("--data", type=Path, default=config.TRAIN_CSV)
    parser.add_argument(
        "--test", type=Path, default=config.TEST_CSV, help="only used to remove overlap"
    )
    parser.add_argument("--out", type=Path, default=config.TUNING_PATH)
    args = parser.parse_args(argv)

    train, _ = prepare(load_csv(args.data), load_csv(args.test))
    X, y = train[config.TEXT_COL], train[config.LABEL_COL]
    results = run_search(X, y, SEARCH_SPACE)

    best_per_model = {}
    for r in results:
        best_per_model.setdefault(r["model"], r)
    summary = {
        "scoring": "f1_macro",
        "cv_folds": config.CV_FOLDS,
        "seed": config.SEED,
        "n_train": len(train),
        "best": results[0],
        "best_per_model": best_per_model,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nBest: {results[0]}")
    print(f"Wrote {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()