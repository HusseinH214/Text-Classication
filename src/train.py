"""Train and compare all candidate models, save the selected one, write metrics.json.

Run from the repo root:
    python -m src.train --data tests/fixtures/sample.csv
    python -m src.train --data data/Corona_NLP_train.csv --test data/Corona_NLP_test.csv
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.data import dedupe, drop_empty_text, load_csv, prepare, select_columns
from src.evaluate import evaluate
from src.model import CLASSIFIERS, build_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare sentiment models.")
    parser.add_argument("--data", type=Path, required=True, help="training CSV")
    parser.add_argument(
        "--test", type=Path, default=None, help="test CSV (default: hold out part of --data)"
    )
    parser.add_argument("--model-path", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--metrics-path", type=Path, default=config.METRICS_PATH)
    return parser.parse_args(argv)


def split_data(
    data_path: Path, test_path: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (train, eval, eval_set_name)."""
    data = load_csv(data_path)
    if test_path is not None:
        train, test = prepare(data, load_csv(test_path))
        return train, test, "test"
    data = dedupe(drop_empty_text(select_columns(data)))
    train, holdout = train_test_split(
        data,
        test_size=config.VAL_SIZE,
        stratify=data[config.LABEL_COL],
        random_state=config.SEED,
    )
    return train, holdout, "holdout"


def train_and_compare(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, dict]:
    """Fit every candidate on train, score it on test. Return (results, fitted pipelines)."""
    X_train, y_train = train[config.TEXT_COL], train[config.LABEL_COL]
    X_test, y_test = test[config.TEXT_COL], test[config.LABEL_COL]
    results, fitted = {}, {}
    for name in CLASSIFIERS:
        start = time.perf_counter()
        pipe = build_pipeline(name).fit(X_train, y_train)
        seconds = time.perf_counter() - start
        results[name] = evaluate(y_test, pipe.predict(X_test))
        results[name]["train_seconds"] = round(seconds, 2)
        fitted[name] = pipe
    return results, fitted


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train, test, eval_set = split_data(args.data, args.test)
    results, fitted = train_and_compare(train, test)

    print(f"Trained on {len(train)} rows, evaluated on {len(test)} ({eval_set})")
    for name, r in results.items():
        marker = "  <- selected" if name == config.SELECTED_MODEL else ""
        print(f"{name:>14}  macro-F1 {r['macro_f1']:.3f}  accuracy {r['accuracy']:.3f}{marker}")

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[config.SELECTED_MODEL], args.model_path)

    metrics = {
        "eval_set": eval_set,
        "n_train": len(train),
        "n_eval": len(test),
        "seed": config.SEED,
        "baseline": config.BASELINE_MODEL,
        "selected": config.SELECTED_MODEL,
        "labels": list(config.LABELS),
        "models": results,
    }
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model to {args.model_path} and metrics to {args.metrics_path}")


if __name__ == "__main__":
    main()