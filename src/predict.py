"""Predict tweet sentiment with the saved model.

Run from the repo root, after training:
    python -m src.predict "Panic buying everywhere!" "Thank you grocery workers"
    python -m src.predict --file tweets.csv --out predictions.csv
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.data import load_csv
from src.preprocessing import clean_text


def load_model(path: Path) -> Pipeline:
    """Load a saved pipeline, or explain how to create one."""
    if not path.exists():
        raise FileNotFoundError(
            f"No model at {path}. Train one first, from the repo root:\n"
            "  python -m src.train --data data/Corona_NLP_train.csv "
            "--test data/Corona_NLP_test.csv"
        )
    return joblib.load(path)


def predict(model: Pipeline, texts: list[str]) -> pd.DataFrame:
    """One row per text: label, confidence, empty-text flag, and a score per label."""
    texts = list(texts)
    # predict_proba's columns follow model.classes_ (alphabetical), not config.LABELS,
    # so name them by classes_ first, then reorder.
    scores = pd.DataFrame(model.predict_proba(texts), columns=model.classes_)
    scores = scores[list(config.LABELS)]
    result = pd.DataFrame(
        {
            "label": model.predict(texts),
            "confidence": scores.max(axis=1).round(4),
            "empty_text": [clean_text(text) == "" for text in texts],
        }
    )
    return pd.concat([result, scores.round(4)], axis=1)


def format_prediction(text: str, row: pd.Series) -> str:
    """Two readable lines for the terminal."""
    preview = text if len(text) <= 70 else text[:67] + "..."
    note = "  (empty after cleaning: no real text to classify)" if row["empty_text"] else ""
    scores = " | ".join(f"{label} {row[label]:.2f}" for label in config.LABELS)
    return f'{row["label"]} ({row["confidence"]:.2f}){note}  "{preview}"\n    {scores}'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict tweet sentiment.")
    parser.add_argument("texts", nargs="*", help="one or more tweets (in quotes)")
    parser.add_argument("--file", type=Path, help=f"CSV with a {config.TEXT_COL} column")
    parser.add_argument("--out", type=Path, help="where to write predictions (with --file)")
    parser.add_argument("--model-path", type=Path, default=config.MODEL_PATH)
    args = parser.parse_args(argv)

    if bool(args.texts) == bool(args.file):
        parser.error("give either one or more tweets, or --file (not both)")
    if args.file and not args.out:
        parser.error("--file needs --out")

    try:
        model = load_model(args.model_path)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1

    if args.texts:
        predictions = predict(model, args.texts)
        for text, (_, row) in zip(args.texts, predictions.iterrows()):
            print(format_prediction(text, row))
        return 0

    data = load_csv(args.file)
    if config.TEXT_COL not in data.columns:
        print(f"{args.file} has no {config.TEXT_COL} column", file=sys.stderr)
        return 1
    texts = data[config.TEXT_COL].fillna("").astype(str)
    predictions = predict(model, texts)
    output = pd.concat([data.reset_index(drop=True), predictions], axis=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Wrote {len(output)} predictions to {args.out}")
    print(predictions["label"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())