import json

import joblib
import pandas as pd

from src import config
from src.model import CLASSIFIERS
from src.train import main, split_data

TEXT = config.TEXT_COL
LABEL = config.LABEL_COL


def test_holdout_split_is_stratified():
    train, holdout, eval_set = split_data(config.FIXTURE_PATH)
    assert eval_set == "holdout"
    assert len(holdout) == round(config.FIXTURE_SIZE * config.VAL_SIZE)
    train_share = train[LABEL].value_counts(normalize=True)
    holdout_share = holdout[LABEL].value_counts(normalize=True)
    assert (train_share - holdout_share).abs().max() < 0.01


def test_test_file_split_removes_overlap(tmp_path):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame(
        {TEXT: ["Stay home @bob", "Buy masks"], LABEL: ["Neutral", "Positive"]}
    ).to_csv(train_csv, index=False)
    pd.DataFrame({TEXT: ["stay home"], LABEL: ["Neutral"]}).to_csv(test_csv, index=False)
    train, test, eval_set = split_data(train_csv, test_csv)
    assert eval_set == "test"
    assert list(train[TEXT]) == ["Buy masks"]
    assert list(test[TEXT]) == ["stay home"]


def test_main_writes_metrics_and_model(tmp_path):
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    main([
        "--data", str(config.FIXTURE_PATH),
        "--model-path", str(model_path),
        "--metrics-path", str(metrics_path),
    ])
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(metrics["models"]) == set(CLASSIFIERS)
    assert metrics["selected"] == config.SELECTED_MODEL
    model = joblib.load(model_path)
    assert set(model.predict(["", "great news"])) <= set(config.LABELS)


def test_main_creates_missing_output_folders(tmp_path):
    model_path = tmp_path / "new_models" / "model.joblib"
    metrics_path = tmp_path / "new_reports" / "metrics.json"
    main([
        "--data", str(config.FIXTURE_PATH),
        "--model-path", str(model_path),
        "--metrics-path", str(metrics_path),
    ])
    assert model_path.exists()
    assert metrics_path.exists()