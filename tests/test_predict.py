import joblib
import pandas as pd
import pytest

from src import config
from src.data import load_csv
from src.model import build_pipeline
from src.predict import main, predict

TEXTS = ["Panic buying everywhere, a disaster!!", "Thank you grocery workers", "", "@bob"]


@pytest.fixture(scope="module")
def model():
    df = load_csv(config.FIXTURE_PATH)
    return build_pipeline("logreg").fit(df[config.TEXT_COL], df[config.LABEL_COL])


@pytest.fixture(scope="module")
def model_path(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    joblib.dump(model, path)
    return path


def test_one_valid_prediction_per_text(model):
    result = predict(model, TEXTS)
    assert len(result) == len(TEXTS)
    assert set(result["label"]) <= set(config.LABELS)


def test_scores_are_in_config_order_and_sum_to_one(model):
    result = predict(model, TEXTS)
    assert list(result.columns[-5:]) == list(config.LABELS)
    assert (result[list(config.LABELS)].sum(axis=1) - 1).abs().max() < 0.001


def test_scores_belong_to_the_right_labels(model):
    result = predict(model, TEXTS)
    raw = model.predict_proba(TEXTS)
    for i, label in enumerate(model.classes_):
        assert result[label].tolist() == pytest.approx(raw[:, i].tolist(), abs=1e-4)


def test_confidence_is_the_predicted_labels_score(model):
    result = predict(model, TEXTS)
    for _, row in result.iterrows():
        assert row["confidence"] == row[row["label"]]


def test_empty_and_mention_only_text_is_flagged(model):
    result = predict(model, TEXTS)
    assert result["empty_text"].tolist() == [False, False, True, True]


def test_text_mode_prints_one_block_per_tweet(model_path, capsys):
    code = main(["--model-path", str(model_path), "great news", "awful news"])
    output = capsys.readouterr().out
    assert code == 0
    assert output.count("\n    ") == 2


def test_file_mode_writes_predictions(model_path, tmp_path):
    source = tmp_path / "tweets.csv"
    pd.DataFrame({config.TEXT_COL: ["great news", None, "awful news"]}).to_csv(
        source, index=False
    )
    out = tmp_path / "out" / "predictions.csv"
    code = main(["--model-path", str(model_path), "--file", str(source), "--out", str(out)])
    written = pd.read_csv(out)
    assert code == 0
    assert len(written) == 3
    assert {config.TEXT_COL, "label", "confidence", "empty_text"} <= set(written.columns)
    assert written["empty_text"].tolist() == [False, True, False]


def test_missing_model_returns_error_code(tmp_path, capsys):
    code = main(["--model-path", str(tmp_path / "nope.joblib"), "hello"])
    assert code == 1
    assert "Train one first" in capsys.readouterr().err


def test_no_input_is_a_usage_error():
    with pytest.raises(SystemExit):
        main([])