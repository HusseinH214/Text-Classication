import json

from src import config
from src.evaluate import evaluate


def test_perfect_predictions_score_one():
    y = list(config.LABELS) * 2
    result = evaluate(y, y)
    assert result["macro_f1"] == 1.0
    assert result["accuracy"] == 1.0


def test_uses_all_labels_in_config_order():
    y_true = ["Positive", "Negative"]
    y_pred = ["Positive", "Positive"]
    result = evaluate(y_true, y_pred)
    assert list(result["per_class_f1"]) == list(config.LABELS)
    matrix = result["confusion_matrix"]
    assert len(matrix) == len(config.LABELS)
    assert all(len(row) == len(config.LABELS) for row in matrix)


def test_result_can_be_saved_as_json():
    result = evaluate(["Positive", "Negative"], ["Positive", "Positive"])
    json.dumps(result)