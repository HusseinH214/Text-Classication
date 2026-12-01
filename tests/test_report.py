import json

from matplotlib.figure import Figure

from src import config
from src.report import (
    main,
    plot_confusion_matrix,
    plot_model_comparison,
    row_percentages,
)


def make_metrics():
    """Minimal metrics.json content with every field the report reads."""
    matrix = [[5 if i == j else 1 for j in range(5)] for i in range(5)]
    return {
        "eval_set": "holdout",
        "n_eval": 45,
        "selected": "logreg",
        "baseline": "dummy",
        "labels": list(config.LABELS),
        "models": {
            "dummy": {"macro_f1": 0.08, "confusion_matrix": matrix},
            "logreg": {"macro_f1": 0.35, "confusion_matrix": matrix},
        },
    }


def test_row_percentages_sum_to_100():
    assert row_percentages([[3, 1], [0, 4]]) == [[75.0, 25.0], [0.0, 100.0]]


def test_row_percentages_empty_row_is_zero():
    assert row_percentages([[0, 0]]) == [[0.0, 0.0]]


def test_plots_return_figures():
    metrics = make_metrics()
    assert isinstance(plot_confusion_matrix(metrics), Figure)
    assert isinstance(plot_model_comparison(metrics), Figure)


def test_main_writes_png_files(tmp_path):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps(make_metrics()), encoding="utf-8")
    main(["--metrics-path", str(metrics_path), "--out-dir", str(tmp_path)])
    for name in ["confusion_matrix.png", "model_comparison.png"]:
        data = (tmp_path / name).read_bytes()
        assert data.startswith(b"\x89PNG")