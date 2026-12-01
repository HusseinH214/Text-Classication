import json

import pandas as pd

from src import config, tune
from src.data import load_csv

TINY_SPACE = {"logreg": {"features": ["word"], "sublinear_tf": [False], "C": [1.0, 10.0]}}


def load_fixture_xy():
    df = load_csv(config.FIXTURE_PATH)
    return df[config.TEXT_COL], df[config.LABEL_COL]


def test_run_search_scores_every_combination():
    X, y = load_fixture_xy()
    results = tune.run_search(X, y, TINY_SPACE, n_splits=2)
    assert len(results) == 2
    assert {r["C"] for r in results} == {1.0, 10.0}
    assert all(0.0 <= r["cv_macro_f1"] <= 1.0 for r in results)


def test_run_search_sorts_best_first():
    X, y = load_fixture_xy()
    results = tune.run_search(X, y, TINY_SPACE, n_splits=2)
    scores = [r["cv_macro_f1"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_main_writes_tuning_json(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "SEARCH_SPACE", TINY_SPACE)
    test_csv = tmp_path / "test.csv"
    pd.DataFrame(
        {config.TEXT_COL: ["unrelated tweet"], config.LABEL_COL: ["Neutral"]}
    ).to_csv(test_csv, index=False)
    out = tmp_path / "tuning.json"
    tune.main(["--data", str(config.FIXTURE_PATH), "--test", str(test_csv), "--out", str(out)])
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert len(summary["results"]) == 2
    assert summary["best"] == summary["results"][0]
    assert set(summary["best_per_model"]) == {"logreg"}