import pytest

from src import config
from src.data import load_csv
from src.model import CLASSIFIERS, build_pipeline

SAMPLE_TEXTS = [
    "Panic buying everywhere, this is terrible!!",
    "Thank you to all the grocery workers",
    "",
    "@bob @ann",
]


@pytest.fixture(scope="module")
def fixture_data():
    df = load_csv(config.FIXTURE_PATH)
    return df[config.TEXT_COL], df[config.LABEL_COL]


@pytest.mark.parametrize("name", list(CLASSIFIERS))
def test_model_predicts_valid_labels(name, fixture_data):
    X, y = fixture_data
    pipe = build_pipeline(name).fit(X, y)
    preds = pipe.predict(SAMPLE_TEXTS)
    assert len(preds) == len(SAMPLE_TEXTS)
    assert set(preds) <= set(config.LABELS)


def test_unknown_model_name_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        build_pipeline("random_forest")


def test_build_pipeline_returns_fresh_models():
    first = build_pipeline("logreg")
    second = build_pipeline("logreg")
    assert first.named_steps["clf"] is not second.named_steps["clf"]


def test_config_names_known_models():
    assert config.SELECTED_MODEL in CLASSIFIERS
    assert config.BASELINE_MODEL in CLASSIFIERS