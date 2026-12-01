import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src import config
from src.data import load_csv
from src.model import CLASSIFIERS, FEATURE_SETS, build_features, build_pipeline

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


def test_word_features_are_a_single_vectorizer():
    assert isinstance(build_features("word"), TfidfVectorizer)


def test_word_char_features_combine_two_vectorizers():
    features = build_features("word_char")
    assert isinstance(features, FeatureUnion)
    assert [name for name, _ in features.transformer_list] == ["word", "char"]


def test_unknown_feature_set_raises():
    with pytest.raises(ValueError, match="Unknown feature set"):
        build_features("emoji")


@pytest.mark.parametrize("features", FEATURE_SETS)
def test_feature_sets_train_and_predict(features, fixture_data):
    X, y = fixture_data
    pipe = build_pipeline("logreg", features=features, sublinear_tf=True, C=3.0).fit(X, y)
    assert set(pipe.predict(SAMPLE_TEXTS)) <= set(config.LABELS)


def test_c_override_reaches_the_classifier():
    pipe = build_pipeline("logreg", C=7.5)
    assert pipe.named_steps["clf"].C == 7.5