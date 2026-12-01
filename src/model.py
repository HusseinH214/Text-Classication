"""Candidate models. Each is a Pipeline: TF-IDF (with clean_text) then a classifier."""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.preprocessing import clean_text

FEATURE_SETS = ("word", "word_char")

# Name -> function that builds a fresh, unfitted classifier.
# Models with a C setting take it as an argument (default from config).
CLASSIFIERS = {
    "dummy": lambda: DummyClassifier(strategy="most_frequent"),
    "complement_nb": lambda: ComplementNB(),
    "linear_svc": lambda C=config.SVC_C: LinearSVC(
        C=C, class_weight="balanced", random_state=config.SEED
    ),
    "logreg": lambda C=config.LOGREG_C: LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=config.LOGREG_MAX_ITER,
        random_state=config.SEED,
    ),
}


def build_features(
    kind: str = config.FEATURES, sublinear_tf: bool = config.TFIDF_SUBLINEAR_TF
) -> TfidfVectorizer | FeatureUnion:
    """Unfitted text-feature step: word TF-IDF, optionally plus character n-grams."""
    if kind not in FEATURE_SETS:
        choices = ", ".join(FEATURE_SETS)
        raise ValueError(f"Unknown feature set {kind!r}. Choose from: {choices}")
    word = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        min_df=config.TFIDF_MIN_DF,
        sublinear_tf=sublinear_tf,
    )
    if kind == "word":
        return word
    char = TfidfVectorizer(
        preprocessor=clean_text,
        analyzer="char_wb",
        ngram_range=config.CHAR_NGRAM_RANGE,
        min_df=config.CHAR_MIN_DF,
        sublinear_tf=sublinear_tf,
    )
    return FeatureUnion([("word", word), ("char", char)])


def build_pipeline(
    name: str,
    features: str = config.FEATURES,
    sublinear_tf: bool = config.TFIDF_SUBLINEAR_TF,
    C: float | None = None,
) -> Pipeline:
    """Unfitted features + classifier pipeline. C=None uses the model's config default."""
    if name not in CLASSIFIERS:
        choices = ", ".join(CLASSIFIERS)
        raise ValueError(f"Unknown model {name!r}. Choose from: {choices}")
    clf = CLASSIFIERS[name]() if C is None else CLASSIFIERS[name](C=C)
    return Pipeline([("features", build_features(features, sublinear_tf)), ("clf", clf)])