"""Candidate models. Each is a Pipeline: TF-IDF (with clean_text) then a classifier."""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.preprocessing import clean_text

# Name -> function that builds a fresh, unfitted classifier.
CLASSIFIERS = {
    "dummy": lambda: DummyClassifier(strategy="most_frequent"),
    "complement_nb": lambda: ComplementNB(),
    "linear_svc": lambda: LinearSVC(class_weight="balanced", random_state=config.SEED),
    "logreg": lambda: LogisticRegression(
        class_weight="balanced",
        max_iter=config.LOGREG_MAX_ITER,
        random_state=config.SEED,
    ),
}


def build_pipeline(name: str) -> Pipeline:
    """Return an unfitted TF-IDF + classifier pipeline for the named model."""
    if name not in CLASSIFIERS:
        choices = ", ".join(CLASSIFIERS)
        raise ValueError(f"Unknown model {name!r}. Choose from: {choices}")
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        min_df=config.TFIDF_MIN_DF,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", CLASSIFIERS[name]())])