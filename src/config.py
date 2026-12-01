"""Project-wide settings. Keep parameters here, not scattered across modules."""

from pathlib import Path

# Repo root, found from this file's location, so paths work from any working directory.
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# The train CSV has 4 truncated UTF-8 sequences; "replace" turns them into U+FFFD.
CSV_ENCODING = "utf-8"
CSV_ENCODING_ERRORS = "replace"
SEED = 6

# Training cleaner replaces URLs with this token 
# Letters only, so lowercasing and TF-IDF's default tokenizer leave it intact.
URL_TOKEN = "urltoken"

# Columns used by the model; everything else is dropped in src/data.py.
TEXT_COL = "OriginalTweet"
LABEL_COL = "Sentiment"

# Allowed labels, ordered from most negative to most positive.
LABELS = (
    "Extremely Negative",
    "Negative",
    "Neutral",
    "Positive",
    "Extremely Positive",
)

# Full dataset (local only; gitignored, so CI never has it).
TRAIN_CSV = DATA_DIR / "Corona_NLP_train.csv"
TEST_CSV = DATA_DIR / "Corona_NLP_test.csv"

# Small stratified sample of the prepared train set; the only data CI sees.
FIXTURE_PATH = ROOT_DIR / "tests" / "fixtures" / "sample.csv"
FIXTURE_SIZE = 1000

# --- Training ---
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = ROOT_DIR / "metrics.json"

# Share of --data held out for evaluation when no --test file is given (e.g. in CI).
VAL_SIZE = 0.2

# Tuned with 3-fold CV on the training data only (python -m src.tune; every result is in
# reports/tuning.json). The top logreg settings (word_char, C = 3/10/30) were within CV
# noise of each other (<= 0.0034 apart vs. ~0.004 fold std). The tie was broken by a
# rule set before the run: prefer the simpler/more stable option, so C=3 (lowest fold
# std, fastest, most regularized) was chosen over the nominal top score at C=30.

# Features: "word" = word TF-IDF only; "word_char" = word + character n-gram TF-IDF.
FEATURES = "word_char"      # tuned: +0.02 to +0.044 CV macro-F1 over "word" for every model and C
TFIDF_NGRAM_RANGE = (1, 2)  # single words and word pairs ("panic buying")
TFIDF_MIN_DF = 2            # ignore terms that appear in only one tweet
TFIDF_SUBLINEAR_TF = True   # tuned: weight counts as 1 + log(count); effect within noise
CHAR_NGRAM_RANGE = (2, 5)   # character chunks of 2-5 letters, within word boundaries
CHAR_MIN_DF = 3

# Classifier strength (inverse regularization): larger C = weaker restraint.
LOGREG_C = 3.0              # tuned: CV 0.5992 +/- 0.0028 (C=30: 0.6017 +/- 0.0042, a tie)
LOGREG_MAX_ITER = 3000      # enough iterations for the solver to finish
SVC_C = 0.3                 # tuned: best linear_svc setting, CV 0.5794

# Every candidate is trained and reported; only SELECTED_MODEL is saved and gated.
BASELINE_MODEL = "dummy"
SELECTED_MODEL = "logreg"   # chosen by CV: 0.599 vs linear_svc 0.579 (a real gap, ~5x std)
MIN_MARGIN = 0.10           # CI fails unless SELECTED beats BASELINE by this much

# Committed results from the full-data run (figures + metrics) shown in the README.
REPORTS_DIR = ROOT_DIR / "reports"


# --- Tuning (python -m src.tune) ---
CV_FOLDS = 3
TUNE_N_JOBS = 3  # CPU cores used in parallel (one per fold)
TUNING_PATH = REPORTS_DIR / "tuning.json"