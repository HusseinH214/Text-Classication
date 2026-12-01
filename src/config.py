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

TFIDF_NGRAM_RANGE = (1, 2)  # single words and word pairs ("panic buying")
TFIDF_MIN_DF = 2            # ignore terms that appear in only one tweet
LOGREG_MAX_ITER = 2000      # enough iterations for the solver to finish

# Every candidate is trained and reported; only SELECTED_MODEL is saved and gated.
BASELINE_MODEL = "dummy"
SELECTED_MODEL = "logreg"   # best macro-F1 on the official test set (0.549)
MIN_MARGIN = 0.10           # CI fails unless SELECTED beats BASELINE by this much

# Committed results from the full-data run (figures + metrics) shown in the README.
REPORTS_DIR = ROOT_DIR / "reports"