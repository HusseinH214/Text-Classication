# COVID-19 Tweet Sentiment Classifier

A five-class sentiment classifier for tweets about COVID-19, from *Extremely Negative* to
*Extremely Positive*. The model is deliberately simple (TF-IDF + logistic regression). The
focus of the project is the engineering around it: tested data preparation, leakage checks,
a reproducible training script, and a GitHub Actions pipeline that trains the model on every
pull request and fails if it doesn't clearly beat a baseline.

## Results

All four candidate models were trained on the same 41,075 tweets and scored on the
dataset's official test set (3,798 tweets). The primary metric is **macro-F1**, the average
of the five per-class F1 scores, because the classes are imbalanced (13–28% each) and
accuracy would hide poor performance on the smaller ones.

![Macro-F1 of each candidate model](reports/model_comparison.png)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Baseline: always predict the most frequent class | 0.080 | 0.249 |
| Complement Naive Bayes | 0.466 | 0.460 |
| Linear SVM (class-balanced) | 0.543 | 0.529 |
| **Logistic regression (class-balanced), selected** | **0.549** | **0.538** |

All models use the same TF-IDF features (single words and word pairs). Logistic regression
was selected: it scored highest, and it can output class probabilities, which the linear SVM
can't.

![Confusion matrix of the selected model](reports/confusion_matrix.png)

What the confusion matrix shows:

- **Most errors are about intensity, not direction.** 67% of misclassified tweets land in a
  neighboring class. The largest confusions are *Negative* ↔ *Extremely Negative* and
  *Positive* → *Extremely Positive*.
- **Opposite-sentiment mistakes are rare.** Only 11 of 592 *Extremely Negative* tweets were
  predicted as *Extremely Positive*.
- **The middle classes are hardest.** Per-class F1 is 0.45 for *Negative* and 0.46 for
  *Positive*, against 0.58–0.63 for the other three. Each has a neighbor on both sides to be
  confused with.
- **Neutral is the easiest class to recognize (F1 0.62).** Neutral tweets are shorter and
  more often share a link (60% contain a URL, against 39–48% for the other classes). URLs
  are kept as a token for this reason.

A bag-of-words model can't read context, which limits how well it can separate *Negative*
from *Extremely Negative*. These numbers are a baseline for later work.

The figures are generated from [`reports/metrics.json`](reports/metrics.json) by
`python -m src.report`.

## Data

[Coronavirus tweets NLP](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification)
from Kaggle: 41,157 training and 3,798 test tweets, each labelled with one of five
sentiments. The data isn't included in this repository; see [How to run](#how-to-run).

Findings from exploratory analysis that shaped the pipeline:

- **The split is temporal.** Test tweets are from 2–16 March 2020 and training tweets from
  16 March – 14 April 2020. The test score therefore measures how well the model
  generalizes to an earlier period, not just to unseen tweets from the same weeks.
- **Near-duplicates and leakage.** There are no exact duplicates, but after normalization
  (lowercase, remove URLs, @mentions and HTML entities, collapse whitespace) 62 training
  tweets are near-duplicates (retweets, copy-pastes) and 6 texts appear in both train and
  test. These are removed **from train only**; the test set is never modified. A test checks
  that no normalized text appears in both.
- **14 training tweets were only @mentions,** their text cut off by the dataset's length
  limit. They're dropped, since a label can't be learned from no text. The model still
  handles empty input at prediction time.
- Only the tweet text is used. The user, location and date columns are dropped.

## Approach

1. **Cleaning** (`src/preprocessing.py`): small pure functions, each taking a string and
   returning a string: unescape HTML entities, lowercase, replace URLs with a token, remove
   @mentions, collapse whitespace. Hashtags are kept. The cleaner runs **inside** the model
   pipeline, so training and prediction always clean text the same way.
2. **Preparation** (`src/data.py`): select the text and label columns, drop empty tweets,
   remove train rows that overlap with test, and deduplicate train.
3. **Training** (`src/train.py`): every candidate in `src/model.py` is trained and scored
   on the same split. Only the selected model is saved. The TF-IDF vectorizer is fitted on
   training data only, which the scikit-learn `Pipeline` enforces.
4. **Evaluation** (`src/evaluate.py`): macro-F1, accuracy, per-class F1 and the confusion
   matrix, written to `metrics.json`.

All parameters, paths and the random seed are in `src/config.py`.

## How to run

Requires Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the two CSVs from the Kaggle page above into `data/`:

```
data/Corona_NLP_train.csv
data/Corona_NLP_test.csv
```

Then, from the repository root:

```bash
# Train and compare all models on the full data, score on the official test set
python -m src.train --data data/Corona_NLP_train.csv --test data/Corona_NLP_test.csv --metrics-path reports/metrics.json

# Draw the figures from those metrics
python -m src.report

# Run the tests
pytest
```

`python -m src.train --help` lists all options. Without `--test`, the script holds out a
stratified 20% of `--data` for evaluation. This is how CI trains on the small sample.

## Testing and CI

The tests (`pytest`) cover:

- **Cleaning functions,** including empty input and mention-only tweets.
- **Data preparation,** using small hand-built tables.
- **A data contract** for the sample and, locally, the full dataset: the required columns
  exist, labels come only from the five allowed classes, there are no missing values, every
  class is present, and there are no empty or duplicate texts.
- **Leakage:** train and test texts that differ only in case, @mentions or URLs are treated
  as the same tweet.
- **Model behaviour:** every candidate trains, returns one valid label per input, and handles
  empty input.
- **The training script, the metric gate and the report,** end to end.

Tests that need the full dataset are skipped automatically when it isn't present.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every pull request and
every push to `main`:

```
install pinned requirements → ruff → pytest → train on sample → metric gate → upload metrics
```

CI has no access to the full dataset. It trains on
[`tests/fixtures/sample.csv`](tests/fixtures/sample.csv), a stratified 1,000-row sample of
the cleaned training data that `python -m src.make_fixture` regenerates reproducibly. The
**metric gate** (`src/check_metrics.py`) fails the build unless the selected model beats the
baseline's macro-F1 by at least 0.10. `main` is branch-protected: a pull request can only be
merged once CI passes.

## Project structure

```
src/
  config.py          paths, parameters and seed in one place
  preprocessing.py   text cleaning (pure string -> string functions)
  data.py            loading and row-level preparation
  model.py           candidate models (TF-IDF + classifier pipelines)
  evaluate.py        metrics
  train.py           train and compare all candidates, save the selected one
  check_metrics.py   CI metric gate
  report.py          result figures
  make_fixture.py    builds the CI sample
tests/               pytest tests; fixtures/sample.csv is the CI data
reports/             committed results from the full-data run
notebooks/EDA.ipynb  exploratory analysis
.github/workflows/   CI pipeline
```

## Limitations and next steps

- **Hyperparameters aren't tuned.** The next step is to tune them with cross-validation on
  the training data only, and score on the test set once at the end.
- **The selected model was chosen by its test-set score.** With four candidates and a clear
  ranking this has little effect, but a tuning phase should pick the model with
  cross-validation instead.
- **Bag-of-words features ignore word order and context.** A contextual model would likely
  separate the intensity classes better, but it's outside this project's scope.
