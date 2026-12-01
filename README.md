 # COVID-19 Tweet Sentiment Classifier

A five-class sentiment classifier for tweets about COVID-19, from *Extremely Negative* to
*Extremely Positive*. The model is deliberately simple (TF-IDF + logistic regression). The
focus of the project is the engineering around it: tested data preparation, leakage checks,
a reproducible training script, hyperparameter tuning that never touches the test set, and a
GitHub Actions pipeline that trains the model on every pull request and fails if it doesn't
clearly beat a baseline.

## Results

All four candidate models were trained on the same 41,075 tweets and scored on the
dataset's official test set (3,798 tweets). The primary metric is **macro-F1**, the average
of the five per-class F1 scores, because the classes are imbalanced (13–28% each) and
accuracy would hide poor performance on the smaller ones.

![Macro-F1 of each candidate model](reports/model_comparison.png)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Baseline: always predict the most frequent class | 0.080 | 0.249 |
| Complement Naive Bayes | 0.464 | 0.460 |
| Linear SVM (class-balanced, tuned) | 0.576 | 0.562 |
| **Logistic regression (class-balanced, tuned), selected** | **0.598** | **0.585** |

All models use the same features: TF-IDF on words and word pairs, plus TF-IDF on 2–5
character chunks of each word. Logistic regression was selected by **cross-validation on the
training data** (0.599 vs. 0.579 for the linear SVM), not by its test score.
[Tuning](#tuning) raised its test macro-F1 from **0.549 to 0.598**.

![Confusion matrix of the selected model](reports/confusion_matrix.png)

What the confusion matrix shows:

- **Most errors are about intensity, not direction.** 69% of misclassified tweets land in a
  neighboring class. The largest confusions are *Extremely Negative* → *Negative* (30% of
  that class) and *Extremely Positive* → *Positive* (27%).
- **Opposite-sentiment mistakes are rare.** Only 6 of 592 *Extremely Negative* tweets were
  predicted as *Extremely Positive*.
- **The middle classes are hardest.** Per-class F1 is 0.53 for *Negative* and 0.51 for
  *Positive*, against 0.62–0.67 for the other three. Each has a neighbor on both sides to be
  confused with. Tuning improved these two the most (from 0.45 and 0.46).
- **Neutral is the easiest class to recognize (F1 0.67).** Neutral tweets are shorter and
  more often share a link (60% contain a URL, against 39–48% for the other classes). URLs
  are kept as a token for this reason.

The figures are generated from [`reports/metrics.json`](reports/metrics.json) by
`python -m src.report`.

## Tuning

Hyperparameters were tuned with **3-fold cross-validation on the training data only**
(`python -m src.tune`). The test set was used once, after all choices were made, to report
the final number. Every result is in [`reports/tuning.json`](reports/tuning.json).

Search space, 28 combinations:

| Setting | Logistic regression | Linear SVM |
|---|---|---|
| Features | words; words + characters | words; words + characters |
| `sublinear_tf` (log-scaled term counts) | off; on | off; on |
| `C` (inverse regularization strength) | 1, 3, 10, 30 | 0.1, 0.3, 1 |

What mattered (cross-validated macro-F1, logistic regression):

| Change | CV macro-F1 |
|---|---|
| Untuned: words, `C=1` | 0.541 |
| Better regularization: words, `C=10` | 0.568 |
| **Adding character n-grams:** words + characters, `C=3` | **0.599** |

- **Character n-grams gave the largest gain:** +0.02 to +0.044 for every model and setting.
  They match word fragments, so *panicking*, *panicked* and *#panicbuying* share features,
  misspellings still match, and elongations like *soooo* or *!!!*, which carry intensity,
  become features.
- **The best settings formed a plateau.** The top five combinations were within 0.0034 of
  each other, less than the variation between folds (about ±0.004), so they're effectively
  tied. A rule fixed *before* the search broke the tie: prefer the simpler, more stable
  option. `C=3` was chosen over the nominal top score (`C=30`, 0.6017): it had the lowest
  variation between folds and trains fastest.
- **The cross-validation estimate held on the test set:** 0.599 in CV, 0.598 on test, even
  though the test tweets come from an earlier period than the training tweets.

A small grid was used rather than Bayesian optimization (e.g. Optuna). With one dominant
setting and a flat optimum, a smarter search would land on the same plateau, and searching
many more combinations makes the best cross-validation score increasingly optimistic. The
gain came from widening *what* was searched (adding character features), not from searching
harder.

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
3. **Features and models** (`src/model.py`): word TF-IDF combined with character n-gram
   TF-IDF, followed by one of four classifiers. The vectorizers are fitted on training data
   only, which the scikit-learn `Pipeline` enforces.
4. **Tuning** (`src/tune.py`): grid search with cross-validation on the training data.
5. **Training** (`src/train.py`): every candidate is trained and scored on the same split.
   Only the selected model is saved.
6. **Evaluation** (`src/evaluate.py`): macro-F1, accuracy, per-class F1 and the confusion
   matrix, written to `metrics.json`.

All parameters, paths and the random seed are in `src/config.py`, with the tuning results
behind each tuned value noted next to it.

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
# Train and compare all models on the full data, score on the official test set (a few minutes)
python -m src.train --data data/Corona_NLP_train.csv --test data/Corona_NLP_test.csv --metrics-path reports/metrics.json

# Draw the figures from those metrics
python -m src.report

# Predict the sentiment of new tweets with the saved model
python -m src.predict "Panic buying everywhere, shelves empty!" "Thank you grocery workers"
python -m src.predict --file my_tweets.csv --out predictions.csv

Each prediction shows the label, the model's score for every class, and a flag when the
tweet is empty after cleaning (e.g. only @mentions). The scores show how confident the model
is, but they aren't calibrated probabilities: class balancing boosts the rarer classes.

# Re-run the hyperparameter search (about 30 minutes; writes reports/tuning.json)
python -m src.tune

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
- **Model behavior:** every candidate and feature set trains, returns one valid label per
  input, and handles empty input.
- **The training script, the tuning search, the metric gate and the report,** end to end
  (the tuning test uses a tiny search space so CI stays fast).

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
  config.py          paths, parameters (tuned values documented) and seed in one place
  preprocessing.py   text cleaning (pure string -> string functions)
  data.py            loading and row-level preparation
  model.py           feature sets and candidate models (pipelines)
  tune.py            grid search with cross-validation on the training data
  evaluate.py        metrics
  train.py           train and compare all candidates, save the selected one
  check_metrics.py   CI metric gate
  report.py          result figures
  make_fixture.py    builds the CI sample
  predict.py  predict with the saved model
tests/               pytest tests; fixtures/sample.csv is the CI data
reports/             committed results: metrics, tuning results, figures
notebooks/EDA.ipynb  exploratory analysis
.github/workflows/   CI pipeline
```

## Limitations and next steps

- **Bag-of-words features ignore word order and context,** which limits how well the model
  separates *Negative* from *Extremely Negative* (still the largest source of errors). A
  contextual model such as a fine-tuned transformer would likely do better, but it's outside
  this project's deliberately simple scope.
- **Ordinal structure isn't used.** The five classes are ordered, but the model treats them
  as unrelated categories, so confusing *Negative* with *Extremely Positive* counts the same
  as confusing it with *Extremely Negative*. An ordinal model or an ordinal metric would
  reflect that.
  loaded with `joblib.load(...).predict([...])`, but there's no `predict` command yet.
