"""Evaluation metrics, returned as plain Python types so they can be saved as JSON."""

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import config


def evaluate(y_true, y_pred) -> dict:
    """Macro-F1, accuracy, per-class F1 and confusion matrix, in config.LABELS order."""
    labels = list(config.LABELS)
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "macro_f1": round(float(macro_f1), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class_f1": dict(zip(labels, per_class.round(4).tolist())),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }