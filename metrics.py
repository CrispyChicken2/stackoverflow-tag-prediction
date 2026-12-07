"""Metrics shared by both models."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def evaluate(y_true, scores, classes):
    """y_true: tag names. scores: (n_posts, n_classes) array, columns in the order of `classes`."""
    classes = np.asarray(classes)
    y_true = np.asarray(y_true)
    y_pred = classes[scores.argmax(axis=1)]
    top3 = classes[np.argsort(-scores, axis=1)[:, :3]]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(y_true, top3)])),
    }
