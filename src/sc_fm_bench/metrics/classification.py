"""Classification metrics used for annotation experiments."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return unweighted F1 averaged across observed labels."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return mean recall across observed labels."""
    return float(balanced_accuracy_score(y_true, y_pred))
