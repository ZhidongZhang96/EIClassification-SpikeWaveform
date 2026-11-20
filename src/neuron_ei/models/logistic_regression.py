"""Logistic-regression pipeline and default hyperparameter search space."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(**classifier_params) -> Pipeline:
    """Build a fresh pipeline with feature scaling and logistic regression.

    Args:
        **classifier_params: LogisticRegression options. Defaults to
            max_iter=1000; supplied options override this default.

    Returns:
        An unfitted pipeline with steps named scaler and classifier.
    """
    classifier_params.setdefault("max_iter", 1000)
    classifier_params.setdefault("random_state", 42)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(**classifier_params)),
    ])


def get_param_grid() -> dict[str, np.ndarray]:
    """Return the original logistic-regression search space.

    Returns:
        A fresh grid with 13 C values, from 0.001 through 1000.
    """
    return {"classifier__C": np.logspace(-3, 3, 13)}
