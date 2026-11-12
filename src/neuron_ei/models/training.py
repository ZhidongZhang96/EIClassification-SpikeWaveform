"""Shared nested cross-validation and final fitting for classifier pipelines."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline


def train_and_evaluate(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    pipeline: Pipeline,
    param_grid: dict | list[dict],
    *,
    cv: tuple[int, int] = (4, 5),
    metrics: tuple[str, ...] = ("roc_auc", "balanced_accuracy", "average_precision"),
    scoring: str = "roc_auc",
    random_state: int | None = 42,
) -> dict[str, Any]:
    """Evaluate a pipeline with nested CV, then tune and fit on all samples.

    Preprocessing stays inside the pipeline so it is fitted using only the
    training samples in each fold. Outer-fold scores estimate generalization;
    the final full-data fit provides the model used for subsequent prediction.

    Args:
        X: Numeric feature matrix of shape (n_units, n_features).
        y: Class labels of shape (n_units,). For the default metrics, encode
            the positive class as 1 and the negative class as 0.
        pipeline: Unfitted pipeline defining preprocessing and the classifier.
        param_grid: Pipeline parameter grids accepted by GridSearchCV.
        cv: Pair of (inner_folds, outer_folds).
        metrics: Scikit-learn scoring names used for outer-fold evaluation.
        scoring: Scoring name used to select parameters in the inner CV.
        random_state: Seed for shuffled inner and outer stratified folds.

    Returns:
        Dictionary containing final_model (the fitted full-data pipeline),
        cv_results (cross_validate output, including fitted outer-fold searches
        under estimator), and best_params (the final full-data search selection).
        Each outer search retains its own best_params_ and best_estimator_.

    Raises:
        ValueError: If the data, fold counts, scoring, or parameter grid are
            invalid for the supplied pipeline, as reported by scikit-learn.
    """
    inner_folds, outer_folds = cv
    inner_cv = StratifiedKFold(
        n_splits=inner_folds, shuffle=True, random_state=random_state
    )
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=inner_cv,
        scoring=scoring,
        error_score="raise",
    )
    outer_cv = StratifiedKFold(
        n_splits=outer_folds, shuffle=True, random_state=random_state
    )
    cv_results = cross_validate(
        search,
        X,
        y,
        cv=outer_cv,
        scoring=metrics,
        return_estimator=True,
        error_score="raise",
    )

    search.fit(X, y)
    return {
        "final_model": search.best_estimator_,
        "cv_results": cv_results,
        "best_params": search.best_params_,
    }
