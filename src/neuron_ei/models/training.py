"""Nested cross-validation, label permutation tests, and final model fitting."""

from numbers import Integral
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.utils import check_random_state
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import has_fit_parameter


class _BalancedPipeline(Pipeline):
    """Compute balanced classifier weights on the labels of each fit."""

    def fit(self, X, y=None, **params):
        """Fit the pipeline with equal total training weight per class.

        Args:
            X: Training feature matrix of shape (n_samples, n_features).
            y: Training class labels of shape (n_samples,).
            **params: Additional fit arguments forwarded to pipeline steps.

        Returns:
            The fitted pipeline.
        """
        classifier_name = self.steps[-1][0]
        params[f"{classifier_name}__sample_weight"] = compute_sample_weight("balanced", y)
        return super().fit(X, y, **params)


def train_and_evaluate(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    pipeline: Pipeline,
    param_grid: dict | list[dict],
    *,
    cv: tuple[int, int] = (4, 5),
    metrics: tuple[str, ...] = ("roc_auc", "balanced_accuracy", "average_precision"),
    scoring: str = "roc_auc",
    balance_classes: bool = False,
    n_permutations: int = 0,
    random_state: int | None = 42,
) -> dict[str, Any]:
    """Evaluate a pipeline with nested CV, then tune and fit on all samples.

    Preprocessing stays inside the pipeline so it is fitted using only the
    training samples in each fold. Outer-fold scores estimate generalization;
    the final full-data fit provides the model used for subsequent prediction.
    Optional label permutations repeat nested CV, including hyperparameter
    selection, to estimate a null distribution for each metric. Unrestricted
    shuffling assumes labels are exchangeable across all supplied samples.

    Args:
        X: Numeric feature matrix of shape (n_units, n_features).
        y: Class labels of shape (n_units,). For the default metrics, encode
            the positive class as 1 and the negative class as 0.
        pipeline: Unfitted pipeline defining preprocessing and the classifier.
        param_grid: Pipeline parameter grids accepted by GridSearchCV.
        cv: Pair of (inner_folds, outer_folds).
        metrics: Scikit-learn scoring names used for outer-fold evaluation.
        scoring: Scoring name used to select parameters in the inner CV.
        balance_classes: Give each class equal total training weight in each
            classifier fit, including fits on shuffled labels. Requires a
            classifier that accepts `sample_weight` in `fit()`.
        n_permutations: Number of label shuffles. Zero disables the permutation
            test. Each shuffle evaluates all metrics in one nested-CV run.
        random_state: Seed for shuffled inner/outer stratified folds and label
            permutations. Estimator randomness is configured in the pipeline.

    Returns:
        dict[str, Any]: A dictionary containing:

            - `final_model`: Pipeline fitted on all samples with
            original labels.

            - `cv_results`: Dictionary returned by cross_validate.
            Outer-test arrays under `test_<metric>` have shape
            (outer_folds,). `estimator` holds the fitted outer-fold
            searches with their own `best_params_`.

            - `best_params`: Dictionary of parameters selected on
            all original data.

            - `runtime_fitting_s`: Wall-clock time (float, seconds)
              for the final full-data tuning and refitting.

            - `runtime_whole_s`:  Wall-clock time (float, seconds)
              for the permutation and the final fitting.

            - `permutation_results`: Empty dictionary when disabled;
            otherwise maps each metric name to a dictionary containing:

                - `observed_score`: Mean original outer-test score.
                - `permutation_scores`: Array of shape (n_permutations,).
                - `baseline_mean`: Mean of permutation_scores.
                - `pvalue`: One-sided empirical p-value, including
                ties and the plus-one correction.

    Raises:
        ValueError: If `balance_classes` conflicts with classifier support or
            weight settings, `n_permutations` is invalid, permutation testing
            encounters non-finite outer scores, or scikit-learn rejects a
            fitting or scoring configuration.
    """
    observed_started = perf_counter()
    if not isinstance(n_permutations, Integral) or n_permutations < 0:
        raise ValueError("n_permutations must be a non-negative integer.")
    if balance_classes:
        pipeline = _enable_class_balancing(pipeline, param_grid)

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
    observed_cv_seconds = perf_counter() - observed_started

    permutation_results = {}
    if n_permutations:
        observed_scores = {
            metric: float(cv_results[f"test_{metric}"].mean()) for metric in metrics
        }
        permutation_results = _permutation_test(
            X,
            y,
            search,
            outer_cv,
            observed_scores,
            n_permutations=n_permutations,
            random_state=random_state,
        )

    final_fit_started = perf_counter()
    search.fit(X, y)
    final_fit_seconds = perf_counter() - final_fit_started
    return {
        "final_model": search.best_estimator_,
        "cv_results": cv_results,
        "best_params": search.best_params_,
        "runtime_fitting_s": final_fit_seconds,
        "runtime_whole_s": perf_counter() - observed_started,
        "permutation_results": permutation_results,
    }


def _enable_class_balancing(pipeline: Pipeline, param_grid: dict | list[dict]) -> Pipeline:
    """Configure the pipeline to compute weights in each training fit.

    Args:
        pipeline: Unfitted pipeline whose final step is a classifier.
        param_grid: Parameter search grid or list of grids for the pipeline.

    Returns:
        Pipeline with the same steps and per-fit classifier weighting.

    Raises:
        ValueError: If the classifier lacks training sample weights or a class
            weighting setting in the classifier or grid would compound them.
    """
    step_name, classifier = pipeline.steps[-1]
    if not has_fit_parameter(classifier, "sample_weight"):
        raise ValueError(
            f"balance_classes=True requires sample_weight support in fit(); "
            f"{type(classifier).__name__} does not support it."
        )

    classifier_params = classifier.get_params(deep=False)
    grids = [param_grid] if isinstance(param_grid, dict) else param_grid
    neutral_weight_settings = {"class_weight": (None,), "scale_pos_weight": (None, 1)}
    for name, neutral_values in neutral_weight_settings.items():
        key = f"{step_name}__{name}"
        if classifier_params.get(name) not in neutral_values or any(
            value not in neutral_values for grid in grids for value in grid.get(key, ())
        ):
            raise ValueError(f"balance_classes=True requires a neutral {key} setting.")

    return _BalancedPipeline(**pipeline.get_params(deep=False))


def _permutation_test(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    search: GridSearchCV,
    outer_cv: StratifiedKFold,
    observed_scores: dict[str, float],
    *,
    n_permutations: int,
    random_state: int | None,
) -> dict[str, dict[str, float | np.ndarray]]:
    """Build null distributions without retaining models or fitting all data.

    Args:
        X: Feature matrix of shape (n_units, n_features), unchanged by shuffling.
        y: Original labels of shape (n_units,).
        search: Grid search defining the inner CV and parameter selection.
        outer_cv: Splitter applied separately to each shuffled label vector.
        observed_scores: Dictionary mapping each metric name to its original
            mean outer-test score (float).
        n_permutations: Positive number of shuffled label vectors to evaluate.
        random_state: Seed for a sequence of independent label permutations.

    Returns:
        Dictionary mapping metric names to their permutation_results entries,
        with keys documented in train_and_evaluate.

    Raises:
        ValueError: If any observed or shuffled mean outer-test score is not
            finite, so its permutation p-value would be undefined.
    """
    for metric, score in observed_scores.items():
        if not np.isfinite(score):
            raise ValueError(
                f"Permutation testing requires finite outer-CV scores for "
                f"{metric!r}; the observed score is undefined. Check the data "
                "and fold counts."
            )

    rng = check_random_state(random_state)
    metrics = tuple(observed_scores)
    permutation_scores = {
        metric: np.empty(n_permutations, dtype=float) for metric in metrics
    }
    for i in range(n_permutations):
        permuted_y = rng.permutation(np.asarray(y))
        # cross_validate clones the full search for each outer training fold.
        permuted_results = cross_validate(
            search,
            X,
            permuted_y,
            cv=outer_cv,
            scoring=metrics,
            return_estimator=False,
            error_score="raise",
        )
        for metric in metrics:
            score = permuted_results[f"test_{metric}"].mean()
            if not np.isfinite(score):
                raise ValueError(
                    f"Permutation testing requires finite outer-CV scores for "
                    f"{metric!r}; permutation {i + 1} is undefined. "
                    "Check the data and fold counts."
                )
            permutation_scores[metric][i] = score

    return {
        metric: {
            "observed_score": observed_scores[metric],
            "permutation_scores": scores,
            "baseline_mean": float(scores.mean()),
            "pvalue": (1 + np.count_nonzero(scores >= observed_scores[metric]))
            / (n_permutations + 1),
        }
        for metric, scores in permutation_scores.items()
    }
