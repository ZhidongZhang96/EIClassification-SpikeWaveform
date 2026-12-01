"""Nested cross-validation, label permutation tests, and final model fitting."""

from itertools import chain
from numbers import Integral
from pathlib import Path
from time import perf_counter, time
from typing import Any

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed, parallel_config
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_validate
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
    n_repeats: int = 1,
    metrics: tuple[str, ...] = ("roc_auc", "balanced_accuracy", "average_precision"),
    scoring: str = "roc_auc",
    balance_classes: bool = False,
    n_permutations: int = 0,
    n_jobs: int = 1,
    permutation_cache_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    random_state: int | None = 42,
) -> dict[str, Any]:
    """Evaluate a pipeline with nested CV, then tune and fit on all samples.

    Preprocessing stays inside the pipeline so it is fitted using only the
    training samples in each fold. Outer-fold scores estimate generalization;
    the final full-data fit provides the model used for subsequent prediction.
    The optional permutation test assumes exchangeability across units.
    Each draw assigns one label vector to the dataset and reruns all outer
    folds and repetitions, including inner tuning.

    Args:
        X: Numeric feature matrix of shape (n_units, n_features).

        y: Class labels of shape (n_units,). For the default metrics, encode
            the positive class as 1 and the negative class as 0.

        pipeline: Unfitted pipeline defining preprocessing and the classifier.

        param_grid: Pipeline parameter grids accepted by GridSearchCV.

        cv: Pair of (inner_folds, outer_folds).

        n_repeats: Number of stratified outer-CV partitions. Each repetition tests
            every unit once and retunes on each outer training fold.

        metrics: Scikit-learn scoring names used for outer-fold evaluation.

        scoring: Scoring name used to select parameters in the inner CV.

        balance_classes: Give each class equal total training weight in each
            classifier fit, including fits on shuffled labels. Requires a
            classifier that accepts `sample_weight` in `fit()`.

        n_permutations: Number of dataset-wide label permutations to get the empirical 
            chance performance distribution of the overall repeated-CV score. 
            `0` disables it.

        n_jobs: Number of parallel permutation workers.

        permutation_cache_dir: Optional cache for completed permutation draws
            when using reproducible seeds.

        checkpoint_dir: Optional cache for completed observed CV repetitions
            and the final full-data fit. Requires a fixed `random_state`.

        random_state: Seed for stratified folds and label permutations.
            Estimator randomness is configured in the pipeline.

    Returns:
        dict[str, Any]: A dictionary containing:

            - `final_model`: Pipeline fitted on all samples with
            original labels.

            - `cv_results`: Results from cross_validate with fold indices.
            Outer-test arrays under `test_<metric>` have shape
            (n_repeats * outer_folds,). One-based `repetition` and `outer_fold`
            arrays identify each score. `estimator` holds the fitted outer-fold
            searches with their own `best_params_`. `indices` contains
            `train` and `test` tuples of positional row index arrays in
            the same fold order.

            - `repetition_scores`: DataFrame indexed by one-based repetition,
              with one float column per requested metric (mean across outer folds).

            - `best_params`: Dictionary of parameters selected on
            all original data.

            - `runtime_fitting_s`: Wall-clock time (float, seconds)
              for the final full-data tuning and refitting.

            - `runtime_compute_s`: Recorded wall-clock time (float, seconds)
              covered by completed observed CV, permutation draws, and the
              final fit. Includes timings from reused checkpoints. Overlapping
              jobs contribute their shared time once.

            - `permutation_results`: Dataset-wide permutation results keyed by metric,
              empty when disabled. Each metric entry contains:

                - `observed_score`: Mean original outer-test score.
                - `permutation_scores`: Array of shape (n_permutations,).
                - `baseline_mean`: Mean of permutation_scores.
                - `pvalue`: One-sided empirical p-value, including
                ties and the plus-one correction.

    Raises:
        ValueError: If `balance_classes` conflicts with classifier support or
            weight settings, a permutation option is invalid, checkpointing
            lacks a fixed seed, permutation testing encounters non-finite outer
            scores, or scikit-learn rejects a fitting or scoring configuration.
    """
    if not isinstance(n_permutations, Integral) or n_permutations < 0:
        raise ValueError("n_permutations must be a non-negative integer.")
    if checkpoint_dir is not None and random_state is None:
        raise ValueError("Checkpointing requires a fixed random_state.")
    if balance_classes:
        pipeline = _enable_class_balancing(pipeline, param_grid)

    # the parameter tuning pipeline (inner CV)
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
    # the generalization evaluation (outer CV)
    outer_cv = RepeatedStratifiedKFold(
        n_splits=outer_folds, n_repeats=n_repeats, random_state=random_state
    )
    outer_splits = tuple(outer_cv.split(X, y))
    train_indices, test_indices = zip(*outer_splits)

    checkpoints = Memory(checkpoint_dir, verbose=0)


    score_folds = checkpoints.cache(_score_observed_folds)
    compute_intervals = []
    if checkpoint_dir is None:
        cv_results, interval = _call_with_compute_interval(score_folds, X, y, search, outer_splits, metrics)
        compute_intervals.append(interval)
    else:
        # Preserve the original split order while writing one checkpoint per repetition.
        repetitions = []
        for start in range(0, len(outer_splits), outer_folds):
            splits = outer_splits[start:start + outer_folds]
            results, interval = _call_with_compute_interval(score_folds, X, y, search, splits, metrics)
            repetitions.append(results)
            compute_intervals.append(interval)
        cv_results = {
            key: np.concatenate([repeat[key] for repeat in repetitions])
            for key in repetitions[0] if key != "estimator"
        }
        cv_results["estimator"] = list(
            chain.from_iterable(repeat["estimator"] for repeat in repetitions)
        )
    cv_results["indices"] = {"train": train_indices, "test": test_indices}

    cv_results["repetition"] = np.repeat(np.arange(1, n_repeats + 1), outer_folds)
    cv_results["outer_fold"] = np.tile(np.arange(1, outer_folds + 1), n_repeats)
    repetition_scores = pd.DataFrame(
        {
            metric: cv_results[f"test_{metric}"].reshape(n_repeats, outer_folds).mean(axis=1)
            for metric in metrics
        },
        index=pd.RangeIndex(1, n_repeats + 1, name="repetition"),
    )

    permutation_results = {}
    if n_permutations:
        observed_scores = {
            metric: float(cv_results[f"test_{metric}"].mean()) for metric in metrics
        }
        with parallel_config(backend="loky", inner_max_num_threads=1):
            permutation_results = _permutation_test(
                X, y, search, outer_cv, observed_scores,
                n_permutations=n_permutations, random_state=random_state, n_jobs=n_jobs,
                cache_dir=permutation_cache_dir, compute_intervals=compute_intervals,
            )

    fit_final_model = checkpoints.cache(_fit_final_model)
    final_fit, interval = _call_with_compute_interval(fit_final_model, X, y, search)
    final_model, best_params, final_fit_seconds = final_fit
    compute_intervals.append(interval)
    return {
        "final_model": final_model,
        "cv_results": cv_results,
        "repetition_scores": repetition_scores,
        "best_params": best_params,
        "runtime_fitting_s": final_fit_seconds,
        "runtime_compute_s": _recorded_compute_time(compute_intervals),
        "permutation_results": permutation_results,
    }


def _call_with_compute_interval(cached_function, *args):
    """Return a result with the wall-clock interval of its original computation."""
    started = time()
    reference = cached_function.call_and_shelve(*args)
    result = reference.get()
    metadata = getattr(reference, "metadata", None)
    if metadata is None:
        return result, (started, time())

    # Joblib records the duration and the timestamp when it writes the metadata.
    finished = metadata.get("time")
    duration = metadata.get("duration")
    if finished is None or duration is None:
        return result, None
    return result, (finished - duration, finished)


def _recorded_compute_time(intervals: list[tuple[float, float] | None]) -> float:
    """Measure the union of recorded intervals in seconds."""
    total = 0.0
    previous_end = float("-inf")
    for start, end in sorted(interval for interval in intervals if interval is not None):
        total += max(0.0, end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return total


def _score_observed_folds(X, y, search, splits, metrics):
    """Score observed folds and retain the fitted searches for inspection."""
    return cross_validate(
        search, X, y, cv=splits, scoring=metrics, return_estimator=True, error_score="raise",
    )


def _fit_final_model(X, y, search):
    """Save the final fit with the time spent tuning and refitting it."""
    start = perf_counter()
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, perf_counter() - start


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
    outer_cv: StratifiedKFold | RepeatedStratifiedKFold,
    observed_scores: dict[str, float],
    *,
    n_permutations: int,
    random_state: int | None,
    n_jobs: int = 1,
    cache_dir: str | Path | None = None,
    compute_intervals: list[tuple[float, float] | None] | None = None,
) -> dict[str, dict[str, float | np.ndarray]]:
    """Permutation test to get model's chance performance.

    It permute labels over the whole dataset before each run of nested CV.

    Args:
        X: Feature matrix of shape (n_units, n_features), unchanged by shuffling.
        y: Original labels of shape (n_units,).
        search: Grid search defining the inner CV and parameter selection.
        outer_cv: Splitter applied separately to each shuffled label vector.
        observed_scores: Dictionary mapping each metric name to its original
            mean outer-test score (float).
        n_permutations: Positive number of shuffled label vectors to evaluate.
        random_state: Seed for a sequence of independent label permutations.
        n_jobs: Number of parallel permutation workers.
        cache_dir: Optional directory for completed permutation scores.
        compute_intervals: Optional list to collect the wall-clock interval of
            each completed permutation, including loaded checkpoints.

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
    score_permutation = Memory(cache_dir, verbose=0).cache(_mean_cv_scores)
    null_scores = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_call_with_compute_interval)(
            score_permutation, X, rng.permutation(y), search, outer_cv, metrics,
        )
        for _ in range(n_permutations)
    )
    for i, (scores, interval) in enumerate(null_scores):
        if compute_intervals is not None:
            compute_intervals.append(interval)
        for metric in metrics:
            score = scores[metric]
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


def _mean_cv_scores(X, labels, search, splits, metrics):
    """Retune on each outer training set and average the held-out scores."""
    scores = cross_validate(search, X, labels, cv=splits, scoring=metrics, error_score="raise")
    return {metric: scores[f"test_{metric}"].mean() for metric in metrics}
