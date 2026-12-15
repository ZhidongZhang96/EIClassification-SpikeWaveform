"""Fit waveform feature sets and write the tables used by the model notebooks."""

import json
from itertools import combinations
from pathlib import Path
from typing import Literal

import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs, parallel_config

from neuron_ei.data import load_proceed_dataset
from neuron_ei.features import IGNORED_FEATURES_BY_DATASET, WaveformFeatures
from neuron_ei.models import knn, logistic_regression, svm, train_and_evaluate, xgboost

METRICS = ("roc_auc", "balanced_accuracy")


def default_models():
    """Build fresh pipelines, tuning grids and class-weight flags.

    Returns:
        Mapping from model name to (Pipeline, parameter grid, bool).

        - `logistic_regression`: Logistic regression with balanced weights.
        - `svm`: Support vector classifier with balanced weights.
        - `xgboost`: Boosted trees with balanced weights.
        - `knn`: Nearest neighbors with unweighted training samples.
    """
    return {
        module.__name__.split(".")[-1]: (
            module.build_pipeline(), module.get_param_grid(), module is not knn
        )
        for module in (logistic_regression, svm, xgboost, knn)
    }


def _prepare_features(dataset_id):
    """Return zero-filled features and binary labels in the original unit order.

    Args:
        dataset_id: Cohort ID for the prepared waveform artifact.

    Returns:
        A feature DataFrame (n_units, n_features), one float column per retained
        waveform feature in its native units, and an integer Series (n_units,)
        with 1 for the source positive class. Both are indexed by unit ID.
    """
    dataset = load_proceed_dataset(dataset_id)
    features = WaveformFeatures(
        dataset["waveforms"], dataset["original_waveforms"], dataset["fs_hz"]
    ).results
    features.index = pd.Index(dataset["unit_id"], name="unit_id")
    features = features.drop(columns=list(IGNORED_FEATURES_BY_DATASET.get(dataset_id, ())))
    labels = pd.Series(dataset["labels"], index=features.index, name="source_label")
    y = labels.eq(dataset["positive_label"]).astype(int)
    print(f"{dataset_id} ({dataset['source']}), positive class {dataset['positive_label']}")
    print(pd.crosstab(dataset["regions"], labels, margins=True))
    print("Missing waveform values before zero fill")
    print(features.isna().groupby(labels).sum())
    return features.fillna(0), y


def _select_sets(columns, feature_sets, sizes):
    """Enumerate eligible subsets or filter the requested sets by predictor count."""
    if feature_sets is None:
        return {
            " + ".join(subset): list(subset)
            for size in sizes for subset in combinations(columns, size)
        }
    sets = {}
    for name, requested in feature_sets.items():
        selected = list(columns) if requested is None else requested
        if len(selected) in sizes:
            sets[name] = selected
    return sets


def fit_feature_sets(
    dataset_id: str,
    output_root: Path,
    *,
    analysis: Literal["observed", "permutation", "sweep"],
    models: dict,
    feature_sets: dict[str, list[str] | None] | None = None,
    min_features: int = 2,
    cv: tuple[int, int] = (4, 5),
    n_repeats: int = 50,
    n_permutations: int = 0,
    n_jobs: int = 1,
    seed: int = 42,
) -> None:
    """Fit one cohort and export fold, repetition, summary and optional null scores.

    Args:
        dataset_id: Prepared cohort ID.
        output_root: Dataset directory under `out/`, shared by all three analyses.
        analysis: Single-feature observed CV, label permutations or subset sweep.
        models: All or a subset of the entries documented in `default_models`.
        feature_sets: Optional mapping of set names to predictor names.

            - Each key (str) names one set. Its value is a list of column names
              (length n_predictors), or None for all retained predictors.

        min_features: Smallest eligible subset size for a sweep.
        cv: Inner and outer fold counts, in that order.
        n_repeats: Partitions per observed or permuted dataset.
        n_permutations: Number of dataset-wide shuffles for permutation analysis.
        n_jobs: Concurrent sets in a sweep or shuffles in a permutation test.
        seed: Split and permutation seed.

    Raises:
        ValueError: Invalid analysis, inconsistent permutation settings or no eligible sets.
    """
    if analysis not in ("observed", "permutation", "sweep"):
        raise ValueError(f"Unknown analysis: {analysis}")
    if analysis == "sweep" and min_features < 1:
        raise ValueError("A sweep requires nonempty feature sets.")
    if n_permutations < 0 or (analysis == "permutation") != (n_permutations > 0):
        raise ValueError("Only permutation analysis requires a positive permutation count.")

    sweep = analysis == "sweep"
    model_dir = output_root / "discrimination" / "model"
    output = output_root / "feature_set_sweep" if sweep else model_dir / analysis
    X, y = _prepare_features(dataset_id)
    sizes = range(min_features, X.shape[1] + 1) if sweep else (1,)
    sets = _select_sets(X.columns, feature_sets, sizes)
    if not sets:
        raise ValueError(f"No eligible feature sets for {analysis}.")

    def evaluate_set(name, columns):
        """Collect fold scores, repetition means, fit metadata and null means for one set."""
        selected = X[columns]
        folds, scores, runtimes, nulls = [], [], [], []
        for model, (pipeline, grid, weighted) in models.items():
            print(f"Evaluating {name} with {model}", flush=True)
            result = train_and_evaluate(
                selected, y, pipeline, grid, cv=cv, n_repeats=n_repeats,
                metrics=METRICS, balance_classes=weighted, random_state=seed,
                n_permutations=n_permutations, n_jobs=n_jobs if n_permutations else 1,
                checkpoint_dir=output_root / ".fit_cache",
                permutation_cache_dir=model_dir / ".null_cache" if n_permutations else None,
            )
            cv_results = result["cv_results"]
            folds.append(pd.DataFrame({
                "feature_set": name, "n_features": selected.shape[1], "model": model,
                "repetition": cv_results["repetition"], "outer_fold": cv_results["outer_fold"],
                **{metric: cv_results[f"test_{metric}"] for metric in METRICS},
                "best_params": [search.best_params_ for search in cv_results["estimator"]],
            }))
            scores.append(result["repetition_scores"].reset_index().assign(
                feature_set=name, n_features=selected.shape[1], model=model,
            ))
            runtimes.append({
                "feature_set": name, "model": model,
                "balanced_sample_weights": weighted,
                "final_best_params": result["best_params"],
                "runtime_fitting_s": result["runtime_fitting_s"],
                "runtime_compute_s": result["runtime_compute_s"],
            })
            if n_permutations:
                permutation = result["permutation_results"]
                nulls.append(pd.DataFrame({
                    "feature_set": name, "n_features": selected.shape[1], "model": model,
                    "permutation": range(1, n_permutations + 1),
                    **{metric: permutation[metric]["permutation_scores"] for metric in METRICS},
                }))
                runtimes[-1].update({
                    f"{metric}_permutation_{field}": permutation[metric][field]
                    for metric in METRICS for field in ("observed_score", "pvalue")
                })
        return folds, scores, runtimes, nulls

    # Parallelize only one axis. A permutation worker already fits all CV splits.
    if sweep:
        workers = min(effective_n_jobs(n_jobs), len(sets))
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=workers, verbose=5)(
                delayed(evaluate_set)(name, columns) for name, columns in sets.items()
            )
    else:
        results = [evaluate_set(name, columns) for name, columns in sets.items()]

    _write_scores(output, results, sets, sweep, n_repeats, n_permutations, seed)


def _write_scores(output, results, sets, sweep, n_repeats, n_permutations, seed):
    """Aggregate repeated CV means and retain the separate CSV layouts for both notebooks."""
    folds, repetitions, runtimes, nulls = (
        [item for group in groups for item in group] for groups in zip(*results, strict=True)
    )
    keys = ["feature_set", "model"]
    observed = pd.concat(repetitions, ignore_index=True)
    grouped = observed.groupby(keys, sort=False)
    summary = grouped[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    if sweep:
        summary = summary.assign(n_features=grouped["n_features"].first(), n_repeats=grouped.size())
    summary = summary.join(pd.DataFrame(runtimes).set_index(keys))
    if not sweep:
        summary["n_repeats"] = n_repeats
        summary["n_permutations"] = n_permutations
    summary["split_seed"] = seed
    summary["feature_columns"] = summary.index.get_level_values("feature_set").map(
        {name: json.dumps(list(columns)) for name, columns in sets.items()}
    )
    if sweep:
        summary = summary.sort_values(["n_features", *keys])

    output.mkdir(parents=True, exist_ok=True)
    prefix = "" if sweep else "single_feature_"
    pd.concat(folds, ignore_index=True).to_csv(output / f"{prefix}fold_scores.csv", index=False)
    observed.to_csv(output / f"{prefix}repetition_scores.csv", index=False)
    if nulls:
        null_scores = pd.concat(nulls, ignore_index=True)
        null_scores.to_csv(output / "single_feature_permutation_scores.csv", index=False)
        grouped_null = null_scores.groupby(keys)[list(METRICS)]
        bounds = grouped_null.quantile([0.025, 0.975]).unstack()
        bounds.columns = [f"{metric}_null_q{q:g}" for metric, q in bounds.columns]
        null_stats = grouped_null.agg(["mean", "std"])
        null_stats.columns = [f"{metric}_null_{stat}" for metric, stat in null_stats.columns]
        summary = summary.join(bounds).join(null_stats)
    summary.to_csv(output / ("feature_set_summary.csv" if sweep else "single_feature_summary.csv"))
