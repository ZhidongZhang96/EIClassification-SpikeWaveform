"""Measure associations and class differences for numeric features."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations, permutations
from math import factorial
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import PermutationMethod, mannwhitneyu, rankdata, ttest_ind
from sklearn.feature_selection import mutual_info_regression


def _finite_feature_pairs(
    values: np.ndarray,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield each pair's column indices and jointly finite samples."""
    for first, second in combinations(range(values.shape[1]), 2):
        x, y = values[:, first], values[:, second]
        complete = np.isfinite(x) & np.isfinite(y)
        yield first, second, x[complete], y[complete]


# -----------
# Feature Discriminations
# -----------

def analyze_feature_discrimination(
    features_df: pd.DataFrame,
    labels: np.ndarray,
    *,
    positive_label: str | int | float | np.generic,
) -> pd.DataFrame:
    """Summarize class differences in feature ranks and means.

    Args:
        features_df: Numeric values of shape (n_neurons, n_features).
        labels: One-dimensional binary class labels in feature row order.
        positive_label: Label treated as the positive group in both tests.

    Returns:
        DataFrame indexed by feature name, with one row per feature.

        - `u_statistic` (float): Mann–Whitney U statistic for the **positive** group.
        - `auc` (float): Direction-independent ROC AUC, the larger of the AUCs
          obtained using increasing and decreasing feature values as scores.
          Ranges from 0.5 to 1, or NaN if either group has no finite observations.
        - `u_p_value` (float): Two-sided Mann–Whitney permutation p-value.
        - `t_statistic` (float): Signed Welch t statistic, **positive** group first.
        - `t_p_value` (float): Two-sided Welch p-value.
        - `mean_difference` (float): Positive-group mean minus negative-group mean
          in the feature's original units.
        - `n_positive` (int): Count of finite measurements in the positive group.
        - `n_negative` (int): Count of finite measurements in the negative group.

    Raises:
        ValueError: Labels are missing, have the wrong shape or length, do
            not define two groups, or lack the specified positive label.
    """
    ranks = u_test_auc(features_df, labels, positive_label=positive_label)
    ranks["auc"] = np.maximum(ranks["auc"], 1 - ranks["auc"])       # regardeless of direction
    means = t_test(features_df, labels, positive_label=positive_label)
    return pd.concat(
        [
            ranks[["u_statistic", "auc", "p_value"]].rename(columns={"p_value": "u_p_value"}),
            means[["t_statistic", "p_value", "mean_difference", "n_positive", "n_negative"]]
            .rename(columns={"p_value": "t_p_value"}),
        ],
        axis=1,
    )


def u_test_auc(
    features_df: pd.DataFrame,
    labels: np.ndarray,
    *,
    n_permutations: int = 1000,
    positive_label: str | int | float | np.generic | None = None,
) -> pd.DataFrame:
    """Compare two groups using two-sided Mann-Whitney U and its ROC AUC equivalent.

    The permutation test shuffles class labels among finite observations
    while preserving group sizes. It enumerates assignments when there are
    at most 9,999 and otherwise draws 9,999 resamples with seed 0.

    Args:
        features_df: Numeric feature values of shape (n_samples, n_features).
            Nonfinite values are omitted separately for each feature.
        labels: One-dimensional binary labels in feature row order.
        positive_label: Label of the group whose values are ranked against
            the other group. Defaults to the second label in sorted order, e.g, 1 of [0,1].

    Returns:
        DataFrame with one row per feature. If a group has no finite
        observations, its feature's U statistic, AUC, and p-value are NaN.

        - `u_statistic`: Mann-Whitney U statistic for the positive group.
        - `auc`: U divided by the product of the group counts. This is the
          probability that a positive-group value ranks above a negative-group
          value, giving half credit for ties. Values below 0.5 indicate higher
          ranks in the negative group.
        - `p_value`: Two-sided Mann-Whitney U permutation p-value.
        - `n_positive`: Number of finite observations in the positive group.
        - `n_negative`: Number of finite observations in the negative group.

    Raises:
        ValueError: The labels are misaligned in length, are not one-dimensional,
            contain missing values, do not define two groups, or do not include
            the specified positive label.
    """
    method = PermutationMethod(n_resamples=n_permutations, batch=256, rng=0)
    rows = []
    for positive, negative in _labeled_feature_samples(features_df, labels, positive_label):
        n_pairs = positive.size * negative.size
        statistic = auc = p_value = np.nan
        if n_pairs:
            statistic, p_value = mannwhitneyu(
                positive, negative, alternative="two-sided", method=method
            )
            auc = statistic / n_pairs
        rows.append((statistic, auc, p_value, positive.size, negative.size))

    return pd.DataFrame(
        rows,
        index=features_df.columns,
        columns=["u_statistic", "auc", "p_value", "n_positive", "n_negative"],
    )


def t_test(
    features_df: pd.DataFrame,
    labels: np.ndarray,
    *,
    n_permutations:int = 1000,
    positive_label: str | int | float | np.generic | None = None,
) -> pd.DataFrame:
    """Compare feature means using the two-sided Welch t-test.

    Args:
        features_df: Numeric feature values of shape (n_samples, n_features).
            Nonfinite values are omitted separately for each feature.
        labels: One-dimensional binary labels in feature row order.
        positive_label: Label of the group used first in the mean difference.
            Defaults to the second label in sorted order.

    Returns:
        DataFrame with one row per feature. The t statistic and p-value are
        NaN if either group has fewer than two finite observations.

        - `t_statistic`: Signed Welch t statistic, positive group first.
        - `p_value`: Two-sided Welch t-test p-value.
        - `mean_difference`: Positive-group mean minus negative-group mean
          in the feature's original units, or NaN if either group is empty.
        - `n_positive`: Number of finite observations in the positive group.
        - `n_negative`: Number of finite observations in the negative group.

    Raises:
        ValueError: The labels are misaligned in length, are not one-dimensional,
            contain missing values, do not define two groups, or do not include
            the specified positive label.
    """
    method = PermutationMethod(n_resamples=n_permutations, batch=256, rng=0)
    rows = []
    for positive, negative in _labeled_feature_samples(features_df, labels, positive_label):
        mean_difference = np.nan
        if positive.size and negative.size:
            mean_difference = positive.mean() - negative.mean()

        statistic = p_value = np.nan
        if positive.size >= 2 and negative.size >= 2:
            result = ttest_ind(positive, negative, equal_var=False, alternative="two-sided", method=method)
            statistic, p_value = result.statistic, result.pvalue
        rows.append((statistic, p_value, mean_difference, positive.size, negative.size))

    return pd.DataFrame(
        rows,
        index=features_df.columns,
        columns=["t_statistic", "p_value", "mean_difference", "n_positive", "n_negative"],
    )


def _labeled_feature_samples(
    features_df: pd.DataFrame,
    labels: np.ndarray,
    positive_label: str | int | float | np.generic | None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Validate binary labels and yield finite group samples for each feature.

    Args:
        features_df: Numeric values with samples as rows and features as columns.
        labels: One-dimensional labels aligned positionally with the rows.
        positive_label: Positive-group label, or None to use the second sorted label.

    Yields:
        Two one-dimensional arrays of finite values in the feature's original
        units, with the positive group first and the negative group second.

    Raises:
        ValueError: Labels have the wrong shape or length, contain missing
            values, do not define two groups, or lack the requested label.
    """
    labels = np.asarray(labels)
    if labels.shape != (len(features_df),):
        raise ValueError("labels must be one-dimensional with one label per feature row.")
    if pd.isna(labels).any():
        raise ValueError("labels must not contain missing values.")

    classes = np.unique(labels)
    if classes.size != 2:
        raise ValueError("labels must contain exactly two distinct groups.")
    if positive_label is None:
        positive_label = classes[1]
    elif positive_label not in classes:
        raise ValueError(f"positive_label {positive_label!r} is not present in labels.")

    positive_rows = labels == positive_label
    for values in features_df.to_numpy(dtype=float, na_value=np.nan).T:
        finite = np.isfinite(values)
        yield values[positive_rows & finite], values[~positive_rows & finite]


# -----------
# Feature Associations
# -----------


def analyze_feature_associations(
    features_df: pd.DataFrame,
    *,
    n_permutations: int = 10_000,
    random_state: int | None = 0,
    p_adjust: Literal["holm"] | None = None,
) -> FeatureAssociations:
    """Estimate pairwise Spearman correlation and mutual information.

    Each pair uses the same rows with finite values in both features. Under
    the permutation null, neurons are assumed exchangeable across those rows.

    Args:
        features_df: Numeric values of shape (n_neurons, n_features) with
            unique feature names. Mutual information treats values as continuous.
        n_permutations: Number of random pairing permutations per tested
            pair. Use zero to compute only the estimates and counts.
        random_state: Seed for reproducible permutations. None uses fresh entropy.
        p_adjust: Optionally adjust p-values with Holm's method, separately
            for the unique testable pairs of each statistic.

    Returns:
        Symmetric feature matrices. Undefined statistics and the diagonals
        of the estimates and p-values are NaN. The count diagonal gives
        the number of finite rows per feature. MI requires four complete
        observations. A constant input with enough data has MI zero and
        p-value one.

    Raises:
        ValueError: Feature names are duplicated, n_permutations is outside
            the nonnegative integers, or p_adjust is unsupported.
    """
    columns = features_df.columns
    if not columns.is_unique:
        raise ValueError("Feature names must be unique.")
    if not isinstance(n_permutations, (int, np.integer)) or n_permutations < 0:
        raise ValueError("n_permutations must be a nonnegative integer.")
    if p_adjust not in (None, "holm"):
        raise ValueError("p_adjust must be None or 'holm'.")

    values = features_df.to_numpy(dtype=float, na_value=np.nan)
    shape = (len(columns), len(columns))
    spearman = np.full(shape, np.nan)
    mi = np.full(shape, np.nan)
    n_obs = np.zeros(shape, dtype=int)
    spearman_p = np.full(shape, np.nan) if n_permutations else None
    mi_p = np.full(shape, np.nan) if n_permutations else None
    rng = np.random.default_rng(random_state)

    np.fill_diagonal(n_obs, np.isfinite(values).sum(axis=0))

    # A fixed traversal gives each named pair the same shuffles and MI
    # estimator orientation when the display order of the features changes.
    column_order = sorted(range(len(columns)), key=lambda idx: repr(columns[idx]))
    for left, right, x, y in _finite_feature_pairs(values[:, column_order]):
        first, second = column_order[left], column_order[right]
        n_obs[first, second] = n_obs[second, first] = x.size
        if x.size < 2:
            continue
        if np.all(x == x[0]) or np.all(y == y[0]):
            if x.size >= 4:
                mi[first, second] = mi[second, first] = 0.0
                if mi_p is not None:
                    mi_p[first, second] = mi_p[second, first] = 1.0
            continue

        # With both sets of ranks fixed, the Spearman denominator is invariant.
        x_ranks = rankdata(x) - (x.size + 1) / 2
        y_ranks = rankdata(y) - (y.size + 1) / 2
        rank_product = x_ranks @ y_ranks
        rho = rank_product / (np.linalg.norm(x_ranks) * np.linalg.norm(y_ranks))
        spearman[first, second] = spearman[second, first] = np.clip(rho, -1.0, 1.0)

        estimate_mi = x.size >= 4
        if estimate_mi:
            observed_mi = _estimate_mutual_information(x, y)
            mi[first, second] = mi[second, first] = observed_mi
        if spearman_p is None:
            continue

        spearman_hits = mi_hits = 0
        for _ in range(n_permutations):
            order = rng.permutation(x.size)
            spearman_hits += abs(x_ranks @ y_ranks[order]) >= abs(rank_product)
            if estimate_mi:
                mi_hits += _estimate_mutual_information(x, y[order]) >= observed_mi
        spearman_p[first, second] = spearman_p[second, first] = (
            (1 + spearman_hits) / (1 + n_permutations)
        )
        if estimate_mi and mi_p is not None:
            mi_p[first, second] = mi_p[second, first] = (1 + mi_hits) / (1 + n_permutations)

    def as_frame(matrix: np.ndarray | None) -> pd.DataFrame | None:
        if matrix is None:
            return None
        return pd.DataFrame(matrix, index=columns, columns=columns)

    return FeatureAssociations(
        spearman=pd.DataFrame(spearman, index=columns, columns=columns),
        mi=pd.DataFrame(mi, index=columns, columns=columns),
        n_obs=pd.DataFrame(n_obs, index=columns, columns=columns),
        spearman_p=as_frame(spearman_p),
        mi_p=as_frame(mi_p),
        spearman_p_adjusted=as_frame(_holm_adjusted(spearman_p)) if p_adjust == "holm" else None,
        mi_p_adjusted=as_frame(_holm_adjusted(mi_p)) if p_adjust == "holm" else None,
        n_permutations=n_permutations,
        random_state=random_state,
    )


@dataclass(frozen=True)
class FeatureAssociations:
    """Feature-by-feature matrices in input column order.

    Each DataFrame has shape (n_features, n_features). Its index and columns
    are the feature names, and each cell refers to the corresponding pair.

    Attributes:
        spearman: Signed Spearman rank correlation coefficients (unitless).
        mi: Estimated mutual information (bits).
        n_obs: Counts of jointly finite neuron rows (integers).
        spearman_p: Two-sided permutation p-values, or None without shuffling.
        mi_p: Upper-tail permutation p-values, or None without shuffling.
        spearman_p_adjusted: Holm-adjusted Spearman p-values, if requested.
        mi_p_adjusted: Holm-adjusted MI p-values, if requested.
        n_permutations: Number of shuffles drawn per tested pair.
        random_state: Seed used to generate shuffles, or None for an unseeded run.
    """

    spearman: pd.DataFrame
    mi: pd.DataFrame
    n_obs: pd.DataFrame
    spearman_p: pd.DataFrame | None
    mi_p: pd.DataFrame | None
    spearman_p_adjusted: pd.DataFrame | None
    mi_p_adjusted: pd.DataFrame | None
    n_permutations: int
    random_state: int | None


def spearman_corr(features_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise Spearman rank correlations.

    Args:
        features_df (pd.DataFrame):
            Numeric feature values of shape (n_samples, n_features).
            Each pair uses rows where both features are finite.

    Returns:
        Square DataFrame indexed by feature names on both axes. Each column
        contains its feature's unitless rank correlations with all features.
    """
    finite_features = features_df.replace([np.inf, -np.inf], np.nan)
    corr_matrix = finite_features.corr(method="spearman", min_periods=2)
    return corr_matrix


def mutual_info(features_df: pd.DataFrame) -> pd.DataFrame:
    """Estimate mutual information between pairs of continuous features.

    Estimates use three nearest neighbors and a fixed random seed for ties.

    Args:
        features_df (pd.DataFrame):
            Numeric feature values of shape (n_samples, n_features).
            Each pair uses rows where both features are finite.

    Returns:
        Symmetric DataFrame indexed by feature names on both axes. Each
        column contains its feature's estimated mutual information in bits
        with the other features. The diagonal and pairs with fewer than four
        observations are NaN. A constant feature contributes zero mutual
        information when there are enough observations.
    """
    values = features_df.to_numpy(dtype=float, na_value=np.nan)
    columns = features_df.columns
    matrix = np.full((len(columns), len(columns)), np.nan)

    for first, second, x, y in _finite_feature_pairs(values):
        if x.size < 4:
            continue
        if np.all(x == x[0]) or np.all(y == y[0]):
            estimate = 0.0
        else:
            estimate = _estimate_mutual_information(x, y)
        matrix[first, second] = matrix[second, first] = estimate

    return pd.DataFrame(matrix, index=columns, columns=columns)


def _estimate_mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Estimate MI in bits for two finite, nonconstant samples of size ≥ 4."""
    estimate_nats = mutual_info_regression(x[:, None], y, n_neighbors=3, random_state=0)[0]
    return estimate_nats / np.log(2)


def matrix_alignment_p_value(
    first: pd.DataFrame,
    second: pd.DataFrame,
    *,
    method: Literal["spearman", "pearson"] = "spearman",
    n_permutations: int = 10_000,
    random_state: int | None = 0,
) -> float:
    """Test matrix alignment by relabeling both axes of the second matrix.

    Args:
        first: Symmetric association matrix indexed by feature on both axes.
            Each column gives that feature's associations with all features.
        second: Symmetric matrix with the same layout as `first`. The two
            matrices may contain different sets of features.
        method: Correlation statistic for the unique off-diagonal entries.
        n_permutations: Positive permutation budget. Enumerate all label
            orders when their count fits the budget.
        random_state: Seed for Monte Carlo permutations, or None for fresh
            entropy.

    Returns:
        Unadjusted, two-sided permutation p-value. Omit features with no
        finite off-diagonal values among the shared labels in either matrix.
        Return NaN when a retained triangle is incomplete, either entry vector
        is constant, or fewer than two pairs are available.

    Raises:
        ValueError: The permutation budget is outside the positive integers
            or the correlation method is unsupported.
    """
    if not isinstance(n_permutations, (int, np.integer)) or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer.")
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'.")

    features = first.columns.intersection(second.columns).sort_values()
    x = first.loc[features, features].to_numpy(dtype=float)
    y = second.loc[features, features].to_numpy(dtype=float)
    available_x, available_y = np.isfinite(x), np.isfinite(y)
    np.fill_diagonal(available_x, False)
    np.fill_diagonal(available_y, False)
    available = available_x.any(axis=1) & available_y.any(axis=1)
    x, y = x[np.ix_(available, available)], y[np.ix_(available, available)]
    rows, columns = np.triu_indices(len(x), k=1)
    x_entries, y_entries = x[rows, columns], y[rows, columns]
    if len(rows) < 2 or not (np.isfinite(x_entries).all() and np.isfinite(y_entries).all()):
        return np.nan
    if np.ptp(x_entries) == 0 or np.ptp(y_entries) == 0:
        return np.nan

    if method == "spearman":
        x_entries, y_entries = rankdata(x_entries), rankdata(y_entries)
    x_centered = x_entries - x_entries.mean()
    y_centered = y_entries - y_entries.mean()
    scale = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    observed = abs(x_centered @ y_centered / scale)
    centered_matrix = np.zeros_like(y)
    centered_matrix[rows, columns] = centered_matrix[columns, rows] = y_centered

    n_orders = factorial(len(x))
    exact = n_orders <= n_permutations
    if exact:
        orders = permutations(range(len(x)))
    else:
        rng = np.random.default_rng(random_state)
        orders = (rng.permutation(len(x)) for _ in range(n_permutations))
    hits = 0
    for order in orders:
        indices = np.asarray(order)
        shuffled = centered_matrix[indices[rows], indices[columns]]
        shuffled_correlation = x_centered @ shuffled / scale
        hits += abs(shuffled_correlation) >= observed - 1e-12
    return float(hits / n_orders if exact else (hits + 1) / (n_permutations + 1))


def mi_rho_alignment(
    result: FeatureAssociations,
    *,
    n_permutations: int = 10_000,
    random_state: int | None = 0,
) -> tuple[float, float]:
    """Measure and test rank alignment between MI and absolute Spearman rho.

    Compute Spearman's rho across the unique, finite feature pairs. For the
    two-sided test, relabel both axes of the MI matrix together while holding
    the Spearman matrix fixed. This preserves pairs that share a feature.
    The null is that the relative feature labeling is exchangeable.

    Args:
        result: Matched correlation and MI matrices for the same features.
        n_permutations: Maximum number of label permutations. Enumerate all
            permutations when they fit in this budget.
        random_state: Seed for the Monte Carlo test when enumeration exceeds
            the budget. None uses fresh entropy.

    Returns:
        A tuple of the signed Spearman coefficient and its two-sided
        permutation p-value. The coefficient is NaN when fewer than three
        finite pairs are available or either set of values is constant. The
        p-value is also NaN when either triangle is incomplete.

    Raises:
        ValueError: The permutation budget is outside the positive integers.
    """
    if not isinstance(n_permutations, (int, np.integer)) or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer.")

    mi = result.mi.to_numpy()
    rows, cols = np.triu_indices_from(mi, k=1)
    rho = np.abs(result.spearman.to_numpy()[rows, cols])
    pair_mi = mi[rows, cols]
    finite = np.isfinite(rho) & np.isfinite(pair_mi)
    rho, pair_mi = rho[finite], pair_mi[finite]
    if rho.size < 3:
        return np.nan, np.nan
    # Identical coefficients may differ slightly across feature pairs.
    if np.ptp(rho) <= 4 * np.finfo(float).eps or np.ptp(pair_mi) == 0:
        return np.nan, np.nan

    rho_ranks = rankdata(rho)
    mi_ranks = rankdata(pair_mi)
    rho_ranks -= rho_ranks.mean()
    mi_ranks -= mi_ranks.mean()
    observed = rho_ranks @ mi_ranks
    scale = np.linalg.norm(rho_ranks) * np.linalg.norm(mi_ranks)
    coefficient = float(np.clip(observed / scale, -1, 1))
    if not finite.all():
        return coefficient, np.nan

    # Relabeling preserves both sets of ranks and their norms. Compare the
    # absolute rank dot products to count both tails without reranking.
    mi_rank_matrix = np.zeros_like(mi, dtype=float)
    mi_rank_matrix[rows, cols] = mi_rank_matrix[cols, rows] = mi_ranks
    cutoff = abs(observed)
    n_features = mi.shape[0]
    n_orders = factorial(n_features)
    exact = n_orders <= n_permutations
    if exact:
        orders = permutations(range(n_features))
    else:
        rng = np.random.default_rng(random_state)
        orders = (rng.permutation(n_features) for _ in range(n_permutations))

    hits = 0
    for order in orders:
        indices = np.asarray(order)
        shuffled = mi_rank_matrix[indices[rows], indices[cols]]
        hits += abs(rho_ranks @ shuffled) >= cutoff
    if exact:
        return coefficient, float(hits / n_orders)
    return coefficient, float((1 + hits) / (1 + n_permutations))



def _holm_adjusted(p_values: np.ndarray | None) -> np.ndarray | None:
    """Adjust the finite off-diagonal tests once and mirror their values."""
    if p_values is None:
        return None
    rows, cols = np.triu_indices_from(p_values, k=1)
    complete = np.isfinite(p_values[rows, cols])
    rows, cols = rows[complete], cols[complete]
    order = np.argsort(p_values[rows, cols])
    rows, cols = rows[order], cols[order]
    factors = np.arange(rows.size, 0, -1)
    adjusted = np.minimum(np.maximum.accumulate(p_values[rows, cols] * factors), 1.0)
    matrix = np.full_like(p_values, np.nan)
    matrix[rows, cols] = matrix[cols, rows] = adjusted
    return matrix
