from dataclasses import replace
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression

from neuron_ei.features.analysis import (
    analyze_feature_associations,
    analyze_feature_discrimination,
    mi_rho_alignment,
    mutual_info,
    t_test,
    u_test_auc,
)
from neuron_ei.features.plot import (
    plot_association_heatmap,
    plot_feature_discrimination_auc,
    plot_matrix,
    plot_mi_vs_spearman,
    plot_single_feature_scores,
)


def test_association_estimates_and_complete_pair_counts():
    x = np.linspace(-1, 1, 101)
    features = pd.DataFrame({
        "x": x, "cubic": x**3, "square": x**2, "constant": 1,
        "sparse": np.r_[0.0, 1.0, 2.0, np.full(98, np.inf)],
    })
    features.loc[0, "cubic"] = np.nan
    result = analyze_feature_associations(features, n_permutations=0)

    for matrix in (result.spearman, result.mi, result.n_obs):
        pd.testing.assert_frame_equal(matrix, matrix.T)
        assert matrix.columns.equals(features.columns)
    assert np.isnan(np.diag(result.spearman)).all()
    assert result.spearman.at["x", "cubic"] == pytest.approx(1)
    assert result.spearman.at["x", "square"] == pytest.approx(0, abs=0.02)
    assert result.mi.at["x", "square"] > 0.5
    assert result.n_obs.at["x", "cubic"] == 100
    assert result.n_obs.at["cubic", "sparse"] == 2
    assert np.isnan(result.mi.at["cubic", "sparse"])
    assert np.isnan(result.spearman.at["x", "constant"])
    assert result.mi.at["x", "constant"] == 0
    assert result.n_obs.at["sparse", "sparse"] == 3
    assert result.spearman_p is None
    assert result.mi_p is None
    assert result.spearman_p_adjusted is None
    assert result.mi_p_adjusted is None


def test_pair_p_values_match_the_same_reference_shuffles():
    x = np.array([1, 1, 2, 4, 5, 6, 8, 9, 10], dtype=float)
    y = np.array([4, 2, 1, 8, 5, 4, 8, 9, 1], dtype=float)
    seed, n_permutations = 12, 31
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(x.size) for _ in range(n_permutations)]

    def estimate_mi(values):
        return mutual_info_regression(x[:, None], values, n_neighbors=3, random_state=0)[0]

    observed_rho = abs(spearmanr(x, y).statistic)
    observed_mi = estimate_mi(y)
    rho_hits = sum(abs(spearmanr(x, y[order]).statistic) >= observed_rho for order in orders)
    mi_hits = sum(estimate_mi(y[order]) >= observed_mi for order in orders)

    features = pd.DataFrame({"x": np.r_[x, np.inf], "y": np.r_[y, 0]})
    result = analyze_feature_associations(features, n_permutations=n_permutations, random_state=seed)
    repeated = analyze_feature_associations(features, n_permutations=n_permutations, random_state=seed)
    assert result.spearman_p.at["x", "y"] == (1 + rho_hits) / (1 + n_permutations)
    assert result.mi_p.at["x", "y"] == (1 + mi_hits) / (1 + n_permutations)
    for matrix, repeated_matrix in ((result.spearman_p, repeated.spearman_p), (result.mi_p, repeated.mi_p)):
        pd.testing.assert_frame_equal(matrix, repeated_matrix)
        pd.testing.assert_frame_equal(matrix, matrix.T)
        assert np.isnan(np.diag(matrix)).all()
    assert result.random_state == seed
    assert result.n_permutations == n_permutations


def test_holm_adjusts_only_testable_unique_pairs_within_each_measure():
    x = np.arange(12, dtype=float)
    features = pd.DataFrame({"x": x, "reverse": -x, "square": x**2, "constant": 1})
    result = analyze_feature_associations(features, n_permutations=31, p_adjust="holm")
    assert np.isnan(result.spearman_p.at["x", "constant"])
    assert result.mi_p.at["x", "constant"] == 1

    upper = np.triu_indices(len(features.columns), k=1)
    for raw, adjusted in (
        (result.spearman_p, result.spearman_p_adjusted),
        (result.mi_p, result.mi_p_adjusted),
    ):
        raw_pairs = raw.to_numpy()[upper]
        adjusted_pairs = adjusted.to_numpy()[upper]
        testable = np.isfinite(raw_pairs)
        sorted_indices = np.argsort(raw_pairs[testable])
        sorted_raw = raw_pairs[testable][sorted_indices]
        expected = np.minimum(np.maximum.accumulate(sorted_raw * np.arange(testable.sum(), 0, -1)), 1)
        np.testing.assert_allclose(adjusted_pairs[testable][sorted_indices], expected)
        assert np.isnan(adjusted_pairs[~testable]).all()
        pd.testing.assert_frame_equal(adjusted, adjusted.T)


@pytest.mark.parametrize(("positive_label", "directional_auc"), [("PV", 1 / 9), ("PYR", 8 / 9)])
def test_discrimination_auc_is_independent_of_positive_class(positive_label, directional_auc):
    features = pd.DataFrame({"width": [1, 2, 4, 3, 6, 5, np.nan]})
    labels = np.array(["PV"] * 3 + ["PYR"] * 4)
    result = analyze_feature_discrimination(features, labels, positive_label=positive_label)
    u = u_test_auc(features, labels, positive_label=positive_label)
    t = t_test(features, labels, positive_label=positive_label)

    assert u.at["width", "auc"] == pytest.approx(directional_auc)
    assert result.at["width", "auc"] == pytest.approx(8 / 9)
    u = u.drop(columns="auc").rename(columns={"p_value": "u_p_value"})
    t = t.rename(columns={"p_value": "t_p_value"})
    pd.testing.assert_frame_equal(result[u.columns], u)
    pd.testing.assert_frame_equal(result[t.columns], t)


def test_discrimination_uses_the_exact_label_permutation_p_value_with_ties():
    features = pd.DataFrame({"width": [1, 1, 2, 3, 4, 4, np.nan]})
    labels = np.array(["PV"] * 3 + ["PYR"] * 4)
    result = analyze_feature_discrimination(features, labels, positive_label="PV")

    assert result.at["width", "u_statistic"] == 0
    assert result.at["width", "auc"] == 1
    # Two of the 20 three-versus-three assignments are as extreme as observed.
    assert result.at["width", "u_p_value"] == pytest.approx(2 / 20)


@pytest.mark.parametrize("datasets", [["R1-NC"], ["R1-NC", "M2-NC"]])
def test_auc_plot_places_significance_stars_at_bar_ends(datasets):
    features = ["duration_ms", "width_ms", "re_slope", "amplitude", "end_slope"]
    auc = pd.DataFrame({dataset: [0.8, 0.9, 0.7, 0.6, np.nan] for dataset in datasets}, index=features)
    p_values = pd.DataFrame({
        "R1-NC": [0.0005, 0.001, 0.01, 0.05, 0.0005],
        "M2-NC": [0.05, 0.03, 0.05, 0.004, 0.0005],
    }, index=features)
    expected = {"R1-NC": [(0, "***"), (1, "**"), (2, "*")], "M2-NC": [(1, "*"), (3, "**")]}
    fig, ax = plot_feature_discrimination_auc(
        auc, p_values[datasets], {"R1-NC": "tab:blue", "M2-NC": "tab:green"}, title="Test",
    )
    try:
        annotated = [label for label in ax.texts
                     if label.xycoords == "data" and label.get_text().startswith("*")]
        expected_annotations = [(bars[index], stars)
                                for dataset, bars in zip(datasets, ax.containers, strict=True)
                                for index, stars in expected[dataset]]
        assert [label.get_text() for label in annotated] == [stars for _, stars in expected_annotations]
        for label, (bar, _) in zip(annotated, expected_annotations, strict=True):
            assert label.xy == pytest.approx((bar.get_x() + bar.get_width(), bar.get_y() + bar.get_height() / 2))
            assert label.xyann[0] > 0
    finally:
        plt.close(fig)


def test_single_feature_plot_draws_gridlines_between_feature_labels():
    scores = pd.DataFrame({
        "feature_set": ["duration_ms", "width_ms", "amplitude"],
        "model": "logistic_regression",
        "n_features": 1,
        "outer_fold": 1,
        "roc_auc": [0.8, 0.9, 0.7],
    })
    fig, ax = plot_single_feature_scores(scores, metric="roc_auc", dataset_name="R1-NC")
    try:
        fig.canvas.draw()
        np.testing.assert_array_equal(ax.get_yticks(), [0, 1, 2])
        assert not any(line.get_visible() for line in ax.get_ygridlines())
        separators = [
            tick.get_loc() for tick in ax.yaxis.get_minor_ticks() if tick.gridline.get_visible()
        ]
        np.testing.assert_array_equal(separators, [0.5, 1.5])
    finally:
        plt.close(fig)


def test_single_feature_plot_keeps_blank_rows_in_shared_feature_order():
    scores = pd.DataFrame({
        "feature_set": ["duration_ms", "width_ms", "duration_ms", "width_ms"],
        "model": "logistic_regression",
        "n_features": 1,
        "repetition": [1, 1, 2, 2],
        "roc_auc": [0.8, 0.9, 0.8, 0.9],
    })
    reference = pd.Series({"width_ms": 0.87, "rep_time_ms": np.nan})
    fig, ax = plot_single_feature_scores(
        scores, metric="roc_auc", dataset_name="R1-NC", u_test_auc=reference,
        feature_order=["width_ms", "rep_time_ms", "duration_ms", "end_slope"],
    )
    try:
        assert [label.get_text() for label in ax.get_yticklabels()] == [
            "Width", "Rep. time", "Duration", "End-slope",
        ]
        model_errorbar, = ax.containers
        np.testing.assert_array_equal(np.rint(model_errorbar.lines[0].get_ydata(orig=False)), [2, 0])
        u_points = next(line for line in ax.lines if line.get_label() == "Mann–Whitney U (model-free)")
        np.testing.assert_array_equal(np.rint(u_points.get_ydata(orig=False)), [0])
    finally:
        plt.close(fig)


def test_single_feature_plot_shows_u_auc_as_points_alongside_cv_scores():
    scores = pd.DataFrame({
        "feature_set": ["duration_ms", "duration_ms", "width_ms", "width_ms"],
        "model": "logistic_regression",
        "n_features": 1,
        "repetition": [1, 2, 1, 2],
        "roc_auc": [0.7, 0.9, 0.8, 1.0],
    })
    reference = pd.Series({"width_ms": 0.88, "duration_ms": 0.77, "amplitude": np.nan})
    fig, ax = plot_single_feature_scores(
        scores, metric="roc_auc", dataset_name="R1-NC", u_test_auc=reference, marker="o",
    )
    try:
        assert ax.get_xlabel() == "ROC AUC"
        assert [label.get_text() for label in ax.get_yticklabels()] == ["Duration", "Width"]
        u_points = next(line for line in ax.lines if line.get_label() == "Mann–Whitney U (model-free)")
        np.testing.assert_allclose(u_points.get_xdata(), [0.88, 0.77])
        np.testing.assert_allclose(np.diff(u_points.get_ydata()), [-1])
        model_errorbar, = ax.containers
        assert model_errorbar.lines[0].get_marker() == "o"
        np.testing.assert_allclose(model_errorbar.lines[0].get_xdata(orig=False), [0.8, 0.9])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("with_scores", [True, False])
def test_single_feature_plot_draws_only_available_permutation_scores(with_scores):
    observed = pd.DataFrame({
        "feature_set": ["duration_ms", "duration_ms", "width_ms", "width_ms"],
        "model": ["logistic_regression", "logistic_regression", "svm", "svm"],
        "n_features": 1,
        "repetition": [1, 2, 1, 2],
        "roc_auc": [0.7, 0.9, 0.8, 1.0],
    })
    permutations = pd.DataFrame({
        "feature_set": ["duration_ms", "duration_ms"],
        "model": "logistic_regression",
        "roc_auc": [0.4, 0.6],
    })
    fig, ax = plot_single_feature_scores(
        observed, metric="roc_auc", dataset_name="M1-NC",
        null_scores=permutations if with_scores else permutations.iloc[:0],
    )
    try:
        bands = [collection for collection in ax.collections if collection.get_linewidths()[0] == 5]
        assert len(bands) == int(with_scores)
        assert len(ax.containers) == 2
        legend = [label.get_text() for label in ax.get_legend().get_texts()]
        assert any("Permutation mean" in label for label in legend) == with_scores
        if with_scores:
            np.testing.assert_allclose(bands[0].get_segments()[0][:, 0], [0.405, 0.595])
    finally:
        plt.close(fig)


def test_heatmap_stars_and_labels_follow_the_selected_p_value_matrix():
    columns = ["duration_ms", "width_ms", "re_slope", "custom"]
    x = np.arange(12)
    result = analyze_feature_associations(
        pd.DataFrame(dict.fromkeys(columns, x)), n_permutations=0
    )
    probabilities = pd.DataFrame(np.nan, index=columns, columns=columns)
    for first, second, value in ((0, 1, 0.0005), (0, 2, 0.001), (0, 3, 0.01), (1, 2, 0.05)):
        probabilities.iloc[first, second] = probabilities.iloc[second, first] = value
    result = replace(
        result, spearman=pd.DataFrame(1.0, index=columns, columns=columns),
        spearman_p=probabilities, spearman_p_adjusted=probabilities * 100,
    )
    fig, ax = plot_association_heatmap(result, title="Test", metric="spearman")
    adjusted_fig, adjusted_ax = plot_association_heatmap(result, title="Test", metric="spearman", adjusted=True)
    matrix_fig, matrix_ax = plot_matrix(result.spearman)
    try:
        labels = ["Duration", "Width", "Re-slope", "custom"]
        for heatmap_ax in (ax, adjusted_ax, matrix_ax):
            assert [tick.get_text() for tick in heatmap_ax.get_xticklabels()] == labels
            assert [tick.get_text() for tick in heatmap_ax.get_yticklabels()] == labels
        assert result.spearman.columns.tolist() == columns
        annotations = [text.get_text() for text in ax.texts]
        assert len(annotations) == 6
        assert annotations.count("1.00 ***") == 1
        assert annotations.count("1.00 **") == 1
        assert annotations.count("1.00 *") == 1
        assert "Permutation p-values" in ax.get_xlabel()
        assert "Holm" not in ax.get_xlabel()
        assert "Holm-adjusted permutation p-values" in adjusted_ax.get_xlabel()
        assert all("*" not in text.get_text() for text in adjusted_ax.texts)
    finally:
        plt.close(fig)
        plt.close(adjusted_fig)
        plt.close(matrix_fig)


def test_scatter_fits_each_finite_pair_once():
    result = analyze_feature_associations(pd.DataFrame(np.eye(3)), n_permutations=0)
    rho = pd.DataFrame([[1, -0.1, 0.4], [-0.1, 1, 0.7], [0.4, 0.7, 1]])
    mi = pd.DataFrame([[np.nan, 1.2, 1.8], [1.2, np.nan, 2.4], [1.8, 2.4, np.nan]])
    fig, ax = plot_mi_vs_spearman(replace(result, spearman=rho, mi=mi))
    constant_fig, constant_ax = plot_mi_vs_spearman(replace(result, spearman=rho, mi=mi * 0))
    try:
        np.testing.assert_allclose(ax.collections[0].get_offsets(), [[0.1, 1.2], [0.4, 1.8], [0.7, 2.4]])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.2, 2.4])
        assert "Spearman ρ = 1.000" in ax.texts[0].get_text()
        assert len(constant_ax.lines) == 0
    finally:
        plt.close(fig)
        plt.close(constant_fig)


def test_scatter_skips_fit_when_perfect_ranks_differ_only_by_roundoff():
    x = np.arange(10, dtype=float)
    features = pd.DataFrame({"x": x, "square": np.r_[x[:9]**2, np.nan], "cube": x**3})
    result = analyze_feature_associations(features, n_permutations=0)
    fig, ax = plot_mi_vs_spearman(result)
    try:
        assert len(ax.collections[0].get_offsets()) == 3
        assert len(ax.lines) == 0
    finally:
        plt.close(fig)


def test_reordering_columns_preserves_associations_for_tied_features():
    features = pd.DataFrame({
        "x": [1, 2, 1, 2, 2, 1, 2, 2],
        "y": [2, 2, 1, 2, 2, 1, 2, 2],
        "z": [2, 1, 3, 9, 5, 3, 1, 1],
    })
    first = analyze_feature_associations(features, n_permutations=199)
    reordered = analyze_feature_associations(features[["z", "y", "x"]], n_permutations=199)
    for name in ("spearman", "mi", "n_obs", "spearman_p", "mi_p"):
        original_matrix = getattr(first, name)
        reordered_matrix = getattr(reordered, name)
        assert reordered_matrix.columns.tolist() == ["z", "y", "x"]
        pd.testing.assert_frame_equal(
            original_matrix, reordered_matrix.reindex_like(original_matrix)
        )


def test_mutual_information_is_returned_in_bits():
    x = np.arange(16, dtype=float)
    y = x**2
    features = pd.DataFrame({"x": x, "y": y})
    expected = mutual_info_regression(x[:, None], y, n_neighbors=3, random_state=0)[0] / np.log(2)
    result = analyze_feature_associations(features, n_permutations=0)
    assert result.mi.at["x", "y"] == pytest.approx(expected)
    assert mutual_info(features).at["x", "y"] == pytest.approx(expected)


def test_heatmaps_share_the_positive_color_ramp_with_distinct_bounds():
    x = np.arange(16, dtype=float)
    result = analyze_feature_associations(pd.DataFrame({"x": x, "y": x**2}), n_permutations=0)
    corr_fig, corr_ax = plot_association_heatmap(result, title="Test", metric="spearman")
    mi_fig, mi_ax = plot_association_heatmap(result, title="Test", metric="mi")
    try:
        corr, mi = corr_ax.collections[0], mi_ax.collections[0]
        assert corr.get_clim() == (-1, 1)
        corr_fig.canvas.draw()
        assert corr.colorbar.get_ticks().tolist() == [-1, 0, 1]
        assert [tick.get_text() for tick in corr.colorbar.ax.get_yticklabels()] == ["-1", "0", "1"]
        assert mi.get_clim() == (0, result.mi.at["x", "y"])
        np.testing.assert_allclose(mi.cmap(0.0), corr.cmap(0.5))
        np.testing.assert_allclose(mi.cmap(1.0), corr.cmap(1.0))
        assert mi.colorbar.ax.get_ylabel() == "Mutual Information (bits)"
    finally:
        plt.close(corr_fig)
        plt.close(mi_fig)


def test_scatter_p_value_matches_feature_label_permutations():
    result = analyze_feature_associations(pd.DataFrame(np.eye(4)), n_permutations=0)
    rho = np.eye(4)
    upper = np.triu_indices(4, k=1)
    rho[upper] = [0.29, -0.80, 0.45, 0.36, -0.62, 0.93]
    rho[(upper[1], upper[0])] = rho[upper]
    mi = np.eye(4)
    mi[upper] = [3.5, 0.2, 0.9, 3.5, 1.1, 0.1]
    mi[(upper[1], upper[0])] = mi[upper]
    np.fill_diagonal(mi, np.nan)
    result = replace(result, spearman=pd.DataFrame(rho), mi=pd.DataFrame(mi))
    observed = spearmanr(np.abs(rho[upper]), mi[upper]).statistic
    linear_r_squared = np.corrcoef(np.abs(rho[upper]), mi[upper])[0, 1] ** 2
    permuted = [
        abs(spearmanr(np.abs(rho[upper]), mi[np.ix_(order, order)][upper]).statistic)
        for order in permutations(range(4))
    ]
    expected = sum(
        value >= abs(observed) or np.isclose(value, abs(observed)) for value in permuted
    ) / 24
    assert mi_rho_alignment(result)[1] == pytest.approx(expected)

    fig, ax = plot_mi_vs_spearman(result)
    try:
        annotation = ax.texts[0].get_text()
        assert f"Spearman ρ = {observed:.3f}" in annotation
        assert f"$p$ = {expected:.3g}" in annotation
        assert f"Linear fit R² = {linear_r_squared:.3f}" in annotation
        assert ax.get_ylabel() == "MI (bits)"
    finally:
        plt.close(fig)

    incomplete = result.mi.copy()
    incomplete.iloc[0, 1] = incomplete.iloc[1, 0] = np.nan
    assert np.isnan(mi_rho_alignment(replace(result, mi=incomplete))[1])

    rng = np.random.default_rng(13)
    sampled = [
        abs(spearmanr(
            np.abs(rho[upper]),
            mi[np.ix_(order, order)][upper],
        ).statistic)
        for order in (rng.permutation(4) for _ in range(11))
    ]
    expected_sampled = (1 + sum(
        value >= abs(observed) or np.isclose(value, abs(observed)) for value in sampled
    )) / 12
    assert mi_rho_alignment(result, n_permutations=11, random_state=13)[1] == pytest.approx(expected_sampled)
