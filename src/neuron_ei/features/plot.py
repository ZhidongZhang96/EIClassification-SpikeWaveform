from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import linregress

if TYPE_CHECKING:
    import pandas as pd

    from neuron_ei.features.analysis import FeatureAssociations


def plot_wf_feat_distri(features_df, labels,
                        *,
                        cell_colors = {"PTN": "#D55E00", "INT": "#0072B2"}
                        ):
    feature_labels = {
        "duration_ms": "Duration (ms)",
        "width_ms": "Width (ms)",
        "rep_time_ms": "Repolarization time (ms)",
        "peak_trough_ratio": "Peak-to-trough ratio",
        "amplitude": "Amplitude (normalized)",
        "end_slope": "End slope (normalized amplitude / ms)",
    }
    rng = np.random.default_rng(42)

    with plt.rc_context({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }):
        n_rows = (len(features_df.columns) + 2) // 3
        fig, axes = plt.subplots(
            n_rows, 3, figsize=(16, 4 * n_rows), squeeze=False,
            layout="constrained",
        )
        for ax, feature in zip(axes.flat, features_df.columns):
            group_labels = []
            for position, (cell_type, color) in enumerate(cell_colors.items()):
                values = features_df.loc[labels == cell_type, feature].dropna()
                violin = ax.violinplot(
                    values, positions=[position], widths=0.6,
                    side="low", showextrema=False,
                )
                for body in violin["bodies"]:
                    body.set_facecolor(cell_colors[cell_type])
                    body.set_edgecolor(cell_colors[cell_type])
                    body.set_alpha(0.25)
                    body.set_zorder(1)
                jitter = rng.uniform(-0.12, 0.12, size=len(values))
                ax.scatter(
                    position - 0.08 + jitter, values,
                    color=cell_colors[cell_type], s=18, alpha=0.5,
                    edgecolors="none",
                )
                ax.errorbar(
                    position + 0.2, values.mean(), yerr=values.std(ddof=1),
                    fmt="D", color="black", markersize=5, capsize=5,
                    linewidth=1.5, zorder=3,
                )
                group_labels.append(f"{cell_type}\n(n={len(values)})")
            ax.set_xticks(range(len(cell_colors)), group_labels)
            ax.set_title(feature_labels[feature])
            ax.set_xlim(-0.45, 1.45)
            ax.margins(y=0.08)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)

        for ax in axes.flat[len(features_df.columns):]:
            ax.set_visible(False)
        fig.suptitle("Waveform features (mean ± SD)")
        return fig, axes


def plot_matrix(corr_matrix, vmin=-1, vmax=1):
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=vmin,
        vmax=vmax,
        center=0,
        square=True,
    )
    return fig, ax


def plot_association_heatmap(
    result: FeatureAssociations,
    *,
    dataset_name: str,
    metric: Literal["spearman", "mi"],
    adjusted: bool = False,
) -> tuple[Figure, Axes]:
    """Plot the strict lower triangle with stars from the selected p-value matrix.

    Args:
        result: Feature estimates and optional permutation p-values.
        metric: Plot Spearman rank correlation or mutual information.
        adjusted: Use the Holm-adjusted p-values when True.

    Returns:
        The Matplotlib figure and heatmap axes.

    Raises:
        ValueError: The metric is unknown, the feature table has no columns,
            or adjusted p-values were requested but are unavailable.
    """
    cmap = plt.get_cmap("vlag")
    if metric == "spearman":
        matrix = result.spearman
        p_values = result.spearman_p_adjusted if adjusted else result.spearman_p
        title = "Spearman rank correlation"
        color_options = {"cmap": cmap, "vmin": -1, "vmax": 1}
        colorbar_options = {"label": "Spearman Correlation Coefficients ρ", "ticks": [-1, 0, 1], "format": "%d"}
    elif metric == "mi":
        matrix = result.mi
        p_values = result.mi_p_adjusted if adjusted else result.mi_p
        title = "Mutual information"
        vmax = matrix.max().max()
        positive_cmap = ListedColormap(cmap(np.linspace(0.5, 1, 128)))
        color_options = {"cmap": positive_cmap, "vmin": 0, "vmax": vmax if vmax > 0 else 1}
        colorbar_options = {"label": "Mutual Information (bits)"}
    else:
        raise ValueError("metric must be 'spearman' or 'mi'.")
    if matrix.empty:
        raise ValueError("At least one feature is required to plot a heatmap.")
    if adjusted and p_values is None:
        raise ValueError("Holm-adjusted p-values are unavailable. Run with p_adjust='holm'.")

    values = matrix.to_numpy()
    mask = np.triu(np.ones(values.shape, dtype=bool)) | ~np.isfinite(values)
    annotations = np.full(values.shape, "", dtype=object)
    probabilities = p_values.to_numpy() if p_values is not None else np.full(values.shape, np.nan)
    thresholds = (0.05, 0.01, 0.001)
    for row, col in zip(*np.where(~mask)):
        n_stars = sum(probabilities[row, col] < threshold for threshold in thresholds)
        annotations[row, col] = f"{values[row, col]:.2f}" + (" " + "*" * n_stars if n_stars else "")

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    sns.heatmap(
        matrix, mask=mask, annot=annotations, fmt="", square=True,
        cbar_kws=colorbar_options, ax=ax, **color_options,
    )
    ax.set_title(f"{title} ({dataset_name})")
    if p_values is not None:
        label = "Holm-adjusted permutation p-values" if adjusted else "Permutation p-values"
        ax.set_xlabel(f"{label}\n* p < 0.05, ** p < 0.01, *** p < 0.001")
    return fig, ax


def plot_mi_vs_spearman(result: FeatureAssociations, dataset_name = None) -> tuple[Figure, Axes]:
    """Plot MI against absolute Spearman correlation for each unique pair.

    Args:
        result: Pairwise association estimates in the same feature order.
        dataset_name: Optional title for the scatterplot.

    Returns:
        The Matplotlib figure and scatterplot axes. When at least three
        pairs are available and both axes vary, the plot shows Spearman's
        rho across feature pairs and a descriptive least-squares line with its R².
        For complete matrices it also shows the two-sided feature-label
        permutation p-value.
    """
    from neuron_ei.features.analysis import mi_rho_alignment

    upper = np.triu_indices_from(result.spearman.to_numpy(), k=1)
    rho = np.abs(result.spearman.to_numpy()[upper])
    mi = result.mi.to_numpy()[upper]
    finite = np.isfinite(rho) & np.isfinite(mi)
    rho, mi = rho[finite], mi[finite]

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.scatter(rho, mi, color="#0072B2")
    ax.set(xlabel="Spearman |ρ|", ylabel="MI (bits)")
    ax.set_ylim(bottom=-0.08)
    ax.set_xlim(left=0,right=1)
    if dataset_name:
        ax.set_title(dataset_name)
    coefficient, p_value = mi_rho_alignment(result)
    if np.isfinite(coefficient):
        fit = linregress(rho, mi)
        x_line = np.array([rho.min(), rho.max()])
        label = f"Spearman ρ = {coefficient:.3f}"
        if np.isfinite(p_value):
            label += f"\n$p$ = {p_value:.3g}"
        label += f"\n$R^2$ = {fit.rvalue**2:.3f}"
        ax.plot(x_line, fit.intercept + fit.slope * x_line, color="#0072B2", lw=1)

        ax.text(
            0.03, mi.max(), label,
            fontsize=12,
            color="black",
            ha="left",
            va="top"
        )
    return fig, ax


def plot_single_feature_scores(
    fold_scores: pd.DataFrame,
    *,
    metric: Literal["roc_auc", "balanced_accuracy"],
    dataset_name: str,
    null_scores: pd.DataFrame | None = None,
) -> tuple[Figure, Axes]:
    """Plot mean single-feature scores with horizontal sample SD bars.

    Gray dots mark permutation means. Gray bands span the central 95% of
    the permutation distribution.

    Args:
        fold_scores: DataFrame containing one row per feature set, model,
            and repetition or outer fold. Columns are:

            - `feature_set` (str): Predictor name for a one-feature set.
            - `n_features` (int): Number of predictors used in the fit.
            - `model` (str): Model identifier.
            - `repetition` (int): One-based repetition, for repeated CV.
            - `outer_fold` (int): One-based fold, for fold-level tables.
            - `roc_auc` (float): Held-out ROC AUC, in [0, 1].
            - `balanced_accuracy` (float): Held-out balanced accuracy, in [0, 1].

            Only the selected metric is required. With a repetition column,
            fold scores are averaged within each repetition before plotting.
            A legacy single-run table summarizes variation across outer folds.
        metric: Held-out score to plot.
        dataset_name: Dataset label for the figure title.
        null_scores: Optional table of mean outer-CV scores for individual
            permutations. The gray bands span the 2.5th to 97.5th percentiles.

            - `feature_set` (str): Single predictor name.
            - `model` (str): Model identifier.
            - `<metric>` (float): Permuted-label score for the selected metric.

    Returns:
        The Matplotlib figure and axes.

    Raises:
        ValueError: If the table contains no one-feature results.
    """
    metric_labels = {
        "roc_auc": "Held-out ROC AUC",
        "balanced_accuracy": "Held-out balanced accuracy",
    }
    feature_labels = {
        "duration_ms": "Duration",
        "width_ms": "Width",
        "rep_time_ms": "Repolarization time",
        "peak_trough_ratio": "Peak-to-trough ratio",
        "amplitude": "Amplitude",
        "end_slope": "End slope",
    }
    model_styles = {
        "logistic_regression": ("Logistic regression", "#0072B2"),
        "svm": ("SVM", "#E69F00"),
        "knn": ("KNN (unweighted)", "#009E73"),
        "xgboost": ("XGBoost", "#D55E00"),
    }
    single = fold_scores.loc[fold_scores["n_features"].eq(1)]
    if single.empty:
        raise ValueError("At least one single-feature result is required.")

    repeated = "repetition" in single
    observation = "repetition" if repeated else "outer_fold"
    if repeated:
        single = single.groupby(
            ["feature_set", "model", observation], as_index=False, sort=False
        )[metric].mean()
    features = single["feature_set"].unique()
    feature_positions = {feature: position for position, feature in enumerate(features)}
    by_model = {name: rows for name, rows in single.groupby("model", sort=False)}
    model_order = {model: index for index, model in enumerate(model_styles)}
    models = sorted(by_model, key=lambda model: model_order.get(model, len(model_order)))
    offsets = np.linspace(-0.28, 0.28, len(models)) if len(models) > 1 else [0.0]
    fig, ax = plt.subplots(
        figsize=(9.6, max(3.7, 0.54 * len(features) + 1.3)), layout="constrained",
    )
    lower_limit = min(0.5, single[metric].min())
    if null_scores is not None:
        null_stats = null_scores.groupby(["model", "feature_set"])[metric].agg(
            mean="mean",
            lower=lambda scores: scores.quantile(0.025),
            upper=lambda scores: scores.quantile(0.975),
        )
        lower_limit = min(lower_limit, null_stats["lower"].min())
        null_band_color = "0.78"
        null_band_width = 5
        null_marker = dict(marker="o", markersize=3,
                           markerfacecolor="0.35", markeredgecolor="0.35")
    model_handles = []
    for model_index, (model, offset) in enumerate(zip(models, offsets, strict=True)):
        label, color = model_styles.get(model, (model, f"C{model_index % 10}"))
        scores = by_model[model].groupby("feature_set", sort=False)[metric]
        means = scores.mean()
        positions = means.index.map(feature_positions) + offset
        if null_scores is not None:
            baseline = null_stats.loc[model].loc[means.index]
            ax.hlines(
                positions, baseline["lower"], baseline["upper"],
                colors=null_band_color, linewidths=null_band_width, zorder=2,
            )
            ax.plot(baseline["mean"], positions, linestyle="none", zorder=2.5, **null_marker)
        ax.errorbar(
            means, positions, xerr=scores.std(),
            fmt="D", linestyle="none", color=color, markersize=5,
            markeredgecolor="#202020", markeredgewidth=0.7,
            capsize=3, elinewidth=1.3, zorder=3,
        )
        model_handles.append(Line2D(
            [], [], marker="o", linestyle="none", color=color, markersize=6, label=label,
        ))

    chance = ax.axvline(0.5, color="0.50", linestyle="--", linewidth=1, label="Chance (0.5)")
    first_tick = np.floor(10 * lower_limit) / 10
    ax.set_xticks(np.arange(first_tick, 1.01, 0.1))
    ax.set_xlim(first_tick - 0.035, 1.035)
    ax.set_yticks(
        list(feature_positions.values()),
        [feature_labels.get(feature, feature) for feature in features],
    )
    ax.set_ylim(len(features) - 0.48, -0.52)
    ax.set_xlabel(metric_labels[metric])
    ax.set_title(f"{dataset_name} single-feature discrimination", loc="left", pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.92", linewidth=0.7)

    count = single[observation].nunique()
    unit = "repetitions" if repeated else "folds"
    marks = [
        Line2D([], [], color="none", label=" "),
        Line2D([], [], marker="D", color="0.35", markersize=5,
               label=f"Mean ± 1 SD\n({count} {unit})"),
        chance,
    ]
    if null_scores is not None:
        marks.insert(-1, Line2D(
            [], [], color=null_band_color, linewidth=null_band_width,
            label="Permutation mean\n(central 95% range)", **null_marker,
        ))
    ax.legend(
        handles=[*model_handles, *marks],
        loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0,
        frameon=False, labelspacing=0.72,
    )
    return fig, ax
