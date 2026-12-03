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


_METRIC_LABELS = {
    "roc_auc": "ROC AUC",
    "balanced_accuracy": "balanced accuracy",
}
_FEATURE_LABELS = {
    "duration_ms": "Duration",
    "width_ms": "Width",
    "rep_time_ms": "Repolarization time",
    "peak_trough_ratio": "Peak-to-trough ratio",
    "amplitude": "Amplitude",
    "de_slope": "Depolarization slope",
    "re_slope": "Repolarization slope",
    "hyper_slope": "Hyperpolarization slope",
    "end_slope": "End slope",
}
_MODEL_STYLES = {
    "logistic_regression": ("Logistic regression", "#0072B2"),
    "svm": ("SVM", "#E69F00"),
    "knn": ("KNN (unweighted)", "#009E73"),
    "xgboost": ("XGBoost", "#D55E00"),
}

_FEATURE_LABELS_DISTRI = {
    "duration_ms": "Duration (ms)",
    "width_ms": "Width (ms)",
    "rep_time_ms": "Repolarization time (ms)",
    "peak_trough_ratio": "Peak-to-trough ratio",
    "amplitude": "Amplitude",
    "de_slope": "De-slope (AU/ms)",
    "re_slope": "Re-slope (AU/ms)",
    "hyper_slope": "Hyper-slope (AU/ms)",
    "end_slope": "End slope (AU/ms)",
}

def plot_wf_feat_distri(features_df, labels,
                        *,
                        cell_colors = {"PTN": "#D55E00", "INT": "#0072B2"},
                        amplitude_unit: str | None = "µV",
                        ):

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
            title = _FEATURE_LABELS_DISTRI[feature]
            if feature == "amplitude" and amplitude_unit:
                title = f"{title} ({amplitude_unit})"
            ax.set_title(title, fontsize=15)
            ax.set_xlim(-0.45, 1.45)
            ax.margins(y=0.08)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)

        for ax in axes.flat[len(features_df.columns):]:
            ax.set_visible(False)
        fig.suptitle("Waveform features (mean ± SD)")
        return fig, axes


def plot_matrix(corr_matrix, vmin=-1, vmax=1, rm_diag=False):
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")

    if rm_diag:
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool),k=0)
    else:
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
    feature_order: pd.Index | None = None,
) -> tuple[Figure, Axes]:
    """Plot the strict lower triangle with stars from the selected p-value matrix.

    Args:
        result: Feature estimates and optional permutation p-values.
        metric: Plot Spearman rank correlation or mutual information.
        adjusted: Use the Holm-adjusted p-values when True.
        feature_order: Optional axis labels in display order. Features absent
            from the result appear as blank rows and columns.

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
        colorbar_options = {"label": "Spearman's ρ", "ticks": [-1, 0, 1], "format": "%d"}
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

    if feature_order is not None:
        matrix = matrix.reindex(index=feature_order, columns=feature_order)
        if p_values is not None:
            p_values = p_values.reindex(index=feature_order, columns=feature_order)

    values = matrix.to_numpy()
    mask = np.triu(np.ones(values.shape, dtype=bool)) | ~np.isfinite(values)
    annotations = np.full(values.shape, "", dtype=object)
    probabilities = p_values.to_numpy() if p_values is not None else np.full(values.shape, np.nan)
    thresholds = (0.05, 0.01, 0.001)
    for row, col in zip(*np.where(~mask)):
        n_stars = sum(probabilities[row, col] < threshold for threshold in thresholds)
        annotations[row, col] = f"{values[row, col]:.2f}" + (" " + "*" * n_stars if n_stars else "")

    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    sns.heatmap(
        matrix, mask=mask, annot=annotations, fmt="", square=True,
        cbar_kws=colorbar_options, ax=ax, **color_options,
    )
    ax.collections[0].colorbar.ax.yaxis.label.set_fontsize(12)
    ax.set_title(f"{dataset_name}", fontsize=13)
    if p_values is not None:
        label = "Holm-adjusted permutation p-values" if adjusted else "Permutation p-values"
        ax.set_xlabel(f"{label}\n* p < 0.05, ** p < 0.01, *** p < 0.001")
    return fig, ax


def plot_mi_vs_spearman(
    result: FeatureAssociations,
    dataset_name=None,
    *,
    alignment: tuple[float, float] | None = None,
) -> tuple[Figure, Axes]:
    """Plot MI against absolute Spearman correlation for each unique pair.

    Args:
        result: Pairwise association estimates in the same feature order.
        dataset_name: Optional title for the scatterplot.
        alignment: Optional saved Spearman coefficient and permutation p-value.
            Defaults to calculating both from the supplied matrices.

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
    ax.set(xlabel="Spearman's |ρ|", ylabel="MI (bits)")
    ax.set_ylim(bottom=-0.08)
    ax.set_xlim(left=-0.02,right=1)
    if dataset_name:
        ax.set_title(dataset_name, fontsize=13)
    coefficient, p_value = mi_rho_alignment(result) if alignment is None else alignment
    if np.isfinite(coefficient):
        fit = linregress(rho, mi)
        x_line = np.array([rho.min(), rho.max()])
        label = f"Spearman ρ = {coefficient:.3f}"
        label += f"\n$R^2$ = {fit.rvalue**2:.3f}"
        if np.isfinite(p_value):
            label += f"\n$p$ = {p_value:.3g}"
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
    model_order = {model: index for index, model in enumerate(_MODEL_STYLES)}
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
        label, color = _MODEL_STYLES.get(model, (model, f"C{model_index % 10}"))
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
        [_FEATURE_LABELS.get(feature, feature) for feature in features],
    )
    ax.set_ylim(len(features) - 0.48, -0.52)
    ax.set_xlabel(f"Held-out {_METRIC_LABELS[metric]}")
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


def plot_feature_sweep_shapley(
    shapley_values: pd.DataFrame,
    *,
    metric: Literal["roc_auc", "balanced_accuracy"],
    dataset_name: str,
) -> tuple[Figure, Axes]:
    """Plot signed Shapley values from a feature-set performance sweep.

    Args:
        shapley_values: DataFrame with one row per feature, model, and metric.

            - `feature` (str): Predictor name.
            - `model` (str): Model identifier.
            - `metric` (str): Held-out score used to compute the value.
            - `shapley_value` (float): Signed contribution in score units.
        metric: Held-out score to plot.
        dataset_name: Dataset label for the figure title.

    Returns:
        The Matplotlib figure and axes.

    Raises:
        ValueError: If the table has no results for the selected metric.
    """
    scores = shapley_values.loc[shapley_values["metric"].eq(metric)]
    if scores.empty:
        raise ValueError(f"No Shapley values for {metric}.")

    feature_order = {feature: index for index, feature in enumerate(_FEATURE_LABELS)}
    features = sorted(scores["feature"].unique(), key=lambda name: feature_order.get(name, len(feature_order)))
    feature_positions = {feature: position for position, feature in enumerate(features)}
    by_model = {name: rows for name, rows in scores.groupby("model", sort=False)}
    model_order = {model: index for index, model in enumerate(_MODEL_STYLES)}
    models = sorted(by_model, key=lambda name: model_order.get(name, len(model_order)))
    bar_spacing = 0.76 / len(models)

    fig, ax = plt.subplots(
        figsize=(9.6, max(3.7, 0.54 * len(features) + 1.3)), layout="constrained",
    )
    for model_index, model in enumerate(models):
        label, color = _MODEL_STYLES.get(model, (model, f"C{model_index % 10}"))
        offset = (model_index - (len(models) - 1) / 2) * bar_spacing
        rows = by_model[model]
        positions = rows["feature"].map(feature_positions) + offset
        ax.barh(positions, rows["shapley_value"], height=0.9 * bar_spacing, color=color, label=label)

    ax.axvline(0, color="0.50", linestyle="--", linewidth=1)
    ax.use_sticky_edges = False
    ax.margins(x=0.07)
    ax.set_yticks(
        list(feature_positions.values()),
        [_FEATURE_LABELS.get(feature, feature) for feature in features],
    )
    ax.set_ylim(len(features) - 0.48, -0.52)
    ax.set_xlabel(f"Shapley value ({_METRIC_LABELS[metric]})")
    ax.set_title(f"{dataset_name} feature-set sweep", loc="left", pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.92", linewidth=0.7)
    ax.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0,
        frameon=False, labelspacing=0.72,
    )
    return fig, ax


def plot_feature_subset_performance(scores: pd.DataFrame, *, dataset_name: str) -> Figure:
    """Plot subset membership and mean held-out scores on a fixed colour scale.

    Args:
        scores: Sweep summary with one row per feature set and model.

            - `feature_set` (str): Feature-set identifier.
            - `subset` (frozenset[str]): Predictors included in the set.
            - `model` (str): Model identifier.
            - `roc_auc_mean` (float): Mean held-out ROC AUC, in [0, 1].
            - `balanced_accuracy_mean` (float): Mean held-out balanced accuracy, in [0, 1].
        dataset_name: Cohort label for the figure title.

    Returns:
        Figure with two score heatmaps sharing the range 0.4 to 1.0.
    """
    membership = scores.drop_duplicates("feature_set").set_index("feature_set")["subset"]
    present = set().union(*membership)
    features = [f for f in _FEATURE_LABELS if f in present] + sorted(present.difference(_FEATURE_LABELS))
    feature_index = {feature: i for i, feature in enumerate(features)}
    columns = sorted(membership.index, key=lambda name: (
        len(membership[name]), sorted(feature_index[f] for f in membership[name]), name,
    ))
    sizes = np.array([len(membership[name]) for name in columns])
    model_names = scores["model"].unique()
    models = [m for m in _MODEL_STYLES if m in model_names] + sorted(set(model_names).difference(_MODEL_STYLES))

    fig = plt.figure(figsize=(13, 5.75), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[len(features), len(models), len(models)],
                            width_ratios=[50, 1], wspace=0.02)
    axes = [fig.add_subplot(grid[i, 0]) for i in range(3)]
    membership_ax = axes[0]
    rows, cols = np.where([[f in membership[name] for name in columns] for f in features])
    membership_ax.scatter(cols, rows, color="#344353", s=12)
    membership_ax.set_yticks(range(len(features)), [_FEATURE_LABELS.get(f, f) for f in features])
    membership_ax.set_ylim(len(features) - 0.5, -0.5)
    counts = np.unique(sizes)
    membership_ax.set_xticks([np.flatnonzero(sizes == k).mean() for k in counts], counts)
    membership_ax.xaxis.tick_top()
    membership_ax.set_title(f"{dataset_name} feature subsets grouped by number of features", loc="left")

    for ax, metric in zip(axes[1:], _METRIC_LABELS, strict=True):
        matrix = scores.pivot(index="model", columns="feature_set", values=f"{metric}_mean")
        image = ax.imshow(matrix.loc[models, columns], cmap="viridis", vmin=0.4, vmax=1.0,
                          aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(models)), [_MODEL_STYLES.get(m, (m,))[0] for m in models])
        ax.set_xticks([])
        ax.set_title(_METRIC_LABELS[metric][0].upper() + _METRIC_LABELS[metric][1:], loc="left", pad=3)

    for ax in axes:
        ax.set_xlim(-0.5, len(columns) - 0.5)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for boundary in np.flatnonzero(np.diff(sizes)) + 0.5:
            ax.axvline(boundary, color="0.75" if ax is membership_ax else "white", linewidth=1)
    fig.colorbar(image, cax=fig.add_subplot(grid[1:, 1]), ticks=np.linspace(0.4, 1, 7),
                 label="Mean held-out score")
    return fig
