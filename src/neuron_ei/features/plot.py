from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from scipy.stats import linregress

if TYPE_CHECKING:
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
        plt.show()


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

    Returns:
        The Matplotlib figure and scatterplot axes. When at least three
        pairs are available and both axes vary, the plot shows a descriptive
        least-squares line with an intercept and its R². For complete
        matrices it also shows a feature-label permutation p-value for R².
    """
    from neuron_ei.features.analysis import mi_rho_permutation_p

    upper = np.triu_indices_from(result.spearman.to_numpy(), k=1)
    rho = np.abs(result.spearman.to_numpy()[upper])
    mi = result.mi.to_numpy()[upper]
    finite = np.isfinite(rho) & np.isfinite(mi)
    rho, mi = rho[finite], mi[finite]

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.scatter(rho, mi, color="#0072B2")
    ax.set(xlabel="Spearman |ρ|", ylabel="MI (bits)")
    ax.set_ylim(bottom=-0.01)
    ax.set_xlim(left=0,right=1)
    if dataset_name:
        ax.set_title(dataset_name)
    # Mathematically identical correlations can differ by a few floating-point bits.
    rank_tolerance = 4 * np.finfo(float).eps
    if rho.size >= 3 and np.ptp(rho) > rank_tolerance and np.ptp(mi) > 0:
        fit = linregress(rho, mi)
        x_line = np.array([rho.min(), rho.max()])
        label = f"slope = {fit.slope:.3f}\nR² = {fit.rvalue**2:.3f}"
        p_value = mi_rho_permutation_p(result)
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
        ax.legend(frameon=False)
    return fig, ax
