import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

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


def plot_corr_matrix(corr_matrix):
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
    )

    ax.set_title("Feature Correlation Matrix")
    return fig, ax