import os
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

import matplotlib.pyplot as plt


# ------- Path helper -------


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

DATA_PATH = {
    'ACORN': RAW_DATA_DIR.joinpath('Monkey', 'ACORN', 'acorn-dataset.mat'),
    
}

def raw_path(*parts: str) -> Path:
    """Return a path relative to the raw data directory."""
    return RAW_DATA_DIR.joinpath(*parts)

def processed_path(*parts: str) -> Path:
    """Return a path relative to the processed data directory."""
    return PROCESSED_DATA_DIR.joinpath(*parts)

def get_data_path(name: str):
    return DATA_PATH[name]



# ------- Plotting -------

_EI_LABEL_COLORS = {
    "E": "#D55E00",
    "EXCITATORY": "#D55E00",
    "PYR": "#D55E00",
    "PYRAMIDAL": "#D55E00",
    "PTN": "#D55E00",

    "I": "#0072B2",
    "INHIBITORY": "#0072B2",
    "PV": "#0072B2",
    "INT": "#0072B2",
}


def plot_WF(
    waveforms: np.ndarray,
    fs_hz: int | float,
    n_examples: int | None = None,
    *,
    labels: ArrayLike | None = None,
    title: str | None = None,
    **kwargs,
):
    """Plot mean waveforms with optional E/I colors and a class legend.

    Args:
        waveforms: Mean amplitudes with shape (n_neurons, n_timepoints).
        fs_hz: Waveform sampling frequency in Hz.
        n_examples: Number of leading waveforms to plot. None or zero plots all.
        labels: One label per input waveform in row order, as a vector or column.
            E, Excitatory, PYR, Pyramidal, and PTN use orange. I, Inhibitory,
            PV, and INT use blue. Matching ignores case. Other labels use gray.
        title: Optional axes title.
        **kwargs: Line properties forwarded to Matplotlib. An explicit color
            overrides the class colors. With labels supplied, the class labels
            provide the legend entries.

    Returns:
        The Matplotlib figure and axes.

    Raises:
        ValueError: The labels do not contain one value per input waveform.
    """
    if labels is not None:
        labels = np.asarray(labels)
        n_waveforms = len(waveforms)
        if labels.shape not in ((n_waveforms,), (n_waveforms, 1)):
            raise ValueError("Provide one label per waveform.")
        labels = labels.ravel()

    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    time_ms = np.arange(waveforms.shape[1]) / fs_hz * 1000
    selection = slice(n_examples or None)
    waveforms = waveforms[selection]

    kwargs.setdefault("alpha", 0.4)
    if labels is None:
        for waveform in waveforms:
            ax.plot(time_ms, waveform, **kwargs)
    else:
        use_class_color = "color" not in kwargs and "c" not in kwargs
        seen_labels = set()
        for waveform, label in zip(waveforms, labels[selection]):
            label = str(label) if label is not None else ""
            line_options = {**kwargs, "label": label if label not in seen_labels else None}
            if use_class_color:
                line_options["color"] = _EI_LABEL_COLORS.get(label.upper(), "tab:gray")
            ax.plot(time_ms, waveform, **line_options)
            seen_labels.add(label)

        handles, legend_labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, legend_labels)

    ax.set(
        title=title,
        xlabel="Time (ms)",
        ylabel="Mean waveform",
    )

    return fig, ax
