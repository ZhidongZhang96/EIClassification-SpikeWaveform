import os
from pathlib import Path

import numpy as np
import seaborn as sns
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

def plot_WF(
    waveforms: np.ndarray,
    fs_hz: int,
    n_examples: int | None = None,
    title: str | None = None,
    **kwargs,
):
    """Plot the waverforms

    Args:
        waveforms (np.ndarray): shape (n_neurons, n_timepoints)
        fs_hz (int): sampling frequency of the waveforms
        n_examples (int): number of waveform plotted
    """
    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    time_ms = np.arange(waveforms.shape[1]) / fs_hz * 1000

    kwargs.setdefault("alpha", 0.4)
    if n_examples:
        waveforms = waveforms[:n_examples, :]
    for waveform in waveforms:
        ax.plot(time_ms, waveform, **kwargs)

    ax.set(
        title=title,
        xlabel="Time (ms)",
        ylabel="Mean waveform",
    )

    return fig, ax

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