""" To load the dataset ACORN """

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib.pyplot as plt
from pathlib import Path

from . import RAW_DATA_ROOT
RAW_DATA_PATH = RAW_DATA_ROOT / 'Monkey' / 'ACORN' / 'acorn-dataset.mat'

# regions: M1 or SMA
# neuron types: Pyramidal tract neuron (PTN) vs. Interneuron (INT)

LABELS = ['PTN', 'INT']


def load_raw_acorn(raw_data_path = RAW_DATA_PATH) -> dict:
    assert raw_data_path.exists(), f"Raw data was not found: {raw_data_path}."
    content = loadmat(str(raw_data_path))
    n_neurons = len(content['groundtruth'])
    dataset = {
        # metadata
        'fs_hz': 100_000,
        
        # infos
        'SNF': content['signaltonoise'],
        'labels': np.array(['INT' if label==1 else 'PTN' for label in content['groundtruth']]),
        'regions': np.full(n_neurons, 'M1/SMA'),

        # waveform  shape (n_neurons, n_timepoints),
        'originalWF': content['originalWF'],
        'cleanWF': content['cleanWF'],
        'normalizedWF': content['normalizedWF'],
        
        # spike properties
        'spikewidths': content['spikewidths'].astype(float) / 1000,  # in ms

        'has_spike_times': np.zeros(n_neurons, dtype=bool)
    }
    return dataset


SETTINGS = {
    "loader": load_raw_acorn,
    "data_source": RAW_DATA_PATH,
    "waveform_key": "normalizedWF",
    "positive_label": LABELS[0],
    "labels": LABELS,
    "preparation": {
        "func": "median",
        "target_fs_hz": 1_000_000,
        "baseline_windows_ms": ((None, 0.01), (1.70, None)),
    }
}


def _save_csv(data: np.ndarray | pd.DataFrame, saved_path: Path):
    if isinstance(data, np.ndarray):
        assert len(data.shape) == 2
        df = pd.DataFrame(data, columns=np.arange(data.shape[1]))
    else:
        df = data
    df.to_csv(saved_path, index=False)



def plot_examples_WF(dataset: dict, picked:str, num_examples: int | None = None):
    fig = plt.figure(figsize=(9, 3.2), layout="constrained")
    for cell_type, color in zip(("PTN", "INT"), ("#D55E00", "#0072B2")):
        waveforms = dataset[picked][dataset['labels']==cell_type][:num_examples]
        if num_examples:
            waveforms = waveforms[:num_examples]
        # phase_results.loc[phase_results["cell_type"].eq(cell_type)].head(n_examples)
        
        for i, waveform in enumerate(waveforms):
            time_ms = np.arange(waveform.size) / 1e5 * 1000
            plt.plot(time_ms, waveform, color=color, alpha=0.4,
                     label=cell_type if i==0 else None)
        
        # plt.plot(time_ms, np.mean(waveforms, axis=0), color=color, alpha=1, label=cell_type)    # mean
        
        # ax.set(title=f"{cell_type} ({len(examples)} units)", xlabel="Time from waveform start (ms)")
        # ax.spines[["top", "right"]].set_visible(False)

    plt.xlabel("Time from waveform start (ms)")
    plt.ylabel("Mean waveform (µV)")
    fig.suptitle(picked)
    plt.legend()
    plt.show()
