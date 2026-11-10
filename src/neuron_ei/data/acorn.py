""" To load the dataset ACORN """

import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / Path('../data/raw/Monkey/ACORN/acorn-dataset.mat')

# regions: M1 or SMA
# neuron types: Pyramidal tract neuron (PTN) vs. Interneuron (INT)


def load_acorn(data_path: Path=DATA_PATH) -> dict:
    content = loadmat(str(data_path))

    dataset = {
        # metadata
        'SNF': content['signaltonoise'],
        'fs_hz': 100_000,
        # neuron info
        'neuron_type': np.array(['INT' if label==1 else 'PTN' for label in content['groundtruth']]),
        'regions': 'M1/SMA',

        # waveform  shape (n_neurons, n_timepoints),
        'originalWF': content['originalWF'],
        'cleanWF': content['cleanWF'],
        'normalizedWF': content['normalizedWF'],

        # spike properties
        'spikewidths': content['spikewidths'].astype(float) / 1000,  # in ms
    }

    return dataset



def plot_examples_WF(dataset: dict, picked:str, num_examples: int | None = None):
    fig = plt.figure(figsize=(9, 3.2), layout="constrained")
    for cell_type, color in zip(("PTN", "INT"), ("#D55E00", "#0072B2")):
        waveforms = dataset[picked][dataset['neuron_type']==cell_type][:num_examples]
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