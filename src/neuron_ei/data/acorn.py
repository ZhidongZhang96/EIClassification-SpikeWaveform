"""Load ACORN mean waveforms and ground-truth labels."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from . import RAW_DATA_ROOT
from ._unit_groups import map_unit_groups

RAW_DATA_PATH = RAW_DATA_ROOT / "Monkey" / "ACORN" / "acorn-dataset.mat"
FS_HZ = 100_000
LABELS = ["PTN", "INT"]


def load_raw_acorn(raw_data_path: Path = RAW_DATA_PATH) -> dict:
    """Read the three waveform representations supplied in the ACORN release.

    Args:
        raw_data_path: Path to `acorn-dataset.mat`.

    Returns:
        Dictionary in release order. Per-unit arrays have shape
        `(n_units,)` unless specified.

        - `fs_hz` (int): Native sampling rate, 100,000 Hz.
        - `SNF` (float array, `(n_units, 1)`): Source signal-to-noise ratios.
        - `labels` (str array): PTN, INT, or the unrecognized source code.
        - `regions` (str array): The release's shared `M1/SMA` annotation.
        - `originalWF` (float array, `(n_units, n_samples)`): Raw mean waveforms
          in the source amplitude units.
        - `cleanWF` (float array, `(n_units, n_samples)`): Source-cleaned
          mean waveforms in the source amplitude units.
        - `normalizedWF` (float array, `(n_units, n_samples)`): Source-cleaned
          and normalized mean waveforms.
        - `spikewidths` (float array, `(n_units, 1)`): Mean waveform widths in ms.
        - `has_spike_times` (bool array): Always false for this release.
        - `label_group` (str array): E, I, or Unknown.
        - `region_area` (str array): `Motor cortex` for each unit.
        - `region_group` (str array): `Neocortex` for each unit.

    Raises:
        AssertionError: The source file does not exist.
    """
    assert raw_data_path.exists(), f"Raw data was not found: {raw_data_path}."
    content = loadmat(str(raw_data_path))
    label_codes = content["groundtruth"].ravel()
    label_names = {1: "INT", 2: "PTN"}
    labels = np.asarray([label_names.get(code, str(code)) for code in label_codes], dtype=str)
    n_neurons = len(labels)
    dataset = {
        "fs_hz": FS_HZ,
        "SNF": content["signaltonoise"],
        "labels": labels,
        "regions": np.full(n_neurons, "M1/SMA"),
        "originalWF": content["originalWF"],
        "cleanWF": content["cleanWF"],
        "normalizedWF": content["normalizedWF"],
        "spikewidths": content["spikewidths"].astype(float) / 1000,
        "has_spike_times": np.zeros(n_neurons, dtype=bool),
    }
    dataset.update(map_unit_groups("ACORN", dataset["labels"], dataset["regions"]))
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
    },
}


def plot_examples_WF(dataset: dict, picked: str, num_examples: int | None = None) -> None:
    """Show waveforms grouped by the source cell labels.

    Args:
        dataset: Dictionary returned by `load_raw_acorn`.
        picked: Waveform field to display.
        num_examples: Maximum number of waveforms per class. None shows all.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 3.2), layout="constrained")
    for cell_type, color in zip(("PTN", "INT"), ("#D55E00", "#0072B2")):
        waveforms = dataset[picked][dataset["labels"] == cell_type][:num_examples]
        if num_examples:
            waveforms = waveforms[:num_examples]

        for i, waveform in enumerate(waveforms):
            time_ms = np.arange(waveform.size) / FS_HZ * 1000
            plt.plot(
                time_ms, waveform, color=color, alpha=0.4,
                label=cell_type if i == 0 else None,
            )

    plt.xlabel("Time from waveform start (ms)")
    plt.ylabel("Mean waveform (µV)")
    fig.suptitle(picked)
    plt.legend()
    plt.show()
