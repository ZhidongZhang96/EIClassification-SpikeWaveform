"""Load optotagged macaque V4 units from the Su & El-Shamayleh release."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from . import RAW_DATA_ROOT

RAW_DATA_DIR = RAW_DATA_ROOT / "Monkey" / "Su & El-Shamayleh, 2026"
FS_HZ = 30_000
LABELS = ["E", "I"]

# Release IDs matched to the traces marked `t` in Supplementary Fig. S5.
# The source workbook's Figure 3B & C sheet records 9 E and 4 I exclusions.
_TRIPHASIC_UNIT_IDS = frozenset({
    "E2", "E14", "E27", "E28", "E29", "E35", "E44", "E59", "E64",
    "I5", "I35", "I52", "I64",
})


def load_su2026_spikes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the sorted unit selected by the release's `parser_laser_fxn.m`.

    Args:
        path: Path to a released `_laser.mat` file.

    Returns:
        A pair of recording-clock spike times in seconds (n_spikes,) and
        corresponding waveform snippets in µV (n_spikes, n_samples).

    Raises:
        ValueError: Snippets and timestamps have different event counts.
    """
    import h5py

    path = Path(path)
    # The authors select the second sorted unit except in I26.
    unit = 0 if path.stem.lower() in {"i26_laser", "i26"} else 1
    if h5py.is_hdf5(path):
        # MATLAB v7.3 reverses axes and stores cell entries as references.
        with h5py.File(path) as file:
            spikes = file["oData/spikes"]
            first_units = (file[ref] for ref in spikes[0])
            channel = next(
                index for index, events in enumerate(first_units)
                if not events.attrs.get("MATLAB_empty", False) and events.size
            )
            times = file[spikes[unit, channel]][()].ravel()
            snippets = file[file["oData/waveforms"][unit, channel]][()]
    else:
        data = loadmat(path, variable_names=["oData"], struct_as_record=False)["oData"].item()
        channel = next(index for index, events in enumerate(data.spikes[:, 0]) if events.size)
        times = data.spikes[channel, unit].ravel()
        snippets = data.waveforms[channel, unit].T

    if snippets.shape[0] != times.size:
        raise ValueError(f"{path.name}: {snippets.shape[0]} snippets for {times.size} spikes")
    return times, snippets


def load_raw_su2026(raw_data_dir: Path = RAW_DATA_DIR) -> dict:
    """Load the 106 units included in the paper's waveform feature analysis.

    The 13 triphasic units marked in Supplementary Fig. S5 are excluded.
    Retained units follow the published laser manifest order.

    Args:
        raw_data_dir: Release directory containing `_Laser/fileList_Laser`.

    Returns:
        Dictionary with one row per retained optotagged unit.

        - `unit_id` (str array, n_units): Release identifiers, such as `E22`.
        - `labels` (str array, n_units): Original `E` or `I` labels.
        - `species` (str array, n_units): `Macaque` for each unit.
        - `regions` (str array, n_units): `V4` for each unit.
        - `region_group` (str array, n_units): `Neocortex` for each unit.
        - `originalWF` (float array, n_units x n_samples): Mean waveform
          across all snippets for each unit, in µV.
        - `time_ms` (float array, n_samples): Sample times in ms from the
          first sample of the waveform.
        - `fs_hz` (int): Native waveform sampling rate in Hz.
        - `amplitude_unit` (str): Waveform amplitude unit, `µV`.
        - `spike_times_s` (object array, n_units): One float array per unit
          with spike times in seconds on the recording clock, including spikes
          during laser stimulation.
        - `has_spike_times` (bool array, n_units): Whether each unit has a
          supplied spike train.
    """
    laser_dir = Path(raw_data_dir) / "_Laser"
    names = (laser_dir / "fileList_Laser").read_text(encoding="utf-8").splitlines()
    units = []
    for name in names:
        filename = name.strip().strip("'")
        if not filename:
            continue
        path = laser_dir / filename
        unit_id = path.stem.removesuffix("_laser")
        # exclude the triphasic spikes
        if unit_id not in _TRIPHASIC_UNIT_IDS:
            units.append((unit_id, path))

    n_units = len(units)
    spike_times = np.empty(n_units, dtype=object)
    means = []
    for index, (_, path) in enumerate(units):
        spike_times[index], snippets = load_su2026_spikes(path)
        means.append(snippets.mean(axis=0, dtype=np.float64))

    waveforms = np.stack(means)
    return {
        "unit_id": np.array([unit_id for unit_id, _ in units]),
        "labels": np.array([unit_id[0] for unit_id, _ in units]),
        "species": np.full(n_units, "Macaque"),
        "regions": np.full(n_units, "V4"),
        "region_group": np.full(n_units, "Neocortex"),
        "originalWF": waveforms,
        "time_ms": np.arange(waveforms.shape[1]) * 1000 / FS_HZ,
        "fs_hz": FS_HZ,
        "amplitude_unit": "µV",
        "spike_times_s": spike_times,
        "has_spike_times": np.ones(n_units, dtype=bool),
    }


SETTINGS = {
    "loader": load_raw_su2026,
    "data_source": RAW_DATA_DIR,
    "waveform_key": "originalWF",
    "target_fs_hz": 1_000_000,
    "positive_label": LABELS[0],
    "labels": LABELS,
    "preparation": {
        "func": "median",
        "target_fs_hz": 1_000_000,
        "baseline_windows_ms": ((None, 0.01), (1.70, None)),
    }
}
