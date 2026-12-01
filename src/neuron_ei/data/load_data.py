"""Load source releases and build or read prepared analysis datasets."""

from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from neuron_ei.preprocessing.waveform import prepare_WF
from . import PROJECT_ROOT, PROCEED_DATA_ROOT, acorn, su2026, sukman2022


RAW_SOURCES = (
    # Monkey
    "ACORN",
    "Su2026",

    # Rodent
    "Sukman2022"
)

SETTINGS = {
    "Sukman2022": sukman2022.SETTINGS,
    "ACORN": acorn.SETTINGS,
    "Su2026": su2026.SETTINGS,
}


DATASETS = {
    "R1": ("Sukman2022", "Neocortex"),
    "R2": ("Sukman2022", "CA1"),
    "M1": ("ACORN", None),  # Motor cortex (M1/SMA)
    "M2": ("Su2026", None)  # Visual cortex (V4)
}


def load_dataset(name: str, type: str) -> dict:
    """Load a raw release by its registered source name."""
    if type == "raw":
        return load_raw_dataset(name)
    raise ValueError("Use load_proceed_dataset(dataset_id) for prepared data.")


def load_raw_dataset(name: str) -> dict:
    """Read a source release in its native representation."""
    if name not in RAW_SOURCES:
        raise KeyError(name)
    return SETTINGS[name]["loader"]()


def _proceed_path(dataset_id: str) -> Path:
    if dataset_id not in DATASETS:
        raise ValueError(f"Unknown dataset ID {dataset_id!r}. Choose from {', '.join(DATASETS)}.")
    return PROCEED_DATA_ROOT / dataset_id / "dataset.npz"


def build_proceed_dataset(dataset_id: str, *, overwrite: bool = False) -> Path:
    """Prepare a registered cohort from its raw release and save one artifact.

    Store available spike trains in seconds on the source recording clock.

    Args:
        dataset_id: Registered cohort ID, such as `R1`, `R2`, or `M1`.
        overwrite: Replace an existing artifact after the new write succeeds.

    Returns:
        Path to the saved NPZ artifact.

    Raises:
        ValueError: The dataset ID is unknown or the source has no units in
            the registered region.
        FileExistsError: An artifact exists and `overwrite` is false.
        FileNotFoundError: The raw source is missing, if raised by its reader.
    """
    path = _proceed_path(dataset_id)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use overwrite=True to rebuild it.")

    source, region = DATASETS[dataset_id]
    settings = SETTINGS[source]
    raw = settings["loader"]()
    waveform_key = settings["waveform_key"]
    native_fs_hz = raw["fs_hz"]
    regions = np.asarray(raw["regions"], dtype=str)
    labels = np.asarray(raw["labels"], dtype=str).ravel()
    selection = slice(None) if region is None else regions == region
    if not labels[selection].size:
        raise ValueError(f"No {source} units found for dataset {dataset_id} ({region}).")

    unit_ids = raw.get("unit_id")
    if unit_ids is None:
        unit_ids = [f"{source}:{row}" for row in range(len(labels))]

    # preprocess waveform data
    preparation = settings["preparation"]
    waveforms = prepare_WF(raw[waveform_key][selection], native_fs_hz, **preparation) 
    metadata = {
        "dataset_id": dataset_id,
        "source": source,
        "data_source": relpath(settings["data_source"], PROJECT_ROOT),
        "waveform_key": waveform_key,
        "preparation": preparation,
        "native_fs_hz": native_fs_hz,
        "fs_hz": preparation['target_fs_hz'],
        "labels_unique": settings["labels"],
        "positive_label": settings["positive_label"],
    }
    arrays = {
        "waveforms": waveforms,
        "regions": regions[selection],
        "labels": labels[selection],
        "unit_id": np.asarray(unit_ids, dtype=str)[selection],
        "num_neurons": len(labels[selection]),
        "num_E": np.sum(labels[selection] == settings["labels"][0]),
        "num_I": np.sum(labels[selection] == settings["labels"][1]),
    }
    if "session" in raw:
        arrays["session"] = np.asarray(raw["session"], dtype=str)[selection]

    # spike times
    has_spike_times = np.asarray(
        raw.get("has_spike_times", np.zeros(labels.size, dtype=bool)), dtype=bool
    )[selection]
    arrays["has_spike_times"] = has_spike_times
    if has_spike_times.any():
        cohort_trains = np.asarray(raw["spike_times_s"], dtype=object)[selection]
        trains = [np.asarray(train, dtype=float) for train in cohort_trains[has_spike_times]]
        # A flat numeric array and offsets keep variable-length trains pickle-free.
        arrays["spike_times_values_s"] = np.concatenate(trains)
        arrays["spike_times_offsets"] = np.cumsum([0, *(train.size for train in trains)])

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary_directory:
        draft = Path(temporary_directory) / path.name
        np.savez_compressed(draft, metadata=json.dumps(metadata), **arrays)
        if overwrite:
            draft.replace(path)
        else:
            path.hardlink_to(draft)
    return path


def load_proceed_dataset(dataset_id: str) -> dict:
    """Read a prepared cohort directly from its saved artifact.

    Args:
        dataset_id: Registered cohort ID, such as `R1`, `R2`, or `M1`.

    Returns:
        Dictionary containing the following keys. Unit arrays share one row order.

        - `waveforms` (float array, n_units x n_samples): Prepared waveforms
          in normalized amplitude units.
        - `labels` (str array, n_units): Original source labels.
        - `regions` (str array, n_units): Source region names.
        - `unit_id` (str array, n_units): Source unit IDs or source-prefixed
          zero-based release row IDs.
        - `session` (str array, n_units, optional): Recording session IDs when
          provided by the source.
        - `has_spike_times` (bool array, n_units): Whether the artifact stores
          a spike train for each unit. False for older waveform-only artifacts.
        - `spike_times_s` (object array, n_units): One 1D float array per unit
          with spike times in seconds on the source recording clock. Missing
          trains are `np.nan`. A supplied train with zero events is an empty array.
        - `fs_hz` (int or float): Prepared sampling rate in Hz.
        - `native_fs_hz` (int or float): Source sampling rate in Hz.
        - `positive_label` (str): Source label used as the positive class.
        - `labels_unique` (list of str): Unique labels, e.g., `['PYR', 'PV']`.
        - `dataset_id` (str): Registered cohort ID.
        - `source` (str): Source release name.
        - `data_source` (str): Raw source path relative to the project root.
        - `waveform_key` (str): Field selected from the raw loader result.
        - `preparation` (dict): Arguments used for waveform preparation.

            - `func` (str): Baseline statistic.
            - `target_fs_hz` (float or None): Target rate in Hz of interpolation.
            - `baseline_windows_ms` (list of pairs or None): Window bounds in
              milliseconds from the first native sample. A None bound means
              the corresponding waveform endpoint.

        - `artifact_id` (str): SHA-256 of the saved artifact for cache reuse.

    Raises:
        ValueError: The dataset ID is unknown or the artifact carries another ID.
        FileNotFoundError: The cohort artifact has not been built.
    """
    path = _proceed_path(dataset_id)
    try:
        stream = path.open("rb")
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f'Prepared dataset {dataset_id} is missing at {path}. '
            f'Run build_proceed_dataset("{dataset_id}") to create it.'
        ) from error

    with stream:
        artifact_id = sha256(stream.read()).hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as artifact:
            metadata = json.loads(artifact["metadata"].item())
            if metadata["dataset_id"] != dataset_id:
                raise ValueError(
                    f"{path} contains dataset {metadata['dataset_id']!r}, expected {dataset_id!r}."
                )
            arrays = {key: artifact[key] for key in artifact.files if key != "metadata"}

    has_spike_times = arrays.setdefault(
        "has_spike_times", np.zeros(len(arrays["labels"]), dtype=bool)
    )
    spike_times = np.full(has_spike_times.shape, np.nan, dtype=object)
    if has_spike_times.any():
        values = arrays.pop("spike_times_values_s")
        offsets = arrays.pop("spike_times_offsets")
        for unit, start, stop in zip(
            np.flatnonzero(has_spike_times), offsets[:-1], offsets[1:], strict=True
        ):
            spike_times[unit] = values[start:stop]
    arrays["spike_times_s"] = spike_times
    return {**metadata, **arrays, "artifact_id": artifact_id}
