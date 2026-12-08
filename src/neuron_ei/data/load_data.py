"""Load source releases and build or read prepared analysis datasets."""

from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from neuron_ei.preprocessing.waveform import prepare_WF
from . import PROJECT_ROOT, PROCEED_DATA_ROOT, acorn, cellexplorer, su2026, sukman2022
from ._unit_groups import UNIT_GROUP_FIELDS, map_unit_groups


SETTINGS = {
    "ACORN": acorn.SETTINGS,
    "Su2026": su2026.SETTINGS,
    "Sukman2022": sukman2022.SETTINGS,
    "CellExplorer": cellexplorer.SETTINGS,
}


# Each entry gives the source and an optional (region field, included regions) filter.
DATASETS = {
    "M1-NC": ("ACORN", ("region_area", ("Motor cortex",))),
    "M2-NC": ("Su2026", ("region_area", ("Visual cortex",))),
    "R1-NC": ("Sukman2022", ("region_group", ("Neocortex",))),
    "R1-HC": ("Sukman2022", ("region_area", ("Hippocampus",))),
}


class _PreparationMetadata(TypedDict, total=False):
    func: str
    target_fs_hz: int | float | None
    upsampling_factor: int | None
    baseline_windows_ms: list[list[float | None]] | None


class _OptionalPreparedFields(TypedDict, total=False):
    session: NDArray[np.str_]
    labels_unique: list[str]


class PreparedDataset(_OptionalPreparedFields):
    """Fields returned when loading a saved analysis cohort."""

    waveforms: NDArray[np.floating]
    original_waveforms: NDArray[np.floating]
    unit_id: NDArray[np.str_]
    labels: NDArray[np.str_]
    label_group: NDArray[np.str_]
    regions: NDArray[np.str_]
    region_area: NDArray[np.str_]
    region_group: NDArray[np.str_]
    has_spike_times: NDArray[np.bool_]
    spike_times_s: NDArray[np.object_]
    num_neurons: NDArray[np.integer]
    num_E: NDArray[np.integer]
    num_I: NDArray[np.integer]
    fs_hz: int | float
    native_fs_hz: int | float
    waveform_key: str
    preparation: _PreparationMetadata
    positive_label: str
    dataset_id: str
    source: str
    data_source: str
    artifact_id: str


def load_dataset(name: str, type: str) -> dict:
    """Load a raw release by its registered source name."""
    if type == "raw":
        return load_raw_dataset(name)
    raise ValueError("Use load_proceed_dataset(dataset_id) for prepared data.")


def load_raw_dataset(name: str) -> dict:
    """Read a source release in its native representation."""
    return SETTINGS[name]["loader"]()


def build_proceed_dataset(dataset_id: str, *, overwrite: bool = False) -> Path:
    """Build and save the prepared NPZ for a registered cohort.

    Select units in source order using the cohort's region filter and apply
    the source's waveform preparation settings. The artifact includes source
    and mapped annotations, plus available spike times in source-clock seconds.

    Args:
        dataset_id: Cohort ID in `DATASETS`, such as `R1-NC` or `M1-NC`.
        overwrite: If true, replace the existing artifact after a successful write.

    Returns:
        Path to `data/proceed/<dataset_id>/dataset.npz`. Call
        `load_proceed_dataset` to read the cohort as a dictionary.

    Raises:
        ValueError: The dataset ID is unknown, the cohort is empty, or a
            selected unit has no E/I group. Waveform preparation may also
            raise this error for invalid inputs or settings.
        FileExistsError: An artifact exists and `overwrite` is false.
        FileNotFoundError: Raised by the source reader for a missing input file.
    """
    path = _proceed_path(dataset_id)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use overwrite=True to rebuild it.")

    source, region_filter = DATASETS[dataset_id]
    settings = SETTINGS[source]
    raw = settings["loader"]()
    waveform_key = settings["waveform_key"]
    native_fs_hz = raw["fs_hz"]

    selection: slice | NDArray[np.bool_] = slice(None)
    if region_filter is not None:
        region_field, included_regions = region_filter
        selection = np.isin(raw[region_field], included_regions)

    labels = np.asarray(raw["labels"], dtype=str).ravel()
    cohort_labels = labels[selection]
    if not cohort_labels.size:
        raise ValueError(f"No {source} units found for dataset {dataset_id} ({region_filter!r}).")
    groups = {key: np.asarray(raw[key], dtype=str)[selection] for key in UNIT_GROUP_FIELDS}
    label_group = groups["label_group"]
    _require_binary_labels(dataset_id, cohort_labels, label_group)

    unit_ids = raw.get("unit_id")
    if unit_ids is None:
        unit_ids = [f"{source}:{row}" for row in range(len(labels))]

    preparation = settings["preparation"]
    original_waveforms = raw[waveform_key][selection]
    waveforms = prepare_WF(original_waveforms, native_fs_hz, **preparation)
    metadata: dict[str, object] = {
        "dataset_id": dataset_id,
        "source": source,
        "data_source": relpath(settings["data_source"], PROJECT_ROOT),
        "waveform_key": waveform_key,
        "preparation": preparation,
        "native_fs_hz": native_fs_hz,
        "fs_hz": preparation["target_fs_hz"],
        "labels_unique": settings["labels"],
        "positive_label": settings["positive_label"],
    }
    arrays: dict[str, NDArray | int | Any] = {
        "waveforms": waveforms,
        "original_waveforms": original_waveforms,
        "regions": np.asarray(raw["regions"], dtype=str)[selection],
        "labels": cohort_labels,
        **groups,
        "unit_id": np.asarray(unit_ids, dtype=str)[selection],
        "num_neurons": len(cohort_labels),
        "num_E": np.count_nonzero(label_group == "E"),
        "num_I": np.count_nonzero(label_group == "I"),
    }
    if "session" in raw:
        arrays["session"] = np.asarray(raw["session"], dtype=str)[selection]

    arrays.update(_pack_spike_times(raw, selection, labels.size))
    _write_prepared_artifact(path, metadata, arrays, overwrite=overwrite)
    return path


def load_proceed_dataset(dataset_id: str) -> PreparedDataset:
    """Load a prepared cohort from its NPZ file.

    Args:
        dataset_id: Cohort ID in `DATASETS`, such as `R1-NC` or `M1-NC`.

    Returns:
        A flat dictionary with the fields below. All per-unit arrays follow
        the same row order and have shape `(n_units,)` unless specified.

        **Per-unit data**

        - `waveforms` (float array, `(n_units, n_samples)`): Prepared mean
          waveforms with normalized amplitudes.
        - `unit_id` (str array): Source IDs or source-prefixed, zero-based
          row IDs from the raw release.
        - `session` (str array, optional): Source recording session IDs.
        - `labels` (str array): Source cell labels.
        - `label_group` (str array): Analysis labels `E` and `I`.
        - `regions` (str array): Source region labels.
        - `region_area` (str array): Intermediate anatomical category.
        - `region_group` (str array): Broad anatomical category.
        - `has_spike_times` (bool array): Availability of a saved spike train.
        - `spike_times_s` (object array): Each available entry is a 1D float
          array of timestamps in source-clock seconds. A supplied train with
          zero events is an empty array. An unavailable train is `np.nan`.

        **Cohort counts**

        - `num_neurons` (0D integer array): Total number of units.
        - `num_E` (0D integer array): Number of excitatory units.
        - `num_I` (0D integer array): Number of inhibitory units.

        **Waveform preparation**

        - `fs_hz` (int or float): Prepared waveform sampling rate in Hz.
        - `native_fs_hz` (int or float): Source waveform sampling rate in Hz.
        - `waveform_key` (str): Source waveform field used for preparation.
        - `preparation` (dict): Saved waveform preparation options.

            - `func` (str): Baseline statistic, such as `median`.
            - `baseline_windows_ms` (list of pairs or None): Baseline windows
              in ms from the first native sample. A None bound uses the
              corresponding waveform endpoint.
            - `target_fs_hz` (int, float, or None, optional): Target sampling
              rate in Hz for recipes that specify it directly.
            - `upsampling_factor` (int or None, optional): Interpolation factor
              stored by older recipes.

        **Source and artifact metadata**

        - `dataset_id` (str): Registered cohort ID.
        - `source` (str): Source release name.
        - `data_source` (str): Raw release path relative to the project root.
        - `positive_label` (str): Source label designated as positive at build time.
        - `labels_unique` (list of str, optional): Source label vocabulary.
        - `artifact_id` (str): SHA-256 of the saved artifact for cache reuse.

        For older artifacts, missing groups and counts are derived from the
        saved annotations, and absent spike trains are marked unavailable.

    Raises:
        ValueError: The dataset ID is unknown, the artifact carries another ID,
            or a unit has no E/I group.
        FileNotFoundError: The cohort artifact has not been built.
    """
    path = _proceed_path(dataset_id)
    metadata, arrays, artifact_id = _read_prepared_artifact(path, dataset_id)

    labels = arrays["labels"].ravel()
    if any(key not in arrays for key in UNIT_GROUP_FIELDS):
        source = metadata.get("source", DATASETS[dataset_id][0])
        regions = arrays.get("regions", np.full(labels.size, "Unknown"))
        for key, values in map_unit_groups(source, labels, regions).items():
            arrays.setdefault(key, values)

    label_group = arrays["label_group"]
    _require_binary_labels(dataset_id, labels, label_group)
    arrays.setdefault("num_neurons", np.asarray(labels.size))
    arrays.setdefault("num_E", np.asarray(np.count_nonzero(label_group == "E")))
    arrays.setdefault("num_I", np.asarray(np.count_nonzero(label_group == "I")))
    _restore_spike_times(arrays)
    return cast(PreparedDataset, {**metadata, **arrays, "artifact_id": artifact_id})


def _proceed_path(dataset_id: str) -> Path:
    if dataset_id not in DATASETS:
        raise ValueError(f"Unknown dataset ID {dataset_id!r}. Choose from {', '.join(DATASETS)}.")
    return PROCEED_DATA_ROOT / dataset_id / "dataset.npz"


def _require_binary_labels(
    dataset_id: str, labels: NDArray[np.str_], label_group: NDArray[np.str_]
) -> None:
    """Reject prepared cohorts with units outside the E/I groups."""
    invalid = ~np.isin(label_group, ("E", "I"))
    if invalid.any():
        unmapped = ", ".join(np.unique(labels[invalid]))
        raise ValueError(f"Prepared dataset {dataset_id} has labels without an E/I group: {unmapped}.")


def _write_prepared_artifact(
    path: Path,
    metadata: dict[str, object],
    arrays: dict[str, NDArray | int],
    *,
    overwrite: bool,
) -> None:
    """Publish a complete NPZ, atomically replacing it when requested."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary_directory:
        draft = Path(temporary_directory) / path.name
        np.savez_compressed(draft, metadata=json.dumps(metadata), **arrays)
        if overwrite:
            draft.replace(path)
        else:
            path.hardlink_to(draft)


def _read_prepared_artifact(
    path: Path, dataset_id: str
) -> tuple[dict[str, Any], dict[str, NDArray], str]:
    """Read metadata, stored arrays, and the digest from the same file."""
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

    return metadata, arrays, artifact_id


def _pack_spike_times(
    raw: dict[str, Any], selection: slice | NDArray[np.bool_], n_source_units: int
) -> dict[str, NDArray]:
    """Store available trains as flat timestamps and offsets for pickle-free I/O."""
    has_spike_times = np.asarray(
        raw.get("has_spike_times", np.zeros(n_source_units, dtype=bool)), dtype=bool
    )[selection]
    packed: dict[str, NDArray] = {"has_spike_times": has_spike_times}
    if has_spike_times.any():
        cohort_trains = np.asarray(raw["spike_times_s"], dtype=object)[selection]
        trains = [np.asarray(train, dtype=float) for train in cohort_trains[has_spike_times]]
        packed["spike_times_values_s"] = np.concatenate(trains)
        packed["spike_times_offsets"] = np.cumsum([0, *(train.size for train in trains)])
    return packed


def _restore_spike_times(arrays: dict[str, NDArray]) -> None:
    """Replace packed timestamps and offsets with one spike train per unit."""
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
