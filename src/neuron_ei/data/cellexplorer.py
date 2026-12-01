"""Load the CellExplorer ground-truth collection from its source MAT files.

The source supplies mean waveforms and upstream-filtered means on per-neuron
time grids. The raw loader preserves those grids, amplitudes, and stored
metrics. It excludes Juxta records and the known YMV01 duplicate.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from . import RAW_DATA_ROOT
from ._unit_groups import map_unit_groups

RAW_DATA_DIR = RAW_DATA_ROOT / "Rodent" / "CellExplorer"
GT_PATH = RAW_DATA_DIR / "groundTruth_cell_list.mat"
LABELS = ["PV", "PVVGAT", "VGAT", "Pyramidal", "Axo_Axonic", "SST", "VIP", "Unknown"]
GT_LABELS = LABELS


def load_raw_cellexplorer(raw_data_dir: Path = RAW_DATA_DIR) -> dict:
    """Load source waveforms, spike trains and stored neuronal metrics.

    Args:
        raw_data_dir: Directory containing the overview and session MAT files.

    Returns:
        Dictionary in retained overview order. Per-neuron arrays have shape
        (n_neurons,). Vector entries can vary in length.

        - `labels` (str array): Original ground-truth labels.
        - `regions` (str array): Source brain-region names.
        - `label_group` (str array): E, I, or Unknown for unclassified units.
        - `region_area` (str array): Intermediate anatomical category.
        - `region_group` (str array): Broad anatomical category.
        - `session` (str array): Source recording session names.
        - `UID` (int or float array): Source unit IDs, with NaN if missing.
        - `UID_session` (int array): Zero-based positions in the source session.
        - `animal` (str array): Source animal identifiers.
        - `species` (str array): Source species names.
        - `genetic_line` (str array): Source genetic line names.
        - `fs_hz` (float array): Stored waveform sampling rates in Hz, derived
          from `time_ms`.
        - `spike_times_s` (object array): One source spike train per neuron in
          seconds. Missing trains are NaN. Supplied zero-event trains are
          empty vectors.
        - `has_spike_times` (bool array): Availability of a source spike train.
        - `acg` (dict): Source autocorrelogram fields, each an object array of
          bin-value vectors in source order and units, with NaN where missing.
        - `isi` (dict): Source interspike interval histogram fields, stored in
          the same form as `acg`.
        - `histogram_metadata` (dict): Metadata keyed by source session. Each
          session has the following entries, preserving source bin coordinates
          and units where provided.

            - `acg` (dict): Source `general.acgs` metadata.
            - `isi` (dict): Source `general.isis` metadata.

        - `originalWF` (object array): Mean vectors from `waveforms.raw` in µV.
        - `filteredWF` (object array): Mean vectors from `waveforms.filt` in µV.
        - `time_ms` (object array): Sample time vectors from `waveforms.time`
          in ms.
        - `troughToPeak` (float array): Source trough-to-peak latency in ms.
        - `troughtoPeakDerivative` (float array): Source derivative-based
          trough-to-peak latency in ms.
        - `ab_ratio` (float array): Source waveform amplitude ratio.
        - `peakVoltage` (float array): Source peak voltage in µV.
        - `polarity` (float array): Source waveform polarity.
        - `spikeCount` (float array, if supplied): Source spike count.
        - `refractoryPeriodViolation` (float array, if supplied): Source
          refractory-period violation rate in per mille.
        - `thetaModulationIndex` (float array, if supplied): Source theta
          modulation index.
        - `population_modIndex` (float array, if supplied): Source population
          modulation index.
        - `firingRate*` (float arrays, if supplied): Firing rates in Hz.
        - `cv2*` (float arrays, if supplied): Dimensionless interval variability.
        - `burstIndex*` (float arrays, if supplied): Source burst statistics.
        - `acg_*` (float arrays, if supplied): Source autocorrelogram metrics,
          with time constants and refractory latency in ms.

        Missing text metadata is "Unknown". Timing fields retain their source
        names, including state-specific variants, with NaN where unavailable.
        Stored timing metrics can be available even when spike trains are missing.

    Raises:
        ValueError: Overview UIDs disagree with their source positions, or a
            waveform does not match its time vector of at least two samples.
    """
    raw_data_dir = Path(raw_data_dir)
    overview = read_cellexplorer_overview(raw_data_dir / GT_PATH.name).reset_index(drop=True)
    n_neurons = len(overview)
    waveform_fields = {"originalWF": "raw", "filteredWF": "filt", "time_ms": "time"}
    waveform_metrics = (
        "troughToPeak", "troughtoPeakDerivative", "ab_ratio", "peakVoltage", "polarity"
    )
    timing_metrics = {
        "spikeCount", "refractoryPeriodViolation", "thetaModulationIndex", "population_modIndex"
    }
    timing_prefixes = ("firingRate", "cv2", "burstIndex", "acg_")

    dataset = {
        # Unit metadata and waveform sampling rates.
        "labels": overview["ground_truth"].to_numpy(),
        "regions": overview["brain_region"].to_numpy(),
        **{
            key: overview[key].to_numpy()
            for key in ("session", "UID", "UID_session", "animal", "species", "genetic_line")
        },
        "fs_hz": np.empty(n_neurons, dtype=float),
        # Spike trains and source histograms.
        "spike_times_s": np.full(n_neurons, np.nan, dtype=object),
        "has_spike_times": np.zeros(n_neurons, dtype=bool),
        "acg": {},
        "isi": {},
        "histogram_metadata": {},
        # Source waveform vectors and metrics.
        **{key: np.empty(n_neurons, dtype=object) for key in waveform_fields},
        **{key: np.empty(n_neurons, dtype=float) for key in waveform_metrics},
    }

    # Read each source session once, releasing its other data after selection.
    for session, records in overview.groupby("session", sort=False):
        metrics = read_cellexplorer_mat(
            raw_data_dir / f"{session}.cell_metrics.cellinfo.mat", "cell_metrics"
        )
        source_uids = np.atleast_1d(metrics["UID"])
        source_indices = records["UID_session"].to_numpy(dtype=int)
        if not np.array_equal(
            source_uids[source_indices], records["UID"].to_numpy(), equal_nan=True
        ):
            raise ValueError(f"Overview UID mismatch in session {session}.")

        for row_index, source_index in zip(records.index, source_indices):
            for key, source_field in waveform_fields.items():
                values = metrics["waveforms"][source_field]
                # MAT readers squeeze a single-cell cell array into its vector.
                vector = values if source_uids.size == 1 else values[source_index]
                dataset[key][row_index] = np.asarray(vector).ravel()

            time_ms = dataset["time_ms"][row_index]
            if (
                time_ms.size < 2
                or dataset["originalWF"][row_index].shape != time_ms.shape
                or dataset["filteredWF"][row_index].shape != time_ms.shape
            ):
                raise ValueError(
                    f"Waveform/time mismatch in {session}, position {source_index}."
                )
            dataset["fs_hz"][row_index] = 1000 / np.median(np.diff(time_ms))

            if "spikes" in metrics and "times" in metrics["spikes"]:
                values = metrics["spikes"]["times"]
                vector = values if source_uids.size == 1 else values[source_index]
                dataset["spike_times_s"][row_index] = np.asarray(vector).ravel()
                dataset["has_spike_times"][row_index] = True

        for key in waveform_metrics:
            dataset[key][records.index] = np.atleast_1d(metrics[key])[source_indices]

        # Preserve all supplied timing metrics, including source-specific states.
        for key, values in metrics.items():
            if key in timing_metrics or key.startswith(timing_prefixes):
                if key not in dataset:
                    dataset[key] = np.full(n_neurons, np.nan)
                dataset[key][records.index] = np.atleast_1d(values)[source_indices]

        for group in ("acg", "isi"):
            for key, values in metrics.get(group, {}).items():
                if key not in dataset[group]:
                    dataset[group][key] = np.full(n_neurons, np.nan, dtype=object)
                # Source numeric histograms use (bins, cells) before squeezing.
                histograms = np.asarray(values).reshape(-1, source_uids.size)
                for row_index, source_index in zip(records.index, source_indices):
                    dataset[group][key][row_index] = histograms[:, source_index]

        general = metrics.get("general", {})
        dataset["histogram_metadata"][session] = {
            "acg": general.get("acgs", {}),
            "isi": general.get("isis", {}),
        }

    dataset.update(map_unit_groups("CellExplorer", dataset["labels"], dataset["regions"]))
    return dataset


# Waveform grids vary by neuron. This source has no preparation recipe yet.
SETTINGS = {
    "loader": load_raw_cellexplorer,
    "data_source": RAW_DATA_DIR,
    "waveform_key": "filteredWF",
    "labels": LABELS,
}


def read_cellexplorer_overview(gt_path: Path = GT_PATH) -> pd.DataFrame:
    """Read usable ground-truth records with normalized missing metadata.

    Args:
        gt_path: Path to the source ground-truth overview MAT file.

    Returns:
        DataFrame in source overview order with these columns.

        - `session` (str): Source recording session name.
        - `UID` (int or float): Source unit ID, with NaN if missing.
        - `ground_truth` (str): Original ground-truth label.
        - `animal` (str): Source animal identifier.
        - `species` (str): Source species name.
        - `brain_region` (str): Source brain-region name.
        - `genetic_line` (str): Source genetic line name.
        - `UID_session` (int): Zero-based record position in its source
          session, assigned before excluding Juxta and the YMV01 duplicate.

        Missing text is "Unknown".
    """
    gt = read_cellexplorer_mat(gt_path, "gt")
    overview = pd.DataFrame({
        "session": gt["menu_name"],
        "UID": np.asarray(gt["menu_UID"]),
        "ground_truth": gt["menu_groundTruth"],
        "animal": gt["menu_animals"],
        "species": gt["menu_species"],
        "brain_region": gt["menu_brainRegion"],
        "genetic_line": gt["menu_geneticLine"],
    })
    # UID is numeric. Other source metadata columns contain text.
    for column in overview:
        missing_value = np.nan if column == "UID" else "Unknown"
        values = overview[column].map(
            lambda value: missing_value
            if isinstance(value, np.ndarray) and value.size == 0
            else value
        )
        overview[column] = values.replace(["", "NOT", "Unknown"], missing_value).fillna(
            missing_value
        )
    # Preserve integer identifiers when complete; missing UIDs require floats.
    overview["UID"] = overview["UID"].astype(
        int if overview["UID"].notna().all() else float
    )
    overview["UID_session"] = overview.groupby("session", sort=False).cumcount()

    juxta = overview["ground_truth"].eq("Juxta")
    duplicate = overview["animal"].eq("YMV01") & overview["UID_session"].eq(1)
    return overview.drop(overview.index[juxta | duplicate])


def read_cellexplorer_mat(path: Path, variable: str) -> dict:
    """Read a CellExplorer struct from an ordinary or v7.3 MAT file.

    Args:
        path: Path to a local MAT file.
        variable: Top-level struct name: "gt" or "cell_metrics".

    Returns:
        Source struct fields as nested dictionaries, arrays, and strings.
        Singleton axes are squeezed.
    """
    import h5py

    if not h5py.is_hdf5(path):
        return loadmat(path, variable_names=[variable], simplify_cells=True)[variable]

    def decode(node):
        if isinstance(node, h5py.Group):
            return {key: decode(value) for key, value in node.items()}
        if node.attrs.get("MATLAB_empty", False):
            return np.empty(0)
        values = node[()].T  # HDF5 stores MATLAB dimensions in reverse order.
        if node.attrs.get("MATLAB_class") == b"char":
            return values.astype("<u2").tobytes().decode("utf-16le")
        if h5py.check_dtype(ref=node.dtype) is not None:
            decoded = np.empty(values.shape, dtype=object)
            for index, reference in np.ndenumerate(values):
                decoded[index] = decode(node.file[reference])
            return decoded.item() if decoded.size == 1 else decoded.squeeze()
        return values.squeeze()

    with h5py.File(path, "r") as file:
        return decode(file[variable])
