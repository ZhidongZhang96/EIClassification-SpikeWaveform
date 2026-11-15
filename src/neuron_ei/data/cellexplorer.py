"""Load the source CellExplorer MAT collection at the raw-data stage.

``load_raw_cellexplorer`` returns a dictionary aligned along the neuron axis:

* ``labels``, ``regions``, ``session``, ``UID``, ``UID_session``, ``animal``,
  ``species``, ``genetic_line``: metadata arrays of shape ``(n_neurons,)``.
  Labels retain the original ground-truth names; missing text is "Unknown".
* ``originalWF``, ``filteredWF``, ``time_ms``: object arrays of shape
  ``(n_neurons,)``. Each entry is a one-dimensional vector. They map to
  ``waveforms.raw``, ``waveforms.filt`` and ``waveforms.time`` respectively.
  Amplitudes are in microvolts and time is in milliseconds. Vector lengths
  vary across neurons, so these are not dense waveform matrices.
* ``fs_hz``: one stored-waveform grid frequency per neuron, derived from
  ``time_ms``; this need not equal the original acquisition frequency.
* ``troughToPeak``, ``troughtoPeakDerivative``, ``ab_ratio``, ``peakVoltage``,
  ``polarity``: source waveform metrics of shape ``(n_neurons,)``. The two
  latency metrics use milliseconds and ``peakVoltage`` uses microvolts.
* ``spike_times_s``: object array ``(n_neurons,)`` containing each source spike
  train in seconds. Missing trains are np.nan; a provided zero-event train
  remains an empty vector. ``has_spike_times`` is the corresponding boolean
  availability array. Stored summary metrics can exist without spike trains.
* Timing metrics retain their source names as numeric ``(n_neurons,)`` arrays:
  ``spikeCount``, ``refractoryPeriodViolation``, ``thetaModulationIndex``,
  ``population_modIndex``, and all ``firingRate*``, ``cv2*``, ``burstIndex*`` and
  ``acg_*`` fields, including state-specific variants. Unavailable values are
  np.nan. Firing rates use Hz, ACG time constants/refractory latency use ms,
  and ``refractoryPeriodViolation`` uses per mille; other statistics retain
  their source definitions, including dimensionless variability/burst ratios.
* ``acg`` and ``isi``: dictionaries preserving every source histogram field.
  Each field is an object array ``(n_neurons,)`` of bin-value vectors, with
  np.nan for missing entries. Counts, rates and source-normalized variants
  retain their original scales and bin order.
* ``histogram_metadata[session]``: session-level ``acg``/``isi`` metadata copied
  from ``general.acgs``/``general.isis`` where provided, preserving the source
  bin coordinates and units. This dictionary is keyed by session, not neuron.

Raw refers to this project's loading stage: the source already supplies mean
waveforms and an upstream-filtered mean. Loading preserves their amplitudes,
time grids and metric values; resampling and normalization belong downstream.
Record selection follows ``read_cellexplorer_overview`` (Juxta excluded and
the known YMV01 duplicate removed). ``UID_session`` retains the zero-based
position in the source session, while the dictionary's row axis is contiguous.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import h5py
from scipy.io import loadmat

from . import RAW_DATA_ROOT

RAW_DATA_DIR = RAW_DATA_ROOT / 'Rodent' / 'CellExplorer'

GT_PATH = RAW_DATA_DIR / "groundTruth_cell_list.mat"

GT_LABELS = ['PV', 'PVVGAT', 'VGAT', 'Pyramidal', 'Axo_Axonic', 'SST', 'VIP', 'Unknown']

def read_cellexplorer_overview(gt_path: Path = GT_PATH):
    """Read usable ground-truth records with normalized missing metadata.

    Args:
        gt_path: Path to the source ground-truth overview MAT file.

    Returns:
        Overview DataFrame with missing text set to "Unknown" and missing
        numerical values set to np.nan.
    """
    gt = read_cellexplorer_mat(gt_path, 'gt')
    overview = pd.DataFrame({
        "session": gt["menu_name"],
        "UID": np.asarray(gt["menu_UID"]),
        "ground_truth": gt["menu_groundTruth"],
        "animal": gt["menu_animals"],
        "species": gt["menu_species"],
        "brain_region": gt["menu_brainRegion"],
        "genetic_line": gt["menu_geneticLine"],
    })
    # Normalize the missing value
    # UID is numerical; the remaining source metadata columns contain text.
    for column in overview:
        missing_value = np.nan if column == "UID" else "Unknown"
        overview[column] = overview[column].map(
            lambda value: missing_value
            if isinstance(value, np.ndarray) and value.size == 0
            else value
        ).replace(["", "Unknown"], missing_value).replace(["NOT", "Unknown"], missing_value).fillna(missing_value)
    # Preserve integer identifiers when complete; missing UIDs require floats.
    overview["UID"] = overview["UID"].astype(
        int if overview["UID"].notna().all() else float
    )
    overview["UID_session"] = overview.groupby("session", sort=False).cumcount()

    # Remove the unusable session
    mask_hc_1 = overview['ground_truth'] == 'Juxta'     # hc-1 dataset
    mask_repeated = (overview['animal'] == 'YMV01') & (overview['UID_session'] == 1)    # repeated session
    overview = overview.drop(overview.index[mask_hc_1 | mask_repeated])

    return overview


def load_raw_cellexplorer(raw_data_dir: Path = RAW_DATA_DIR) -> dict:
    """Load source waveforms, spike trains and stored neuronal metrics.

    Args:
        raw_data_dir: Directory containing the overview and session MAT files.

    Returns:
        Dictionary with metadata, waveforms, spike trains, timing metrics and
        ACG/ISI data in retained overview order. Histogram metadata is grouped
        separately by session. See the module docstring for keys and units.

    Raises:
        ValueError: Overview UIDs disagree with their source positions, or a
            waveform does not match its time vector of at least two samples.
    """
    raw_data_dir = Path(raw_data_dir)
    overview = read_cellexplorer_overview(
        raw_data_dir / "groundTruth_cell_list.mat"
    ).reset_index(drop=True)
    n_neurons = len(overview)
    dataset = {
        "labels": overview["ground_truth"].to_numpy(),
        "regions": overview["brain_region"].to_numpy(),
        **{
            key: overview[key].to_numpy()
            for key in ("session", "UID", "UID_session", "animal", "species", "genetic_line")
        },
        "fs_hz": np.empty(n_neurons, dtype=float),
        "spike_times_s": np.full(n_neurons, np.nan, dtype=object),
        "has_spike_times": np.zeros(n_neurons, dtype=bool),
        "acg": {},
        "isi": {},
        "histogram_metadata": {},
    }
    waveform_fields = {"originalWF": "raw", "filteredWF": "filt", "time_ms": "time"}
    waveform_metrics = (
        "troughToPeak", "troughtoPeakDerivative", "ab_ratio", "peakVoltage", "polarity"
    )
    timing_metrics = {
        "spikeCount", "refractoryPeriodViolation", "thetaModulationIndex", "population_modIndex"
    }
    timing_prefixes = ("firingRate", "cv2", "burstIndex", "acg_")
    for key in waveform_fields:
        dataset[key] = np.empty(n_neurons, dtype=object)
    for key in waveform_metrics:
        dataset[key] = np.empty(n_neurons, dtype=float)

    # Read each source session once, releasing its other data after selection.
    for session, records in overview.groupby("session", sort=False):
        metrics = read_cellexplorer_mat(
            raw_data_dir / f"{session}.cell_metrics.cellinfo.mat", "cell_metrics"
        )
        source_uids = np.atleast_1d(metrics["UID"])
        source_indices = records["UID_session"].to_numpy(dtype=int)
        if not np.array_equal(source_uids[source_indices], records["UID"].to_numpy(), equal_nan=True):
            raise ValueError(f"Overview UID mismatch in session {session}.")

        for row_index, source_index in zip(records.index, source_indices):
            for key, source_field in waveform_fields.items():
                values = metrics["waveforms"][source_field]
                # MAT readers squeeze a single-cell cell array into its vector.
                vector = values if source_uids.size == 1 else values[source_index]
                dataset[key][row_index] = np.asarray(vector).ravel()

            time_ms = dataset["time_ms"][row_index]
            if (time_ms.size < 2
                    or dataset["originalWF"][row_index].shape != time_ms.shape
                    or dataset["filteredWF"][row_index].shape != time_ms.shape):
                raise ValueError(f"Waveform/time mismatch in {session}, position {source_index}.")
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
            "acg": general.get("acgs", {}), "isi": general.get("isis", {})
        }

    return dataset


def read_cellexplorer_mat(path: Path, variable: str) -> dict:
    """Read a CellExplorer struct from an ordinary or v7.3 MAT file.

    Args:
        path: Path to a local MAT file.
        variable: Top-level struct name: "gt" or "cell_metrics".

    Returns:
        Nested dictionaries with arrays and strings; singleton axes are squeezed.
    """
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

    
