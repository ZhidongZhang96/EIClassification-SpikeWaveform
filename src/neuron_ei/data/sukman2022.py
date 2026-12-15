"""Load the Sukman & Stark (2022) source release without waveform preparation.

The release contains sorted spike snippets for one shank, tags for 980 units,
and unnormalized mean waveforms for 512 PYR/PV units.
``raw`` denotes this project's source-loading stage: acquisition filtering,
detrending, sorting, and unit selection already happened upstream.

Saved means are (8 channels, 32 samples) at 20 kHz. The loaders convert
source ADC counts to µV using the authors' Figure 1B plotting convention.
The saved means precede Fourier upsampling, main-channel normalization, and delta
transformation. All 512 means are stored in ``clusters_data_wf_trans``;
despite that directory name, its saved means are not delta-transformed.
Recorded spike times are supplied only for the demo shank, covering five of
the 512 units with means. Missing trains are represented as np.nan.
See README.md and the Sukman section of data_examples.ipynb for provenance.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from . import RAW_DATA_ROOT
from ._unit_groups import map_unit_groups

RAW_DATA_DIR = RAW_DATA_ROOT / "Rodent" / "Sukman & Stark, 2022"
FS_HZ = 20_000
N_CHANNELS = 8
N_SAMPLES = 32

# Match VOL_RANGE, AMPLIFICATION, and NBITS in SpatiotemporalSpiking/src/constants.py.
ADC_VOLTAGE_RANGE_V = 8
AMPLIFIER_GAIN = 1_000
ADC_BITS = 16
MICROVOLTS_PER_COUNT = ADC_VOLTAGE_RANGE_V * 1e6 / (AMPLIFIER_GAIN * 2**ADC_BITS)

LABELS_MAP = {-3: "Conflicting", -1: "Untagged", 0: "PV", 1: "PYR"}
REGIONS = {0: "Neocortex", 1: "CA1"}

LABELS = ["PYR", "PV"]


def load_raw_sukman2022(
    raw_data_dir: Path = RAW_DATA_DIR,
    *,
    remove_light: bool = False,
) -> dict:
    """Load source means and available recorded spike times in tagging order.

    In the supplied release, the saved means cover the PYR and PV units.

    Args:
        raw_data_dir: Release directory containing `tags.mat` and `postprocess_data`.
        remove_light: Exclude spikes in light intervals with inclusive 10 ms
            margins. False retains all recorded events. The saved means
            already exclude light intervals.

    Returns:
        Dictionary in tagging order for units with saved means. Per-unit
        arrays have shape `(n_units,)` unless specified.

        - `unit_id` (str array): Source session_shank_cluster IDs.
        - `session` (str array): Recording session names.
        - `labels` (str array): Original cell labels.
        - `regions` (str array): Source brain-region names.
        - `label_group` (str array): E, I, or Unknown.
        - `region_area` (str array): Intermediate anatomical category.
        - `region_group` (str array): Broad anatomical category.
        - `originalWF` (float array, `(n_units, 32)`): Main-channel source
          means in µV.
        - `main_channel` (int array): Zero-based channels selected by
          largest peak-to-peak range in each saved mean.
        - `multichannelWF` (float array, `(n_units, 8, 32)`): All-channel means
          in µV.
        - `time_ms` (float array, `(32,)`): Shared snippet-relative times in ms.
        - `fs_hz` (int): Native sampling rate, 20,000 Hz.
        - `amplitude_unit` (str): `µV`.
        - `spike_times_s` (object array): Session-relative spike vectors in
          seconds. Missing trains are `np.nan`. Supplied trains with zero
          selected events are empty vectors.
        - `has_spike_times` (bool array): Availability of cluster assignments
          and timestamps for each unit's shank.
        - `light_removed` (bool): Whether light exclusion was requested for spike times.

    Raises:
        FileNotFoundError: No source means are available.
        ValueError: A source mean has the wrong shape, or spike assignments
            and timestamps do not align.
    """
    root = Path(raw_data_dir)
    overview = read_sukman2022_overview(root)
    overview = overview.loc[overview["has_mean_waveform"]].reset_index(drop=True)
    if overview.empty:
        raise FileNotFoundError(f"No Sukman source mean waveforms in {root}")

    directory = root / "postprocess_data" / "clusters_data_wf_trans" / "mean_spikes"
    means = []
    for unit_id in overview["unit_id"]:
        waveform = np.load(directory / f"{unit_id}.npy", allow_pickle=False)
        if waveform.shape != (N_CHANNELS, N_SAMPLES):
            raise ValueError(f"{unit_id}: expected mean waveform shape (8, 32), got {waveform.shape}")
        means.append(waveform)
    multichannelWF = np.stack(means) * MICROVOLTS_PER_COUNT
    main_channel = np.ptp(multichannelWF, axis=2).argmax(axis=1)

    originalWF = multichannelWF[np.arange(len(multichannelWF)), main_channel]

    spike_times_s = np.full(len(overview), np.nan, dtype=object)
    has_spike_times = np.zeros(len(overview), dtype=bool)
    for (session, shank), records in overview.groupby(["session", "shank"], sort=False):
        prefix = root / "raw_data" / session / session
        if not all(Path(f"{prefix}.{suffix}.{shank}").is_file()
                   for suffix in ("clu", "res")):
            continue
        cluster_ids, times_ms = _read_spike_times(prefix, shank)
        if remove_light:
            keep = _outside_light_intervals(times_ms, prefix)
            cluster_ids, times_ms = cluster_ids[keep], times_ms[keep]
        for row_index, cluster_id in zip(records.index, records["cluster_id"]):
            spike_times_s[row_index] = times_ms[cluster_ids == cluster_id] / 1000
            has_spike_times[row_index] = True

    overview_only_columns = {
        "shank", "shankclu_extra", "cluster_id", "region_code",
        "act", "exc", "inh", "label_code", "has_mean_waveform", "has_raw_spikes",
    }

    dataset = {
        **{
            column: overview[column].to_numpy()
            for column in overview
            if column not in overview_only_columns
        },
        "originalWF": originalWF,
        "main_channel": main_channel,
        "multichannelWF": multichannelWF,
        "time_ms": np.arange(N_SAMPLES) / FS_HZ * 1000,
        "fs_hz": FS_HZ,
        "amplitude_unit": "µV",
        "spike_times_s": spike_times_s,
        "has_spike_times": has_spike_times,
        "light_removed": remove_light,
    }
    dataset.update(map_unit_groups("Sukman2022", dataset["labels"], dataset["regions"]))
    return dataset


SETTINGS = {
    "loader": load_raw_sukman2022,
    "data_source": RAW_DATA_DIR,
    "waveform_key": "originalWF",
    "positive_label": LABELS[0],
    "labels": LABELS,
    "preparation": {
        "func": "median",
        "target_fs_hz": 1_000_000,
        "baseline_windows_ms": ((None, 0.10), (1.50, None)),
    },
}


def read_sukman2022_overview(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Read all tagging records and report locally available data stages.

    Args:
        raw_data_dir: Release directory containing tags.mat and data folders.

    Returns:
        DataFrame in `tags.mat` record order with these columns.

        - `session` (str): Recording session name.
        - `shank` (int): Probe shank number.
        - `cluster_id` (int): Sorted unit identifier within the session/shank.
        - `shankclu_extra` (numeric): Undocumented third source column of `shankclu`.
        - `region_code` (int): Source region code, 0 for neocortex and 1 for CA1.
        - `act` (int): Source optical-activation flag.
        - `exc` (int): Source excitatory-connectivity flag.
        - `inh` (int): Source inhibitory-connectivity flag.
        - `unit_id` (str): Combined session_shank_cluster identifier.
        - `label_code` (int): 1 for PYR, 0 for PV, -1 for untagged and -3 for
          conflicting tags, following `read_data.determine_cluster_label`.
        - `labels` (str): Decoded source label. `exc` alone gives PYR.
          Either `act` or `inh` alone gives PV, as does their combination.
          Excitatory and inhibitory evidence together give Conflicting.
        - `regions` (str): Decoded brain-region name.
        - `has_mean_waveform` (bool): A saved unit mean is available.
        - `has_raw_spikes` (bool): The recording shank has spk/clu/res files.
    """
    root = Path(raw_data_dir)
    tags = loadmat(root / "tags.mat", simplify_cells=True)
    shankclu = np.atleast_2d(tags["shankclu"])
    frame = pd.DataFrame({
        "session": np.atleast_1d(tags["filename"]),
        "shank": shankclu[:, 0].astype(int),
        "cluster_id": shankclu[:, 1].astype(int),
        "shankclu_extra": shankclu[:, 2],
        "region_code": np.atleast_1d(tags["region"]),
        **{key: np.atleast_1d(tags[key]) for key in ("act", "exc", "inh")},
    })
    frame["unit_id"] = (frame["session"] + "_" + frame["shank"].astype(str)
                        + "_" + frame["cluster_id"].astype(str))
    inhibitory = frame["act"].eq(1) | frame["inh"].eq(1)
    frame["label_code"] = np.where(
        frame["exc"].eq(1), np.where(inhibitory, -3, 1),
        np.where(inhibitory, 0, -1),
    )
    frame["labels"] = frame["label_code"].map(LABELS_MAP)
    frame["regions"] = frame["region_code"].map(REGIONS)
    post = root / "postprocess_data"
    frame["has_mean_waveform"] = frame["unit_id"].isin(
        p.stem for p in (post / "clusters_data_wf_trans/mean_spikes").glob("*.npy"))
    frame["has_raw_spikes"] = [
        all((root / "raw_data" / session / f"{session}.{suffix}.{shank}").is_file()
            for suffix in ("spk", "clu", "res"))
        for session, shank in zip(frame["session"], frame["shank"])
    ]
    return frame


def load_sukman2022_spikes(
    unit_id: str,
    raw_data_dir: Path = RAW_DATA_DIR,
    *,
    remove_light: bool = False,
) -> dict:
    """Load one unit's individual sorted snippets from spk/clu/res files.

    Args:
        unit_id: Source ID, e.g. es25nov11_13_3_3 (session_shank_cluster).
        raw_data_dir: Release directory containing raw_data.
        remove_light: Exclude spikes in every .stm light interval expanded
            by 10 ms on both sides, inclusive, matching light_removal.py.

    Returns:
        Dictionary with these keys.

        - `unit_id` (str): Source session_shank_cluster identifier.
        - `waveforms` (float array, `(n_spikes, 8, 32)`): Recorded snippets in
          µV. The loader memory-maps the spk file and converts only the
          selected unit's snippets.
        - `spike_times_ms` (float array, `(n_spikes,)`): Session-relative times in ms.
        - `time_ms` (float array, `(32,)`): Shared snippet-relative times in ms.
        - `fs_hz` (int): Native sampling rate, 20,000 Hz.
        - `amplitude_unit` (str): `µV`.
        - `light_removed` (bool): Whether light exclusion was requested.

    Raises:
        FileNotFoundError: Raw files for the requested session/shank are absent.
        ValueError: Spike labels, timestamps and binary snippets do not align.
    """
    session, shank, cluster_id = unit_id.rsplit("_", 2)
    prefix = Path(raw_data_dir) / "raw_data" / session / session
    cluster_ids, times_ms = _read_spike_times(prefix, shank)
    spk_path = Path(f"{prefix}.spk.{shank}")
    expected_bytes = len(times_ms) * N_CHANNELS * N_SAMPLES * 2
    if spk_path.stat().st_size != expected_bytes:
        raise ValueError(f"Spike files do not align for {session}, shank {shank}")
    selected = cluster_ids == int(cluster_id)
    if remove_light:
        selected &= _outside_light_intervals(times_ms, prefix)
    snippets = np.memmap(spk_path, mode="r", dtype="<i2",
                         shape=(len(times_ms), N_SAMPLES, N_CHANNELS))
    return {
        "unit_id": unit_id,
        "waveforms": snippets[selected].transpose(0, 2, 1) * MICROVOLTS_PER_COUNT,
        "spike_times_ms": times_ms[selected],
        "time_ms": np.arange(N_SAMPLES) / FS_HZ * 1000,
        "fs_hz": FS_HZ,
        "amplitude_unit": "µV",
        "light_removed": remove_light,
    }


def _read_spike_times(prefix: Path, shank: int | str) -> tuple[np.ndarray, np.ndarray]:
    """Read aligned cluster IDs and session-relative spike timestamps.

    Args:
        prefix: Recording path without file suffixes, e.g. session/session.
        shank: Recording shank number used in the clu/res suffixes.

    Returns:
        Tuple of cluster IDs and session-relative times in milliseconds.

    Raises:
        ValueError: The numbers of assignments and timestamps disagree.
    """
    cluster_ids = np.loadtxt(f"{prefix}.clu.{shank}", dtype=int, ndmin=1)[1:]
    times = np.loadtxt(f"{prefix}.res.{shank}", dtype=np.int64, ndmin=1)
    if len(cluster_ids) != len(times):
        raise ValueError(f"Spike assignments and timestamps do not align: {prefix}, shank {shank}")
    return cluster_ids, times / FS_HZ * 1000


def _outside_light_intervals(times_ms: np.ndarray, prefix: Path) -> np.ndarray:
    """Select events outside light intervals with inclusive 10 ms margins.

    Args:
        times_ms: Session-relative spike times in milliseconds.
        prefix: Recording path locating the source .stm file.

    Returns:
        Boolean vector selecting spontaneous events in source order.
    """
    pairs = np.asarray(loadmat(f"{prefix}.stm")["pairs"]).reshape(-1, 2)
    keep = np.ones(len(times_ms), dtype=bool)
    for start_ms, end_ms in pairs:
        keep &= ~((times_ms >= start_ms - 10) & (times_ms <= end_ms + 10))
    return keep
