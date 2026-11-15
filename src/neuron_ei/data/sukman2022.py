"""Load the Sukman & Stark (2022) source release without waveform preparation.

The release contains sorted spike snippets for one shank, tags for 980 units,
and unnormalized mean waveforms for 512 PYR/PV units.
``raw`` denotes this project's source-loading stage: acquisition filtering,
detrending, sorting, and unit selection already happened upstream.

Saved means are (8 channels, 32 samples) at 20 kHz, in the source ADC-count
scale. They precede Fourier upsampling, main-channel scaling, and delta
transformation. All 512 means are stored in ``clusters_data_wf_trans``;
despite that directory name, its saved means are not delta-transformed.
See README.md and the Sukman section of test_Data.ipynb for provenance.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from . import RAW_DATA_ROOT

RAW_DATA_DIR = RAW_DATA_ROOT / "Rodent" / "Sukman & Stark, 2022"
FS_HZ = 20_000
N_CHANNELS = 8
N_SAMPLES = 32
LABELS = {-3: "Conflicting", -1: "Untagged", 0: "PV", 1: "PYR"}


def read_sukman2022_overview(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Read all tagging records and report locally available data stages.

    Args:
        raw_data_dir: Release directory containing tags.mat and data folders.

    Returns:
        One row per tags.mat record, in source order. Includes unit_id,
        session, shank, cluster_id, region_code, regions, original act/exc/inh
        flags, label_code and labels, plus has_mean_waveform and
        has_raw_spikes. The last flag indicates available shank files.
        Region 0 is neocortex; positive codes denote CA1. Labels follow
        read_data.determine_cluster_label: exc alone is PYR; act or inh
        without exc is PV; overlapping excitatory tags are Conflicting.
        The undocumented third shankclu column is retained as shankclu_extra.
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
    frame["labels"] = frame["label_code"].map(LABELS)
    frame["regions"] = np.where(frame["region_code"].eq(0), "neocortex", "CA1")
    post = root / "postprocess_data"
    frame["has_mean_waveform"] = frame["unit_id"].isin(
        p.stem for p in (post / "clusters_data_wf_trans/mean_spikes").glob("*.npy"))
    frame["has_raw_spikes"] = [
        all((root / "raw_data" / session / f"{session}.{suffix}.{shank}").is_file()
            for suffix in ("spk", "clu", "res"))
        for session, shank in zip(frame["session"], frame["shank"])
    ]
    return frame


def load_raw_sukman2022(raw_data_dir: Path = RAW_DATA_DIR) -> dict:
    """Load available source mean waveforms in tagging-record order.

    Args:
        raw_data_dir: Release directory containing tags.mat and postprocess_data.

    Returns:
        Dictionary with originalWF (n_units, 32), multichannelWF (n_units,
        8, 32), zero-based main_channel (n_units,), common time_ms (32,)
        measured from snippet start, scalar fs_hz, and amplitude_unit.
        All overview columns are also returned as aligned per-unit arrays.
        originalWF selects the channel with largest peak-to-peak range.
        Stored amplitudes and polarity are preserved; no scaling, filtering,
        inversion, alignment, or upsampling is applied here.

    Raises:
        FileNotFoundError: No source means are available.
        ValueError: A source mean does not have the release's (8, 32) shape.
    """
    root = Path(raw_data_dir)
    overview = read_sukman2022_overview(root)
    overview = overview.loc[overview["has_mean_waveform"]]
    if overview.empty:
        raise FileNotFoundError(f"No Sukman source mean waveforms in {root}")
    directory = root / "postprocess_data/clusters_data_wf_trans/mean_spikes"
    means = []
    for unit_id in overview["unit_id"]:
        waveform = np.load(directory / f"{unit_id}.npy", allow_pickle=False)
        if waveform.shape != (N_CHANNELS, N_SAMPLES):
            raise ValueError(f"{unit_id}: expected mean waveform shape (8, 32), got {waveform.shape}")
        means.append(waveform)
    multichannel = np.stack(means)
    main_channel = np.ptp(multichannel, axis=2).argmax(axis=1)
    return {
        **{column: overview[column].to_numpy() for column in overview},
        "originalWF": multichannel[np.arange(len(multichannel)), main_channel],
        "multichannelWF": multichannel,
        "main_channel": main_channel,
        "time_ms": np.arange(N_SAMPLES) / FS_HZ * 1000,
        "fs_hz": FS_HZ,
        "amplitude_unit": "ADC counts",
    }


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
        Dictionary with waveforms (n_spikes, 8, 32), spike_times_ms relative
        to session start, time_ms (32,) relative to snippet start, fs_hz,
        amplitude_unit, unit_id and light_removed. Values preserve signed
        little-endian int16 ADC counts. The large spk file is memory-mapped;
        only this unit's selected spikes are copied. No polarity correction
        or other waveform preparation is applied.

    Raises:
        FileNotFoundError: Raw files for the requested session/shank are absent.
        ValueError: Spike labels, timestamps and binary snippets do not align.
    """
    session, shank, cluster_id = unit_id.rsplit("_", 2)
    prefix = Path(raw_data_dir) / "raw_data" / session / session
    cluster_ids = np.loadtxt(f"{prefix}.clu.{shank}", dtype=int, ndmin=1)[1:]
    times = np.loadtxt(f"{prefix}.res.{shank}", dtype=np.int64, ndmin=1)
    spk_path = Path(f"{prefix}.spk.{shank}")
    expected_bytes = len(times) * N_CHANNELS * N_SAMPLES * 2
    if len(cluster_ids) != len(times) or spk_path.stat().st_size != expected_bytes:
        raise ValueError(f"Spike files do not align for {session}, shank {shank}")
    times_ms = times / FS_HZ * 1000
    selected = cluster_ids == int(cluster_id)
    if remove_light:
        pairs = np.asarray(loadmat(f"{prefix}.stm")["pairs"]).reshape(-1, 2)
        for start_ms, end_ms in pairs:
            selected &= ~((times_ms >= start_ms - 10) & (times_ms <= end_ms + 10))
    snippets = np.memmap(spk_path, mode="r", dtype="<i2",
                         shape=(len(times), N_SAMPLES, N_CHANNELS))
    return {
        "unit_id": unit_id,
        "waveforms": snippets[selected].transpose(0, 2, 1),
        "spike_times_ms": times_ms[selected],
        "time_ms": np.arange(N_SAMPLES) / FS_HZ * 1000,
        "fs_hz": FS_HZ,
        "amplitude_unit": "ADC counts",
        "light_removed": remove_light,
    }
