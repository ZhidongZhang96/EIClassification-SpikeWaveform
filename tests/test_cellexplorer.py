"""Check raw waveform and spike-timing loading against real MAT fixtures."""

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from neuron_ei.data import cellexplorer, load_dataset


def _cell_array(vectors):
    """Pack vectors into a MATLAB row cell array."""
    cells = np.empty((1, len(vectors)), dtype=object)
    for index, vector in enumerate(vectors):
        cells[0, index] = np.asarray(vector)
    return cells


@pytest.fixture
def raw_collection(tmp_path):
    """Write single-cell, multi-cell and duplicate-unit source sessions."""
    overview = {
        "menu_name": np.array(["multi", "multi", "single", "duplicate", "duplicate", "juxta"], dtype=object),
        "menu_UID": [4, 11, 9, 1, 1, 1],
        "menu_groundTruth": np.array(["PV", "SST", "VIP", "PVVGAT", "PVVGAT", "Juxta"], dtype=object),
        "menu_animals": np.array(["mouse_a", "mouse_a", "mouse_b", "YMV01", "YMV01", "rat_a"], dtype=object),
        "menu_species": np.array(["Mouse"] * 6, dtype=object),
        "menu_brainRegion": np.array(["CA1"] * 6, dtype=object),
        "menu_geneticLine": np.array(["line"] * 6, dtype=object),
    }
    savemat(tmp_path / "groundTruth_cell_list.mat", {"gt": overview})
    sessions = {
        "multi": ([4, 11], [[10., -100., 20.], [30., -60., 15., 5.]],
                  [[-.05, 0., .05], [-.1, -.05, 0., .05]]),
        "single": ([9], [[40., -80., 20., 10., 0.]], [[-.2, -.1, 0., .1, .2]]),
        "duplicate": ([1, 1], [[50., -75., 100.]] * 2, [[-.05, 0., .05]] * 2),
    }
    spike_times = {"multi": [[.1, .4, .9], []], "duplicate": [[.2, .5]] * 2}
    spike_counts = {"multi": [3, 0], "single": [8], "duplicate": [2, 2]}
    acgs = {"multi": [[0., 1.], [2., 3.], [4., 5.]],
            "single": [[6.], [7.]], "duplicate": [[8., 8.], [9., 9.], [10., 10.]]}
    isis = {"multi": [[11., 12.], [13., 14.]],
            "single": [[15.], [16.]], "duplicate": [[17., 17.], [18., 18.]]}
    for session, (uids, waveforms, times) in sessions.items():
        count = len(uids)
        metrics = {
            "UID": uids,
            "waveforms": {
                "raw": _cell_array(waveforms),
                "filt": _cell_array([np.asarray(waveform) * .5 for waveform in waveforms]),
                "time": _cell_array(times),
            },
            "troughToPeak": np.arange(count) + .25,
            "troughtoPeakDerivative": np.arange(count) + .15,
            "ab_ratio": np.arange(count) + .4,
            "peakVoltage": np.arange(count) + 120.,
            "polarity": np.arange(count) - .5,
            "spikeCount": spike_counts[session],
            "firingRate": np.arange(count) + 5.,
            "cv2": np.arange(count) + .2,
            "acg_tau_rise": np.arange(count) + 6.25,
            "acg": {"narrow": np.array(acgs[session])},
            "isi": {"log10": np.array(isis[session])},
            "general": {"acgs": {"log10": np.array([.001, .01])},
                        "isis": {"log10": np.array([.002, .02])}},
        }
        if session in spike_times:
            metrics["spikes"] = {"times": _cell_array(spike_times[session])}
        if session == "multi":
            metrics["firingRate_NREMstate"] = np.array([2.5, 0.])
            metrics["burstIndex_Doublets"] = np.array([np.nan, .3])
        if session == "single":
            metrics["acg"]["wide_normalized"] = np.array([.5, .8, .2])
        savemat(tmp_path / f"{session}.cell_metrics.cellinfo.mat", {"cell_metrics": metrics})
    # No Juxta session file is needed: the overview excludes those records.
    return tmp_path


def test_raw_loader_preserves_vectors_time_axes_and_filtered_record_order(raw_collection):
    dataset = cellexplorer.load_raw_cellexplorer(raw_collection)

    assert isinstance(dataset, dict)
    assert dataset["labels"].tolist() == ["PV", "SST", "VIP", "PVVGAT"]
    assert dataset["session"].tolist() == ["multi", "multi", "single", "duplicate"]
    assert dataset["UID"].tolist() == [4, 11, 9, 1]
    assert dataset["UID_session"].tolist() == [0, 1, 0, 0]
    assert dataset["regions"].tolist() == ["CA1"] * 4
    for key in ("originalWF", "filteredWF", "time_ms"):
        assert dataset[key].shape == (4,)
        assert dataset[key].dtype == object
    assert [len(waveform) for waveform in dataset["originalWF"]] == [3, 4, 5, 3]
    np.testing.assert_array_equal(dataset["originalWF"][0], [10., -100., 20.])
    np.testing.assert_array_equal(dataset["originalWF"][2], [40., -80., 20., 10., 0.])
    np.testing.assert_array_equal(dataset["filteredWF"][1], [15., -30., 7.5, 2.5])
    np.testing.assert_array_equal(dataset["time_ms"][2], [-.2, -.1, 0., .1, .2])
    np.testing.assert_allclose(dataset["fs_hz"], [20_000, 20_000, 10_000, 20_000])
    np.testing.assert_array_equal(dataset["troughToPeak"], [.25, 1.25, .25, .25])
    np.testing.assert_array_equal(dataset["polarity"], [-.5, .5, -.5, -.5])
    np.testing.assert_array_equal(dataset["peakVoltage"], [120., 121., 120., 120.])


def test_raw_registry_returns_groups_without_replacing_cell_explorer_annotations(
    raw_collection, monkeypatch
):
    path = raw_collection / "groundTruth_cell_list.mat"
    overview = loadmat(path, simplify_cells=True)["gt"]
    overview["menu_groundTruth"][[0, 2]] = ["Pyramidal", "Unknown"]
    overview["menu_brainRegion"][[0, 2, 3]] = ["Unknown", "VISp", "PPT"]
    savemat(path, {"gt": overview})
    monkeypatch.setitem(
        cellexplorer.SETTINGS, "loader", lambda: cellexplorer.load_raw_cellexplorer(raw_collection)
    )

    dataset = load_dataset("CellExplorer", "raw")

    assert dataset["labels"].tolist() == ["Pyramidal", "SST", "Unknown", "PVVGAT"]
    assert dataset["label_group"].tolist() == ["E", "I", "Unknown", "I"]
    assert dataset["regions"].tolist() == ["Unknown", "CA1", "VISp", "PPT"]
    assert dataset["region_area"].tolist() == [
        "Unknown", "Hippocampus", "Visual cortex", "Pretectum"
    ]
    assert dataset["region_group"].tolist() == ["Unknown", "Hippocampus", "Neocortex", "Midbrain"]


def test_raw_loader_preserves_spike_times_histograms_and_available_timing_metrics(raw_collection):
    dataset = cellexplorer.load_raw_cellexplorer(raw_collection)

    np.testing.assert_array_equal(dataset["spike_times_s"][0], [.1, .4, .9])
    np.testing.assert_array_equal(dataset["spike_times_s"][3], [.2, .5])
    assert dataset["spike_times_s"][1].size == 0  # Provided, zero-event train.
    assert np.isnan(dataset["spike_times_s"][2])  # Unavailable, not zero events.
    assert dataset["has_spike_times"].tolist() == [True, True, False, True]
    np.testing.assert_array_equal(dataset["spikeCount"], [3, 0, 8, 2])
    np.testing.assert_array_equal(dataset["firingRate"], [5., 6., 5., 5.])
    np.testing.assert_array_equal(dataset["acg_tau_rise"], [6.25, 7.25, 6.25, 6.25])
    np.testing.assert_array_equal(dataset["firingRate_NREMstate"], [2.5, 0., np.nan, np.nan])
    np.testing.assert_array_equal(dataset["burstIndex_Doublets"], [np.nan, .3, np.nan, np.nan])
    assert dataset["acg"]["narrow"].shape == (4,)
    np.testing.assert_array_equal(dataset["acg"]["narrow"][0], [0., 2., 4.])
    np.testing.assert_array_equal(dataset["acg"]["narrow"][1], [1., 3., 5.])
    np.testing.assert_array_equal(dataset["acg"]["narrow"][2], [6., 7.])
    np.testing.assert_array_equal(dataset["isi"]["log10"][3], [17., 18.])
    np.testing.assert_array_equal(dataset["acg"]["wide_normalized"][2], [.5, .8, .2])
    assert all(np.isnan(value) for value in dataset["acg"]["wide_normalized"][[0, 1, 3]])
    metadata = dataset["histogram_metadata"]["multi"]
    np.testing.assert_array_equal(metadata["acg"]["log10"], [.001, .01])
    np.testing.assert_array_equal(metadata["isi"]["log10"], [.002, .02])


def test_raw_loader_rejects_an_overview_uid_that_does_not_match_the_session(raw_collection):
    path = raw_collection / "groundTruth_cell_list.mat"
    gt = loadmat(path, simplify_cells=True)["gt"]
    gt["menu_UID"][0] = 99
    savemat(path, {"gt": gt})

    with pytest.raises(ValueError, match="UID"):
        cellexplorer.load_raw_cellexplorer(raw_collection)


def test_raw_loader_rejects_waveform_and_time_length_mismatch(raw_collection):
    path = raw_collection / "single.cell_metrics.cellinfo.mat"
    metrics = loadmat(path, simplify_cells=True)["cell_metrics"]
    metrics["waveforms"]["time"] = np.array([0., .1])
    savemat(path, {"cell_metrics": metrics})

    with pytest.raises(ValueError, match="waveform|Waveform"):
        cellexplorer.load_raw_cellexplorer(raw_collection)
