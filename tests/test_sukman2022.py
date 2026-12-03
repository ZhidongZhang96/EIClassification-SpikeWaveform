"""Verify source labels, waveform layout, and light exclusion."""

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from neuron_ei.data import sukman2022


@pytest.fixture
def source(tmp_path):
    savemat(tmp_path / "tags.mat", {
        "filename": np.array(["session_with_underscore"] * 6, dtype=object),
        "shankclu": [[3, i, 1] for i in range(2, 8)],
        "region": [0, 1, 1, 0, 1, 1],
        "act": [0, 1, 0, 1, 0, 0],
        "exc": [1, 0, 0, 1, 0, 1],
        "inh": [0, 0, 1, 0, 0, 0],
    })
    post = tmp_path / "postprocess_data"
    means = post / "clusters_data_wf_trans/mean_spikes"
    means.mkdir(parents=True)
    waveform = np.zeros((8, 32))
    waveform[0, :2] = [-10, 0]  # Largest absolute amplitude, smaller range.
    waveform[2, :2] = [-8, 7]   # Main channel: largest peak-to-peak range.
    np.save(means / "session_with_underscore_3_2.npy", waveform)
    raw = tmp_path / "raw_data/session_with_underscore"
    raw.mkdir(parents=True)
    prefix = raw / "session_with_underscore"
    spikes = np.arange(6 * 32 * 8, dtype="<i2").reshape(6, 32, 8)
    spikes.tofile(str(prefix) + ".spk.3")
    np.savetxt(str(prefix) + ".clu.3", [4, 2, 2, 3, 2, 2, 2], fmt="%d")
    # Expanded light intervals [10, 30], [25, 45] ms overlap.
    np.savetxt(str(prefix) + ".res.3", [0, 200, 400, 600, 900, 1000], fmt="%d")
    savemat(str(prefix) + ".stm", {"pairs": [[20., 20.], [35., 35.]]})
    return tmp_path


@pytest.fixture
def timed_source(source):
    """Include ragged, empty and unavailable trains without a binary spike file."""
    tags = loadmat(source / "tags.mat", simplify_cells=True)
    tags["filename"][-1] = "missing_session"
    savemat(source / "tags.mat", {
        key: value for key, value in tags.items() if not key.startswith("__")
    })
    means = source / "postprocess_data/clusters_data_wf_trans/mean_spikes"
    for unit_id in ("session_with_underscore_3_3", "session_with_underscore_3_4",
                    "missing_session_3_7"):
        np.save(means / f"{unit_id}.npy", np.zeros((8, 32)))
    (source / "raw_data/session_with_underscore/session_with_underscore.spk.3").unlink()
    return source


def test_overview_keeps_all_tag_statuses_and_reports_available_stages(source):
    overview = sukman2022.read_sukman2022_overview(source)
    assert overview["label_code"].tolist() == [1, 0, 0, -3, -1, 1]
    assert overview["labels"].tolist() == ["PYR", "PV", "PV", "Conflicting", "Untagged", "PYR"]
    assert overview["has_mean_waveform"].tolist() == [True, False, False, False, False, False]
    assert overview["session"].tolist() == ["session_with_underscore"] * 6


def test_mean_loader_converts_amplitude_and_selects_peak_to_peak_channel(source):
    data = sukman2022.load_raw_sukman2022(source)
    assert data["unit_id"].tolist() == ["session_with_underscore_3_2"]
    assert data["labels"].tolist() == ["PYR"]
    assert data["regions"].tolist() == ["Neocortex"]
    assert data["multichannelWF"].shape == (1, 8, 32)
    assert data["originalWF"].shape == (1, 32)
    assert data["main_channel"].tolist() == [2]
    np.testing.assert_array_equal(data["originalWF"][0, :3], [-0.9765625, 0.8544921875, 0])
    np.testing.assert_array_equal(data["multichannelWF"][0, 0, :2], [-1.220703125, 0])
    np.testing.assert_allclose(data["time_ms"][[0, 1, -1]], [0, .05, 1.55])
    assert data["fs_hz"] == 20_000
    assert data["amplitude_unit"] == "µV"


def test_mean_loader_aligns_available_empty_and_missing_spike_trains(timed_source):
    data = sukman2022.load_raw_sukman2022(timed_source)

    assert data["unit_id"].tolist() == [
        "session_with_underscore_3_2", "session_with_underscore_3_3",
        "session_with_underscore_3_4", "missing_session_3_7",
    ]
    assert data["spike_times_s"].shape == (4,)
    assert data["spike_times_s"].dtype == object
    assert data["has_spike_times"].tolist() == [True, True, True, False]
    np.testing.assert_allclose(data["spike_times_s"][0], [0, .01, .03, .045, .05])
    np.testing.assert_allclose(data["spike_times_s"][1], [.02])
    assert data["spike_times_s"][2].size == 0
    assert np.isnan(data["spike_times_s"][3])
    assert data["light_removed"] is False


def test_mean_loader_optionally_excludes_light_without_losing_availability(timed_source):
    data = sukman2022.load_raw_sukman2022(timed_source, remove_light=True)

    np.testing.assert_allclose(data["spike_times_s"][0], [0, .05])
    assert data["spike_times_s"][1].size == 0
    assert data["has_spike_times"].tolist() == [True, True, True, False]
    assert np.isnan(data["spike_times_s"][3])
    assert data["light_removed"] is True


def test_spikes_decode_time_major_binary_and_exclude_light_boundaries(source):
    unit_id = "session_with_underscore_3_2"
    raw = sukman2022.load_sukman2022_spikes(unit_id, source)
    assert raw["waveforms"].shape == (5, 8, 32)
    assert raw["amplitude_unit"] == "µV"
    np.testing.assert_array_equal(
        raw["waveforms"][0, :2, :3],
        [[0, 0.9765625, 1.953125], [0.1220703125, 1.0986328125, 2.0751953125]],
    )
    np.testing.assert_array_equal(raw["spike_times_ms"], [0, 10, 30, 45, 50])
    cleaned = sukman2022.load_sukman2022_spikes(unit_id, source, remove_light=True)
    np.testing.assert_array_equal(cleaned["spike_times_ms"], [0, 50])
    np.testing.assert_array_equal(cleaned["waveforms"], raw["waveforms"][[0, 4]])


def test_missing_raw_recording_does_not_substitute_a_saved_mean(source):
    with pytest.raises(FileNotFoundError):
        sukman2022.load_sukman2022_spikes("unprovided_session_3_2", source)


def test_inconsistent_spike_file_lengths_are_rejected(source):
    path = source / "raw_data/session_with_underscore/session_with_underscore.res.3"
    np.savetxt(path, [0], fmt="%d")
    with pytest.raises(ValueError, match="align"):
        sukman2022.load_sukman2022_spikes("session_with_underscore_3_2", source)
