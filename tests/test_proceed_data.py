"""Check the portable waveform artifacts used by the analysis notebooks."""

import numpy as np
import pytest
from scipy.io import savemat

from neuron_ei.data import acorn, load_data
from neuron_ei.preprocessing.waveform import prepare_WF


def test_acorn_preserves_unknown_ground_truth_code_without_assigning_e(tmp_path):
    path = tmp_path / "acorn-dataset.mat"
    waveforms = np.zeros((3, 4))
    savemat(path, {
        "groundtruth": [[1], [2], [3]],
        "signaltonoise": [[1], [1], [1]],
        "originalWF": waveforms,
        "cleanWF": waveforms,
        "normalizedWF": waveforms,
        "spikewidths": [[1], [1], [1]],
    })

    dataset = acorn.load_raw_acorn(path)

    assert dataset["labels"].tolist() == ["INT", "PTN", "3"]
    assert dataset["label_group"].tolist() == ["I", "E", "Unknown"]


@pytest.fixture
def cohort_sources(monkeypatch, tmp_path):
    waveforms = np.zeros((4, 32))
    waveforms[np.arange(4), [7, 8, 9, 10]] = -5
    waveforms[np.arange(4), [11, 12, 13, 14]] = 2
    sukman = {
        "originalWF": waveforms,
        "fs_hz": 20_000,
        "labels": ["PYR", "PV", "PV", "PYR"],
        "unit_id": ["s1_1", "s2_1", "s1_2", "s2_2"],
        "regions": ["Neocortex", "CA1", "Neocortex", "CA1"],
        "session": ["s1", "s2", "s1", "s2"],
        "label_group": ["E", "I", "I", "E"],
        "region_area": ["Neocortex (unspecified)", "Hippocampus"] * 2,
        "region_group": ["Neocortex", "Hippocampus"] * 2,
    }
    acorn = {
        "normalizedWF": np.pad(waveforms[:2], ((0, 0), (0, 169))),
        "fs_hz": 100_000,
        "labels": [["INT"], ["PTN"]],
        "regions": ["M1/SMA", "M1/SMA"],
        "label_group": ["I", "E"],
        "region_area": ["Motor cortex", "Motor cortex"],
        "region_group": ["Neocortex", "Neocortex"],
    }
    monkeypatch.setattr(load_data, "PROCEED_DATA_ROOT", tmp_path)
    monkeypatch.setitem(load_data.SETTINGS["Sukman2022"], "loader", lambda: sukman)
    monkeypatch.setitem(load_data.SETTINGS["ACORN"], "loader", lambda: acorn)
    return sukman, acorn


@pytest.mark.parametrize(
    ("dataset_id", "source_index", "rows", "ids", "labels", "prepared_rate"),
    [
        ("R1-NC", 0, [0, 2], ["s1_1", "s1_2"], ["PYR", "PV"], 1_000_000),
        ("R1-HC", 0, [1, 3], ["s2_1", "s2_2"], ["PV", "PYR"], 1_000_000),
        ("M1-NC", 1, [0, 1], ["ACORN:0", "ACORN:1"], ["INT", "PTN"], 1_000_000),
    ],
)
def test_saved_cohort_matches_preparation_and_loads_without_raw_settings(
    monkeypatch, tmp_path, cohort_sources, dataset_id, source_index, rows, ids,
    labels, prepared_rate,
):
    raw = cohort_sources[source_index]
    source = ("Sukman2022", "ACORN")[source_index]
    settings = load_data.SETTINGS[source]
    waveform_key = settings["waveform_key"]
    expected = prepare_WF(
        raw[waveform_key], raw["fs_hz"], **settings["preparation"]
    )

    path = load_data.build_proceed_dataset(dataset_id)
    assert path == tmp_path / dataset_id / "dataset.npz"
    with np.load(path, allow_pickle=False) as artifact:
        for key in ("label_group", "region_area", "region_group"):
            assert artifact[key].tolist() == [raw[key][row] for row in rows]
    monkeypatch.setattr(load_data, "SETTINGS", {})
    dataset = load_data.load_proceed_dataset(dataset_id)

    np.testing.assert_array_equal(dataset["waveforms"], expected[rows])
    assert dataset["fs_hz"] == prepared_rate
    assert dataset["labels"].tolist() == labels
    assert dataset["positive_label"] == ("PYR", "PTN")[source_index]
    assert dataset["unit_id"].tolist() == ids
    assert dataset["regions"].tolist() == [raw["regions"][row] for row in rows]
    for key in ("label_group", "region_area", "region_group"):
        assert dataset[key].tolist() == [raw[key][row] for row in rows]
    assert dataset["num_E"] == dataset["num_I"] == 1
    if source_index == 0:
        assert dataset["session"].tolist() == [raw["session"][row] for row in rows]
    else:
        assert "session" not in dataset
    assert dataset["dataset_id"] == dataset_id
    assert dataset["source"] == source
    assert dataset["native_fs_hz"] == raw["fs_hz"]
    assert dataset["waveform_key"] == waveform_key
    assert dataset["preparation"]["target_fs_hz"] == prepared_rate
    assert dataset["has_spike_times"].tolist() == [False] * len(ids)
    assert all(np.isnan(times) for times in dataset["spike_times_s"])


def test_spike_times_follow_selected_units_and_round_trip_without_pickle(cohort_sources):
    raw, _ = cohort_sources
    raw["regions"][0] = "CA1"
    raw["region_area"][0] = raw["region_group"][0] = "Hippocampus"
    raw["has_spike_times"] = [True, False, True, True]
    raw["spike_times_s"] = [np.array([.125, .375]), np.nan, np.array([3.5]), np.array([])]

    path = load_data.build_proceed_dataset("R1-HC")
    with np.load(path, allow_pickle=False) as artifact:
        for key in artifact.files:
            assert not artifact[key].dtype.hasobject

    dataset = load_data.load_proceed_dataset("R1-HC")
    assert dataset["unit_id"].tolist() == ["s1_1", "s2_1", "s2_2"]
    assert dataset["label_group"].tolist() == ["E", "I", "E"]
    assert (dataset["num_E"], dataset["num_I"]) == (2, 1)
    assert dataset["has_spike_times"].tolist() == [True, False, True]
    assert dataset["spike_times_s"].shape == (3,)
    np.testing.assert_array_equal(dataset["spike_times_s"][0], [.125, .375])
    assert np.isnan(dataset["spike_times_s"][1])
    assert dataset["spike_times_s"][2].size == 0


@pytest.mark.parametrize(
    ("region_key", "included_regions"),
    [
        ("region_area", ("Visual cortex", "Hippocampus")),
        ("region_group", ("Neocortex", "Hippocampus")),
    ],
)
def test_cohort_matches_any_mapped_region_in_source_order(
    monkeypatch, cohort_sources, region_key, included_regions
):
    raw, _ = cohort_sources
    raw["regions"] = ["CA3", "SCig", "VISp", "CA1"]
    raw["region_area"] = ["Hippocampus", "Superior colliculus", "Visual cortex", "Hippocampus"]
    raw["region_group"] = ["Hippocampus", "Midbrain", "Neocortex", "Hippocampus"]
    monkeypatch.setitem(
        load_data.DATASETS, "R1-NC", ("Sukman2022", (region_key, included_regions))
    )

    load_data.build_proceed_dataset("R1-NC")
    dataset = load_data.load_proceed_dataset("R1-NC")

    assert dataset["unit_id"].tolist() == ["s1_1", "s1_2", "s2_2"]
    assert dataset["regions"].tolist() == ["CA3", "VISp", "CA1"]
    assert dataset["label_group"].tolist() == ["E", "I", "E"]


def test_prepared_artifact_without_spike_fields_reports_unavailable(cohort_sources, tmp_path):
    path = tmp_path / "M1-NC" / "dataset.npz"
    path.parent.mkdir()
    np.savez_compressed(path, metadata='{"dataset_id": "M1-NC"}', labels=["PTN", "INT"])

    dataset = load_data.load_proceed_dataset("M1-NC")

    assert dataset["has_spike_times"].tolist() == [False, False]
    assert all(np.isnan(times) for times in dataset["spike_times_s"])
    assert dataset["label_group"].tolist() == ["E", "I"]
    assert dataset["region_area"].tolist() == ["Unknown", "Unknown"]
    assert dataset["region_group"].tolist() == ["Unknown", "Unknown"]
    assert (dataset["num_neurons"], dataset["num_E"], dataset["num_I"]) == (2, 1, 1)


def test_build_rejects_unclassified_units_in_selected_cohort(cohort_sources, tmp_path):
    raw, _ = cohort_sources
    raw["labels"][1] = "Untagged"
    raw["label_group"][1] = "Unknown"

    load_data.build_proceed_dataset("R1-NC")
    with pytest.raises(ValueError, match="R1-HC.*Untagged"):
        load_data.build_proceed_dataset("R1-HC")
    assert not (tmp_path / "R1-HC" / "dataset.npz").exists()


def test_missing_artifact_names_path_and_build_command(cohort_sources, tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_data.load_proceed_dataset("R1-NC")

    assert str(tmp_path / "R1-NC" / "dataset.npz") in str(error.value)
    assert 'build_proceed_dataset("R1-NC")' in str(error.value)


def test_rebuild_keeps_previous_artifact_until_write_succeeds(monkeypatch, cohort_sources):
    load_data.build_proceed_dataset("R1-NC")
    artifact_id = load_data.load_proceed_dataset("R1-NC")["artifact_id"]
    raw, _ = cohort_sources
    raw["originalWF"][0, 6] = -2

    with pytest.raises(FileExistsError):
        load_data.build_proceed_dataset("R1-NC")

    def fail_write(path, **arrays):
        path.write_bytes(b"partial write")
        raise OSError("simulated write failure")

    with monkeypatch.context() as patch:
        patch.setattr(load_data.np, "savez_compressed", fail_write)
        with pytest.raises(OSError, match="simulated write failure"):
            load_data.build_proceed_dataset("R1-NC", overwrite=True)

    assert load_data.load_proceed_dataset("R1-NC")["artifact_id"] == artifact_id
    load_data.build_proceed_dataset("R1-NC", overwrite=True)
    assert load_data.load_proceed_dataset("R1-NC")["artifact_id"] != artifact_id
