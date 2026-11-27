"""Check the portable waveform artifacts used by the analysis notebooks."""

import numpy as np
import pytest

from neuron_ei.data import load_data
from neuron_ei.preprocessing.waveform import prepare_WF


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
    }
    acorn = {
        "normalizedWF": np.pad(waveforms[:2], ((0, 0), (0, 169))),
        "fs_hz": 100_000,
        "labels": [["INT"], ["PTN"]],
        "regions": ["M1/SMA", "M1/SMA"],
    }
    monkeypatch.setattr(load_data, "PROCEED_DATA_ROOT", tmp_path)
    monkeypatch.setitem(load_data.SETTINGS["Sukman2022"], "loader", lambda: sukman)
    monkeypatch.setitem(load_data.SETTINGS["ACORN"], "loader", lambda: acorn)
    return sukman, acorn


@pytest.mark.parametrize(
    ("dataset_id", "source_index", "rows", "ids", "labels", "prepared_rate"),
    [
        ("R1", 0, [0, 2], ["s1_1", "s1_2"], ["PYR", "PV"], 100_000),
        ("R2", 0, [1, 3], ["s2_1", "s2_2"], ["PV", "PYR"], 100_000),
        ("M1", 1, [0, 1], ["ACORN:0", "ACORN:1"], ["INT", "PTN"], 1_000_000),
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
    expected, _ = prepare_WF(
        raw[waveform_key], raw["fs_hz"], **settings["preparation"]
    )

    assert load_data.build_proceed_dataset(dataset_id) == tmp_path / dataset_id / "dataset.npz"
    monkeypatch.setattr(load_data, "SETTINGS", {})
    dataset = load_data.load_proceed_dataset(dataset_id)

    np.testing.assert_array_equal(dataset["waveforms"], expected[rows])
    assert dataset["fs_hz"] == prepared_rate
    assert dataset["labels"].tolist() == labels
    assert dataset["positive_label"] == ("PYR", "PTN")[source_index]
    assert dataset["unit_id"].tolist() == ids
    assert dataset["regions"].tolist() == [raw["regions"][row] for row in rows]
    if source_index == 0:
        assert dataset["session"].tolist() == [raw["session"][row] for row in rows]
    else:
        assert "session" not in dataset
    assert dataset["dataset_id"] == dataset_id
    assert dataset["source"] == source
    assert dataset["native_fs_hz"] == raw["fs_hz"]
    assert dataset["waveform_key"] == waveform_key
    assert dataset["preparation"]["upsampling_factor"] == settings["preparation"]["upsampling_factor"]


def test_missing_artifact_names_path_and_build_command(cohort_sources, tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_data.load_proceed_dataset("R1")

    assert str(tmp_path / "R1" / "dataset.npz") in str(error.value)
    assert 'build_proceed_dataset("R1")' in str(error.value)


def test_rebuild_keeps_previous_artifact_until_write_succeeds(monkeypatch, cohort_sources):
    load_data.build_proceed_dataset("R1")
    artifact_id = load_data.load_proceed_dataset("R1")["artifact_id"]
    raw, _ = cohort_sources
    raw["originalWF"][0, 6] = -2

    with pytest.raises(FileExistsError):
        load_data.build_proceed_dataset("R1")

    def fail_write(path, **arrays):
        path.write_bytes(b"partial write")
        raise OSError("simulated write failure")

    with monkeypatch.context() as patch:
        patch.setattr(load_data.np, "savez_compressed", fail_write)
        with pytest.raises(OSError, match="simulated write failure"):
            load_data.build_proceed_dataset("R1", overwrite=True)

    assert load_data.load_proceed_dataset("R1")["artifact_id"] == artifact_id
    load_data.build_proceed_dataset("R1", overwrite=True)
    assert load_data.load_proceed_dataset("R1")["artifact_id"] != artifact_id
