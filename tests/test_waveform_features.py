"""Check waveform extraction, boundary handling, and feature validation."""

import numpy as np
import pandas as pd
import pytest

import neuron_ei.features.waveform as waveform_module
from neuron_ei.features.waveform import WaveformFeatures


@pytest.fixture
def waveform_features():
    features = WaveformFeatures.__new__(WaveformFeatures)
    features.waveforms = np.array(
        [[-.1, -.5, -1., -.5, 0., .5, 1., .6, .1, -.2, -.25, -.2, -.1, 0.]]
    )
    features.fs_hz = 10_000
    return features


@pytest.mark.parametrize(
    "waveform",
    [
        [-.8, -1., -.8, -.4, 0., .5, .2, 0.],
        [0., .2, .5, .2, 0., -.4, -.8, -1., -.8],
        [-.8, -1., -.8, -.6],
    ],
    ids=["missing_left", "missing_right", "missing_both"],
)
def test_width_is_nan_when_a_half_height_crossing_is_missing(
    waveform_features, waveform
):
    waveform_features.waveforms = np.array([waveform])

    assert np.isnan(waveform_features._widths_ms()[0])


@pytest.mark.parametrize("waveform", [[-.5, -1., -.5, 0.], [0., -.5, -1., -.5]])
def test_width_accepts_half_height_crossings_at_snippet_boundaries(
    waveform_features, waveform
):
    waveform_features.waveforms = np.array([waveform])

    np.testing.assert_allclose(waveform_features._widths_ms(), [.2])


def test_extraction_preserves_a_truncated_half_width_as_nan():
    waveform = np.array(
        [[-.8, -1., -.8, -.4, 0., .3, .5, .3, .1, -.15, -.2, -.1, -.05, 0.]]
    )

    results = WaveformFeatures(waveform, 10_000).results

    assert np.isnan(results.loc[0, "width_ms"])
    assert np.isfinite(results.drop(columns="width_ms").to_numpy()).all()


def test_extraction_preserves_an_unavailable_repolarization_time_as_nan():
    waveform = np.array(
        [[-.1, -.5, -1., -.5, 0., .5, 1., .9, .8, .7, .6, .5, .4, .3]]
    )

    results = WaveformFeatures(waveform, 10_000).results

    assert np.isnan(results.loc[0, "rep_time_ms"])
    assert np.isfinite(results.drop(columns="rep_time_ms").to_numpy()).all()


@pytest.mark.parametrize(
    "method, arguments, expected",
    [
        ("find_critical_point", {"target": "max", "start": np.full(4, 4)}, 6.),
        ("find_value_point", {"target_values": np.zeros(4), "start": np.full(4, 2)}, 4.),
        ("cal_slope_gradient", {"t_target_ms": np.full(4, .7)}, -5.88585592),
    ],
)
def test_batch_calculations_build_one_spline_per_neuron(
    waveform_features, monkeypatch, method, arguments, expected
):
    waveform_features.waveforms = np.repeat(waveform_features.waveforms, 4, axis=0)
    real_spline = waveform_module.CubicSpline
    spline_count = 0

    def count_spline_constructions(*args, **kwargs):
        nonlocal spline_count
        spline_count += 1
        return real_spline(*args, **kwargs)

    monkeypatch.setattr(waveform_module, "CubicSpline", count_spline_constructions)

    actual = getattr(waveform_features, method)(**arguments)

    np.testing.assert_allclose(actual, np.full(4, expected))
    assert spline_count == waveform_features.n_neurons


def test_extraction_reuses_splines_for_the_instance(waveform_features, monkeypatch):
    waveforms = np.repeat(waveform_features.waveforms, 4, axis=0)
    real_spline = waveform_module.CubicSpline
    spline_count = 0

    def count_spline_constructions(*args, **kwargs):
        nonlocal spline_count
        spline_count += 1
        return real_spline(*args, **kwargs)

    monkeypatch.setattr(waveform_module, "CubicSpline", count_spline_constructions)

    extracted = WaveformFeatures(waveforms, waveform_features.fs_hz)
    repeated_results = extracted.extract_features()

    pd.testing.assert_frame_equal(repeated_results, extracted.results)
    assert spline_count == len(waveforms)


def test_extraction_preserves_complete_waveform_features(waveform_features):
    results = WaveformFeatures(
        waveform_features.waveforms, waveform_features.fs_hz
    ).results

    np.testing.assert_allclose(
        results.iloc[0].to_numpy(), [.4, .2, .4, 1., 2., -5.88585592]
    )


@pytest.fixture
def features():
    features = WaveformFeatures.__new__(WaveformFeatures)
    features.results = pd.DataFrame(
        {
            "duration_ms": [0.4, 0.6, 0.5],
            "width_ms": [0.2, 0.3, 0.25],
            "rep_time_ms": [0.5, 0.7, 0.6],
            "peak_trough_ratio": [2.0, 3.0, 2.5],
            "amplitude": [1.5, 1.3, 1.4],
            "end_slope": [-0.2, 0.0, 0.3],
        },
        index=["unit_a", "unit_b", "unit_c"],
    )
    return features


def test_validation_accepts_valid_features_and_either_slope_sign(features):
    original = features.results.copy(deep=True)

    assert features.validate_features() is None

    pd.testing.assert_frame_equal(features.results, original)


@pytest.mark.parametrize(
    "column",
    ["duration_ms", "width_ms", "rep_time_ms", "peak_trough_ratio", "amplitude"],
)
@pytest.mark.parametrize("value", [0.0, -0.1])
def test_validation_rejects_nonpositive_features(features, column, value):
    features.results.loc["unit_b", column] = value

    with pytest.raises(ValueError) as error:
        features.validate_features()

    assert column in str(error.value)
    assert "unit_b" in str(error.value)
    assert "unit_a" not in str(error.value)


@pytest.mark.parametrize(
    "column",
    ["duration_ms", "width_ms", "rep_time_ms", "peak_trough_ratio", "amplitude", "end_slope"],
)
def test_validation_accepts_nan_without_changing_results(features, column):
    features.results.loc["unit_b", column] = np.nan
    original = features.results.copy(deep=True)

    assert features.validate_features() is None

    pd.testing.assert_frame_equal(features.results, original)


def test_validation_accepts_a_row_with_all_features_missing(features):
    features.results.loc["unit_b", :] = np.nan
    original = features.results.copy(deep=True)

    assert features.validate_features() is None

    pd.testing.assert_frame_equal(features.results, original)


@pytest.mark.parametrize(
    "column",
    ["duration_ms", "width_ms", "rep_time_ms", "peak_trough_ratio", "amplitude", "end_slope"],
)
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_validation_rejects_infinite_features(features, column, value):
    features.results.loc["unit_b", column] = value

    with pytest.raises(ValueError) as error:
        features.validate_features()

    assert column in str(error.value)
    assert "unit_b" in str(error.value)


def test_validation_reports_all_invalid_features_without_changing_results(features):
    features.results.loc["unit_a", "width_ms"] = -0.1
    features.results.loc["unit_b", "rep_time_ms"] = np.nan
    features.results.loc["unit_c", "end_slope"] = np.inf
    original = features.results.copy(deep=True)

    with pytest.raises(ValueError) as error:
        features.validate_features()

    message = str(error.value)
    for detail in ("width_ms", "unit_a", "end_slope", "unit_c"):
        assert detail in message
    assert "rep_time_ms" not in message
    assert "unit_b" not in message
    pd.testing.assert_frame_equal(features.results, original)
