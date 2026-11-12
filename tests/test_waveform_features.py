"""Validate extracted feature values independently of waveform extraction."""

import numpy as np
import pandas as pd
import pytest

from neuron_ei.features.waveform import WaveformFeatures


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
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_validation_rejects_nonfinite_features(features, column, value):
    features.results.loc["unit_b", column] = value

    with pytest.raises(ValueError) as error:
        features.validate_features()

    assert column in str(error.value)
    assert "unit_b" in str(error.value)


def test_validation_reports_all_invalid_features_without_changing_results(features):
    features.results.loc["unit_a", "width_ms"] = -0.1
    features.results.loc["unit_c", "end_slope"] = np.nan
    original = features.results.copy(deep=True)

    with pytest.raises(ValueError) as error:
        features.validate_features()

    message = str(error.value)
    for detail in ("width_ms", "unit_a", "end_slope", "unit_c"):
        assert detail in message
    pd.testing.assert_frame_equal(features.results, original)
