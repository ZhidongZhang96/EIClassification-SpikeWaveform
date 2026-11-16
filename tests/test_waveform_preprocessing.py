"""Check trough-relative baseline selection and preprocessing order."""

import numpy as np
import pytest

from neuron_ei.preprocessing.waveform import center_spikes, prepare_WF


@pytest.mark.parametrize("windows", [{}, {"baseline_windows_ms": None}],
                         ids=["omitted", "explicit_none"])
@pytest.mark.parametrize("func, baselines", [("mean", [2., 10.]), ("median", [1., 9.])])
def test_full_window_centering_uses_each_rows_statistic(windows, func, baselines):
    waveforms = np.array([[1., 1., 10., -4., 2.], [9., 9., 18., 4., 10.]])
    original = waveforms.copy()

    actual = center_spikes(waveforms, 1_000, func=func, **windows)

    np.testing.assert_allclose(actual, original - np.array(baselines)[:, None])
    np.testing.assert_array_equal(waveforms, original)


@pytest.mark.parametrize("windows", [{}, {"baseline_windows_ms": None}],
                         ids=["omitted", "explicit_none"])
@pytest.mark.parametrize(
    "func, expected",
    [("mean", [-.125, -.125, 1., -.75, 0.]),
     ("median", [0., 0., 1., -5 / 9, 1 / 9])],
)
def test_preparation_supports_full_window_centering(windows, func, expected):
    actual = prepare_WF(np.array([[1., 1., 10., -4., 2.]]), 1_000,
                        func=func, **windows)

    np.testing.assert_allclose(actual, [expected])


def test_preparation_interpolates_with_the_default_full_window_baseline():
    actual, fs_hz = prepare_WF(
        np.array([[1., 1., 10., -4., 2.]]), 1_000,
        func="mean", upsampling_factor=2,
    )

    assert fs_hz == 2_000
    np.testing.assert_allclose(actual[:, ::2], [[-.125, -.125, 1., -.75, 0.]])


def test_centering_uses_each_rows_trough_without_modifying_input():
    waveforms = np.array([[3., 3., -2., -5., -1., 2., 2.],
                          [10., 10., 10., 10., 4., -5., 9.]])
    original = waveforms.copy()

    actual = center_spikes(
        waveforms, 1_000, baseline_windows_ms=((-2., -1.),)
    )

    np.testing.assert_allclose(actual, original - np.array([[3.], [10.]]))
    np.testing.assert_array_equal(waveforms, original)


@pytest.mark.parametrize("func, baseline", [("mean", 25 / 3), ("median", 3.)])
def test_centering_pools_samples_from_multiple_windows(func, baseline):
    waveforms = np.array([[0., 2., 3., 8., -10., 10., 4., 20., 0.]])

    actual = center_spikes(
        waveforms, 1_000, baseline_windows_ms=((-3., -1.), (3., 4.)), func=func
    )

    # The selected values are 2, 3, and 20, regardless of window lengths.
    np.testing.assert_allclose(actual, waveforms - baseline)


def test_overlapping_windows_count_each_sample_once():
    waveforms = np.array([[0., 1., 3., 9., -10., 6., 6., 6.]])

    actual = center_spikes(
        waveforms, 1_000, baseline_windows_ms=((-3., -1.), (-2., 0.)), func="mean"
    )

    np.testing.assert_allclose(actual, waveforms - 13 / 3)


@pytest.mark.parametrize("fs_hz", [20_000, 100_000])
def test_baseline_window_uses_milliseconds_at_native_sampling_rate(fs_hz):
    half_length = fs_hz // 2_000
    time_ms = np.arange(-half_length, half_length + 1) * 1000 / fs_hz
    waveforms = (7 - np.maximum(1 - np.abs(time_ms) / .1, 0))[None, :]

    actual = center_spikes(
        waveforms, fs_hz, baseline_windows_ms=((-0.30, -0.20),)
    )

    np.testing.assert_allclose(actual, waveforms - 7)


def test_baseline_window_includes_left_endpoint_and_excludes_right_endpoint():
    waveforms = np.array([[0., 1., 2., 9., -10., 0., 0.]])

    actual = center_spikes(
        waveforms, 10_000, baseline_windows_ms=((-0.3, -0.1),), func="mean"
    )

    np.testing.assert_allclose(actual, waveforms - 1.5)


def test_window_can_end_one_sample_after_the_final_sample():
    waveforms = np.array([[0., -5., 0., 2., 4.]])

    actual = center_spikes(
        waveforms, 1_000, baseline_windows_ms=((2., 4.),), func="mean"
    )

    np.testing.assert_allclose(actual, waveforms - 3)


@pytest.mark.parametrize("end_ms", [.3, 3 * (1000 / 10_000)])
def test_arithmetic_roundoff_does_not_include_the_exclusive_endpoint(end_ms):
    waveforms = np.array([[0., -10., 1., 3., 9.]])

    actual = center_spikes(
        waveforms, 10_000, baseline_windows_ms=((.1, end_ms),), func="mean"
    )

    np.testing.assert_allclose(actual, waveforms - 2)


@pytest.mark.parametrize("start_ms", [-.3, -3 * (1000 / 10_000)])
def test_arithmetic_roundoff_at_coverage_start_is_accepted(start_ms):
    waveforms = np.array([[1., 3., 9., -10., 0.]])

    actual = center_spikes(
        waveforms, 10_000, baseline_windows_ms=((start_ms, -.1),), func="mean"
    )

    np.testing.assert_allclose(actual, waveforms - 2)


def test_a_window_extending_past_a_sample_boundary_includes_that_sample():
    waveforms = np.array([[0., -10., 1., 3., 9.]])

    actual = center_spikes(
        waveforms, 10_000, baseline_windows_ms=((.1, .300001),), func="mean"
    )

    np.testing.assert_allclose(actual, waveforms - 13 / 3)


def test_a_window_truly_outside_coverage_is_not_clipped():
    with pytest.raises(ValueError, match="coverage"):
        center_spikes(np.array([[1., 3., 9., -10., 0.]]), 10_000,
                      baseline_windows_ms=((-.300001, -.1),))


@pytest.mark.parametrize("window, row", [((-3., -2.), 0), ((2., 3.), 1)])
def test_out_of_range_windows_report_affected_rows(window, row):
    waveforms = np.array([[2., 2., -5., 0., 0., 0.],
                          [2., 2., 2., 2., -5., 0.]])

    with pytest.raises(ValueError, match=rf"coverage.*rows \[{row}\]"):
        center_spikes(waveforms, 1_000, baseline_windows_ms=(window,))


def test_empty_window_is_rejected_even_when_another_window_has_samples():
    waveforms = np.array([[0., 0., 0., -5., 0., 0.]])

    with pytest.raises(ValueError, match=r"no samples.*rows \[0\]"):
        center_spikes(
            waveforms, 1_000, baseline_windows_ms=((-2., -1.), (-.75, -.5))
        )


@pytest.mark.parametrize(
    "windows",
    [(), (-2., -1.), ((-2., -1., 0.),), ((-1., -2.),),
     ((-1., -1.),), ((np.nan, -1.),), ((-2., np.inf),)],
)
def test_invalid_baseline_windows_are_rejected(windows):
    with pytest.raises(ValueError, match="baseline_windows_ms"):
        center_spikes(np.array([[0., 0., -5., 0.]]), 1_000,
                      baseline_windows_ms=windows)


@pytest.mark.parametrize("fs_hz", [0, -1, np.nan, np.inf])
def test_sampling_rate_must_be_finite_and_positive(fs_hz):
    with pytest.raises(ValueError, match="fs_hz"):
        center_spikes(np.array([[0., 0., -5., 0.]]), fs_hz,
                      baseline_windows_ms=((-2., -1.),))


@pytest.mark.parametrize(
    "waveforms", [np.array([0., -1.]), np.empty((0, 3)), np.empty((1, 0)),
                  np.array([[0., np.nan, -1.]]), np.array([[0., np.inf, -1.]])],
)
def test_waveforms_must_be_nonempty_finite_two_dimensional_arrays(waveforms):
    with pytest.raises(ValueError, match="waveforms"):
        center_spikes(waveforms, 1_000, baseline_windows_ms=((-2., -1.),))


def test_only_mean_and_median_are_supported():
    with pytest.raises(ValueError, match="func"):
        center_spikes(np.array([[0., 0., -5., 0.]]), 1_000,
                      baseline_windows_ms=((-2., -1.),), func="std")


def test_prepare_waveforms_forwards_baseline_windows_and_reducer():
    waveforms = np.array([[3., 3., 9., -5., 0., 1., 2.]])

    actual = prepare_WF(
        waveforms, 1_000, func="mean", baseline_windows_ms=((-3., 0.),)
    )

    np.testing.assert_allclose(actual, [[-.2, -.2, .4, -1., -.5, -.4, -.3]])


def test_preparation_centers_and_normalizes_before_interpolation():
    waveforms = np.array([[3., 3., 9., -5., 0., 1., 2.]])

    actual, fs_hz = prepare_WF(
        waveforms, 1_000, func="mean", upsampling_factor=2,
        baseline_windows_ms=((-3., 0.),),
    )

    assert fs_hz == 2_000
    assert actual.shape == (1, 13)
    np.testing.assert_allclose(actual[:, ::2], [[-.2, -.2, .4, -1., -.5, -.4, -.3]])
