"""Preprocessing orignial waveform before feature extraction

For example, centering, normalization, and interpolation.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


def prepare_WF(
    waveforms: np.ndarray,
    fs_hz: float,
    func: str = 'median',
    upsampling_factor: int | None = None,
    *,
    baseline_windows_ms: tuple[tuple[float, float], ...] | None = None,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Center and normalize waveforms, then optionally interpolate them.

    Baseline samples are selected on the native sampling grid before any
    normalization or interpolation.

    Args:
        waveforms: Finite 2D waveforms, shape (n_neurons, n_timepoints), in
            arbitrary amplitude units.
        fs_hz: Native sampling frequency in Hz, finite and strictly positive.
        func: Baseline statistic, either 'mean' or 'median'.
        upsampling_factor: Optional interpolation factor.
        baseline_windows_ms: Optional trough-relative baseline windows,
            following the interval and coverage rules of ``center_spikes``.
            None (default) uses the complete waveform for each baseline.

    Returns:
        np.ndarray | tuple[np.ndarray, int]: Normalized waveforms when no
            interpolation is requested; otherwise the interpolated waveforms
            and their sampling frequency in Hz.

    Raises:
        ValueError: Baseline inputs fail validation in ``center_spikes``.
    """
    waveforms = center_spikes(
        waveforms, fs_hz, baseline_windows_ms=baseline_windows_ms, func=func
    )
    waveforms = normalized_spikes(waveforms)
    if upsampling_factor:
        waveforms, fs_hz = upsampling_spikes(waveforms, fs_hz, upsampling_factor)
        return waveforms, fs_hz
    else: 
        return waveforms


def center_spikes(
    waveforms: np.ndarray,
    fs_hz: float,
    *,
    baseline_windows_ms: tuple[tuple[float, float], ...] | None = None,
    func: str = 'median',
) -> np.ndarray:
    """Subtract a baseline measured over each waveform or selected windows.

    With explicit windows, the trough is the minimum sample of each input
    waveform. Samples in the union of the windows are pooled before computing
    one baseline per neuron; overlapping windows do not give samples extra
    weight. Without windows, all samples in each waveform are used.

    Args:
        waveforms: Nonempty, finite 2D array, shape (n_neurons, n_timepoints),
            containing negative-going waveforms in arbitrary amplitude units.
            The input is not modified.
        fs_hz: Sampling frequency in Hz, finite and strictly positive.
        baseline_windows_ms: None (default) uses the complete waveform.
            Otherwise, one or more (start_ms, end_ms) pairs relative to each
            row's trough, with start_ms < end_ms. Intervals include the
            left endpoint and exclude the right. Each interval must contain
            samples and fit within every row's sampled span, interpreted as
            [first_sample_time, one_sample_after_last_sample_time).
            Endpoints within four floating-point spacings of a native sample
            boundary are treated as that boundary to absorb arithmetic roundoff.
        func: Baseline statistic, either 'mean' or 'median'.

    Returns:
        np.ndarray: Centered waveforms with the input shape and amplitude
            units. Each row differs from its input only by a constant offset.

    Raises:
        ValueError: Waveforms, frequency, statistic, or windows are invalid;
            a window exceeds a row's coverage or contains no samples. Window
            errors identify the affected row indices.
    """
    # Validate inputs and baseline intervals.
    waveforms = np.asarray(waveforms, dtype=float)
    if waveforms.ndim != 2 or waveforms.size == 0 or not np.isfinite(waveforms).all():
        raise ValueError("waveforms must be a nonempty, finite 2D array.")
    if not np.isfinite(fs_hz) or fs_hz <= 0:
        raise ValueError("fs_hz must be finite and strictly positive.")
    if func not in ('mean', 'median'):
        raise ValueError("func must be 'mean' or 'median'.")

    baseline_func = np.mean if func == 'mean' else np.median
    # Use the complete spike window when no baseline windows are requested.
    if baseline_windows_ms is None:
        baseline = baseline_func(waveforms, axis=-1, keepdims=True)
        return waveforms - baseline

    windows = np.asarray(baseline_windows_ms, dtype=float)
    if windows.ndim != 2 or windows.shape[0] == 0 or windows.shape[1] != 2:
        raise ValueError("baseline_windows_ms must contain one or more (start, end) pairs.")
    if not np.isfinite(windows).all() or np.any(windows[:, 0] >= windows[:, 1]):
        raise ValueError("baseline_windows_ms must have finite start < end values.")

    # Express samples and windows as offsets from each waveform's trough.
    trough_indices = waveforms.argmin(axis=1)
    n_timepoints = waveforms.shape[1]
    relative_samples = np.arange(n_timepoints) - trough_indices[:, None]
    stop_samples = n_timepoints - trough_indices
    window_samples = windows * fs_hz / 1000

    # Snap tiny rounding errors at native sample boundaries.
    nearest_samples = np.rint(window_samples)
    roundoff = 4 * np.spacing(np.maximum(1., np.abs(window_samples)))
    window_samples = np.where(
        np.abs(window_samples - nearest_samples) <= roundoff,
        nearest_samples,
        window_samples,
    )
    # Check coverage and merge windows without counting samples twice.
    baseline_mask = np.zeros(waveforms.shape, dtype=bool)
    for (start_ms, end_ms), (start, end) in zip(windows, window_samples):
        outside = (start < relative_samples[:, 0]) | (end > stop_samples)
        if outside.any():
            raise ValueError(
                f"Baseline window ({start_ms}, {end_ms}) ms exceeds waveform "
                f"coverage at rows {np.flatnonzero(outside).tolist()}."
            )
        selected = (relative_samples >= start) & (relative_samples < end)
        empty = ~selected.any(axis=1)
        if empty.any():
            raise ValueError(
                f"Baseline window ({start_ms}, {end_ms}) ms contains no samples "
                f"at rows {np.flatnonzero(empty).tolist()}."
            )
        baseline_mask |= selected

    # Estimate and subtract one baseline per waveform.
    baseline = np.array([
        baseline_func(waveform[selected])
        for waveform, selected in zip(waveforms, baseline_mask)
    ])
    return waveforms - baseline[:, None]


def normalized_spikes(waveforms: np.ndarray) -> np.ndarray:
    """Normalize the waveforms by their amplitudes: V = V / max(|V|)

    Args:
        waveforms (np.ndarray): 
        2D array with shape (n_neurons, n_timepoints)
    """
    max_val = np.abs(waveforms).max(axis=1, keepdims=True)  # (n_neurons, 1)
    return waveforms / max_val
    


def upsampling_spikes(waveforms: np.ndarray, fs_hz: float, factor = 10) -> tuple[np.ndarray, int]:
    """Interpolate the waveforms by spline 

    **NOTE: Remember to fix the SINGLE sampling rate shared by all dataset for downstream analysis !!** 

    Args:
        waveforms (np.ndarray): 
            2D array with shape (n_neurons, n_timepoints)
        fs_hz (float): 
            The sampling frequency of the waveforms
        factor (int, optional): 
            Number of points should be interpolated within each pair of original data point. Defaults to 10.

    Returns:
        tuple[np.ndarray, int]: The new waveforms and new sampling frequency
    """
    n_time = waveforms.shape[1]
    t = np.arange(n_time) / fs_hz * 1000   # in ms
    waveforms_new = []
    for wf in waveforms:
        spline = CubicSpline(t, wf)
        t_new = np.linspace(
            t[0], t[-1],
            (n_time - 1) * factor + 1
        )
        waveforms_new.append(spline(t_new))
        del spline
    waveforms_new = np.asarray(waveforms_new)
    fs_hz_new =  fs_hz * (waveforms_new.shape[1] - 1) / (waveforms.shape[1] - 1)
    return waveforms_new, int(fs_hz_new)
