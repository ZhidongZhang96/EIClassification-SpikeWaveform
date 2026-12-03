""" Waveform features from preprocessed spikes."""
from functools import cached_property

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


class WaveformFeatures:
    """Extract all available waveform features from the preprocessed and original waveforms.

    It assumes the waveforms are clearly negative (with one post-peak) and do not belong to any strage type (e.g., doublet). 

    Waveform features include: (Sun, et al., 2026)
    1. **Duration** (ms): the time between the negative trough and the subsequent peak 
    2. **Width** (ms): the width of the negative trough (usually calculated at the midpoint between the baseline and the trough's minimum) 
    3. **Repolarization time** (ms): time from peak to the following 0.75 peak point.
    4. **Peak-to-trough ratio**: the ratio between the amplitudes of the negative trough and the following positive peak, both measured relative to the baseline.
    5. **Amplitude**: the unsigned difference between the minimum and maximum *of the original waveforms*.
    6. **Slope gradient**: the gradient at time x of the waveform before the trough (depolarizing slope), following the trough (recovery slope or repolarizing slope) and following the peak (end slope or hyperpolarizing slope) 
    
    **NOTE**: Due to waveform variation, features depending on the post-trough period have to be tolerant with conditions with multiple peak, no peak but increasing, etc. Unavailable features like rep. time should be set NaN.

    Attributes:
        waveforms (np.ndarray): The processed waveforms in AU. 2D array with shape (n_neurons, n_timepoints), in arbitrary unit.
        original_waveforms (np.ndarray): The original waveforms in µV. 2D array with shape (n_neurons, n_timepoints), in arbitrary unit.
        fs_hz (float): sampling frequency after potential interpolating, in Hz.
    """

    def __init__(self, waveforms: np.ndarray, original_waveforms: np.ndarray, fs_hz: float, **kwargs) -> None:

        self.waveforms = np.atleast_2d(waveforms)    
        self.original_waveforms = np.atleast_2d(original_waveforms)
        # shape (n_neurons, n_timepoints)

        self.fs_hz = fs_hz
        self.cal_post_peak()

        self.results = self.extract_features(**kwargs)
        self.validate_features()
    
    def extract_features(self, **kwargs) -> pd.DataFrame:
        """Extract all waveform features and combine into a Dataframe.
        """
        end_t_ms = kwargs.get('end_t_ms', 0.5)
        dicts = {
            'duration_ms'       : self._duration_ms(),
            'width_ms'          : self._widths_ms(),
            'rep_time_ms'       : self._rep_time_ms(),
            'peak_trough_ratio' : self._peak_trough_ratio(),
            'amplitude'         : self._amplitudes(),
            'end_slope'         : self._end_slope(end_t_ms),
        }
        return pd.DataFrame(dicts)

    # ------- Properties -------

    @property
    def n_neurons(self):
        return self.waveforms.shape[0]

    @property
    def len_spike(self):
        return self.waveforms.shape[1]

    @property
    def time_seq_ms(self):
        return np.arange(self.len_spike) / self.fs_hz * 1000   # in ms

    @property
    def troughs(self):
        return self.waveforms.min(axis=-1)

    @property
    def trough_times(self):
        return self.waveforms.argmin(axis=-1)
    
    @cached_property
    def cubic_spline(self) -> list:
        """Build and cache one spline per neuron for this instance.

        Waveforms and ``fs_hz`` must remain unchanged after the first access.

        Returns:
            list: One CubicSpline per neuron, mapping time in ms to waveform
                amplitude in the input units.
        """
        time_ms = self.time_seq_ms
        return [CubicSpline(time_ms, wf) for wf in self.waveforms]

    @property
    def inflec_times(self):
        """Inflection time where either the slope is zero or the value drops back to baseline.

        Returns:
            np.ndarray: 1D array. NaN for invalid results.
        """
        times = self.find_critical_point(
            target="min", start=self.post_peaks_times
        )
        missing = np.isnan(times)
        if missing.any():
            baseline_times = self.find_value_point(
                np.zeros(self.n_neurons),
                start=self.post_peaks_times,
            )
            times[missing] = baseline_times[missing]

        return times

    def cal_post_peak(self):
        """Get the post spike peak. 

        It calculates the first critical point after trough that has non-negative value. If unavailable, it directly use the end time. (Assuming that the waveform must rise beyond 0 after the trough)
        
        """ 
        # fine the zero points
        zero_times = self.find_value_point(np.zeros(self.n_neurons), start=self.trough_times)
        # find the post peak time (not-critical direclty use the ending)
        peak_times = self.find_critical_point(target='max', start=zero_times)
        peak_times[np.where(np.isnan(peak_times))] = self.len_spike - 1 
        peak_times = peak_times.astype(np.intp)
        
        peaks = self.waveforms[np.arange(self.n_neurons), peak_times]

        self.post_peaks = peaks
        self.post_peaks_times = peak_times

    # ------- Helper -------
    
    def find_critical_point(self, target: str, start: np.ndarray, end: np.ndarray | None = None):
        """Find the stationary timepoint with 1st gradient equals 0 from a given starting time, using cubic spline to compute the gradients.

        Args:
            start_times (np.ndarray): 
                1D array with shape (n_neurons). The starting timepoint from which to find the stationary time point. 
            target (str): 
                'max' means to find the local maximum, 'min' means to find the local minimum.

        Returns:
            np.ndarray: 1D array with shape (n_neurons,). The found starionary time points.
        """
        assert target in ['max', 'min'], "Please appoint the target: 'max' or 'min'."
        if end is None:
            end = np.full(self.n_neurons, self.len_spike)

        times = np.full(self.n_neurons, np.nan)
        splines = self.cubic_spline
        for i in range(self.n_neurons):
            start_t, end_t = start[i], end[i]
            if not np.isfinite(start_t) or start_t >= self.len_spike-1 or not np.isfinite(end_t) or end_t > self.len_spike:
                continue
            # use slope to find the peak
            spline = splines[i]
            start_t_ms = start_t / self.fs_hz * 1000
            end_t_ms = end_t / self.fs_hz * 1000
            roots_ms = spline.derivative(1).roots(extrapolate=False)
            roots_ms = roots_ms[
                np.isfinite(roots_ms)
                & (roots_ms > start_t_ms)
                & (roots_ms <= end_t_ms)
            ]

            curvature = spline.derivative(2)(roots_ms)
            matches = curvature < 0 if target == "max" else curvature > 0
            candidates_ms = roots_ms[matches]

            if candidates_ms.size:
                times[i] = np.rint(candidates_ms.min() / 1000 * self.fs_hz)

        return times

    def find_value_point(self, target_values: np.ndarray, start: np.ndarray, end: np.ndarray | None = None):
        """Find the time point of given values, within the given time range.
        
        It use the subic spline fits to find the theoretical point, then find its nearest sample.
        """
        if end is None:
            end = np.full(self.n_neurons, self.len_spike)

        times = np.full(self.n_neurons, np.nan)
        splines = self.cubic_spline
        for i in range(self.n_neurons):
            if not np.all(np.isfinite([target_values[i], start[i], end[i]])):
                continue
            s, e = int(start[i]), int(end[i])
            if not (0 <= s < e <= self.len_spike):
                continue

            spline = splines[i]
            roots = spline.solve(y=target_values[i], extrapolate=False)
            # convert time index into time range
            sample_times = self.time_seq_ms[s:e]
            roots = roots[(roots >= sample_times[0]) & (roots <= sample_times[-1])]
            if roots.size == 0:
                continue

            # Find nearest sample index within the interval
            idx = np.argmin(np.abs(sample_times - roots[0]))
            times[i] = s + idx

        return np.asarray(times)

    def cal_slope_gradient(self, t_target_ms: np.ndarray):
        """Compute the slope of waveform at given time point, using cubic spline."""
        slopes = []
        splines = self.cubic_spline
        for i in np.arange(self.n_neurons):
            slope = np.nan
            if not np.isnan(t_target_ms[i]):
                slope = splines[i].derivative(1)(t_target_ms[i])
            slopes.append(slope)
        return np.array(slopes)

    def validate_features(self):
        """Check the extracted features in ``results`` without modifying them.

        NaN is allowed in every feature to represent unavailable measurements.
        Infinite values are invalid. Nonmissing durations and width (ms),
        peak-to-trough ratio, and amplitude must be strictly positive.
        ``end_slope`` may be negative, zero, or positive because its sign
        depends on the measurement time.

        Raises:
            ValueError: Invalid values were found; the message identifies
                each affected feature and its row labels in ``results``.
        """
        positive_features = [
            'duration_ms', 'width_ms', 'rep_time_ms',
            'peak_trough_ratio', 'amplitude',
        ]
        features = self.results[positive_features + ['end_slope']]
        invalid = pd.DataFrame(
            np.isinf(features.to_numpy()),
            index=features.index,
            columns=features.columns,
        )
        invalid[positive_features] |= features[positive_features] <= 0

        errors = [
            f"{name} at rows {features.index[mask].tolist()}"
            for name, mask in invalid.items() if mask.any()
        ]
        if errors:
            raise ValueError(
                "Nonmissing features must be finite and, except for end_slope, "
                "strictly positive. Invalid values: " + "; ".join(errors)
            )

    # ------- Features -------

    def _duration_ms(self):
        t_trough = self.waveforms.argmin(axis=-1)
        t_peak = self.post_peaks_times
        durations = (t_peak - t_trough) / self.fs_hz * 1000 # in ms
        return durations

    def _peak_trough_ratio(self):
        troughs = self.waveforms.min(axis=-1)
        peaks = self.post_peaks
        return np.abs(troughs / peaks)

    def _amplitudes(self):
        """Amplitudes are computed from the original waveforms, not the normalized processed waveforms."""
        return np.abs(self.original_waveforms.max(axis=-1) - self.original_waveforms.min(axis=-1))

    def _widths_ms(self):
        """Measure the trough width between its nearest half-height crossings.

        Returns:
            np.ndarray: Widths in ms, shape (n_neurons,). NaN when either
                crossing lies outside the recorded waveform.
        """
        half_trough = self.troughs / 2
        widths = np.full(self.n_neurons, np.nan)
        for i, trough_index in enumerate(self.trough_times):
            waveform = self.waveforms[i]
            left = right = int(trough_index)
            while left > 0 and waveform[left] < half_trough[i]:
                left -= 1
            while right < self.len_spike - 1 and waveform[right] < half_trough[i]:
                right += 1
            if waveform[left] < half_trough[i] or waveform[right] < half_trough[i]:
                continue
            widths[i] = (right - left) / self.fs_hz * 1000
        return widths
     
    def _end_slope(self, time_post_trough_ms = 0.5):
        """End slope is defined as the slope at (normally) 0.5ms after the trough.
        
        It may be correlated with duration, since a broad spike tend to have a more positive slope at the fixed time point. A separation line at around 0 is expected.
        """
        trough_times_ms = self.trough_times / self.fs_hz * 1000 # in ms
        target_times_ms = trough_times_ms + time_post_trough_ms
        target_times_ms[target_times_ms > self.time_seq_ms[-1]] = np.nan

        return self.cal_slope_gradient(target_times_ms)

    def _rep_time_ms(self):
        """Repolarization time is caculated as the time from the post-spike peak to the following 0.75 peak point.
        
        NaN for those have NaN 0.75 peak times. 
        """
        times = self.find_value_point(0.75 * self.post_peaks, start=self.post_peaks_times)
        return (times - self.post_peaks_times) / self.fs_hz * 1000  # in ms
        
        # """Repolarization time is caculated as the time from the post-spike peak to the following inflection time. 
        # 
        # NaN for those have NaN inflection times. See :meth:`~neuron_ei.features.WaveformFeatures.inflec_times`.
        # """
        # return (self.inflec_times - self.post_peaks_times) / self.fs_hz * 1000  # in ms