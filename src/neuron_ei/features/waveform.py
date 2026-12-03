""" Waveform features from preprocessed spikes."""
from functools import cached_property

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


class WaveformFeatures:
    """Extract all available waveform features from the preprocessed and original waveforms.

    It assumes the waveforms are clearly negative (with one post-peak) and do not belong to any strage type (e.g., doublet). 

    Waveform features include: (Sun, et al., 2026)
    - Time
        1. **Duration** (ms): the time between the negative trough and the subsequent peak.
        2. **Width** (ms): the time between the closest half-trough crossings.
        3. **Repolarization time** (ms): time from peak to the following 50% peak point.
            *Ideally it should use the inflection time, but spike windows vary across dataset, some of them without a proper recovery period.*
    - Size
        4. **Amplitude** (µV): the unsigned difference between the minimum and maximum of the *original waveforms*.
        5. **Peak-to-trough ratio**: the ratio between the amplitudes of the negative trough and the following positive peak, both measured relative to the baseline.
    - Slope (1st time derivative, AU/ms)
        6. **De-slope**: the gradient at 50% trough before the trough.
        7. **Re-slope**: the gradient at 50% trough after the trough.
        8. **Hyper-slope**: the gradient at 50% post-peak before the post-peak.
        9. **End-slope**: the gradient at 50% post-peak after the post-peak.
    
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
        rep_time_factor = kwargs.get('rep_time_factor', 0.5)
        de_slope_factor = kwargs.get('de_slope_factor', 0.5)
        re_slope_factor = kwargs.get('re_slope_factor', 0.5)
        hyper_slope_factor = kwargs.get('hyper_slope_factor', 0.5)
        end_slope_factor = kwargs.get('end_slope_factor', 0.5)
        dicts = {
            # time
            'duration_ms'       : self._duration_ms(),
            'width_ms'          : self._widths_ms(),
            'rep_time_ms'       : self._rep_time_ms(rep_time_factor),
            # size
            'amplitude'         : self._amplitudes(),
            'peak_trough_ratio' : self._peak_trough_ratio(),
            # slope
            'de_slope'          : self._de_slope(de_slope_factor),
            're_slope'          : self._re_slope(re_slope_factor),
            'hyper_slope'       : self._hyper_slope(hyper_slope_factor),
            'end_slope'         : self._end_slope(end_slope_factor),
        }
        return pd.DataFrame(dicts)


    # --------------
    # Properties
    # --------------

    @property
    def n_neurons(self):
        return self.waveforms.shape[0]

    @property
    def len_spike(self):
        return self.waveforms.shape[1]

    @property
    def time_seq_ms(self):
        return np.arange(self.len_spike) / self.fs_hz * 1000   # in ms

    @cached_property
    def troughs(self) -> np.ndarray:
        """Return the spline trough voltages for each waveform."""
        return np.array([
            float(spline(time)) for spline, time in zip(self.cubic_spline, self.trough_times)
        ])

    @cached_property
    def trough_times(self) -> np.ndarray:
        """Return the spline minimum times in ms, including endpoint minima."""
        times = np.empty(self.n_neurons)
        first_ms, last_ms = self.time_seq_ms[[0, -1]]
        for i, (spline, roots_ms) in enumerate(zip(self.cubic_spline, self._stationary_times_ms)):
            candidates = np.concatenate(([first_ms], roots_ms, [last_ms]))
            times[i] = candidates[np.argmin(spline(candidates))]
        return times
    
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

    @cached_property
    def _stationary_times_ms(self) -> list[np.ndarray]:
        """Return finite roots of each spline's first derivative in ms."""
        times = []
        for spline in self.cubic_spline:
            roots = spline.derivative().roots(extrapolate=False)
            times.append(roots[np.isfinite(roots)])
        return times

    @property
    def inflec_times(self):
        """Return the first post-peak minimum or baseline return in ms.

        Returns:
            np.ndarray: One time per waveform, with NaN when unavailable.
        """
        times = self.find_critical_point(
            target="min", start_ms=self.post_peaks_times
        )
        missing = np.isnan(times)
        if missing.any():
            baseline_times = self.find_value_point(
                np.zeros(self.n_neurons),
                start_ms=self.post_peaks_times,
            )
            times[missing] = baseline_times[missing]

        return times

    def cal_post_peak(self):
        """Find the first maximum after the post-trough baseline crossing.

        Use the final waveform sample as a fallback when a peak is unavailable.
        """
        zero_times = self.find_value_point(np.zeros(self.n_neurons), start_ms=self.trough_times)
        peak_times = self.find_critical_point(target="max", start_ms=zero_times)
        peak_times[np.isnan(peak_times)] = self.time_seq_ms[-1]

        self.post_peaks = np.array([
            float(spline(time)) for spline, time in zip(self.cubic_spline, peak_times)
        ])
        self.post_peaks_times = peak_times


    # --------------
    # Helper
    # --------------
    

    def find_critical_point(
        self,
        target: str,
        start_ms: np.ndarray,
        end_ms: np.ndarray | None = None,
    ) -> np.ndarray:
        """Find the first spline extremum in each time interval.

        Args:
            target: Extremum to find, either `"min"` or `"max"`.
            start_ms: Exclusive lower bound per waveform, shape `(n_neurons,)`.
            end_ms: Inclusive upper bound per waveform, shape `(n_neurons,)`.
                Defaults to the last sample time.

        Returns:
            np.ndarray: Extremum time in ms per waveform, or NaN if unavailable.

        Raises:
            ValueError: Target is neither `"min"` nor `"max"`.
        """
        if target not in ("min", "max"):
            raise ValueError("target must be 'min' or 'max'")
        if end_ms is None:
            end_ms = np.full(self.n_neurons, self.time_seq_ms[-1])

        times = np.full(self.n_neurons, np.nan)
        for i, (spline, roots_ms) in enumerate(zip(self.cubic_spline, self._stationary_times_ms)):
            if not np.all(np.isfinite([start_ms[i], end_ms[i]])):
                continue
            roots_ms = roots_ms[(roots_ms > start_ms[i]) & (roots_ms <= end_ms[i])]
            curvature = spline.derivative(2)(roots_ms)
            candidates = roots_ms[curvature < 0 if target == "max" else curvature > 0]
            if candidates.size:
                times[i] = candidates.min()
        return times

    def find_value_point(
        self,
        target_values: np.ndarray,
        start_ms: np.ndarray | None = None,
        end_ms: np.ndarray | None = None,
        *,
        last: bool = False,
    ) -> np.ndarray:
        """Find a spline crossing within each waveform's time bounds.

        Args:
            target_values: Amplitude to locate per waveform, in waveform units,
                shape `(n_neurons,)`.
            start_ms: Inclusive lower bound per waveform, shape `(n_neurons,)`.
                Defaults to the first sample time.
            end_ms: Inclusive upper bound per waveform, shape `(n_neurons,)`.
                Defaults to the last sample time.
            last: Select the latest crossing. Use this before a trough or peak
                to find the crossing closest to that extremum.

        Returns:
            np.ndarray: Crossing time in ms per waveform, or NaN if unavailable.
        """
        if start_ms is None:
            start_ms = np.full(self.n_neurons, self.time_seq_ms[0])
        if end_ms is None:
            end_ms = np.full(self.n_neurons, self.time_seq_ms[-1])

        times = np.full(self.n_neurons, np.nan)
        for i, spline in enumerate(self.cubic_spline):
            if not np.all(np.isfinite([target_values[i], start_ms[i], end_ms[i]])):
                continue
            roots_ms = spline.solve(y=target_values[i], extrapolate=False)
            candidates = roots_ms[(roots_ms >= start_ms[i]) & (roots_ms <= end_ms[i])]
            if candidates.size:
                times[i] = candidates.max() if last else candidates.min()
        return times

    def cal_slope_gradient(self, t_target_ms: np.ndarray) -> np.ndarray:
        """Evaluate the waveform derivative at the given times in ms."""
        return np.array([
            float(spline.derivative()(time)) if np.isfinite(time) else np.nan
            for spline, time in zip(self.cubic_spline, t_target_ms, strict=True)
        ])

    def validate_features(self):
        """Check the extracted features in ``results`` without modifying them.

        NaN is allowed in every feature to represent unavailable measurements.
        Infinite values are invalid. Nonmissing durations and width (ms),
        peak-to-trough ratio, and amplitude must be strictly positive.
        Slopes may be negative, zero, or positive.

        Raises:
            ValueError: Invalid values were found; the message identifies
                each affected feature and its row labels in ``results``.
        """
        positive_features = [
            'peak_trough_ratio', 'amplitude',
            'duration_ms', 'width_ms', 'rep_time_ms',
        ]
        finite_features = positive_features + [
            'de_slope', 're_slope', 'hyper_slope', 'end_slope'
        ]

        features = self.results[finite_features]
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
                "Nonmissing features must be finite and, except for slopes, "
                "strictly positive. Invalid values: " + "; ".join(errors)
            )


    # --------------
    # Features
    # --------------


    # Time
    def _duration_ms(self):
        return self.post_peaks_times - self.trough_times

    def _widths_ms(self):
        """Measure trough width between the nearest spline half-height crossings."""
        half_trough = self.troughs / 2
        left_ms = self.find_value_point(half_trough, end_ms=self.trough_times, last=True)
        right_ms = self.find_value_point(half_trough, start_ms=self.trough_times)
        return right_ms - left_ms

    def _rep_time_ms(self, factor=0.5):
        """Measure time in ms from the peak to its falling fractional-height crossing."""
        times = self.find_value_point(factor * self.post_peaks, start_ms=self.post_peaks_times)
        return times - self.post_peaks_times


    # Size
    def _amplitudes(self):
        """Amplitudes are computed from the original waveforms, not the normalized processed waveforms."""
        return np.abs(self.original_waveforms.max(axis=-1) - self.original_waveforms.min(axis=-1))
    
    def _peak_trough_ratio(self):
        troughs = self.troughs
        peaks = self.post_peaks
        return np.abs(troughs / peaks)

    # Slope
    def _de_slope(self, factor=0.5):
        """Measure the slope at a fractional trough height before the trough."""
        times = self.find_value_point(
            factor * self.troughs, end_ms=self.trough_times, last=True,
        )
        return self.cal_slope_gradient(times)

    def _re_slope(self, factor=0.5):
        """Measure the slope at a fractional trough height after the trough."""
        times = self.find_value_point(
            factor * self.troughs, start_ms=self.trough_times, end_ms=self.post_peaks_times,
        )
        return self.cal_slope_gradient(times)

    def _hyper_slope(self, factor=0.5):
        """Measure the slope at a fractional peak height before the peak."""
        times = self.find_value_point(
            factor * self.post_peaks, start_ms=self.trough_times,
            end_ms=self.post_peaks_times, last=True,
        )
        return self.cal_slope_gradient(times)

    def _end_slope(self, factor=0.5):
        """Measure the slope at a fractional peak height after the peak."""
        times = self.find_value_point(factor * self.post_peaks, start_ms=self.post_peaks_times)
        return self.cal_slope_gradient(times)
