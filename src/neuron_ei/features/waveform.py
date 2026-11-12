""" Waveform features from preprocessed spikes."""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


class WaveformFeatures:
    """Extract all available waveform features from the preprocessed waveforms.

    It assumes the waveforms are clearly negative (with one post-peak) and do not belong to any strage type (e.g., doublet). 

    Waveform features include: (Sun, et al., 2026)
    1. **Duration** (ms): the time between the negative trough and the subsequent peak 
    2. **Width** (ms): the width of the negative trough (usually calculated at the midpoint between the baseline and the trough's minimum) 
    3. **Repolarization time** (ms): time from peak to the following inflection point during hyperpolarization
    4. **Peak-to-trough ratio**: the ratio between the amplitudes of the negative trough and the following positive peak, both measured relative to the baseline 
    5. **Amplitude**: the unsigned difference between the minimum and maximum 
    6. **Slope gradient**: the gradient at time x of the waveform before the trough (depolarizing slope), following the trough (recovery slope or repolarizing slope) and following the peak (end slope or hyperpolarizing slope) 
    
    Attributes:
        waveforms (np.ndarray): 2D array with shape (n_neurons, n_timepoints)
        fs_hz (int): sampling frequency after potential interpolating, in Hz.
    """

    def __init__(self, waveforms: np.ndarray, fs_hz: int, **kwargs) -> None:

        waveforms = np.atleast_2d(waveforms)    # shape (n_neurons, n_timepoints)
        self.waveforms = waveforms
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
            'end_slope'         : self._slope_gradient(t_target_ms=end_t_ms),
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
    
    @property
    def cubic_spline(self) -> list:
        return [CubicSpline(self.time_seq_ms, wf) for wf in self.waveforms]

    @property
    def inflec_times(self):
        inflec_times = self.find_critical_point(start=self.post_peaks_times, target='min')
        nan_indices = np.argwhere(np.isnan(inflec_times))
        if nan_indices.size == 0:
            return inflec_times
        else:   
            # turn to find the point where the value is close to baseline enough
            times = self.find_value_point(np.zeros_like(nan_indices), start=self.post_peaks_times)
            inflec_times[nan_indices] = times
        return inflec_times

    def cal_post_peak(self):
        """Get the post spike peak."""
        peak_times = self.find_critical_point(start=self.trough_times, target='max')
        peaks = np.asarray([self.waveforms[i, t] for i, t in enumerate(peak_times)])

        self.post_peaks = peaks
        self.post_peaks_times = peak_times

    # ------- Helper -------
    
    def find_critical_point(self, start: np.ndarray, target: str):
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
        times = []
        for i, start_t in enumerate(start):
            if start_t == self.len_spike:
                times.append(np.nan)
                continue
            # use slope to find the peak
            spline = self.cubic_spline[i]
            pre_slope = spline.derivative(1)((start_t + 1) / self.fs_hz * 1000)
            time = np.nan
            for t in np.arange(start_t + 2, self.len_spike):
                t_ms = t / self.fs_hz * 1000
                slope = spline.derivative(1)(t_ms)
                sec_grad = spline.derivative(2)(t_ms)
                if slope * pre_slope <= 0:
                    if (target=='max' and sec_grad < 0) or (target=='min' and sec_grad > 0):
                        time = t
                    else:
                        raise ValueError("Mismatch between the target and computed 2nd gradient.")  
                    break
            times.append(time)
        return np.asarray(times)

    def find_value_point(self, target_values: np.ndarray, start: np.ndarray, end: np.ndarray | None = None, tolerance=0.01):
        if end is None:
            end = np.full_like(start, self.len_spike)
        times = []
        for i, (wf, start_t, end_t, target_val) in enumerate(zip(self.waveforms, start, end, target_values)):
            time = np.nan
            for t in np.arange(start_t, end_t):
                if np.abs(wf[t] - target_val) <= tolerance:
                    time = t
                    break
            times.append(time)
        return times

    def validate_features(self):
        """Check the extracted features in ``results`` without modifying them.

        Durations and width (ms), peak-to-trough ratio, and amplitude must
        be strictly positive. All six features must be finite. ``end_slope``
        may be negative, zero, or positive because its sign depends on the
        measurement time.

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
            ~np.isfinite(features.to_numpy()),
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
                "Features must be finite and, except for end_slope, strictly "
                "positive. Invalid values: " + "; ".join(errors)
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
        return np.abs(self.post_peaks - self.troughs)

    def _widths_ms(self):
        """Width is calculated at the midpoint between baseline and trough"""
        half_trough = self.troughs / 2
        widths = []
        for i in range(self.n_neurons):
            l = r = int(self.trough_times[i])    # find the time point from trough
            while l > 0 and self.waveforms[i, l] < half_trough[i]:
                l -= 1
            while r < self.waveforms.shape[1] and self.waveforms[i, r] < half_trough[i]:
                r += 1
            width = (r-l) / self.fs_hz * 1000 # in ms
            widths.append(width)
        return np.array(widths)
     
    def _slope_gradient(self, t_target_ms: float):
        """Compute the slope of waveform at given time point, using cubic spline."""
        # how to determine the time? most define at 0.5ms after the trough, but 
        
        slopes = []
        for wf in self.waveforms:
            spline = CubicSpline(self.time_seq_ms, wf)
            slope = spline.derivative(1)(t_target_ms)
            slopes.append(slope)
        return np.array(slopes)
        # time_step = int(time_ms / 1000 * self.fs_hz)
        # timepoints = self.trough_times + time_step
        # gradient = (self.waveforms[:, timepoints+1] - self.waveforms[:, timepoints-1]) / 2
        # return gradient

    def _rep_time_ms(self):
        """Repolarization time is caculated as the time from the post-spike peak to the following inflection time."""
        return self.inflec_times - self.post_peaks_times
        
