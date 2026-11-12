
import numpy as np
import pandas as pd

from neuron_ei.preprocessing.waveform import center_spikes


class WaveformFeatures:
    """Extract all available waveform features.

    It assumes the waveforms are clearly negative (with one post-peak) and do not belong to any strage type (e.g., doublet). 

    Note that the waveforms will be centered before any analysis, using baseline computed as the median of spike values. -> TODO: make the input waveform already preprocessed, which should include centering, normalization, and interpolation.

    Waveform features include: (Sun, et al., 2026)
    1. **Duration** (ms): the time between the negative trough and the subsequent peak 
    2. **Peak-to-trough ratio**: the ratio between the amplitudes of the negative trough and the following positive peak, both measured relative to the baseline 
    3. **Width**: the width of the negative trough (usually calculated at the midpoint between the baseline and the trough's minimum) 
    4. **Amplitude**: the unsigned difference between the minimum and maximum 
    5. **Slope gradient**: the gradient at time x of the waveform before the trough (depolarizing slope), following the trough (recovery slope or repolarizing slope) and following the peak (end slope or hyperpolarizing slope) 
    6. **Repolarization time**: time from peak to the following inflection point during hyperpolarization

    Attributes:
        waveforms (np.ndarray): 2D array with shape (n_neurons, n_timepoints)
        fs_hz (int): sampling frequency, in Hz.
    """

    def __init__(self, waveforms: np.ndarray, fs_hz: int) -> None:

        waveforms = np.atleast_2d(waveforms)    # shape (n_neurons, n_timepoints)
        self.waveforms = center_spikes(waveforms)
        self.fs_hz = fs_hz

        self.cal_post_peak()

        self.results = self.extract_features()  # todo
    
    
    def extract_features(self, containWF = False) -> pd.DataFrame:
        """Extract all waveform features and combine into a Dataframe.
        """
        dicts = {
            'duration_ms'       : self._duration_ms(),
            'peak_trough_ratio' : self._peak_trough_ratio(),
            'amplitude'         : self._amplitudes(),
            'width_ms'          : self._widths_ms(),
            'end_slope'         : self._slope_gradient(t_target_ms=0.5),
            'rep_time_ms'       : self._rep_time_ms(tolerance=1.)
        }
        if containWF:
            dicts['wavform'] = self.waveforms

        return pd.DataFrame(dicts)


    # ------- Properties -------
    @property
    def n_neurons(self):
        return self.waveforms.shape[0]

    @property
    def len_spike(self):
        return self.waveforms.shape[1]

    @property
    def troughs(self):
        return self.waveforms.min(axis=-1)

    @property
    def trough_times(self):
        return self.waveforms.argmin(axis=-1)
    
    def cal_post_peak(self):
        """Get the post spike peak"""
        trough_times = self.waveforms.argmin(axis=-1)
        orderings = self.waveforms.argsort(axis=-1)[::-1]   # descending
        peak_times = []
        for ordering, trough_t in zip(orderings, trough_times):
            for peak_t in ordering:
                if peak_t > trough_t:   # get the peak later than trough
                    break
            peak_times.append(peak_t)
        peaks = self.waveforms[np.arange(self.n_neurons), peak_times] 
        
        self.post_peaks = peaks
        self.post_peaks_times = np.array(peak_times)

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
        # TODO: may be changed if we have waveform upsampling
        for i in range(self.n_neurons):
            l = r = int(self.trough_times[i])    # find the time point from trough
            while l > 0 and self.waveforms[i, l] < half_trough[i]:
                l -= 1
            while r < self.waveforms.shape[1] and self.waveforms[i, r] < half_trough[i]:
                r += 1
            width = (r-l) / self.fs_hz * 1000 # in ms
            widths.append(width)
        return np.array(widths)

        
    def _slope_gradient(self, t_target_ms: float = 0.5):
        """Compute the slope of waveform at given time point, using cubic spline."""
        # how to determine the time? most define at 0.5ms after the trough, but 
        
        from scipy.interpolate import CubicSpline
        t = np.arange(self.len_spike) / self.fs_hz * 1000   # in ms
        slopes = []
        for wf in self.waveforms:
            spline = CubicSpline(t, wf)
            slope = spline.derivative(1)(t_target_ms)
            slopes.append(slope)
        return np.array(slopes)


        # time_step = int(time_ms / 1000 * self.fs_hz)
        # timepoints = self.trough_times + time_step
        # gradient = (self.waveforms[:, timepoints+1] - self.waveforms[:, timepoints-1]) / 2
        # return gradient




    def _rep_time_ms(self, tolerance: float = 1.):
        """Repolarization time is caculated as the time from the post-spike peak to the following inflection time."""
        inflection_times = [np.flatnonzero((np.arange(self.len_spike) > self.trough_times[i]) & (self.waveforms[i] <= tolerance))[0] for i in range(self.n_neurons)]
        inflection_times = np.array(inflection_times)
        rep_times = inflection_times - self.post_peaks_times
        return rep_times / self.fs_hz * 1000 # in ms
        
