"""Preprocessing orignial waveform before feature extraction

For example, centering, normalization, and interpolation.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


def prepare_WF(waveforms: np.ndarray, fs_hz: int, func: str='median', upsampling_factor: int | None = None):
    waveforms = center_spikes(waveforms, func=func)
    waveforms = normalized_spikes(waveforms)
    if upsampling_factor:
        waveforms, fs_hz = upsampling_spikes(waveforms, fs_hz, upsampling_factor)
        return waveforms, fs_hz
    else: 
        return waveforms


def center_spikes(waveforms: np.ndarray, 
                  *,
                  func: str='median') -> np.ndarray:
    """Center the waveforms by their baseline. TODO: to define the 'baseline' period used for computing the baseline

    Args:
        waveforms (np.ndarray):
            2D array with shape (n_neurons, n_timepoints)
        func (str):
            The function name of numpy, which denotes how is it centered. By default 'median'.
            
    Returns:
        np.ndarray: The centered waveforms
    """
    n_timepoints = waveforms.shape[1]
    
    baseline = getattr(np, func)(waveforms, axis=-1, keepdims=True) 
    return waveforms - baseline


def normalized_spikes(waveforms: np.ndarray) -> np.ndarray:
    """Normalize the waveforms by their amplitudes: V = V / max(|V|)

    Args:
        waveforms (np.ndarray): 
        2D array with shape (n_neurons, n_timepoints)
    """
    max_val = np.abs(waveforms).max(axis=1, keepdims=True)  # (n_neurons, 1)
    return waveforms / max_val
    


def upsampling_spikes(waveforms: np.ndarray, fs_hz: int, factor = 10) -> tuple[np.ndarray, int]:
    """Interpolate the waveforms by spline 

    **NOTE: Remember to fix the SINGLE sampling rate shared by all dataset for downstream analysis !!** 

    Args:
        waveforms (np.ndarray): 
            2D array with shape (n_neurons, n_timepoints)
        fs_hz (int): 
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

    