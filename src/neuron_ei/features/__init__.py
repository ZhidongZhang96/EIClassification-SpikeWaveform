from .waveform import WaveformFeatures


# The short Sukman & Stark snippets often end before the falling half-peak
# crossing needed for these two features.
IGNORED_FEATURES_BY_DATASET: dict[str, tuple[str, ...]] = {
    "R1-NC": ("rep_time_ms", "end_slope"),
    "R1-HC": ("rep_time_ms", "end_slope"),
}

__all__ = ["IGNORED_FEATURES_BY_DATASET", "WaveformFeatures"]
