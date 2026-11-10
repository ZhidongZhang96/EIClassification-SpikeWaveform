"""Load saved result tables through source-specific readers."""

from pathlib import Path

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Callable

from . import faraut


MAPPING = {
    'Faraut, et al. 2019': faraut.load_classifications
}


def load_proceed_data(
    dataset_name: str, *, repository_root: str | Path | None = None,
) -> pd.DataFrame:
    """Read a registered source's saved results without rerunning processing.

    Args:
        dataset_name: Source name in MAPPING, such as ``Faraut, et al. 2019``.
        repository_root: Repository path, detected automatically when omitted.

    Returns:
        A DataFrame with the source's saved result rows and columns. For
        Faraut, each row represents one unit and phase; waveform features use
        microvolts and milliseconds, and missing numeric values are NaN.

    Raises:
        KeyError: The dataset name is not registered.
        FileNotFoundError: The source's saved result file does not exist.
    """
    return MAPPING[dataset_name](repository_root=repository_root)



# TODO: a uniform interface of dataset, only cover the most relevant data: 
# 
# dict
# [keys:]
# sampling_rate_hz (int)
# neuron_id (str / int)
# neuron_type (str: 'E/I', INT'/'PTN', etc.)
# regions (str)
# waveform (ndarray)



PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATHS = {
    'ACORN': PROJECT_ROOT / Path('../data/raw/Monkey/ACORN/acorn-dataset.mat')
}

from neuron_ei.data.acorn import load_acorn

DATA_LOADERS: dict[str, Callable[[Path], dict]] = {
    'ACORN': load_acorn,
}


def load_data(target: str = 'ACORN'):
    return DATA_LOADERS[target](DATA_PATHS[target].resolve())

    # where to put preprocessing step? -- cleaning, normalization, etc. They seems to matter only for a whole waveform analysis.