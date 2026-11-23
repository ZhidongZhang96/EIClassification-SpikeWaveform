"""Load saved result tables through source-specific readers."""

from pathlib import Path

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Callable

from . import PROCEED_DATA_ROOT, RAW_DATA_ROOT

from neuron_ei.utils import get_data_path
from neuron_ei.data.acorn import load_raw_acorn
from neuron_ei.data.sukman2022 import load_raw_sukman2022

from neuron_ei.data import sukman2022, acorn


SETTINGS = {
    "Sukman2022": sukman2022.SETTINGS,
    "ACORN": acorn.SETTINGS
}


RAW_DATA_LOADER = {
    'Human':{

    },
    'Monkey': {
        'ACORN': load_raw_acorn
    },
    'Rodent': {
        'Sukman2022': load_raw_sukman2022,
    }
}


def load_dataset(animal: str, name: str, type: str) -> dict:
    assert type in ['raw', 'proceed'] 
    if type == 'raw':
        data = load_raw_dataset(animal, name)
    elif type == 'proceed':
        data = load_proceed_dataset(animal, name)
    else:
        raise ValueError("Please appoint `type`: 'raw' or 'proceed.")
    return data


def load_raw_dataset(animal: str, name: str):
    return RAW_DATA_LOADER[animal][name]()


def load_proceed_dataset(animal: str, name: str):
    root = PROCEED_DATA_ROOT / animal / name
    if not root.exists:
        raise FileNotFoundError("The procced dataset is not found at: {root}")
    data_dict = {}
    for p in root.glob("*.csv"):
        if p.stem in ['infos', 'features']:
            # keep the category layer, or flatten it
            # data_dict[p.stem] = pd.read_csv(p, index_col=False)
            df = pd.read_csv(p, index_col=False)
            for name in df.columns:
                data_dict[name] = df[name].to_numpy()
        else:
            data_dict[p.stem] = pd.read_csv(p).to_numpy().astype(np.float32)
    print("Avaiable keys: ", list(data_dict))
    return data_dict
