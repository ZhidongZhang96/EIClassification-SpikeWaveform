"""Dataset-specific loaders, independent of the MATLAB external scripts."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_ROOT = PROJECT_ROOT / 'data' / 'raw'
PROCEED_DATA_ROOT = PROJECT_ROOT / 'data' / 'proceed'


FS_HZ = 300_000     # shared target sampling rate used in the end ?


from neuron_ei.data.load_data import (
    SETTINGS,
    build_proceed_dataset,
    load_dataset,
    load_proceed_dataset,
)

# ___all___ = ['load_dataset']


# if __name__ == '__main__':
#     print(Path(__file__))
#     print(Path(__file__).parent)
#     print(Path(__file__).parents)
#     print(PROJECT_ROOT)
