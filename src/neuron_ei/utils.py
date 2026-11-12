import os
from pathlib import Path



# ------- Path helper -------


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

DATA_PATH = {
    'ACORN': RAW_DATA_DIR.joinpath('Monkey', 'ACORN', 'acorn-dataset.mat'),
    
}

def raw_path(*parts: str) -> Path:
    """Return a path relative to the raw data directory."""
    return RAW_DATA_DIR.joinpath(*parts)

def processed_path(*parts: str) -> Path:
    """Return a path relative to the processed data directory."""
    return PROCESSED_DATA_DIR.joinpath(*parts)

def get_data_path(name: str):
    return DATA_PATH[name]



