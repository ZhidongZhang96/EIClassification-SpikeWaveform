"""Paths and entry points for source and prepared datasets."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_ROOT = PROJECT_ROOT / "data" / "raw"
PROCEED_DATA_ROOT = PROJECT_ROOT / "data" / "proceed"
FS_HZ = 300_000

from .load_data import (
    SETTINGS,
    build_proceed_dataset,
    load_dataset,
    load_proceed_dataset,
)
