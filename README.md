# Extracellular E/I classification

The `src/data` package is the data loader layer. Each source has an independent
folder responsible for reading its raw files, preparing a reusable dataset,
saving it under `data/proceed/<source>/`, and loading those saved outputs.

```text
data/                         original downloaded datasets
  proceed/<source>/           generated data and results for that source
src/data/
  README.md                   loader-layer conventions and source index
  <source>/                   source-specific code and README
external/                     upstream code and model assets
tests/                        raw/processed I/O and reference-script checks
```

Install in the existing Python environment:

```sh
conda activate ei-classification
python -m pip install -e '.[test]'
```

For the existing Faraut data and completed classification:

```python
from data.faraut import load_processed, load_classifications

dataset = load_processed()
results = load_classifications()  # pandas DataFrame: one row per unit and phase.
classified = results.loc[results["status"].eq("classified")]
```

This loads saved data in Python. To rebuild the prepared data from the raw
release, use `data.faraut.prepare()` or `python -m data.faraut`. Preparation
does not run MATLAB or create new classification labels.

Result features and quality metrics are numeric, with missing values as NaN.
Unclassified labels remain empty strings; every unit and phase is retained.

See the [data loader layer](src/data/README.md) for adding sources and the
[Faraut README](src/data/faraut/README.md) for data provenance, fields, methods,
file locations, and examples. Generated paths are relative to the repository.

Run Python checks with `python -m pytest -q`. MATLAB fixture checks are optional
for Python use and verify only the retained classification external scripts.

## Structure

Data -> Proprocessing (saved data) -> Feature -> Model
  |        
 (data loader for both)


A proceed data directory should have:
- infos.csv (meaningful header, for 1D arrays): regions, labels, SNR
- features.csv (meaningful header, for 1D arrays): provided properties (e.g., spike widths)
- ***.csv (meaningless header, for numerical 2D array): waveforms, ISI, etc.

> put `fs_hz` in documents, including the original one and proceeded one.