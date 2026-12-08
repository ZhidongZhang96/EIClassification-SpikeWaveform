# Extracellular E/I classification

The `neuron_ei.data` package reads source releases and prepares reusable
waveform datasets for feature extraction and model training.

```text
data/
  raw/                        original downloaded datasets
  proceed/<dataset_id>/       generated waveform dataset per cohort
src/neuron_ei/data/
  README.md                   loader-layer conventions and source index
  <source>/                   source-specific code and README
external/                     upstream code and model assets
tests/                        raw/processed I/O and reference-script checks
```

From the repository root, activate the existing Python environment and add the
source directory to the import path.

```sh
conda activate ei-classification
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

For the existing Faraut data and completed classification:

```python
from neuron_ei.data.faraut import load_processed, load_classifications

dataset = load_processed()
results = load_classifications()  # pandas DataFrame: one row per unit and phase.
classified = results.loc[results["status"].eq("classified")]
```

This loads saved data in Python. To rebuild from the raw release, use
`neuron_ei.data.faraut.prepare()` or `python -m neuron_ei.data.faraut`.
Preparation does not run MATLAB or create new classification labels.

Result features and quality metrics are numeric, with missing values as NaN.
Unclassified labels remain empty strings; every unit and phase is retained.

See the data loader [README.md](src/neuron_ei/data/README.md) for adding sources
and the Faraut [README.md](src/neuron_ei/data/faraut/README.md) for data provenance,
fields, methods, file locations, and examples.

Run Python checks with `python -m pytest -q`. MATLAB fixture checks are optional
for Python use and verify only the retained classification external scripts.

## Prepared waveform datasets

```python
from neuron_ei.data import build_proceed_dataset, load_proceed_dataset

build_proceed_dataset("R1-NC")
dataset = load_proceed_dataset("R1-NC")
```

A proceed data directory should have:
- infos.csv (meaningful header, for 1D arrays): regions, labels, SNR
- features.csv (meaningful header, for 1D arrays): provided properties (e.g., spike widths)
- ***.csv (meaningless header, for numerical 2D array): waveforms, ISI, etc.

> put `fs_hz` in documents, including the original one and proceeded one.


## Todos
- [ ] compute Shapley values for feature set sweep.
- [ ] 
