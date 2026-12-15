# Extracellular E/I classification

The `neuron_ei.data` package reads source releases and prepares reusable
waveform datasets for feature extraction and model training.

```text
data/
  raw/                        original downloaded datasets
  proceed/<dataset_id>/       generated waveform dataset per cohort
src/neuron_ei/data/
  README.md                   cohort populations, metadata and sources
  <source>.py                 source-specific data loaders
external/                     upstream code and model assets
tests/                        raw/processed I/O and reference-script checks
```

From the repository root, activate the existing Python environment and add the
source directory to the import path.

```sh
conda activate ei-classification
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

See the dataset [README.md](src/neuron_ei/data/README.md) for cohort sizes,
cell labels, waveform metadata and original publications.

## Analysis notebooks

Use the `ei-classification` kernel. Run the setup cells first. The benchmarks
read saved scores by default. Change `LOAD_RESULTS` only when fitting new models
or recomputing features. Existing tables can be plotted independently.

| Step | Notebook | Inputs and purpose |
| --- | --- | --- |
| Explore | [data_examples.ipynb](src/notebooks/data_examples.ipynb) | Inspect source recordings and prepared waveforms. Optional for analysis. |
| Extract | [feature_extraction.ipynb](src/notebooks/feature_extraction.ipynb) | Select one cohort to compute features, associations and U-test AUCs. Repeat for all four cohorts for cross-dataset comparisons. |
| Compare associations | [feature_interrelation.ipynb](src/notebooks/feature_interrelation.ipynb) | Compare saved correlation and mutual information matrices across cohorts. |
| Evaluate single features | [model_single_feature.ipynb](src/notebooks/model_single_feature.ipynb) | Run observed CV and label permutations independently on prepared cohorts. |
| Compare discrimination | [feature_discrimination.ipynb](src/notebooks/feature_discrimination.ipynb) | Combine U-test and observed model AUCs. Permutation results are optional. |
| Evaluate subsets | [model_feature_sweep.ipynb](src/notebooks/model_feature_sweep.ipynb) | Combine subset scores with observed singletons for performance plots and Shapley contributions. |
| Select subsets | [model_feature_frontier.ipynb](src/notebooks/model_feature_frontier.ipynb) | Compare observed and sweep scores on Pareto frontiers. |

See the model [README.md](src/neuron_ei/models/README.md) for switches, output
paths and checkpoints. The earlier full-model example is archived in
[test_Model.ipynb](docs/archive/test_Model.ipynb).

## Historical Faraut workflow

The following example requires the former Faraut loader and processed data.
See [faraut-implementation.md](docs/faraut-implementation.md) for the historical workflow.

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
- [x] Compute Shapley values for the feature-set sweep.
- [ ] 
