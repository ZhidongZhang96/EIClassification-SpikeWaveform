# Extracellular E/I classification

This repository contains code used for the Part II of [Zhidong Zhang](https://github.com/ZhidongZhang96)'s rotation project, supervised by [Dr. Dr. Stefanie Liebe](https://liebelab.github.io) at Hertie Institute for AI in Brain Health (Hertie AI).

**How well do extracellular spike waveforms distinguish excitatory and inhibitory
neurons?** This project compares individual features and feature combinations
across 705 units from 4 macaque and mouse cohorts.

Specifically, we asked three questions within each dataset:

1. Which individual waveform features are discriminative for E/I classification?
2. How strongly are the waveform features associated with one another, particularly those with high individual discriminative power?
3. To what extent does combining features improve classification, and what is the smallest feature set that achieves near-optimal performance?

Finally, can the difference across datasets be explained by species and regions?

See [out](out/) for saved figures and tables and the dataset
[README.md](src/neuron_ei/data/README.md) for cohort definitions, labels and sources. For final report, see `url from the personal web`.

## Analysis notebooks

| Notebook | Purpose |
| --- | --- |
| [data_examples.ipynb](src/notebooks/data_examples.ipynb) | Inspect source recordings and waveforms. |
| [feature_extraction.ipynb](src/notebooks/feature_extraction.ipynb) | Extract waveform features and compute within-cohort statistics. |
| [feature_interrelation.ipynb](src/notebooks/feature_interrelation.ipynb) | Compare feature correlations and mutual information across cohorts. |
| [model_single_feature.ipynb](src/notebooks/model_single_feature.ipynb) | Evaluate single features with nested cross-validation and label permutations. |
| [feature_discrimination.ipynb](src/notebooks/feature_discrimination.ipynb) | Compare Mann–Whitney U and classifier AUCs across cohorts. |
| [model_feature_sweep.ipynb](src/notebooks/model_feature_sweep.ipynb) | Evaluate feature subsets and estimate Shapley contributions. |
| [model_feature_frontier.ipynb](src/notebooks/model_feature_frontier.ipynb) | Identify the best-performing subsets at each feature count. |

## Run locally

From the repository root, activate the existing environment and select the
`ei-classification` kernel in Jupyter.

```sh
conda activate ei-classification
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

To explore saved results, start with [feature_discrimination.ipynb](src/notebooks/feature_discrimination.ipynb).
Feature extraction and model fitting require local data in `data/raw/` or
`data/proceed/<cohort>/dataset.npz`. Set `LOAD_RESULTS = False` to recompute
and replace saved tables. See the model [README.md](src/neuron_ei/models/README.md)
for run settings and checkpoints.
