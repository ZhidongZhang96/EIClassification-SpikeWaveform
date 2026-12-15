# Model training and evaluation

This package provides classifier pipelines and one shared nested-CV workflow.
Each model module defines `build_pipeline(**classifier_params)` and
`get_param_grid()`. Training, evaluation, and final fitting live in `training.py`.

| Module | Pipeline | Default search space |
| --- | --- | --- |
| `logistic_regression.py` | StandardScaler, LogisticRegression | 13 C values from 0.001 to 1000 |
| `decision_tree.py` | DecisionTreeClassifier | max_depth and min_samples_leaf |
| `svm.py` | StandardScaler, SVC | Linear and RBF kernels; C, plus gamma for RBF |
| `knn.py` | StandardScaler, KNeighborsClassifier | 5–10 neighbors; uniform and distance weights |
| `xgboost.py` | XGBClassifier | n_estimators, max_depth, and learning_rate |

## Usage

```python
from neuron_ei.models import logistic_regression, train_and_evaluate

result = train_and_evaluate(
    X[["duration_ms"]],
    y,
    logistic_regression.build_pipeline(),
    logistic_regression.get_param_grid(),
    metrics=("roc_auc", "balanced_accuracy"),
    balance_classes=True,
    n_repeats=100,
)

final_model = result["final_model"]
cv_results = result["cv_results"]
print(result["repetition_scores"].agg(["mean", "std"]))
print("Final parameters:", result["best_params"])
```

Use `decision_tree`, `svm`, `knn`, or `xgboost` in place of `logistic_regression`
to change models, or supply your own scikit-learn pipeline and grid. Select any
nonempty set of feature columns before calling the trainer. Use a one-column
DataFrame, as shown above, for a single predictor. Edit the returned grid to
customize tuning. Searched values override the corresponding builder options.

XGBoost additionally requires the [XGBoost package](https://xgboost.readthedocs.io/en/stable/install.html)
in the Python environment running the analysis:

```sh
conda activate ei-classification
python -m pip install 'xgboost>=3.0'
```

On macOS, also install its OpenMP runtime in the same environment:
`conda install -n ei-classification llvm-openmp`.

The XGBoost builder uses histogram-based trees, seed 42, and one worker by
default. Its grid tunes the number of boosting rounds without early stopping.
For KNN, keep the largest neighbor count no greater than the smallest inner-CV
training fold; reduce the grid when working with very small datasets.

## Training contract

`train_and_evaluate(X, y, pipeline, param_grid, *, cv=(4, 5), metrics=...,
scoring="roc_auc", random_state=42)` accepts numeric feature rows and class labels.
For the default metrics, encode the positive class as `1` and the negative class
as `0`, as in the notebook's PTN-versus-other example.

- `cv` specifies inner and outer fold counts, respectively. Both splitters use
  shuffled stratified folds. `random_state` controls these splitters; estimator
  randomness is configured separately in each model's builder.
- `n_repeats` defaults to 1. Each repetition tests each unit once and tunes
  on every outer training fold. The final full-data search runs once.
- `scoring` selects hyperparameters in the inner CV. `metrics` controls outer-CV
  evaluation and defaults to ROC AUC, balanced accuracy, and average precision.
- Preprocessing is fitted inside each CV training fold. With
  `balance_classes=True`, each classifier fit computes balanced sample weights
  from its own training labels. The classifier must support `sample_weight`.
  Use `balance_classes=False` with KNN.
- After evaluation, a new search on all supplied samples selects parameters and
  fits the final pipeline. Its training data includes every supplied sample;
  generalization estimates come from the outer-fold scores.

The return value is a dictionary:

| Key | Contents |
| --- | --- |
| `final_model` | Full-data fitted pipeline, ready for prediction |
| `cv_results` | Outer-fold scores and timings, fitted searches under `estimator`, and positional row arrays under `indices["train"]` and `indices["test"]` |
| `repetition_scores` | One mean outer-fold score per repetition and metric |
| `best_params` | Hyperparameters selected by the final full-data search |
| `runtime_fitting_s` | Wall-clock seconds for the final full-data search and refit |
| `runtime_compute_s` | Wall-clock seconds recorded for completed observed CV, permutations, and final fit, including checkpoints |
| `permutation_results` | Global permutation scores and empirical p-value per metric |

Access fold-wise selections with
`[search.best_params_ for search in cv_results["estimator"]]`.
Keep row order, labels, fold counts, and an integer seed fixed to match both
CV levels across feature sets or models.

Set `n_repeats` for the observed outer CV and `n_permutations` for the
dataset-wide label permutation test. Every draw uses one relabeled dataset
and the full `n_repeats` outer CV procedure. The p-value compares the observed
mean outer score with the permutation means. Use `n_jobs` for parallel workers
and `permutation_cache_dir` to reuse completed permutation draws. Supply
`checkpoint_dir` and a fixed seed to also reuse completed observed CV
repetitions and the final full-data fit. `runtime_compute_s` uses the original
timing of each completed job, counting overlapping permutation jobs once.
It excludes gaps between jobs and unfinished work. `runtime_fitting_s` retains
the original final fit time on a resumed run.

## Adding a model

Add a descriptively named module with `build_pipeline(**classifier_params)` and
`get_param_grid()`. Name the final pipeline step `classifier` and use parameter
keys such as `classifier__C`. Include preprocessing in the pipeline whenever it
must be learned from the training data. Exercise the new definition through the
shared workflow in `tests/test_models.py`.

From the repository root, run the focused checks with
`PYTHONPATH=src python -m pytest tests/test_models.py -q`, or run all checks with
`PYTHONPATH=src python -m pytest -q`.

## Waveform feature-set comparison

Use the `ei-classification` kernel. Both benchmarks default to reading saved
tables for M1-NC, M2-NC, R1-NC and R1-HC. Edit `DATASETS` to select cohorts.
Set `SAVE_FIG = False` for inline plots only. To fit or resume, set
`LOAD_RESULTS = False`. Fitting replaces the selected analysis tables.

| Notebook | Analysis | Results under `out/<dataset>/` |
| --- | --- | --- |
| [model_single_feature.ipynb](../../notebooks/model_single_feature.ipynb) | `RUN_SINGLE_FEATURES` runs observed CV | `discrimination/model/observed/` |
| [model_single_feature.ipynb](../../notebooks/model_single_feature.ipynb) | `RUN_SINGLE_FEATURE_PERMUTATIONS` runs the permutation test independently | `discrimination/model/permutation/` |
| [model_feature_sweep.ipynb](../../notebooks/model_feature_sweep.ipynb) | Fit or load subsets and compute Shapley contributions | `feature_set_sweep/` |

[model_feature_frontier.ipynb](../../notebooks/model_feature_frontier.ipynb)
combines observed and sweep summaries to compare performance against subset size.
The benchmarks share [benchmark.py](benchmark.py) for feature selection, fitting
and CSV export. Each new fit starts from `data/proceed/<dataset>/dataset.npz`.

The default settings use 50 observed repetitions and 100 draws when
permutation tests are enabled. With `SWEEP_MIN_FEATURES = 2`, the sweep
fits pairs and larger sets. Its plots include available saved observed
single-feature scores for the same cohort. The heatmap uses whatever subsets
are available, and Shapley values require every nonempty subset for a model.
Load mode also supports older single-feature exports directly under
`discrimination/model/`.

`SWEEP_N_JOBS` defaults to up to eight workers. Each worker fits all models
for one feature set, and results are collected in feature-set order. Set
`SWEEP_N_JOBS = 1` for serial sweeps. `N_JOBS` controls parallel permutation
draws.

To resume an interrupted fit, rerun with `LOAD_RESULTS = False` and the same
settings. The notebook saves completed observed repetitions and final fits in
`.fit_cache/` under `out/<DATASET>/`, shared by single-feature analyses and
feature-set sweeps. Completed permutation draws are saved in
`discrimination/model/.null_cache/`.

Feature extraction saves `waveform_features.csv`, `n_obs.csv`,
`run_metadata.json`, and `distribution.svg` at the dataset output root.
Association tables and figures use `association/`; U-test tables and
figures use `discrimination/`. Existing `bp/` backups retain their original layout.

For plots from a saved single-feature evaluation, pass `single_feature_repetition_scores.csv` to
`plot_single_feature_scores` in [plot.py](../features/plot.py). Each plot
shows the overall mean as a diamond with horizontal bars spanning ±1 sample SD.
The summary uses the sample SD across repetition means to describe split sensitivity.

```python
import pandas as pd
from neuron_ei.features.plot import plot_single_feature_scores

scores = pd.read_csv(
    "out/M1-NC/discrimination/model/observed/single_feature_repetition_scores.csv"
)
fig, ax = plot_single_feature_scores(
    scores, metric="balanced_accuracy", dataset_name="M1-NC"
)
```

For optional inspection, [model_inspection.py](model_inspection.py) provides
`explain_full_model(X, cv_results=result["cv_results"], model="logistic_regression")`.
Pass the exact fitted feature DataFrame in its original row and column order.
The helper reads logistic coefficients or computes held-out SHAP values for
SVM, KNN, and XGBoost. These three models require the optional SHAP package.
