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
    X,
    y,
    logistic_regression.build_pipeline(),
    logistic_regression.get_param_grid(),
)

final_model = result["final_model"]
cv_results = result["cv_results"]
print("ROC AUC:", cv_results["test_roc_auc"].mean())
print("Final parameters:", result["best_params"])
```

Use `decision_tree`, `svm`, `knn`, or `xgboost` in place of `logistic_regression`
to change models. Pass estimator-specific options to `build_pipeline()`, such as
`class_weight="balanced"` for logistic regression or `weights="distance"` for KNN.
Both builders and grid functions return fresh objects. Edit the returned grid to
customize tuning; searched values override the corresponding builder options.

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
- `scoring` selects hyperparameters in the inner CV. `metrics` controls outer-CV
  evaluation and defaults to ROC AUC, balanced accuracy, and average precision.
- Preprocessing is fitted inside each CV training fold. Invalid fitting or
  scoring configurations propagate scikit-learn errors.
- After evaluation, a new search on all supplied samples selects parameters and
  fits the final pipeline. Its training data includes every supplied sample;
  generalization estimates come from the outer-fold scores.

The return value is a dictionary:

| Key | Contents |
| --- | --- |
| `final_model` | Full-data fitted pipeline, ready for prediction |
| `cv_results` | `cross_validate` results: scores, timings, and fitted outer-fold searches under `estimator` |
| `best_params` | Hyperparameters selected by the final full-data search |

Access fold-wise selections with
`[search.best_params_ for search in cv_results["estimator"]]`.
Keep printing, plotting, coefficients, and other model-specific interpretation
in the calling notebook.

## Adding a model

Add a descriptively named module with `build_pipeline(**classifier_params)` and
`get_param_grid()`. Name the final pipeline step `classifier` and use parameter
keys such as `classifier__C`. Include preprocessing in the pipeline whenever it
must be learned from the training data. Exercise the new definition through the
shared workflow in `tests/test_models.py`.

From the repository root, run the focused checks with
`PYTHONPATH=src python -m pytest tests/test_models.py -q`, or run all checks with
`PYTHONPATH=src python -m pytest -q`.
