"""Exercise model definitions through real searches on small datasets."""

import importlib

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold


def test_logistic_regression_pipeline_and_grid_fit_feature_data():
    from neuron_ei.models import logistic_regression

    features, labels = make_classification(
        n_samples=60, n_features=4, n_redundant=0, random_state=7
    )
    features = pd.DataFrame(features, columns=["width", "slope", "peak", "ratio"])
    pipeline = logistic_regression.build_pipeline(max_iter=2000)
    search = GridSearchCV(
        pipeline,
        logistic_regression.get_param_grid(),
        cv=2,
        scoring="roc_auc",
        error_score="raise",
    ).fit(features, labels)

    assert search.best_estimator_.predict(features).shape == (60,)
    assert search.best_estimator_.named_steps["classifier"].max_iter == 2000
    np.testing.assert_allclose(
        search.best_estimator_.named_steps["scaler"].mean_, features.mean()
    )
    assert "classifier__C" in search.best_params_


def test_training_returns_held_out_scores_and_refits_on_all_data():
    from neuron_ei.models import train_and_evaluate
    from neuron_ei.models.logistic_regression import build_pipeline

    values, labels = make_classification(
        n_samples=60, n_features=4, n_redundant=0, random_state=7
    )
    features = pd.DataFrame(values, columns=["width", "slope", "peak", "ratio"])
    labels = pd.Series(labels)
    pipeline = build_pipeline()
    result = train_and_evaluate(
        features, labels, pipeline, {"classifier__C": [0.1, 1.0]}, cv=(2, 3)
    )

    cv_results = result["cv_results"]
    assert len(cv_results["estimator"]) == 3
    for metric in ("roc_auc", "balanced_accuracy", "average_precision"):
        assert cv_results[f"test_{metric}"].shape == (3,)
        assert np.isfinite(cv_results[f"test_{metric}"]).all()

    splits = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for fold, (train_indices, test_indices) in enumerate(splits.split(features, labels)):
        search = cv_results["estimator"][fold]
        fitted = search.best_estimator_
        scaler = fitted.named_steps["scaler"]
        assert scaler.n_samples_seen_ == 40
        np.testing.assert_allclose(scaler.mean_, features.iloc[train_indices].mean())
        score = roc_auc_score(
            labels.iloc[test_indices], fitted.decision_function(features.iloc[test_indices])
        )
        np.testing.assert_allclose(cv_results["test_roc_auc"][fold], score)
        assert search.best_params_["classifier__C"] in (0.1, 1.0)

    final_model = result["final_model"]
    assert final_model.named_steps["scaler"].n_samples_seen_ == 60
    np.testing.assert_allclose(final_model.named_steps["scaler"].mean_, features.mean())
    assert final_model.named_steps["classifier"].C == result["best_params"]["classifier__C"]
    assert final_model.predict(features).shape == (60,)
    assert not hasattr(pipeline.named_steps["classifier"], "coef_")


@pytest.mark.parametrize(
    "model_name", ["logistic_regression", "decision_tree", "svm", "knn", "xgboost"]
)
def test_model_search_spaces_work_with_the_shared_workflow(model_name):
    from neuron_ei.models import train_and_evaluate

    model = importlib.import_module(f"neuron_ei.models.{model_name}")
    features, labels = make_classification(
        n_samples=60, n_features=4, n_redundant=0, random_state=7
    )
    result = train_and_evaluate(
        features, labels, model.build_pipeline(), model.get_param_grid(), cv=(2, 3)
    )

    assert result["final_model"].predict(features).shape == (60,)
    for metric in ("roc_auc", "balanced_accuracy", "average_precision"):
        scores = result["cv_results"][f"test_{metric}"]
        assert scores.shape == (3,)
        assert np.isfinite(scores).all()
    assert all(search.best_params_ for search in result["cv_results"]["estimator"])


def test_training_keeps_default_fold_counts_and_accepts_scoring_options():
    from neuron_ei.models import train_and_evaluate
    from neuron_ei.models.logistic_regression import build_pipeline

    features, labels = make_classification(
        n_samples=60, n_features=4, n_redundant=0, random_state=7
    )
    result = train_and_evaluate(
        features,
        labels,
        build_pipeline(),
        {"classifier__C": [0.1, 1.0]},
        metrics=("accuracy",),
        scoring="balanced_accuracy",
        random_state=17,
    )

    cv_results = result["cv_results"]
    assert cv_results["test_accuracy"].shape == (5,)
    assert "test_roc_auc" not in cv_results
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)
    for fold, (_, test_indices) in enumerate(splits.split(features, labels)):
        search = cv_results["estimator"][fold]
        assert search.cv.n_splits == 4
        assert search.scoring == "balanced_accuracy"
        expected = accuracy_score(labels[test_indices], search.predict(features[test_indices]))
        np.testing.assert_allclose(cv_results["test_accuracy"][fold], expected)
