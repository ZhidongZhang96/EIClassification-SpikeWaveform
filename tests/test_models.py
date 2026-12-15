"""Exercise model definitions through real searches on small datasets."""

import importlib

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, permutation_test_score
from sklearn.utils.class_weight import compute_sample_weight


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

    assert result["permutation_results"] == {}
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


@pytest.mark.parametrize(
    ("use_pandas", "n_jobs", "n_repeats"),
    [(False, 1, 1), (True, 2, 3)],
)
def test_permutation_results_match_sklearn_nested_permutation_test(
    use_pandas, n_jobs, n_repeats
):
    from neuron_ei.models import train_and_evaluate
    from neuron_ei.models.logistic_regression import build_pipeline

    features, labels = make_classification(
        n_samples=60, n_features=4, n_redundant=0, random_state=7
    )
    if use_pandas:
        index = np.arange(100, 160)
        features = pd.DataFrame(features, index=index)
        labels = pd.Series(labels, index=index)
    param_grid = {"classifier__C": [0.1, 1.0]}
    result = train_and_evaluate(
        features,
        labels,
        build_pipeline(),
        param_grid,
        cv=(2, 3),
        n_permutations=4,
        n_jobs=n_jobs,
        n_repeats=n_repeats,
        random_state=17,
    )

    assert len(result["repetition_scores"]) == n_repeats
    for metric in ("roc_auc", "balanced_accuracy", "average_precision"):
        search = GridSearchCV(
            build_pipeline(),
            param_grid,
            cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=17),
            scoring="roc_auc",
            error_score="raise",
        )
        observed, shuffled, pvalue = permutation_test_score(
            search,
            features,
            labels,
            cv=RepeatedStratifiedKFold(n_splits=3, n_repeats=n_repeats, random_state=17),
            scoring=metric,
            n_permutations=4,
            random_state=17,
        )
        actual = result["permutation_results"][metric]
        assert actual["permutation_scores"].shape == (4,)
        np.testing.assert_allclose(actual["permutation_scores"], shuffled)
        assert actual["observed_score"] == pytest.approx(observed)
        assert actual["observed_score"] == pytest.approx(
            result["repetition_scores"][metric].mean()
        )
        assert actual["baseline_mean"] == pytest.approx(shuffled.mean())
        assert actual["pvalue"] == pvalue


@pytest.mark.parametrize("n_repeats", [1, 3])
def test_permutations_preserve_inputs_and_only_fit_original_labels_on_all_data(monkeypatch, n_repeats):
    from neuron_ei.models import train_and_evaluate
    from neuron_ei.models.logistic_regression import build_pipeline

    features, labels = make_classification(
        n_samples=60, n_features=4, n_redundant=0, random_state=7
    )
    features_before = features.copy()
    labels_before = labels.copy()
    options = dict(cv=(2, 3), n_repeats=n_repeats, metrics=("accuracy",), scoring="balanced_accuracy")
    param_grid = {"classifier__C": [0.1, 1.0]}
    reference = train_and_evaluate(
        features, labels, build_pipeline(), param_grid, **options
    )

    original_fit = GridSearchCV.fit
    full_data_labels = []

    def record_full_data_fit(search, X, y, **fit_params):
        if len(y) == len(labels):
            full_data_labels.append(np.asarray(y).copy())
        return original_fit(search, X, y, **fit_params)

    monkeypatch.setattr(GridSearchCV, "fit", record_full_data_fit)
    result = train_and_evaluate(
        features, labels, build_pipeline(), param_grid, n_permutations=3, **options
    )

    assert len(full_data_labels) == 1
    np.testing.assert_array_equal(full_data_labels[0], labels_before)
    np.testing.assert_array_equal(features, features_before)
    np.testing.assert_array_equal(labels, labels_before)
    assert result["best_params"] == reference["best_params"]
    assert set(result["permutation_results"]) == {"accuracy"}
    np.testing.assert_allclose(
        result["cv_results"]["test_accuracy"], reference["cv_results"]["test_accuracy"]
    )
    np.testing.assert_allclose(
        result["final_model"].decision_function(features),
        reference["final_model"].decision_function(features),
    )


def test_permutation_pvalue_includes_ties():
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline

    from neuron_ei.models import train_and_evaluate

    features = np.arange(48).reshape(24, 2)
    labels = np.tile([0, 1], 12)
    result = train_and_evaluate(
        features,
        labels,
        Pipeline([("classifier", DummyClassifier(strategy="prior"))]),
        {},
        cv=(2, 3),
        metrics=("balanced_accuracy",),
        scoring="balanced_accuracy",
        n_permutations=3,
    )

    actual = result["permutation_results"]["balanced_accuracy"]
    assert actual["observed_score"] == 0.5
    np.testing.assert_array_equal(actual["permutation_scores"], [0.5, 0.5, 0.5])
    assert actual["baseline_mean"] == 0.5
    assert actual["pvalue"] == 1.0


def test_balanced_weights_use_the_labels_of_each_fit(monkeypatch):
    from sklearn.tree import DecisionTreeClassifier

    from neuron_ei.models import decision_tree, train_and_evaluate

    features = np.arange(31).reshape(-1, 1)
    labels = np.r_[np.zeros(23, dtype=int), np.ones(8, dtype=int)]
    fit = DecisionTreeClassifier.fit
    fits = []

    def check_weights(classifier, X, y, sample_weight=None, **kwargs):
        # Each class should carry half of this fit's total weight.
        assert sample_weight is not None
        np.testing.assert_allclose(
            np.bincount(y, weights=sample_weight), [len(y) / 2, len(y) / 2]
        )
        row_labels = labels[np.asarray(X).ravel()]
        fits.append((len(y), not np.array_equal(y, row_labels)))
        return fit(classifier, X, y, sample_weight=sample_weight, **kwargs)

    monkeypatch.setattr(DecisionTreeClassifier, "fit", check_weights)
    result = train_and_evaluate(
        features,
        pd.Series(labels),
        decision_tree.build_pipeline(),
        {"classifier__max_depth": [1, 2]},
        cv=(2, 3),
        metrics=("roc_auc",),
        balance_classes=True,
        n_permutations=2,
    )

    assert any(size < 20 and shuffled for size, shuffled in fits)
    assert any(size in (20, 21) and shuffled for size, shuffled in fits)
    assert [(size, shuffled) for size, shuffled in fits if size == 31] == [(31, False)]
    assert result["permutation_results"]["roc_auc"]["permutation_scores"].shape == (2,)
    assert result["final_model"].named_steps["classifier"].max_depth in (1, 2)


@pytest.mark.parametrize(
    ("model_name", "options", "grid", "error"),
    [
        ("knn", {}, {}, "sample_weight.*KNeighborsClassifier"),
        ("logistic_regression", {"class_weight": "balanced"}, {}, "class_weight"),
        ("logistic_regression", {}, [{"classifier__class_weight": [None, "balanced"]}], "class_weight"),
        ("xgboost", {"scale_pos_weight": 2}, {}, "scale_pos_weight"),
    ],
)
def test_balanced_weights_reject_unsupported_or_conflicting_options(
    model_name, options, grid, error
):
    from neuron_ei.models import train_and_evaluate

    model = importlib.import_module(f"neuron_ei.models.{model_name}")
    with pytest.raises(ValueError, match=error):
        train_and_evaluate(
            np.zeros((24, 2)),
            np.tile([0, 1], 12),
            model.build_pipeline(**options),
            grid,
            balance_classes=True,
        )


@pytest.mark.parametrize("n_permutations", [-1, 1.5])
def test_training_rejects_invalid_permutation_counts(n_permutations):
    from neuron_ei.models import train_and_evaluate
    from neuron_ei.models.logistic_regression import build_pipeline

    with pytest.raises(ValueError, match="n_permutations"):
        train_and_evaluate(
            np.zeros((24, 2)),
            np.tile([0, 1], 12),
            build_pipeline(),
            {"classifier__C": [1.0]},
            n_permutations=n_permutations,
        )


@pytest.mark.filterwarnings("ignore:The least populated class")
@pytest.mark.filterwarnings("ignore:Only one class is present")
@pytest.mark.parametrize("stage", ["observed", "permuted"])
def test_permutation_test_rejects_undefined_outer_scores(stage):
    from neuron_ei.models import decision_tree, train_and_evaluate
    from neuron_ei.models.training import _permutation_test

    features = np.arange(48).reshape(24, 2)
    labels = np.r_[np.zeros(22, dtype=int), np.ones(2, dtype=int)]
    pipeline = decision_tree.build_pipeline()

    with pytest.raises(ValueError, match="finite.*roc_auc"):
        if stage == "observed":
            train_and_evaluate(
                features,
                labels,
                pipeline,
                {},
                cv=(2, 3),
                scoring="accuracy",
                metrics=("roc_auc",),
                n_permutations=2,
            )
        else:
            search = GridSearchCV(
                pipeline,
                {},
                cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),
                scoring="accuracy",
                error_score="raise",
            )
            _permutation_test(
                features,
                labels,
                search,
                StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                {"roc_auc": 0.5},
                n_permutations=2,
                random_state=42,
            )


def test_feature_sets_and_models_share_outer_folds():
    from sklearn.metrics import balanced_accuracy_score
    from neuron_ei.models import knn, logistic_regression, train_and_evaluate

    values, labels = make_classification(
        n_samples=48, n_features=4, weights=[0.75, 0.25], flip_y=0, random_state=9
    )
    X = pd.DataFrame(values, columns=["width", "slope", "peak", "ratio"])
    X.index = [f"unit-{i}" for i in X.index]
    y = pd.Series(labels, index=X.index)
    feature_sets = [list(X.columns), ["width"], ["peak", "width"]]
    models = [
        (logistic_regression, {"classifier__C": [0.1, 1.0]}, True),
        (knn, {"classifier__n_neighbors": [3, 5]}, False),
    ]
    expected_splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X, y))

    for columns in feature_sets:
        for model, grid, balance_classes in models:
            selected = X[columns]
            result = train_and_evaluate(
                selected, y, model.build_pipeline(), grid, cv=(2, 3),
                metrics=("roc_auc", "balanced_accuracy"), balance_classes=balance_classes,
            )
            cv_results = result["cv_results"]
            assert "runtime_whole_s" not in result
            assert result["runtime_compute_s"] >= result["runtime_fitting_s"] >= 0
            assert result["final_model"].feature_names_in_.tolist() == columns
            assert {key for key in cv_results if key.startswith("test_")} == {
                "test_roc_auc", "test_balanced_accuracy",
            }

            for fold, (expected_train, expected_test) in enumerate(expected_splits):
                train = cv_results["indices"]["train"][fold]
                test = cv_results["indices"]["test"][fold]
                np.testing.assert_array_equal(train, expected_train)
                np.testing.assert_array_equal(test, expected_test)
                fitted = cv_results["estimator"][fold]
                held_out = selected.iloc[test]
                predictions = fitted.predict(held_out)
                assert cv_results["test_balanced_accuracy"][fold] == pytest.approx(
                    balanced_accuracy_score(y.iloc[test], predictions)
                )


def test_inspection_reads_outer_logistic_coefficients():
    from neuron_ei.models import logistic_regression, train_and_evaluate
    from neuron_ei.models.model_inspection import explain_full_model

    values, y = make_classification(n_samples=48, n_features=4, random_state=9)
    X = pd.DataFrame(values, columns=["width", "slope", "peak", "ratio"])
    result = train_and_evaluate(
        X, y, logistic_regression.build_pipeline(), {"classifier__C": [1.0]},
        cv=(2, 3), balance_classes=True,
    )
    cv_results = result["cv_results"]
    coefficients = explain_full_model(X, cv_results=cv_results, model="logistic_regression")

    assert coefficients.columns.tolist() == list(X.columns)
    for fold, search in enumerate(cv_results["estimator"], start=1):
        classifier = search.best_estimator_.named_steps["classifier"]
        np.testing.assert_allclose(coefficients.loc[fold], classifier.coef_[0])


@pytest.mark.parametrize(
    ("model_name", "grid"),
    [
        ("svm", {"classifier__C": [1.0]}),
        ("knn", {"classifier__n_neighbors": [5]}),
        ("xgboost", {"classifier__n_estimators": [10]}),
    ],
)
def test_shap_reconstructs_held_out_scores(model_name, grid):
    pytest.importorskip("shap")
    from neuron_ei.models import train_and_evaluate
    from neuron_ei.models.model_inspection import explain_full_model

    values, y = make_classification(n_samples=48, n_features=4, random_state=12)
    X = pd.DataFrame(
        values, columns=["width", "slope", "peak", "ratio"],
        index=[f"unit-{i}" for i in range(len(y))],
    )
    model = importlib.import_module(f"neuron_ei.models.{model_name}")
    result = train_and_evaluate(
        X, y, model.build_pipeline(), grid, cv=(2, 3), balance_classes=model_name != "knn",
    )
    cv_results = result["cv_results"]
    explanation = explain_full_model(X, cv_results=cv_results, model=model_name)

    assert explanation.values.shape == X.shape
    assert explanation.values.index.get_level_values("unit_id").is_unique
    assert explanation.fold_importance.shape == (3, X.shape[1])
    scores = explanation.values.sum(axis=1) + explanation.base_values
    for fold, (test, fitted) in enumerate(
        zip(cv_results["indices"]["test"], cv_results["estimator"]), start=1,
    ):
        held_out = X.iloc[test]
        if model_name == "xgboost":
            classifier = fitted.best_estimator_.named_steps["classifier"]
            class_scores = classifier.predict(held_out, output_margin=True)
        elif model_name == "svm":
            class_scores = fitted.decision_function(held_out)
        else:
            class_scores = fitted.predict_proba(held_out)[:, 1]
        np.testing.assert_allclose(
            scores.xs(fold, level="fold").loc[held_out.index],
            class_scores,
            rtol=1e-5,
            atol=1e-5,
        )


def test_repeated_cv_scores_are_means_of_complete_matched_partitions():
    from neuron_ei.models import logistic_regression, train_and_evaluate

    X, y = make_classification(n_samples=48, n_features=4, random_state=9)
    options = dict(cv=(2, 3), n_repeats=3, metrics=("roc_auc", "balanced_accuracy"))
    results = [
        train_and_evaluate(features, y, logistic_regression.build_pipeline(), {}, **options)
        for features in (X, X[:, :1])
    ]
    first, second = [result["cv_results"] for result in results]
    for left, right in zip(first["indices"]["test"], second["indices"]["test"], strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(first["outer_fold"], np.tile([1, 2, 3], 3))
    assert not np.array_equal(first["indices"]["test"][0], first["indices"]["test"][3])
    for repeat, scores in results[0]["repetition_scores"].iterrows():
        folds = np.flatnonzero(first["repetition"] == repeat)
        tested = np.concatenate([first["indices"]["test"][i] for i in folds])
        np.testing.assert_array_equal(np.sort(tested), np.arange(len(y)))
        for metric in options["metrics"]:
            assert scores[metric] == pytest.approx(first[f"test_{metric}"][folds].mean())


def test_training_resumes_completed_repetitions_after_interruption(monkeypatch, tmp_path):
    from neuron_ei.models import logistic_regression, training

    X, y = make_classification(n_samples=48, n_features=4, random_state=21)
    options = dict(cv=(2, 3), n_repeats=3, metrics=("roc_auc", "balanced_accuracy"))
    expected = training.train_and_evaluate(
        X, y, logistic_regression.build_pipeline(), {}, **options,
    )
    cross_validate = training.cross_validate
    tested_folds = []

    def interrupt_second_repetition(search, features, labels, *, cv, **kwargs):
        tested_folds.append(cv[0][1])
        if len(tested_folds) == 2:
            raise KeyboardInterrupt
        return cross_validate(search, features, labels, cv=cv, **kwargs)

    monkeypatch.setattr(training, "cross_validate", interrupt_second_repetition)
    checkpoint_options = {**options, "checkpoint_dir": tmp_path}

    def train():
        return training.train_and_evaluate(
            X, y, logistic_regression.build_pipeline(), {}, **checkpoint_options,
        )

    with pytest.raises(KeyboardInterrupt):
        train()
    resumed = train()

    expected_test_folds = expected["cv_results"]["indices"]["test"]
    for actual, fold in zip(tested_folds, (0, 3, 3, 6), strict=True):
        np.testing.assert_array_equal(actual, expected_test_folds[fold])
    pd.testing.assert_frame_equal(resumed["repetition_scores"], expected["repetition_scores"])
    assert len(resumed["cv_results"]["estimator"]) == 9
    np.testing.assert_array_equal(
        resumed["final_model"].predict(X), expected["final_model"].predict(X),
    )

    def unexpected_fit(*args, **kwargs):
        pytest.fail("A completed checkpoint should not rerun a repetition or the final fit")

    monkeypatch.setattr(training, "cross_validate", unexpected_fit)
    monkeypatch.setattr(training.GridSearchCV, "fit", unexpected_fit)
    reloaded = train()
    pd.testing.assert_frame_equal(reloaded["repetition_scores"], resumed["repetition_scores"])
    assert reloaded["runtime_fitting_s"] == resumed["runtime_fitting_s"]
    assert reloaded["runtime_compute_s"] == resumed["runtime_compute_s"]
    assert resumed["runtime_compute_s"] >= resumed["runtime_fitting_s"] > 0


def test_recorded_compute_time_counts_overlapping_jobs_once():
    from neuron_ei.models.training import _recorded_compute_time

    intervals = [(30, 31), (1, 5), (2, 8), (4, 6), (10, 11)]
    assert _recorded_compute_time(intervals) == 9


def test_feature_benchmarks_export_independent_tables(tmp_path, monkeypatch):
    """Run all three benchmark paths on the same small, deterministic cohort."""
    from types import SimpleNamespace
    from neuron_ei.models import benchmark

    X, y = make_classification(
        n_samples=40, n_features=2, n_informative=2, n_redundant=0, random_state=7
    )
    cohort = {
        "unit_id": np.arange(len(y)), "labels": y, "positive_label": 1,
        "regions": np.repeat("NC", len(y)), "source": "fixture",
        "waveforms": X, "original_waveforms": X, "fs_hz": 30_000,
    }
    monkeypatch.setattr(benchmark, "load_proceed_dataset", lambda dataset_id: cohort)
    monkeypatch.setattr(
        benchmark, "WaveformFeatures",
        lambda *args: SimpleNamespace(results=pd.DataFrame(X, columns=["width", "slope"])),
    )
    pipeline, _, weighted = benchmark.default_models()["logistic_regression"]
    for analysis in ("observed", "permutation", "sweep"):
        benchmark.fit_feature_sets(
            "fixture", tmp_path, analysis=analysis, cv=(2, 2), n_repeats=2,
            models={"logistic_regression": (pipeline, {}, weighted)},
            n_permutations=2 if analysis == "permutation" else 0,
            feature_sets={"width": ["width"], "both": None},
        )

    model_dir = tmp_path / "discrimination/model"
    observed = pd.read_csv(model_dir / "observed/single_feature_summary.csv")
    paired = pd.read_csv(model_dir / "permutation/single_feature_summary.csv")
    null = pd.read_csv(model_dir / "permutation/single_feature_permutation_scores.csv")
    sweep = pd.read_csv(tmp_path / "feature_set_sweep/feature_set_summary.csv")
    assert observed["feature_set"].tolist() == ["width"]
    assert observed["n_permutations"].tolist() == [0]
    assert paired["n_permutations"].tolist() == [2]
    assert null["permutation"].tolist() == [1, 2]
    assert sweep["feature_set"].tolist() == ["both"]
    assert sweep["n_features"].tolist() == [2]
    for metric in benchmark.METRICS:
        np.testing.assert_allclose(observed[f"{metric}_mean"], paired[f"{metric}_mean"])
        assert paired.loc[0, f"{metric}_null_q0.025"] == pytest.approx(null[metric].quantile(0.025))
