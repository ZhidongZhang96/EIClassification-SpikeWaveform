"""Optional inspection of outer-fold models fitted by the shared trainer."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ShapExplanation:
    """Interventional SHAP results on a classifier's positive-class score.

    Attributes:
        values: DataFrame with a `unit_id`, `fold` index, one row per held-out
            neuron and one signed contribution column per input feature.
        base_values: Series with the same index, containing the background mean score.
        fold_importance: DataFrame indexed by `fold` with one column per input
            feature containing mean absolute SHAP values for that fold.
    """

    values: pd.DataFrame
    base_values: pd.Series
    fold_importance: pd.DataFrame


def explain_full_model(
    X: pd.DataFrame,
    *,
    cv_results: dict[str, Any],
    model: Literal["logistic_regression", "svm", "knn", "xgboost"],
    random_state: int = 42,
) -> pd.DataFrame | ShapExplanation:
    """Inspect the supplied feature set's fitted outer models.

    Args:
        X: The feature DataFrame used for fitting, in exactly the same row and
            column order. Its unique index identifies the units in the output.
        cv_results: The `cv_results` entry returned by `train_and_evaluate`.
            Uses these keys:

            - `estimator`: Fitted outer-fold searches in fold order.
            - `indices`: Outer training and test row positions in fold order.
        model: Name of the project model builder used for the fit.
        random_state: Seed for sampling outer training units for the SHAP background.

    Returns:
        For logistic regression, a DataFrame with one row per outer fold and
        one column per feature. Values are log-odds coefficients per training
        standard deviation with the repository's standard scaler. For SVM,
        KNN, and XGBoost, returns held-out SHAP values in units of the SVM
        decision score, KNN positive-class vote share, or XGBoost raw margin,
        respectively. SVM and KNN use exact SHAP enumeration.

    Raises:
        ImportError: If the selected inspection needs SHAP and it is unavailable.
        ValueError: If the model name is unsupported.
    """
    if model not in ("logistic_regression", "svm", "knn", "xgboost"):
        raise ValueError(f"Unsupported inspection model: {model!r}.")

    pipelines = [search.best_estimator_ for search in cv_results["estimator"]]
    if model == "logistic_regression":
        return pd.DataFrame(
            [pipeline.named_steps["classifier"].coef_[0] for pipeline in pipelines],
            index=pd.RangeIndex(1, len(pipelines) + 1, name="fold"),
            columns=X.columns,
        )

    import shap

    rng = np.random.default_rng(random_state)
    values, bases = [], []
    indices = cv_results["indices"]
    folds = zip(indices["train"], indices["test"], pipelines, strict=True)
    for fold, (train, test, pipeline) in enumerate(folds, start=1):
        training = X.iloc[train]
        if len(training) > 100:
            training = training.iloc[rng.choice(len(training), size=100, replace=False)]
        held_out = X.iloc[test]
        if model == "svm":
            explainer = shap.ExactExplainer(pipeline.decision_function, training)
        elif model == "knn":

            def positive_probability(features):
                return pipeline.predict_proba(features)[:, 1]

            explainer = shap.ExactExplainer(positive_probability, training)
        else:
            explainer = shap.TreeExplainer(
                pipeline.named_steps["classifier"],
                data=training,
                feature_perturbation="interventional",
                model_output="raw",
            )
        explanation = explainer(held_out)
        index = pd.MultiIndex.from_arrays(
            [held_out.index, np.repeat(fold, len(held_out))], names=["unit_id", "fold"]
        )
        values.append(pd.DataFrame(explanation.values, index=index, columns=X.columns))
        bases.append(pd.Series(explanation.base_values, index=index, name="base_value"))
    signed = pd.concat(values)
    return ShapExplanation(
        signed, pd.concat(bases), signed.abs().groupby(level="fold").mean()
    )
