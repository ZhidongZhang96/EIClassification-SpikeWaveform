"""XGBoost classifier pipeline and default hyperparameter search space."""

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def build_pipeline(**classifier_params) -> Pipeline:
    """Build a fresh XGBoost tree pipeline without feature scaling.

    Args:
        **classifier_params: XGBClassifier options. Defaults to tree_method="hist",
            random_state=42, and n_jobs=1; supplied options override these defaults.

    Returns:
        An unfitted pipeline with a single step named classifier.
    """
    classifier_params.setdefault("tree_method", "hist")
    classifier_params.setdefault("random_state", 42)
    classifier_params.setdefault("n_jobs", 1)
    return Pipeline([("classifier", XGBClassifier(**classifier_params))])


def get_param_grid() -> dict[str, list]:
    """Return the XGBoost tree search space.

    Returns:
        A fresh grid of boosting rounds, tree depths, and learning rates.
    """
    return {
        "classifier__n_estimators": [50, 100],
        "classifier__max_depth": [2, 4],
        "classifier__learning_rate": [0.05, 0.1],
    }
