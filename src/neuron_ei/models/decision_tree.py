"""Decision-tree pipeline and default hyperparameter search space."""

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def build_pipeline(**classifier_params) -> Pipeline:
    """Build a fresh decision-tree pipeline without feature scaling.

    Args:
        **classifier_params: DecisionTreeClassifier options. Defaults to
            random_state=42; supplied options override this default.

    Returns:
        An unfitted pipeline with a single step named classifier.
    """
    classifier_params.setdefault("random_state", 42)
    return Pipeline([("classifier", DecisionTreeClassifier(**classifier_params))])


def get_param_grid() -> dict[str, list]:
    """Return the decision-tree search space.

    Returns:
        A fresh grid of candidate tree depths and minimum leaf sizes.
    """
    return {
        "classifier__max_depth": [None, 3, 4, 5, 7, 10],
        "classifier__min_samples_leaf": [1, 2, 5],
    }
