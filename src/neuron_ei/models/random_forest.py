"""Random forest pipeline and default hyperparameter search space."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(**classifier_params) -> Pipeline:
    """Build a fresh pipeline with feature scaling and random forest.

    Args:
        **classifier_params: Options passed to KNeighborsClassifier.

    Returns:
        An unfitted pipeline with steps named scaler and classifier.
    """
    classifier_params.setdefault("random_state", 42)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(**classifier_params)),
    ])


def get_param_grid() -> dict[str, list]:
    """Return the random forest neighbors search space.
    """
    return {
        "classifier__n_estimators": [50, 100, 200],
        # "classifier__criterion": ['gini', 'entropy', 'log_loss'],
        "classifier__max_depth": [2, 4, 6],
        "classifier__min_samples_split": [2, 4, 8],
        "classifier__min_samples_leaf": [1, 4, 8],
    }
