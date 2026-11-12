"""K-nearest neighbors pipeline and default hyperparameter search space."""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(**classifier_params) -> Pipeline:
    """Build a fresh pipeline with feature scaling and K-nearest neighbors.

    Args:
        **classifier_params: Options passed to KNeighborsClassifier.

    Returns:
        An unfitted pipeline with steps named scaler and classifier.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(**classifier_params)),
    ])


def get_param_grid() -> dict[str, list]:
    """Return the K-nearest neighbors search space.

    Returns:
        A fresh grid with neighbor counts from 5 through 10 and both
        uniform and distance-based voting weights.
    """
    return {
        "classifier__weights": ["uniform", "distance"],
        "classifier__n_neighbors": list(range(5, 11)),
    }
