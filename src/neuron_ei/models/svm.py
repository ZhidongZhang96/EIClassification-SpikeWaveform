"""Support-vector classifier pipeline and kernel-specific search spaces."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_pipeline(**classifier_params) -> Pipeline:
    """Build a fresh pipeline with feature scaling and an SVC classifier.

    Args:
        **classifier_params: Options passed to SVC.

    Returns:
        An unfitted pipeline with steps named scaler and classifier.
    """
    classifier_params.setdefault("random_state", 42)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(**classifier_params)),
    ])


def get_param_grid() -> list[dict[str, list]]:
    """Return kernel-specific support-vector classifier search spaces.

    Returns:
        Fresh linear and RBF grids, tuning gamma only for the RBF kernel.
    """
    return [
        {
            "classifier__kernel": ["linear"],
            "classifier__C": [0.1, 1.0, 10.0],
        },
        {
            "classifier__kernel": ["rbf"],
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__gamma": ["scale", 0.01, 0.1],
        },
    ]
