"""Map source annotations to the project's analysis labels and region levels."""

import numpy as np
from numpy.typing import ArrayLike


UNIT_GROUP_FIELDS = ("label_group", "region_area", "region_group")

_LABEL_GROUPS = {
    "Sukman2022": {"PYR": "E", "PV": "I"},
    "ACORN": {"PTN": "E", "INT": "I"},
    "Su2026": {"E": "E", "I": "I"},
    "CellExplorer": {
        "Pyramidal": "E",
        **dict.fromkeys(("PV", "PVVGAT", "VGAT", "Axo_Axonic", "SST", "VIP"), "I"),
    },
}

_REGION_AREAS = {
    "Sukman2022": {"CA1": "Hippocampus", "Neocortex": "Neocortex (unspecified)"},
    "ACORN": {"M1/SMA": "Motor cortex"},
    "Su2026": {"V4": "Visual cortex"},
    "CellExplorer": {
        **dict.fromkeys(("CA1", "CA3", "DG", "HIP", "ProS", "SUB"), "Hippocampus"),
        **dict.fromkeys(("VISal", "VISam", "VISl", "VISp", "VISrl"), "Visual cortex"),
        **dict.fromkeys(("LGd", "LP"), "Visual thalamus"),
        **dict.fromkeys(("APN", "PPT"), "Pretectum"),
        "SCig": "Superior colliculus",
        "MB": "Midbrain (unspecified)",
    },
}

_REGION_GROUPS = {
    "Hippocampus": "Hippocampus",
    "Neocortex (unspecified)": "Neocortex",
    "Motor cortex": "Neocortex",
    "Visual cortex": "Neocortex",
    "Visual thalamus": "Thalamus",
    "Pretectum": "Midbrain",
    "Superior colliculus": "Midbrain",
    "Midbrain (unspecified)": "Midbrain",
    "Unknown": "Unknown",
}


def map_unit_groups(source: str, labels: ArrayLike, regions: ArrayLike) -> dict[str, np.ndarray]:
    """Derive analysis groups from source annotations in unit order.

    Args:
        source: Registered raw source name.
        labels: Source cell labels in unit order.
        regions: Source brain regions in the same unit order.

    Returns:
        Dictionary of string arrays with shape (n_units,). Missing or
        unrecognized annotations map to "Unknown".

        - `label_group`: Excitatory ("E"), inhibitory ("I"), or "Unknown".
        - `region_area`: Intermediate anatomical category.
        - `region_group`: Broad anatomical category.
    """
    label_groups = _LABEL_GROUPS[source]
    region_areas = _REGION_AREAS[source]
    areas = [region_areas.get(region, "Unknown") for region in np.asarray(regions, dtype=str).ravel()]
    return {
        "label_group": np.asarray(
            [label_groups.get(label, "Unknown") for label in np.asarray(labels, dtype=str).ravel()],
            dtype=str,
        ),
        "region_area": np.asarray(areas, dtype=str),
        "region_group": np.asarray([_REGION_GROUPS[area] for area in areas], dtype=str),
    }
