"""Coefficient error on physical coefficients over the full library."""
from __future__ import annotations

import numpy as np

from ..discovery.sindy import DiscoveryResult
from ..systems.base import GroundTruth


def coefficient_relative_error(
    discovered: DiscoveryResult, truth: GroundTruth, *, epsilon: float = 1e-12
) -> float:
    """Relative Frobenius error; extra terms contribute to the error."""
    true_dense = truth.to_dense(discovered.state_names, discovered.feature_keys)
    return float(
        np.linalg.norm(discovered.coefficients - true_dense)
        / (np.linalg.norm(true_dense) + epsilon)
    )
