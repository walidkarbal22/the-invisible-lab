"""Equation discovery: features, differentiation, sparse regression."""

from .differentiation import (
    DifferentiatedTrajectory,
    DifferentiationConfig,
    differentiate,
)
from .features import PolynomialFeatureLibrary, evaluate_monomials
from .sindy import (
    DiscoveryResult,
    PreparedDataset,
    PreparedTrajectory,
    SINDyConfig,
    SINDyDiscovery,
    ScalingStats,
)

__all__ = [
    "DifferentiatedTrajectory",
    "DifferentiationConfig",
    "differentiate",
    "PolynomialFeatureLibrary",
    "evaluate_monomials",
    "DiscoveryResult",
    "PreparedDataset",
    "PreparedTrajectory",
    "SINDyConfig",
    "SINDyDiscovery",
    "ScalingStats",
]
