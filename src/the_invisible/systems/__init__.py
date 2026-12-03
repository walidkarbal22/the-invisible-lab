"""Benchmark dynamical systems with known ground truth."""

from .base import DynamicalSystem, FeatureKey, FloatArray, GroundTruth
from .damped_oscillator import DampedOscillator
from .duffing import DuffingOscillator
from .lorenz import LorenzSystem
from .lotka_volterra import LotkaVolterra
from .sir import SIRModel

_SYSTEM_TYPES = (DampedOscillator, LotkaVolterra, DuffingOscillator, LorenzSystem, SIRModel)

SYSTEMS: dict[str, type] = {cls.name: cls for cls in _SYSTEM_TYPES}


def get_system(name: str) -> DynamicalSystem:
    """Instantiate a benchmark system by name with default parameters."""
    try:
        return SYSTEMS[name]()
    except KeyError:
        raise ValueError(f"Unknown system {name!r}. Available: {sorted(SYSTEMS)}") from None


__all__ = [
    "DynamicalSystem",
    "FeatureKey",
    "FloatArray",
    "GroundTruth",
    "SYSTEMS",
    "get_system",
    "DampedOscillator",
    "LotkaVolterra",
    "DuffingOscillator",
    "LorenzSystem",
    "SIRModel",
]
