"""SIR epidemic model with a normalized population (S + I + R = 1).

    dS/dt = -beta * S * I
    dI/dt = beta * S * I - gamma * I
    dR/dt = gamma * I

Interpretable parameters and an exact conservation constraint. Because
S + I + R = 1, a constant (bias) feature would be exactly collinear with
the state sum; the CORE feature library therefore excludes it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import FloatArray, GroundTruth


@dataclass(frozen=True)
class SIRModel:
    beta: float = 0.8
    gamma: float = 0.3

    name = "sir"
    state_names = ("S", "I", "R")

    def rhs(self, t: float, state: FloatArray) -> FloatArray:
        s, i, r = state
        infection = self.beta * s * i
        recovery = self.gamma * i
        return np.array([-infection, infection - recovery, recovery])

    def default_initial_conditions(self) -> FloatArray:
        return np.array([0.99, 0.01, 0.0])

    def ground_truth(self) -> GroundTruth:
        return GroundTruth(
            {
                "S": {(1, 1, 0): -self.beta},
                "I": {(1, 1, 0): self.beta, (0, 1, 0): -self.gamma},
                "R": {(0, 1, 0): self.gamma},
            }
        )
