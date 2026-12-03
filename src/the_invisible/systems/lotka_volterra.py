"""Lotka-Volterra predator-prey model.

    dx/dt = alpha * x - beta * x * y
    dy/dt = delta * x * y - gamma * y

Ground truth is bilinear, so a polynomial library of degree two contains
the true model exactly. Tests recovery of nonlinear interaction terms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import FloatArray, GroundTruth


@dataclass(frozen=True)
class LotkaVolterra:
    alpha: float = 1.1
    beta: float = 0.4
    delta: float = 0.1
    gamma: float = 0.4

    name = "lotka_volterra"
    state_names = ("prey", "predator")

    def rhs(self, t: float, state: FloatArray) -> FloatArray:
        x, y = state
        return np.array(
            [
                self.alpha * x - self.beta * x * y,
                self.delta * x * y - self.gamma * y,
            ]
        )

    def default_initial_conditions(self) -> FloatArray:
        return np.array([1.5, 1.0])

    def ground_truth(self) -> GroundTruth:
        return GroundTruth(
            {
                "prey": {(1, 0): self.alpha, (1, 1): -self.beta},
                "predator": {(1, 1): self.delta, (0, 1): -self.gamma},
            }
        )
