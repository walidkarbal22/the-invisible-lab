"""Controlled corruption of observations.

CORE V0.1 implements additive Gaussian measurement noise. For state
channel j the noise is

    eps_ij ~ Normal(0, (eta * std(X_j))^2)

where eta is the relative noise level. Missing observations, outliers
and sensor drift are deliberately separate experiments and are not part
of this first implementation.
"""
from __future__ import annotations

import numpy as np

from .trajectory import Trajectory


def add_measurement_noise(
    trajectory: Trajectory,
    *,
    relative_noise: float,
    rng: np.random.Generator,
) -> Trajectory:
    """Return a noisy copy of a trajectory.

    Noise is scaled per channel so that states of different magnitude
    receive proportionally scaled corruption. Reproducibility is
    controlled entirely through the caller-provided generator.
    """
    if relative_noise < 0:
        raise ValueError("Noise level cannot be negative")

    state_scale = np.std(trajectory.x, axis=0, ddof=1)
    state_scale = np.where(state_scale == 0.0, 1.0, state_scale)
    noise = rng.normal(
        loc=0.0,
        scale=relative_noise * state_scale,
        size=trajectory.x.shape,
    )
    return Trajectory(
        t=trajectory.t.copy(),
        x=trajectory.x + noise,
        state_names=trajectory.state_names,
        trajectory_id=trajectory.trajectory_id,
    )
