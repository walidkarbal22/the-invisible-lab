"""Numerical differentiation of noisy trajectories.

Estimating derivatives is one of the biggest risks in equation
discovery: we only observe noisy measurements, and naive finite
differences amplify that noise. CORE V0.1 provides Savitzky-Golay
smoothing/differentiation as the primary method and plain finite
differences as a comparison baseline.

Two rules follow from the noise treatment:

* The feature matrix Theta(X) is built from the *smoothed* state, and
  the derivative is estimated from the same smoothed trajectory, so the
  regression never mixes two different noise treatments.
* Boundary samples, where derivative estimates are least reliable, are
  discarded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import savgol_filter

from ..data.trajectory import Trajectory
from ..systems.base import FloatArray


@dataclass(frozen=True)
class DifferentiationConfig:
    method: Literal["savgol", "finite_difference"] = "savgol"
    window_length: int = 11
    polyorder: int = 3


@dataclass(frozen=True)
class DifferentiatedTrajectory:
    """Smoothed states and estimated derivatives on a common time grid."""

    trajectory_id: str
    t: FloatArray
    x_smooth: FloatArray
    x_dot: FloatArray


def differentiate(
    trajectory: Trajectory, config: DifferentiationConfig | None = None
) -> DifferentiatedTrajectory:
    """Estimate dX/dt and the smoothed state for one trajectory."""
    config = config or DifferentiationConfig()
    t = trajectory.t
    x = trajectory.x

    dt_values = np.diff(t)
    if not np.allclose(dt_values, dt_values[0], rtol=1e-6, atol=1e-12):
        raise ValueError("CORE currently requires uniform sampling")
    dt = float(dt_values[0])

    if config.method == "savgol":
        window = config.window_length
        order = config.polyorder
        if window % 2 == 0:
            raise ValueError("Window length must be odd")
        if order >= window:
            raise ValueError("polyorder must be smaller than window")
        if trajectory.n_samples < window:
            raise ValueError(
                f"Trajectory has {trajectory.n_samples} samples, "
                f"window needs {window}"
            )
        x_smooth = savgol_filter(
            x, window_length=window, polyorder=order, deriv=0, axis=0, mode="interp"
        )
        x_dot = savgol_filter(
            x,
            window_length=window,
            polyorder=order,
            deriv=1,
            delta=dt,
            axis=0,
            mode="interp",
        )
        boundary = (window - 1) // 2
    elif config.method == "finite_difference":
        x_smooth = x.copy()
        x_dot = np.gradient(x, dt, axis=0, edge_order=2)
        boundary = 1
    else:  # pragma: no cover - guarded by Literal type
        raise ValueError(f"Unknown differentiation method {config.method!r}")

    if boundary > 0 and trajectory.n_samples > 2 * boundary:
        sl = slice(boundary, -boundary)
        t, x_smooth, x_dot = t[sl], x_smooth[sl], x_dot[sl]

    return DifferentiatedTrajectory(
        trajectory_id=trajectory.trajectory_id,
        t=np.asarray(t),
        x_smooth=np.asarray(x_smooth),
        x_dot=np.asarray(x_dot),
          )
