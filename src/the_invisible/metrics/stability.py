"""Stability scores derived from bootstrap selection frequency."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..reliability.bootstrap import BootstrapResult
from ..systems.base import FloatArray


def stability_scores(bootstrap: BootstrapResult) -> FloatArray:
    """Selection frequency S_kj in [0, 1], shape (n_states, n_features)."""
    return bootstrap.selection_frequency


def classify_stable_terms(
    bootstrap: BootstrapResult, *, cutoff: float = 0.80
) -> NDArray[np.bool_]:
    """Descriptive cutoff; unrelated to the STLSQ coefficient threshold."""
    return bootstrap.selection_frequency >= cutoff
