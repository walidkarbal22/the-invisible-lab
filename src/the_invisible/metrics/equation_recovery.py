"""Support recovery metrics (micro-averaged over all equations).

Zero-division convention: precision, recall and F1 are 0.0 when their
denominator is zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..discovery.sindy import DiscoveryResult
from ..systems.base import GroundTruth


@dataclass(frozen=True)
class SupportMetrics:
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int


def equation_recovery_f1(
    discovered: DiscoveryResult, truth: GroundTruth, *, truth_tol: float = 1e-8
) -> SupportMetrics:
    true_dense = truth.to_dense(discovered.state_names, discovered.feature_keys)
    true_support = np.abs(true_dense) > truth_tol
    est = discovered.support
    tp = int(np.sum(est & true_support))
    fp = int(np.sum(est & ~true_support))
    fn = int(np.sum(~est & true_support))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return SupportMetrics(precision, recall, f1, tp, fp, fn)
