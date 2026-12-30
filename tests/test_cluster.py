"""Tests for clustering, BIC selection, and recovery metrics."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cluster import (  # noqa: E402
    cluster_fixed_k,
    recovery_metrics,
    select_k_bic,
    state_population_error,
)


def _three_blobs(seed=0, n=30):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, 0.1, size=(n, 2)) for c in (-3.0, 0.0, 3.0)])


def _labels(n=30):
    return np.repeat([0, 1, 2], n)


def test_select_k_bic_recovers_three_components():
    Z = _three_blobs()
    k, labels, curve = select_k_bic(Z, k_range=range(1, 7), seed=0, n_init=1)
    assert k == 3
    assert len(labels) == len(Z)
    assert min(curve, key=curve.get) == 3
    assert recovery_metrics(_labels(), labels)["ari"] == pytest.approx(1.0)


def test_select_k_bic_rejects_non_finite_input():
    Z = _three_blobs()
    Z[0, 0] = np.nan
    k, labels, curve = select_k_bic(Z)
    assert np.isnan(k)
    assert labels is None
    assert curve == {}


def test_cluster_fixed_k_uses_the_requested_number_of_components():
    Z = _three_blobs()
    labels = cluster_fixed_k(Z, 3, seed=0)
    assert labels is not None
    assert set(np.unique(labels).tolist()) == {0, 1, 2}
    labels_km = cluster_fixed_k(Z, 3, seed=0, method="kmeans")
    assert labels_km is not None and len(labels_km) == len(Z)


def test_cluster_fixed_k_returns_none_for_degenerate_input():
    assert cluster_fixed_k(np.zeros((3, 2)), 3) is None
    Z = _three_blobs()
    Z[0, 0] = np.inf
    assert cluster_fixed_k(Z, 2) is None


def test_recovery_metrics_is_one_for_identical_partitions():
    true = _labels()
    out = recovery_metrics(true, true.copy(), Z=_three_blobs())
    assert out["ari"] == pytest.approx(1.0)
    assert out["nmi"] == pytest.approx(1.0)
    assert np.isfinite(out["silhouette"])


def test_recovery_metrics_permutation_invariant_and_missing_predictions():
    true = _labels()
    permuted = np.choose(true, [2, 0, 1])
    assert recovery_metrics(true, permuted)["ari"] == pytest.approx(1.0)
    missing = recovery_metrics(true, None)
    assert all(np.isnan(v) for v in missing.values())


def test_state_population_error():
    true = [0, 0, 1, 2, 2, 2]
    assert state_population_error(true, true, 3) == pytest.approx(0.0)
    # Predictions that put everything in two equal groups: sorted populations
    # (0.5, 0.5, 0) vs truth (0.5, 1/3, 1/6) -> L1 = 1/3.
    pred = [0, 0, 1, 1, 1, 1]
    assert state_population_error(true, pred, 3) == pytest.approx(1 / 3)
    assert np.isnan(state_population_error(true, None, 3))
