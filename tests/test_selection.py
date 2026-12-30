"""Tests for the five selection criteria in ``src/selection.py``."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from selection import CRITERIA, all_criteria  # noqa: E402


def _three_blobs(seed=0, n=30):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, 0.1, size=(n, 2)) for c in (-3.0, 0.0, 3.0)])


def test_all_criteria_agree_on_three_well_separated_components():
    Z = _three_blobs()
    selections, labels, curves = all_criteria(
        Z, k_range=range(1, 7), seed=0, n_init=1
    )
    assert set(selections) == set(CRITERIA)
    assert set(curves) == set(CRITERIA)
    for criterion in CRITERIA:
        assert selections[criterion] == 3
    assert len(labels["bic"]) == len(Z)
    assert labels["bic"] is not None
    # The reported curves contain finite values at the selected k.
    assert np.isfinite(curves["bic"][3])
    assert np.isfinite(curves["aic"][3])
    assert np.isfinite(curves["icl"][3])


def test_all_criteria_handles_too_few_points():
    assert all_criteria(np.ones((3, 2))) == ({}, {}, {})


def test_all_criteria_rejects_nan_and_one_dimensional_input():
    bad = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [np.nan, 1.0]])
    assert all_criteria(bad) == ({}, {}, {})
    assert all_criteria(np.zeros(10)) == ({}, {}, {})


def test_all_criteria_never_selects_more_components_than_samples():
    Z = _three_blobs(n=3)
    selections, _, _ = all_criteria(Z, k_range=range(1, 8), seed=0, n_init=1)
    assert all(k < len(Z) for k in selections.values())


def test_criteria_registry_matches_documented_order():
    assert CRITERIA == ["bic", "aic", "icl", "silhouette", "elbow_gap"]
