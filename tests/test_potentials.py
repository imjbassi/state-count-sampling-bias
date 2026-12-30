"""Ground-truth basin structure and analytic gradients of the two potentials."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from potentials import MullerBrown, Prinz1D, get_potential  # noqa: E402


@pytest.fixture(scope="module")
def prinz():
    return Prinz1D()


@pytest.fixture(scope="module")
def brown():
    return MullerBrown()


def test_prinz_has_four_wells_separated_by_three_barriers(prinz):
    assert prinz.n_states == 4
    assert len(prinz._boundaries) == 3
    assert np.all(np.diff(prinz._boundaries) > 0)


def test_prinz_basin_labels_are_well_ordered_and_exhaustive(prinz):
    labels = prinz.assign_basin(prinz.grid(n=4001))
    assert set(labels.tolist()) == {0, 1, 2, 3}
    # Labels are monotone in x: each basin is a contiguous interval.
    assert np.all(np.diff(labels) >= 0)


def test_prinz_basin_changes_across_each_barrier(prinz):
    eps = 1e-4
    for edge in prinz._boundaries:
        before = prinz.assign_basin(edge - eps)[0]
        after = prinz.assign_basin(edge + eps)[0]
        assert after == before + 1


def test_muller_brown_has_three_minima_and_assigns_them_distinctly(brown):
    assert brown.n_states == 3
    assert brown._minima.shape == (3, 2)
    assert sorted(brown.assign_basin(brown._minima).tolist()) == [0, 1, 2]


def test_muller_brown_minima_are_stationary_and_lower_than_their_neighbours(brown):
    g = brown.gradient(brown._minima)
    assert np.all(np.abs(g) < 1e-3)
    base = brown.potential(brown._minima)
    for k in range(3):
        nearby = brown._minima[k] + np.array([[0.05, 0.0], [0.0, 0.05], [-0.05, 0.0]])
        assert np.all(brown.potential(nearby).reshape(-1) > base[k])


@pytest.mark.parametrize("name", ["prinz1d", "mueller_brown"])
def test_analytic_gradients_match_central_differences(name):
    pot = get_potential(name)
    rng = np.random.default_rng(0)
    if pot.dim == 1:
        x = np.linspace(-0.9, 0.9, 7).reshape(-1, 1)
    else:
        x = np.column_stack(
            [rng.uniform(-1.5, 1.1, 7), rng.uniform(-0.2, 2.0, 7)]
        )
    h = 1e-6
    fd = np.zeros_like(pot.gradient(x))
    for d in range(pot.dim):
        xp, xm = x.copy(), x.copy()
        xp[:, d] += h
        xm[:, d] -= h
        vp = np.asarray(pot.potential(xp)).reshape(-1)
        vm = np.asarray(pot.potential(xm)).reshape(-1)
        fd[:, d] = (vp - vm) / (2 * h)
    np.testing.assert_allclose(pot.gradient(x), fd, rtol=1e-6, atol=1e-7)


def test_unknown_potential_raises():
    with pytest.raises(KeyError):
        get_potential("not-a-potential")
