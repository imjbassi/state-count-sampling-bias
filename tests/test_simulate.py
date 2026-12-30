"""Tests for the integrator, reflecting boundaries, nonlinear lift, and datasets."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from potentials import MullerBrown, Prinz1D  # noqa: E402
from simulate import (  # noqa: E402
    NonlinearLift,
    _reflect,
    langevin,
    make_dataset,
)


def test_langevin_shape_is_finite_and_deterministic():
    pot = Prinz1D()
    a = langevin(pot, n_steps=120, seed=0, burn_in=20, stride=2)
    b = langevin(pot, n_steps=120, seed=0, burn_in=20, stride=2)
    c = langevin(pot, n_steps=120, seed=1, burn_in=20, stride=2)
    assert a.shape == (60, 1)
    assert np.all(np.isfinite(a))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_langevin_stays_inside_the_reflecting_domain():
    for pot in (Prinz1D(), MullerBrown()):
        z = langevin(pot, n_steps=400, seed=2, burn_in=0)
        if pot.dim == 1:
            lo, hi = pot.domain
            assert z.min() >= lo and z.max() <= hi
        else:
            for d, (lo, hi) in enumerate(pot.domain):
                assert z[:, d].min() >= lo and z[:, d].max() <= hi


def test_reflect_maps_outside_points_back_inside():
    p = Prinz1D()
    x = np.array([[-1.2], [1.3], [0.0]])
    r = _reflect(p, x.copy())
    np.testing.assert_allclose(r, [[-0.8], [0.7], [0.0]])
    mb = MullerBrown()
    xy = np.array([[-2.0, 2.5], [1.5, -0.6]])
    r2 = _reflect(mb, xy.copy())
    assert -1.7 <= r2[0, 0] <= 1.3 and -0.4 <= r2[0, 1] <= 2.3
    assert -1.7 <= r2[1, 0] <= 1.3 and -0.4 <= r2[1, 1] <= 2.3


def test_nonlinear_lift_is_deterministic_and_smooth():
    lift = NonlinearLift(2, obs_dim=7, seed=4, noise_std=0.0)
    z = np.array([[0.1, 0.2], [0.1, 0.2], [0.3, -0.1]])
    x = lift(z, seed=0)
    assert x.shape == (3, 7)
    np.testing.assert_allclose(x[0], x[1])
    assert not np.allclose(x[0], x[2])
    np.testing.assert_allclose(x, lift(z, seed=0))


def test_make_dataset_shapes_and_budget():
    pot = Prinz1D()
    lift = NonlinearLift(pot.dim, obs_dim=5, seed=0)
    X, labels, latent = make_dataset(pot, lift, n_frames=40, seed=0)
    assert X.shape == (40, 5)
    assert labels.shape == (40,)
    assert latent.shape == (40, 1)
    assert set(labels.tolist()) <= set(range(pot.n_states))
    # Same seed gives the same saved dataset.
    X2, labels2, latent2 = make_dataset(pot, lift, n_frames=40, seed=0)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(labels, labels2)
    np.testing.assert_array_equal(latent, latent2)


def test_make_dataset_splits_budget_across_trajectories():
    pot = Prinz1D()
    lift = NonlinearLift(pot.dim, obs_dim=4, seed=0)
    X, labels, latent = make_dataset(
        pot, lift, n_frames=30, seed=0, n_trajs=3
    )
    assert X.shape == (30, 4)
    assert labels.shape == (30,)
    assert latent.shape == (30, 1)
