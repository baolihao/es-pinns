"""The bilinear baseline reproduces fields that are bilinear in (alpha, t_clear)."""

import numpy as np
import pytest

from es_pinns.models import BilinearTrajectoryInterpolator


def _field(t, alpha, t_clear):
    # Bilinear in (alpha, t_clear) and linear in t: interpolation is exact.
    scale = (1.0 + 2.0 * alpha) * (3.0 - t_clear)
    return np.column_stack([scale * (0.5 + t), -scale * t, 1e-3 * scale * (1 - t), 2e-3 * scale * t])


@pytest.fixture
def interpolator():
    rng = np.random.default_rng(1)
    alphas, t_clears = np.array([0.2, 0.35, 0.7, 0.9]), np.array([0.5, 0.8, 1.4])
    rows = []
    for a in alphas:
        for c in t_clears:
            # Each trajectory has its own, non-uniform time samples.
            t = np.unique(np.r_[0.0, np.sort(rng.uniform(0.0, 2.0, 30)), 2.0])
            rows.append(np.column_stack([t, np.full_like(t, a), np.full_like(t, c)]))
    x = np.vstack(rows)
    return BilinearTrajectoryInterpolator(x, _field(*x.T), expected_shape=(4, 3))


def test_exact_on_bilinear_field(interpolator):
    rng = np.random.default_rng(2)
    q = np.column_stack([rng.uniform(0, 2, 500), rng.uniform(0.2, 0.9, 500), rng.uniform(0.5, 1.4, 500)])
    q = np.vstack([q, [[0.0, 0.2, 0.5], [2.0, 0.9, 1.4], [1.0, 0.35, 0.8]]])   # corners and nodes
    delta, omega = interpolator.predict(q)
    expected = _field(*q.T)
    np.testing.assert_allclose(delta, expected[:, :2], atol=1e-12)
    np.testing.assert_allclose(omega, expected[:, 2:], atol=1e-12)


@pytest.mark.parametrize("query", [[1.0, 0.95, 1.0], [1.0, 0.5, 0.4], [2.5, 0.5, 1.0]])
def test_refuses_to_extrapolate(interpolator, query):
    with pytest.raises(ValueError):
        interpolator.predict(np.array([query]))


def test_rejects_incomplete_grid():
    x = np.array([[0.0, 0.2, 0.5], [1.0, 0.2, 0.5], [0.0, 0.4, 0.5], [1.0, 0.4, 0.5],
                  [0.0, 0.2, 0.8], [1.0, 0.2, 0.8]])
    with pytest.raises(ValueError):
        BilinearTrajectoryInterpolator(x, _field(*x.T))
