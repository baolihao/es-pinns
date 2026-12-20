"""Training-free baseline: bilinear interpolation of the training trajectories."""

from __future__ import annotations

import numpy as np


class BilinearTrajectoryInterpolator:
    """Bilinear interpolation in ``(alpha, t_clear)``, linear in physical time.

    Each training trajectory keeps its own time samples (the data generator
    uses phase-specific grids, which need not form one rectangular time grid).
    No event alignment, physics terms or additional labels are used. Queries
    outside the training domain raise instead of extrapolating.

    ``predict(X)`` takes rows ``(t, alpha, t_clear)`` and returns
    ``(delta, omega)``, like the neural models.
    """

    def __init__(self, x_train, y_train, expected_shape=None):
        x, y = np.asarray(x_train, float), np.asarray(y_train, float)
        if x.ndim != 2 or x.shape[1] != 3 or y.ndim != 2 or len(x) != len(y):
            raise ValueError("Require X=(N,3) [t,alpha,tc] and Y=(N,2*n_gen).")
        if y.shape[1] < 4 or y.shape[1] % 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Training arrays must be finite with delta/omega for >=2 generators.")
        self.alpha = np.unique(x[:, 1])
        self.t_clear = np.unique(x[:, 2])
        self.n_gen = y.shape[1] // 2
        shape = len(self.alpha), len(self.t_clear)
        if min(shape) < 2 or (expected_shape is not None and shape != tuple(expected_shape)):
            raise ValueError(f"Expected training grid {expected_shape}, got {shape}.")
        ia = np.searchsorted(self.alpha, x[:, 1])
        ic = np.searchsorted(self.t_clear, x[:, 2])
        keys = ia * len(self.t_clear) + ic
        order = np.lexsort((x[:, 0], keys))
        unique, starts = np.unique(keys[order], return_index=True)
        if not np.array_equal(unique, np.arange(np.prod(shape))):
            raise ValueError("The training scenario grid is incomplete.")
        self.trajectories = []
        for start, end in zip(starts, np.r_[starts[1:], len(order)]):
            rows = order[start:end]
            t = x[rows, 0]
            if len(t) < 2 or np.any(np.diff(t) <= 0):
                raise ValueError("Each trajectory needs unique, increasing time samples.")
            self.trajectories.append((t.copy(), y[rows].copy()))
        self.t_min = max(t[0] for t, _ in self.trajectories)
        self.t_max = min(t[-1] for t, _ in self.trajectories)

    @staticmethod
    def _weights(axis, values):
        tol = 1e-7 * max(1.0, abs(axis[0]), abs(axis[-1]))
        if np.any(values < axis[0] - tol) or np.any(values > axis[-1] + tol):
            raise ValueError("Interpolation query is outside the training domain.")
        values = np.clip(values, axis[0], axis[-1])
        hi = np.clip(np.searchsorted(axis, values, side="right"), 1, len(axis) - 1)
        lo = hi - 1
        return lo, hi, (values - axis[lo]) / (axis[hi] - axis[lo])

    def predict(self, query):
        q = np.asarray(query, float)
        if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
            raise ValueError("Query must be finite (N,3) [t,alpha,tc].")
        if np.any(q[:, 0] < self.t_min - 1e-9) or np.any(q[:, 0] > self.t_max + 1e-9):
            raise ValueError("Time extrapolation is not allowed.")
        a0, a1, wa = self._weights(self.alpha, q[:, 1])
        c0, c1, wc = self._weights(self.t_clear, q[:, 2])
        out = np.zeros((len(q), 2 * self.n_gen))
        for aa, cc, weight in (
            (a0, c0, (1 - wa) * (1 - wc)), (a0, c1, (1 - wa) * wc),
            (a1, c0, wa * (1 - wc)), (a1, c1, wa * wc),
        ):
            keys = aa * len(self.t_clear) + cc
            for key in np.unique(keys[weight != 0]):
                mask = (keys == key) & (weight != 0)
                t, states = self.trajectories[int(key)]
                values = np.column_stack([np.interp(q[mask, 0], t, states[:, j])
                                          for j in range(states.shape[1])])
                out[mask] += weight[mask, None] * values
        return out[:, :self.n_gen], out[:, self.n_gen:]
