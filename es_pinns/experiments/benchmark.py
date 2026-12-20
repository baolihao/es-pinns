"""Benchmark protocol of the IEEE 30-bus restore tables.

This module is the single definition of how the paper scores a model against
the reduced-ODE reference. It is used by the notebooks ``benchmark``,
``ablation`` (through :mod:`es_pinns.experiments.ablation`), ``low_data``
and ``highres_cct`` in ``paper/evaluation/``.

Held-out pairs
    Models are trained on a 51 x 51 grid of severities ``alpha`` and clearing
    times ``t_clear``. Interpolation is scored on the nested 101 x 101 grid
    after removing every training pair (7,600 pairs, :func:`protocol_mask`).

Trajectory and map metrics
    Rotor-angle and speed RMSE pool squared errors over all held-out pairs,
    time samples and generators; the separation error is the mean absolute
    error of the maximum rotor-angle separation (:func:`evaluate_cases`,
    :func:`trajectory_metrics`). The stability map is scored by the mean of
    the stable and unstable class IoU of the sampled smooth margin
    (:func:`stability_map_miou`).

Hard-CCT reference and error
    For each held-out severity (:func:`heldout_severities`, 50 rows), the
    reference CCT is the first root of the hard max-angle margin of a 1 ms
    reduced-ODE trajectory, refined by Brent's method to 0.01 ms
    (:func:`reference_cct`). The model CCT is the first root of its learned
    smooth margin, refined the same way (:func:`learned_cct`). The reported
    error is the mean absolute difference over severities where both roots
    are finite (:func:`cct_error_stats`).
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd

from es_pinns.simulation import run_ode_case
from es_pinns.stability import (
    HighResolutionModelMargin,
    HighResolutionODEMargin,
    refine_first_crossing,
)

# Evaluation grids of the restore benchmark.
DENSE_ALPHA_GRID = np.linspace(0.0, 1.0, 101)
DENSE_T_CLEAR_GRID = np.linspace(0.50, 1.50, 101)
EXTRAP_ALPHA_GRID = np.linspace(1.02, 1.20, 10)

# Root-refined boundary protocol.
HT_REF_S = 1.0e-3          # trajectory sampling of the high-resolution margins
ODE_RTOL = 1.0e-9
ODE_ATOL = 1.0e-11
ROOT_XTOL_S = 1.0e-5       # 0.01 ms clearing-time tolerance
ROOT_RTOL = 1.0e-12
SMOOTH_BETA = 50.0
SMOOTH_ABS_EPS = 1.0e-6


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

def grid_pairs(alpha_grid, tc_grid) -> np.ndarray:
    """All ``(alpha, t_clear)`` pairs of a grid, ``alpha`` varying slowest."""
    alpha_mesh, tc_mesh = np.meshgrid(alpha_grid, tc_grid, indexing="ij")
    return np.column_stack([alpha_mesh.ravel(), tc_mesh.ravel()])


def membership(values, nodes, atol: float = 1e-10) -> np.ndarray:
    """Boolean mask of ``values`` that coincide with one of ``nodes``."""
    values = np.asarray(values, dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    return np.any(
        np.isclose(values[:, None], nodes[None, :], atol=atol, rtol=0.0), axis=1
    )


def heldout_severities(alpha_grid, train_alpha) -> np.ndarray:
    """Severities of ``alpha_grid`` that are not training severities.

    On the 101-point grid these are the 50 rows that enter the hard-CCT MAE.
    """
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    return alpha_grid[~membership(alpha_grid, train_alpha)]


def nested_dense_grid(cfg):
    """Training grid of ``cfg`` and the nested grid with every midpoint added.

    Returns ``(train_alpha, train_tc, dense_alpha, dense_tc)``.
    """
    train_alpha = np.linspace(cfg.alpha_low, cfg.alpha_high, cfg.n_alpha)
    train_tc = np.asarray(cfg.t_clears, dtype=float)
    dense_alpha = np.linspace(
        float(train_alpha[0]), float(train_alpha[-1]), 2 * len(train_alpha) - 1
    )
    dense_tc = np.linspace(
        float(train_tc[0]), float(train_tc[-1]), 2 * len(train_tc) - 1
    )
    return train_alpha, train_tc, dense_alpha, dense_tc


def protocol_mask(frame: pd.DataFrame, protocol: str) -> np.ndarray:
    """Pairs of a case frame that a protocol scores.

    ``main_offgrid`` keeps the held-out pairs, ``matched51`` (or ``matched``)
    the training pairs and ``mild_extrap`` every pair.
    """
    is_training = frame["is_training_pair"].astype(bool).to_numpy()
    if protocol == "main_offgrid":
        return ~is_training
    if protocol in ("matched51", "matched"):
        return is_training
    if protocol == "mild_extrap":
        return np.ones(len(frame), dtype=bool)
    raise ValueError(f"Unknown protocol {protocol!r}")


def margin_matrix(frame: pd.DataFrame, column: str):
    """Pivot a case-frame column to an ``alpha`` x ``t_clear`` matrix.

    Returns ``(alpha_grid, tc_grid, matrix)`` with sorted grids.
    """
    alpha_grid = np.sort(frame["alpha"].unique())
    tc_grid = np.sort(frame["t_clear"].unique())
    matrix = frame.pivot(
        index="alpha", columns="t_clear", values=column
    ).reindex(index=alpha_grid, columns=tc_grid).to_numpy()
    return alpha_grid, tc_grid, matrix


# ---------------------------------------------------------------------------
# Trajectories and margins
# ---------------------------------------------------------------------------

def interpolate_states(t_source, values, t_target) -> np.ndarray:
    """Resample a ``(n_time, n_gen)`` trajectory onto ``t_target``."""
    t_source = np.asarray(t_source, dtype=float)
    values = np.asarray(values, dtype=float)
    t_target = np.asarray(t_target, dtype=float)
    if len(t_source) == len(t_target) and np.allclose(
        t_source, t_target, atol=1e-12, rtol=0.0
    ):
        return values
    return np.column_stack([
        np.interp(t_target, t_source, values[:, index])
        for index in range(values.shape[1])
    ])


def smooth_margin_batch(delta, beta: float = SMOOTH_BETA, eps: float = SMOOTH_ABS_EPS) -> np.ndarray:
    """Sampled smooth margin of a batch of trajectories ``(n_case, n_time, n_gen)``.

    Log-sum-exp over every generator pair and time sample of the smoothed
    absolute angle difference, minus the pi threshold. Negative is stable.
    """
    delta = np.asarray(delta, dtype=float)
    pair_values = []
    for gi in range(delta.shape[2]):
        for gj in range(gi + 1, delta.shape[2]):
            diff = delta[:, :, gi] - delta[:, :, gj]
            pair_values.append(np.sqrt(diff * diff + eps * eps))
    values = np.concatenate(pair_values, axis=1)
    scaled = beta * values
    maximum = np.max(scaled, axis=1, keepdims=True)
    smooth_max = (
        maximum[:, 0] + np.log(np.sum(np.exp(scaled - maximum), axis=1))
    ) / beta
    return smooth_max - np.pi


def ode_reference_states(
    system,
    cfg,
    pairs,
    *,
    beta: float = SMOOTH_BETA,
    eps: float = SMOOTH_ABS_EPS,
    label: str = "",
    progress_every: int = 250,
):
    """Reduced-ODE trajectories of every pair on one fixed ``cfg.dt`` grid.

    A clearing time between two samples makes ``run_ode_case`` insert the
    event, so each trajectory is interpolated back onto the common grid.
    Returns ``(t, delta, omega, margin)``; states are float32 and the smooth
    margin is computed from the stored float32 angles.
    """
    t_ref = np.arange(0.0, float(cfg.t_total) + 0.5 * float(cfg.dt), float(cfg.dt))
    delta_rows, omega_rows = [], []
    start = time.perf_counter()
    for index, (alpha, tc) in enumerate(pairs, 1):
        trajectory = run_ode_case(system, cfg, float(alpha), float(tc))
        delta_rows.append(
            interpolate_states(trajectory.t, trajectory.delta, t_ref).astype(np.float32)
        )
        omega_rows.append(
            interpolate_states(trajectory.t, trajectory.omega, t_ref).astype(np.float32)
        )
        if index == 1 or index % progress_every == 0 or index == len(pairs):
            print(f"[ODE {label}] {index}/{len(pairs)} elapsed={time.perf_counter()-start:.1f}s")
    delta = np.stack(delta_rows)
    omega = np.stack(omega_rows)
    margin = smooth_margin_batch(delta, beta, eps).astype(np.float32)
    return t_ref, delta, omega, margin


def evaluate_cases(
    predict: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    pairs: np.ndarray,
    t_eval: np.ndarray,
    ode_delta: np.ndarray,
    ode_omega: np.ndarray,
    ode_margin: np.ndarray,
    train_alpha,
    train_tc,
    *,
    batch: int = 128,
    beta: float = SMOOTH_BETA,
    eps: float = SMOOTH_ABS_EPS,
    label: str = "",
) -> pd.DataFrame:
    """Per-pair error sums and margins of a model against the ODE reference.

    ``predict(X)`` takes rows ``(t, alpha, t_clear)`` and returns
    ``(delta, omega)``. Each output row stores sums and counts, so any subset
    of pairs can be pooled exactly with :func:`trajectory_metrics`.
    """
    n_time = len(t_eval)
    alpha_train = membership(pairs[:, 0], train_alpha)
    tc_train = membership(pairs[:, 1], train_tc)
    rows = []
    start = time.perf_counter()
    for begin in range(0, len(pairs), int(batch)):
        end = min(begin + int(batch), len(pairs))
        batch_pairs = pairs[begin:end]
        n_case = len(batch_pairs)
        X_query = np.column_stack([
            np.tile(t_eval, n_case),
            np.repeat(batch_pairs[:, 0], n_time),
            np.repeat(batch_pairs[:, 1], n_time),
        ])
        delta_pred, omega_pred = predict(X_query)
        delta_pred = delta_pred.reshape(n_case, n_time, -1)
        omega_pred = omega_pred.reshape(n_case, n_time, -1)
        delta_error = delta_pred - ode_delta[begin:end]
        omega_error = omega_pred - ode_omega[begin:end]
        sep_pred = np.max(delta_pred, axis=2) - np.min(delta_pred, axis=2)
        sep_ref = np.max(ode_delta[begin:end], axis=2) - np.min(ode_delta[begin:end], axis=2)
        model_margin = smooth_margin_batch(delta_pred, beta, eps)
        for offset in range(n_case):
            index = begin + offset
            d_error = delta_error[offset]
            w_error = omega_error[offset]
            sep_abs = np.abs(sep_pred[offset] - sep_ref[offset]) * 180.0 / np.pi
            rows.append({
                "alpha": float(pairs[index, 0]),
                "t_clear": float(pairs[index, 1]),
                "alpha_is_training_node": bool(alpha_train[index]),
                "t_clear_is_training_node": bool(tc_train[index]),
                "is_training_pair": bool(alpha_train[index] and tc_train[index]),
                "delta_sse": float(np.sum(d_error ** 2)),
                "delta_n": int(d_error.size),
                "omega_sse": float(np.sum(w_error ** 2)),
                "omega_n": int(w_error.size),
                "separation_abs_sum_deg": float(np.sum(sep_abs)),
                "separation_n": int(sep_abs.size),
                "model_margin": float(model_margin[offset]),
                "ode_margin": float(ode_margin[index]),
            })
        print(f"[{label}] {end}/{len(pairs)} elapsed={time.perf_counter()-start:.1f}s")
    return pd.DataFrame(rows)


def trajectory_metrics(selected: pd.DataFrame) -> dict:
    """Pooled RMSE and separation MAE over the rows of a case frame."""
    return {
        "delta_rmse_rad": float(np.sqrt(selected["delta_sse"].sum() / selected["delta_n"].sum())),
        "omega_rmse_pu": float(np.sqrt(selected["omega_sse"].sum() / selected["omega_n"].sum())),
        "max_sep_mae_deg": float(
            selected["separation_abs_sum_deg"].sum() / selected["separation_n"].sum()
        ),
    }


def _class_iou(pred, ref, cls) -> float:
    union = np.sum((pred == cls) | (ref == cls))
    return np.nan if union == 0 else float(np.sum((pred == cls) & (ref == cls)) / union)


def stability_map_miou(model_margin, ode_margin) -> float:
    """Mean of stable and unstable class IoU of two sampled margin maps."""
    pred = np.asarray(model_margin) < 0.0
    ref = np.asarray(ode_margin) < 0.0
    ious = [_class_iou(pred, ref, True), _class_iou(pred, ref, False)]
    return float(np.nanmean(ious)) if np.any(np.isfinite(ious)) else np.nan


# ---------------------------------------------------------------------------
# Root-refined critical clearing times
# ---------------------------------------------------------------------------

def reference_cct(
    system,
    cfg,
    alpha: float,
    tc_grid,
    coarse_hard_row,
    coarse_smooth_row=None,
    *,
    h_t: float = HT_REF_S,
    rtol: float = ODE_RTOL,
    atol: float = ODE_ATOL,
    root_xtol: float = ROOT_XTOL_S,
    root_rtol: float = ROOT_RTOL,
    beta: float = SMOOTH_BETA,
    epsilon: float = SMOOTH_ABS_EPS,
) -> dict:
    """Root-refined reduced-ODE CCT of one severity.

    The coarse rows only locate the first stable-to-unstable cell of
    ``tc_grid``; the root itself is found on high-resolution ODE margins. The
    smooth-margin root is added when ``coarse_smooth_row`` is given.
    """
    tc_grid = np.asarray(tc_grid, dtype=float)
    evaluator = HighResolutionODEMargin(
        system=system, cfg=cfg, alpha=float(alpha), h_t=h_t,
        t_clear_max=float(tc_grid[-1]), beta=beta, epsilon=epsilon,
        rtol=rtol, atol=atol,
    )
    result = {}
    kinds = [("hard", evaluator.hard, coarse_hard_row)]
    if coarse_smooth_row is not None:
        kinds.append(("smooth", evaluator.smooth, coarse_smooth_row))
    for kind, margin_fn, coarse_row in kinds:
        cct, status, lo, hi = refine_first_crossing(
            margin_fn, tc_grid, coarse_row, xtol=root_xtol, rtol=root_rtol,
        )
        result.update({
            f"{kind}_cct_s": cct,
            f"{kind}_status": status,
            f"{kind}_bracket_lo_s": lo,
            f"{kind}_bracket_hi_s": hi,
        })
    result["n_post_solves"] = evaluator.n_post_solves
    return result


def learned_cct(
    model,
    cfg,
    alpha: float,
    tc_grid,
    coarse_row,
    *,
    h_t: float = HT_REF_S,
    root_xtol: float = ROOT_XTOL_S,
    root_rtol: float = ROOT_RTOL,
    beta: float = SMOOTH_BETA,
    epsilon: float = SMOOTH_ABS_EPS,
) -> dict:
    """Root-refined CCT of a model's learned smooth margin at one severity."""
    evaluator = HighResolutionModelMargin(
        model=model, cfg=cfg, alpha=float(alpha), h_t=h_t, beta=beta, epsilon=epsilon,
    )
    cct, status, lo, hi = refine_first_crossing(
        evaluator.smooth, tc_grid, coarse_row, xtol=root_xtol, rtol=root_rtol,
    )
    return {
        "cct_s": cct,
        "status": status,
        "bracket_lo_s": lo,
        "bracket_hi_s": hi,
        "n_predictions": evaluator.n_predictions,
    }


def cct_error_stats(cct_pred, cct_ref) -> dict:
    """Absolute CCT error in milliseconds over rows where both CCTs are finite.

    ``coverage`` also counts rows where both boundaries lie beyond the grid
    (both ``+inf``) as agreement.
    """
    pred = np.asarray(cct_pred, dtype=float)
    ref = np.asarray(cct_ref, dtype=float)
    finite = np.isfinite(pred) & np.isfinite(ref)
    both_inf = np.isposinf(pred) & np.isposinf(ref)
    coverage = float(np.mean(finite | both_inf)) if len(pred) else np.nan
    if not np.any(finite):
        return {"mae_ms": np.nan, "p95_ms": np.nan, "max_ms": np.nan,
                "n_valid": 0, "coverage": coverage}
    error = np.abs(pred[finite] - ref[finite]) * 1000.0
    return {
        "mae_ms": float(np.mean(error)),
        "p95_ms": float(np.quantile(error, 0.95)),
        "max_ms": float(np.max(error)),
        "n_valid": int(finite.sum()),
        "coverage": coverage,
    }
