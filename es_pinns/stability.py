"""Stability margins and critical clearing times.

Hard max-angle and smooth (log-sum-exp) rotor-angle margins, CCT extraction
on grids and by root refinement, autograd margin sensitivities, and
high-resolution margin evaluators for reduced-ODE and learned boundaries,
and :func:`clearing_boundary`, the differentiable CCT boundary of a trained
model with its slope.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import logsumexp

from es_pinns.faults import FaultConfig, build_fault_dynamics, build_post_fault_y_red
from es_pinns.simulation import (
    TrajectoryResult,
    swing_rhs,
)


class StabilityCriterion(Protocol):
    name: str

    def __call__(self, traj: TrajectoryResult, system=None) -> bool:
        ...


@dataclass
class MaxAngleDiffCriterion:
    """Stable if all pairwise rotor-angle separations stay below a threshold."""

    threshold_deg: float = 180.0
    name: str = "max_angle_diff"

    def __call__(self, traj: TrajectoryResult, system=None) -> bool:
        threshold_rad = np.deg2rad(self.threshold_deg)
        delta = traj.delta
        max_diff = 0.0
        for gi in range(delta.shape[1]):
            for gj in range(gi + 1, delta.shape[1]):
                diff = np.max(np.abs(delta[:, gi] - delta[:, gj]))
                max_diff = max(max_diff, float(diff))
        return max_diff < threshold_rad


def _numpy_logsumexp(values: np.ndarray) -> float:
    """Small local logsumexp to avoid adding a scipy dependency here."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("-inf")
    max_value = float(np.max(values))
    return max_value + float(np.log(np.sum(np.exp(values - max_value))))


def smooth_angle_margin_from_delta(
    delta: np.ndarray,
    *,
    threshold_deg: float = 180.0,
    beta: float = 50.0,
    smooth_abs_eps: float = 1e-6,
) -> float:
    """
    Smooth stability margin based on maximum pairwise rotor-angle separation.

    The returned value approximates

        max_{t,i<j} |delta_i(t) - delta_j(t)| - threshold.

    Negative values mean stable under the angle-separation criterion; zero is
    the smooth CCT boundary. ``beta`` controls the log-sum-exp sharpness.
    """
    if beta <= 0.0:
        raise ValueError("beta must be positive.")

    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 2:
        raise ValueError("delta must have shape (n_time, n_gen).")
    if delta.shape[1] < 2:
        return -float(np.deg2rad(threshold_deg))

    pair_values = []
    for gi in range(delta.shape[1]):
        for gj in range(gi + 1, delta.shape[1]):
            diff = delta[:, gi] - delta[:, gj]
            pair_values.append(np.sqrt(diff * diff + smooth_abs_eps * smooth_abs_eps))

    values = np.concatenate(pair_values)
    smooth_max = _numpy_logsumexp(beta * values) / beta
    return float(smooth_max - np.deg2rad(threshold_deg))


def smooth_angle_margin(
    traj: TrajectoryResult,
    *,
    threshold_deg: float = 180.0,
    beta: float = 50.0,
    smooth_abs_eps: float = 1e-6,
) -> float:
    """Return the smooth angle-separation margin for a trajectory."""
    return smooth_angle_margin_from_delta(
        traj.delta,
        threshold_deg=threshold_deg,
        beta=beta,
        smooth_abs_eps=smooth_abs_eps,
    )


def _call_criterion(
    criterion: StabilityCriterion | Callable,
    traj: TrajectoryResult,
    *,
    system=None,
) -> bool:
    """Call built-in or user-provided criteria with a forgiving signature."""
    try:
        return bool(criterion(traj, system=system))
    except TypeError:
        return bool(criterion(traj))


def _default_alpha_grid(cfg: FaultConfig) -> np.ndarray:
    return np.linspace(cfg.alpha_low, cfg.alpha_high, 200)


def _default_tc_grid(cfg: FaultConfig) -> np.ndarray:
    hi = cfg.t_total - 0.1
    lo = cfg.t_fault + cfg.dt
    if cfg.uses_t_clear_sweep:
        lo = min(cfg.t_clears)
        hi = max(cfg.t_clears)
    return np.linspace(lo, hi, 100)


def compute_stability_map(
    runner: Callable[[float, float], TrajectoryResult],
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    criterion: StabilityCriterion | Callable,
    *,
    system=None,
    verbose: bool = True,
    label: str = "CCT",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute a stability map and grid-resolved CCT curve.

    The reported CCT is the largest stable clearing time preceding the first
    unstable grid point. Fully stable rows are right-censored at
    ``tc_grid[-1]``; rows already unstable at ``tc_grid[0]`` are left-censored
    at ``tc_grid[0]``. This assumes stability is monotone with clearing time
    within the grid.
    """
    stability_map = np.ones((len(alpha_grid), len(tc_grid)), dtype=bool)
    cct = np.full(len(alpha_grid), np.nan)

    if verbose:
        print(
            f"[{label}] Computing stability map: "
            f"{len(alpha_grid)} alphas x {len(tc_grid)} t_clears ..."
        )

    for i, alpha in enumerate(alpha_grid):
        for j, tc in enumerate(tc_grid):
            traj = runner(float(alpha), float(tc))
            stability_map[i, j] = _call_criterion(
                criterion, traj, system=system)

        unstable_idx = np.where(~stability_map[i, :])[0]
        if len(unstable_idx) == 0:
            cct[i] = tc_grid[-1]
        elif unstable_idx[0] == 0:
            cct[i] = tc_grid[0]
        else:
            cct[i] = tc_grid[unstable_idx[0] - 1]

        if verbose and (i + 1) % 50 == 0:
            print(
                f"  [{i + 1}/{len(alpha_grid)}] "
                f"alpha={alpha:.3f}  CCT={cct[i]:.3f}s"
            )

    if verbose:
        print(f"[{label}] Done.")
    return cct, stability_map


def cct_from_margin_map(
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    margin_map: np.ndarray,
    *,
    fully_stable_value: float = np.inf,
    fully_unstable_value: float = np.nan,
) -> np.ndarray:
    """
    Extract a smooth CCT curve from a margin heatmap.

    ``margin_map[i, j] < 0`` is stable and ``>= 0`` is unstable.  For each
    ``alpha`` row, the CCT is the **first stable -> unstable transition** in
    ``t_clear``: the largest ``t_c`` for which the system is still stable in
    the initial stable basin, before the first loss of stability.

    Robustness notes (the previous implementation made several silent
    mistakes):

    * If the row starts in the unstable region (``margin[0] >= 0``), there is
      no stable basin at all -> return ``fully_unstable_value`` (default NaN),
      not ``tc_grid[0]``.
    * If the row is entirely stable, return ``fully_stable_value`` (default
      ``+inf``) so downstream metrics can distinguish "CCT exceeds the grid"
      from "CCT happens to equal ``tc_grid[-1]``".
    * Rows containing NaNs are treated as missing -> return NaN.
    * Only the **first** stable -> unstable transition is reported.  If the
      system re-stabilizes later (multi-crossing row), the later crossings
      are intentionally ignored, matching the classical CCT definition.
    * Linear interpolation uses ``m0 < 0 <= m1``; the degenerate ``m0 == m1``
      case falls back to the midpoint of the bracketing cell.
    """
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    tc_grid = np.asarray(tc_grid, dtype=float)
    margin_map = np.asarray(margin_map, dtype=float)
    if margin_map.shape != (len(alpha_grid), len(tc_grid)):
        raise ValueError(
            "margin_map must have shape (len(alpha_grid), len(tc_grid)).")
    if len(tc_grid) < 2:
        raise ValueError("tc_grid must have at least 2 samples.")

    cct = np.full(len(alpha_grid), np.nan, dtype=float)
    for i in range(len(alpha_grid)):
        row = margin_map[i]

        # Missing data -> NaN; do not silently interpolate over it.
        if not np.all(np.isfinite(row)):
            cct[i] = np.nan
            continue

        # Find the first stable -> unstable transition:
        #   stable cell  : row[k] < 0
        #   unstable cell: row[k] >= 0
        stable = row < 0.0
        # transitions at index k+1 where stable[k] and not stable[k+1]
        transitions = np.where(stable[:-1] & (~stable[1:]))[0]

        if len(transitions) == 0:
            # No transition at all: either fully stable or fully unstable.
            if stable.all():
                cct[i] = fully_stable_value
            else:
                # row[0] is already unstable -> no stable basin on this row.
                cct[i] = fully_unstable_value
            continue

        j = int(transitions[0])           # last stable index
        t0, t1 = tc_grid[j], tc_grid[j + 1]
        m0, m1 = row[j], row[j + 1]       # m0 < 0, m1 >= 0 by construction
        denom = m1 - m0
        if abs(denom) < 1e-12:
            # Degenerate cell; fall back to midpoint rather than snapping to t1.
            cct[i] = 0.5 * (t0 + t1)
        else:
            cct[i] = t0 + (0.0 - m0) * (t1 - t0) / denom
    return cct


def right_censor_cct_from_margin(
    cct: np.ndarray,
    margin_map: np.ndarray,
    tc_grid: np.ndarray,
) -> np.ndarray:
    """Convert smooth-margin CCTs to the paper's finite sweep convention.

    Interior zero crossings are unchanged. Rows that remain stable over the
    entire sweep are right-censored at ``tc_grid[-1]``; rows already unstable
    at the first clearing time are left-censored at ``tc_grid[0]``. Rows with
    non-finite margin values remain NaN.
    """
    values = np.asarray(cct, dtype=float).copy()
    margin = np.asarray(margin_map, dtype=float)
    grid = np.asarray(tc_grid, dtype=float)
    if margin.shape != (len(values), len(grid)):
        raise ValueError(
            "margin_map must have shape (len(cct), len(tc_grid))."
        )

    finite_rows = np.all(np.isfinite(margin), axis=1)
    fully_stable = finite_rows & np.all(margin < 0.0, axis=1)
    fully_unstable = finite_rows & np.all(margin >= 0.0, axis=1)
    values[fully_stable] = grid[-1]
    values[fully_unstable] = grid[0]
    values[~finite_rows] = np.nan
    return values


def compute_smooth_margin_map(
    runner: Callable[[float, float], TrajectoryResult],
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    *,
    threshold_deg: float = 180.0,
    beta: float = 50.0,
    smooth_abs_eps: float = 1e-6,
    verbose: bool = True,
    label: str = "SMOOTH-MARGIN",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute a smooth stability-margin heatmap and its CCT contour.

    Returns ``(cct, margin_map)`` where the zero contour of ``margin_map`` is
    the smooth CCT boundary.
    """
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    tc_grid = np.asarray(tc_grid, dtype=float)
    margin_map = np.zeros((len(alpha_grid), len(tc_grid)), dtype=float)

    if verbose:
        print(
            f"[{label}] Computing smooth margin map: "
            f"{len(alpha_grid)} alphas x {len(tc_grid)} t_clears ..."
        )

    for i, alpha in enumerate(alpha_grid):
        for j, tc in enumerate(tc_grid):
            traj = runner(float(alpha), float(tc))
            margin_map[i, j] = smooth_angle_margin(
                traj,
                threshold_deg=threshold_deg,
                beta=beta,
                smooth_abs_eps=smooth_abs_eps,
            )

        if verbose and (i + 1) % 50 == 0:
            print(f"  [{i + 1}/{len(alpha_grid)}] alpha={alpha:.3f}")

    cct = cct_from_margin_map(alpha_grid, tc_grid, margin_map)
    if verbose:
        print(f"[{label}] Done.")
    return cct, margin_map


def _torch_smooth_angle_margin_from_delta(
    delta: torch.Tensor,
    *,
    threshold_rad: float,
    beta: float,
    smooth_abs_eps: float,
) -> torch.Tensor:
    if beta <= 0.0:
        raise ValueError("beta must be positive.")
    if delta.ndim != 2:
        raise ValueError("delta must have shape (n_time, n_gen).")
    if delta.shape[1] < 2:
        return delta.new_tensor(-threshold_rad)

    values = []
    for gi in range(delta.shape[1]):
        for gj in range(gi + 1, delta.shape[1]):
            diff = delta[:, gi] - delta[:, gj]
            values.append(torch.sqrt(diff * diff + smooth_abs_eps * smooth_abs_eps))
    stacked = torch.cat(values, dim=0)
    smooth_max = torch.logsumexp(beta * stacked, dim=0) / beta
    return smooth_max - delta.new_tensor(threshold_rad)


def _time_grid_for_cfg(cfg: FaultConfig) -> np.ndarray:
    n = int(round(cfg.t_total / cfg.dt)) + 1
    return np.linspace(0.0, cfg.t_total, n)


def _rebuild_model_ic_cache(model) -> None:
    if hasattr(model, "_rebuild_ic_cache_nograd"):
        model._rebuild_ic_cache_nograd()
    elif hasattr(model, "_rebuild_ic_cache"):
        model._rebuild_ic_cache()


def _model_delta_autograd(
    model,
    cfg: FaultConfig,
    alpha: torch.Tensor,
    t_clear: torch.Tensor,
    t_eval: np.ndarray,
) -> torch.Tensor:
    device = getattr(model, "device", torch.device("cpu"))
    try:
        model_dtype = next(model.parameters()).dtype
    except (AttributeError, StopIteration):
        model_dtype = torch.float32
    t_tensor = torch.tensor(t_eval, dtype=model_dtype, device=device)
    alpha = alpha.to(dtype=model_dtype, device=device)
    t_clear = t_clear.to(dtype=model_dtype, device=device)
    if cfg.uses_t_clear_sweep:
        X = torch.stack([
            t_tensor,
            alpha.expand_as(t_tensor),
            t_clear.expand_as(t_tensor),
        ], dim=1)
    else:
        X = torch.stack([
            t_tensor,
            alpha.expand_as(t_tensor),
        ], dim=1)

    if hasattr(model, "fault_types"):
        delta, _omega = model.NN_eval(X, cfg.fault_type)
    else:
        delta, _omega = model.NN_eval(X, tbl_idx=None)
    return delta


def compute_smooth_margin_sensitivity(
    model,
    cfg: FaultConfig,
    alpha_grid: Optional[np.ndarray] = None,
    tc_grid: Optional[np.ndarray] = None,
    threshold_deg: float = 180.0,
    beta: float = 50.0,
    smooth_abs_eps: float = 1e-6,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute smooth margin, CCT contour, and autograd sensitivity fields.

    Returns ``(alpha_grid, cct, margin_map, dM_dalpha, dM_dtclear, tc_grid)``.
    The sensitivities are evaluated directly through the trained PINN/MoE
    surrogate with respect to scalar ``alpha`` and ``t_clear`` inputs.
    """
    if not cfg.uses_t_clear_sweep:
        raise ValueError(
            "compute_smooth_margin_sensitivity requires a t_clear-sweep model.")

    if alpha_grid is None:
        alpha_grid = _default_alpha_grid(cfg)
    if tc_grid is None:
        tc_grid = _default_tc_grid(cfg)
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    tc_grid = np.asarray(tc_grid, dtype=float)
    t_eval = _time_grid_for_cfg(cfg)

    margin_map = np.zeros((len(alpha_grid), len(tc_grid)), dtype=float)
    dmargin_dalpha = np.zeros_like(margin_map)
    dmargin_dtclear = np.zeros_like(margin_map)
    threshold_rad = float(np.deg2rad(threshold_deg))

    was_training = model.training if hasattr(model, "training") else False
    if hasattr(model, "eval"):
        model.eval()
    try:
        _rebuild_model_ic_cache(model)
        device = getattr(model, "device", torch.device("cpu"))

        if verbose:
            print(
                "[SMOOTH-SENS] Computing margin and sensitivities: "
                f"{len(alpha_grid)} alphas x {len(tc_grid)} t_clears ..."
            )

        for i, alpha_value in enumerate(alpha_grid):
            for j, tc_value in enumerate(tc_grid):
                alpha = torch.tensor(
                    float(alpha_value),
                    dtype=torch.float32,
                    device=device,
                    requires_grad=True,
                )
                t_clear = torch.tensor(
                    float(tc_value),
                    dtype=torch.float32,
                    device=device,
                    requires_grad=True,
                )
                delta = _model_delta_autograd(model, cfg, alpha, t_clear, t_eval)
                margin = _torch_smooth_angle_margin_from_delta(
                    delta,
                    threshold_rad=threshold_rad,
                    beta=beta,
                    smooth_abs_eps=smooth_abs_eps,
                )
                grad_alpha, grad_tc = torch.autograd.grad(
                    margin,
                    (alpha, t_clear),
                    allow_unused=True,
                    retain_graph=False,
                )
                margin_map[i, j] = float(margin.detach().cpu())
                dmargin_dalpha[i, j] = (
                    np.nan if grad_alpha is None else float(grad_alpha.detach().cpu())
                )
                dmargin_dtclear[i, j] = (
                    np.nan if grad_tc is None else float(grad_tc.detach().cpu())
                )

            if verbose and (i + 1) % 50 == 0:
                print(f"  [{i + 1}/{len(alpha_grid)}] alpha={alpha_value:.3f}")
    finally:
        if hasattr(model, "train"):
            model.train(was_training)

    cct = cct_from_margin_map(alpha_grid, tc_grid, margin_map)
    if verbose:
        print("[SMOOTH-SENS] Done.")
    return alpha_grid, cct, margin_map, dmargin_dalpha, dmargin_dtclear, tc_grid


def fixed_time_grid(t_total: float, h_t: float) -> np.ndarray:
    """Return a uniform grid that includes both zero and ``t_total``."""
    n_time = int(round(float(t_total) / float(h_t))) + 1
    return np.linspace(0.0, float(t_total), n_time)


def hard_and_smooth_margin(
    delta: np.ndarray,
    *,
    beta: float = 50.0,
    epsilon: float = 1.0e-6,
    angle_threshold: float = np.pi,
) -> tuple[float, float]:
    """Compute hard and sampled-smooth pairwise-separation margins."""
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 2:
        raise ValueError(f"delta must have shape (n_time, n_gen), got {delta.shape}.")

    hard_separation = float(np.max(np.max(delta, axis=1) - np.min(delta, axis=1)))
    smooth_values = []
    for i in range(delta.shape[1]):
        for j in range(i + 1, delta.shape[1]):
            difference = delta[:, i] - delta[:, j]
            smooth_values.append(np.sqrt(difference * difference + epsilon * epsilon))
    if not smooth_values:
        raise ValueError("At least two generators are required for a separation margin.")
    smooth_values = np.concatenate(smooth_values)
    smooth_separation = float(logsumexp(beta * smooth_values) / beta)
    return (
        hard_separation - float(angle_threshold),
        smooth_separation - float(angle_threshold),
    )


def learned_smooth_margin_derivatives(
    model,
    cfg,
    alpha: float,
    t_clear: float,
    *,
    h_t: float = 1.0e-3,
    beta: float = 50.0,
    epsilon: float = 1.0e-6,
    angle_threshold: float = np.pi,
) -> tuple[float, float, float, float]:
    """Evaluate a learned margin and its two parameter derivatives at a root.

    Returns ``(margin, dmargin_dalpha, dmargin_dtclear,
    event_grid_distance)``.  The caller is responsible for disabling any
    training-only Taylor-coefficient detachment before calling this function.
    """

    device = getattr(model, "device", torch.device("cpu"))
    try:
        dtype = next(model.parameters()).dtype
    except (AttributeError, StopIteration):
        dtype = torch.float32

    alpha_tensor = torch.tensor(
        float(alpha), dtype=dtype, device=device, requires_grad=True
    )
    t_clear_tensor = torch.tensor(
        float(t_clear), dtype=dtype, device=device, requires_grad=True
    )
    t_eval = fixed_time_grid(cfg.t_total, h_t)
    delta = _model_delta_autograd(
        model, cfg, alpha_tensor, t_clear_tensor, t_eval
    )
    margin = _torch_smooth_angle_margin_from_delta(
        delta,
        threshold_rad=float(angle_threshold),
        beta=float(beta),
        smooth_abs_eps=float(epsilon),
    )
    grad_alpha, grad_t_clear = torch.autograd.grad(
        margin,
        (alpha_tensor, t_clear_tensor),
        allow_unused=False,
        retain_graph=False,
    )
    event_grid_distance = float(np.min(np.abs(t_eval - float(t_clear))))
    return (
        float(margin.detach().cpu()),
        float(grad_alpha.detach().cpu()),
        float(grad_t_clear.detach().cpu()),
        event_grid_distance,
    )


@dataclass
class HighResolutionODEMargin:
    """High-resolution reduced-ODE margins for one fixed severity."""

    system: object
    cfg: object
    alpha: float
    h_t: float
    t_clear_max: float
    beta: float = 50.0
    epsilon: float = 1.0e-6
    angle_threshold: float = np.pi
    rtol: float = 1.0e-9
    atol: float = 1.0e-11
    n_post_solves: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.alpha = float(self.alpha)
        self.h_t = float(self.h_t)
        self.t_clear_max = float(self.t_clear_max)
        self.t_eval = fixed_time_grid(self.cfg.t_total, self.h_t)
        self.cache: dict[float, tuple[float, float]] = {}

        initial_state = np.concatenate([self.system.delta0, self.system.omega0])
        dynamics = build_fault_dynamics(self.system, self.cfg, self.alpha)
        self.Y_fault = dynamics.Y_fault
        self.Pm_fault = dynamics.Pm_fault
        self.Y_post = build_post_fault_y_red(self.system, self.cfg)

        t_fault = float(self.cfg.t_fault)
        self.fault_solution = solve_ivp(
            lambda _t, x: swing_rhs(
                self.system, x, self.Y_fault, self.Pm_fault
            ),
            (t_fault, self.t_clear_max),
            initial_state,
            dense_output=True,
            rtol=self.rtol,
            atol=self.atol,
            max_step=self.h_t,
        )
        if not self.fault_solution.success:
            raise RuntimeError(self.fault_solution.message)

    def margins(self, t_clear: float) -> tuple[float, float]:
        t_clear = float(t_clear)
        key = round(t_clear, 12)
        if key in self.cache:
            return self.cache[key]

        t_fault = float(self.cfg.t_fault)
        t_total = float(self.cfg.t_total)
        if not (t_fault < t_clear < t_total):
            raise ValueError(
                f"t_clear={t_clear} must lie in ({t_fault}, {t_total})."
            )

        state_at_clearing = self.fault_solution.sol(t_clear)
        post_solution = solve_ivp(
            lambda _t, x: swing_rhs(
                self.system, x, self.Y_post, self.system.Pm0
            ),
            (t_clear, t_total),
            state_at_clearing,
            dense_output=True,
            rtol=self.rtol,
            atol=self.atol,
            max_step=self.h_t,
        )
        if not post_solution.success:
            raise RuntimeError(post_solution.message)
        self.n_post_solves += 1

        n_gen = self.system.n_gen
        delta = np.empty((len(self.t_eval), n_gen), dtype=float)
        pre_mask = self.t_eval < t_fault
        fault_mask = (self.t_eval >= t_fault) & (self.t_eval < t_clear)
        post_mask = self.t_eval >= t_clear
        delta[pre_mask] = self.system.delta0
        if np.any(fault_mask):
            delta[fault_mask] = self.fault_solution.sol(
                self.t_eval[fault_mask]
            )[:n_gen].T
        if np.any(post_mask):
            delta[post_mask] = post_solution.sol(
                self.t_eval[post_mask]
            )[:n_gen].T

        value = hard_and_smooth_margin(
            delta,
            beta=self.beta,
            epsilon=self.epsilon,
            angle_threshold=self.angle_threshold,
        )
        self.cache[key] = value
        return value

    def hard(self, t_clear: float) -> float:
        return self.margins(t_clear)[0]

    def smooth(self, t_clear: float) -> float:
        return self.margins(t_clear)[1]


@dataclass
class HighResolutionModelMargin:
    """High-resolution learned sampled-smooth margin at fixed severity."""

    model: object
    cfg: object
    alpha: float
    h_t: float
    beta: float = 50.0
    epsilon: float = 1.0e-6
    angle_threshold: float = np.pi
    n_predictions: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.alpha = float(self.alpha)
        self.h_t = float(self.h_t)
        self.t_eval = fixed_time_grid(self.cfg.t_total, self.h_t)
        self.cache: dict[float, float] = {}

    def smooth(self, t_clear: float) -> float:
        t_clear = float(t_clear)
        key = round(t_clear, 12)
        if key in self.cache:
            return self.cache[key]
        query = np.column_stack([
            self.t_eval,
            np.full(len(self.t_eval), self.alpha, dtype=float),
            np.full(len(self.t_eval), t_clear, dtype=float),
        ])
        delta, _ = self.model.predict(query)
        self.n_predictions += 1
        _, value = hard_and_smooth_margin(
            delta,
            beta=self.beta,
            epsilon=self.epsilon,
            angle_threshold=self.angle_threshold,
        )
        self.cache[key] = value
        return value


def first_transition_index(row: np.ndarray) -> int | None:
    """Return the first negative-to-nonnegative coarse-cell index."""
    row = np.asarray(row, dtype=float)
    if not np.all(np.isfinite(row)):
        raise ValueError("Coarse margin row contains non-finite values.")
    stable = row < 0.0
    if not stable[0]:
        return None
    transitions = np.where(stable[:-1] & (~stable[1:]))[0]
    return None if len(transitions) == 0 else int(transitions[0])


def refine_first_crossing(
    margin_fn: Callable[[float], float],
    t_clear_grid: np.ndarray,
    coarse_row: np.ndarray,
    *,
    xtol: float = 1.0e-5,
    rtol: float = 1.0e-12,
    maxiter: int = 100,
) -> tuple[float, str, float, float]:
    """Locate the first branch coarsely, then refine its continuous root."""
    t_clear_grid = np.asarray(t_clear_grid, dtype=float)
    coarse_row = np.asarray(coarse_row, dtype=float)
    if len(t_clear_grid) != len(coarse_row):
        raise ValueError("t_clear_grid and coarse_row must have equal length.")

    index = first_transition_index(coarse_row)
    if index is None:
        left_value = float(margin_fn(t_clear_grid[0]))
        right_value = float(margin_fn(t_clear_grid[-1]))
        if left_value >= 0.0:
            return np.nan, "left_censored", np.nan, np.nan
        if right_value < 0.0:
            return np.inf, "right_censored", np.nan, np.nan
        index = 0

    lower_index = int(index)
    upper_index = int(index + 1)
    lower_value = float(margin_fn(t_clear_grid[lower_index]))
    upper_value = float(margin_fn(t_clear_grid[upper_index]))

    while not (lower_value < 0.0 <= upper_value):
        if lower_value >= 0.0 and lower_index > 0:
            upper_index, upper_value = lower_index, lower_value
            lower_index -= 1
            lower_value = float(margin_fn(t_clear_grid[lower_index]))
            continue
        if upper_value < 0.0 and upper_index < len(t_clear_grid) - 1:
            lower_index, lower_value = upper_index, upper_value
            upper_index += 1
            upper_value = float(margin_fn(t_clear_grid[upper_index]))
            continue
        if lower_value >= 0.0 and lower_index == 0:
            return np.nan, "left_censored", np.nan, np.nan
        if upper_value < 0.0 and upper_index == len(t_clear_grid) - 1:
            return np.inf, "right_censored", np.nan, np.nan
        raise RuntimeError("Could not recover a high-resolution CCT bracket.")

    lower = float(t_clear_grid[lower_index])
    upper = float(t_clear_grid[upper_index])
    root = brentq(
        margin_fn,
        lower,
        upper,
        xtol=float(xtol),
        rtol=float(rtol),
        maxiter=int(maxiter),
    )
    return float(root), "finite", lower, upper


def direct_first_crossing(margin_fn, tc_grid, *, xtol=1e-8, rtol=1e-12):
    """Scan in increasing tc before Brent refinement; do not assume monotonicity.

    As in the paper, branch resolution is limited by the clearing-time scan.
    Every scanned margin is evaluated directly at the final temporal resolution.
    """
    grid = np.asarray(tc_grid, float)
    if len(grid) < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError("tc_grid must be finite and strictly increasing.")
    previous = float(margin_fn(float(grid[0])))
    if not np.isfinite(previous):
        raise ValueError("Non-finite margin at the left endpoint.")
    if previous >= 0:
        return dict(cct_s=np.nan, status="left_censored", bracket_lo_s=np.nan, bracket_hi_s=np.nan)
    for lo, hi in zip(grid[:-1], grid[1:]):
        value = float(margin_fn(float(hi)))
        if not np.isfinite(value):
            raise ValueError("Non-finite margin while locating the first crossing.")
        if previous < 0 <= value:
            root = brentq(margin_fn, float(lo), float(hi), xtol=xtol, rtol=rtol)
            return dict(cct_s=float(root), status="finite", bracket_lo_s=float(lo), bracket_hi_s=float(hi))
        previous = value
    return dict(cct_s=np.inf, status="right_censored", bracket_lo_s=np.nan, bracket_hi_s=np.nan)


@contextmanager
def full_model_graph(model):
    """Evaluate ``model`` in eval mode with every Taylor coefficient on the graph.

    Training detaches the Taylor coefficients for speed; derivatives of the
    learned boundary must flow through them.
    """
    was_training = model.training
    old = getattr(model, "_detach_taylor_coeffs", None)
    model.eval()
    if old is not None:
        model._detach_taylor_coeffs = False
    try:
        yield
    finally:
        if old is not None:
            model._detach_taylor_coeffs = old
        model.train(was_training)


def _default_scan_grid(cfg) -> np.ndarray:
    """Training clearing-time range with every midpoint added (10 ms for case30)."""
    t_clears = np.asarray(cfg.t_clears, dtype=float)
    return np.linspace(float(t_clears.min()), float(t_clears.max()), 2 * len(t_clears) - 1)


def clearing_boundary(
    model,
    cfg,
    alpha,
    t_clear_grid=None,
    *,
    h_t: float = 1.0e-3,
    beta: float = 50.0,
    epsilon: float = 1.0e-6,
    root_xtol: float = 1.0e-5,
    min_slope: float = 1.0e-6,
    event_grid_tol: float = 1.0e-6,
) -> pd.DataFrame:
    """Critical clearing time of a trained model and its slope along the boundary.

    For each severity the learned smooth margin ``M(alpha, t_clear)`` is
    scanned over ``t_clear_grid`` (default: the training clearing-time range
    at half its spacing) with 1 ms trajectory sampling, and its first
    stable-to-unstable crossing is refined by Brent's method. At that simple
    root the implicit function theorem gives the boundary slope

        dCCT/dalpha = - (dM/dalpha) / (dM/dt_clear),

    with both derivatives taken by autograd through the event-structured
    model, including the clearing state.

    Returns one row per severity with ``alpha``, ``cct_s``, ``dcct_dalpha``
    and ``status``:

    ``ok``
        finite root and a well-defined slope;
    ``left_censored``
        already unstable at the earliest clearing time (``cct_s`` is NaN);
    ``right_censored``
        still stable at the latest clearing time (``cct_s`` is +inf);
    ``ill_conditioned``
        ``dM/dt_clear`` is below ``min_slope`` or the margin at the root is
        not small, so the root is not simple and no slope is reported;
    ``on_time_grid``
        the root coincides with a trajectory sample, where the sampled
        margin is not differentiable in ``t_clear``; no slope is reported.

    The raw margin and its two partial derivatives at the root are included.
    """
    if not cfg.uses_t_clear_sweep:
        raise ValueError("clearing_boundary requires a model trained over clearing times.")
    alphas = np.atleast_1d(np.asarray(alpha, dtype=float))
    grid = _default_scan_grid(cfg) if t_clear_grid is None else np.asarray(t_clear_grid, float)

    rows = []
    with full_model_graph(model):
        for value in alphas:
            margin = HighResolutionModelMargin(
                model=model, cfg=cfg, alpha=float(value), h_t=h_t, beta=beta, epsilon=epsilon,
            )
            root = direct_first_crossing(margin.smooth, grid, xtol=root_xtol)
            row = {
                "alpha": float(value),
                "cct_s": root["cct_s"],
                "dcct_dalpha": np.nan,
                "status": root["status"],
                "margin_at_root": np.nan,
                "dmargin_dalpha": np.nan,
                "dmargin_dtclear": np.nan,
            }
            if np.isfinite(root["cct_s"]):
                m, dm_da, dm_dtc, distance = learned_smooth_margin_derivatives(
                    model, cfg, float(value), root["cct_s"], h_t=h_t, beta=beta, epsilon=epsilon,
                )
                residual = abs(m / dm_dtc) if dm_dtc else np.inf
                if distance <= event_grid_tol:
                    status = "on_time_grid"
                elif (not np.isfinite([m, dm_da, dm_dtc]).all() or dm_dtc < min_slope
                      or residual > 2.0 * root_xtol):
                    status = "ill_conditioned"
                else:
                    status = "ok"
                row.update(
                    status=status,
                    dcct_dalpha=-dm_da / dm_dtc if status == "ok" else np.nan,
                    margin_at_root=m,
                    dmargin_dalpha=dm_da,
                    dmargin_dtclear=dm_dtc,
                )
            rows.append(row)
    return pd.DataFrame(rows)
