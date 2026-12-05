"""Single-scenario rollouts of the reduced ODE, the full-network DAE and
trained models, returned as :class:`TrajectoryResult`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp

from es_pinns.data.dae import run_dae_with_clearing
from es_pinns.faults import (
    FaultConfig,
    build_dae_fault_request,
    build_fault_dynamics,
    build_post_fault_y_bus,
    build_post_fault_y_red,
)


@dataclass
class TrajectoryResult:
    """A common trajectory container for plotting and evaluation."""

    t: np.ndarray
    delta: np.ndarray
    omega: np.ndarray
    source: str
    alpha: float
    t_clear: float
    cfg: Optional[FaultConfig] = None


def _time_grid(start: float, stop: float, dt: float, min_points: int = 2) -> np.ndarray:
    n = max(min_points, int(round((stop - start) / dt)) + 1)
    return np.linspace(start, stop, n)


def _is_grid_aligned(value: float, dt: float, atol: float) -> bool:
    return abs(float(value) / float(dt) - round(float(value) / float(dt))) <= atol


def assert_event_grid_aligned(
    cfg: FaultConfig,
    t_clear_values: Optional[np.ndarray | list[float] | tuple[float, ...]] = None,
    *,
    atol: float = 1e-9,
) -> None:
    """
    Ensure DAE event times lie on the fixed-step integration grid.

    The DAE solver advances on a uniform grid and rounds stage lengths to
    multiples of ``cfg.dt``.  For ODE/DAE comparisons, fault and clearing
    events must therefore be grid-aligned; otherwise the two solvers silently
    integrate different event schedules.
    """
    dt = float(cfg.dt)
    if dt <= 0.0:
        raise ValueError(f"cfg.dt must be positive, got {cfg.dt}.")

    fixed_events = {
        "t_fault": float(cfg.t_fault),
        "t_total": float(cfg.t_total),
    }
    for name, value in fixed_events.items():
        if not _is_grid_aligned(value, dt, atol):
            nearest = round(value / dt) * dt
            raise ValueError(
                f"{name}={value:.12g} is not aligned with dt={dt:.12g}; "
                f"nearest grid value is {nearest:.12g}."
            )

    values = cfg.t_clears if t_clear_values is None else t_clear_values
    arr = np.asarray(list(values), dtype=float).reshape(-1)
    if arr.size == 0:
        return

    scaled = arr / dt
    bad = np.abs(scaled - np.round(scaled)) > atol
    if np.any(bad):
        examples = ", ".join(f"{v:.12g}" for v in arr[bad][:5])
        raise ValueError(
            f"{int(np.sum(bad))} t_clear value(s) are not aligned with "
            f"dt={dt:.12g}. Examples: {examples}. Use a t_clear grid whose "
            "spacing is an integer multiple of dt."
        )


def swing_rhs(system, x: np.ndarray, Y_red: np.ndarray, Pm: np.ndarray) -> np.ndarray:
    """Classical reduced swing RHS in absolute-omega convention."""
    n_gen = system.n_gen
    delta = x[:n_gen]
    omega = x[n_gen:]
    Ymag = np.abs(Y_red)
    Yphi = np.angle(Y_red)
    Pe = np.zeros(n_gen)
    for i in range(n_gen):
        for j in range(n_gen):
            Pe[i] += (
                system.E_mag[i] * system.E_mag[j] * Ymag[i, j]
                * np.cos(delta[i] - delta[j] - Yphi[i, j])
            )
    ddelta = system.wb * (omega - system.omega0)
    domega = (Pm - Pe - system.D * (omega - system.omega0)) / (2.0 * system.H)
    return np.concatenate([ddelta, domega])


def integrate_three_phase_swing(
    system,
    cfg: FaultConfig,
    Y_fault: np.ndarray,
    Pm_fault: np.ndarray,
    t_clear: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate pre-fault, fault-on, and cleared swing-equation phases."""
    x0 = np.concatenate([system.delta0, system.omega0])
    Y_pre = system.Y_red_prefault
    Y_post = build_post_fault_y_red(system, cfg)

    t_pre = _time_grid(0.0, cfg.t_fault, cfg.dt, min_points=2)
    t_dur = _time_grid(cfg.t_fault, t_clear, cfg.dt, min_points=2)
    t_post = _time_grid(t_clear, cfg.t_total, cfg.dt, min_points=2)

    def rhs(Y, Pm):
        return lambda _t, x: swing_rhs(system, x, Y, Pm)

    sol1 = solve_ivp(
        rhs(Y_pre, system.Pm0),
        (t_pre[0], t_pre[-1]),
        x0,
        t_eval=t_pre,
        rtol=1e-6,
        atol=1e-9,
    )
    sol2 = solve_ivp(
        rhs(Y_fault, Pm_fault),
        (t_dur[0], t_dur[-1]),
        sol1.y[:, -1],
        t_eval=t_dur,
        rtol=1e-6,
        atol=1e-9,
    )
    sol3 = solve_ivp(
        rhs(Y_post, system.Pm0),
        (t_post[0], t_post[-1]),
        sol2.y[:, -1],
        t_eval=t_post,
        rtol=1e-6,
        atol=1e-9,
    )

    t_traj = np.concatenate([sol1.t, sol2.t[1:], sol3.t[1:]])
    x_traj = np.hstack([sol1.y, sol2.y[:, 1:], sol3.y[:, 1:]])
    return t_traj, x_traj


def run_ode_case(system, cfg: FaultConfig, alpha: float, t_clear: float) -> TrajectoryResult:
    """Run a single reduced-order ODE/swing trajectory."""
    dynamics = build_fault_dynamics(system, cfg, alpha)
    t_traj, x_traj = integrate_three_phase_swing(
        system, cfg, dynamics.Y_fault, dynamics.Pm_fault, t_clear)
    n_gen = system.n_gen
    return TrajectoryResult(
        t=t_traj,
        delta=x_traj[:n_gen, :].T,
        omega=x_traj[n_gen:, :].T,
        source="ode",
        alpha=float(alpha),
        t_clear=float(t_clear),
        cfg=cfg,
    )


def run_dae_case(system, cfg: FaultConfig, alpha: float, t_clear: float) -> TrajectoryResult:
    """Run a single full-network DAE trajectory."""
    assert_event_grid_aligned(cfg, [float(t_clear)])
    request = build_dae_fault_request(system, cfg, alpha)
    Y_bus_post = None
    if cfg.clearing_strategy != "restore":
        Y_bus_post = build_post_fault_y_bus(system, cfg, include_loads=False)

    kwargs = {}
    if request.Y_adm_fault is not None:
        kwargs["Y_adm_fault"] = request.Y_adm_fault
    if Y_bus_post is not None:
        kwargs["Y_bus_post"] = Y_bus_post

    result = run_dae_with_clearing(
        fault_type=request.fault_type,
        fault_loc=request.fault_loc,
        fault_mag=request.fault_mag,
        params=system._raw,
        fault_time=cfg.t_fault,
        clear_time=t_clear,
        total_time=cfg.t_total,
        time_step=cfg.dt,
        **kwargs,
    )
    states = result["full_states"]
    n_gen = system.n_gen
    delta_cols = [2 * i for i in range(n_gen)]
    omega_cols = [2 * i + 1 for i in range(n_gen)]
    return TrajectoryResult(
        t=result["time"],
        delta=states[:, delta_cols],
        omega=states[:, omega_cols],
        source="dae",
        alpha=float(alpha),
        t_clear=float(t_clear),
        cfg=cfg,
    )


def run_pinn_case(model, cfg: FaultConfig, alpha: float, t_clear: float) -> TrajectoryResult:
    """Evaluate a trained single-fault PINN on one alpha/t_clear case."""
    t_eval = _time_grid(0.0, cfg.t_total, cfg.dt, min_points=2)
    if getattr(model, "sweep_mode", cfg.uses_t_clear_sweep):
        X_query = np.column_stack([
            t_eval,
            np.full_like(t_eval, alpha, dtype=float),
            np.full_like(t_eval, t_clear, dtype=float),
        ])
    else:
        X_query = np.column_stack([
            t_eval,
            np.full_like(t_eval, alpha, dtype=float),
        ])
    delta, omega = model.predict(X_query)
    return TrajectoryResult(
        t=t_eval,
        delta=delta,
        omega=omega,
        source="pinn",
        alpha=float(alpha),
        t_clear=float(t_clear),
        cfg=cfg,
    )


def run_moe_case(model, cfg: FaultConfig, alpha: float, t_clear: float) -> TrajectoryResult:
    """Evaluate a trained MoE PINN on one alpha/t_clear case."""
    t_eval = _time_grid(0.0, cfg.t_total, cfg.dt, min_points=2)
    if getattr(model, "sweep_mode", cfg.uses_t_clear_sweep):
        X_query = np.column_stack([
            t_eval,
            np.full_like(t_eval, alpha, dtype=float),
            np.full_like(t_eval, t_clear, dtype=float),
        ])
    else:
        X_query = np.column_stack([
            t_eval,
            np.full_like(t_eval, alpha, dtype=float),
        ])
    delta, omega = model.predict(X_query, fault_type=cfg.fault_type)
    return TrajectoryResult(
        t=t_eval,
        delta=delta,
        omega=omega,
        source="moe",
        alpha=float(alpha),
        t_clear=float(t_clear),
        cfg=cfg,
    )
