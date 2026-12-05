"""Fault scenarios and clearing operators.

``FaultConfig`` describes one fault family (type, location, severity range,
clearing strategy and clearing-time sweep). The helpers build the fault-on
and post-clearing network admittances used by the ODE, DAE and PINN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

_VALID_CLEARING_STRATEGIES = {"restore", "remove_line", "trip_fault_bus_lines"}


# ─────────────────────────────────────────────────────────────
# FaultConfig
# ─────────────────────────────────────────────────────────────

@dataclass
class FaultConfig:
    """
    Describes a single fault scenario for the data-generation sweep.

    Attributes
    ----------
    fault_type : int
        0 = no fault (baseline)
        1 = generator-bus electrical fault
        2 = load-bus electrical fault
        3 = mechanical power perturbation
        4 = transmission line shunt fault
    fault_loc : int
        Type 1: index into ``gen_buses``.
        Type 2: index into ``load_buses``.
        Type 4: integer index into ``system.get_removable_lines()``.
        Ignored for types 0 and 3.
    mech_fault_gen : int
        Generator index (0-indexed) for type-3 mechanical faults.
    mech_fault_scale : float
        Physical amplitude multiplier for type-3 faults.  The normalized
        severity remains alpha in [0, 1], while the fault-on mechanical
        power is ``Pm * (1 + mech_fault_scale * alpha)``.
    alpha_low, alpha_high : float
        Sweep bounds for fault severity α.
    n_alpha : int
        Number of α values.
    t_fault : float
        Fault application time [s].
    t_clear : float
        Default fault clearing time [s].
    t_total : float
        End of simulation [s].
    dt : float
        Output time-step [s].
    line_fault_lambda : float
        Fractional position of the fault along the line, from the
        from_bus (0 < λ < 1).  Default 0.5 (midpoint).
        Only used when fault_type == 4.
    t_clear_sweep : list[float] | None
        Sweep over multiple clearing times.

    Clearing strategy
    -----------------
    clearing_strategy : str
        "restore"              — Y_post = Y_pre
        "remove_line"          — Y_post = Y_pre minus one specified line.
        "trip_fault_bus_lines" — NOT supported for fault_type=4.
    removed_line : tuple[int, int] | None
        Required when clearing_strategy == "remove_line" and fault_type ∈ {0,1,2,3}.
        For fault_type=4 defaults to the faulted line itself.
    """
    fault_type:     int   = 2
    fault_loc:      int   = 0
    mech_fault_gen: int   = 0
    mech_fault_scale: float = 1.0
    alpha_low:      float = 0.0
    alpha_high:     float = 1.0
    n_alpha:        int   = 101
    t_fault:        float = 0.2
    t_clear:        float = 1.2
    t_total:        float = 2.0
    dt:             float = 0.01

    # Line fault position (fault_type=4 only)
    line_fault_lambda: float = 0.5

    # t_clear sweep
    t_clear_sweep: Optional[List[float]] = None

    # Clearing strategy
    clearing_strategy: str                      = "restore"
    removed_line:      Optional[Tuple[int, int]] = None

    # ── Computed properties ──────────────────────────────────

    @property
    def alphas(self) -> np.ndarray:
        return np.linspace(self.alpha_low, self.alpha_high, self.n_alpha)

    @property
    def t_clears(self) -> List[float]:
        """List of t_clear values to sweep over (always at least one element)."""
        if self.t_clear_sweep is not None:
            return sorted(self.t_clear_sweep)
        return [self.t_clear]

    @property
    def uses_t_clear_sweep(self) -> bool:
        return self.t_clear_sweep is not None and len(self.t_clear_sweep) > 1

    @property
    def tag(self) -> str:
        """Unique string for file naming."""
        base = f"ft{self.fault_type}_fl{self.fault_loc}"
        if self.fault_type == 3:
            base += f"_mg{self.mech_fault_gen}_ms{self.mech_fault_scale:.2f}"
        if self.fault_type == 4:
            base += f"_lam{self.line_fault_lambda:.2f}"
        if self.clearing_strategy == "remove_line" and self.removed_line is not None:
            i, j = self.removed_line
            base += f"_rm{i}{j}"
        elif self.clearing_strategy == "trip_fault_bus_lines":
            base += "_trip"
        if self.uses_t_clear_sweep:
            base += f"_tcs{len(self.t_clears)}"
        return base

    def __post_init__(self):
        # ── Strategy validation ──────────────────────────────
        if self.clearing_strategy not in _VALID_CLEARING_STRATEGIES:
            raise ValueError(
                f"clearing_strategy must be one of {_VALID_CLEARING_STRATEGIES}, "
                f"got {self.clearing_strategy!r}"
            )

        if self.clearing_strategy == "trip_fault_bus_lines":
            if self.fault_type not in (1, 2):
                raise ValueError(
                    "clearing_strategy='trip_fault_bus_lines' requires "
                    f"fault_type ∈ {{1, 2}}, got {self.fault_type}. "
                    "For fault_type=4 (line fault), use 'remove_line' instead."
                )

        if self.clearing_strategy == "remove_line":
            if self.fault_type == 4:
                pass  # removed_line auto-resolved from faulted line in generator
            else:
                if self.removed_line is None:
                    raise ValueError(
                        "clearing_strategy='remove_line' requires removed_line=(i, j) "
                        "for fault_type ∈ {0, 1, 2, 3}."
                    )
                # Case-specific line validation requires a system object and is
                # therefore deferred to BaseDataGenerator._build_Y_red_post().

        # ── Line fault specific ──────────────────────────────
        if self.fault_type == 4:
            if not (0.0 < self.line_fault_lambda < 1.0):
                raise ValueError(
                    f"line_fault_lambda must be in (0, 1), got {self.line_fault_lambda}."
                )
        if self.fault_type == 3 and self.mech_fault_scale <= 0.0:
            raise ValueError(
                "mech_fault_scale must be positive for fault_type=3, "
                f"got {self.mech_fault_scale}."
            )

        # ── t_clear_sweep validation ─────────────────────────
        if self.t_clear_sweep is not None:
            bad = [tc for tc in self.t_clear_sweep
                   if not (self.t_fault < tc < self.t_total)]
            if bad:
                raise ValueError(
                    f"All t_clear_sweep values must be in "
                    f"({self.t_fault}, {self.t_total}).  Invalid: {bad}"
                )

    def describe(self) -> str:
        name = {0: "No fault", 1: "Gen elec", 2: "Load elec",
                3: "Mechanical", 4: "Line fault"}[self.fault_type]
        desc = (
            f"FaultConfig(type={self.fault_type} [{name}]  loc={self.fault_loc}"
        )
        if self.fault_type == 4:
            desc += f"  λ={self.line_fault_lambda:.2f}"
        elif self.fault_type == 3:
            desc += (
                f"  gen={self.mech_fault_gen}"
                f"  mech_scale={self.mech_fault_scale:.2f}"
            )
        desc += (
            f"  α=[{self.alpha_low},{self.alpha_high}] n={self.n_alpha}"
            f"  t_fault={self.t_fault}s"
        )
        if self.uses_t_clear_sweep:
            desc += (f"  t_clear_sweep=[{min(self.t_clears):.3f}…"
                     f"{max(self.t_clears):.3f}] n={len(self.t_clears)}")
        else:
            desc += f"  t_clear={self.t_clear}s"
        desc += f"  T={self.t_total}s  clearing={self.clearing_strategy}"
        if self.clearing_strategy == "remove_line" and self.removed_line is not None:
            desc += f"({self.removed_line[0]}-{self.removed_line[1]})"
        return desc + ")"


@dataclass
class FaultDynamics:
    """Fault-on reduced-network dynamics for the ODE/swing model."""

    Y_fault: np.ndarray
    Pm_fault: np.ndarray


@dataclass
class DAEFaultRequest:
    """Low-level DAE fault request plus optional faulted network override."""

    fault_type: str
    fault_loc: int
    fault_mag: float | complex
    Y_adm_fault: Optional[np.ndarray] = None


def get_line_fault_key(system, cfg: FaultConfig) -> Tuple[int, int]:
    """Return the selected removable line for fault_type=4."""
    lines = system.get_removable_lines()
    if cfg.fault_loc >= len(lines):
        raise ValueError(
            f"fault_loc={cfg.fault_loc} out of range for fault_type=4; "
            f"there are {len(lines)} removable lines."
        )
    return lines[cfg.fault_loc]


def resolve_removed_line(system, cfg: FaultConfig) -> Tuple[int, int]:
    """Return the post-fault removed line, defaulting type-4 to its faulted line."""
    if cfg.removed_line is not None:
        return tuple(cfg.removed_line)
    if cfg.fault_type == 4:
        return get_line_fault_key(system, cfg)
    raise ValueError(
        "removed_line is required for remove_line clearing unless fault_type=4."
    )


def get_trip_lines(system, cfg: FaultConfig) -> list[Tuple[int, int]]:
    """Return removable feeder lines connected to the type-1/type-2 fault bus."""
    if cfg.fault_type == 1:
        fault_bus = system.gen_buses[cfg.fault_loc]
    elif cfg.fault_type == 2:
        fault_bus = system.load_buses[cfg.fault_loc]
    else:
        return []

    removable = {tuple(sorted(line)) for line in system.get_removable_lines()}
    return [
        line for line in system.find_lines_at_bus(fault_bus)
        if tuple(sorted(line)) in removable
    ]


def build_post_fault_y_bus(system, cfg: FaultConfig, include_loads: bool) -> np.ndarray:
    """Return the cleared-network Y_bus for the configured clearing strategy."""
    if cfg.clearing_strategy == "restore":
        return system.Y_bus_ci if include_loads else system.Y_bus

    if cfg.clearing_strategy == "remove_line":
        i, j = resolve_removed_line(system, cfg)
        return system.build_Y_bus_line_removed(i, j, include_loads=include_loads)

    if cfg.clearing_strategy == "trip_fault_bus_lines":
        trip_lines = get_trip_lines(system, cfg)
        if not trip_lines:
            return system.Y_bus_ci if include_loads else system.Y_bus
        return system.build_Y_bus_lines_removed(
            trip_lines, include_loads=include_loads)

    raise ValueError(f"Unknown clearing_strategy={cfg.clearing_strategy!r}")


def build_post_fault_y_red(system, cfg: FaultConfig) -> np.ndarray:
    """Return the cleared-network reduced admittance for ODE/PINN physics."""
    if cfg.clearing_strategy == "restore":
        return system.Y_red_prefault
    return system.build_Y_red(
        build_post_fault_y_bus(system, cfg, include_loads=True))


def build_fault_dynamics(system, cfg: FaultConfig, alpha: float) -> FaultDynamics:
    """Return fault-on reduced admittance and mechanical power for ODE rollouts."""
    if cfg.fault_type == 0:
        return FaultDynamics(system.Y_red_prefault, system.Pm0.copy())

    if cfg.fault_type in (1, 2):
        Y_f_9x9 = system.build_Y_bus_fault(cfg.fault_type, cfg.fault_loc, alpha)
        return FaultDynamics(system.build_Y_red(Y_f_9x9), system.Pm0.copy())

    if cfg.fault_type == 3:
        Pm_fault = system.Pm0.copy()
        Pm_fault[cfg.mech_fault_gen] *= (
            1.0 + float(cfg.mech_fault_scale) * float(alpha)
        )
        return FaultDynamics(system.Y_red_prefault, Pm_fault)

    if cfg.fault_type == 4:
        line_key = get_line_fault_key(system, cfg)
        Y_f_9x9 = system.build_Y_bus_line_fault(
            line_key,
            float(alpha),
            lambda_pos=cfg.line_fault_lambda,
            include_loads=True,
        )
        return FaultDynamics(system.build_Y_red(Y_f_9x9), system.Pm0.copy())

    raise ValueError(f"Unknown fault_type={cfg.fault_type}")


def alpha_to_dae_magnitude(system, cfg: FaultConfig, alpha: float) -> float | complex:
    """Map dimensionless alpha to the low-level DAE contingency magnitude."""
    if cfg.fault_type == 1:
        fbus = system.gen_buses[cfg.fault_loc]
        return float(alpha) * complex(system.Y_bus_ci[fbus, fbus])
    if cfg.fault_type == 2:
        fbus = system.load_buses[cfg.fault_loc]
        return float(alpha) * complex(system.Y_bus_ci[fbus, fbus])
    if cfg.fault_type == 3:
        return float(
            system.Pm0[cfg.mech_fault_gen]
            * cfg.mech_fault_scale
            * alpha
        )
    return 0.0


def build_dae_fault_request(
    system,
    cfg: FaultConfig,
    alpha: float,
) -> DAEFaultRequest:
    """Return the low-level DAE fault request matching the high-level config."""
    if cfg.fault_type == 4:
        line_key = get_line_fault_key(system, cfg)
        Y_adm_fault = system.build_Y_bus_line_fault(
            line_key,
            float(alpha),
            lambda_pos=cfg.line_fault_lambda,
            include_loads=False,
        )
        return DAEFaultRequest("none", 0, 0.0, Y_adm_fault=Y_adm_fault)

    if cfg.fault_type == 3:
        return DAEFaultRequest(
            "gen", cfg.mech_fault_gen, alpha_to_dae_magnitude(system, cfg, alpha))

    if cfg.fault_type == 2:
        return DAEFaultRequest(
            "load",
            system.load_buses[cfg.fault_loc],
            alpha_to_dae_magnitude(system, cfg, alpha),
        )

    if cfg.fault_type == 1:
        return DAEFaultRequest(
            "load",
            system.gen_buses[cfg.fault_loc],
            alpha_to_dae_magnitude(system, cfg, alpha),
        )

    return DAEFaultRequest("none", cfg.fault_loc, 0.0)
