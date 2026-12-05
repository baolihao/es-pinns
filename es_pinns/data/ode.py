"""Reduced swing-equation (Kron-reduced ODE) training data.

``ODEDataGenerator`` sweeps fault severity and clearing time and returns
``X = [t, alpha, t_clear]`` and ``Y = [delta, omega]`` for every scenario.
"""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from es_pinns.faults import FaultConfig

# ─────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────

class BaseDataGenerator(ABC):
    """
    Common interface and shared helpers for all data generators.
    """

    def __init__(self, system, fault_config: FaultConfig) -> None:
        self.system = system
        self.cfg    = fault_config

    @abstractmethod
    def generate(self) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        Run the full sweep and return stacked arrays.

        Returns
        -------
        X_train : (N, 2) [t, alpha]  or  (N, 3) [t, alpha, t_clear]
        Y_train : (N, 2*n_gen) [delta, omega]   ω in absolute pu
        meta    : dict
        """

    # ─── Line fault helpers ──────────────────────────────────

    def _get_line_fault_key(self) -> Tuple[int, int]:
        from es_pinns.faults import get_line_fault_key
        return get_line_fault_key(self.system, self.cfg)

    def _resolve_removed_line_for_type4(self) -> Tuple[int, int]:
        from es_pinns.faults import resolve_removed_line
        return resolve_removed_line(self.system, self.cfg)

    # ─── Trip-lines helper ───────────────────────────────────

    def _get_trip_lines(self) -> List[Tuple[int, int]]:
        from es_pinns.faults import get_trip_lines
        return get_trip_lines(self.system, self.cfg)

    # ─── ODE post-fault admittance ────────────────────────────

    def _build_Y_red_post(self) -> np.ndarray:
        from es_pinns.faults import build_post_fault_y_red
        cfg = self.cfg
        if (cfg.clearing_strategy == "trip_fault_bus_lines"
                and not self._get_trip_lines()):
            print("  [WARN] trip_fault_bus_lines: no removable feeder lines "
                  "found at fault bus → falling back to restore")
            return self.system.Y_red_prefault
        if cfg.clearing_strategy == "trip_fault_bus_lines":
            print(f"  Tripping lines: {self._get_trip_lines()}")
        return build_post_fault_y_red(self.system, cfg)

    # ─── DAE post-fault Y_bus kwarg ───────────────────────────

    def _build_Y_bus_post_kwarg(self) -> dict:
        from es_pinns.faults import build_post_fault_y_bus
        cfg = self.cfg
        if cfg.clearing_strategy == "restore":
            return {}
        if (cfg.clearing_strategy == "trip_fault_bus_lines"
                and not self._get_trip_lines()):
            print("  [WARN] trip_fault_bus_lines: no removable feeder lines "
                  "found at fault bus → falling back to restore")
            return {}
        if cfg.clearing_strategy == "trip_fault_bus_lines":
            print(f"  Tripping lines (DAE): {self._get_trip_lines()}")
        Y_bus_post = build_post_fault_y_bus(self.system, cfg, include_loads=False)
        return {"Y_bus_post": Y_bus_post}

    # ─── Save ────────────────────────────────────────────────

    def save(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        save_dir: str | Path,
        extra: Optional[dict] = None,
    ) -> None:
        """Save X_train / Y_train + system arrays and pinn_params to *save_dir*."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        tag = self.cfg.tag

        np.save(save_dir / f"X_train_{tag}.npy", X_train)
        np.save(save_dir / f"Y_train_{tag}.npy", Y_train)
        np.save(save_dir / "delta0.npy",          self.system.delta0)
        np.save(save_dir / "omega0.npy",          self.system.omega0)
        np.save(save_dir / "E_mag.npy",           self.system.E_mag)
        np.save(save_dir / "Pm0.npy",             self.system.Pm0)
        np.save(save_dir / "alphas.npy",          self.cfg.alphas)

        pinn_params = self.system.get_pinn_params(self.cfg.fault_type, self.cfg.fault_loc)
        pinn_params.update({
            "t_fault"            : self.cfg.t_fault,
            "t_clear"            : self.cfg.t_clear,
            "a_low"              : self.cfg.alpha_low,
            "a_high"             : self.cfg.alpha_high,
            "n_alphas"           : self.cfg.n_alpha,
            "mech_fault_scale"   : self.cfg.mech_fault_scale,
            "clearing_strategy"  : self.cfg.clearing_strategy,
            "t_clear_sweep_mode" : self.cfg.uses_t_clear_sweep,
            "t_clear_values"     : self.cfg.t_clears,
            "x_train_cols"       : (["t", "alpha", "t_clear"]
                                    if self.cfg.uses_t_clear_sweep
                                    else ["t", "alpha"]),
        })

        if self.cfg.fault_type == 4:
            pinn_params["line_fault_key"]    = self._get_line_fault_key()
            pinn_params["line_fault_lambda"] = self.cfg.line_fault_lambda
        elif self.cfg.fault_type == 3:
            pinn_params["mech_fault_gen"] = self.cfg.mech_fault_gen
            pinn_params["mech_fault_scale"] = self.cfg.mech_fault_scale

        if self.cfg.clearing_strategy == "remove_line":
            if self.cfg.fault_type == 4:
                pinn_params["removed_line"] = self._resolve_removed_line_for_type4()
            else:
                pinn_params["removed_line"] = self.cfg.removed_line
            Y_red_post = self._build_Y_red_post()
            np.save(save_dir / f"Y_red_post_{tag}.npy", Y_red_post)
            pinn_params["Y_red_post_file"] = f"Y_red_post_{tag}.npy"
            pinn_params["Y_red_post"] = Y_red_post 

        elif self.cfg.clearing_strategy == "trip_fault_bus_lines":
            trip_lines = self._get_trip_lines()
            pinn_params["tripped_lines"] = trip_lines
            Y_red_post = self._build_Y_red_post()
            np.save(save_dir / f"Y_red_post_{tag}.npy", Y_red_post)
            pinn_params["Y_red_post_file"] = f"Y_red_post_{tag}.npy"
            pinn_params["Y_red_post"] = Y_red_post 

        if extra:
            pinn_params.update(extra)

        pkl_path = save_dir / f"pinn_params_{tag}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(pinn_params, f)

        print(f"\nSaved → {save_dir}  (tag='{tag}')")
        print(f"  X_train_{tag}.npy  {X_train.shape}"
              f"  cols={pinn_params['x_train_cols']}")
        print(f"  Y_train_{tag}.npy  {Y_train.shape}")
        print(f"  pinn_params_{tag}.pkl")
        if self.cfg.clearing_strategy in ("remove_line", "trip_fault_bus_lines"):
            print(f"  Y_red_post_{tag}.npy")

    def _print_header(self) -> None:
        print(f"\n{'='*60}")
        print(f"  {self.__class__.__name__}")
        print(f"  {self.cfg.describe()}")
        print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────
# ODE-based generator  (training data)
# ─────────────────────────────────────────────────────────────

class ODEDataGenerator(BaseDataGenerator):
    """
    Fast data generator using scipy ``solve_ivp`` on the
    Kron-reduced swing equations.

    ω is integrated in absolute pu (omega0 = 1.0 pu).

    WARNING: ODE-vs-DAE consistency assumes the DAE uses the same classical
    model with constant Ed'/Eq'.  If the DAE is upgraded to transient EMF
    dynamics, this reduced ODE must be upgraded too.
    """

    def generate(self) -> tuple[np.ndarray, np.ndarray, dict]:
        self._print_header()

        cfg = self.cfg
        sys = self.system
        N   = sys.n_gen

        t_clears     = cfg.t_clears
        use_tc_sweep = cfg.uses_t_clear_sweep

        x0     = np.concatenate([sys.delta0, sys.omega0])
        Y_pre  = sys.Y_red_prefault
        Y_post = self._build_Y_red_post()

        if cfg.fault_type == 4:
            line_key = self._get_line_fault_key()
            print(f"  Line fault: line {line_key}  λ={cfg.line_fault_lambda:.2f}")
        if cfg.clearing_strategy == "remove_line":
            removed = (self._resolve_removed_line_for_type4()
                       if cfg.fault_type == 4 else cfg.removed_line)
            print(f"  Post-fault: line {removed} removed")

        alpha_list = [0.0] if cfg.fault_type == 0 else list(cfg.alphas)
        total_runs = len(t_clears) * len(alpha_list)

        print(f"  {len(t_clears)} t_clear value(s) × "
              f"{len(alpha_list)} alpha value(s) = {total_runs} runs")

        all_t     : list = []
        all_alpha : list = []
        all_delta : list = []
        all_omega : list = []
        all_tc    : list = []

        run_idx = 0

        for t_clear_val in t_clears:
            t_pre  = np.linspace(0,             cfg.t_fault,
                                 int(cfg.t_fault / cfg.dt) + 1)
            t_dur  = np.linspace(cfg.t_fault,   t_clear_val,
                                 max(2, int((t_clear_val - cfg.t_fault) / cfg.dt) + 1))
            t_post = np.linspace(t_clear_val,   cfg.t_total,
                                 max(2, int((cfg.t_total - t_clear_val) / cfg.dt) + 1))

            for alpha in alpha_list:
                if cfg.fault_type == 0:
                    Y_fault  = Y_pre
                    Pm_fault = sys.Pm0.copy()

                elif cfg.fault_type in (1, 2):
                    Y_f_9x9  = sys.build_Y_bus_fault(cfg.fault_type, cfg.fault_loc, alpha)
                    Y_fault  = sys.build_Y_red(Y_f_9x9)
                    Pm_fault = sys.Pm0.copy()

                elif cfg.fault_type == 3:
                    Y_fault  = Y_pre
                    Pm_fault = sys.Pm0.copy()
                    Pm_fault[cfg.mech_fault_gen] *= (
                        1.0 + cfg.mech_fault_scale * alpha
                    )

                elif cfg.fault_type == 4:
                    line_key = self._get_line_fault_key()
                    Y_f_9x9  = sys.build_Y_bus_line_fault(
                        line_key, alpha, lambda_pos=cfg.line_fault_lambda,
                        include_loads=True)
                    Y_fault  = sys.build_Y_red(Y_f_9x9)
                    Pm_fault = sys.Pm0.copy()

                else:
                    raise ValueError(f"Unknown fault_type={cfg.fault_type}")

                t_traj, x_traj = self._run_three_phase(
                    x0,
                    Y_pre, Y_fault, Y_post,
                    sys.Pm0, Pm_fault, sys.Pm0,
                    t_pre, t_dur, t_post,
                    sys,
                )

                n_t = len(t_traj)
                all_t.append(t_traj)
                all_alpha.append(np.full(n_t, alpha))
                all_delta.append(x_traj[:N, :])
                all_omega.append(x_traj[N:, :])
                if use_tc_sweep:
                    all_tc.append(np.full(n_t, t_clear_val))

                run_idx += 1
                if run_idx % max(1, total_runs // 5) == 0 or run_idx == 1:
                    print(f"  [{run_idx:4d}/{total_runs}]"
                          f"  tc={t_clear_val:.3f}  α={alpha:+.4f}  n_t={n_t}")

        t_all     = np.concatenate(all_t)
        alpha_all = np.concatenate(all_alpha)
        delta_all = np.hstack(all_delta).T
        omega_all = np.hstack(all_omega).T

        if use_tc_sweep:
            tc_all  = np.concatenate(all_tc)
            X_train = np.column_stack([t_all, alpha_all, tc_all])
        else:
            X_train = np.column_stack([t_all, alpha_all])

        Y_train = np.column_stack([delta_all, omega_all])

        meta = {
            "n_runs"           : total_runs,
            "n_total"          : X_train.shape[0],
            "t_range"          : (float(t_all.min()), float(t_all.max())),
            "a_range"          : (float(alpha_all.min()), float(alpha_all.max())),
            "clearing_strategy": cfg.clearing_strategy,
            "t_clear_sweep"    : use_tc_sweep,
            "t_clears"         : t_clears,
            "x_train_cols"     : (["t", "alpha", "t_clear"]
                                  if use_tc_sweep else ["t", "alpha"]),
        }
        if cfg.fault_type == 4:
            meta["line_fault_key"]    = self._get_line_fault_key()
            meta["line_fault_lambda"] = cfg.line_fault_lambda
        if cfg.clearing_strategy == "remove_line":
            meta["removed_line"] = (self._resolve_removed_line_for_type4()
                                    if cfg.fault_type == 4 else cfg.removed_line)
        elif cfg.clearing_strategy == "trip_fault_bus_lines":
            meta["tripped_lines"] = self._get_trip_lines()

        print(f"\nDone.  X_train {X_train.shape}  Y_train {Y_train.shape}\n")
        return X_train, Y_train, meta

    # ─── Three-phase integrator ──────────────────────────────

    def _run_three_phase(
        self,
        x0, Y_pre, Y_fault, Y_post,
        Pm_pre, Pm_fault, Pm_post,
        t_pre, t_dur, t_post, sys,
    ):
        rhs = lambda t, x, Y, Pm: self._swing_rhs(t, x, Y, Pm, sys)

        sol1 = solve_ivp(
            lambda t, x: rhs(t, x, Y_pre,   Pm_pre),
            (t_pre[0],  t_pre[-1]),  x0,            t_eval=t_pre,  rtol=1e-6, atol=1e-9)
        sol2 = solve_ivp(
            lambda t, x: rhs(t, x, Y_fault, Pm_fault),
            (t_dur[0],  t_dur[-1]),  sol1.y[:, -1], t_eval=t_dur,  rtol=1e-6, atol=1e-9)
        sol3 = solve_ivp(
            lambda t, x: rhs(t, x, Y_post,  Pm_post),
            (t_post[0], t_post[-1]), sol2.y[:, -1], t_eval=t_post, rtol=1e-6, atol=1e-9)

        t_traj = np.concatenate([sol1.t,  sol2.t[1:],    sol3.t[1:]])
        x_traj = np.hstack([sol1.y, sol2.y[:, 1:], sol3.y[:, 1:]])
        return t_traj, x_traj

    # ─── Swing RHS ───────────────────────────────────────────

    @staticmethod
    def _swing_rhs(t, x, Y_red, Pm, sys):
        """
        Classical swing equations in absolute-ω convention.

        dδᵢ/dt = ωb · (ωᵢ − 1)
        dωᵢ/dt = [Pmᵢ − Peᵢ − Dᵢ·(ωᵢ − 1)] / (2Hᵢ)
        """
        N     = sys.n_gen
        delta = x[:N]
        omega = x[N:]
        Ym    = np.abs(Y_red)
        Ya    = np.angle(Y_red)
        Pe    = np.zeros(N)
        for i in range(N):
            for j in range(N):
                Pe[i] += sys.E_mag[i] * sys.E_mag[j] * Ym[i, j] * np.cos(
                    delta[i] - delta[j] - Ya[i, j])
        ddelta = sys.wb * (omega - sys.omega0)
        domega = (Pm - Pe - sys.D * (omega - sys.omega0)) / (2.0 * sys.H)
        return np.concatenate([ddelta, domega])
