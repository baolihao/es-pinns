"""Component-ablation table of the IEEE 30-bus restore benchmark.

Evaluates seeds 0-4 of the full ES-PINN and the soft-chain, state-only
hard-chain and w/o-residual ablations on one held-out protocol: trajectory
RMSE and mIoU on the off-grid pairs of the dense grid, and hard-CCT MAE of
root-refined learned boundaries against 1 ms reduced-ODE references.
"""

from __future__ import annotations

import gc
import json
import pickle
import re
import time
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import logsumexp

from es_pinns.faults import FaultConfig, build_fault_dynamics, build_post_fault_y_red
from es_pinns.models.espinn import ESPINN
from es_pinns.runs import seed_runs
from es_pinns.simulation import run_ode_case, swing_rhs
from es_pinns.system import PowerSystem

REVISION = "causal-d2-exact-d1-fixed-gate-v1"
EVALUATION_VERSION = "ablation_heldout_highres"

VARIANT_SPECS = {
    "full": {
        "label": "Full ES-PINN",
        "latex_label": "Full ES-PINN",
        "method": "es_pinn",
        "use_taylor_terms": True,
        "use_physics_residual": True,
        "taylor_gate_power": 2,
        "soft_clearing_interface": False,
        "interface_loss_weight": 0.0,
    },
    "soft_chain": {
        "label": "Soft-chain ES-PINN",
        "latex_label": "Soft-chain ES-PINN",
        "method": "ablation_soft_chain",
        "use_taylor_terms": True,
        "use_physics_residual": True,
        "taylor_gate_power": 2,
        "soft_clearing_interface": True,
        "interface_loss_weight": 5.0,
    },
    "state_only_hard_chain": {
        "label": "State-only hard-chain ES-PINN",
        "latex_label": "State-only hard-chain",
        "method": "ablation_state_only_hard_chain",
        "use_taylor_terms": False,
        "use_physics_residual": True,
        "taylor_gate_power": 1,
        "soft_clearing_interface": False,
        "interface_loss_weight": 0.0,
    },
    "no_residual": {
        "label": "ES-PINN w/o residual loss",
        "latex_label": "w/o residual loss",
        "method": "ablation_no_residual",
        "use_taylor_terms": True,
        "use_physics_residual": False,
        "taylor_gate_power": 2,
        "soft_clearing_interface": False,
        "interface_loss_weight": 0.0,
    },
}
VARIANT_ORDER = ("full", "soft_chain", "state_only_hard_chain", "no_residual")


def _folder_seed(path: Path) -> int:
    match = re.search(r"seed(\d+)", path.name)
    if not match:
        raise ValueError(f"Cannot infer seed from {path.name}")
    return int(match.group(1))


def _single_glob(run_dir: Path, pattern: str, required: bool = True) -> Path | None:
    matches = sorted(run_dir.glob(pattern))
    if not matches:
        if required:
            raise FileNotFoundError(f"No {pattern} found in {run_dir}")
        return None
    return matches[0]


def _torch_load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _checkpoint_paths(run_dir: Path) -> tuple[Path, Path]:
    best = run_dir / "pinn_model_best.pt"
    full = run_dir / "pinn_model.pt"
    target = best if best.exists() else full
    if not target.exists():
        raise FileNotFoundError(f"No ES-PINN checkpoint found in {run_dir}")
    return target, full if full.exists() else target


def _discover_runs(
    project_dir: Path,
    expected_seeds: set[int],
    overrides: dict[str, Iterable[str | Path] | str | Path | None] | None,
) -> tuple[dict[str, list[Path]], pd.DataFrame]:
    case_dir = project_dir / "runs" / "case30_restore"
    overrides = overrides or {}
    resolved: dict[str, list[Path]] = {}
    audit_rows = []

    for variant in VARIANT_ORDER:
        value = overrides.get(variant)
        if value is None:
            candidates = list(seed_runs(
                project_dir / "runs", "case30_restore", VARIANT_SPECS[variant]["method"]
            ).values())
        else:
            values = value if isinstance(value, (list, tuple)) else [value]
            candidates = []
            for item in values:
                path = Path(item).expanduser()
                if not path.is_absolute():
                    path = case_dir / path
                candidates.append(path.resolve())

        valid = []
        for run_dir in candidates:
            target, full = _checkpoint_paths(run_dir)
            params_path = _single_glob(run_dir, "pinn_params_*.pkl", required=False)
            if params_path is None:
                warnings.warn(f"Skipping run without parameter file: {run_dir}")
                continue
            ck = _torch_load(target)
            actual_taylor = bool(ck.get("use_taylor_terms", True))
            actual_residual = bool(ck.get("use_physics_residual", True))
            actual_gate_power = int(ck.get("taylor_gate_power", 2))
            actual_soft_interface = bool(
                ck.get("soft_clearing_interface", False)
            )
            actual_interface_weight = float(
                ck.get("interface_loss_weight", 0.0)
            )
            expected = VARIANT_SPECS[variant]
            if ck.get("revision") != REVISION:
                raise RuntimeError(
                    f"{target} has revision={ck.get('revision')!r}; expected {REVISION!r}."
                )
            if actual_taylor != expected["use_taylor_terms"]:
                raise RuntimeError(f"Taylor flag mismatch in {target}")
            if actual_residual != expected["use_physics_residual"]:
                raise RuntimeError(f"Physics-residual flag mismatch in {target}")
            if actual_gate_power != expected["taylor_gate_power"]:
                raise RuntimeError(f"Taylor-gate-power mismatch in {target}")
            if actual_soft_interface != expected["soft_clearing_interface"]:
                raise RuntimeError(f"Clearing-interface flag mismatch in {target}")
            if not np.isclose(
                actual_interface_weight, expected["interface_loss_weight"]
            ):
                raise RuntimeError(f"Interface-loss-weight mismatch in {target}")
            seed = _folder_seed(run_dir)
            valid.append(run_dir.resolve())
            audit_rows.append({
                "variant": variant,
                "label": expected["label"],
                "seed": seed,
                "checkpoint": str(target.resolve()),
                "full_checkpoint": str(full.resolve()),
                "revision": ck.get("revision"),
                "use_taylor_terms": actual_taylor,
                "use_physics_residual": actual_residual,
                "taylor_gate_power": actual_gate_power,
                "soft_clearing_interface": actual_soft_interface,
                "interface_loss_weight": actual_interface_weight,
                "run_dir": str(run_dir.resolve()),
            })

        seeds = [_folder_seed(path) for path in valid]
        duplicates = sorted({seed for seed in seeds if seeds.count(seed) > 1})
        if duplicates:
            raise RuntimeError(
                f"Duplicate {VARIANT_SPECS[variant]['label']} seeds: {duplicates}. "
                "Use run_overrides to select one run per seed."
            )
        if set(seeds) != expected_seeds:
            raise RuntimeError(
                f"{VARIANT_SPECS[variant]['label']} seed set is incomplete: "
                f"found={sorted(seeds)}, expected={sorted(expected_seeds)}"
            )
        resolved[variant] = sorted(valid, key=_folder_seed)

    return resolved, pd.DataFrame(audit_rows)


def _load_training_arrays(run_dir: Path, full_checkpoint: Path) -> tuple[np.ndarray, np.ndarray]:
    x_path = _single_glob(run_dir, "X_train_*.npy", required=False)
    y_path = _single_glob(run_dir, "Y_train_*.npy", required=False)
    X = np.load(x_path) if x_path else None
    Y = np.load(y_path) if y_path else None
    if X is None or Y is None:
        ck = _torch_load(full_checkpoint)
        X = ck.get("X_np") if X is None else X
        Y = ck.get("Y_np") if Y is None else Y
    if X is None or Y is None:
        raise FileNotFoundError(f"Training arrays are unavailable in {run_dir}")
    return np.asarray(X), np.asarray(Y)


def _config_from_training(X: np.ndarray) -> tuple[FaultConfig, np.ndarray, np.ndarray]:
    train_alpha = np.unique(np.round(X[:, 1], 12))
    train_tc = np.unique(np.round(X[:, 2], 12))
    if len(train_alpha) != 51 or len(train_tc) != 51:
        raise ValueError(
            f"Expected a 51 x 51 training grid, got {len(train_alpha)} x {len(train_tc)}"
        )
    cfg = FaultConfig(
        fault_type=4,
        fault_loc=5,
        mech_fault_gen=0,
        alpha_low=float(train_alpha[0]),
        alpha_high=float(train_alpha[-1]),
        n_alpha=len(train_alpha),
        t_fault=0.20,
        t_clear=0.90,
        t_total=2.00,
        dt=0.01,
        clearing_strategy="restore",
        removed_line=None,
        line_fault_lambda=0.50,
        t_clear_sweep=train_tc,
    )
    return cfg, train_alpha, train_tc


def _load_model(
    project_dir: Path, run_dir: Path
) -> tuple[ESPINN, PowerSystem, FaultConfig, np.ndarray, np.ndarray, Path]:
    target, full = _checkpoint_paths(run_dir)
    X, Y = _load_training_arrays(run_dir, full)
    cfg, train_alpha, train_tc = _config_from_training(X)
    params_path = _single_glob(run_dir, "pinn_params_*.pkl")
    with open(params_path, "rb") as handle:
        params = pickle.load(handle)
    system = PowerSystem(project_dir / "systems" / "case30_ieee.json")
    ck = _torch_load(target)
    model = ESPINN(
        X_train=X,
        Y_train=Y,
        layers=ck["_arch_d2"],
        layers_d2=ck["_arch_d2"],
        layers_d3=ck["_arch_d3"],
        params=params,
        delta0_const=system.delta0,
        omega0_const=system.omega0,
        batch_size=min(1024, len(X)),
        n_colloc_d1=1,
        n_colloc_d2=1,
        n_colloc_d3=1,
        siren_w0=float(ck.get("siren_w0", 5.0)),
        taylor_gate_scale=float(ck.get("taylor_gate_scale", 0.10)),
        taylor_gate_power=int(ck.get("taylor_gate_power", 2)),
        detach_taylor_coeffs=bool(ck.get("detach_taylor_coeffs", True)),
        use_taylor_terms=bool(ck.get("use_taylor_terms", True)),
        use_physics_residual=bool(ck.get("use_physics_residual", True)),
        soft_clearing_interface=bool(
            ck.get("soft_clearing_interface", False)
        ),
        interface_loss_weight=float(ck.get("interface_loss_weight", 0.0)),
        boundary_loss_weight=float(ck.get("boundary_loss_weight", 0.0)),
        w_dd=float(ck.get("w_dd", 1.0)),
        w_do=float(ck.get("w_do", 1.0)),
        w_pd=float(ck.get("w_pd", 0.01)),
        w_po=float(ck.get("w_po", 100.0)),
    )
    model.load(str(target), restore_data=False)
    model.eval()
    return model, system, cfg, train_alpha, train_tc, target


def _membership(values: np.ndarray, nodes: np.ndarray, atol: float = 1e-10) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    nodes = np.asarray(nodes, dtype=float)
    return np.any(
        np.isclose(values[:, None], nodes[None, :], atol=atol, rtol=0.0), axis=1
    )


def _grid_pairs(alpha_grid: np.ndarray, tc_grid: np.ndarray) -> np.ndarray:
    alpha_mesh, tc_mesh = np.meshgrid(alpha_grid, tc_grid, indexing="ij")
    return np.column_stack([alpha_mesh.ravel(), tc_mesh.ravel()])


def _interpolate_states(t_source, values, t_target) -> np.ndarray:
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


def _smooth_margin_batch(delta: np.ndarray, beta: float, eps: float) -> np.ndarray:
    delta = np.asarray(delta, dtype=float)
    pair_values = []
    for gi in range(delta.shape[2]):
        for gj in range(gi + 1, delta.shape[2]):
            diff = delta[:, :, gi] - delta[:, :, gj]
            pair_values.append(np.sqrt(diff * diff + eps * eps))
    values = np.concatenate(pair_values, axis=1)
    return logsumexp(beta * values, axis=1) / beta - np.pi


def _load_or_compute_dense_reference(
    project_dir: Path,
    output_dir: Path,
    system: PowerSystem,
    cfg: FaultConfig,
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    beta: float,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Path]:
    pairs = _grid_pairs(alpha_grid, tc_grid)
    candidates = [
        project_dir / "results" / "tables" / "benchmark" /
        "reference_cache" / "case30_restore_ode_dense101_a101_tc101.npz",
        output_dir / "reference_cache" /
        "case30_restore_ode_dense101_a101_tc101.npz",
    ]
    for path in candidates:
        if not path.exists():
            continue
        with np.load(path) as data:
            required = {"pairs", "t", "delta_raw", "omega", "margin"}
            if not required.issubset(data.files):
                continue
            if data["pairs"].shape != pairs.shape or not np.allclose(data["pairs"], pairs):
                continue
            if "beta" in data.files and not np.isclose(float(data["beta"]), beta):
                continue
            if "smooth_abs_eps" in data.files and not np.isclose(
                float(data["smooth_abs_eps"]), eps
            ):
                continue
            if (
                "beta" not in data.files
                and (not np.isclose(beta, 50.0) or not np.isclose(eps, 1.0e-6))
            ):
                continue
            print(f"[REFERENCE CACHE] {path}")
            return (
                np.asarray(data["pairs"], dtype=float),
                np.asarray(data["t"], dtype=float),
                np.asarray(data["delta_raw"], dtype=np.float32),
                np.asarray(data["omega"], dtype=np.float32),
                np.asarray(data["margin"], dtype=np.float32),
                path,
            )

    path = candidates[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    t_eval = np.arange(0.0, cfg.t_total + 0.5 * cfg.dt, cfg.dt)
    delta_rows, omega_rows, margin_rows = [], [], []
    start = time.perf_counter()
    for index, (alpha, tc) in enumerate(pairs, 1):
        trajectory = run_ode_case(system, cfg, float(alpha), float(tc))
        delta = _interpolate_states(trajectory.t, trajectory.delta, t_eval)
        omega = _interpolate_states(trajectory.t, trajectory.omega, t_eval)
        delta_rows.append(delta.astype(np.float32))
        omega_rows.append(omega.astype(np.float32))
        margin_rows.append(float(_smooth_margin_batch(delta[None], beta, eps)[0]))
        if index == 1 or index % 250 == 0 or index == len(pairs):
            print(f"[ODE DENSE] {index}/{len(pairs)} elapsed={time.perf_counter()-start:.1f}s")
    delta_raw = np.stack(delta_rows)
    omega = np.stack(omega_rows)
    margin = np.asarray(margin_rows, dtype=np.float32)
    np.savez_compressed(
        path, pairs=pairs, t=t_eval, delta_raw=delta_raw, omega=omega, margin=margin,
        beta=np.asarray(beta), smooth_abs_eps=np.asarray(eps),
    )
    print(f"[REFERENCE CACHE SAVED] {path}")
    return pairs, t_eval, delta_raw, omega, margin, path


def _class_iou(pred: np.ndarray, ref: np.ndarray, cls: bool) -> float:
    union = np.sum((pred == cls) | (ref == cls))
    return np.nan if union == 0 else float(np.sum((pred == cls) & (ref == cls)) / union)


def _evaluate_dense_run(
    project_dir: Path,
    output_dir: Path,
    variant: str,
    run_dir: Path,
    pairs: np.ndarray,
    t_eval: np.ndarray,
    ode_delta: np.ndarray,
    ode_omega: np.ndarray,
    ode_margin: np.ndarray,
    train_alpha: np.ndarray,
    train_tc: np.ndarray,
    beta: float,
    eps: float,
    case_batch: int,
    force: bool,
) -> tuple[dict, np.ndarray]:
    seed = _folder_seed(run_dir)
    target, _ = _checkpoint_paths(run_dir)
    cache_dir = output_dir / "model_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{variant}_seed{seed}_dense101.npz"
    checkpoint_mtime_ns = int(target.stat().st_mtime_ns)

    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as data:
            valid = (
                {"evaluation_version", "checkpoint_mtime_ns", "beta",
                 "smooth_abs_eps", "summary_json", "model_margin"}.issubset(data.files)
                and
                str(data["evaluation_version"].item()) == EVALUATION_VERSION
                and int(data["checkpoint_mtime_ns"].item()) == checkpoint_mtime_ns
                and np.isclose(float(data["beta"].item()), beta)
                and np.isclose(float(data["smooth_abs_eps"].item()), eps)
                and data["model_margin"].shape == (101, 101)
            )
            if valid:
                row = json.loads(str(data["summary_json"].item()))
                print(f"[DENSE RESUME] {VARIANT_SPECS[variant]['label']} seed={seed}")
                return row, np.asarray(data["model_margin"], dtype=float)

    # Evaluate the selected checkpoint directly. We intentionally do not reuse
    # paper_eval_dense101_cases.csv because older collectors may have written
    # that generic filename for a different model family.
    model, _, _, loaded_train_alpha, loaded_train_tc, _ = _load_model(project_dir, run_dir)
    if not np.allclose(train_alpha, loaded_train_alpha) or not np.allclose(train_tc, loaded_train_tc):
        raise RuntimeError(f"Training-grid mismatch in {run_dir}")

    alpha_train = _membership(pairs[:, 0], train_alpha)
    tc_train = _membership(pairs[:, 1], train_tc)
    heldout = ~(alpha_train & tc_train)
    if int(heldout.sum()) != 7600:
        raise RuntimeError(f"Expected 7,600 held-out pairs, got {int(heldout.sum())}")

    delta_sse = 0.0
    delta_n = 0
    omega_sse = 0.0
    omega_n = 0
    model_margin = np.empty(len(pairs), dtype=float)
    n_time = len(t_eval)
    start = time.perf_counter()

    for begin in range(0, len(pairs), int(case_batch)):
        end = min(begin + int(case_batch), len(pairs))
        batch_pairs = pairs[begin:end]
        n_case = len(batch_pairs)
        X_query = np.column_stack([
            np.tile(t_eval, n_case),
            np.repeat(batch_pairs[:, 0], n_time),
            np.repeat(batch_pairs[:, 1], n_time),
        ])
        delta_pred, omega_pred = model.predict(X_query)
        delta_pred = delta_pred.reshape(n_case, n_time, -1)
        omega_pred = omega_pred.reshape(n_case, n_time, -1)
        model_margin[begin:end] = _smooth_margin_batch(delta_pred, beta, eps)

        local = heldout[begin:end]
        if np.any(local):
            d_error = delta_pred[local] - ode_delta[begin:end][local]
            w_error = omega_pred[local] - ode_omega[begin:end][local]
            delta_sse += float(np.sum(d_error * d_error))
            delta_n += int(d_error.size)
            omega_sse += float(np.sum(w_error * w_error))
            omega_n += int(w_error.size)
        print(
            f"[DENSE] {VARIANT_SPECS[variant]['label']} seed={seed} "
            f"{end}/{len(pairs)} elapsed={time.perf_counter()-start:.1f}s"
        )

    map_model = model_margin[heldout] < 0.0
    map_ode = ode_margin[heldout] < 0.0
    miou = float(np.nanmean([
        _class_iou(map_model, map_ode, True),
        _class_iou(map_model, map_ode, False),
    ]))
    row = {
        "variant": variant,
        "label": VARIANT_SPECS[variant]["label"],
        "seed": seed,
        "n_trajectory_pairs": int(heldout.sum()),
        "n_map_pairs": int(heldout.sum()),
        "delta_rmse_rad": float(np.sqrt(delta_sse / delta_n)),
        "omega_rmse_pu": float(np.sqrt(omega_sse / omega_n)),
        "mean_iou": miou,
        "checkpoint": str(target.resolve()),
    }
    matrix = model_margin.reshape(101, 101)
    np.savez_compressed(
        cache_path,
        evaluation_version=np.asarray(EVALUATION_VERSION),
        checkpoint_mtime_ns=np.asarray(checkpoint_mtime_ns, dtype=np.int64),
        beta=np.asarray(beta),
        smooth_abs_eps=np.asarray(eps),
        summary_json=np.asarray(json.dumps(row)),
        model_margin=matrix.astype(np.float32),
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row, matrix


def _first_transition_index(row: np.ndarray) -> int | None:
    row = np.asarray(row, dtype=float)
    if not np.all(np.isfinite(row)):
        raise ValueError("Coarse margin row contains non-finite values")
    stable = row < 0.0
    if not stable[0]:
        return None
    transitions = np.where(stable[:-1] & (~stable[1:]))[0]
    return None if len(transitions) == 0 else int(transitions[0])


def _refine_first_crossing(
    margin_fn, tc_grid: np.ndarray, coarse_row: np.ndarray, root_xtol: float
) -> tuple[float, str, float, float]:
    tc_grid = np.asarray(tc_grid, dtype=float)
    j = _first_transition_index(coarse_row)
    if j is None:
        f_left = float(margin_fn(tc_grid[0]))
        f_right = float(margin_fn(tc_grid[-1]))
        if f_left >= 0.0:
            return np.nan, "left_censored", np.nan, np.nan
        if f_right < 0.0:
            return np.inf, "right_censored", np.nan, np.nan
        j = 0

    lo_index, hi_index = int(j), int(j + 1)
    f_lo = float(margin_fn(tc_grid[lo_index]))
    f_hi = float(margin_fn(tc_grid[hi_index]))
    while not (f_lo < 0.0 <= f_hi):
        if f_lo >= 0.0 and lo_index > 0:
            hi_index, f_hi = lo_index, f_lo
            lo_index -= 1
            f_lo = float(margin_fn(tc_grid[lo_index]))
            continue
        if f_hi < 0.0 and hi_index < len(tc_grid) - 1:
            lo_index, f_lo = hi_index, f_hi
            hi_index += 1
            f_hi = float(margin_fn(tc_grid[hi_index]))
            continue
        if f_lo >= 0.0:
            return np.nan, "left_censored", np.nan, np.nan
        if f_hi < 0.0:
            return np.inf, "right_censored", np.nan, np.nan
        raise RuntimeError("Could not recover a stable-to-unstable bracket")

    lo, hi = float(tc_grid[lo_index]), float(tc_grid[hi_index])
    root = brentq(margin_fn, lo, hi, xtol=root_xtol, rtol=1e-12, maxiter=100)
    return float(root), "finite", lo, hi


class _HighResolutionODEHardMargin:
    def __init__(self, system, cfg, alpha, ht, tc_max):
        self.system = system
        self.cfg = cfg
        self.ht = float(ht)
        self.t_eval = np.linspace(0.0, cfg.t_total, int(round(cfg.t_total / ht)) + 1)
        self.cache = {}
        x0 = np.concatenate([system.delta0, system.omega0])
        dynamics = build_fault_dynamics(system, cfg, float(alpha))
        self.Y_fault = dynamics.Y_fault
        self.Pm_fault = dynamics.Pm_fault
        self.Y_post = build_post_fault_y_red(system, cfg)
        self.fault_solution = solve_ivp(
            lambda t, x: swing_rhs(system, x, self.Y_fault, self.Pm_fault),
            (cfg.t_fault, float(tc_max)),
            x0,
            dense_output=True,
            rtol=1e-9,
            atol=1e-11,
            max_step=self.ht,
        )
        if not self.fault_solution.success:
            raise RuntimeError(self.fault_solution.message)

    def hard(self, t_clear):
        tc = float(t_clear)
        key = round(tc, 12)
        if key in self.cache:
            return self.cache[key]
        x_tc = self.fault_solution.sol(tc)
        post = solve_ivp(
            lambda t, x: swing_rhs(self.system, x, self.Y_post, self.system.Pm0),
            (tc, self.cfg.t_total),
            x_tc,
            dense_output=True,
            rtol=1e-9,
            atol=1e-11,
            max_step=self.ht,
        )
        if not post.success:
            raise RuntimeError(post.message)
        n_gen = self.system.n_gen
        delta = np.empty((len(self.t_eval), n_gen), dtype=float)
        pre = self.t_eval < self.cfg.t_fault
        fault = (self.t_eval >= self.cfg.t_fault) & (self.t_eval < tc)
        cleared = self.t_eval >= tc
        delta[pre] = self.system.delta0
        if np.any(fault):
            delta[fault] = self.fault_solution.sol(self.t_eval[fault])[:n_gen].T
        if np.any(cleared):
            delta[cleared] = post.sol(self.t_eval[cleared])[:n_gen].T
        value = float(np.max(np.max(delta, axis=1) - np.min(delta, axis=1)) - np.pi)
        self.cache[key] = value
        return value


class _HighResolutionModelSmoothMargin:
    def __init__(self, model, cfg, alpha, ht, beta, eps):
        self.model = model
        self.alpha = float(alpha)
        self.t_eval = np.linspace(0.0, cfg.t_total, int(round(cfg.t_total / ht)) + 1)
        self.beta = float(beta)
        self.eps = float(eps)
        self.cache = {}

    def smooth(self, t_clear):
        tc = float(t_clear)
        key = round(tc, 12)
        if key in self.cache:
            return self.cache[key]
        X = np.column_stack([
            self.t_eval,
            np.full(len(self.t_eval), self.alpha),
            np.full(len(self.t_eval), tc),
        ])
        delta, _ = self.model.predict(X)
        value = float(_smooth_margin_batch(delta[None], self.beta, self.eps)[0])
        self.cache[key] = value
        return value


def _load_or_compute_hard_reference(
    project_dir: Path,
    output_dir: Path,
    system: PowerSystem,
    cfg: FaultConfig,
    alpha_eval: np.ndarray,
    tc_grid: np.ndarray,
    coarse_ode_hard: np.ndarray,
    ht_ref: float,
    root_xtol: float,
    force: bool,
) -> tuple[pd.DataFrame, Path]:
    candidates = [
        project_dir / "results" / "tables" / "highres_cct" /
        "case30_restore_highres_ode_reference.csv",
        output_dir / "case30_restore_ablation_ode_hard_reference.csv",
    ]
    if not force:
        for path in candidates:
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            required = {"alpha", "ode_hard_cct_s"}
            if not required.issubset(frame.columns):
                continue
            if "ht_ref_s" in frame and not np.allclose(frame["ht_ref_s"], ht_ref):
                continue
            if len(frame) != len(alpha_eval):
                continue
            if set(np.round(frame["alpha"], 12)) != set(np.round(alpha_eval, 12)):
                continue
            print(f"[HIGH-RES ODE REFERENCE] {path}")
            return frame.sort_values("alpha").reset_index(drop=True), path

    path = candidates[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.perf_counter()
    for index, alpha in enumerate(alpha_eval, 1):
        alpha_index = int(round(float(alpha) * 100.0))
        evaluator = _HighResolutionODEHardMargin(
            system, cfg, float(alpha), ht_ref, tc_grid[-1]
        )
        root, status, lo, hi = _refine_first_crossing(
            evaluator.hard, tc_grid, coarse_ode_hard[alpha_index], root_xtol
        )
        rows.append({
            "reference_version": EVALUATION_VERSION,
            "alpha": float(alpha),
            "ht_ref_s": float(ht_ref),
            "ode_hard_cct_s": root,
            "hard_status": status,
            "hard_bracket_lo_s": lo,
            "hard_bracket_hi_s": hi,
        })
        pd.DataFrame(rows).to_csv(path, index=False)
        print(
            f"[HIGH-RES ODE] {index}/{len(alpha_eval)} alpha={alpha:.3f} "
            f"CCT={root} elapsed={time.perf_counter()-start:.1f}s"
        )
    return pd.DataFrame(rows), path


def _evaluate_highres_cct(
    project_dir: Path,
    output_dir: Path,
    resolved_runs: dict[str, list[Path]],
    model_maps: dict[tuple[str, int], np.ndarray],
    reference_df: pd.DataFrame,
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    alpha_eval: np.ndarray,
    ht_ref: float,
    beta: float,
    eps: float,
    root_xtol: float,
    force: bool,
) -> pd.DataFrame:
    path = output_dir / "case30_restore_ablation_cct_per_alpha.csv"
    if path.exists() and not force:
        try:
            existing = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            existing = pd.DataFrame()
        required_resume = {
            "evaluation_version", "variant", "seed", "alpha", "ht_ref_s",
            "beta", "smooth_abs_eps", "root_xtol_s", "checkpoint_mtime_ns",
        }
        if required_resume.issubset(existing.columns):
            existing = existing[
                existing["evaluation_version"].eq(EVALUATION_VERSION)
                & np.isclose(existing["ht_ref_s"], ht_ref)
                & np.isclose(existing["beta"], beta)
                & np.isclose(existing["smooth_abs_eps"], eps)
                & np.isclose(existing["root_xtol_s"], root_xtol)
            ].copy()
            existing = existing[
                existing["variant"].isin(VARIANT_ORDER)
            ].copy()
        else:
            existing = pd.DataFrame()
    else:
        existing = pd.DataFrame()
    rows = existing.to_dict("records")
    ref_lookup = reference_df.set_index(np.round(reference_df["alpha"].to_numpy(), 12))

    for variant in VARIANT_ORDER:
        for run_dir in resolved_runs[variant]:
            seed = _folder_seed(run_dir)
            target, _ = _checkpoint_paths(run_dir)
            checkpoint_mtime_ns = int(target.stat().st_mtime_ns)
            prior = existing[
                existing["variant"].eq(variant)
                & existing["seed"].eq(seed)
                & existing["checkpoint_mtime_ns"].eq(checkpoint_mtime_ns)
            ] if not existing.empty else pd.DataFrame()
            if (
                not force
                and len(prior) == len(alpha_eval)
                and set(np.round(prior["alpha"], 12)) == set(np.round(alpha_eval, 12))
            ):
                print(f"[CCT RESUME] {VARIANT_SPECS[variant]['label']} seed={seed}")
                continue

            rows = [
                row for row in rows
                if not (row.get("variant") == variant and int(row.get("seed", -1)) == seed)
            ]
            model, _, cfg, _, _, target = _load_model(project_dir, run_dir)
            coarse_map = model_maps[(variant, seed)]
            local_rows = []
            start = time.perf_counter()
            for index, alpha in enumerate(alpha_eval, 1):
                alpha_index = int(np.where(np.isclose(alpha_grid, alpha))[0][0])
                evaluator = _HighResolutionModelSmoothMargin(
                    model, cfg, float(alpha), ht_ref, beta, eps
                )
                root, status, lo, hi = _refine_first_crossing(
                    evaluator.smooth, tc_grid, coarse_map[alpha_index], root_xtol
                )
                ref = ref_lookup.loc[round(float(alpha), 12)]
                ode_hard = float(ref["ode_hard_cct_s"])
                both_finite = np.isfinite(root) and np.isfinite(ode_hard)
                both_right = np.isposinf(root) and np.isposinf(ode_hard)
                local_rows.append({
                    "evaluation_version": EVALUATION_VERSION,
                    "variant": variant,
                    "label": VARIANT_SPECS[variant]["label"],
                    "seed": seed,
                    "alpha": float(alpha),
                    "ht_ref_s": float(ht_ref),
                    "beta": float(beta),
                    "smooth_abs_eps": float(eps),
                    "root_xtol_s": float(root_xtol),
                    "checkpoint_mtime_ns": checkpoint_mtime_ns,
                    "model_smooth_cct_s": root,
                    "ode_hard_cct_s": ode_hard,
                    "cct_abs_error_ms": (
                        1000.0 * abs(root - ode_hard) if both_finite else np.nan
                    ),
                    "valid_boundary": bool(both_finite or both_right),
                    "model_status": status,
                    "bracket_lo_s": lo,
                    "bracket_hi_s": hi,
                    "checkpoint": str(target.resolve()),
                })
                print(
                    f"[CCT] {VARIANT_SPECS[variant]['label']} seed={seed} "
                    f"{index}/{len(alpha_eval)} alpha={alpha:.3f} "
                    f"elapsed={time.perf_counter()-start:.1f}s"
                )
            rows.extend(local_rows)
            pd.DataFrame(rows).to_csv(path, index=False)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    result = pd.DataFrame(rows).sort_values(["variant", "seed", "alpha"]).reset_index(drop=True)
    result.to_csv(path, index=False)
    return result


def _format_mean_std(
    mean: float, std: float, decimals: int, *, bold: bool = False
) -> str:
    if not np.isfinite(mean):
        return "--"
    body = f"{mean:.{decimals}f} \\pm {std:.{decimals}f}"
    if bold:
        body = f"\\mathbf{{{body}}}"
    return f"${body}$"


def _best_mask(raw: np.ndarray, higher_is_better: bool) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    finite = np.isfinite(raw)
    if not np.any(finite):
        return np.zeros(len(raw), dtype=bool)
    best = np.nanmax(raw) if higher_is_better else np.nanmin(raw)
    return np.isclose(raw, best)


def _write_paper_table(summary: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, Path]:
    summary = summary.set_index("variant").loc[list(VARIANT_ORDER)].reset_index()
    delta_best = _best_mask(summary["delta_rmse_rad_mean"].to_numpy(), False)
    omega_best = _best_mask(summary["omega_rmse_pu_mean"].to_numpy(), False)
    cct_best = _best_mask(summary["hard_cct_mae_ms_mean"].to_numpy(), False)
    miou_best = _best_mask(summary["mean_iou_mean"].to_numpy(), True)
    delta_text = [
        _format_mean_std(m, s, 5, bold=bool(delta_best[i]))
        for i, (m, s) in enumerate(zip(
            summary["delta_rmse_rad_mean"], summary["delta_rmse_rad_std"]
        ))
    ]
    omega_text = [
        _format_mean_std(m, s, 6, bold=bool(omega_best[i]))
        for i, (m, s) in enumerate(zip(
            summary["omega_rmse_pu_mean"], summary["omega_rmse_pu_std"]
        ))
    ]
    cct_text = [
        _format_mean_std(m, s, 2, bold=bool(cct_best[i]))
        for i, (m, s) in enumerate(zip(
            summary["hard_cct_mae_ms_mean"], summary["hard_cct_mae_ms_std"]
        ))
    ]
    miou_text = [
        _format_mean_std(m, s, 4, bold=bool(miou_best[i]))
        for i, (m, s) in enumerate(zip(
            summary["mean_iou_mean"], summary["mean_iou_std"]
        ))
    ]

    paper = pd.DataFrame({
        "Variant": [VARIANT_SPECS[key]["latex_label"] for key in summary["variant"]],
        r"$\mathrm{RMSE}_{\delta}$ (rad)": delta_text,
        r"$\mathrm{RMSE}_{\omega}$ (p.u.)": omega_text,
        "Hard-CCT MAE (ms)": cct_text,
        "mIoU": miou_text,
    })
    coverage_ok = bool(np.allclose(summary["cct_valid_coverage_mean"], 1.0))
    if not coverage_ok:
        paper["CCT coverage"] = [
            _format_mean_std(100.0 * m, 100.0 * s, 1)[:-1] + r"\%$"
            for m, s in zip(
                summary["cct_valid_coverage_mean"], summary["cct_valid_coverage_std"]
            )
        ]
        warnings.warn(
            "At least one variant has incomplete CCT coverage; the generated table "
            "therefore includes a coverage column."
        )

    csv_path = output_dir / "case30_restore_ablation_paper.csv"
    tex_path = output_dir / "case30_restore_ablation_paper.tex"
    paper.to_csv(csv_path, index=False)
    columns = "l" + "c" * (len(paper.columns) - 1)
    caption = (
        "Component ablation on the held-out IEEE 30-bus restore-clearing benchmark. "
        "Trajectory RMSEs and mIoU use the 7,600 parameter pairs in the nested "
        "$101\\times101$ grid that are absent from the $51\\times51$ training grid. "
        "The mIoU comparison uses sampled smooth-margin stability labels. "
        "Hard-CCT MAE uses independently root-refined, 1-ms reduced-ODE hard-margin "
        "boundaries on the finite, uncensored subset of the 50 unseen severity rows. "
        "Values are mean $\\pm$ standard "
        "deviation over five seeds."
    )
    latex = paper.to_latex(index=False, escape=False, column_format=columns)
    latex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        "\\label{tab:case30_restore_ablation}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\resizebox{\\columnwidth}{!}{%\n"
        + latex
        + "}%\n\\end{table}\n"
    )
    tex_path.write_text(latex)
    return paper, tex_path


def evaluate_ablations(
    project_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    expected_seeds: Iterable[int] = range(5),
    run_overrides: dict[str, Iterable[str | Path] | str | Path | None] | None = None,
    force_dense: bool = False,
    force_cct: bool = False,
    model_case_batch: int = 128,
    beta: float = 50.0,
    smooth_abs_eps: float = 1.0e-6,
    ht_ref: float = 1.0e-3,
    root_xtol: float = 1.0e-5,
) -> dict[str, object]:
    """Collect the five-variant, five-seed ablation table without training."""
    project_dir = Path(project_dir).expanduser().resolve()
    if output_dir is None:
        output_dir = project_dir / "results" / "tables" / "ablation"
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_seeds = {int(seed) for seed in expected_seeds}

    resolved_runs, audit = _discover_runs(project_dir, expected_seeds, run_overrides)
    audit_path = output_dir / "case30_restore_ablation_run_audit.csv"
    audit.to_csv(audit_path, index=False)
    print(audit[[
        "label", "seed", "revision", "use_taylor_terms",
        "use_physics_residual", "taylor_gate_power",
        "soft_clearing_interface", "interface_loss_weight",
        "run_dir",
    ]].to_string(index=False))

    context_run = resolved_runs["full"][0]
    context_model, system, cfg, train_alpha, train_tc, _ = _load_model(
        project_dir, context_run
    )
    del context_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    alpha_grid = np.linspace(0.0, 1.0, 101)
    tc_grid = np.linspace(0.50, 1.50, 101)
    pairs, t_eval, ode_delta, ode_omega, ode_margin, dense_reference_path = (
        _load_or_compute_dense_reference(
            project_dir, output_dir, system, cfg, alpha_grid, tc_grid,
            float(beta), float(smooth_abs_eps)
        )
    )

    dense_rows = []
    model_maps: dict[tuple[str, int], np.ndarray] = {}
    for variant in VARIANT_ORDER:
        for run_dir in resolved_runs[variant]:
            row, model_map = _evaluate_dense_run(
                project_dir, output_dir, variant, run_dir, pairs, t_eval,
                ode_delta, ode_omega, ode_margin, train_alpha, train_tc,
                float(beta), float(smooth_abs_eps), int(model_case_batch),
                bool(force_dense),
            )
            dense_rows.append(row)
            model_maps[(variant, _folder_seed(run_dir))] = model_map
    dense_df = pd.DataFrame(dense_rows).sort_values(["variant", "seed"])
    dense_df.to_csv(output_dir / "case30_restore_ablation_dense_by_seed.csv", index=False)

    heldout_alpha = alpha_grid[~_membership(alpha_grid, train_alpha)]
    if len(heldout_alpha) != 50:
        raise RuntimeError(f"Expected 50 unseen severity rows, got {len(heldout_alpha)}")
    coarse_hard = (
        np.max(np.max(ode_delta, axis=2) - np.min(ode_delta, axis=2), axis=1)
        - np.pi
    ).reshape(101, 101)
    hard_reference, hard_reference_path = _load_or_compute_hard_reference(
        project_dir, output_dir, system, cfg, heldout_alpha, tc_grid,
        coarse_hard, float(ht_ref), float(root_xtol), bool(force_cct)
    )
    cct_df = _evaluate_highres_cct(
        project_dir, output_dir, resolved_runs, model_maps, hard_reference,
        alpha_grid, tc_grid, heldout_alpha, float(ht_ref), float(beta),
        float(smooth_abs_eps), float(root_xtol), bool(force_cct),
    )

    cct_seed_rows = []
    for (variant, label, seed), group in cct_df.groupby(
        ["variant", "label", "seed"], sort=False
    ):
        errors = pd.to_numeric(group["cct_abs_error_ms"], errors="coerce")
        valid_errors = errors[np.isfinite(errors)]
        cct_seed_rows.append({
            "variant": variant,
            "label": label,
            "seed": int(seed),
            "hard_cct_mae_ms": float(valid_errors.mean()) if len(valid_errors) else np.nan,
            "hard_cct_p95_ms": float(valid_errors.quantile(0.95)) if len(valid_errors) else np.nan,
            "cct_valid_coverage": float(group["valid_boundary"].astype(bool).mean()),
            "n_finite_cct_rows": int(len(valid_errors)),
        })
    cct_seed_df = pd.DataFrame(cct_seed_rows)
    by_seed = dense_df.merge(cct_seed_df, on=["variant", "label", "seed"], how="inner")
    by_seed = by_seed.sort_values(["variant", "seed"]).reset_index(drop=True)
    by_seed_path = output_dir / "case30_restore_ablation_by_seed.csv"
    by_seed.to_csv(by_seed_path, index=False)

    metrics = [
        "delta_rmse_rad", "omega_rmse_pu", "mean_iou",
        "hard_cct_mae_ms", "hard_cct_p95_ms", "cct_valid_coverage",
    ]
    summary_rows = []
    for variant in VARIANT_ORDER:
        group = by_seed[by_seed["variant"].eq(variant)]
        row = {
            "variant": variant,
            "label": VARIANT_SPECS[variant]["label"],
            "n_seeds": int(len(group)),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        row["n_trajectory_pairs_per_seed"] = int(group["n_trajectory_pairs"].min())
        row["n_cct_rows_per_seed"] = int(group["n_finite_cct_rows"].min())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "case30_restore_ablation_summary.csv"
    summary.to_csv(summary_path, index=False)
    paper, tex_path = _write_paper_table(summary, output_dir)

    print(f"[SAVED] {by_seed_path}")
    print(f"[SAVED] {summary_path}")
    print(f"[SAVED] {tex_path}")
    return {
        "run_audit": audit,
        "dense_by_seed": dense_df,
        "cct_per_alpha": cct_df,
        "by_seed": by_seed,
        "summary": summary,
        "paper_table": paper,
        "output_dir": output_dir,
        "latex_path": tex_path,
        "dense_reference_path": dense_reference_path,
        "hard_reference_path": hard_reference_path,
    }


