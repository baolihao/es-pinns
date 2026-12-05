"""Low-data multi-fault experiment: fault families, nested scenario subsets,
cached references and boundary scoring for separate and MoE ES-PINNs.
"""

from __future__ import annotations

import os
import pickle
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from es_pinns.data.ode import ODEDataGenerator
from es_pinns.faults import FaultConfig
from es_pinns.metrics import (
    cct_error_summary,
    stability_map_metrics,
    stable_map_from_margin,
)
from es_pinns.simulation import run_ode_case
from es_pinns.stability import (
    compute_smooth_margin_map,
    compute_smooth_margin_sensitivity,
)
from es_pinns.system import PowerSystem

def build_context(config: dict, runs_root: str | Path) -> SimpleNamespace:
    """Fault families, system and cache directories of the low-data experiment.

    ``config`` is ``configs/case30_low_data.yaml``; outputs go to
    ``<runs_root>/case30_low_data/``.
    """
    from es_pinns.config import system_path

    system = PowerSystem(system_path(config))
    run_root = Path(runs_root) / "case30_low_data"
    run_root.mkdir(parents=True, exist_ok=True)
    cfg_by_ft: dict[int, FaultConfig] = {}
    labels: dict[int, str] = {}
    for ft, family in config["families"].items():
        family = dict(family)
        labels[int(ft)] = family.pop("label")
        alpha_low, alpha_high, n_alpha = config["fault"]["alpha"]
        start, stop, num = family.pop("t_clear_sweep")
        removed = family.pop("removed_line")
        shared = {k: v for k, v in config["fault"].items() if k != "alpha"}
        cfg_by_ft[int(ft)] = FaultConfig(
            fault_type=int(ft),
            alpha_low=float(alpha_low),
            alpha_high=float(alpha_high),
            n_alpha=int(n_alpha),
            removed_line=None if removed is None else tuple(removed),
            t_clear_sweep=np.linspace(float(start), float(stop), int(num)),
            **shared,
            **family,
        )
    return SimpleNamespace(
        system=system,
        cfg_by_ft=cfg_by_ft,
        labels=labels,
        fractions=tuple(float(f) for f in config["fractions"]),
        run_root=run_root,
        shared_data_dir=run_root / "_data",
        subset_dir=run_root / "_subsets",
        reference_dir=run_root / "_reference",
    )


def set_global_seed(seed: int) -> int:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def safe_batch_size(n_rows: int, requested: int) -> int:
    if int(n_rows) <= 0:
        raise ValueError("Cannot build a batch for an empty dataset.")
    return min(int(n_rows), int(requested))


def format_fraction(fraction: float) -> str:
    return f"frac{int(round(100 * float(fraction))):03d}"


def _data_paths(directory: Path, cfg: FaultConfig) -> tuple[Path, Path, Path]:
    tag = cfg.tag
    return (
        directory / f"X_train_{tag}.npy",
        directory / f"Y_train_{tag}.npy",
        directory / f"pinn_params_{tag}.pkl",
    )


def _complete_data_dir(directory: Path, cfg: FaultConfig) -> bool:
    return all(path.exists() for path in _data_paths(directory, cfg))


def load_or_generate_full_data(
    context: SimpleNamespace,
    *,
    regenerate: bool = False,
) -> tuple[dict, dict, dict, dict, dict]:
    """Load (or generate once) the full training set of every fault family."""
    context.shared_data_dir.mkdir(parents=True, exist_ok=True)

    x_by_ft, y_by_ft, params_by_ft = {}, {}, {}
    delta0_by_ft, omega0_by_ft = {}, {}
    for ft, cfg in context.cfg_by_ft.items():
        source = context.shared_data_dir
        if regenerate or not _complete_data_dir(source, cfg):
            generator = ODEDataGenerator(context.system, cfg)
            x_train, y_train, _ = generator.generate()
            generator.save(x_train, y_train, source)
        x_path, y_path, params_path = _data_paths(source, cfg)
        x_train = np.load(x_path)
        y_train = np.load(y_path)
        with params_path.open("rb") as handle:
            params = pickle.load(handle)
        if cfg.clearing_strategy != "restore" and "Y_red_post" not in params:
            params["Y_red_post"] = ODEDataGenerator(
                context.system, cfg
            )._build_Y_red_post()

        x_by_ft[ft] = x_train
        y_by_ft[ft] = y_train
        params_by_ft[ft] = params
        delta0_by_ft[ft] = context.system.delta0.copy()
        omega0_by_ft[ft] = context.system.omega0.copy()
        print(
            f"ft={ft} data={source} X={x_train.shape} Y={y_train.shape}"
        )
    return x_by_ft, y_by_ft, params_by_ft, delta0_by_ft, omega0_by_ft


def _scenario_keys(x: np.ndarray, decimals: int = 10) -> np.ndarray:
    x = np.asarray(x)
    return np.column_stack(
        [
            np.round(x[:, 1].astype(float), decimals),
            np.round(x[:, 2].astype(float), decimals),
        ]
    )


def nested_scenario_subset(
    context: SimpleNamespace,
    ft: int,
    x: np.ndarray,
    y: np.ndarray,
    fraction: float,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Select nested, alpha-stratified complete ODE scenarios."""
    if not (0.0 < float(fraction) <= 1.0):
        raise ValueError("fraction must be in (0, 1].")
    context.subset_dir.mkdir(parents=True, exist_ok=True)
    cfg_tag = context.cfg_by_ft[int(ft)].tag
    subset_path = (
        context.subset_dir
        / f"{cfg_tag}_{format_fraction(fraction)}_seed{int(seed)}.npz"
    )
    keys = _scenario_keys(x)
    unique_keys = np.unique(keys, axis=0)

    if subset_path.exists():
        with np.load(subset_path) as saved:
            chosen_keys = np.asarray(saved["scenario_keys"], dtype=float)
    else:
        rng = np.random.default_rng(int(seed) * 1000 + int(ft))
        selected = []
        for alpha in np.unique(unique_keys[:, 0]):
            candidates = unique_keys[unique_keys[:, 0] == alpha]
            order = rng.permutation(len(candidates))
            n_take = max(1, int(round(float(fraction) * len(candidates))))
            selected.append(candidates[order[:n_take]])
        chosen_keys = np.concatenate(selected, axis=0)
        tmp = subset_path.with_name(
            f".{subset_path.stem}.{os.getpid()}.npz"
        )
        np.savez_compressed(tmp, scenario_keys=chosen_keys)
        os.replace(tmp, subset_path)

    keep = np.zeros(len(x), dtype=bool)
    for alpha, t_clear in chosen_keys:
        keep |= (keys[:, 0] == alpha) & (keys[:, 1] == t_clear)
    return (
        np.asarray(x)[keep].copy(),
        np.asarray(y)[keep].copy(),
        {
            "n_rows": int(np.sum(keep)),
            "n_scenarios": int(len(chosen_keys)),
            "n_scenarios_full": int(len(unique_keys)),
            "subset_path": str(subset_path),
        },
    )


def unique_parameter_count(model) -> int:
    """Count each trainable tensor once, including shared MoE tensors once."""
    if hasattr(model, "_nn_p"):
        parameters: Iterable[torch.nn.Parameter] = model._nn_p
    else:
        parameters = model.parameters()
    unique = {}
    for parameter in parameters:
        if parameter.requires_grad:
            unique[id(parameter)] = parameter
    return int(sum(parameter.numel() for parameter in unique.values()))


def synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def checkpoint_size_mb(path: str | Path) -> float:
    path = Path(path)
    return float(path.stat().st_size / (1024.0**2)) if path.exists() else np.nan


def upsert_csv(path: str | Path, rows: list[dict], keys: list[str]) -> None:
    """Atomically append/update completed-run rows."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    merged = pd.concat([old, new], ignore_index=True, sort=False)
    available = [key for key in keys if key in merged.columns]
    if available:
        merged = merged.drop_duplicates(available, keep="last")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    merged.to_csv(tmp, index=False)
    os.replace(tmp, path)


def csv_has_row(path: str | Path, **conditions) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    if frame.empty or any(key not in frame for key in conditions):
        return False
    mask = np.ones(len(frame), dtype=bool)
    for key, value in conditions.items():
        if isinstance(value, float):
            mask &= np.isclose(
                pd.to_numeric(frame[key], errors="coerce"), value
            )
        else:
            mask &= frame[key].astype(str).eq(str(value))
    return bool(np.any(mask))


def load_or_compute_boundary_reference(
    context: SimpleNamespace,
    ft: int,
    *,
    n_alpha: int = 31,
    n_tclear: int = 31,
    threshold_deg: float = 180.0,
    beta: float = 50.0,
    smooth_abs_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    context.reference_dir.mkdir(parents=True, exist_ok=True)
    cfg = context.cfg_by_ft[int(ft)]
    path = (
        context.reference_dir
        / f"{cfg.tag}_a{int(n_alpha)}_tc{int(n_tclear)}.npz"
    )
    if path.exists():
        with np.load(path) as saved:
            return (
                saved["alpha_grid"],
                saved["tc_grid"],
                saved["cct_ode"],
                saved["margin_ode"],
            )

    alpha_grid = np.linspace(cfg.alpha_low, cfg.alpha_high, int(n_alpha))
    tc_grid = np.linspace(
        float(cfg.t_clears[0]), float(cfg.t_clears[-1]), int(n_tclear)
    )
    runner = lambda alpha, tc: run_ode_case(
        context.system, cfg, float(alpha), float(tc)
    )
    cct_ode, margin_ode = compute_smooth_margin_map(
        runner,
        alpha_grid,
        tc_grid,
        threshold_deg=threshold_deg,
        beta=beta,
        smooth_abs_eps=smooth_abs_eps,
        verbose=False,
        label=f"ODE-SMOOTH-ft{int(ft)}",
    )
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        alpha_grid=alpha_grid,
        tc_grid=tc_grid,
        cct_ode=cct_ode,
        margin_ode=margin_ode,
    )
    os.replace(tmp, path)
    return alpha_grid, tc_grid, cct_ode, margin_ode


def evaluate_boundary_model(
    context: SimpleNamespace,
    model,
    ft: int,
    *,
    model_kind: str,
    fraction: float,
    seed: int,
) -> dict:
    """Evaluate one model/task on the shared 31 x 31 boundary grid."""
    cfg = context.cfg_by_ft[int(ft)]
    alpha, tc, cct_ode, margin_ode = load_or_compute_boundary_reference(
        context, int(ft)
    )
    _, cct_model, margin_model, _, _, _ = compute_smooth_margin_sensitivity(
        model,
        cfg,
        alpha_grid=alpha,
        tc_grid=tc,
        threshold_deg=180.0,
        beta=50.0,
        smooth_abs_eps=1e-6,
        verbose=False,
    )
    cct = cct_error_summary(cct_model, cct_ode)
    stability = stability_map_metrics(
        stable_map_from_margin(margin_model),
        stable_map_from_margin(margin_ode),
    )
    coverage = (
        (cct.n_valid + cct.n_both_unbounded) / len(alpha)
        if len(alpha)
        else np.nan
    )
    return {
        "model_kind": str(model_kind),
        "fraction": float(fraction),
        "seed": int(seed),
        "fault_type": int(ft),
        "fault_label": context.labels[int(ft)],
        "cct_mae_ms": float(cct.mean_abs_ms),
        "cct_max_ms": float(cct.max_abs_ms),
        "cct_valid_coverage": float(coverage),
        "map_mean_iou": float(stability.mean_iou),
        "map_accuracy": float(stability.accuracy),
    }
