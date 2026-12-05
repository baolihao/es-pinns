"""Training loops with off-grid validation and best-checkpoint selection.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from es_pinns.faults import FaultConfig
from es_pinns.metrics import trajectory_error
from es_pinns.simulation import run_moe_case, run_ode_case, run_pinn_case


@dataclass(frozen=True)
class ValidationCase:
    """One held-out trajectory used for checkpoint selection."""

    alpha: float
    t_clear: float


def make_off_grid_validation_cases(
    cfg: FaultConfig,
    alpha_anchors: Sequence[float] = (0.10, 0.50, 0.90),
) -> list[ValidationCase]:
    """
    Build a small off-grid validation set inside the training domain.

    The anchors pick weak, middle, and strong fault magnitudes.  Each anchor is
    nudged by a fraction of the alpha/t_clear grid spacing so the validation
    cases are not exact training grid points when the ODE data is generated
    from regular sweeps.
    """
    alphas = np.asarray(cfg.alphas, dtype=float)
    alpha_step = float(np.min(np.diff(alphas))) if len(alphas) > 1 else 1e-3
    alpha_offsets = (0.25, 0.50, -0.25)
    alpha_vals = [
        np.clip(anchor + offset * alpha_step, cfg.alpha_low, cfg.alpha_high)
        for anchor, offset in zip(alpha_anchors, alpha_offsets)
    ]

    t_clears = np.asarray(cfg.t_clears, dtype=float)
    if len(t_clears) >= 5:
        tc_step = float(np.min(np.diff(t_clears)))
        tc_vals = [
            np.clip(t_clears[0] + 0.50 * tc_step, t_clears[0], t_clears[-1]),
            np.clip(t_clears[len(t_clears) // 2] + 0.50 * tc_step,
                    t_clears[0], t_clears[-1]),
            np.clip(t_clears[-1] - 0.50 * tc_step, t_clears[0], t_clears[-1]),
        ]
    elif len(t_clears) > 1:
        tc_min = float(t_clears[0])
        tc_max = float(t_clears[-1])
        tc_span = max(tc_max - tc_min, 1e-9)
        tc_vals = [
            tc_min + 0.25 * tc_span,
            tc_min + 0.50 * tc_span,
            tc_min + 0.75 * tc_span,
        ]
    else:
        tc_vals = [float(t_clears[0])] * len(alpha_vals)

    return [
        ValidationCase(alpha=float(alpha), t_clear=float(t_clear))
        for alpha, t_clear in zip(alpha_vals, tc_vals)
    ]


def build_ode_validation_references(system, cfg: FaultConfig,
                                    cases: Iterable[ValidationCase]) -> dict[ValidationCase, object]:
    """Pre-compute ODE references for validation checkpoint selection."""
    return {
        case: run_ode_case(system, cfg, case.alpha, case.t_clear)
        for case in cases
    }


def _coi_reference(delta: np.ndarray, inertia: np.ndarray) -> np.ndarray:
    """Remove the inertia-weighted center-of-inertia rotor angle."""
    weights = np.asarray(inertia, dtype=float)
    weights = weights / np.sum(weights)
    values = np.asarray(delta, dtype=float)
    return values - np.sum(values * weights[None, :], axis=1, keepdims=True)


def validation_score(
    model,
    cfg: FaultConfig,
    references: dict[ValidationCase, object],
    *,
    system=None,
):
    """
    Score a model against ODE references.

    Returns a scalar mean score and per-case rows:
    ``(case, mean_delta_rmse, mean_omega_rmse, total)``.
    """
    model._rebuild_ic_cache_nograd()
    rows = []
    for case, ode_traj in references.items():
        pinn_traj = run_pinn_case(model, cfg, case.alpha, case.t_clear)
        err = trajectory_error(ode_traj, pinn_traj)
        if system is None:
            delta_rmse = float(np.mean(err.rmse_delta))
        else:
            ode_delta = _coi_reference(ode_traj.delta, system.H)
            pinn_delta = _coi_reference(pinn_traj.delta, system.H)
            delta_rmse = float(np.sqrt(np.mean((pinn_delta - ode_delta) ** 2)))
        omega_rmse = float(np.mean(err.rmse_omega))
        rows.append((case, delta_rmse, omega_rmse, delta_rmse + omega_rmse))
    score = float(np.mean([row[-1] for row in rows]))
    return score, rows


def build_moe_ode_validation_references(
    system,
    cfg_by_fault_type: Mapping[int, FaultConfig],
    validation_cases_by_fault_type: Mapping[int, Sequence[ValidationCase]] | None = None,
) -> dict[tuple[int, ValidationCase], object]:
    """Pre-compute ODE references for MoE checkpoint selection."""
    references = {}
    for ft, cfg in cfg_by_fault_type.items():
        cases = (
            list(validation_cases_by_fault_type[ft])
            if validation_cases_by_fault_type and ft in validation_cases_by_fault_type
            else make_off_grid_validation_cases(cfg)
        )
        for case in cases:
            references[(int(ft), case)] = run_ode_case(
                system, cfg, case.alpha, case.t_clear)
    return references


def validation_score_moe(
    model,
    cfg_by_fault_type: Mapping[int, FaultConfig],
    references: dict[tuple[int, ValidationCase], object],
):
    """
    Score a MoE model against ODE references.

    Returns a scalar mean score and per-case rows:
    ``(fault_type, case, mean_delta_rmse, mean_omega_rmse, total)``.
    """
    if hasattr(model, "_rebuild_ic_cache_nograd"):
        model._rebuild_ic_cache_nograd()
    rows = []
    for (ft, case), ode_traj in references.items():
        cfg = cfg_by_fault_type[int(ft)]
        moe_traj = run_moe_case(model, cfg, case.alpha, case.t_clear)
        err = trajectory_error(ode_traj, moe_traj)
        delta_rmse = float(np.mean(err.rmse_delta))
        omega_rmse = float(np.mean(err.rmse_omega))
        rows.append((int(ft), case, delta_rmse, omega_rmse, delta_rmse + omega_rmse))
    score = float(np.mean([row[-1] for row in rows]))
    return score, rows


def _format_validation_rows(rows) -> str:
    return "; ".join(
        f"a={case.alpha:.3f},tc={case.t_clear:.3f}:"
        f"d={delta_rmse:.2e},o={omega_rmse:.2e}"
        for case, delta_rmse, omega_rmse, _ in rows
    )


def _format_moe_validation_rows(rows) -> str:
    return "; ".join(
        f"ft={ft},a={case.alpha:.3f},tc={case.t_clear:.3f}:"
        f"d={delta_rmse:.2e},o={omega_rmse:.2e}"
        for ft, case, delta_rmse, omega_rmse, _ in rows
    )


def _validate_and_maybe_save(
    model,
    system,
    cfg: FaultConfig,
    references: dict[ValidationCase, object],
    label: str,
    best_score: float,
    best_model_path: Path,
) -> float:
    score, rows = validation_score(
        model, cfg, references, system=system
    )
    print(f"[VAL] {label} score={score:.3e} | {_format_validation_rows(rows)}")
    if score < best_score:
        best_score = score
        model.save(str(best_model_path), include_data=False)
        print(f"[VAL] new best -> {best_model_path}")
    return best_score


def _validate_moe_and_maybe_save(
    model,
    cfg_by_fault_type: Mapping[int, FaultConfig],
    references: dict[tuple[int, ValidationCase], object],
    label: str,
    best_score: float,
    best_model_path: Path,
) -> float:
    score, rows = validation_score_moe(model, cfg_by_fault_type, references)
    print(f"[MoE VAL] {label} score={score:.3e} | {_format_moe_validation_rows(rows)}")
    if score < best_score:
        best_score = score
        model.save(str(best_model_path), include_data=False)
        print(f"[MoE VAL] new best -> {best_model_path}")
    return best_score


def train_staged_with_validation(
    model,
    system,
    cfg: FaultConfig,
    model_path: str | Path,
    best_model_path: str | Path,
    validation_cases: Sequence[ValidationCase] | None = None,
    run_loss_calibration: bool = True,
    calibration_batches: int = 100,
    n1: int = 300,
    n2: int = 3000,
    n3: int = 8000,
    n4: int = 45000,
    lr1: float = 1e-3,
    lr2: float = 1e-3,
    lr3: float = 7e-4,
    lr4: float = 7e-5,
    stage4_batch_size: int = 32768,
    validate_every: int = 5000,
    run_lbfgs: bool = False,
) -> dict:
    """
    Train with D1/D2/D3 warm-up, then select the best joint checkpoint.

    The selected checkpoint is based on held-out ODE trajectories rather than
    the final epoch.  At the end, ``model_path`` is exported from the selected
    checkpoint so downstream plotting can load a single final file.
    """
    model_path = Path(model_path)
    best_model_path = Path(best_model_path)
    cases = list(validation_cases or make_off_grid_validation_cases(cfg))
    references = build_ode_validation_references(system, cfg, cases)
    training_start = time.perf_counter()

    if run_loss_calibration:
        model.calibrate_loss_weights(n_epochs=calibration_batches)

    model.train_staged(
        n1=n1,
        n2=n2,
        n3=n3,
        n4=0,
        lr1=lr1,
        lr2=lr2,
        lr3=lr3,
        lr4=lr4,
        lbfgs=False,
        stage3_all_domains=False,
    )

    best_score = np.inf
    best_score = _validate_and_maybe_save(
        model, system, cfg, references, "after stage3", best_score, best_model_path)

    model._set_trainable(dnn1=True, dnn2=True, dnn3=True)
    old_batch_size = model.batch_size
    model.batch_size = min(model.N, int(stage4_batch_size))
    if model.batch_size != old_batch_size:
        print(f"[STAGE 4] temporary batch_size: {old_batch_size} -> {model.batch_size}")

    opt = model._make_adam(lr=lr4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(n4, 1), eta_min=lr4 * 1e-2)

    try:
        print(f"[STAGE 4:JointBest] {n4} Adam epochs  lr={lr4}  batch={model.batch_size}")
        for epoch in range(1, n4 + 1):
            if hasattr(model, "_set_colloc_mg_progress"):
                model._set_colloc_mg_progress(epoch / max(n4, 1))
            model._rebuild_ic_cache_nograd()
            X_b, Y_b = model._get_batch()
            opt.zero_grad()
            total, ldd, ldo, lrd, lro = model.loss_func(X_b, Y_b)
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model._nn_p if p.requires_grad],
                max_norm=1.0,
            )
            opt.step()
            sched.step()

            if epoch % 500 == 0:
                model._rebuild_ic_cache_nograd()
                full_data_loss = model._compute_data_loss_only(
                    model.X_full, model.Y_full)
                print(
                    f"  [4:JointBest] ep {epoch:6d}"
                    f" | total {total.item():.3e}"
                    f" | Ldelta_data {ldd.item():.3e}"
                    f" Lomega_data {ldo.item():.3e}"
                    f" | LRd {lrd.item():.3e} LRo {lro.item():.3e}"
                    f" | full {full_data_loss.item():.3e}"
                    f" | lr {sched.get_last_lr()[0]:.2e}"
                )

            if epoch % validate_every == 0 or epoch == n4:
                best_score = _validate_and_maybe_save(
                    model, system, cfg, references, f"stage4 ep {epoch}",
                    best_score, best_model_path)
    finally:
        model.batch_size = old_batch_size
        if hasattr(model, "_set_colloc_mg_progress"):
            model._set_colloc_mg_progress(1.0)

    if run_lbfgs:
        model._run_lbfgs()
        best_score = _validate_and_maybe_save(
            model, system, cfg, references, "after LBFGS", best_score, best_model_path)

    if best_model_path.exists():
        model.load(str(best_model_path), restore_data=False)
    model.save(str(model_path))

    return {
        "best_score": best_score,
        "training_seconds": time.perf_counter() - training_start,
        "validation_cases": cases,
        "model_path": model_path,
        "best_model_path": best_model_path,
    }


def train_joint_with_validation(
    model,
    system,
    cfg: FaultConfig,
    model_path: str | Path,
    best_model_path: str | Path,
    validation_cases: Sequence[ValidationCase] | None = None,
    run_loss_calibration: bool = True,
    calibration_batches: int = 100,
    n1: int = 500,
    n2: int = 3500,
    n3: int = 5000,
    n4: int = 51000,
    lr1: float = 1e-3,
    lr2: float = 1e-3,
    lr3: float = 7e-4,
    lr4: float = 7e-5,
    stage4_batch_size: int = 16384,
    validate_every: int = 5000,
    run_lbfgs: bool = False,
) -> dict:
    """Train all domains jointly with fixed collocation budgets.

    This is the no-curriculum baseline protocol: no domain warm-up and no
    progressive collocation growth. Learning-rate phases preserve the common
    60k-update optimization budget used by the Case 30 experiments.
    """
    model_path = Path(model_path)
    best_model_path = Path(best_model_path)
    cases = list(validation_cases or make_off_grid_validation_cases(cfg))
    references = build_ode_validation_references(system, cfg, cases)
    training_start = time.perf_counter()

    model._colloc_mg_enabled = False
    model._colloc_mg_frac = 1.0
    model._set_trainable(dnn1=True, dnn2=True, dnn3=True)

    if run_loss_calibration:
        model.calibrate_loss_weights(n_epochs=calibration_batches)

    best_score = np.inf
    phases = (
        ("Joint-1", n1, lr1, model.batch_size, None),
        ("Joint-2", n2, lr2, model.batch_size, None),
        ("Joint-3", n3, lr3, model.batch_size, None),
        ("Joint-4", n4, lr4, min(model.N, int(stage4_batch_size)), validate_every),
    )

    for name, n_epochs, lr, batch_size, interval in phases:
        old_batch_size = model.batch_size
        model.batch_size = min(model.N, int(batch_size))
        optimizer = model._make_adam(lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(n_epochs, 1), eta_min=lr * 1e-2
        )
        print(
            f"[{name}:NoCurriculum] {n_epochs} Adam epochs "
            f"lr={lr:.2e} batch={model.batch_size}"
        )
        try:
            for epoch in range(1, n_epochs + 1):
                model._rebuild_ic_cache_nograd()
                X_b, Y_b = model._get_batch()
                optimizer.zero_grad()
                total, ldd, ldo, lrd, lro = model.loss_func(X_b, Y_b)
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model._nn_p if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                scheduler.step()

                if epoch % 500 == 0:
                    model._rebuild_ic_cache_nograd()
                    full_loss = model._compute_data_loss_only(
                        model.X_full, model.Y_full
                    )
                    print(
                        f"  [{name}] ep {epoch:6d}"
                        f" | total {total.item():.3e}"
                        f" | Ldelta {ldd.item():.3e} Lomega {ldo.item():.3e}"
                        f" | LRd {lrd.item():.3e} LRo {lro.item():.3e}"
                        f" | full {full_loss.item():.3e}"
                        f" | lr {scheduler.get_last_lr()[0]:.2e}"
                    )

                should_validate = epoch == n_epochs
                if interval is not None and epoch % interval == 0:
                    should_validate = True
                if should_validate:
                    best_score = _validate_and_maybe_save(
                        model,
                        system,
                        cfg,
                        references,
                        f"{name} ep {epoch}",
                        best_score,
                        best_model_path,
                    )
        finally:
            model.batch_size = old_batch_size

    if run_lbfgs:
        model._run_lbfgs()
        best_score = _validate_and_maybe_save(
            model,
            system,
            cfg,
            references,
            "after LBFGS",
            best_score,
            best_model_path,
        )

    if best_model_path.exists():
        model.load(str(best_model_path), restore_data=False)
    model.save(str(model_path))

    return {
        "best_score": best_score,
        "training_seconds": time.perf_counter() - training_start,
        "validation_cases": cases,
        "model_path": model_path,
        "best_model_path": best_model_path,
        "training_recipe": "joint_fixed_collocation_no_curriculum",
    }


def train_moe_staged_with_validation(
    model,
    system,
    cfg_by_fault_type: Mapping[int, FaultConfig],
    model_path: str | Path,
    best_model_path: str | Path,
    validation_cases_by_fault_type: Mapping[int, Sequence[ValidationCase]] | None = None,
    run_loss_calibration: bool = True,
    calibration_batches: int = 100,
    calibration_batch_size: int | None = None,
    calibration_colloc_scale: float | None = None,
    n1: int = 300,
    n2: int = 3000,
    n3: int = 8000,
    n4: int = 45000,
    lr1: float = 1e-3,
    lr2: float = 1e-3,
    lr3: float = 7e-4,
    lr4: float = 7e-5,
    stage4_batch_size: int = 32768,
    validate_every: int = 5000,
    run_lbfgs: bool = False,
) -> dict:
    """
    MoE version of the staged training wrapper.

    ``cfg_by_fault_type`` must contain one ``FaultConfig`` per MoE fault type.
    The held-out score averages the same trajectory metric over all listed
    fault types and validation cases.

    ``calibration_batch_size`` and ``calibration_colloc_scale`` only shrink the
    dry-run gradient-norm calibration pass.  They do not change the formal
    training batches or collocation counts used by the staged optimizer.
    """
    model_path = Path(model_path)
    best_model_path = Path(best_model_path)
    references = build_moe_ode_validation_references(
        system, cfg_by_fault_type, validation_cases_by_fault_type)

    if run_loss_calibration:
        old_batch_size = model.batch_size
        old_colloc = (
            model.n_colloc_d1,
            model.n_colloc_d2,
            model.n_colloc_d3,
        )
        try:
            if calibration_batch_size is not None:
                model.batch_size = min(
                    old_batch_size,
                    max(1, int(calibration_batch_size)),
                )
                print(
                    "[MoE CALIBRATE] temporary batch_size: "
                    f"{old_batch_size} -> {model.batch_size}"
                )
            if calibration_colloc_scale is not None:
                scale = float(calibration_colloc_scale)
                model.n_colloc_d1 = max(1, int(old_colloc[0] * scale))
                model.n_colloc_d2 = max(1, int(old_colloc[1] * scale))
                model.n_colloc_d3 = max(1, int(old_colloc[2] * scale))
                print(
                    "[MoE CALIBRATE] temporary collocation: "
                    f"{old_colloc} -> "
                    f"{(model.n_colloc_d1, model.n_colloc_d2, model.n_colloc_d3)}"
                )
            model.calibrate_loss_weights(n_epochs=calibration_batches)
        finally:
            model.batch_size = old_batch_size
            (
                model.n_colloc_d1,
                model.n_colloc_d2,
                model.n_colloc_d3,
            ) = old_colloc

    model.train_staged(
        n1=n1,
        n2=n2,
        n3=n3,
        n4=0,
        lr1=lr1,
        lr2=lr2,
        lr3=lr3,
        lr4=lr4,
        lbfgs=False,
        stage3_all_domains=False,
    )

    best_score = np.inf
    best_score = _validate_moe_and_maybe_save(
        model, cfg_by_fault_type, references,
        "after stage3", best_score, best_model_path)

    model._set_trainable_domains(d1=True, d2=True, d3=True)
    old_batch_size = model.batch_size
    model.batch_size = min(model.N, int(stage4_batch_size))
    if model.batch_size != old_batch_size:
        print(f"[MoE STAGE 4] temporary batch_size: {old_batch_size} -> {model.batch_size}")

    opt = model._make_adam(lr=lr4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(n4, 1), eta_min=lr4 * 1e-2)

    try:
        print(f"[MoE STAGE 4:JointBest] {n4} Adam epochs  lr={lr4}  batch={model.batch_size}")
        for epoch in range(1, n4 + 1):
            if hasattr(model, "_set_colloc_mg_progress"):
                model._set_colloc_mg_progress(epoch / max(n4, 1))
            opt.zero_grad()
            total, ldd, ldo, lrd, lro = model.loss_func(live_ic=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model._active_trainable_params(), max_norm=1.0)
            opt.step()
            sched.step()

            if epoch % 500 == 0:
                full_data_loss = model._compute_data_loss_only()
                print(
                    f"  [MoE 4:JointBest] ep {epoch:6d}"
                    f" | total {total.item():.3e}"
                    f" | Ldelta_data {ldd.item():.3e}"
                    f" Lomega_data {ldo.item():.3e}"
                    f" | LRd {lrd.item():.3e} LRo {lro.item():.3e}"
                    f" | full {full_data_loss.item():.3e}"
                    f" | lr {sched.get_last_lr()[0]:.2e}"
                )

            if epoch % validate_every == 0 or epoch == n4:
                best_score = _validate_moe_and_maybe_save(
                    model, cfg_by_fault_type, references,
                    f"stage4 ep {epoch}", best_score, best_model_path)
    finally:
        model.batch_size = old_batch_size
        if hasattr(model, "_set_colloc_mg_progress"):
            model._set_colloc_mg_progress(1.0)

    if run_lbfgs:
        model._run_lbfgs()
        best_score = _validate_moe_and_maybe_save(
            model, cfg_by_fault_type, references,
            "after LBFGS", best_score, best_model_path)

    if best_model_path.exists():
        model.load(str(best_model_path), restore_data=False)
    model.save(str(model_path))

    return {
        "best_score": best_score,
        "model_path": model_path,
        "best_model_path": best_model_path,
        "validation_references": references,
    }


def train(model, system, cfg, run_path, training, *, checkpoint="pinn_model", loss_calibration=None):
    """Train ``model`` with the recipe in a setup's ``training`` section.

    Checkpoints are written to ``<run_path>/<checkpoint>.pt`` (final) and
    ``<run_path>/<checkpoint>_best.pt`` (best off-grid validation score).
    """
    run_path = Path(run_path)
    recipes = {"staged": train_staged_with_validation, "joint": train_joint_with_validation}
    n1, n2, n3, n4 = (int(n) for n in training["iterations"])
    lr1, lr2, lr3, lr4 = (float(lr) for lr in training["learning_rates"])
    calibrate = training["loss_calibration"] if loss_calibration is None else loss_calibration
    return recipes[training["recipe"]](
        model,
        system,
        cfg,
        model_path=run_path / f"{checkpoint}.pt",
        best_model_path=run_path / f"{checkpoint}_best.pt",
        validation_cases=[ValidationCase(alpha=a, t_clear=t) for a, t in training["validation"]],
        run_loss_calibration=bool(calibrate),
        calibration_batches=100,
        n1=n1, n2=n2, n3=n3, n4=n4,
        lr1=lr1, lr2=lr2, lr3=lr3, lr4=lr4,
        stage4_batch_size=min(int(training["stage4_batch_size"]), int(model.N)),
        validate_every=int(training["validate_every"]),
        run_lbfgs=bool(training["lbfgs"]),
    )
