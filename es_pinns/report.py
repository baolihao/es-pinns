"""Per-run evaluation report: probe trajectories, CCT and margin maps,
boundary sensitivities, figures and CSV tables.

The report of a trained model is written to ``<run>/report/``.  Its files
are the inputs of the table and figure notebooks:

``report_arrays.npz``
    ODE and model CCT curves, stability maps, smooth margins and the
    autograd sensitivities on the evaluation grid.
``metrics_summary.csv``, ``cct_table.csv``
    Scalar CCT and stability-map metrics, and CCT per severity.
``boundary_sensitivity_comparison.csv``, ``boundary_sensitivity_summary.csv``
    Implicit-function versus finite-difference boundary slopes.
``probe_trajectories/``
    ODE, DAE and model trajectories at the probe scenarios.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from es_pinns.metrics import (
    boundary_sensitivity_comparison,
    cct_error_summary,
    max_rotor_angle_separation_error,
    sensitivity_finite_difference_check,
    stability_map_metrics,
    stable_map_from_margin,
    trajectory_error,
)
from es_pinns.plotting import (
    plot_boundary_sensitivity_comparison,
    plot_case_compare,
    plot_cct_consistency,
    plot_smooth_margin_analysis,
)
from es_pinns.runs import file_lock, save_trajectory, write_csv
from es_pinns.simulation import run_dae_case, run_ode_case, run_pinn_case
from es_pinns.stability import (
    MaxAngleDiffCriterion,
    compute_smooth_margin_map,
    compute_smooth_margin_sensitivity,
    compute_stability_map,
    right_censor_cct_from_margin,
)


def ode_boundary_reference(
    system, cfg, alpha_grid, tc_grid, cache_dir, *, threshold_deg, beta, smooth_abs_eps,
):
    """Hard and smooth reduced-ODE boundaries on a grid, cached per setup.

    Returns ``(cct_ode, stable_ode, cct_ode_smooth, margin_ode)``.
    """
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    tc_grid = np.asarray(tc_grid, dtype=float)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"ode_boundary_{cfg.tag}_a{len(alpha_grid)}_tc{len(tc_grid)}.npz"

    def read_cache():
        if not cache_path.exists():
            return None
        try:
            with np.load(cache_path) as data:
                valid = (
                    np.array_equal(data["alpha_grid"], alpha_grid)
                    and np.array_equal(data["tc_grid"], tc_grid)
                    and np.isclose(float(data["threshold_deg"]), threshold_deg)
                    and np.isclose(float(data["beta"]), beta)
                    and np.isclose(float(data["smooth_abs_eps"]), smooth_abs_eps)
                )
                if not valid:
                    return None
                return (
                    np.asarray(data["cct_ode"], dtype=float),
                    np.asarray(data["stable_ode"], dtype=bool),
                    np.asarray(data["cct_ode_smooth"], dtype=float),
                    np.asarray(data["margin_ode"], dtype=float),
                )
        except Exception as exc:
            print(f"[REFERENCE] ignoring unreadable cache: {exc}")
            return None

    cached = read_cache()
    if cached is not None:
        print(f"[REFERENCE] loaded <- {cache_path}")
        return cached

    with file_lock(cache_dir / ".ode_boundary.lock"):
        cached = read_cache()
        if cached is None:
            print(f"[REFERENCE] generating -> {cache_path}")
            criterion = MaxAngleDiffCriterion(threshold_deg=threshold_deg)

            def ode_runner(alpha, tc):
                return run_ode_case(system, cfg, float(alpha), float(tc))

            cct_ode, stable_ode = compute_stability_map(
                ode_runner, alpha_grid, tc_grid, criterion,
                system=system, verbose=True, label="ODE-HARD",
            )
            cct_ode_smooth, margin_ode = compute_smooth_margin_map(
                ode_runner, alpha_grid, tc_grid,
                threshold_deg=threshold_deg, beta=beta,
                smooth_abs_eps=smooth_abs_eps, verbose=True, label="ODE-SMOOTH",
            )
            tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
            with open(tmp_path, "wb") as handle:
                np.savez_compressed(
                    handle,
                    alpha_grid=alpha_grid,
                    tc_grid=tc_grid,
                    threshold_deg=float(threshold_deg),
                    beta=float(beta),
                    smooth_abs_eps=float(smooth_abs_eps),
                    cct_ode=np.asarray(cct_ode),
                    stable_ode=np.asarray(stable_ode, dtype=bool),
                    cct_ode_smooth=np.asarray(cct_ode_smooth),
                    margin_ode=np.asarray(margin_ode),
                )
            os.replace(tmp_path, cache_path)
            cached = (cct_ode, stable_ode, cct_ode_smooth, margin_ode)
    return cached


def _trajectory_metrics(prefix, reference, prediction):
    err = trajectory_error(reference, prediction)
    sep = max_rotor_angle_separation_error(reference, prediction)
    return {
        f"{prefix}_delta_rmse_mean": float(np.mean(err.rmse_delta)),
        f"{prefix}_omega_rmse_mean": float(np.mean(err.rmse_omega)),
        f"{prefix}_delta_max_mean": float(np.mean(err.max_err_delta)),
        f"{prefix}_omega_max_mean": float(np.mean(err.max_err_omega)),
        f"{prefix}_max_sep_mae_deg": sep.mean_abs_deg,
        f"{prefix}_max_sep_max_deg": sep.max_abs_deg,
    }


def probe_report(model, system, cfg, probes, report_dir, *, label="pinn", run_dae=False):
    """Compare model, ODE and (optionally) DAE trajectories at probe scenarios."""
    report_dir = Path(report_dir)
    rows = []
    for alpha, tc in probes:
        alpha, tc = float(alpha), float(tc)
        ode_traj = run_ode_case(system, cfg, alpha, tc)
        dae_traj = None
        if run_dae:
            try:
                dae_traj = run_dae_case(system, cfg, alpha, tc)
            except Exception as exc:
                print(f"[DAE-PROBE] skipped alpha={alpha:.3f}, t_clear={tc:.3f}: "
                      f"{type(exc).__name__}: {exc}")
        model_traj = run_pinn_case(model, cfg, alpha, tc)

        probe_dir = report_dir / "probe_trajectories" / f"alpha{alpha:.3f}_tc{tc:.3f}"
        save_trajectory(ode_traj, probe_dir / "ode.npz")
        if dae_traj is not None:
            save_trajectory(dae_traj, probe_dir / "dae.npz")
        save_trajectory(model_traj, probe_dir / f"{label}.npz")

        row = {"alpha": alpha, "t_clear": tc}
        row.update(_trajectory_metrics(f"{label}_vs_ode", ode_traj, model_traj))
        if dae_traj is not None:
            row.update(_trajectory_metrics("dae_vs_ode", ode_traj, dae_traj))
            row.update(_trajectory_metrics(f"{label}_vs_dae", dae_traj, model_traj))
        rows.append(row)

        others = [t for t in (dae_traj, model_traj) if t is not None]
        plot_case_compare(
            ode_traj, *others, cfg=cfg,
            save_path=report_dir / f"traj_alpha{alpha:.3f}_tc{tc:.3f}.png",
        )
    if rows:
        write_csv(report_dir / "probe_trajectory_metrics.csv", rows)
    return rows


def boundary_report(
    model, system, cfg, report_dir, *, alpha_grid, tc_grid, threshold_deg, beta,
    smooth_abs_eps, reference_cache, label="pinn", run_dae=False,
):
    """CCT curves, stability maps, smooth margins and boundary sensitivities.

    Writes ``report_arrays.npz`` and the CSV tables listed in the module
    docstring, and returns the computed summaries.
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    tc_grid = np.asarray(tc_grid, dtype=float)
    smooth = dict(threshold_deg=threshold_deg, beta=beta, smooth_abs_eps=smooth_abs_eps)

    cct_ode, stable_ode, cct_ode_smooth, margin_ode = ode_boundary_reference(
        system, cfg, alpha_grid, tc_grid, reference_cache, **smooth,
    )
    stable_ode_smooth = stable_map_from_margin(margin_ode)
    cct_ode_smooth_report = right_censor_cct_from_margin(cct_ode_smooth, margin_ode, tc_grid)

    dae = None
    if run_dae:
        def dae_runner(alpha, tc):
            return run_dae_case(system, cfg, float(alpha), float(tc))

        cct_dae, stable_dae = compute_stability_map(
            dae_runner, alpha_grid, tc_grid, MaxAngleDiffCriterion(threshold_deg=threshold_deg),
            system=system, verbose=True, label="DAE-MAXANGLE",
        )
        cct_dae_smooth, margin_dae = compute_smooth_margin_map(
            dae_runner, alpha_grid, tc_grid, verbose=True, label="DAE-SMOOTH", **smooth,
        )
        dae = dict(
            cct=cct_dae, stable=stable_dae, cct_smooth_raw=cct_dae_smooth, margin=margin_dae,
            stable_smooth=stable_map_from_margin(margin_dae),
            cct_smooth=right_censor_cct_from_margin(cct_dae_smooth, margin_dae, tc_grid),
        )

    print(f"[REPORT] {label} smooth margin + autograd sensitivity ...")
    alpha_model, cct_model, margin_model, dM_dalpha, dM_dtclear, tc_model = (
        compute_smooth_margin_sensitivity(
            model, cfg, alpha_grid=alpha_grid, tc_grid=tc_grid, verbose=True, **smooth,
        )
    )
    stable_model = stable_map_from_margin(margin_model)
    cct_model_report = right_censor_cct_from_margin(cct_model, margin_model, tc_model)

    sens_check = sensitivity_finite_difference_check(
        margin_model, dM_dalpha, dM_dtclear, alpha_model, tc_model, interior_only=True,
    )
    boundary_arrays, boundary_summary = boundary_sensitivity_comparison(
        alpha_model, tc_model, cct_model, dM_dalpha, dM_dtclear, min_abs_dtclear=1e-6,
    )

    cct_vs_ode = cct_error_summary(cct_model_report, cct_ode)
    cct_vs_ode_smooth = cct_error_summary(cct_model_report, cct_ode_smooth_report)
    cct_ode_smooth_vs_ode = cct_error_summary(cct_ode_smooth_report, cct_ode)
    map_vs_ode = stability_map_metrics(stable_model, stable_ode)
    map_vs_ode_smooth = stability_map_metrics(stable_model, stable_ode_smooth)

    train_alpha = np.isclose(alpha_grid[:, None], np.asarray(cfg.alphas)[None, :]).any(axis=1)
    train_tc = np.isclose(tc_grid[:, None], np.asarray(cfg.t_clears)[None, :]).any(axis=1)
    heldout_alpha = ~train_alpha
    heldout_pairs = ~(train_alpha[:, None] & train_tc[None, :])
    cct_heldout = cct_error_summary(cct_model_report[heldout_alpha], cct_ode[heldout_alpha])
    map_heldout = stability_map_metrics(stable_model, stable_ode, heldout_pairs)
    coverage = (cct_vs_ode.n_valid + cct_vs_ode.n_both_unbounded) / len(alpha_grid)
    n_heldout = int(np.sum(heldout_alpha))
    coverage_heldout = (
        (cct_heldout.n_valid + cct_heldout.n_both_unbounded) / n_heldout
        if n_heldout > 0 else np.nan
    )

    print(f"{label} CCT vs ODE max-angle:", cct_vs_ode)
    print(f"{label} map vs ODE max-angle:", map_vs_ode)
    print("Sensitivity FD check:", sens_check)
    print("Boundary sensitivity check:", boundary_summary)

    # ---- figures
    plot_smooth_margin_analysis(alpha_grid, tc_grid, margin_ode, cct=cct_ode_smooth,
                                cfg=None, save_path=report_dir / "smooth_margin_ode.png")
    if dae is not None:
        plot_smooth_margin_analysis(alpha_grid, tc_grid, dae["margin"], cct=dae["cct_smooth_raw"],
                                    cfg=None, save_path=report_dir / "smooth_margin_dae.png")
    plot_smooth_margin_analysis(
        alpha_model, tc_model, margin_model, cct=cct_model,
        dmargin_dalpha=dM_dalpha, dmargin_dtclear=dM_dtclear, cfg=None,
        save_path=report_dir / f"smooth_margin_{label}_sensitivity.png",
    )
    curves = {"ODE max-angle": cct_ode}
    if dae is not None:
        curves["DAE max-angle"] = dae["cct"]
    curves["ODE smooth"] = cct_ode_smooth_report
    if dae is not None:
        curves["DAE smooth"] = dae["cct_smooth"]
    curves[f"{label} smooth"] = cct_model_report
    plot_cct_consistency(alpha_grid, curves, reference_label="ODE max-angle", tc_grid=tc_grid,
                         cfg=None, save_path=report_dir / "cct_consistency.png")
    plot_boundary_sensitivity_comparison(
        boundary_arrays, summary=boundary_summary, cfg=None,
        save_path=report_dir / "boundary_sensitivity_comparison.png",
    )

    # ---- tables
    p = label
    metric_rows = [
        (f"cct_{p}_vs_ode_mae_ms", cct_vs_ode.mean_abs_ms),
        (f"cct_{p}_vs_ode_max_ms", cct_vs_ode.max_abs_ms),
        (f"cct_{p}_vs_ode_smooth_mae_ms", cct_vs_ode_smooth.mean_abs_ms),
        (f"cct_{p}_vs_ode_smooth_max_ms", cct_vs_ode_smooth.max_abs_ms),
        ("cct_ode_smooth_vs_ode_mae_ms", cct_ode_smooth_vs_ode.mean_abs_ms),
        ("cct_ode_smooth_vs_ode_max_ms", cct_ode_smooth_vs_ode.max_abs_ms),
        (f"map_{p}_vs_ode_accuracy", map_vs_ode.accuracy),
        (f"map_{p}_vs_ode_mean_iou", map_vs_ode.mean_iou),
        (f"map_{p}_vs_ode_smooth_accuracy", map_vs_ode_smooth.accuracy),
        (f"map_{p}_vs_ode_smooth_mean_iou", map_vs_ode_smooth.mean_iou),
        (f"cct_{p}_vs_ode_valid_coverage", coverage),
        (f"cct_{p}_vs_ode_heldout_alpha_mae_ms", cct_heldout.mean_abs_ms),
        (f"cct_{p}_vs_ode_heldout_alpha_max_ms", cct_heldout.max_abs_ms),
        (f"cct_{p}_vs_ode_heldout_alpha_n_valid", cct_heldout.n_valid),
        (f"cct_{p}_vs_ode_heldout_alpha_valid_coverage", coverage_heldout),
        (f"map_{p}_vs_ode_heldout_pairs_mean_iou", map_heldout.mean_iou),
        (f"map_{p}_vs_ode_heldout_pairs_n_valid", map_heldout.n_valid),
        ("sens_fd_mae_alpha", sens_check.mae_alpha),
        ("sens_fd_corr_alpha", sens_check.corr_alpha),
        ("sens_fd_mae_tclear", sens_check.mae_tclear),
        ("sens_fd_corr_tclear", sens_check.corr_tclear),
    ]
    if dae is not None:
        cct_dae_vs_ode = cct_error_summary(dae["cct"], cct_ode)
        cct_dae_smooth_vs_dae = cct_error_summary(dae["cct_smooth"], dae["cct"])
        cct_dae_smooth_vs_ode_smooth = cct_error_summary(dae["cct_smooth"], cct_ode_smooth_report)
        cct_vs_dae = cct_error_summary(cct_model_report, dae["cct"])
        cct_vs_dae_smooth = cct_error_summary(cct_model_report, dae["cct_smooth"])
        map_dae_vs_ode = stability_map_metrics(dae["stable"], stable_ode)
        map_dae_smooth_vs_dae = stability_map_metrics(dae["stable_smooth"], dae["stable"])
        map_vs_dae = stability_map_metrics(stable_model, dae["stable"])
        map_vs_dae_smooth = stability_map_metrics(stable_model, dae["stable_smooth"])
        metric_rows += [
            ("cct_dae_vs_ode_mae_ms", cct_dae_vs_ode.mean_abs_ms),
            ("cct_dae_vs_ode_max_ms", cct_dae_vs_ode.max_abs_ms),
            ("cct_dae_smooth_vs_dae_mae_ms", cct_dae_smooth_vs_dae.mean_abs_ms),
            ("cct_dae_smooth_vs_dae_max_ms", cct_dae_smooth_vs_dae.max_abs_ms),
            ("cct_dae_smooth_vs_ode_smooth_mae_ms", cct_dae_smooth_vs_ode_smooth.mean_abs_ms),
            ("cct_dae_smooth_vs_ode_smooth_max_ms", cct_dae_smooth_vs_ode_smooth.max_abs_ms),
            (f"cct_{p}_vs_dae_mae_ms", cct_vs_dae.mean_abs_ms),
            (f"cct_{p}_vs_dae_max_ms", cct_vs_dae.max_abs_ms),
            (f"cct_{p}_vs_dae_smooth_mae_ms", cct_vs_dae_smooth.mean_abs_ms),
            (f"cct_{p}_vs_dae_smooth_max_ms", cct_vs_dae_smooth.max_abs_ms),
            ("map_dae_vs_ode_accuracy", map_dae_vs_ode.accuracy),
            ("map_dae_vs_ode_mean_iou", map_dae_vs_ode.mean_iou),
            ("map_dae_smooth_vs_dae_accuracy", map_dae_smooth_vs_dae.accuracy),
            ("map_dae_smooth_vs_dae_mean_iou", map_dae_smooth_vs_dae.mean_iou),
            (f"map_{p}_vs_dae_accuracy", map_vs_dae.accuracy),
            (f"map_{p}_vs_dae_mean_iou", map_vs_dae.mean_iou),
            (f"map_{p}_vs_dae_smooth_accuracy", map_vs_dae_smooth.accuracy),
            (f"map_{p}_vs_dae_smooth_mean_iou", map_vs_dae_smooth.mean_iou),
        ]
    write_csv(report_dir / "metrics_summary.csv",
              [{"metric": k, "value": v} for k, v in metric_rows], ["metric", "value"])

    cct_rows = []
    for i, alpha in enumerate(alpha_grid):
        row = {
            "alpha": float(alpha),
            "cct_ode_max_angle": float(cct_ode[i]),
            "cct_ode_smooth": float(cct_ode_smooth[i]),
            f"cct_{p}_smooth": float(cct_model_report[i]),
        }
        if dae is not None:
            row["cct_dae_max_angle"] = float(dae["cct"][i])
            row["cct_dae_smooth"] = float(dae["cct_smooth_raw"][i])
        cct_rows.append(row)
    write_csv(report_dir / "cct_table.csv", cct_rows, list(cct_rows[0]))

    arrays = {
        "alpha_grid": alpha_grid,
        "tc_grid": tc_grid,
        "alpha_model": alpha_model,
        "tc_model": tc_model,
        "cct_ode": cct_ode,
        "stable_ode": stable_ode,
        "cct_ode_smooth": cct_ode_smooth_report,
        "cct_ode_smooth_raw": cct_ode_smooth,
        "margin_ode": margin_ode,
        "stable_ode_smooth": stable_ode_smooth,
        f"cct_{p}": cct_model_report,
        f"cct_{p}_raw": cct_model,
        f"margin_{p}": margin_model,
        f"stable_{p}": stable_model,
        "dM_dalpha": dM_dalpha,
        "dM_dtclear": dM_dtclear,
    }
    if dae is not None:
        arrays.update({
            "cct_dae": dae["cct"],
            "stable_dae": dae["stable"],
            "cct_dae_smooth": dae["cct_smooth"],
            "cct_dae_smooth_raw": dae["cct_smooth_raw"],
            "margin_dae": dae["margin"],
            "stable_dae_smooth": dae["stable_smooth"],
        })
    np.savez_compressed(report_dir / "report_arrays.npz", **arrays)

    n = len(boundary_arrays["alpha"])
    write_csv(
        report_dir / "boundary_sensitivity_comparison.csv",
        [{
            "alpha": boundary_arrays["alpha"][i],
            "cct": boundary_arrays["cct"][i],
            "m_alpha_on_cct": boundary_arrays["m_alpha_on_cct"][i],
            "m_tclear_on_cct": boundary_arrays["m_tclear_on_cct"][i],
            "ift_slope": boundary_arrays["ift_slope"][i],
            "fd_slope": boundary_arrays["fd_slope"][i],
            "valid": bool(boundary_arrays["valid"][i]),
            "conditioned": bool(boundary_arrays["conditioned"][i]),
        } for i in range(n)],
        ["alpha", "cct", "m_alpha_on_cct", "m_tclear_on_cct", "ift_slope", "fd_slope",
         "valid", "conditioned"],
    )
    write_csv(
        report_dir / "boundary_sensitivity_summary.csv",
        [
            {"metric": "mae_ms", "value": 1000.0 * boundary_summary.mae},
            {"metric": "max_abs_ms", "value": 1000.0 * boundary_summary.max_abs},
            {"metric": "corr", "value": boundary_summary.corr},
            {"metric": "n_valid", "value": boundary_summary.n_valid},
            {"metric": "n_unconditioned", "value": boundary_summary.n_unconditioned},
        ],
        ["metric", "value"],
    )
    return dict(cct_vs_ode=cct_vs_ode, map_vs_ode=map_vs_ode, sensitivity=sens_check,
                boundary_sensitivity=boundary_summary)
