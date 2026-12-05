"""Diagnostic figures written by the per-run reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from es_pinns.simulation import TrajectoryResult


def _save_or_return(fig, save_path: Optional[str | Path]):
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Plot] saved -> {path}")
    return fig


def _cct_for_plot(cct: np.ndarray, tc_grid: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Plotting-only sanitizer for CCT arrays.

    ``cct_from_margin_map`` returns +inf for rows that are fully stable on
    the (alpha, t_clear) grid.  For visualization we clip +inf to the top
    of ``tc_grid`` (or to the largest finite CCT, whichever exists) and
    leave NaN untouched so matplotlib draws a gap.  This is a display-only
    transform — never use it for metrics.
    """
    cct = np.asarray(cct, dtype=float)
    if not np.any(np.isposinf(cct)):
        return cct
    out = cct.copy()
    if tc_grid is not None and len(tc_grid):
        cap = float(np.max(tc_grid))
    else:
        finite = cct[np.isfinite(cct)]
        cap = float(np.max(finite)) if finite.size else 1.0
    out[np.isposinf(out)] = cap
    return out


def plot_case_compare(
    reference: TrajectoryResult,
    *predictions: TrajectoryResult,
    cfg,
    save_path: Optional[str | Path] = None,
):
    """Plot rotor angles and speeds of one scenario against a reference."""
    n_gen = reference.delta.shape[1]
    fig, axes = plt.subplots(2, n_gen, figsize=(5.2 * n_gen, 8), sharex=True)
    if n_gen == 1:
        axes = np.asarray(axes).reshape(2, 1)
    styles = ["r-", "b-.", "g:", "m-"]
    series = [(reference, "k--", 2.0)] + [
        (traj, styles[k % len(styles)], 1.7) for k, traj in enumerate(predictions)
    ]
    for row, (field, ylabel) in enumerate([("delta", "Rotor angle [rad]"), ("omega", "Speed [pu]")]):
        for g in range(n_gen):
            ax = axes[row, g]
            for traj, style, lw in series:
                ax.plot(traj.t, getattr(traj, field)[:, g], style, lw=lw, label=traj.source)
            ax.axvline(cfg.t_fault, color="gray", ls=":", lw=1)
            ax.axvline(reference.t_clear, color="blue", ls=":", lw=1)
            ax.set_title(f"{field}_{g + 1}")
            ax.grid(True, alpha=0.3)
            if row == 1:
                ax.set_xlabel("Time [s]")
            if g == 0:
                ax.set_ylabel(ylabel)
                if row == 0:
                    ax.legend()
    names = " / ".join(t.source.upper() for t, _, _ in series)
    fig.suptitle(
        f"{names} | fault_type={cfg.fault_type}, fault_loc={cfg.fault_loc}, "
        f"alpha={reference.alpha:.3f}, t_clear={reference.t_clear:.3f}",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_cct_consistency(
    alpha_grid: np.ndarray,
    cct_curves: dict[str, np.ndarray],
    *,
    reference_label: Optional[str] = None,
    tc_grid: Optional[np.ndarray] = None,
    cfg=None,
    save_path: Optional[str | Path] = None,
):
    """Plot several CCT curves and optional errors against one reference curve.

    If a CCT curve contains ``+inf`` values for rows that are fully stable on
    the clearing-time sweep, ``tc_grid`` is used to display those censored
    values at the sweep upper bound.
    """
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    tc_grid = None if tc_grid is None else np.asarray(tc_grid, dtype=float)
    curves = {
        label: np.asarray(values, dtype=float)
        for label, values in cct_curves.items()
    }
    if not curves:
        raise ValueError("cct_curves must contain at least one curve.")
    for label, values in curves.items():
        if values.shape != alpha_grid.shape:
            raise ValueError(f"Curve {label!r} must match alpha_grid shape.")

    has_reference = reference_label is not None and reference_label in curves
    ncols = 2 if has_reference else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5), squeeze=False)
    axes = axes[0]

    ax = axes[0]
    for label, values in curves.items():
        values_plot = _cct_for_plot(values, tc_grid)
        if has_reference and label == reference_label:
            ax.plot(alpha_grid, values_plot, "k--", lw=2.2, label=label)
        else:
            ax.plot(alpha_grid, values_plot, lw=2, label=label)
    ax.set_xlabel("alpha (fault severity)")
    ax.set_ylabel("CCT [s]")
    ax.set_title("CCT Consistency")
    ax.grid(True, alpha=0.3)
    ax.legend()

    if has_reference:
        ref = curves[reference_label]
        ax = axes[1]
        for label, values in curves.items():
            if label == reference_label:
                continue
            finite = np.isfinite(values) & np.isfinite(ref)
            ax.plot(alpha_grid[finite], (values[finite] - ref[finite]) * 1000.0,
                    lw=1.8, label=label)
        ax.axhline(0.0, color="gray", ls=":")
        ax.set_xlabel("alpha (fault severity)")
        ax.set_ylabel(f"CCT error vs {reference_label} [ms]")
        ax.set_title("CCT Error")
        ax.grid(True, alpha=0.3)
        ax.legend()

    title = "CCT Consistency"
    if cfg is not None:
        title += f" | {cfg.describe()}"
    fig.suptitle(title, fontsize=11, y=1.03)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_smooth_margin_analysis(
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    margin_map: np.ndarray,
    cct: Optional[np.ndarray] = None,
    dmargin_dalpha: Optional[np.ndarray] = None,
    dmargin_dtclear: Optional[np.ndarray] = None,
    cfg=None,
    save_path: Optional[str | Path] = None,
):
    """
    Plot smooth stability margin, CCT zero contour, and sensitivity fields.

    ``margin_map`` should have shape ``(len(alpha_grid), len(tc_grid))``.
    Negative margin is stable; the zero contour is the smooth CCT boundary.
    """
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    tc_grid = np.asarray(tc_grid, dtype=float)
    margin_map = np.asarray(margin_map, dtype=float)
    if margin_map.shape != (len(alpha_grid), len(tc_grid)):
        raise ValueError(
            "margin_map must have shape (len(alpha_grid), len(tc_grid)).")

    has_sens = dmargin_dalpha is not None and dmargin_dtclear is not None
    n_cols = 3 if has_sens else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(6.2 * n_cols, 5), squeeze=False)
    axes = axes[0]
    extent = [alpha_grid[0], alpha_grid[-1], tc_grid[0], tc_grid[-1]]

    ax = axes[0]
    im = ax.imshow(
        margin_map.T,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="coolwarm",
    )
    if np.nanmin(margin_map) <= 0.0 <= np.nanmax(margin_map):
        ax.contour(
            alpha_grid,
            tc_grid,
            margin_map.T,
            levels=[0.0],
            colors="k",
            linewidths=2,
        )
    if cct is not None:
        ax.plot(alpha_grid, _cct_for_plot(cct, tc_grid),
                "k--", lw=1.8, label="M=0 CCT")
        ax.legend(fontsize=8)
    ax.set_xlabel("alpha (fault severity)")
    ax.set_ylabel("t_clear [s]")
    ax.set_title("Smooth Stability Margin M")
    fig.colorbar(im, ax=ax, shrink=0.85)

    if has_sens:
        fields = [
            (np.asarray(dmargin_dalpha, dtype=float), "dM / d alpha"),
            (np.asarray(dmargin_dtclear, dtype=float), "dM / d t_clear"),
        ]
        for ax, (field, title) in zip(axes[1:], fields):
            vmax = np.nanpercentile(np.abs(field), 98)
            if not np.isfinite(vmax) or vmax <= 0.0:
                vmax = 1.0
            im = ax.imshow(
                field.T,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap="coolwarm",
                vmin=-vmax,
                vmax=vmax,
            )
            if np.nanmin(margin_map) <= 0.0 <= np.nanmax(margin_map):
                ax.contour(
                    alpha_grid,
                    tc_grid,
                    margin_map.T,
                    levels=[0.0],
                    colors="k",
                    linewidths=1.5,
                )
            ax.set_xlabel("alpha (fault severity)")
            ax.set_ylabel("t_clear [s]")
            ax.set_title(title)
            fig.colorbar(im, ax=ax, shrink=0.85)

    title = "Smooth Margin Analysis"
    if cfg is not None:
        title += f" | {cfg.describe()}"
    fig.suptitle(title, fontsize=11, y=1.03)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_boundary_sensitivity_comparison(
    comparison: dict[str, np.ndarray],
    *,
    summary=None,
    cfg=None,
    save_path: Optional[str | Path] = None,
):
    """Plot boundary CCT sensitivity from IFT/autograd vs finite differences."""
    alpha = np.asarray(comparison["alpha"], dtype=float)
    ift = np.asarray(comparison["ift_slope"], dtype=float)
    fd = np.asarray(comparison["fd_slope"], dtype=float)
    cct = np.asarray(comparison["cct"], dtype=float)
    m_t = np.asarray(comparison["m_tclear_on_cct"], dtype=float)
    valid = np.asarray(comparison.get("valid", np.isfinite(ift) & np.isfinite(fd)),
                       dtype=bool)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))

    ax = axes[0]
    ax.plot(alpha, cct, "k-", lw=2)
    ax.set_xlabel("alpha (fault severity)")
    ax.set_ylabel("CCT [s]")
    ax.set_title("Extracted boundary")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(alpha, fd, "k--", lw=2, label="finite-difference CCT")
    ax.plot(alpha, ift, "r-", lw=1.8, label="IFT / autograd")
    if np.any(valid):
        ax.scatter(alpha[valid], ift[valid], s=12, color="r", alpha=0.7)
    ax.set_xlabel("alpha (fault severity)")
    ax.set_ylabel("d CCT / d alpha [s]")
    title = "Boundary sensitivity"
    if summary is not None and getattr(summary, "n_valid", 0):
        title += (
            f"\nMAE={1000.0 * summary.mae:.2f} ms, "
            f"corr={summary.corr:.2f}"
        )
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[2]
    ax.semilogy(alpha, np.abs(m_t), "b-", lw=2)
    ax.set_xlabel("alpha (fault severity)")
    ax.set_ylabel("|dM / d t_clear|")
    ax.set_title("Boundary conditioning")
    ax.grid(True, alpha=0.3)

    title = "Boundary Sensitivity Validation"
    if cfg is not None:
        title += f" | {cfg.describe()}"
    fig.suptitle(title, fontsize=11, y=1.03)
    fig.tight_layout()
    return _save_or_return(fig, save_path)
