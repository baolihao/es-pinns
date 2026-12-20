"""Data and drawing functions of the paper figures.

Fig. 2 (IEEE 30-bus restore trajectory), Fig. 3 (stability landscape, CCT
curves and sensitivity insets) and Fig. 4 (distilled CCT head), the
full-generator and boundary-sensitivity supplement figures, and the compact
per-system metrics that accompany them. Everything is computed from saved run
reports, except the sparse full-network DAE CCT reference of Fig. 3 and the
Fig. 2 trajectories, which are simulated here.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from es_pinns.faults import FaultConfig
from es_pinns.simulation import run_dae_case, run_ode_case, run_pinn_case
from es_pinns.system import PowerSystem

AAAI_TEXT_WIDTH = 7.0   # inches, figure* across two columns
AAAI_COL_WIDTH = 3.33   # inches, single-column figure

PAPER_RC = {
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.4,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# The three cross-system configurations of Fig. 3 (seed 0 of each setup).
FIG3_RUNS = [
    {"key": "case9_ieee", "setup": "case9", "system": "IEEE 9-bus",
     "scenario": "mechanical-power perturbation (scale 1.25), restore", "short": "Case 9"},
    {"key": "case14_ieee", "setup": "case14", "system": "IEEE 14-bus",
     "scenario": "line (3,4), remove line", "short": "Case 14"},
    {"key": "case30_ieee", "setup": "case30", "system": "IEEE 30-bus",
     "scenario": "load-bus shunt fault, trip incident feeders", "short": "Case 30"},
]

# Fault scenarios of the sparse DAE reference (as in configs/case*.yaml).
DAE_CASE_SPECS = {
    "case9_ieee": {
        "fault_type": 3, "fault_loc": 0,
        "mech_fault_gen": 1, "mech_fault_scale": 1.25,
        "clearing_strategy": "restore", "line_fault_lambda": 0.50,
    },
    "case14_ieee": {
        "fault_type": 4, "fault_loc": 6,
        "mech_fault_gen": 0, "mech_fault_scale": 1.0,
        "clearing_strategy": "remove_line", "line_fault_lambda": 0.50,
    },
    "case30_ieee": {
        "fault_type": 2, "fault_loc": 0,
        "mech_fault_gen": 0, "mech_fault_scale": 1.0,
        "clearing_strategy": "trip_fault_bus_lines", "line_fault_lambda": 0.50,
    },
}
DAE_EVAL_VERSION = "hard_margin_binary"
FINITE_OR_CENSORED = ["finite", "left_censored", "right_censored"]


def save_figure(fig, fig_dir, stem, **kwargs):
    """Save ``stem.pdf`` and ``stem.png`` with a tight bounding box."""
    for ext in ("pdf", "png"):
        path = Path(fig_dir) / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        print(f"saved -> {path}")


# ---------------------------------------------------------------------------
# Run reports
# ---------------------------------------------------------------------------

def _read_metric_csv(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if not {"metric", "value"}.issubset(df.columns):
        return {}
    out = {}
    for _, row in df.iterrows():
        try:
            out[str(row["metric"])] = float(row["value"])
        except Exception:
            pass
    return out


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _maybe_read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _maybe_load_npz(path: Path):
    return np.load(path, allow_pickle=True) if path.exists() else None


def cct_for_plot(values, tc_grid) -> np.ndarray:
    """CCT curve with right-censored rows drawn at the end of the clearing grid."""
    values = np.asarray(values, dtype=float).copy()
    values[np.isposinf(values)] = float(np.nanmax(tc_grid))
    values[np.isneginf(values)] = np.nan
    return values


def pair_error_ms(a, b) -> tuple[float, float, int]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return np.nan, np.nan, 0
    err = 1000.0 * (a[mask] - b[mask])
    return float(np.mean(np.abs(err))), float(np.max(np.abs(err))), int(mask.sum())


def load_fig3_reports(runs_root, runs=None) -> list[dict]:
    """Report arrays and tables of the Fig. 3 runs, one dict per system."""
    data = []
    for case in (FIG3_RUNS if runs is None else runs):
        report_dir = Path(runs_root) / case["setup"] / "es_pinn" / "seed0" / "report"
        arrays_path = report_dir / "report_arrays.npz"
        if not arrays_path.exists():
            raise FileNotFoundError(arrays_path)
        data.append({
            **case,
            "report_dir": report_dir,
            "arrays": np.load(arrays_path, allow_pickle=True),
            "config": _read_json(report_dir / "config.json"),
            "cct_table": _maybe_read_csv(report_dir / "cct_table.csv"),
            "metrics": _read_metric_csv(report_dir / "metrics_summary.csv"),
            "boundary": _maybe_read_csv(report_dir / "boundary_sensitivity_comparison.csv"),
            "boundary_metrics": _read_metric_csv(report_dir / "boundary_sensitivity_summary.csv"),
            "cct_head_curve": _maybe_read_csv(report_dir / "cct_head_curve.csv"),
            "cct_head_predictions": _maybe_load_npz(report_dir / "cct_head_predictions.npz"),
            "cct_head_metrics": _read_metric_csv(report_dir / "cct_head_metrics.csv"),
        })
    return data


# ---------------------------------------------------------------------------
# Sparse full-network DAE CCT reference (Fig. 3)
# ---------------------------------------------------------------------------

def _dae_hard_angle_margin(traj, threshold_deg) -> float:
    delta = np.asarray(traj.delta, dtype=float)
    separation = np.max(delta, axis=1) - np.min(delta, axis=1)
    return float(np.max(separation) - np.deg2rad(threshold_deg))


def sparse_dae_hard_cct(system, cfg: FaultConfig, alpha: float, tc_values, cct_hint_s: float,
                        *, threshold_deg: float = 180.0) -> dict:
    """DAE hard CCT near a reduced-ODE hint.

    The hint affects the evaluation order only; every stability sign comes
    from a DAE rollout. The search expands from the hint until it has a
    stable and an unstable clearing time, bisects, and interpolates the zero
    linearly between the two bracketing hard margins.
    """
    tc_values = np.asarray(tc_values, dtype=float)
    cache, failures = {}, {}

    def margin_at(index: int) -> float:
        index = int(index)
        if index not in cache:
            try:
                traj = run_dae_case(system, cfg, float(alpha), float(tc_values[index]))
                value = _dae_hard_angle_margin(traj, threshold_deg)
                if not np.isfinite(value):
                    raise FloatingPointError("non-finite hard margin")
                cache[index] = value
            except (RuntimeError, FloatingPointError, ValueError) as exc:
                cache[index] = np.nan
                failures[index] = f"{type(exc).__name__}: {exc}"
        return cache[index]

    def failure_result(message, lo=None, hi=None, m_lo=np.nan, m_hi=np.nan):
        return {
            "dae_cct_s": np.nan, "status": "solver_failure",
            "bracket_lo_s": np.nan if lo is None else float(tc_values[lo]),
            "bracket_hi_s": np.nan if hi is None else float(tc_values[hi]),
            "margin_lo_rad": m_lo, "margin_hi_rad": m_hi,
            "n_dae_rollouts": len(cache),
            "n_solver_failures": len(failures),
            "solver_message": next(iter(failures.values()), message),
        }

    n_tc = len(tc_values)
    if n_tc < 2:
        raise ValueError("At least two DAE clearing times are required.")
    if not np.isfinite(cct_hint_s):
        return failure_result("The reduced-ODE CCT hint is not finite.")

    insertion = int(np.searchsorted(tc_values, cct_hint_s, side="right"))
    initial = sorted({int(np.clip(insertion - 1, 0, n_tc - 1)), int(np.clip(insertion, 0, n_tc - 1))})
    finite = []
    for index in initial:
        value = margin_at(index)
        if np.isfinite(value):
            finite.append((index, value))

    if not finite:
        center = int(np.argmin(np.abs(tc_values - cct_hint_s)))
        for radius in range(1, 5):
            for index in (center - radius, center + radius):
                if 0 <= index < n_tc and index not in cache:
                    value = margin_at(index)
                    if np.isfinite(value):
                        finite.append((index, value))
                        break
            if finite:
                break
    if not finite:
        return failure_result("No converged DAE rollout near the ODE CCT hint.")

    stable = [(i, m) for i, m in finite if m < 0.0]
    unstable = [(i, m) for i, m in finite if m >= 0.0]

    if stable and unstable:
        lo, m_lo = max(stable, key=lambda pair: pair[0])
        hi, m_hi = min(unstable, key=lambda pair: pair[0])
        if lo >= hi:
            return failure_result("Non-monotone local DAE signs around the CCT hint.")
    elif stable:
        lo, m_lo = max(stable, key=lambda pair: pair[0])
        hi = None
        step = 1
        while lo < n_tc - 1:
            candidate = min(n_tc - 1, lo + step)
            value = margin_at(candidate)
            if not np.isfinite(value):
                return failure_result(
                    "DAE solver failed before an unstable bracket point was found.",
                    lo=lo, hi=candidate, m_lo=m_lo)
            if value >= 0.0:
                hi, m_hi = candidate, value
                break
            lo, m_lo = candidate, value
            step = min(2 * step, n_tc - 1 - lo) if lo < n_tc - 1 else 0
        if hi is None:
            return {
                "dae_cct_s": float(tc_values[lo]), "status": "right_censored",
                "bracket_lo_s": float(tc_values[lo]), "bracket_hi_s": np.nan,
                "margin_lo_rad": m_lo, "margin_hi_rad": np.nan,
                "n_dae_rollouts": len(cache),
                "n_solver_failures": len(failures), "solver_message": "",
            }
    else:
        hi, m_hi = min(unstable, key=lambda pair: pair[0])
        lo = None
        step = 1
        while hi > 0:
            candidate = max(0, hi - step)
            value = margin_at(candidate)
            if not np.isfinite(value):
                return failure_result(
                    "DAE solver failed before a stable bracket point was found.",
                    lo=candidate, hi=hi, m_hi=m_hi)
            if value < 0.0:
                lo, m_lo = candidate, value
                break
            hi, m_hi = candidate, value
            step = min(2 * step, hi) if hi > 0 else 0
        if lo is None:
            return {
                "dae_cct_s": float(tc_values[hi]), "status": "left_censored",
                "bracket_lo_s": np.nan, "bracket_hi_s": float(tc_values[hi]),
                "margin_lo_rad": np.nan, "margin_hi_rad": m_hi,
                "n_dae_rollouts": len(cache),
                "n_solver_failures": len(failures), "solver_message": "",
            }

    while hi - lo > 1:
        mid = (lo + hi) // 2
        m_mid = margin_at(mid)
        if not np.isfinite(m_mid):
            return failure_result("DAE solver failed inside a finite sign bracket.",
                                  lo=lo, hi=hi, m_lo=m_lo, m_hi=m_hi)
        if m_mid < 0.0:
            lo, m_lo = mid, m_mid
        else:
            hi, m_hi = mid, m_mid

    t_lo, t_hi = float(tc_values[lo]), float(tc_values[hi])
    denom = m_hi - m_lo
    root = 0.5 * (t_lo + t_hi) if abs(denom) < 1e-12 else t_lo - m_lo * (t_hi - t_lo) / denom
    return {
        "dae_cct_s": float(root), "status": "finite",
        "bracket_lo_s": t_lo, "bracket_hi_s": t_hi,
        "margin_lo_rad": m_lo, "margin_hi_rad": m_hi,
        "n_dae_rollouts": len(cache),
        "n_solver_failures": len(failures), "solver_message": "",
    }


def sparse_dae_reference(data, systems_dir, output_dir, *, alpha_points=21, dt_s=0.01,
                         threshold_deg=180.0, force=False) -> pd.DataFrame:
    """Full-network DAE hard CCT at ``alpha_points`` severities of each Fig. 3 run.

    The reduced-ODE hard CCT of the report only starts each DAE search.
    Results go to ``dae_hard_cct_three_systems.csv`` after every severity and
    are resumed on the next call. Each item of ``data`` gets its rows as
    ``item["dae_cct"]``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "dae_hard_cct_three_systems.csv"

    def grid_aligned(tc_min, tc_max):
        start_index = int(np.ceil((tc_min - 1e-12) / dt_s))
        stop_index = int(np.floor((tc_max + 1e-12) / dt_s))
        values = dt_s * np.arange(start_index, stop_index + 1, dtype=float)
        if len(values) < 2:
            raise ValueError("DAE clearing-time interval has fewer than two grid points.")
        return values

    existing = pd.DataFrame()
    if results_path.exists() and not force:
        try:
            existing = pd.read_csv(results_path)
            required = {"eval_version", "case", "alpha", "dae_dt_s", "dae_cct_s"}
            if required.issubset(existing.columns):
                existing = existing[existing["eval_version"].eq(DAE_EVAL_VERSION)
                                    & np.isclose(existing["dae_dt_s"], dt_s)].copy()
            else:
                existing = pd.DataFrame()
        except pd.errors.EmptyDataError:
            existing = pd.DataFrame()

    rows = existing.to_dict("records")
    for item in data:
        arr = item["arrays"]
        alpha_grid = np.asarray(arr["alpha_grid"], dtype=float)
        report_tc = np.asarray(arr["tc_grid"], dtype=float)
        alpha_eval = alpha_grid
        if alpha_points is not None and len(alpha_grid) > alpha_points:
            alpha_eval = alpha_grid[np.unique(np.rint(
                np.linspace(0, len(alpha_grid) - 1, alpha_points)).astype(int))]
        tc_eval = grid_aligned(float(report_tc[0]), float(report_tc[-1]))
        ode_hard_grid = cct_for_plot(np.asarray(arr["cct_ode"], dtype=float), report_tc)
        spec = DAE_CASE_SPECS[item["key"]]
        cfg = FaultConfig(
            fault_type=spec["fault_type"], fault_loc=spec["fault_loc"],
            mech_fault_gen=spec["mech_fault_gen"], mech_fault_scale=spec["mech_fault_scale"],
            alpha_low=float(alpha_grid[0]), alpha_high=float(alpha_grid[-1]),
            n_alpha=len(alpha_grid), t_fault=0.20,
            t_clear=float(tc_eval[len(tc_eval) // 2]),
            t_total=2.00, dt=dt_s,
            clearing_strategy=spec["clearing_strategy"],
            line_fault_lambda=spec["line_fault_lambda"],
            t_clear_sweep=tc_eval.tolist(),
        )
        system = PowerSystem(Path(systems_dir) / f"{item['key']}.json")
        case_start = time.perf_counter()
        for count, alpha_value in enumerate(alpha_eval, 1):
            present = (not existing.empty) and np.any(
                existing["case"].eq(item["key"])
                & np.isclose(existing["alpha"], alpha_value)
                & existing.get("status", pd.Series(index=existing.index, dtype=str))
                .isin(FINITE_OR_CENSORED)
            )
            if present and not force:
                print(f"[DAE RESUME] {item['key']} {count}/{len(alpha_eval)} alpha={alpha_value:.3f}")
                continue
            rows = [row for row in rows
                    if not (row.get("case") == item["key"]
                            and np.isclose(float(row.get("alpha", np.nan)), alpha_value))]
            alpha_start = time.perf_counter()
            ode_cct_hint = float(ode_hard_grid[int(np.argmin(np.abs(alpha_grid - alpha_value)))])
            result = sparse_dae_hard_cct(system, cfg, float(alpha_value), tc_eval, ode_cct_hint,
                                         threshold_deg=threshold_deg)
            rows.append({
                "eval_version": DAE_EVAL_VERSION,
                "case": item["key"], "system": item["system"],
                "alpha": float(alpha_value),
                "dae_dt_s": dt_s,
                "threshold_deg": threshold_deg,
                "ode_cct_hint_s": ode_cct_hint,
                "tc_min_s": float(tc_eval[0]), "tc_max_s": float(tc_eval[-1]),
                "elapsed_s": time.perf_counter() - alpha_start,
                **result,
            })
            pd.DataFrame(rows).to_csv(results_path, index=False)
            print(f"[DAE] {item['key']} {count}/{len(alpha_eval)} alpha={alpha_value:.3f} "
                  f"status={result['status']} CCT={result['dae_cct_s']:.5f}s "
                  f"rollouts={result['n_dae_rollouts']} failures={result['n_solver_failures']} "
                  f"elapsed={time.perf_counter() - case_start:.1f}s")

    dae = pd.DataFrame(rows)
    if not dae.empty:
        dae = dae.sort_values(["case", "alpha"]).drop_duplicates(["case", "alpha"], keep="last")
        dae.to_csv(results_path, index=False)
    for item in data:
        item["dae_cct"] = dae[dae["case"].eq(item["key"])].copy() if not dae.empty else pd.DataFrame()
    return dae


# ---------------------------------------------------------------------------
# Fig. 3
# ---------------------------------------------------------------------------

def fig3_inset_data(data, sensitivity_dir) -> tuple[dict, pd.DataFrame]:
    """Inset curves and their agreement, per system.

    Both curves come from ``paper/evaluation/boundary_sensitivity.ipynb``: the
    model curve is the implicit slope at the root-refined learned boundary of
    the plotted run (``inset_data.csv``), the reference holds the valid
    independent ODE slopes.
    """
    sensitivity_dir = Path(sensitivity_dir)
    learned = pd.read_csv(sensitivity_dir / "inset_data.csv")
    inset_data, rows = {}, []
    for item in data:
        sub = learned[learned["case"].eq(item["key"]) & learned["seed"].eq(0)]
        model = pd.DataFrame({
            "alpha": sub["alpha"].to_numpy(float),
            "model": sub["model_s_per_alpha"].to_numpy(float),
        })
        model = model[np.isfinite(model["alpha"]) & np.isfinite(model["model"])].sort_values("alpha")
        ref = pd.read_csv(sensitivity_dir / f"{item['key']}_ode_sensitivity_reference.csv")
        ref = ref[ref["margin_kind"].eq("smooth") & ref["valid_reference"].astype(bool)]
        ref = pd.DataFrame({
            "alpha": ref["alpha"].to_numpy(float),
            "ode": ref["reference_s_per_alpha"].to_numpy(float),
        }).sort_values("alpha")
        inset_data[item["key"]] = (model, ref)

        # Compare on severities present in both (same report alpha grid).
        both = model.assign(key=np.round(model["alpha"], 8)).merge(
            ref.assign(key=np.round(ref["alpha"], 8)), on="key", suffixes=("_m", "_r"))
        p, q = both["model"].to_numpy(), both["ode"].to_numpy()
        if len(p) < 2:
            metrics = dict(n=len(p), corr=np.nan, rel_l2=np.nan, sign=np.nan)
        else:
            metrics = dict(n=len(p), corr=float(np.corrcoef(p, q)[0, 1]),
                           rel_l2=float(np.linalg.norm(p - q) / np.linalg.norm(q)),
                           sign=float(np.mean(np.sign(p) == np.sign(q))))
        rows.append(dict(system=item["system"], **metrics))
    return inset_data, pd.DataFrame(rows)


def plot_stability_cct(data, inset_data, *, base_font=12, fig_dir=None,
                       stem="fig_main_stability_cct"):
    """Fig. 3: learned margin landscape (top) and CCT curves with sensitivity insets (bottom).

    The figure uses larger fonts than the paper style. Tick labels are sized
    when the figure is drawn, so it is saved here (to ``fig_dir``, when
    given) while those fonts are active.
    """
    import matplotlib.pyplot as plt

    with plt.rc_context({
        "font.size": base_font,
        "axes.titlesize": base_font + 1,
        "axes.labelsize": base_font,
        "xtick.labelsize": base_font - 1,
        "ytick.labelsize": base_font - 1,
        "legend.fontsize": base_font - 1,
    }):
        fig, axes = plt.subplots(2, len(data), figsize=(AAAI_TEXT_WIDTH, 4.6), constrained_layout=True)
        heat_handles = []
        for j, item in enumerate(data):
            arr = item["arrays"]
            alpha = np.asarray(arr["alpha_grid"], dtype=float)
            tc = np.asarray(arr["tc_grid"], dtype=float)
            margin_pinn = np.asarray(arr["margin_pinn"], dtype=float)
            margin_ode = np.asarray(arr["margin_ode"], dtype=float)
            finite = np.isfinite(margin_pinn)
            vmax = np.nanpercentile(np.abs(margin_pinn[finite]), 96) if np.any(finite) else 1.0
            vmax = max(vmax, 1e-6)

            ax = axes[0, j]
            im = ax.pcolormesh(alpha, tc, margin_pinn.T, shading="auto", cmap="coolwarm",
                               vmin=-vmax, vmax=vmax)
            heat_handles.append(im)
            ax.contour(alpha, tc, margin_ode.T, levels=[0.0], colors="black", linewidths=1.3,
                       linestyles="--")
            ax.contour(alpha, tc, margin_pinn.T, levels=[0.0], colors="#ff7f0e", linewidths=1.3)
            dae = item.get("dae_cct")
            if dae is not None and not dae.empty:
                finite_dae = (dae["status"].eq("finite") & np.isfinite(dae["alpha"])
                              & np.isfinite(dae["dae_cct_s"]))
                ax.plot(dae.loc[finite_dae, "alpha"], dae.loc[finite_dae, "dae_cct_s"],
                        color="#2ca02c", ls="none", marker="o", ms=2.6,
                        markeredgewidth=0.35, zorder=5)
            ax.set_title(item["system"], pad=4)
            ax.set_xlim(float(alpha.min()), float(alpha.max()))
            ax.set_ylim(float(tc.min()), float(tc.max()))
            if j == 0:
                ax.set_ylabel(r"$t_c$ [s]", fontsize=10.3)
            else:
                ax.set_yticklabels([])

            ax = axes[1, j]
            curves = [
                (r"$\mathrm{CCT}_{\mathrm{ODE}}(\alpha)$", "cct_ode", "black", "--"),
                (r"$\mathrm{CCT}_{\mathrm{ODE}}^{\mathrm{smooth}}(\alpha)$", "cct_ode_smooth", "#1f77b4", "-"),
                (r"$\widehat{\mathrm{CCT}}_\theta(\alpha)$", "cct_pinn", "#ff7f0e", "-"),
            ]
            for label, key, color, ls in curves:
                if key in arr.files:
                    ax.plot(alpha, cct_for_plot(arr[key], tc), color=color, ls=ls, label=label)
            if dae is not None and not dae.empty:
                dae = dae.sort_values("alpha")
                finite_dae = (dae["status"].eq("finite") & np.isfinite(dae["alpha"])
                              & np.isfinite(dae["dae_cct_s"]))
                if np.any(finite_dae):
                    ax.plot(dae.loc[finite_dae, "alpha"], dae.loc[finite_dae, "dae_cct_s"],
                            color="#2ca02c", ls="-", lw=1.15, marker="o",
                            ms=2.8, markeredgewidth=0.35, zorder=5,
                            label=r"$\mathrm{CCT}_{\mathrm{DAE}}(\alpha)$")
            ax.set_xlabel(r"$\alpha$")
            if j == 0:
                ax.set_ylabel(r"$\mathrm{CCT}(\alpha)$ [s]", fontsize=10.3)
            else:
                ax.set_yticklabels([])
            ax.set_xlim(float(alpha.min()), float(alpha.max()))
            ax.set_ylim(float(tc.min()) - 0.02, float(tc.max()) + 0.02)

            # Inset: implicit model sensitivity from the report versus centred
            # differences of independently integrated reduced-ODE CCTs.
            model_sens, ode_ref = inset_data[item["key"]]
            inset_pos = [0.56, 0.555, 0.40, 0.35] if j == 2 else [0.175, 0.085, 0.42, 0.35]
            inset = ax.inset_axes(inset_pos)
            inset.set_facecolor((1.0, 1.0, 1.0, 0.94))
            inset.plot(ode_ref["alpha"], ode_ref["ode"], color="black", ls="--", lw=0.9,
                       label=r"$D_{\mathrm{ODE}}(\alpha)$")
            inset.plot(model_sens["alpha"], model_sens["model"], color="#d62728", lw=0.9,
                       label=r"$-\partial_\alpha M_\theta/\partial_{t_c}M_\theta$")
            inset.axhline(0.0, color="0.65", lw=0.5, ls=":")
            inset.set_title(r"$d\,\mathrm{CCT}/d\alpha$", fontsize=base_font - 3.8, pad=1.0)
            inset.tick_params(axis="both", labelsize=base_font - 4.0, length=2.0, pad=1.0)
            for spine in inset.spines.values():
                spine.set_linewidth(0.6)
            if j == 0:
                inset.legend(frameon=False, fontsize=base_font - 5.2, loc="lower right",
                             handlelength=1.25, handletextpad=0.35, borderpad=0.1)

        cbar = fig.colorbar(heat_handles[-1], ax=axes[0, :], shrink=0.84, pad=0.012)
        cbar.ax.tick_params(labelsize=base_font - 1)
        boundary_handles = [
            plt.Line2D([0], [0], color="black", lw=1.3, ls="--", label=r"$\partial\mathcal{S}_{\mathrm{ODE}}$"),
            plt.Line2D([0], [0], color="#ff7f0e", lw=1.3, label=r"$\partial\widehat{\mathcal{S}}_\theta$"),
        ]
        cct_handles = [
            plt.Line2D([0], [0], color="black", lw=1.6, ls="--", label=r"$\mathrm{CCT}_{\mathrm{ODE}}(\alpha)$"),
            plt.Line2D([0], [0], color="#1f77b4", lw=1.6, label=r"$\mathrm{CCT}_{\mathrm{ODE}}^{\mathrm{smooth}}(\alpha)$"),
            plt.Line2D([0], [0], color="#ff7f0e", lw=1.6, label=r"$\widehat{\mathrm{CCT}}_\theta(\alpha)$"),
            plt.Line2D([0], [0], color="#2ca02c", lw=1.15, marker="o", ms=2.8, label=r"$\mathrm{CCT}_{\mathrm{DAE}}(\alpha)$"),
        ]
        axes[0, 0].legend(handles=boundary_handles, loc="lower left", frameon=False,
                          handlelength=1.7, borderpad=0.2)
        fig.legend(handles=cct_handles, loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, -0.07), handlelength=1.9, columnspacing=1.0)
        if fig_dir is not None:
            save_figure(fig, fig_dir, stem)
    return fig


def plot_boundary_sensitivity(data):
    """Supplement figure: learned boundary slope against the finite-difference slope."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(data), figsize=(AAAI_TEXT_WIDTH, 2.25), constrained_layout=True)
    if len(data) == 1:
        axes = [axes]
    for ax, item in zip(axes, data):
        df = item["boundary"]
        if df is None:
            ax.text(0.5, 0.5, "missing data", ha="center", va="center")
            ax.axis("off")
            continue
        valid = df["valid"].astype(str).str.lower().isin(["true", "1"])
        alpha = df.loc[valid, "alpha"].to_numpy(float)
        ax.plot(alpha, df.loc[valid, "fd_slope"].to_numpy(float), "k--", label=r"$D_{\mathrm{FD}}$")
        ax.plot(alpha, df.loc[valid, "ift_slope"].to_numpy(float), color="#d62728",
                label=r"$-\partial_\alpha M_\theta/\partial_{t_c}M_\theta$")
        ax.axhline(0.0, color="0.7", lw=0.8, ls=":")
        ax.set_title(item["system"], pad=3)
        ax.set_xlabel(r"$\alpha$")
    axes[0].set_ylabel(r"$d\widehat{\mathrm{CCT}}_\theta/d\alpha$ [s]")
    axes[-1].legend(frameon=False, loc="lower right", handlelength=1.7)
    return fig


# ---------------------------------------------------------------------------
# Fig. 4: distilled CCT head
# ---------------------------------------------------------------------------

def _infer_label_column(df: pd.DataFrame) -> str | None:
    blocked = {"alpha", "finite_label", "cct_head"}
    candidates = [c for c in df.columns if c not in blocked and c.startswith("cct_")]
    for preferred in ("cct_pinn_raw", "cct_pinn", "cct_ode_smooth"):
        if preferred in candidates:
            return preferred
    return candidates[0] if candidates else None


def cct_head_frame(item: dict) -> pd.DataFrame | None:
    """Distilled-head curve of a run from ``cct_head_curve.csv`` or the saved predictions."""
    if item["cct_head_curve"] is not None:
        return item["cct_head_curve"].copy()
    pred = item.get("cct_head_predictions")
    if pred is None:
        return None
    label_key_raw = pred["label_key"] if "label_key" in pred.files else np.asarray("cct_label")
    label_key = str(np.asarray(label_key_raw).item())
    return pd.DataFrame({
        "alpha": np.asarray(pred["alpha_grid"], dtype=float),
        "finite_label": np.asarray(pred["finite_mask"], dtype=bool),
        "cct_head": np.asarray(pred["cct_head"], dtype=float),
        label_key: np.asarray(pred["cct_label"], dtype=float),
    })


def plot_cct_head(data):
    """Fig. 4: distilled CCT head against the learned boundary, with its error as inset."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    records = []
    for item in data:
        df = cct_head_frame(item)
        label_col = None if df is None else _infer_label_column(df)
        if label_col is None:
            records.append({"system": item["system"], "missing": True})
            continue
        finite = np.isfinite(df["cct_head"]) & np.isfinite(df[label_col])
        if "finite_label" in df.columns:
            finite &= df["finite_label"].fillna(False).to_numpy(bool)
        head = df.loc[finite, "cct_head"].to_numpy(float)
        label = df.loc[finite, label_col].to_numpy(float)
        error_ms = 1000.0 * (head - label)
        records.append({
            "system": item["system"], "missing": False,
            "alpha": df.loc[finite, "alpha"].to_numpy(float),
            "head": head, "label": label, "error_ms": error_ms,
            "mae_ms": float(np.mean(np.abs(error_ms))) if len(error_ms) else np.nan,
        })

    errors = [r["error_ms"] for r in records if not r["missing"] and len(r["error_ms"])]
    inset_limit = 5.0
    if errors:
        inset_limit = max(5.0, 2.5 * np.ceil(float(np.nanmax(np.abs(np.concatenate(errors)))) / 2.0))

    fig, axes = plt.subplots(1, len(records), figsize=(AAAI_TEXT_WIDTH, 2.25), sharex=False, sharey=False)
    if len(records) == 1:
        axes = np.asarray([axes])
    for ax, record in zip(axes, records):
        ax.set_title(record["system"], pad=3.0, fontsize=11.2)
        if record["missing"]:
            ax.text(0.5, 0.5, "missing data", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue
        alpha = record["alpha"]
        ax.plot(alpha, record["label"], color="#222222", lw=1.35, ls="--", zorder=2)
        ax.plot(alpha, record["head"], color="#D62728", lw=1.55, ls="-", zorder=3)
        ax.set_xlabel(r"$\alpha$")
        ax.margins(x=0.04, y=0.08)
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", direction="out", length=2.7, width=0.65, pad=2.0)

        inset = ax.inset_axes([0.47, 0.52, 0.44, 0.34])
        inset.set_facecolor("#F4F4F4")
        inset.plot(alpha, record["error_ms"], color="#D62728", lw=1.05)
        inset.axhline(0.0, color="#666666", lw=0.65, ls=":")
        inset.set_xlim(float(np.min(alpha)), float(np.max(alpha)))
        inset.set_ylim(-inset_limit, inset_limit)
        inset.xaxis.set_major_locator(MaxNLocator(nbins=2))
        inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
        inset.tick_params(axis="both", direction="out", labelsize=7.2, length=1.8, width=0.55, pad=1.0)
        inset.set_ylabel(r"$\Delta t_c$ [ms]", fontsize=7.2, labelpad=0.5)
        inset.text(0.05, 0.92, rf"MAE = {record['mae_ms']:.1f} ms", transform=inset.transAxes,
                   ha="left", va="top", fontsize=7.2)

    axes[0].set_ylabel(r"$\mathrm{CCT}(\alpha)$ [s]")
    legend_handles = [
        Line2D([0], [0], color="#222222", lw=1.35, ls="--", label=r"$\widehat{\mathrm{CCT}}_\theta(\alpha)$"),
        Line2D([0], [0], color="#D62728", lw=1.55, ls="-", label=r"$\widetilde{\mathrm{CCT}}_\phi(\alpha)$"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2,
               frameon=False, fontsize=8.5, handlelength=2.0, handletextpad=0.45, columnspacing=1.0)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.22, top=0.76, wspace=0.30)
    return fig


# ---------------------------------------------------------------------------
# Per-system metrics from the saved probes and reports
# ---------------------------------------------------------------------------

def _trajectory_record(npz, prefix=None) -> dict:
    key = (lambda name: name) if prefix is None else (lambda name: f"{prefix}_{name}")
    return {name: np.asarray(npz[key(name)], dtype=float) for name in ("t", "delta", "omega")}


def _saved_probes(report_dir) -> list[dict]:
    root = Path(report_dir) / "probe_trajectories"
    if not root.is_dir():
        return []
    probes = {}
    for probe_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        ode_path, pinn_path = probe_dir / "ode.npz", probe_dir / "pinn.npz"
        if not (ode_path.exists() and pinn_path.exists()):
            continue
        with np.load(ode_path, allow_pickle=True) as ode_npz, np.load(pinn_path, allow_pickle=True) as pinn_npz:
            alpha = float(np.asarray(ode_npz["alpha"]).item())
            t_clear = float(np.asarray(ode_npz["t_clear"]).item())
            probe = {"alpha": alpha, "t_clear": t_clear,
                     "ode": _trajectory_record(ode_npz), "pinn": _trajectory_record(pinn_npz)}
        dae_path = probe_dir / "dae.npz"
        if dae_path.exists():
            with np.load(dae_path, allow_pickle=True) as dae_npz:
                probe["dae"] = _trajectory_record(dae_npz)
        probes[(round(alpha, 12), round(t_clear, 12))] = probe
    return list(probes.values())


def _interpolate_states(t_source, states, t_target):
    if len(t_source) == len(t_target) and np.allclose(t_source, t_target):
        return states
    return np.column_stack([np.interp(t_target, t_source, states[:, g]) for g in range(states.shape[1])])


def _trajectory_pair_metrics(reference: dict, prediction: dict) -> dict:
    t_ref = reference["t"]
    lower = max(float(t_ref.min()), float(prediction["t"].min()))
    upper = min(float(t_ref.max()), float(prediction["t"].max()))
    mask = (t_ref >= lower - 1e-12) & (t_ref <= upper + 1e-12)
    t_eval = t_ref[mask]
    if not len(t_eval):
        raise ValueError("Reference and prediction trajectories do not overlap in time")
    delta_ref, omega_ref = reference["delta"][mask], reference["omega"][mask]
    delta_pred = _interpolate_states(prediction["t"], prediction["delta"], t_eval)
    omega_pred = _interpolate_states(prediction["t"], prediction["omega"], t_eval)
    delta_error = delta_pred - delta_ref
    # Subtracting the same nominal speed from both trajectories leaves this error unchanged.
    omega_error = (omega_pred - 1.0) - (omega_ref - 1.0)
    sep_ref = np.max(delta_ref, axis=1) - np.min(delta_ref, axis=1)
    sep_pred = np.max(delta_pred, axis=1) - np.min(delta_pred, axis=1)
    sep_abs_deg = np.abs(sep_pred - sep_ref) * 180.0 / np.pi
    return {
        "delta_sse": float(np.sum(delta_error ** 2)),
        "delta_n": int(delta_error.size),
        "delta_rmse_rad": float(np.sqrt(np.mean(delta_error ** 2))),
        "omega_sse": float(np.sum(omega_error ** 2)),
        "omega_n": int(omega_error.size),
        "speed_deviation_rmse_pu": float(np.sqrt(np.mean(omega_error ** 2))),
        "separation_abs_sum_deg": float(np.sum(sep_abs_deg)),
        "separation_n": int(sep_abs_deg.size),
        "rotor_separation_mae_deg": float(np.mean(sep_abs_deg)),
    }


def probe_trajectory_errors(data) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Errors of the saved probe trajectories, per probe and pooled per system.

    Pooled RMSEs are taken over all probes, time samples and generators.
    """
    rows = []
    for item in data:
        probes = _saved_probes(item["report_dir"])
        if not probes:
            print(f"[TRAJ] {item['short']}: no saved probe arrays under {item['report_dir']}")
            continue
        for probe in probes:
            comparisons = [("PINN vs ODE", probe["ode"], probe["pinn"])]
            if "dae" in probe:
                comparisons += [("DAE vs ODE", probe["ode"], probe["dae"]),
                                ("PINN vs DAE", probe["dae"], probe["pinn"])]
            for comparison, reference, prediction in comparisons:
                rows.append({
                    "case": item["short"], "system": item["system"], "scenario": item["scenario"],
                    "comparison": comparison, "alpha": probe["alpha"], "t_clear": probe["t_clear"],
                    **_trajectory_pair_metrics(reference, prediction),
                })
    probe_frame = pd.DataFrame(rows)
    summaries = []
    if not probe_frame.empty:
        for keys, group in probe_frame.groupby(["case", "system", "scenario", "comparison"], sort=False):
            case, system, scenario, comparison = keys
            summaries.append({
                "case": case, "system": system, "scenario": scenario, "comparison": comparison,
                "n_probes": len(group),
                "Rotor-angle RMSE [rad]": np.sqrt(group["delta_sse"].sum() / group["delta_n"].sum()),
                "speed-deviation RMSE [p.u.]": np.sqrt(group["omega_sse"].sum() / group["omega_n"].sum()),
                "rotor-separation MAE [deg]": group["separation_abs_sum_deg"].sum() / group["separation_n"].sum(),
            })
    return probe_frame, pd.DataFrame(summaries)


def fig3_summary_metrics(data, trajectory_summary) -> pd.DataFrame:
    """Compact per-system metrics: probe errors, CCT errors against ODE and DAE, head error."""
    lookup = {}
    if not trajectory_summary.empty:
        for _, record in trajectory_summary.iterrows():
            lookup[(record["case"], record["comparison"])] = record

    def error_stats(prediction, reference):
        prediction, reference = np.asarray(prediction, float), np.asarray(reference, float)
        finite = np.isfinite(prediction) & np.isfinite(reference)
        if not np.any(finite):
            return np.nan, np.nan, 0
        error_ms = 1000.0 * np.abs(prediction[finite] - reference[finite])
        return float(np.mean(error_ms)), float(np.percentile(error_ms, 95)), int(len(error_ms))

    rows = []
    for item in data:
        arr = item["arrays"]
        ref = np.asarray(arr["cct_ode"], dtype=float)
        ode_s_mae, _, _ = pair_error_ms(arr["cct_ode_smooth"], ref)
        pinn_mae, pinn_max, _ = pair_error_ms(arr["cct_pinn"], ref)
        trajectory = lookup.get((item["short"], "PINN vs ODE"), {})

        dae_n = 0
        ode_dae_mae = ode_dae_p95 = pinn_dae_mae = pinn_dae_p95 = np.nan
        dae = item.get("dae_cct")
        if dae is not None and not dae.empty:
            finite_dae = dae["status"].eq("finite") & np.isfinite(dae["dae_cct_s"])
            dae_alpha = dae.loc[finite_dae, "alpha"].to_numpy(float)
            dae_cct = dae.loc[finite_dae, "dae_cct_s"].to_numpy(float)
            alpha_report = np.asarray(arr["alpha_grid"], dtype=float)
            tc_report = np.asarray(arr["tc_grid"], dtype=float)
            ode_at_dae = np.interp(dae_alpha, alpha_report, cct_for_plot(arr["cct_ode"], tc_report))
            pinn_at_dae = np.interp(dae_alpha, alpha_report, cct_for_plot(arr["cct_pinn"], tc_report))
            ode_dae_mae, ode_dae_p95, dae_n = error_stats(ode_at_dae, dae_cct)
            pinn_dae_mae, pinn_dae_p95, _ = error_stats(pinn_at_dae, dae_cct)

        head_mae = head_max = np.nan
        df = cct_head_frame(item)
        if df is not None:
            label_col = _infer_label_column(df)
            if label_col is not None:
                head_mae, head_max, _ = pair_error_ms(df["cct_head"].to_numpy(float),
                                                      df[label_col].to_numpy(float))
        rows.append({
            "case": item["short"],
            "system": item["system"],
            "scenario": item["scenario"],
            "Rotor-angle RMSE [rad]": trajectory.get("Rotor-angle RMSE [rad]", np.nan),
            "speed-deviation RMSE [p.u.]": trajectory.get("speed-deviation RMSE [p.u.]", np.nan),
            "rotor-separation MAE [deg]": trajectory.get("rotor-separation MAE [deg]", np.nan),
            "ODE smooth-margin CCT MAE [ms]": ode_s_mae,
            "learned CCT MAE [ms]": pinn_mae,
            "learned CCT max error [ms]": pinn_max,
            "finite DAE CCT points": dae_n,
            "ODE vs DAE CCT MAE [ms]": ode_dae_mae,
            "ODE vs DAE CCT P95 [ms]": ode_dae_p95,
            "learned vs DAE CCT MAE [ms]": pinn_dae_mae,
            "learned vs DAE CCT P95 [ms]": pinn_dae_p95,
            "boundary-sensitivity corr": item["boundary_metrics"].get("corr", np.nan),
            "distilled CCT MAE [ms]": head_mae,
            "distilled CCT max error [ms]": head_max,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fig. 2: IEEE 30-bus restore trajectory
# ---------------------------------------------------------------------------

SOURCE_STYLE = {
    "ODE": {"color": "#202020", "lw": 1.55, "zorder": 4},
    "DAE": {"color": "#0072B2", "lw": 1.35, "zorder": 2},
    "Ours": {"color": "#D55E00", "lw": 1.65, "zorder": 3},
}


def _interp_state(traj, field, t_ref):
    t = np.asarray(traj.t, dtype=float)
    values = np.asarray(getattr(traj, field), dtype=float)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D {field} array, got {values.shape}.")
    if t.shape == t_ref.shape and np.allclose(t, t_ref, atol=1e-12, rtol=0.0):
        return values
    return np.column_stack([np.interp(t_ref, t, values[:, g]) for g in range(values.shape[1])])


def _global_rmse(reference, prediction, field) -> float:
    t_ref = np.asarray(reference.t, dtype=float)
    ref = np.asarray(getattr(reference, field), dtype=float)
    pred = _interp_state(prediction, field, t_ref)
    if ref.shape != pred.shape:
        raise ValueError(f"Shape mismatch for {field}: {ref.shape} vs {pred.shape}.")
    return float(np.sqrt(np.mean((pred - ref) ** 2)))


def scenario_trajectories(model, system, cfg, alpha, t_clear) -> dict:
    """ODE, DAE and ES-PINN trajectories of one scenario and their agreement.

    The critical generator pair maximizes the pairwise ODE rotor-angle
    separation over the whole trajectory.
    """
    ode = run_ode_case(system, cfg, alpha, t_clear)
    dae = run_dae_case(system, cfg, alpha, t_clear)
    ours = run_pinn_case(model, cfg, alpha, t_clear)

    ode_delta = np.asarray(ode.delta, dtype=float)
    pairwise_sep = np.abs(ode_delta[:, :, None] - ode_delta[:, None, :])
    t_idx, gen_i, gen_j = np.unravel_index(int(np.nanargmax(pairwise_sep)), pairwise_sep.shape)
    if gen_i == gen_j:
        raise RuntimeError("Critical-pair selection returned the same generator twice.")
    if gen_i > gen_j:
        gen_i, gen_j = gen_j, gen_i
    max_sep_rad = float(np.nanmax(pairwise_sep))
    metrics = {
        "alpha": alpha,
        "t_clear_s": t_clear,
        "critical_generator_i": int(gen_i + 1),
        "critical_generator_j": int(gen_j + 1),
        "peak_separation_time_s": float(np.asarray(ode.t)[t_idx]),
        "ode_peak_separation_deg": float(np.rad2deg(max_sep_rad)),
        "ode_stable_under_180deg": bool(max_sep_rad <= np.pi),
        "dae_vs_ode_delta_rmse_rad": _global_rmse(ode, dae, "delta"),
        "dae_vs_ode_omega_rmse_pu": _global_rmse(ode, dae, "omega"),
        "ours_vs_ode_delta_rmse_rad": _global_rmse(ode, ours, "delta"),
        "ours_vs_ode_omega_rmse_pu": _global_rmse(ode, ours, "omega"),
    }
    return {"ODE": ode, "DAE": dae, "Ours": ours, "pair": (int(gen_i), int(gen_j)),
            "metrics": metrics, "t_fault": float(cfg.t_fault), "t_total": float(cfg.t_total),
            "t_clear": float(t_clear)}


def _event_shading(ax, scenario):
    ax.axvspan(scenario["t_fault"], scenario["t_clear"], color="0.88", alpha=0.65, lw=0, zorder=0)
    ax.axvline(scenario["t_fault"], color="0.55", ls=":", lw=0.8, zorder=1)
    ax.axvline(scenario["t_clear"], color="0.55", ls=":", lw=0.8, zorder=1)


def _source_handles():
    from matplotlib.lines import Line2D

    return [Line2D([0], [0], color=SOURCE_STYLE[name]["color"], lw=1.7, label=name)
            for name in ("ODE", "DAE", "Ours")]


def plot_critical_pair(scenario):
    """Fig. 2: rotor angle and speed of the critical generator pair."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    gen_i, gen_j = scenario["pair"]
    gen_style = {gen_i: "-", gen_j: "--"}
    fig, axes = plt.subplots(2, 1, figsize=(AAAI_COL_WIDTH, 3.75), sharex=True, constrained_layout=True)
    for ax, field, ylabel, panel in [
        (axes[0], "delta", r"Rotor angle $\delta$ [rad]", "(a)"),
        (axes[1], "omega", r"Rotor speed $\omega$ [p.u.]", "(b)"),
    ]:
        _event_shading(ax, scenario)
        for source in ("ODE", "DAE", "Ours"):
            traj, style = scenario[source], SOURCE_STYLE[source]
            values = np.asarray(getattr(traj, field), dtype=float)
            for generator in (gen_i, gen_j):
                ax.plot(np.asarray(traj.t, dtype=float), values[:, generator], color=style["color"],
                        lw=style["lw"], ls=gen_style[generator], zorder=style["zorder"])
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.0, scenario["t_total"])
        ax.grid(True, color="0.85", lw=0.55, alpha=0.65)
        ax.set_axisbelow(True)
        ax.text(0.015, 0.96, panel, transform=ax.transAxes, ha="left", va="top")
    axes[0].text(0.5 * (scenario["t_fault"] + scenario["t_clear"]), 0.97, "fault-on",
                 transform=axes[0].get_xaxis_transform(), ha="center", va="top",
                 fontsize=7.5, color="0.35")
    axes[1].set_xlabel("Time [s]")
    generator_handles = [Line2D([0], [0], color="0.25", lw=1.5, ls=gen_style[g], label=f"G{g + 1}")
                         for g in (gen_i, gen_j)]
    legend_sources = axes[0].legend(handles=_source_handles(), loc="best", ncol=3, frameon=False,
                                    handlelength=1.5, columnspacing=0.75, handletextpad=0.35,
                                    borderpad=0.15)
    axes[0].add_artist(legend_sources)
    axes[1].legend(handles=generator_handles, loc="best", ncol=2, frameon=False, handlelength=1.7,
                   columnspacing=0.8, handletextpad=0.35, borderpad=0.15)
    return fig


def plot_all_generators(scenario, n_gen):
    """Supplement figure: rotor angle of every generator in the same scenario."""
    import matplotlib.pyplot as plt

    n_columns = 2
    n_rows = int(np.ceil(n_gen / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(AAAI_COL_WIDTH, 1.48 * n_rows),
                             sharex=True, constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for generator, ax in enumerate(axes):
        if generator >= n_gen:
            ax.set_visible(False)
            continue
        _event_shading(ax, scenario)
        for source in ("ODE", "DAE", "Ours"):
            traj, style = scenario[source], SOURCE_STYLE[source]
            ax.plot(np.asarray(traj.t, dtype=float), np.asarray(traj.delta, dtype=float)[:, generator],
                    color=style["color"], lw=style["lw"], zorder=style["zorder"])
        ax.set_title(f"G{generator + 1}", pad=2.0)
        ax.set_ylabel(r"$\delta$ [rad]")
        ax.set_xlim(0.0, scenario["t_total"])
        ax.grid(True, color="0.85", lw=0.55, alpha=0.65)
        ax.set_axisbelow(True)
    for ax in axes[(n_rows - 1) * n_columns:n_rows * n_columns]:
        if ax.get_visible():
            ax.set_xlabel("Time [s]")
    axes[0].legend(handles=_source_handles(), loc="best", ncol=3, frameon=False, handlelength=1.5,
                   columnspacing=0.6, handletextpad=0.3, borderpad=0.1)
    return fig
