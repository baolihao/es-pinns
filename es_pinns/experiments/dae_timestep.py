"""Full-network DAE time-step convergence of the hard CCT (supplement table).

For one finite, uncensored interior severity per IEEE 9-, 14- and 30-bus
system, the full-network DAE hard CCT is re-extracted with time steps of 10,
5 and 2.5 ms. Clearing candidates are aligned with each DAE grid. The reduced
ODE only orders the DAE rollouts; every stability decision and every reported
boundary comes from DAE hard-margin signs. Each rollout is logged as soon as
it finishes, so an interrupted search resumes. No neural model is involved.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from es_pinns.faults import FaultConfig
from es_pinns.simulation import run_dae_case, run_ode_case
from es_pinns.system import PowerSystem

EVAL_VERSION = "dae-timestep-convergence"
HARD_THRESHOLD_RAD = np.pi
DAE_DT_VALUES_S = (0.0100, 0.0050, 0.0025)
SUCCESS_STATUSES = ["finite", "left_censored", "right_censored"]

# One interior severity per system; fault scenarios as in configs/case*.yaml.
DAE_TIMESTEP_CASES = {
    "case9_ieee": {
        "system": "IEEE 9-bus",
        "alpha": 0.90,
        "fault_type": 3, "fault_loc": 0,
        "mech_fault_gen": 1, "mech_fault_scale": 1.25,
        "clearing_strategy": "restore", "line_fault_lambda": 0.50,
    },
    "case14_ieee": {
        "system": "IEEE 14-bus",
        "alpha": 0.90,
        "fault_type": 4, "fault_loc": 6,
        "mech_fault_gen": 0, "mech_fault_scale": 1.0,
        "clearing_strategy": "remove_line", "line_fault_lambda": 0.50,
    },
    "case30_ieee": {
        "system": "IEEE 30-bus",
        "alpha": 0.70,
        "fault_type": 2, "fault_loc": 0,
        "mech_fault_gen": 0, "mech_fault_scale": 1.0,
        "clearing_strategy": "trip_fault_bus_lines", "line_fault_lambda": 0.50,
    },
}


def grid_aligned_tc_values(dt_s, tc_min_s=0.50, tc_max_s=1.50):
    """Clearing times in ``[tc_min_s, tc_max_s]`` that lie on the ``dt_s`` grid."""
    start = int(np.ceil((tc_min_s - 1e-12) / dt_s))
    stop = int(np.floor((tc_max_s + 1e-12) / dt_s))
    values = dt_s * np.arange(start, stop + 1, dtype=float)
    if len(values) < 2:
        raise ValueError("Clearing-time interval contains fewer than two aligned points.")
    return values


def make_config(spec, dt_s, tc_values, *, t_fault_s=0.20, t_total_s=2.00):
    return FaultConfig(
        fault_type=spec["fault_type"],
        fault_loc=spec["fault_loc"],
        mech_fault_gen=spec["mech_fault_gen"],
        mech_fault_scale=spec["mech_fault_scale"],
        alpha_low=0.0, alpha_high=1.0, n_alpha=101,
        t_fault=t_fault_s,
        t_clear=float(tc_values[len(tc_values) // 2]),
        t_total=t_total_s,
        dt=float(dt_s),
        clearing_strategy=spec["clearing_strategy"],
        line_fault_lambda=spec["line_fault_lambda"],
        t_clear_sweep=tc_values.tolist(),
    )


def hard_angle_margin(traj) -> float:
    delta = np.asarray(traj.delta, dtype=float)
    if delta.ndim != 2 or not np.all(np.isfinite(delta)):
        raise FloatingPointError("DAE trajectory contains non-finite rotor angles.")
    separation = np.max(delta, axis=1) - np.min(delta, axis=1)
    return float(np.max(separation) - HARD_THRESHOLD_RAD)


def _first_transition_index(margins):
    margins = np.asarray(margins, dtype=float)
    finite = np.isfinite(margins)
    for j in range(1, len(margins)):
        if finite[j - 1] and finite[j] and margins[j - 1] < 0.0 <= margins[j]:
            return j
    return None


def reduced_ode_cct_hint(system, spec, *, hint_dt_s=0.01, **grid):
    """Reduced-ODE hard CCT; used only to order the DAE rollouts."""
    tc_values = grid_aligned_tc_values(hint_dt_s, grid.get("tc_min_s", 0.50),
                                       grid.get("tc_max_s", 1.50))
    cfg = make_config(spec, hint_dt_s, tc_values,
                      t_fault_s=grid.get("t_fault_s", 0.20), t_total_s=grid.get("t_total_s", 2.00))
    margins = np.array([
        hard_angle_margin(run_ode_case(system, cfg, spec["alpha"], tc)) for tc in tc_values
    ])
    j = _first_transition_index(margins)
    if j is None:
        raise RuntimeError(
            f"No finite reduced-ODE hard-CCT hint for {spec['system']} at alpha={spec['alpha']}.")
    lo, hi = j - 1, j
    m_lo, m_hi = margins[lo], margins[hi]
    denom = m_hi - m_lo
    if abs(denom) < 1e-12:
        return float(0.5 * (tc_values[lo] + tc_values[hi]))
    return float(tc_values[lo] - m_lo * (tc_values[hi] - tc_values[lo]) / denom)


def dae_hard_cct_resumable(case_key, system, cfg, alpha, tc_values, cct_hint_s, log_path,
                           *, force_rollouts=False) -> dict:
    """Adaptive DAE hard-CCT search on an aligned clearing grid.

    DAE hard margins are evaluated near the hint and the search expands until
    it has one stable and one unstable point, then bisects; the root is
    interpolated linearly between the two bracketing margins. Every rollout is
    appended to ``log_path`` and reused when the search is repeated. Solver
    failures are recorded and never given a stability label.
    """
    if log_path.exists() and not force_rollouts:
        try:
            logged = pd.read_csv(log_path)
        except pd.errors.EmptyDataError:
            logged = pd.DataFrame()
    else:
        logged = pd.DataFrame()

    rows = logged.to_dict("records") if not logged.empty else []
    cache, failures = {}, {}
    for row in rows:
        index = int(row["tc_index"])
        value = float(row.get("hard_margin_rad", np.nan))
        cache[index] = value
        if not np.isfinite(value):
            failures[index] = str(row.get("solver_message", "previous solver failure"))

    def persist():
        frame = pd.DataFrame(rows)
        if not frame.empty:
            frame = frame.sort_values("tc_index").drop_duplicates("tc_index", keep="last")
        frame.to_csv(log_path, index=False)

    def margin_at(index):
        index = int(index)
        if index in cache:
            print(f"[ROLLOUT RESUME] {case_key} dt={1000*cfg.dt:g} ms "
                  f"tc={tc_values[index]:.4f} margin={cache[index]:.6g}")
            return cache[index]
        started = time.perf_counter()
        message = ""
        try:
            traj = run_dae_case(system, cfg, float(alpha), float(tc_values[index]))
            value = hard_angle_margin(traj)
            if not np.isfinite(value):
                raise FloatingPointError("non-finite DAE hard margin")
            all_finite = True
            max_separation_rad = value + HARD_THRESHOLD_RAD
            n_time_points = len(traj.t)
        except (RuntimeError, FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
            value = np.nan
            all_finite = False
            max_separation_rad = np.nan
            n_time_points = 0
            message = f"{type(exc).__name__}: {exc}"
            failures[index] = message
        elapsed_s = time.perf_counter() - started
        cache[index] = value
        rows[:] = [r for r in rows if int(r["tc_index"]) != index]
        rows.append({
            "eval_version": EVAL_VERSION,
            "case": case_key,
            "alpha": float(alpha),
            "dae_dt_s": float(cfg.dt),
            "tc_index": index,
            "t_clear_s": float(tc_values[index]),
            "hard_margin_rad": value,
            "max_separation_rad": max_separation_rad,
            "n_time_points": n_time_points,
            "all_finite": all_finite,
            "elapsed_s": elapsed_s,
            "solver_message": message,
        })
        persist()
        print(f"[DAE ROLLOUT] {case_key} dt={1000*cfg.dt:g} ms "
              f"tc={tc_values[index]:.4f} margin={value:.6g} elapsed={elapsed_s:.1f}s")
        return value

    def result(status, *, cct=np.nan, lo=None, hi=None, m_lo=np.nan, m_hi=np.nan, message=""):
        first_error = next(iter(failures.values()), message) if failures else message
        return {
            "dae_cct_s": float(cct) if np.isfinite(cct) else np.nan,
            "status": status,
            "bracket_lo_s": np.nan if lo is None else float(tc_values[lo]),
            "bracket_hi_s": np.nan if hi is None else float(tc_values[hi]),
            "margin_lo_rad": m_lo,
            "margin_hi_rad": m_hi,
            "n_dae_rollouts": len(cache),
            "n_solver_failures": len(failures),
            "solver_message": first_error,
            "rollout_log": str(log_path),
        }

    n_tc = len(tc_values)
    if n_tc < 2 or not np.isfinite(cct_hint_s):
        return result("solver_failure", message="Invalid clearing grid or ODE hint.")

    insertion = int(np.searchsorted(tc_values, cct_hint_s, side="right"))
    initial = sorted({int(np.clip(insertion - 1, 0, n_tc - 1)), int(np.clip(insertion, 0, n_tc - 1))})
    finite = [(i, margin_at(i)) for i in initial]
    finite = [(i, m) for i, m in finite if np.isfinite(m)]

    if not finite:
        center = int(np.argmin(np.abs(tc_values - cct_hint_s)))
        for radius in range(1, 6):
            for index in (center - radius, center + radius):
                if 0 <= index < n_tc:
                    value = margin_at(index)
                    if np.isfinite(value):
                        finite.append((index, value))
                        break
            if finite:
                break
    if not finite:
        return result("solver_failure", message="No converged DAE rollout near ODE hint.")

    stable = [(i, m) for i, m in finite if m < 0.0]
    unstable = [(i, m) for i, m in finite if m >= 0.0]

    if stable and unstable:
        lo, m_lo = max(stable, key=lambda pair: pair[0])
        hi, m_hi = min(unstable, key=lambda pair: pair[0])
        if lo >= hi:
            return result("solver_failure", message="Non-monotone local DAE signs near ODE hint.")
    elif stable:
        lo, m_lo = max(stable, key=lambda pair: pair[0])
        hi = None
        step = 1
        while lo < n_tc - 1:
            candidate = min(n_tc - 1, lo + step)
            value = margin_at(candidate)
            if not np.isfinite(value):
                return result("solver_failure", lo=lo, hi=candidate, m_lo=m_lo,
                              message="Failure before unstable bracket.")
            if value >= 0.0:
                hi, m_hi = candidate, value
                break
            lo, m_lo = candidate, value
            step = max(1, min(2 * step, n_tc - 1 - lo)) if lo < n_tc - 1 else 0
        if hi is None:
            return result("right_censored", cct=tc_values[lo], lo=lo, m_lo=m_lo)
    else:
        hi, m_hi = min(unstable, key=lambda pair: pair[0])
        lo = None
        step = 1
        while hi > 0:
            candidate = max(0, hi - step)
            value = margin_at(candidate)
            if not np.isfinite(value):
                return result("solver_failure", lo=candidate, hi=hi, m_hi=m_hi,
                              message="Failure before stable bracket.")
            if value < 0.0:
                lo, m_lo = candidate, value
                break
            hi, m_hi = candidate, value
            step = max(1, min(2 * step, hi)) if hi > 0 else 0
        if lo is None:
            return result("left_censored", cct=tc_values[hi], hi=hi, m_hi=m_hi)

    while hi - lo > 1:
        mid = (lo + hi) // 2
        m_mid = margin_at(mid)
        if not np.isfinite(m_mid):
            return result("solver_failure", lo=lo, hi=hi, m_lo=m_lo, m_hi=m_hi,
                          message="Failure inside finite bracket.")
        if m_mid < 0.0:
            lo, m_lo = mid, m_mid
        else:
            hi, m_hi = mid, m_mid

    t_lo, t_hi = float(tc_values[lo]), float(tc_values[hi])
    denom = m_hi - m_lo
    root = 0.5 * (t_lo + t_hi) if abs(denom) < 1e-12 else t_lo - m_lo * (t_hi - t_lo) / denom
    return result("finite", cct=root, lo=lo, hi=hi, m_lo=m_lo, m_hi=m_hi)


def evaluate_dae_timestep(
    systems_dir,
    output_dir,
    *,
    cases: dict | None = None,
    dt_values_s=DAE_DT_VALUES_S,
    t_fault_s: float = 0.20,
    t_total_s: float = 2.00,
    tc_min_s: float = 0.50,
    tc_max_s: float = 1.50,
    ode_hint_dt_s: float = 0.01,
    resume_completed: bool = True,
    force_rollouts: bool = False,
) -> pd.DataFrame:
    """DAE hard CCT for every case and time step; written to ``dae_timestep_convergence_raw.csv``."""
    cases = DAE_TIMESTEP_CASES if cases is None else cases
    output_dir = Path(output_dir)
    rollout_dir = output_dir / "rollouts"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "dae_timestep_convergence_raw.csv"
    grid = dict(tc_min_s=tc_min_s, tc_max_s=tc_max_s)
    events = dict(t_fault_s=t_fault_s, t_total_s=t_total_s)

    existing = pd.DataFrame()
    if results_path.exists() and resume_completed:
        try:
            existing = pd.read_csv(results_path)
            if "eval_version" not in existing.columns:
                existing = pd.DataFrame()
            else:
                existing = existing[existing["eval_version"].eq(EVAL_VERSION)].copy()
        except pd.errors.EmptyDataError:
            existing = pd.DataFrame()

    result_rows = existing.to_dict("records") if not existing.empty else []
    systems = {key: PowerSystem(Path(systems_dir) / f"{key}.json") for key in cases}
    ode_hints = {}
    for case_key, spec in cases.items():
        started = time.perf_counter()
        ode_hints[case_key] = reduced_ode_cct_hint(systems[case_key], spec,
                                                   hint_dt_s=ode_hint_dt_s, **grid, **events)
        print(f"[ODE HINT] {case_key} alpha={spec['alpha']:.3f} "
              f"CCT={ode_hints[case_key]:.6f}s elapsed={time.perf_counter()-started:.2f}s")

    for case_key, spec in cases.items():
        alpha = float(spec["alpha"])
        for dt_s in dt_values_s:
            complete = False
            if not existing.empty:
                mask = (
                    existing["case"].eq(case_key)
                    & np.isclose(existing["alpha"], alpha)
                    & np.isclose(existing["dae_dt_s"], dt_s)
                    & existing["status"].isin(SUCCESS_STATUSES)
                )
                complete = bool(mask.any())
            if complete and resume_completed:
                print(f"[RESULT RESUME] {case_key} alpha={alpha:.3f} dt={1000*dt_s:g} ms")
                continue

            result_rows = [
                row for row in result_rows
                if not (row.get("case") == case_key
                        and np.isclose(float(row.get("alpha", np.nan)), alpha)
                        and np.isclose(float(row.get("dae_dt_s", np.nan)), dt_s))
            ]
            tc_values = grid_aligned_tc_values(dt_s, tc_min_s, tc_max_s)
            cfg = make_config(spec, dt_s, tc_values, **events)
            log_path = rollout_dir / f"{case_key}_alpha{alpha:.4f}_dt{1000.0 * dt_s:g}ms.csv"
            started = time.perf_counter()
            extracted = dae_hard_cct_resumable(
                case_key, systems[case_key], cfg, alpha, tc_values, ode_hints[case_key],
                log_path, force_rollouts=force_rollouts,
            )
            row = {
                "eval_version": EVAL_VERSION,
                "case": case_key,
                "system": spec["system"],
                "alpha": alpha,
                "dae_dt_s": float(dt_s),
                "threshold_rad": HARD_THRESHOLD_RAD,
                "ode_cct_hint_s": ode_hints[case_key],
                "tc_min_s": float(tc_values[0]),
                "tc_max_s": float(tc_values[-1]),
                "elapsed_s_this_call": time.perf_counter() - started,
                **extracted,
            }
            result_rows.append(row)
            pd.DataFrame(result_rows).to_csv(results_path, index=False)
            print(f"[DAE CCT] {case_key} alpha={alpha:.3f} dt={1000*dt_s:g} ms "
                  f"status={row['status']} CCT={row['dae_cct_s']:.6f}s "
                  f"rollouts={row['n_dae_rollouts']} failures={row['n_solver_failures']}")

    results = pd.DataFrame(result_rows)
    if not results.empty:
        results = (
            results.sort_values(["case", "dae_dt_s"], ascending=[True, False])
            .drop_duplicates(["case", "alpha", "dae_dt_s"], keep="last")
        )
        results.to_csv(results_path, index=False)
    return results


def convergence_table(results, output_dir, *, cases: dict | None = None):
    """Differences to the finest (2.5 ms) CCT, the table and its LaTeX.

    Writes ``dae_timestep_convergence_summary.csv`` and
    ``tab_dae_timestep_convergence.tex``; returns ``(table, latex)``. Every
    case needs a finite CCT at every time step.
    """
    cases = DAE_TIMESTEP_CASES if cases is None else cases
    output_dir = Path(output_dir)
    required = {(case, dt) for case in cases for dt in DAE_DT_VALUES_S}
    available = {
        (row.case, float(row.dae_dt_s))
        for row in results.itertuples()
        if row.status == "finite" and np.isfinite(row.dae_cct_s)
    }
    missing = sorted(required - available)
    if missing:
        raise RuntimeError(f"Cannot build convergence table; missing finite results: {missing}")

    finite = results[results["status"].eq("finite")].copy()
    finest = finite[np.isclose(finite["dae_dt_s"], min(DAE_DT_VALUES_S))].set_index("case")["dae_cct_s"]
    finite["finest_cct_s"] = finite["case"].map(finest)
    finite["abs_difference_vs_2p5ms_ms"] = 1000.0 * np.abs(finite["dae_cct_s"] - finite["finest_cct_s"])
    finite.to_csv(output_dir / "dae_timestep_convergence_summary.csv", index=False)

    wide = finite.pivot(index="case", columns="dae_dt_s", values="dae_cct_s")
    table_rows = []
    for case_key, spec in cases.items():
        diffs = finite.loc[finite["case"].eq(case_key), "abs_difference_vs_2p5ms_ms"]
        table_rows.append({
            "System": spec["system"],
            "alpha": spec["alpha"],
            "CCT_10ms_s": wide.loc[case_key, 0.0100],
            "CCT_5ms_s": wide.loc[case_key, 0.0050],
            "CCT_2p5ms_s": wide.loc[case_key, 0.0025],
            "max_abs_diff_ms": float(diffs.max()),
        })
    table = pd.DataFrame(table_rows)

    latex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Full-network DAE time-step convergence at one finite, uncensored interior severity per system. Each hard CCT is extracted using event-grid-aligned adaptive DAE rollouts; differences are measured relative to the finest $2.5$-ms result.}",
        r"\label{tab:dae_timestep_convergence}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        "System & $\\alpha$ & CCT, 10 ms (s) & CCT, 5 ms (s) & CCT, 2.5 ms (s) & Max. diff. (ms) " + r"\\",
        r"\midrule",
    ]
    for row in table.itertuples(index=False):
        latex.append(
            f"{row.System} & {row.alpha:.2f} & {row.CCT_10ms_s:.5f} & "
            f"{row.CCT_5ms_s:.5f} & {row.CCT_2p5ms_s:.5f} & {row.max_abs_diff_ms:.2f} " + r"\\"
        )
    latex.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    latex = "\n".join(latex) + "\n"
    (output_dir / "tab_dae_timestep_convergence.tex").write_text(latex, encoding="utf-8")
    return table, latex


def write_dae_manifest(output_dir, *, cases: dict | None = None, project_dir=None,
                       n_cpu=None, tc_interval_s=(0.50, 1.50)) -> Path:
    """Record solver settings, the boundary protocol and the outputs."""
    import torch

    cases = DAE_TIMESTEP_CASES if cases is None else cases
    output_dir = Path(output_dir)
    manifest = {
        "eval_version": EVAL_VERSION,
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "project_dir": str(project_dir),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cpu_affinity": n_cpu,
        "dae_integration": {
            "scheme": "fixed-step implicit trapezoidal",
            "time_steps_s": list(DAE_DT_VALUES_S),
            "newton_max_iterations": 15,
            "newton_residual_tolerance": 1e-8,
            "switching_correction": "zero-step algebraic correction at fault application and clearing",
        },
        "boundary_protocol": {
            "hard_angle_threshold_rad": HARD_THRESHOLD_RAD,
            "definition": "first stable-to-unstable hard-margin crossing",
            "search": "ODE-ordered adaptive DAE bracket, aligned-grid bisection, endpoint-margin linear refinement",
            "failure_handling": "solver failures are recorded and never assigned a stability label",
            "tc_interval_s": list(tc_interval_s),
        },
        "case_specs": cases,
        "outputs": {
            "raw_results": str(output_dir / "dae_timestep_convergence_raw.csv"),
            "summary": str(output_dir / "dae_timestep_convergence_summary.csv"),
            "latex_table": str(output_dir / "tab_dae_timestep_convergence.tex"),
            "rollout_directory": str(output_dir / "rollouts"),
        },
    }
    path = output_dir / "dae_timestep_convergence_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
