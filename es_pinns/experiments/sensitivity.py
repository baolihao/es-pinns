"""Learned versus independent reduced-ODE CCT sensitivity.

Compares the implicit learned boundary slope with centred differences of
independently root-refined ODE CCTs, with step and solver convergence checks.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from es_pinns.faults import build_fault_dynamics, build_post_fault_y_red
from es_pinns.stability import (
    HighResolutionModelMargin,
    direct_first_crossing,
    fixed_time_grid,
    full_model_graph,
    hard_and_smooth_margin,
    learned_smooth_margin_derivatives,
)


@dataclass(frozen=True)
class ReferenceSettings:
    h_t: float = 1e-3
    beta: float = 50.0
    epsilon: float = 1e-6
    angle_threshold: float = float(np.pi)
    ode_rtol: float = 1e-9
    ode_atol: float = 1e-11
    max_step: float = 0.01
    root_xtol: float = 1e-8
    root_rtol: float = 1e-12


class IndependentODEMargin:
    """Direct double-precision DOP853 reference with exact event restarts.

    A vectorized RHS implements the same reduced swing equations. DOP853
    differs from the RK45 path used by the existing high-resolution helper.
    Dense output samples the same fixed physical-time grid; max_step is an
    integration control, independent of h_t. Both are recorded in outputs.
    """

    def __init__(self, system, cfg, alpha, tc_max, settings=ReferenceSettings()):
        self.system, self.cfg, self.settings = system, cfg, settings
        self.t_eval = fixed_time_grid(cfg.t_total, settings.h_t)
        self.cache = {}
        dynamics = build_fault_dynamics(system, cfg, float(alpha))
        self.fault_rhs = self._rhs(dynamics.Y_fault, dynamics.Pm_fault)
        self.post_rhs = self._rhs(build_post_fault_y_red(system, cfg), system.Pm0)
        self.fault_solution = self._solve(
            self.fault_rhs, cfg.t_fault, tc_max,
            np.r_[system.delta0, system.omega0],
        )

    def _rhs(self, y_red, pm):
        s = self.system
        coefficient = s.E_mag[:, None] * s.E_mag[None, :] * np.abs(y_red)
        phase = np.angle(y_red)
        def rhs(_t, state):
            delta, omega = state[:s.n_gen], state[s.n_gen:]
            pe = (coefficient * np.cos(delta[:, None] - delta[None, :] - phase)).sum(axis=1)
            return np.r_[s.wb * (omega - s.omega0),
                         (pm - pe - s.D * (omega - s.omega0)) / (2 * s.H)]
        return rhs

    def _solve(self, rhs, start, stop, initial):
        s = self.settings
        sol = solve_ivp(rhs, (float(start), float(stop)), initial, method="DOP853",
                        dense_output=True, rtol=s.ode_rtol, atol=s.ode_atol,
                        max_step=s.max_step)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    def states(self, tc):
        if not self.cfg.t_fault < tc < self.cfg.t_total:
            raise ValueError("Clearing time must lie strictly between fault and horizon.")
        state_c = self.fault_solution.sol(tc)
        post = self._solve(self.post_rhs, tc, self.cfg.t_total, state_c)
        states = np.empty((len(self.t_eval), 2 * self.system.n_gen))
        pre = self.t_eval < self.cfg.t_fault
        fault = (self.t_eval >= self.cfg.t_fault) & (self.t_eval < tc)
        clear = self.t_eval >= tc
        states[pre] = np.r_[self.system.delta0, self.system.omega0]
        states[fault] = self.fault_solution.sol(self.t_eval[fault]).T
        states[clear] = post.sol(self.t_eval[clear]).T
        return states

    def margins(self, tc):
        key = float(tc)
        if key not in self.cache:
            s = self.settings
            delta = self.states(key)[:, :self.system.n_gen]
            self.cache[key] = hard_and_smooth_margin(
                delta, beta=s.beta, epsilon=s.epsilon, angle_threshold=s.angle_threshold)
        return self.cache[key]


def write_manifest(path, settings, **extra):
    import platform

    import scipy
    payload = dict(version="es-pinns-sensitivity-1", settings=asdict(settings),
                   python=platform.python_version(), numpy=np.__version__,
                   scipy=scipy.__version__, **extra)
    Path(path).write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _json_default(value):
    """Serialize numpy values in cache identities.

    Only called for objects json cannot encode, so cache keys of identities
    that were already plain JSON (e.g. the Case-30 restore runs) are unchanged.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def cached_ode_roots(system, cfg, alpha, tc_grid, settings, cache_dir):
    """Resume-safe direct reference roots; cache keys include all solver controls."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    identity = dict(alpha=float(alpha).hex(), cfg=asdict(cfg), settings=asdict(settings),
                    grid=np.asarray(tc_grid, float).tolist(),
                    system_hash=hashlib.sha256(system.params_path.read_bytes()).hexdigest(),
                    version="direct_dop853_v1")
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=_json_default).encode()).hexdigest()
    path = cache_dir / f"roots_{key}.json"
    if path.exists():
        return json.loads(path.read_text())["roots"]
    start = time.perf_counter()
    evaluator = IndependentODEMargin(system, cfg, float(alpha), float(tc_grid[-1]), settings)
    roots = {}
    for index, name in enumerate(("hard", "smooth")):
        roots[name] = direct_first_crossing(
            lambda tc, index=index: evaluator.margins(tc)[index], tc_grid,
            xtol=settings.root_xtol, rtol=settings.root_rtol,
        )
    roots["n_trajectory_evaluations"] = len(evaluator.cache)
    roots["compute_seconds"] = time.perf_counter() - start
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(identity=identity, roots=roots), indent=2, default=_json_default))
    temporary.replace(path)
    return roots


def validate_ode_sensitivity(system, cfg, alphas, tc_grid, cache_dir, *,
                             h_values=(0.01, 0.005, 0.0025),
                             settings=ReferenceSettings(),
                             tight_settings=None, abs_tol=0.002, rel_tol=0.02,
                             max_root_jump_s=0.1, progress=print):
    """Independent centered CCT differences with step AND solver convergence.

    Primary derivative is the finest-step, tight-solver smooth-CCT difference.
    Hard-CCT derivatives are separate diagnostics. Rejections are retained.
    Numerical acceptance does not mathematically guarantee branch smoothness;
    direct first-crossing scans, root-jump and slope diagnostics supplement it.
    """
    from dataclasses import replace
    h_values = tuple(float(h) for h in h_values)
    if len(h_values) != 3 or not np.allclose(h_values, np.array([4, 2, 1])*h_values[-1]) or min(h_values) <= 0:
        raise ValueError("Use exactly three positive steps h, h/2, h/4.")
    tight_settings = tight_settings or replace(settings, ode_rtol=1e-11, ode_atol=1e-13,
                                               max_step=settings.max_step/2, root_xtol=1e-10)
    rows, diagnostics = [], []
    for i, alpha in enumerate(np.asarray(alphas, float)):
        profile_roots = {}
        in_domain = alpha - max(h_values) >= cfg.alpha_low and alpha + max(h_values) <= cfg.alpha_high
        for profile, controls in (("standard", settings), ("tight", tight_settings)):
            offsets = [0.] + ([v for h in h_values for v in (-h, h)] if in_domain else [])
            roots = {}
            for offset in offsets:
                severity = float(alpha + offset)
                roots[offset] = cached_ode_roots(system, cfg, severity, tc_grid, controls, cache_dir)
                for name in ("smooth", "hard"):
                    diagnostics.append(dict(alpha=float(alpha), severity=severity, offset=offset,
                                            profile=profile, margin_kind=name, **roots[offset][name]))
            profile_roots[profile] = roots
        for name in ("smooth", "hard"):
            row = dict(alpha=float(alpha), margin_kind=name, in_domain=in_domain)
            for profile, roots in profile_roots.items():
                row[f"{profile}_root_s"] = roots[0.][name]["cct_s"]
                for level, h in enumerate(h_values):
                    minus = roots.get(-h, {}).get(name, {}).get("cct_s", np.nan)
                    plus = roots.get(h, {}).get(name, {}).get("cct_s", np.nan)
                    row[f"{profile}_fd_h{level}_s_per_alpha"] = (
                        (plus-minus)/(2*h) if np.isfinite(minus) and np.isfinite(plus) else np.nan)
            d0, d1, d2 = [row[f"tight_fd_h{j}_s_per_alpha"] for j in range(3)]
            tol = abs_tol + rel_tol * abs(d2)
            row["step_change_s_per_alpha"] = abs(d2-d1)
            row["solver_change_s_per_alpha"] = float(np.max([
                abs(row[f"standard_fd_h{j}_s_per_alpha"] - row[f"tight_fd_h{j}_s_per_alpha"])
                for j in range(3)]))
            roots = profile_roots["tight"]
            center = roots[0.][name]["cct_s"]
            finite = in_domain and all(
                np.isfinite(profile[0.][name]["cct_s"]) and all(
                    np.isfinite(profile[v][name]["cct_s"])
                    for h in h_values for v in (-h, h))
                for profile in profile_roots.values())
            jump = max((abs(roots[v][name]["cct_s"]-center)
                        for h in h_values for v in (-h, h)), default=np.inf) if finite else np.inf
            reasons = []
            if not in_domain:
                reasons.append("severity_endpoint")
            if not finite:
                reasons.append("censored_or_nonfinite_stencil")
            if finite and jump > max_root_jump_s:
                reasons.append("large_local_root_jump")
            if not np.isfinite(d2) or row["step_change_s_per_alpha"] > tol:
                reasons.append("step_not_converged")
            if not np.isfinite(row["solver_change_s_per_alpha"]) or row["solver_change_s_per_alpha"] > tol:
                reasons.append("solver_not_converged")
            row.update(valid_reference=not reasons, exclusion_reason=";".join(reasons),
                       max_neighbor_root_jump_s=jump,
                       reference_s_per_alpha=d2 if not reasons else np.nan,
                       fd_root_tolerance_bound_s_per_alpha=tight_settings.root_xtol/h_values[-1])
            rows.append(row)
        if progress:
            progress(f"[ODE sensitivity] {i+1}/{len(alphas)} alpha={alpha:.6f}")
    return rows, diagnostics


def compare_model_sensitivity(model, cfg, alphas, tc_grid, settings=ReferenceSettings(),
                              root_xtol=1e-5, min_abs_slope=1e-6,
                              event_grid_tol=1e-6, progress=print):
    rows = []
    with full_model_graph(model):
        for i, alpha in enumerate(alphas):
            margin = HighResolutionModelMargin(
                model, cfg, float(alpha), settings.h_t, settings.beta,
                settings.epsilon, settings.angle_threshold)
            root = direct_first_crossing(margin.smooth, tc_grid, xtol=root_xtol)
            row = dict(alpha=float(alpha), **root)
            row.update(implicit_s_per_alpha=np.nan, valid_model=False, exclusion_reason=root["status"])
            if np.isfinite(root["cct_s"]):
                m, da, dc, distance = learned_smooth_margin_derivatives(
                    model, cfg, float(alpha), root["cct_s"], h_t=settings.h_t,
                    beta=settings.beta, epsilon=settings.epsilon,
                    angle_threshold=settings.angle_threshold)
                root_distance = abs(m/dc) if dc else np.inf
                valid = (np.isfinite([m, da, dc]).all() and dc >= min_abs_slope
                         and distance > event_grid_tol and root_distance <= 2*root_xtol)
                row.update(margin_at_root=m, dmargin_dalpha=da, dmargin_dtclear=dc,
                           event_grid_distance_s=distance, valid_model=bool(valid),
                           implicit_s_per_alpha=-da/dc if valid else np.nan,
                           exclusion_reason="" if valid else "ill_conditioned_event_grid_or_root_residual",
                           root_margin_distance_estimate_s=root_distance)
            rows.append(row)
            if progress:
                progress(f"[Model sensitivity] {i+1}/{len(alphas)} alpha={alpha:.6f}")
    return rows


def sensitivity_metrics(pred, ref, valid):
    pred, ref, valid = np.asarray(pred), np.asarray(ref), np.asarray(valid, bool)
    mask = valid & np.isfinite(pred) & np.isfinite(ref)
    p, r = pred[mask], ref[mask]
    error = p-r
    corr = float(np.corrcoef(p, r)[0, 1]) if len(p)>1 and np.std(p)>0 and np.std(r)>0 else np.nan
    return dict(n_valid=int(mask.sum()), n_total=len(mask),
                sensitivity_mae_ms_per_alpha=float(1000*np.mean(abs(error))) if len(error) else np.nan,
                sensitivity_p95_ms_per_alpha=float(1000*np.percentile(abs(error), 95)) if len(error) else np.nan,
                sensitivity_nrmse=float(np.linalg.norm(error)/np.linalg.norm(r)) if len(r) and np.linalg.norm(r)>0 else np.nan,
                sensitivity_corr=corr,
                sign_agreement=float(np.mean(np.sign(p)==np.sign(r))) if len(r) else np.nan)


# ---------------------------------------------------------------------------
# Fig. 3 insets: the three cross-system ES-PINNs
# ---------------------------------------------------------------------------

FIG3_CASES = {
    "case9_ieee": {"label": "IEEE 9-bus", "setup": "case9"},
    "case14_ieee": {"label": "IEEE 14-bus", "setup": "case14"},
    "case30_ieee": {"label": "IEEE 30-bus", "setup": "case30"},
}

# The primary benchmark: the 50 held-out severities of the 101-point grid,
# evaluated for every seed (the relative error quoted in the paper text).
RESTORE_CASES = {
    "case30_restore": {"label": "IEEE 30-bus restore", "setup": "case30_restore",
                       "alphas": np.linspace(0.01, 0.99, 50)},
}


def select_alphas(cfg, arrays, h_max, *, max_points=51, only_finite=True):
    """Severities of a run report that admit a centred difference of step ``h_max``.

    With ``only_finite`` the severities whose report CCT is censored are
    skipped, since they cannot give a finite difference. At most
    ``max_points`` evenly spaced severities are kept.
    """
    alpha = np.asarray(arrays["alpha_grid"], dtype=float)
    keep = (alpha - h_max >= cfg.alpha_low - 1e-12) & (alpha + h_max <= cfg.alpha_high + 1e-12)
    if only_finite:
        tc = np.asarray(arrays["tc_grid"], dtype=float)
        for key in ("cct_ode_smooth", "cct_ode"):
            if key in arrays:
                cct = np.asarray(arrays[key], dtype=float)
                # censored rows may be stored as inf/nan or clipped to the scan ends
                keep &= np.isfinite(cct) & (cct > tc.min() + 1e-9) & (cct < tc.max() - 1e-9)
                break
    selected = alpha[keep]
    if max_points is not None and len(selected) > max_points:
        idx = np.unique(np.rint(np.linspace(0, len(selected) - 1, max_points)).astype(int))
        selected = selected[idx]
    return selected


def evaluate_boundary_sensitivity(
    runs_root,
    output_dir,
    cache_dir,
    *,
    settings: ReferenceSettings,
    tight_settings: ReferenceSettings,
    h_values=(0.01, 0.005, 0.0025),
    tc_grid=None,
    fd_abs_tol: float = 0.002,
    fd_rel_tol: float = 0.02,
    max_root_jump_s: float = 0.10,
    min_abs_model_margin_slope: float = 1e-6,
    event_grid_tol: float = 1e-6,
    model_root_xtol: float = 1e-5,
    max_alpha_points: int | None = 51,
    only_finite_report_alphas: bool = True,
    seeds=(0,),
    force_model: bool = False,
    cases: dict | None = None,
) -> dict:
    """Learned implicit CCT sensitivity against independent reduced-ODE differences.

    For each case (default: the three Fig. 3 configurations) and seed, the
    implicit slope ``-dM/dalpha / dM/dt_clear`` at the root-refined learned
    boundary is compared with centred differences of independently
    integrated ODE smooth CCTs (:func:`validate_ode_sensitivity`). A case
    may fix its severities with an ``"alphas"`` entry (see
    ``RESTORE_CASES``); otherwise they are taken from the run report. ODE roots
    are cached in ``cache_dir`` and model results in ``output_dir``, so an
    interrupted run resumes.

    Returns a dict of DataFrames: ``runs``, ``reference``, ``per_alpha``,
    ``summary`` (per run), ``by_system`` and ``inset`` (the Fig. 3 inset
    data). All of them are also written to ``output_dir``.
    """
    import gc

    import pandas as pd
    import torch

    from es_pinns.config import fault_config, load_config, system_path
    from es_pinns.runs import (
        cache_is_current, checkpoint_identity, identity_digest, load_run_model, mark_cache,
        runtime_environment, seed_runs,
    )
    from es_pinns.system import PowerSystem

    cases = FIG3_CASES if cases is None else cases
    runs_root, output_dir, cache_dir = Path(runs_root), Path(output_dir), Path(cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tc_grid = np.linspace(0.50, 1.50, 101) if tc_grid is None else np.asarray(tc_grid, float)
    configs = {key: load_config(spec["setup"]) for key, spec in cases.items()}

    def seed_of(path):
        return int(Path(path).name[4:])

    resolved_runs = {
        case: list(seed_runs(runs_root, spec["setup"], "es_pinn", list(seeds)).values())
        for case, spec in cases.items()
    }
    runs = pd.DataFrame([
        {"case": case, "system": cases[case]["label"], "seed": seed_of(p), "run_dir": str(p)}
        for case, paths in resolved_runs.items() for p in paths
    ])

    context = {}
    for case_key, config in configs.items():
        cfg, system = fault_config(config), PowerSystem(system_path(config))
        if "alphas" in cases[case_key]:
            alphas = np.asarray(cases[case_key]["alphas"], dtype=float)
        else:
            # Severities of the run report, as plotted in Fig. 3.
            report = resolved_runs[case_key][0] / "report" / "report_arrays.npz"
            with np.load(report, allow_pickle=True) as data:
                arrays = {key: np.asarray(data[key]) for key in data.files}
            alphas = select_alphas(cfg, arrays, max(h_values), max_points=max_alpha_points,
                                   only_finite=only_finite_report_alphas)
        context[case_key] = dict(cfg=cfg, system=system, alphas=alphas)
        print(f"{case_key}: {len(alphas)} severities in [{alphas.min():.3f}, {alphas.max():.3f}]; "
              f"runs={[p.name for p in resolved_runs[case_key]]}")

    write_manifest(
        output_dir / "manifest.json", settings,
        tight_settings=tight_settings.__dict__, h_values=h_values,
        tc_grid=tc_grid.tolist(), abs_tol_s_per_alpha=fd_abs_tol,
        rel_tol=fd_rel_tol, max_neighbor_root_jump_s=max_root_jump_s,
        min_abs_model_margin_slope=min_abs_model_margin_slope,
        event_grid_tol_s=event_grid_tol, model_root_xtol_s=model_root_xtol,
        runs={k: [str(p) for p in v] for k, v in resolved_runs.items()},
        alphas={k: v["alphas"].tolist() for k, v in context.items()},
        derivative_target="sampled-smooth ODE CCT; hard CCT is a separate diagnostic",
        runtime_environment=runtime_environment(),
    )

    # 1. Independent reduced-ODE references (the expensive, cached step).
    reference = {}
    for case_key, ctx in context.items():
        start = time.perf_counter()
        rows, diagnostics = validate_ode_sensitivity(
            ctx["system"], ctx["cfg"], ctx["alphas"], tc_grid, cache_dir,
            h_values=h_values, settings=settings, tight_settings=tight_settings,
            abs_tol=fd_abs_tol, rel_tol=fd_rel_tol, max_root_jump_s=max_root_jump_s,
            progress=lambda msg, c=case_key: print(f"[{c}] {msg}"),
        )
        ref = pd.DataFrame(rows).assign(case=case_key, system=cases[case_key]["label"])
        ref.to_csv(output_dir / f"{case_key}_ode_sensitivity_reference.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(
            output_dir / f"{case_key}_ode_sensitivity_direct_roots.csv", index=False)
        reference[case_key] = ref
        print(f"[{case_key}] done in {time.perf_counter() - start:.1f}s")

    # 2. Learned implicit sensitivity at each run's own refined root.
    def alpha_key(values):
        return np.round(np.asarray(values, dtype=float), 10)

    per_alpha, summaries = [], []
    for case_key, paths in resolved_runs.items():
        label = cases[case_key]["label"]
        smooth = reference[case_key].query("margin_kind == 'smooth'").copy()
        smooth["alpha_key"] = alpha_key(smooth["alpha"])
        for run_dir in paths:
            seed = seed_of(run_dir)
            out_path = output_dir / f"{case_key}__{run_dir.name}__model.csv"
            # Reused only for the same checkpoint, severities and protocol.
            identity = identity_digest(
                model=checkpoint_identity(run_dir, "es_pinn"), alphas=smooth["alpha"].to_numpy(),
                tc_grid=tc_grid, settings=settings, root_xtol=model_root_xtol,
                min_abs_slope=min_abs_model_margin_slope, event_grid_tol=event_grid_tol)
            if cache_is_current(out_path, identity) and not force_model:
                frame = pd.read_csv(out_path)
                print(f"[MODEL RESUME] {case_key} {run_dir.name}")
            else:
                model, _, cfg, checkpoint = load_run_model(run_dir, "es_pinn", configs[case_key])
                frame = pd.DataFrame(compare_model_sensitivity(
                    model, cfg, smooth["alpha"].to_numpy(), tc_grid, settings,
                    root_xtol=model_root_xtol, min_abs_slope=min_abs_model_margin_slope,
                    event_grid_tol=event_grid_tol,
                    progress=lambda msg, c=case_key, s=seed: print(f"[{c} seed {s}] {msg}"),
                ))
                frame["checkpoint"] = str(checkpoint)
                frame.to_csv(out_path, index=False)
                mark_cache(out_path, identity)
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            frame["alpha_key"] = alpha_key(frame["alpha"])
            merged = frame.drop(columns=["alpha"]).merge(
                smooth[["alpha", "alpha_key", "reference_s_per_alpha", "valid_reference",
                        "exclusion_reason"]],
                on="alpha_key", suffixes=("_model", "_reference"), validate="one_to_one",
            )
            if "dmargin_dtclear" not in merged:
                merged["dmargin_dtclear"] = np.nan
            merged["case"] = case_key
            merged["system"] = label
            merged["run_name"] = run_dir.name
            merged["seed"] = seed
            merged["valid_comparison"] = (merged["valid_model"].astype(bool)
                                          & merged["valid_reference"].astype(bool))
            per_alpha.append(merged)

            valid = merged["valid_comparison"]
            denom = np.abs(merged.loc[valid, "dmargin_dtclear"].to_numpy(dtype=float))
            summaries.append(dict(
                case=case_key, system=label, run_name=run_dir.name, seed=seed,
                **sensitivity_metrics(merged["implicit_s_per_alpha"],
                                      merged["reference_s_per_alpha"], valid),
                n_reference_valid=int(merged["valid_reference"].sum()),
                n_model_valid=int(merged["valid_model"].sum()),
                dmargin_dtclear_min=float(denom.min()) if denom.size else np.nan,
                dmargin_dtclear_median=float(np.median(denom)) if denom.size else np.nan,
            ))

    per_alpha_df = pd.concat(per_alpha, ignore_index=True)
    per_alpha_df.to_csv(output_dir / "sensitivity_per_alpha.csv", index=False)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(output_dir / "sensitivity_summary_by_run.csv", index=False)

    # 3. Per-system summary and the Fig. 3 inset data.
    by_system = summary_df.groupby("system", sort=False).agg(
        n_runs=("seed", "count"),
        corr_mean=("sensitivity_corr", "mean"), corr_std=("sensitivity_corr", "std"),
        rel_l2_mean=("sensitivity_nrmse", "mean"), rel_l2_std=("sensitivity_nrmse", "std"),
        sign_agreement_min=("sign_agreement", "min"),
        n_valid_min=("n_valid", "min"),
        denom_min=("dmargin_dtclear_min", "min"),
        denom_median=("dmargin_dtclear_median", "median"),
    )
    by_system.to_csv(output_dir / "sensitivity_summary_by_system.csv")

    inset = per_alpha_df.loc[:, [
        "case", "system", "run_name", "seed", "alpha",
        "reference_s_per_alpha", "implicit_s_per_alpha", "valid_reference", "valid_model",
        "valid_comparison",
    ]].rename(columns={"reference_s_per_alpha": "ode_s_per_alpha",
                       "implicit_s_per_alpha": "model_s_per_alpha"})
    inset.to_csv(output_dir / "inset_data.csv", index=False)
    print("Saved inset data ->", output_dir / "inset_data.csv")

    return dict(runs=runs, reference=pd.concat(reference.values()), per_alpha=per_alpha_df,
                summary=summary_df, by_system=by_system, inset=inset)
