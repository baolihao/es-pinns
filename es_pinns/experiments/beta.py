"""Sensitivity of the CCT error to the smooth-maximum sharpness beta.

For the three cross-system ES-PINNs of Fig. 3, root-refined learned
smooth-margin CCTs are compared with root-refined 1 ms reduced-ODE references
for several values of beta (supplement figure). One trajectory evaluation
returns the margins for every beta, so each ODE solve and each model
prediction is shared across the sweep.
"""

from __future__ import annotations

import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import logsumexp

from es_pinns.config import load_config
from es_pinns.experiments.figures import PAPER_RC as FIGURE_RC
from es_pinns.experiments.sensitivity import FIG3_CASES
from es_pinns.faults import build_fault_dynamics, build_post_fault_y_red
from es_pinns.runs import checkpoint_identity, identity_digest, load_run_model, seed_runs, setup_identity
from es_pinns.simulation import swing_rhs

EVAL_VERSION = "beta_root"
BETAS = (10, 15, 20, 30, 50, 75, 100, 150, 200)
ANGLE_THRESHOLD_RAD = np.pi
KEY_DECIMALS = 10


def _fixed_time_grid(t_total, ht):
    return np.linspace(0.0, float(t_total), int(round(t_total / ht)) + 1)


def hard_and_smooth_margins(delta, betas, eps):
    """Hard max-angle margin and the smooth margin for every beta."""
    delta = np.asarray(delta, dtype=float)
    hard = float(np.max(np.max(delta, axis=1) - np.min(delta, axis=1)))
    pair_values = []
    for i in range(delta.shape[1]):
        for j in range(i + 1, delta.shape[1]):
            diff = delta[:, i] - delta[:, j]
            pair_values.append(np.sqrt(diff * diff + eps ** 2))
    values = np.concatenate(pair_values)
    smooth = np.asarray([
        logsumexp(beta * values) / beta - ANGLE_THRESHOLD_RAD
        for beta in betas
    ])
    return hard - ANGLE_THRESHOLD_RAD, smooth


class MultiBetaODEMargin:
    """Reduced-ODE hard and multi-beta smooth margins at one severity."""

    def __init__(self, system, cfg, alpha, ht, tc_max, *, betas, eps, rtol, atol):
        self.system = system
        self.cfg = cfg
        self.alpha = float(alpha)
        self.ht = float(ht)
        self.betas, self.eps, self.rtol, self.atol = betas, eps, rtol, atol
        self.t_eval = _fixed_time_grid(cfg.t_total, ht)
        self.cache = {}
        self.n_post_solves = 0
        self.x0 = np.concatenate([system.delta0, system.omega0])
        dynamics = build_fault_dynamics(system, cfg, self.alpha)
        self.Y_fault = dynamics.Y_fault
        self.Pm_fault = dynamics.Pm_fault
        self.Y_post = build_post_fault_y_red(system, cfg)
        tf = float(cfg.t_fault)
        self.fault_solution = solve_ivp(
            lambda t, x: swing_rhs(system, x, self.Y_fault, self.Pm_fault),
            (tf, float(tc_max)), self.x0, dense_output=True,
            rtol=rtol, atol=atol, max_step=self.ht,
        )
        if not self.fault_solution.success:
            raise RuntimeError(self.fault_solution.message)

    def all(self, t_clear):
        tc = float(t_clear)
        key = round(tc, 12)
        if key in self.cache:
            return self.cache[key]
        tf, T = float(self.cfg.t_fault), float(self.cfg.t_total)
        x_tc = self.fault_solution.sol(tc)
        post = solve_ivp(
            lambda t, x: swing_rhs(self.system, x, self.Y_post, self.system.Pm0),
            (tc, T), x_tc, dense_output=True,
            rtol=self.rtol, atol=self.atol, max_step=self.ht,
        )
        if not post.success:
            raise RuntimeError(post.message)
        self.n_post_solves += 1
        n_gen = self.system.n_gen
        delta = np.empty((len(self.t_eval), n_gen), dtype=float)
        pre = self.t_eval < tf
        fault = (self.t_eval >= tf) & (self.t_eval < tc)
        cleared = self.t_eval >= tc
        delta[pre] = self.system.delta0
        if np.any(fault):
            delta[fault] = self.fault_solution.sol(self.t_eval[fault])[:n_gen].T
        if np.any(cleared):
            delta[cleared] = post.sol(self.t_eval[cleared])[:n_gen].T
        self.cache[key] = hard_and_smooth_margins(delta, self.betas, self.eps)
        return self.cache[key]

    def hard(self, t_clear):
        return float(self.all(t_clear)[0])

    def smooth(self, beta_index, t_clear):
        return float(self.all(t_clear)[1][beta_index])


class MultiBetaModelMargin:
    """Learned multi-beta smooth margins at one severity."""

    def __init__(self, model, cfg, alpha, ht, *, betas, eps):
        self.model = model
        self.cfg = cfg
        self.alpha = float(alpha)
        self.betas, self.eps = betas, eps
        self.t_eval = _fixed_time_grid(cfg.t_total, ht)
        self.cache = {}
        self.n_predictions = 0

    def all(self, t_clear):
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
        self.cache[key] = hard_and_smooth_margins(delta, self.betas, self.eps)[1]
        self.n_predictions += 1
        return self.cache[key]

    def smooth(self, beta_index, t_clear):
        return float(self.all(t_clear)[beta_index])


def _first_transition_index(row):
    row = np.asarray(row, dtype=float)
    finite = np.isfinite(row)
    if not np.all(finite):
        return None
    stable = row < 0.0
    transitions = np.where(stable[:-1] & (~stable[1:]))[0]
    return None if len(transitions) == 0 else int(transitions[0])


def refine_first_crossing(margin_fn, tc_grid, hint_row, *, xtol, rtol):
    """First stable-to-unstable root; ``hint_row`` only locates the first cell."""
    tc_grid = np.asarray(tc_grid, dtype=float)
    j = _first_transition_index(hint_row)
    f_left = float(margin_fn(tc_grid[0]))
    f_right = float(margin_fn(tc_grid[-1]))
    if f_left >= 0.0:
        return np.nan, "left_censored"
    if f_right < 0.0:
        return np.inf, "right_censored"

    if j is None:
        # Rare fallback when the saved beta=50 hint does not cross.
        previous = f_left
        j = None
        for idx in range(1, len(tc_grid)):
            current = float(margin_fn(tc_grid[idx]))
            if previous < 0.0 <= current:
                j = idx - 1
                break
            previous = current
        if j is None:
            raise RuntimeError("Could not locate the first sign-changing cell.")

    lo_idx, hi_idx = int(j), int(j + 1)
    f_lo = float(margin_fn(tc_grid[lo_idx]))
    f_hi = float(margin_fn(tc_grid[hi_idx]))
    while f_lo >= 0.0 and lo_idx > 0:
        hi_idx, f_hi = lo_idx, f_lo
        lo_idx -= 1
        f_lo = float(margin_fn(tc_grid[lo_idx]))
    while f_hi < 0.0 and hi_idx < len(tc_grid) - 1:
        lo_idx, f_lo = hi_idx, f_hi
        hi_idx += 1
        f_hi = float(margin_fn(tc_grid[hi_idx]))
    if not (f_lo < 0.0 <= f_hi):
        raise RuntimeError("Could not recover a stable-to-unstable bracket.")
    root = brentq(
        margin_fn, float(tc_grid[lo_idx]), float(tc_grid[hi_idx]),
        xtol=xtol, rtol=rtol, maxiter=100,
    )
    return float(root), "finite"


def _select_alpha_grid(alpha_grid, max_points):
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    if max_points is None or len(alpha_grid) <= max_points:
        return alpha_grid
    indices = np.unique(np.rint(np.linspace(0, len(alpha_grid) - 1, max_points)).astype(int))
    return alpha_grid[indices]


def _float_key(value):
    return round(float(value), KEY_DECIMALS)


def _complete_beta_block(frame, betas, case_key, alpha, run_name=None):
    if frame.empty or not {"case", "alpha", "beta"}.issubset(frame.columns):
        return False
    mask = frame["case"].eq(case_key) & np.isclose(frame["alpha"], alpha)
    if run_name is not None:
        if "run_name" not in frame.columns:
            return False
        mask &= frame["run_name"].eq(run_name)
    beta_keys = [_float_key(value) for value in frame.loc[mask, "beta"]]
    expected = {_float_key(value) for value in betas}
    return len(beta_keys) == len(expected) and set(beta_keys) == expected


def _report_arrays(run_dir):
    with np.load(Path(run_dir) / "report" / "report_arrays.npz") as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _load_resume(path, required, betas, ht_ref, force):
    if not path.exists() or force:
        return pd.DataFrame()
    try:
        loaded = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if "identity" not in loaded.columns or not required.issubset(loaded.columns):
        warnings.warn(f"Ignoring incompatible resume file: {path}")
        return pd.DataFrame()
    return loaded[
        loaded["eval_version"].eq(EVAL_VERSION)
        & np.isclose(loaded["ht_ref_s"], ht_ref)
        & loaded["beta"].isin(betas)
    ].copy()


def evaluate_beta_sensitivity(
    runs_root,
    output_dir,
    *,
    betas=BETAS,
    ht_ref: float = 1.0e-3,
    ode_rtol: float = 1.0e-9,
    ode_atol: float = 1.0e-11,
    root_xtol: float = 1.0e-5,
    root_rtol: float = 1.0e-12,
    smooth_abs_eps: float = 1.0e-6,
    max_alpha_points: int | None = 51,
    force_ode: bool = False,
    force_model: bool = False,
    cases: dict | None = None,
) -> dict:
    """Root-refined ODE and learned CCTs for every beta, and their MAEs.

    The saved beta = 50 report margins only locate the first crossing cell;
    every root is recomputed with ``ht_ref`` trajectory sampling and Brent
    refinement. Per-severity results are written after every severity, so an
    interrupted run resumes.

    Returns a dict of DataFrames: ``runs``, ``ode`` and ``model`` (per
    severity and beta), ``summary`` (MAE per case and beta) and ``by_seed``.
    """
    cases = FIG3_CASES if cases is None else cases
    betas = np.asarray(betas, dtype=float)
    runs_root, output_dir = Path(runs_root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = {key: load_config(spec["setup"]) for key, spec in cases.items()}
    resolved_runs = {case: list(seed_runs(runs_root, spec["setup"], "es_pinn").values())
                     for case, spec in cases.items()}
    runs = pd.DataFrame([
        {"case": case, "system": cases[case]["label"], "seed": int(p.name[4:]), "run_dir": str(p)}
        for case, paths in resolved_runs.items() for p in paths
    ])
    margin_options = dict(betas=betas, eps=smooth_abs_eps)
    root_options = dict(xtol=root_xtol, rtol=root_rtol)

    # Root-refined ODE reference, shared by all seeds.
    ode_path = output_dir / "beta_sensitivity_ode_per_alpha.csv"
    ode_existing = _load_resume(ode_path, {"eval_version", "case", "alpha", "beta", "ht_ref_s"},
                                betas, ht_ref, force_ode)
    ode_rows = ode_existing.to_dict("records")

    def with_identity(frame, column, value):
        if frame.empty or "identity" not in frame.columns:
            return frame.iloc[0:0]
        return frame[frame[column].eq(value) & frame["identity"].astype(str).eq(value_id[value])]

    value_id = {}
    case_context = {}
    for case_key in cases:
        run_dir = resolved_runs[case_key][0]
        model0, system, cfg, _ = load_run_model(run_dir, "es_pinn", configs[case_key])
        arrays = _report_arrays(run_dir)
        alpha_grid = np.asarray(arrays["alpha_grid"], dtype=float)
        tc_grid = np.asarray(arrays["tc_grid"], dtype=float)
        alpha_eval = _select_alpha_grid(alpha_grid, max_alpha_points)
        case_context[case_key] = {"tc_grid": tc_grid, "alpha_eval": alpha_eval}
        # ODE rows are reused only for the same system, scenario and protocol.
        value_id[case_key] = identity_digest(
            setup=setup_identity(system, cfg), version=EVAL_VERSION, betas=betas, ht=ht_ref,
            ode=(ode_rtol, ode_atol), root=(root_xtol, root_rtol), eps=smooth_abs_eps, tc_grid=tc_grid)
        ode_current = with_identity(ode_existing, "case", case_key)
        del model0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        start = time.perf_counter()
        for count, alpha in enumerate(alpha_eval, 1):
            if not force_ode and _complete_beta_block(ode_current, betas, case_key, alpha):
                print(f"[ODE RESUME] {case_key} alpha={alpha:.3f}")
                continue
            ode_rows = [
                row for row in ode_rows
                if not (row.get("case") == case_key
                        and np.isclose(float(row.get("alpha", np.nan)), alpha))
            ]
            ai = int(np.argmin(np.abs(alpha_grid - alpha)))
            hard_hint = np.where(np.asarray(arrays["stable_ode"][ai], bool), -1.0, 1.0)
            smooth_hint = np.asarray(arrays["margin_ode"][ai], dtype=float)
            evaluator = MultiBetaODEMargin(
                system, cfg, alpha, ht_ref, tc_max=float(tc_grid[-1]),
                rtol=ode_rtol, atol=ode_atol, **margin_options,
            )
            hard_cct, hard_status = refine_first_crossing(
                evaluator.hard, tc_grid, hard_hint, **root_options)
            for bi, beta in enumerate(betas):
                smooth_cct, smooth_status = refine_first_crossing(
                    lambda tc, bi=bi: evaluator.smooth(bi, tc), tc_grid, smooth_hint,
                    **root_options)
                ode_rows.append({
                    "eval_version": EVAL_VERSION,
                    "case": case_key, "system": cases[case_key]["label"],
                    "alpha": float(alpha), "beta": float(beta),
                    "ht_ref_s": ht_ref, "root_xtol_s": root_xtol,
                    "ode_hard_cct_s": hard_cct,
                    "ode_smooth_cct_s": smooth_cct,
                    "hard_status": hard_status, "smooth_status": smooth_status,
                    "margin_approx_abs_ms": (
                        1000.0 * abs(smooth_cct - hard_cct)
                        if np.isfinite(smooth_cct) and np.isfinite(hard_cct) else np.nan
                    ),
                    "n_post_solves": evaluator.n_post_solves,
                    "identity": value_id[case_key],
                })
            pd.DataFrame(ode_rows).to_csv(ode_path, index=False)
            print(f"[ODE] {case_key} {count}/{len(alpha_eval)} alpha={alpha:.3f} "
                  f"solves={evaluator.n_post_solves} "
                  f"elapsed={time.perf_counter() - start:.1f}s")

    ode_df = pd.DataFrame(ode_rows)
    # Keep only the selected cases and severities, computed for the current identity.
    keep = np.zeros(len(ode_df), dtype=bool)
    for case_key, ctx in case_context.items():
        keep |= (ode_df["case"].eq(case_key).to_numpy()
                 & ode_df["identity"].astype(str).eq(value_id[case_key]).to_numpy()
                 & np.isin(np.round(ode_df["alpha"].to_numpy(float), KEY_DECIMALS),
                           np.round(ctx["alpha_eval"], KEY_DECIMALS)))
    ode_df = ode_df[keep].copy()
    ode_df["_alpha_key"] = ode_df["alpha"].map(_float_key)
    ode_df["_beta_key"] = ode_df["beta"].map(_float_key)
    ode_df = (
        ode_df.drop_duplicates(["case", "_alpha_key", "_beta_key"], keep="last")
        .drop(columns=["_alpha_key", "_beta_key"])
        .sort_values(["case", "alpha", "beta"])
    )
    ode_df.to_csv(ode_path, index=False)

    # Root-refined learned boundaries, one row per seed, severity and beta.
    model_path = output_dir / "beta_sensitivity_model_per_alpha.csv"
    model_existing = _load_resume(
        model_path, {"eval_version", "case", "run_name", "alpha", "beta", "ht_ref_s"},
        betas, ht_ref, force_model)
    model_rows = model_existing.to_dict("records")
    ode_lookup = ode_df.assign(
        _alpha_key=ode_df["alpha"].map(_float_key),
        _beta_key=ode_df["beta"].map(_float_key),
    ).set_index(["case", "_alpha_key", "_beta_key"])

    for case_key in cases:
        alpha_eval = case_context[case_key]["alpha_eval"]
        for run_dir in resolved_runs[case_key]:
            seed = int(run_dir.name[4:])
            run_name = run_dir.name
            run_key = f"{case_key}/{run_name}"
            # Model rows are reused only for the same checkpoint and ODE reference.
            value_id[run_key] = identity_digest(model=checkpoint_identity(run_dir, "es_pinn"),
                                                reference=value_id[case_key])
            model_existing = model_existing.assign(
                run_key=model_existing["case"].astype(str) + "/" + model_existing["run_name"].astype(str)
            ) if not model_existing.empty else model_existing
            already = with_identity(model_existing, "run_key", run_key)
            if not force_model and all(
                _complete_beta_block(already, betas, case_key, alpha, run_name)
                for alpha in alpha_eval
            ):
                print(f"[MODEL RESUME] {case_key} seed={seed}")
                continue
            model, _, cfg, checkpoint = load_run_model(run_dir, "es_pinn", configs[case_key])
            arrays = _report_arrays(run_dir)
            alpha_model = np.asarray(arrays.get("alpha_model", arrays["alpha_grid"]), dtype=float)
            tc_model = np.asarray(arrays.get("tc_model", arrays["tc_grid"]), dtype=float)
            start = time.perf_counter()
            for count, alpha in enumerate(alpha_eval, 1):
                current_rows = pd.DataFrame(model_rows)
                if not current_rows.empty and "identity" in current_rows:
                    current_rows = current_rows[current_rows["identity"].astype(str).eq(value_id[run_key])]
                if not force_model and _complete_beta_block(
                    current_rows, betas, case_key, alpha, run_name
                ):
                    print(f"[MODEL RESUME] {case_key} seed={seed} "
                          f"{count}/{len(alpha_eval)} alpha={alpha:.3f}")
                    continue
                model_rows = [
                    row for row in model_rows
                    if not (row.get("case") == case_key
                            and row.get("run_name") == run_name
                            and np.isclose(float(row.get("alpha", np.nan)), alpha))
                ]
                ai = int(np.argmin(np.abs(alpha_model - alpha)))
                hint = np.asarray(arrays["margin_pinn"][ai], dtype=float)
                evaluator = MultiBetaModelMargin(model, cfg, alpha, ht_ref, **margin_options)
                for bi, beta in enumerate(betas):
                    model_cct, status = refine_first_crossing(
                        lambda tc, bi=bi: evaluator.smooth(bi, tc), tc_model, hint,
                        **root_options)
                    ref = ode_lookup.loc[(case_key, _float_key(alpha), _float_key(beta))]
                    ode_hard = float(ref["ode_hard_cct_s"])
                    ode_smooth = float(ref["ode_smooth_cct_s"])
                    model_rows.append({
                        "eval_version": EVAL_VERSION,
                        "case": case_key, "system": cases[case_key]["label"],
                        "run_name": run_name, "seed": seed,
                        "checkpoint": checkpoint.name,
                        "alpha": float(alpha), "beta": float(beta),
                        "ht_ref_s": ht_ref, "root_xtol_s": root_xtol,
                        "model_smooth_cct_s": model_cct,
                        "ode_smooth_cct_s": ode_smooth,
                        "ode_hard_cct_s": ode_hard, "status": status,
                        "surrogate_abs_ms": (
                            1000.0 * abs(model_cct - ode_smooth)
                            if np.isfinite(model_cct) and np.isfinite(ode_smooth) else np.nan
                        ),
                        "physical_abs_ms": (
                            1000.0 * abs(model_cct - ode_hard)
                            if np.isfinite(model_cct) and np.isfinite(ode_hard) else np.nan
                        ),
                        "n_model_predictions": evaluator.n_predictions,
                        "identity": value_id[run_key],
                    })
                pd.DataFrame(model_rows).to_csv(model_path, index=False)
                print(f"[MODEL] {case_key} seed={seed} {count}/{len(alpha_eval)} "
                      f"alpha={alpha:.3f} predictions={evaluator.n_predictions} "
                      f"elapsed={time.perf_counter() - start:.1f}s")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    model_df = pd.DataFrame(model_rows)
    keep = np.zeros(len(model_df), dtype=bool)
    for case_key, paths in resolved_runs.items():
        alphas = np.round(case_context[case_key]["alpha_eval"], KEY_DECIMALS)
        for run_dir in paths:
            run_key = f"{case_key}/{run_dir.name}"
            keep |= (model_df["case"].eq(case_key).to_numpy()
                     & model_df["run_name"].eq(run_dir.name).to_numpy()
                     & model_df["identity"].astype(str).eq(value_id[run_key]).to_numpy()
                     & np.isin(np.round(model_df["alpha"].to_numpy(float), KEY_DECIMALS), alphas))
    model_df = model_df[keep].sort_values(["case", "seed", "alpha", "beta"])
    model_df.to_csv(model_path, index=False)

    # CCT MAE only. Rows without a finite, uncensored physical boundary are excluded.
    ode_summary = (
        ode_df.groupby(["case", "system", "beta"], as_index=False)
        .agg(margin_approx_mae_ms=("margin_approx_abs_ms", "mean"),
             n_finite_ode=("margin_approx_abs_ms", "count"))
    )
    by_seed = (
        model_df.groupby(["case", "system", "run_name", "seed", "beta"], as_index=False)
        .agg(surrogate_mae_ms=("surrogate_abs_ms", "mean"),
             physical_mae_ms=("physical_abs_ms", "mean"),
             n_finite_model=("physical_abs_ms", "count"))
    )
    model_summary = (
        by_seed.groupby(["case", "system", "beta"], as_index=False)
        .agg(surrogate_mae_ms=("surrogate_mae_ms", "mean"),
             surrogate_std_ms=("surrogate_mae_ms", "std"),
             physical_mae_ms=("physical_mae_ms", "mean"),
             physical_std_ms=("physical_mae_ms", "std"),
             n_seeds=("seed", "count"),
             min_finite_model=("n_finite_model", "min"))
    )
    summary = ode_summary.merge(
        model_summary, on=["case", "system", "beta"], how="outer"
    ).sort_values(["case", "beta"])
    summary.to_csv(output_dir / "beta_sensitivity_cct_mae_summary.csv", index=False)
    by_seed.to_csv(output_dir / "beta_sensitivity_cct_mae_by_seed.csv", index=False)
    return dict(runs=runs, ode=ode_df, model=model_df, summary=summary, by_seed=by_seed)


# The paper style of es_pinns.experiments.figures with smaller tick and legend fonts.
PAPER_RC = {**FIGURE_RC, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.4}


def plot_beta_sensitivity(summary, *, paper_beta: float = 50.0, cases: dict | None = None,
                          width: float = 7.0):
    """Supplement figure: CCT MAE against beta, one panel per system."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator, ScalarFormatter

    cases = FIG3_CASES if cases is None else cases
    plt.rcParams.update(PAPER_RC)
    fig, axes = plt.subplots(1, len(cases), figsize=(width, 2.35))
    styles = {
        "margin": dict(color="#4d4d4d", marker="o", linestyle="--", linewidth=1.25,
                       markersize=3.2, markeredgewidth=0.45),
        "surrogate": dict(color="#1f77b4", marker="s", linestyle="-.", linewidth=1.30,
                          markersize=3.1, markeredgewidth=0.45),
        "hard": dict(color="#ff7f0e", marker="^", linestyle="-", linewidth=1.45,
                     markersize=3.4, markeredgewidth=0.45),
    }
    for ax, case_key in zip(axes, cases):
        sub = summary[summary["case"].eq(case_key)].sort_values("beta")
        beta = sub["beta"].to_numpy(dtype=float)
        ax.plot(beta, sub["margin_approx_mae_ms"],
                label=r"$t_c^\star$ vs. $\mathrm{CCT}$", **styles["margin"])
        ax.plot(beta, sub["surrogate_mae_ms"],
                label=r"$\widehat{\mathrm{CCT}}_\theta$ vs. $t_c^\star$", **styles["surrogate"])
        ax.plot(beta, sub["physical_mae_ms"],
                label=r"$\widehat{\mathrm{CCT}}_\theta$ vs. $\mathrm{CCT}$", **styles["hard"])
        if int(sub["n_seeds"].max()) > 1:
            for mean_col, std_col, color in [
                ("surrogate_mae_ms", "surrogate_std_ms", styles["surrogate"]["color"]),
                ("physical_mae_ms", "physical_std_ms", styles["hard"]["color"]),
            ]:
                mean = sub[mean_col].to_numpy(dtype=float)
                std = sub[std_col].fillna(0.0).to_numpy(dtype=float)
                ax.fill_between(beta, np.maximum(0.0, mean - std), mean + std,
                                color=color, alpha=0.14, linewidth=0.0)
        ax.axvline(paper_beta, color="0.25", linestyle=":", linewidth=0.85, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([10, 20, 50, 100, 200])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", direction="out", length=2.7, width=0.65, pad=2.0)
        ax.set_title(cases[case_key]["label"], pad=3.0)
        ax.set_xlabel(r"$\beta$")
        if ax is axes[0]:
            ax.set_ylabel(r"CCT MAE [ms]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=3, frameon=False, handlelength=2.0, handletextpad=0.45,
               columnspacing=0.95)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.74, wspace=0.31)
    return fig
