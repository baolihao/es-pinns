"""Collector of the low-data multi-fault tables (Table 3 and supplement).

Loads the checkpoints written by ``paper/training/train_low_data.ipynb``
(separate ES-PINNs and the shared MoE) and scores three protocols on each
fault family's nested dense grid, defined in
:mod:`es_pinns.experiments.benchmark`: held-out interpolation
(``main_offgrid``), the original training nodes (``matched``) and mild
severity extrapolation (``mild_extrap``). The two families use different
clearing-time grids, so each grid is densified by inserting midpoints.
Per-run results are cached in the run directories and the ODE references in
``<output_dir>/reference_cache``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from es_pinns.experiments.benchmark import (
    evaluate_cases,
    grid_pairs,
    membership,
    nested_dense_grid,
    ode_reference_states,
    protocol_mask,
    stability_map_miou,
    trajectory_metrics,
)
from es_pinns.experiments.low_data import (
    build_context,
    format_fraction,
    load_or_compute_boundary_reference,
    load_or_generate_full_data,
    nested_scenario_subset,
    safe_batch_size,
)
from es_pinns.models.espinn import ESPINN
from es_pinns.runs import cache_is_current, file_digest, identity_digest, mark_cache, setup_identity
from es_pinns.models.espinn_moe import ESPINNMoE
from es_pinns.stability import cct_from_margin_map

SPECS = ["dense_nested", "mild_extrap"]
METHOD_ORDER = ["separate", "moe"]
TABLE_FORMATS = {
    "rotor_angle_rmse_rad": dict(digits=2, scientific=False),
    "rotor_speed_rmse_pu": dict(digits=2, scientific=True),
    "worst_fault_cct_mae_ms": dict(digits=2, scientific=False),
    "training_gpu_hours": dict(digits=2, scientific=False),
}
REQUIRED_METRICS = [
    "rotor_angle_rmse_rad", "rotor_speed_rmse_pu",
    "worst_fault_cct_mae_ms", "minimum_fault_miou",
    "training_gpu_hours", "total_parameters",
    "checkpoint_storage_mb", "checkpoint_count",
]
CAPTIONS = {
    "main_offgrid": (
        r"Low-data multi-fault interpolation on the nested dense-grid pairs "
        r"absent from the original training grids. Values are mean $\pm$ "
        r"standard deviation over five seeds. Trajectory metrics and GPU-hours "
        r"include both fault families, whereas CCT MAE is evaluated on the "
        r"boundary-bearing fault. Separate uses 240,592 parameters and two "
        r"checkpoints; MoE uses 118,376 parameters and one checkpoint."
    ),
    "matched": (
        r"Matched-grid low-data diagnostics on the original parameter-grid "
        r"nodes. Values are mean $\pm$ standard deviation over five seeds."
    ),
    "mild_extrap": (
        r"Low-data mild severity extrapolation for $\alpha\in[1.02,1.20]$, "
        r"with clearing time kept within each fault's training interval. "
        r"Values are mean $\pm$ standard deviation over five seeds."
    ),
}
STEMS = {
    "main_offgrid": "moe_low_data_multiseed_table",
    "matched": "moe_low_data_matched_appendix_table",
    "mild_extrap": "moe_low_data_extrapolation_appendix_table",
}


def _require_complete_rows(frame, name, key_columns, expected_keys):
    duplicate_mask = frame.duplicated(key_columns, keep=False)
    if duplicate_mask.any():
        rows = frame.loc[duplicate_mask, key_columns].sort_values(key_columns)
        raise RuntimeError(f"{name} contains duplicate result keys:\n{rows}")
    actual = {tuple(row) for row in frame[key_columns].itertuples(index=False, name=None)}
    missing, unexpected = sorted(expected_keys - actual), sorted(actual - expected_keys)
    if missing or unexpected:
        raise RuntimeError(f"{name} is not the complete result grid. "
                           f"Missing={missing[:20]}; unexpected={unexpected[:20]}")


def _checkpoint(run_dir, best_name, final_name):
    best, final = run_dir / best_name, run_dir / final_name
    target = best if best.exists() else final
    if not target.exists():
        raise FileNotFoundError(f"Missing checkpoint in {run_dir}")
    return target


def mean_std_math(mean, std, digits=2, scientific=False, bold=False):
    """``$mean \\pm std$`` (optionally in scientific form and bold), ``--`` when undefined."""
    mean, std = float(mean), float(std)
    if not (np.isfinite(mean) and np.isfinite(std)):
        return "--"
    if scientific:
        exponent = int(np.floor(np.log10(abs(mean)))) if mean != 0.0 else 0
        scale = 10.0 ** exponent
        body = (f"({mean / scale:.{digits}f} \\pm {std / scale:.{digits}f}) "
                f"\\times 10^{{{exponent}}}")
    else:
        body = f"{mean:.{digits}f} \\pm {std:.{digits}f}"
    if bold:
        body = f"\\boldsymbol{{{body}}}"
    return f"${body}$"


class LowDataEvaluation:
    """Evaluation of the low-data runs and the tables built from it."""

    def __init__(self, config, runs_root, output_dir, *, seeds=range(5), force=False,
                 model_case_batch=128, extrap_alpha_grid=None):
        self.config = config
        self.context = build_context(config, runs_root)
        self.root = self.context.run_root
        self.output_dir = output_dir
        self.reference_cache_dir = output_dir / "reference_cache"
        self.reference_cache_dir.mkdir(parents=True, exist_ok=True)
        self.seeds = {int(seed) for seed in seeds}
        self.fractions = self.context.fractions
        self.force = force
        self.model_case_batch = model_case_batch
        self.extrap_alpha_grid = (np.linspace(1.02, 1.20, 10) if extrap_alpha_grid is None
                                  else np.asarray(extrap_alpha_grid, float))
        self.system, self.cfg_by_ft = self.context.system, self.context.cfg_by_ft

        self.boundary_fts = []
        for ft in self.cfg_by_ft:
            _, _, cct_ode, _ = load_or_compute_boundary_reference(self.context, ft)
            if int(np.isfinite(cct_ode).sum()) >= 4:
                self.boundary_fts.append(ft)
        if not self.boundary_fts:
            raise RuntimeError("No configured fault has a finite CCT boundary.")
        self._read_runner_outputs()

    # -- training summaries ----------------------------------------------------

    def _read_runner_outputs(self):
        paths = {
            "separate_train": self.root / "separate" / "training_summary.csv",
            "separate_boundary": self.root / "separate" / "boundary_metrics.csv",
            "moe_train": self.root / "moe" / "training_summary.csv",
            "moe_boundary": self.root / "moe" / "boundary_metrics.csv",
        }
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing runner outputs:\n" + "\n".join(missing))
        frames = {key: pd.read_csv(path) for key, path in paths.items()}
        for frame in frames.values():
            frame["seed"] = pd.to_numeric(frame["seed"], errors="raise").astype(int)
            frame["fraction"] = pd.to_numeric(frame["fraction"], errors="raise").astype(float)

        fractions = {float(value) for value in self.fractions}
        fault_types = {int(ft) for ft in self.cfg_by_ft}
        keys = {(f, s) for f in fractions for s in self.seeds}
        fault_keys = {(f, s, ft) for f, s in keys for ft in fault_types}
        boundary_keys = {(f, s, int(ft)) for f, s in keys for ft in self.boundary_fts}
        _require_complete_rows(frames["separate_train"], "Separate training summary",
                               ["fraction", "seed", "fault_type"], fault_keys)
        _require_complete_rows(frames["separate_boundary"], "Separate boundary summary",
                               ["fraction", "seed", "fault_type"], boundary_keys)
        _require_complete_rows(frames["moe_train"], "MoE training summary", ["fraction", "seed"], keys)
        _require_complete_rows(frames["moe_boundary"], "MoE boundary summary",
                               ["fraction", "seed", "fault_type"], boundary_keys)
        self.summaries = frames

    def cost(self) -> pd.DataFrame:
        """Training cost per fraction and seed; Separate sums its two models."""
        separate = (
            self.summaries["separate_train"].groupby(["fraction", "seed"], as_index=False)
            .agg(total_ode_scenarios=("n_scenarios", "sum"),
                 full_ode_scenarios=("n_scenarios_full", "sum"),
                 training_gpu_hours=("train_gpu_hours", "sum"),
                 total_parameters=("params", "sum"),
                 checkpoint_storage_mb=("checkpoint_size_mb", "sum"),
                 checkpoint_count=("checkpoint_count", "sum"))
        )
        separate["method_key"] = "separate"
        separate["method"] = "Separate"
        moe = self.summaries["moe_train"].copy().rename(columns={
            "n_scenarios": "total_ode_scenarios",
            "n_scenarios_full": "full_ode_scenarios",
            "train_gpu_hours": "training_gpu_hours",
            "params": "total_parameters",
            "checkpoint_size_mb": "checkpoint_storage_mb",
        })
        moe["method_key"] = "moe"
        moe["method"] = "MoE"
        moe = moe[["fraction", "seed", "total_ode_scenarios", "full_ode_scenarios",
                   "training_gpu_hours", "total_parameters", "checkpoint_storage_mb",
                   "checkpoint_count", "method_key", "method"]]
        return pd.concat([separate, moe], ignore_index=True)

    # -- checkpoint evaluation -------------------------------------------------

    def _separate_model(self, ft, X_train, Y_train, params_by_ft):
        spec, n_out = self.config["separate"], 2 * self.system.n_gen
        layers_d12 = [X_train.shape[1]] + [spec["d12"][0]] * spec["d12"][1] + [n_out]
        layers_d3 = [X_train.shape[1]] + [spec["d3"][0]] * spec["d3"][1] + [n_out]
        return ESPINN(
            X_train=X_train, Y_train=Y_train, layers=layers_d12, layers_d2=layers_d12,
            layers_d3=layers_d3, params=params_by_ft[int(ft)],
            delta0_const=self.system.delta0, omega0_const=self.system.omega0,
            batch_size=safe_batch_size(len(X_train), 16384),
            n_colloc_d1=2048, n_colloc_d2=8192, n_colloc_d3=16384,
            siren_w0=spec["siren_w0"], boundary_loss_weight=0.0,
        )

    def _moe_model(self, X_by_ft, Y_by_ft, params_by_ft, delta0_by_ft, omega0_by_ft):
        min_rows = min(len(values) for values in X_by_ft.values())
        spec = self.config["moe"]
        return ESPINNMoE(
            X_train_dict=X_by_ft, Y_train_dict=Y_by_ft, fault_types=sorted(self.cfg_by_ft),
            layers_trunk=[spec["trunk"][0]] * spec["trunk"][1],
            layers_expert=[spec["trunk"][0]] + [spec["experts"][0]] * spec["experts"][1]
            + [2 * self.system.n_gen],
            params_dict=params_by_ft, delta0_dict=delta0_by_ft, omega0_dict=omega0_by_ft,
            domain_emb_dim=spec["domain_embedding"], shared_d3=False, siren_w0=spec["siren_w0"],
            batch_size=safe_batch_size(min_rows, 16384),
            n_colloc_d1=2048, n_colloc_d2=8192, n_colloc_d3=16384,
            lbfgs_ic_refresh=1, lbfgs_batch=safe_batch_size(min_rows, 32768),
            lbfgs_max_iter=500, batch_sample_with_replacement=False,
            diagnostic_max_points=65536, use_data_residual=True,
            taylor_gate_scale=0.10, taylor_gate_power=2,
            default_loss_weights=(1.0, 1.0, 1.0, 1.0),
        )

    def _reference_identity(self, ft, alpha_grid, tc_grid):
        return identity_digest(setup=setup_identity(self.system, self.cfg_by_ft[int(ft)]),
                               alpha=alpha_grid, t_clear=tc_grid)

    def _ode_states(self, ft, spec_name, alpha_grid, tc_grid):
        pairs = grid_pairs(alpha_grid, tc_grid)
        path = self.reference_cache_dir / f"ft{ft}_{spec_name}_a{len(alpha_grid)}_tc{len(tc_grid)}.npz"
        identity = self._reference_identity(ft, alpha_grid, tc_grid)
        if cache_is_current(path, identity):
            with np.load(path) as saved:
                if (saved["pairs"].shape == pairs.shape and np.allclose(saved["pairs"], pairs)
                        and {"delta", "omega", "margin"}.issubset(saved.files)):
                    print(f"[CACHE] ODE ft{ft}/{spec_name} <- {path}")
                    return pairs, saved["t"], saved["delta"], saved["omega"], saved["margin"]
        t_ref, delta, omega, margin = ode_reference_states(
            self.system, self.cfg_by_ft[int(ft)], pairs, label=f"ft{ft}/{spec_name}")
        np.savez_compressed(path, pairs=pairs, t=t_ref, delta=delta, omega=omega, margin=margin)
        mark_cache(path, identity)
        return pairs, t_ref, delta, omega, margin

    @staticmethod
    def _case_paths(run_dir, ft, spec_name):
        report = run_dir / "report"
        return (report / f"paper_eval_ft{ft}_{spec_name}_cases.csv",
                report / f"paper_eval_ft{ft}_{spec_name}_summary.csv")

    def _summarize(self, model_kind, method, fraction, seed, ft, spec_name, frame, train_alpha, train_tc):
        alpha_grid = np.sort(frame["alpha"].unique())
        tc_grid = np.sort(frame["t_clear"].unique())
        rows = []
        for name in (["mild_extrap"] if spec_name == "mild_extrap" else ["main_offgrid", "matched"]):
            pair_mask = protocol_mask(frame, name)
            if name == "main_offgrid":
                alpha_mask = ~membership(alpha_grid, train_alpha)
            elif name == "matched":
                alpha_mask = membership(alpha_grid, train_alpha)
            else:
                alpha_mask = np.ones(len(alpha_grid), dtype=bool)
            trajectory = trajectory_metrics(frame.loc[pair_mask])
            model_margin, ode_margin = (
                frame.pivot(index="alpha", columns="t_clear", values=column)
                .reindex(index=alpha_grid, columns=tc_grid).to_numpy()
                for column in ("model_margin", "ode_margin")
            )
            if name == "matched":
                tc_mask = membership(tc_grid, train_tc)
                model_cct_margin = model_margin[alpha_mask][:, tc_mask]
                ode_cct_margin = ode_margin[alpha_mask][:, tc_mask]
                cct_tc = tc_grid[tc_mask]
            else:
                model_cct_margin, ode_cct_margin = model_margin[alpha_mask], ode_margin[alpha_mask]
                cct_tc = tc_grid
            cct_alpha = alpha_grid[alpha_mask]
            cct_model = cct_from_margin_map(cct_alpha, cct_tc, model_cct_margin)
            cct_ode = cct_from_margin_map(cct_alpha, cct_tc, ode_cct_margin)
            finite = np.isfinite(cct_model) & np.isfinite(cct_ode)
            both_inf = np.isposinf(cct_model) & np.isposinf(cct_ode)
            cct_error = np.abs(cct_model[finite] - cct_ode[finite]) * 1000.0
            rows.append({
                "protocol": name,
                "evaluation_spec": spec_name,
                "model_kind": model_kind,
                "method_key": model_kind,
                "method": method,
                "fraction": float(fraction),
                "seed": int(seed),
                "fault_type": int(ft),
                "fault_label": self.context.labels[int(ft)],
                "is_boundary_fault": int(ft) in self.boundary_fts,
                "n_trajectory_pairs": int(pair_mask.sum()),
                "n_cct_rows": int(alpha_mask.sum()),
                "rotor_angle_rmse_rad": trajectory["delta_rmse_rad"],
                "rotor_speed_rmse_pu": trajectory["omega_rmse_pu"],
                "max_angle_separation_mae_deg": trajectory["max_sep_mae_deg"],
                "cct_mae_ms": float(np.mean(cct_error)) if len(cct_error) else np.nan,
                "cct_p95_error_ms": float(np.quantile(cct_error, 0.95)) if len(cct_error) else np.nan,
                "cct_valid_coverage": float(np.mean(finite | both_inf)),
                "map_mean_iou": stability_map_miou(frame["model_margin"].to_numpy()[pair_mask],
                                                   frame["ode_margin"].to_numpy()[pair_mask]),
            })
        return pd.DataFrame(rows)

    def _evaluate_fault(self, model, model_kind, method, fraction, seed, ft, run_dir, spec_name,
                        alpha_grid, tc_grid, train_alpha, train_tc, checkpoint_id):
        cases_path, summary_path = self._case_paths(run_dir, ft, spec_name)
        # The case table is reused only for the same checkpoint and ODE reference.
        identity = identity_digest(model=checkpoint_id,
                                   reference=self._reference_identity(ft, alpha_grid, tc_grid))
        if cache_is_current(cases_path, identity) and not self.force:
            frame = pd.read_csv(cases_path)
            self._summarize(model_kind, method, fraction, seed, ft, spec_name, frame,
                            train_alpha, train_tc).to_csv(summary_path, index=False)
            mark_cache(summary_path, identity)
            print(f"[CACHE] {method}/ft{ft}/{spec_name} <- {cases_path}")
            return
        pairs, t_eval, ode_delta, ode_omega, ode_margin = self._ode_states(ft, spec_name, alpha_grid, tc_grid)
        if model_kind == "moe":
            def predict(X):
                return model.predict(X, fault_type=int(ft))
        else:
            predict = model.predict
        frame = evaluate_cases(predict, pairs, t_eval, ode_delta, ode_omega, ode_margin,
                               train_alpha, train_tc, batch=self.model_case_batch,
                               label=f"{method}/ft{ft}/{spec_name}")
        cases_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cases_path, index=False)
        mark_cache(cases_path, identity)
        self._summarize(model_kind, method, fraction, seed, ft, spec_name, frame,
                        train_alpha, train_tc).to_csv(summary_path, index=False)
        mark_cache(summary_path, identity)

    def _evaluate_specs(self, model, model_kind, method, fraction, seed, ft, run_dir, checkpoint_id):
        train_alpha, train_tc, dense_alpha, dense_tc = nested_dense_grid(self.cfg_by_ft[int(ft)])
        for spec_name, alpha_grid in (("dense_nested", dense_alpha), ("mild_extrap", self.extrap_alpha_grid)):
            self._evaluate_fault(model, model_kind, method, fraction, seed, ft, run_dir, spec_name,
                                 alpha_grid, dense_tc, train_alpha, train_tc, checkpoint_id)

    def evaluate(self):
        """Score every checkpoint on every protocol; never trains or overwrites checkpoints."""
        X_full, Y_full, params_by_ft, delta0_by_ft, omega0_by_ft = load_or_generate_full_data(self.context)
        for seed in sorted(self.seeds):
            for fraction in self.fractions:
                subsets = {ft: nested_scenario_subset(self.context, ft, X_full[ft], Y_full[ft],
                                                      fraction, seed=seed)[:2]
                           for ft in self.cfg_by_ft}
                for ft in self.cfg_by_ft:
                    model = self._separate_model(ft, *subsets[ft], params_by_ft)
                    run_dir = self.root / "separate" / format_fraction(fraction) / f"seed{seed}" / f"ft{ft}"
                    checkpoint = _checkpoint(run_dir, "pinn_model_best.pt", "pinn_model.pt")
                    model.load(str(checkpoint), restore_data=False)
                    model.eval()
                    self._evaluate_specs(model, "separate", "Separate", fraction, seed, ft, run_dir,
                                         file_digest(checkpoint))
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                model = self._moe_model({ft: s[0] for ft, s in subsets.items()},
                                        {ft: s[1] for ft, s in subsets.items()},
                                        params_by_ft, delta0_by_ft, omega0_by_ft)
                run_dir = self.root / "moe" / format_fraction(fraction) / f"seed{seed}"
                checkpoint = _checkpoint(run_dir, "pinn_moe_model_best.pt", "pinn_moe_model.pt")
                model.load(str(checkpoint), restore_data=False)
                model.eval()
                for ft in self.cfg_by_ft:
                    self._evaluate_specs(model, "moe", "MoE", fraction, seed, ft, run_dir,
                                         file_digest(checkpoint))
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # -- aggregation -----------------------------------------------------------

    def protocol_accuracy(self, cost, *, cct_target_ms=5.0, miou_target=0.99) -> dict:
        """Per-seed metrics pooled over both fault families, joined with the training cost."""
        frames = []
        for seed in sorted(self.seeds):
            for fraction in self.fractions:
                for ft in self.cfg_by_ft:
                    separate_dir = self.root / "separate" / format_fraction(fraction) / f"seed{seed}" / f"ft{ft}"
                    moe_dir = self.root / "moe" / format_fraction(fraction) / f"seed{seed}"
                    for run_dir in (separate_dir, moe_dir):
                        for spec_name in SPECS:
                            _, path = self._case_paths(run_dir, ft, spec_name)
                            if not path.exists():
                                raise FileNotFoundError(f"Missing {path}. Run evaluate() first.")
                            frames.append(pd.read_csv(path))
        fault_summary = pd.concat(frames, ignore_index=True)
        fault_summary.to_csv(self.output_dir / "low_data_fault_protocol_summary.csv", index=False)

        rows = []
        for keys, group in fault_summary.groupby(["protocol", "fraction", "seed", "model_kind", "method"],
                                                 sort=True):
            name, fraction, seed, model_kind, method = keys
            boundary = group[group["is_boundary_fault"].astype(bool)]
            if len(boundary) != len(self.boundary_fts):
                raise RuntimeError(f"Missing boundary fault for {keys}: found {len(boundary)}")
            weights = group["n_trajectory_pairs"].to_numpy(float)
            # Every trajectory has the same number of samples and generators, so
            # pair-count weighting reproduces the pooled state RMSE.
            rows.append({
                "protocol": name,
                "fraction": float(fraction),
                "seed": int(seed),
                "model_kind": model_kind,
                "method_key": model_kind,
                "method": method,
                "n_faults": int(group["fault_type"].nunique()),
                "n_trajectory_pairs": int(group["n_trajectory_pairs"].sum()),
                "rotor_angle_rmse_rad": float(np.sqrt(np.average(
                    group["rotor_angle_rmse_rad"].to_numpy(float) ** 2, weights=weights))),
                "rotor_speed_rmse_pu": float(np.sqrt(np.average(
                    group["rotor_speed_rmse_pu"].to_numpy(float) ** 2, weights=weights))),
                "max_angle_separation_mae_deg": float(np.average(
                    group["max_angle_separation_mae_deg"], weights=weights)),
                "worst_fault_cct_mae_ms": float(boundary["cct_mae_ms"].max()),
                "minimum_fault_miou": float(boundary["map_mean_iou"].min()),
                "minimum_cct_coverage": float(boundary["cct_valid_coverage"].min()),
                "n_cct_rows": int(boundary["n_cct_rows"].sum()),
            })
        accuracy = pd.DataFrame(rows)
        accuracy.to_csv(self.output_dir / "low_data_protocol_accuracy.csv", index=False)

        budget = cost.merge(accuracy, on=["fraction", "seed", "method_key", "method"], how="inner")
        budget["target_met"] = (budget["worst_fault_cct_mae_ms"].le(cct_target_ms)
                                & budget["minimum_fault_miou"].ge(miou_target))
        budget.to_csv(self.output_dir / "low_data_budget_by_protocol.csv", index=False)
        return dict(fault_summary=fault_summary, accuracy=accuracy, budget=budget)

    def multiseed_summary(self, budget) -> pd.DataFrame:
        """Mean and std over seeds per protocol, fraction and method."""
        incomplete = budget[REQUIRED_METRICS].isna().any(axis=1)
        if incomplete.any():
            bad = budget.loc[incomplete, ["protocol", "fraction", "seed", "method_key", *REQUIRED_METRICS]]
            raise RuntimeError(f"Incomplete metrics before aggregation:\n{bad}")
        metrics = REQUIRED_METRICS + ["max_angle_separation_mae_deg", "total_ode_scenarios",
                                      "minimum_cct_coverage"]
        rows = []
        for keys, group in budget.groupby(["protocol", "fraction", "method_key", "method"], sort=True):
            name, fraction, method_key, method = keys
            found = set(group["seed"].astype(int))
            if found != self.seeds:
                raise RuntimeError(f"Incomplete seeds for {keys}: found={sorted(found)}")
            row = {
                "protocol": name,
                "fraction": float(fraction),
                "method_key": method_key,
                "method": method,
                "n_seeds": int(group["seed"].nunique()),
                "n_trajectory_pairs": int(group["n_trajectory_pairs"].iloc[0]),
                "n_cct_rows": int(group["n_cct_rows"].iloc[0]),
            }
            for column in metrics:
                values = pd.to_numeric(group[column], errors="coerce")
                row[f"{column}_mean"] = float(values.mean())
                row[f"{column}_std"] = float(values.std(ddof=1))
            row["target_met_rate"] = float(group["target_met"].mean())
            rows.append(row)
        summary = pd.DataFrame(rows).sort_values(["protocol", "fraction", "method_key"]).reset_index(drop=True)
        summary.to_csv(self.output_dir / "low_data_multiseed_summary.csv", index=False)
        return summary

    def write_table(self, summary, protocol) -> str:
        """LaTeX table of one protocol; the better method per fraction and metric is bold."""
        def row_of(fraction, method_key):
            match = summary[summary["protocol"].eq(protocol)
                            & np.isclose(summary["fraction"], float(fraction))
                            & summary["method_key"].eq(method_key)]
            if len(match) != 1:
                raise RuntimeError(f"Expected one row for {protocol}/{fraction}/{method_key}; "
                                   f"found {len(match)}.")
            return match.iloc[0]

        table_rows = []
        for fraction in sorted({float(value) for value in self.fractions}):
            rows = {key: row_of(fraction, key) for key in METHOD_ORDER}
            best = {metric: min(METHOD_ORDER, key=lambda key: float(rows[key][f"{metric}_mean"]))
                    for metric in TABLE_FORMATS}
            for method_key in METHOD_ORDER:
                row = rows[method_key]
                table_rows.append({
                    "fraction": float(fraction),
                    "method_key": method_key,
                    "method": row["method"],
                    **{metric: mean_std_math(row[f"{metric}_mean"], row[f"{metric}_std"],
                                             bold=best[metric] == method_key, **options)
                       for metric, options in TABLE_FORMATS.items()},
                })

        stem = STEMS[protocol]
        bs = "\\"
        lines = [
            f"{bs}begin{{table}}[t]",
            f"{bs}centering",
            f"{bs}caption{{{CAPTIONS[protocol]}}}",
            f"{bs}label{{tab:{stem}}}",
            f"{bs}small",
            f"{bs}setlength{{{bs}tabcolsep}}{{2.2pt}}",
            f"{bs}resizebox{{{bs}columnwidth}}{{!}}{{%",
            f"{bs}begin{{tabular}}{{@{{}}clcccc@{{}}}}",
            f"{bs}toprule",
            f"Data frac. & Method & ${bs}mathrm{{RMSE}}_{{{bs}delta}}$ (rad) & "
            f"${bs}mathrm{{RMSE}}_{{{bs}omega}}$ (p.u.) & CCT MAE (ms) & GPU-h {bs}{bs}",
            f"{bs}midrule",
        ]
        for index, row in enumerate(table_rows):
            fraction_text = f"{row['fraction']:.1f}" if row["method_key"] == "separate" else ""
            lines.append(f"{fraction_text} & {row['method']} & {row['rotor_angle_rmse_rad']} & "
                         f"{row['rotor_speed_rmse_pu']} & {row['worst_fault_cct_mae_ms']} & "
                         f"{row['training_gpu_hours']} {bs}{bs}")
            if row["method_key"] == "moe" and index < len(table_rows) - 1:
                lines.append(f"{bs}addlinespace")
        lines.extend([f"{bs}bottomrule", f"{bs}end{{tabular}}%", "}", f"{bs}end{{table}}"])
        latex = "\n".join(lines) + "\n"
        path = self.output_dir / f"{stem}.tex"
        path.write_text(latex)
        print(f"[TEX] {path}")
        return latex
