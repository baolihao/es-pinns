"""Collector of the IEEE 30-bus restore benchmark tables (Table 1 and supplement).

Evaluates the seed 0-4 checkpoints of ES-PINN and the three neural
baselines, and the deterministic bilinear interpolation baseline, on three
disjoint views of the benchmark, all defined in
:mod:`es_pinns.experiments.benchmark`:

``main_offgrid``
    the 101 x 101 grid without the 51 x 51 training pairs (Table 1 RMSEs);
``matched51``
    the training pairs (supplement);
``mild_extrap``
    severities in [1.02, 1.20] at training clearing times (supplement), with
    root-refined CCT errors.

It also collects the root-based implicit versus finite-difference
boundary-sensitivity table of the supplement. Per-run results are cached in
each run's ``report/`` directory and the ODE references in
``<output_dir>/reference_cache``, so reruns resume.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from es_pinns.config import load_config
from es_pinns.experiments import benchmark as protocol
from es_pinns.config import fault_config, system_path
from es_pinns.models.interpolation import BilinearTrajectoryInterpolator
from es_pinns.runs import (
    cache_is_current, checkpoint_identity, checkpoint_paths, data_dir, file_digest, identity_digest,
    load_run_model, load_training_data, mark_cache, seed_runs, setup_identity, training_data_paths,
)
from es_pinns.system import PowerSystem

SETUP = "case30_restore"
SUMMARY_VERSION = "root_refined"
SENSITIVITY_VERSION = "root_sensitivity"
PROTOCOL_ORDER = {"main_offgrid": 0, "matched51": 1, "mild_extrap": 2}

# method key -> label, run directory name and report prefix
METHOD_SPECS = {
    "bilinear": {"label": "Bilinear interpolation", "method": "bilinear", "metric_prefix": "bilinear"},
    "vanilla": {"label": "Vanilla PINN", "method": "vanilla_pinn", "metric_prefix": "vanilla"},
    "xpinn": {"label": "Enhanced XPINN", "method": "xpinn", "metric_prefix": "xpinn"},
    "deeponet": {"label": "PI-DeepONet", "method": "pi_deeponet", "metric_prefix": "deeponet"},
    "ours": {"label": "ES-PINN", "method": "es_pinn", "metric_prefix": "pinn"},
}
METHOD_ORDER = ["bilinear", "vanilla", "xpinn", "deeponet", "ours"]
# Deterministic, training-free methods: one evaluation, only on held-out interpolation pairs.
DETERMINISTIC = {"bilinear"}

METRIC_COLUMNS = [
    "delta_rmse_rad", "omega_rmse_pu", "max_sep_mae_deg",
    "cct_mae_ms", "cct_p95_error_ms", "cct_max_error_ms",
    "mean_iou", "valid_coverage",
]

COMPACT_CAPTIONS = {
    "main_offgrid": (
        r"Interpolation accuracy on the 7,600 parameter pairs in the nested "
        r"$101\times101$ grid that are absent from the $51\times51$ training "
        r"grid. This collector reports trajectory and map diagnostics; the "
        r"root-refined main hard-CCT comparison is produced separately. Values "
        r"are mean $\pm$ standard deviation over five seeds."
    ),
    "matched51": (
        r"Matched-grid diagnostics on the 2,601 training-grid parameter pairs. "
        r"The table reports trajectory reconstruction and sampled-margin map "
        r"agreement; matched-grid CCT errors are intentionally omitted. These "
        r"results quantify reconstruction on sampled nodes and are not "
        r"used as the main generalization claim. Values are mean $\pm$ standard "
        r"deviation over five seeds."
    ),
    "mild_extrap": (
        r"Mild severity extrapolation for $\alpha\in[1.02,1.20]$ on 101 "
        r"clearing times within the training clearing-time interval. CCT errors "
        r"compare root-refined learned sampled-smooth boundaries with independently "
        r"root-refined, 1-ms reduced-ODE hard-CCT references. Values are mean "
        r"$\pm$ standard deviation over five seeds."
    ),
}
COMPACT_STEMS = {
    "main_offgrid": "case30_restore_compact_main_table",
    "matched51": "case30_restore_matched_appendix_table",
    "mild_extrap": "case30_restore_extrapolation_appendix_table",
}
TRAJECTORY_TITLES = {
    "main_offgrid": "Held-out nested-grid trajectory metrics",
    "matched51": "Matched 51-by-51 trajectory diagnostics",
    "mild_extrap": "Mild severity-extrapolation trajectory diagnostics",
}


def mean_std_text(mean, std, decimals=2, percent=False):
    """``mean $\\pm$ std`` for LaTeX tables, ``--`` when undefined."""
    if not np.isfinite(mean):
        return "--"
    scale = 100.0 if percent else 1.0
    suffix = r"\%" if percent else ""
    if np.isfinite(std):
        return rf"{mean * scale:.{decimals}f} $\pm$ {std * scale:.{decimals}f}{suffix}"
    return f"{mean * scale:.{decimals}f}{suffix}"


def _finite_corr(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if np.sum(finite) < 2:
        return np.nan
    return float(np.corrcoef(x[finite], y[finite])[0, 1])


def _seed_from_run(run_dir: Path):
    config_path = run_dir / "report" / "config.json"
    if config_path.exists():
        try:
            value = json.loads(config_path.read_text()).get("seed")
            if value is not None:
                return int(value)
        except Exception:
            pass
    match = re.search(r"seed(\d+)", run_dir.name)
    return int(match.group(1)) if match else 0


def load_bilinear(runs_root, config):
    """Bilinear baseline built from the shared training data of a setup.

    Returns ``(interpolator, system, cfg)``.
    """
    system, cfg = PowerSystem(system_path(config)), fault_config(config)
    X_train, Y_train, _ = load_training_data(system, cfg, data_dir(runs_root, SETUP))
    shape = (cfg.n_alpha, len(cfg.t_clears))
    return BilinearTrajectoryInterpolator(X_train, Y_train, expected_shape=shape), system, cfg


def bilinear_identity(runs_root, config) -> str:
    """Content digest of the training data that defines the bilinear baseline.

    The training data are generated first if this clone has none yet.
    """
    cfg = fault_config(config)
    directory = data_dir(runs_root, SETUP)
    x_path, y_path, params_path = training_data_paths(directory, cfg)
    if not (x_path.exists() and y_path.exists() and params_path.exists()):
        load_training_data(PowerSystem(system_path(config)), cfg, directory)
    return file_digest(x_path, y_path)


def select_methods(methods=None, include_bilinear=True) -> list[str]:
    """Method keys in table order: all of them, or the ones named in ``methods``."""
    if methods is None:
        return [key for key in METHOD_ORDER if include_bilinear or key not in DETERMINISTIC]
    unknown = set(methods) - set(METHOD_ORDER)
    if unknown:
        raise ValueError(f"Unknown methods {sorted(unknown)}; choose from {METHOD_ORDER}.")
    return [key for key in METHOD_ORDER if key in methods]


class RestoreBenchmark:
    """Evaluation and tables of the restore benchmark for a set of seeds.

    The bilinear baseline has no checkpoint; its evaluation caches go to
    ``runs/case30_restore/bilinear/seed0/report/`` like those of a trained run.
    ``methods`` restricts the evaluation to some of ``METHOD_ORDER``; with
    ``methods=["bilinear"]`` no trained model is needed.
    """

    def __init__(self, runs_root, output_dir, *, seeds=range(5), force=False,
                 model_case_batch=128, include_bilinear=True, methods=None):
        self.runs_root = Path(runs_root)
        self.output_dir = Path(output_dir)
        self.reference_cache_dir = self.output_dir / "reference_cache"
        self.reference_cache_dir.mkdir(parents=True, exist_ok=True)
        self.seeds = {int(seed) for seed in seeds}
        self.force = force
        self.model_case_batch = model_case_batch
        self.config = load_config(SETUP)
        self.system, self.cfg = PowerSystem(system_path(self.config)), fault_config(self.config)
        self.setup_id = setup_identity(self.system, self.cfg)
        self._model_ids = {}
        self.protocol_id = identity_digest(
            h_t=protocol.HT_REF_S, ode=(protocol.ODE_RTOL, protocol.ODE_ATOL),
            root=(protocol.ROOT_XTOL_S, protocol.ROOT_RTOL),
            smooth=(protocol.SMOOTH_BETA, protocol.SMOOTH_ABS_EPS))
        self.specs = {
            "dense101": {"alpha": protocol.DENSE_ALPHA_GRID, "t_clear": protocol.DENSE_T_CLEAR_GRID,
                         "version": "dense101"},
            "mild_extrap": {"alpha": protocol.EXTRAP_ALPHA_GRID,
                            "t_clear": protocol.DENSE_T_CLEAR_GRID.copy(), "version": "alpha102_120"},
        }
        self.methods = select_methods(methods, include_bilinear)
        self.runs = {
            key: ([self.runs_root / SETUP / "bilinear" / "seed0"] if key in DETERMINISTIC else
                  list(seed_runs(self.runs_root, SETUP, METHOD_SPECS[key]["method"], self.seeds).values()))
            for key in self.methods
        }

    def run_table(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"method": METHOD_SPECS[k]["label"], "seed": int(p.name[4:]), "run_dir": str(p)}
            for k in self.methods for p in self.runs[k]
        ])

    def _load(self, method_key, run_dir):
        if method_key in DETERMINISTIC:
            model, system, cfg = load_bilinear(self.runs_root, self.config)
            return model, system, cfg, np.asarray(cfg.alphas, float), np.asarray(cfg.t_clears, float)
        model, system, cfg, _ = load_run_model(run_dir, METHOD_SPECS[method_key]["method"], self.config)
        return model, system, cfg, np.asarray(cfg.alphas, float), np.asarray(cfg.t_clears, float)

    # -- cache identities ----------------------------------------------------

    def _model_identity(self, method_key, run_dir):
        key = (method_key, str(run_dir))
        if key not in self._model_ids:
            self._model_ids[key] = (bilinear_identity(self.runs_root, self.config)
                                    if method_key in DETERMINISTIC else
                                    checkpoint_identity(run_dir, METHOD_SPECS[method_key]["method"]))
        return self._model_ids[key]

    def _reference_identity(self, spec_name):
        spec = self.specs[spec_name]
        return identity_digest(setup=self.setup_id, spec=spec_name, alpha=spec["alpha"], t_clear=spec["t_clear"])

    def _case_identity(self, method_key, run_dir, spec_name):
        return identity_digest(model=self._model_identity(method_key, run_dir),
                               reference=self._reference_identity(spec_name),
                               version=self.specs[spec_name]["version"])

    # -- per-run evaluation ----------------------------------------------------

    def _ode_reference(self, system, cfg, spec_name, alpha_grid, tc_grid):
        pairs = protocol.grid_pairs(alpha_grid, tc_grid)
        cache_path = self.reference_cache_dir / (
            f"case30_restore_ode_{spec_name}_a{len(alpha_grid)}_tc{len(tc_grid)}.npz")
        identity = self._reference_identity(spec_name)
        if cache_is_current(cache_path, identity):
            with np.load(cache_path) as cached:
                if (cached["pairs"].shape == pairs.shape and np.allclose(cached["pairs"], pairs)
                        and {"delta_raw", "omega", "margin"}.issubset(cached.files)):
                    print(f"[CACHE] ODE {spec_name} <- {cache_path}")
                    return pairs, cached["t"], cached["delta_raw"], cached["omega"], cached["margin"]
        t_ref, delta_raw, omega, margin = protocol.ode_reference_states(system, cfg, pairs, label=spec_name)
        np.savez_compressed(cache_path, pairs=pairs, t=t_ref, delta_raw=delta_raw, omega=omega,
                            margin=margin)
        mark_cache(cache_path, identity)
        print(f"[CACHE] ODE {spec_name} -> {cache_path}")
        return pairs, t_ref, delta_raw, omega, margin

    @staticmethod
    def _case_cache_paths(run_dir, spec_name):
        report = run_dir / "report"
        return report / f"eval_{spec_name}_cases.csv", report / f"eval_{spec_name}_protocol_summary.csv"

    def _extrap_reference_cct(self, system, cfg, case_frame):
        alpha_grid, tc_grid, coarse_ode = protocol.margin_matrix(case_frame, "ode_margin")
        cache_path = self.reference_cache_dir / "mild_extrap_ode_hard_cct.csv"
        # The coarse brackets come from the cached extrapolation ODE reference.
        identity = identity_digest(reference=self._reference_identity("mild_extrap"),
                                   protocol=self.protocol_id, version=SUMMARY_VERSION)
        if cache_is_current(cache_path, identity) and not self.force:
            print(f"[CACHE] high-resolution extrapolation ODE CCT <- {cache_path}")
            return pd.read_csv(cache_path), identity
        rows = []
        for index, alpha in enumerate(alpha_grid):
            ref = protocol.reference_cct(system, cfg, alpha, tc_grid, coarse_ode[index])
            rows.append({
                "summary_version": SUMMARY_VERSION,
                "alpha": float(alpha),
                "h_t_s": protocol.HT_REF_S,
                "root_xtol_s": protocol.ROOT_XTOL_S,
                "ode_hard_cct_s": ref["hard_cct_s"],
                "ode_status": ref["hard_status"],
                "ode_bracket_lo_s": ref["hard_bracket_lo_s"],
                "ode_bracket_hi_s": ref["hard_bracket_hi_s"],
            })
            print(f"[HIGHRES ODE:mild_extrap] {index + 1}/{len(alpha_grid)} alpha={alpha:.3f}")
        result = pd.DataFrame(rows)
        result.to_csv(cache_path, index=False)
        mark_cache(cache_path, identity)
        print(f"[CSV] {cache_path}")
        return result, identity

    def _extrap_model_cct(self, method_key, run_dir, case_frame, model=None):
        """Root-refined extrapolation CCTs of a run; the model is loaded only if needed."""
        alpha_grid, tc_grid, coarse_model = protocol.margin_matrix(case_frame, "model_margin")
        cache_path = run_dir / "report" / "eval_mild_extrap_root_cct.csv"
        reference, reference_id = self._extrap_reference_cct(self.system, self.cfg, case_frame)
        identity = identity_digest(model=self._model_identity(method_key, run_dir),
                                   reference=reference_id, protocol=self.protocol_id)
        if cache_is_current(cache_path, identity) and not self.force:
            print(f"[CACHE] high-resolution extrapolation model CCT <- {cache_path}")
            return pd.read_csv(cache_path)
        if model is None:
            model, _, _, _, _ = self._load(method_key, run_dir)
        rows = []
        for index, alpha in enumerate(alpha_grid):
            learned = protocol.learned_cct(model, self.cfg, alpha, tc_grid, coarse_model[index])
            ref = reference.iloc[index]
            rows.append({
                "summary_version": SUMMARY_VERSION,
                "alpha": float(alpha),
                "h_t_s": protocol.HT_REF_S,
                "root_xtol_s": protocol.ROOT_XTOL_S,
                "model_smooth_cct_s": learned["cct_s"],
                "model_status": learned["status"],
                "model_bracket_lo_s": learned["bracket_lo_s"],
                "model_bracket_hi_s": learned["bracket_hi_s"],
                "ode_hard_cct_s": float(ref["ode_hard_cct_s"]),
                "ode_status": ref["ode_status"],
            })
            print(f"[HIGHRES MODEL:mild_extrap] {index + 1}/{len(alpha_grid)} alpha={alpha:.3f}")
        result = pd.DataFrame(rows)
        result.to_csv(cache_path, index=False)
        mark_cache(cache_path, identity)
        print(f"[CSV] {cache_path}")
        return result

    def _protocol_summary(self, method_key, seed, spec_name, case_frame, extrap_cct=None):
        protocols = ["mild_extrap"] if spec_name == "mild_extrap" else ["main_offgrid", "matched51"]
        if method_key in DETERMINISTIC:
            protocols = ["main_offgrid"]   # interpolation is exact on the training pairs
        rows = []
        for name in protocols:
            pair_mask = protocol.protocol_mask(case_frame, name)
            trajectory = protocol.trajectory_metrics(case_frame.loc[pair_mask])
            # The Table 1 CCT column comes from the high-resolution CCT notebook;
            # here only mild extrapolation reports CCT errors, with the same
            # root-refined learned-smooth versus ODE-hard protocol.
            if name == "mild_extrap":
                if extrap_cct is None:
                    raise RuntimeError("Root-refined CCT results are required for mild_extrap.")
                cct = protocol.cct_error_stats(extrap_cct["model_smooth_cct_s"],
                                               extrap_cct["ode_hard_cct_s"])
                n_cct_rows = len(extrap_cct)
                cct_reference = "root-refined learned smooth vs 1-ms ODE hard"
            else:
                cct = dict.fromkeys(["mae_ms", "p95_ms", "max_ms", "coverage"], np.nan)
                n_cct_rows = 0
                cct_reference = "not reported by this collector"
            rows.append({
                "protocol": name,
                "evaluation_spec": spec_name,
                "method_key": method_key,
                "method": METHOD_SPECS[method_key]["label"],
                "seed": int(seed),
                "n_trajectory_pairs": int(pair_mask.sum()),
                "n_cct_rows": int(n_cct_rows),
                "n_map_pairs": int(pair_mask.sum()),
                **trajectory,
                "cct_mae_ms": cct["mae_ms"],
                "cct_p95_error_ms": cct["p95_ms"],
                "cct_max_error_ms": cct["max_ms"],
                "mean_iou": protocol.stability_map_miou(
                    case_frame["model_margin"].to_numpy()[pair_mask],
                    case_frame["ode_margin"].to_numpy()[pair_mask],
                ),
                "valid_coverage": cct["coverage"],
                "summary_version": SUMMARY_VERSION,
                "cct_reference": cct_reference,
            })
        return pd.DataFrame(rows)

    def _evaluate_run(self, method_key, run_dir, spec_name, spec):
        """Score one run on one grid. The case table is reused only while the
        checkpoint and the ODE reference are unchanged."""
        cases_path, summary_path = self._case_cache_paths(run_dir, spec_name)
        seed = int(run_dir.name[4:])
        identity = self._case_identity(method_key, run_dir, spec_name)
        model = None
        if cache_is_current(cases_path, identity) and not self.force:
            case_frame = pd.read_csv(cases_path)
            # Rewrite the record so that it names the model (read by highres_cct).
            mark_cache(cases_path, identity, model=self._model_identity(method_key, run_dir))
            print(f"[CACHE] {method_key} {spec_name} <- {cases_path}")
        else:
            model, system, cfg, train_alpha, train_tc = self._load(method_key, run_dir)
            pairs, t_eval, ode_delta, ode_omega, ode_margin = self._ode_reference(
                system, cfg, spec_name, spec["alpha"], spec["t_clear"])
            case_frame = protocol.evaluate_cases(
                model.predict, pairs, t_eval, ode_delta, ode_omega, ode_margin,
                train_alpha, train_tc, batch=self.model_case_batch,
                label=f"{METHOD_SPECS[method_key]['label']}:{spec_name}",
            )
            case_frame.insert(0, "evaluation_version", spec["version"])
            cases_path.parent.mkdir(parents=True, exist_ok=True)
            case_frame.to_csv(cases_path, index=False)
            mark_cache(cases_path, identity, model=self._model_identity(method_key, run_dir))
            print(f"[CSV] {cases_path}")
        extrap = (self._extrap_model_cct(method_key, run_dir, case_frame, model)
                  if spec_name == "mild_extrap" else None)
        self._protocol_summary(method_key, seed, spec_name, case_frame, extrap).to_csv(
            summary_path, index=False)
        mark_cache(summary_path, identity)
        del model

    def _spec_names(self, method_key):
        # Interpolation cannot extrapolate beyond the training severities.
        return ["dense101"] if method_key in DETERMINISTIC else list(self.specs)

    def evaluate(self):
        """Evaluate every run on the dense and extrapolation grids (cached per run)."""
        for method_key in self.methods:
            for run_dir in self.runs[method_key]:
                for spec_name in self._spec_names(method_key):
                    self._evaluate_run(method_key, run_dir, spec_name, self.specs[spec_name])

    # -- audit -----------------------------------------------------------------

    def reference_audit(self, cases=((0.17, 0.63), (0.67, 0.87), (0.93, 0.73))) -> pd.DataFrame:
        """Model predictions against fresh ``run_ode_case`` trajectories, bypassing all caches."""
        from es_pinns.simulation import run_ode_case

        rows = []
        for method_key in self.methods:
            if method_key in DETERMINISTIC:
                continue
            for run_dir in self.runs[method_key]:
                model, system, cfg, _, _ = self._load(method_key, run_dir)
                checkpoint, _ = checkpoint_paths(run_dir, METHOD_SPECS[method_key]["method"])
                for alpha, tc in cases:
                    ode = run_ode_case(system, cfg, float(alpha), float(tc))
                    t_eval = np.asarray(ode.t)
                    X_query = np.column_stack([t_eval, np.full_like(t_eval, alpha, dtype=float),
                                               np.full_like(t_eval, tc, dtype=float)])
                    delta_pred, _ = model.predict(X_query)
                    delta_ode, delta_pred = np.asarray(ode.delta), np.asarray(delta_pred)
                    sep_ode = np.max(delta_ode, axis=1) - np.min(delta_ode, axis=1)
                    sep_pred = np.max(delta_pred, axis=1) - np.min(delta_pred, axis=1)
                    rows.append({
                        "method": METHOD_SPECS[method_key]["label"],
                        "seed": int(run_dir.name[4:]),
                        "folder": run_dir.name,
                        "checkpoint": checkpoint.name,
                        "reference": "fresh run_ode_case",
                        "alpha": alpha, "t_clear": tc,
                        "delta_rmse_rad": float(np.sqrt(np.mean((delta_pred - delta_ode) ** 2))),
                        "max_separation_mae_deg": float(np.mean(np.abs(sep_pred - sep_ode)) * 180.0 / np.pi),
                    })
                del model
        audit = pd.DataFrame(rows)
        audit.to_csv(self.output_dir / "case30_restore_direct_ode_reference_audit.csv", index=False)
        return audit

    # -- tables ----------------------------------------------------------------

    def _aggregate(self, frame, value_columns):
        if frame.empty:
            return pd.DataFrame()
        order = {METHOD_SPECS[key]["label"]: i for i, key in enumerate(METHOD_ORDER)}
        has_protocol = "protocol" in frame.columns
        records = []
        for keys, group in frame.groupby(["protocol", "method"] if has_protocol else ["method"], sort=False):
            if has_protocol:
                name, method = keys
            else:
                method = keys[0] if isinstance(keys, tuple) else keys
            row = {"method": method, "n_runs": len(group)}
            if has_protocol:
                row["protocol"] = name
                for count_column in ["n_trajectory_pairs", "n_cct_rows", "n_map_pairs"]:
                    if count_column in group.columns:
                        row[count_column] = int(group[count_column].iloc[0])
            for column in value_columns:
                values = pd.to_numeric(group[column], errors="coerce")
                row[f"{column}_mean"] = values.mean()
                row[f"{column}_std"] = values.std(ddof=1) if values.notna().sum() > 1 else np.nan
            records.append(row)
        result = pd.DataFrame(records)
        result["_order"] = result["method"].map(order)
        if has_protocol:
            result["_protocol_order"] = result["protocol"].map(PROTOCOL_ORDER)
            result = result.sort_values(["_protocol_order", "_order"]).drop(
                columns=["_protocol_order", "_order"])
        else:
            result = result.sort_values("_order").drop(columns="_order")
        return result.reset_index(drop=True)

    def _save_table(self, table, stem, caption, label):
        csv_path, tex_path = self.output_dir / f"{stem}.csv", self.output_dir / f"{stem}.tex"
        table.to_csv(csv_path, index=False)
        tex_path.write_text(table.to_latex(
            index=False, escape=False, column_format="l" + "c" * (len(table.columns) - 1),
            caption=caption, label=label))
        print(f"[CSV] {csv_path}")
        print(f"[TEX] {tex_path}")

    def protocol_metrics(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Per-run protocol metrics and their mean and std over seeds."""
        frames = []
        for method_key in self.methods:
            for run_dir in self.runs[method_key]:
                for spec_name in self._spec_names(method_key):
                    _, summary_path = self._case_cache_paths(run_dir, spec_name)
                    if not cache_is_current(summary_path, self._case_identity(method_key, run_dir, spec_name)):
                        raise FileNotFoundError(f"Missing or outdated {summary_path}. Run evaluate() first.")
                    frame = pd.read_csv(summary_path)
                    frame["run_dir"] = str(run_dir)
                    frames.append(frame)
        runs = pd.concat(frames, ignore_index=True)
        # Interpolation is scored only on held-out severities inside the training range.
        expected = (set(PROTOCOL_ORDER) if any(k not in DETERMINISTIC for k in self.methods)
                    else {"main_offgrid"})
        if set(runs["protocol"]) != expected:
            raise RuntimeError(f"Incomplete protocol set: {sorted(runs['protocol'].unique())}")
        deterministic = {METHOD_SPECS[key]["label"] for key in DETERMINISTIC}
        for (method, name), group in runs.groupby(["method", "protocol"]):
            seeds = set(group["seed"].astype(int))
            if method not in deterministic and seeds != self.seeds:
                raise RuntimeError(f"Incomplete seeds for {method}/{name}: {sorted(seeds)}")
        runs.to_csv(self.output_dir / "case30_restore_all_protocol_metrics_runs.csv", index=False)
        summary = self._aggregate(runs, METRIC_COLUMNS)
        summary.to_csv(self.output_dir / "case30_restore_all_protocol_metrics_summary_raw.csv", index=False)
        return runs, summary

    def trajectory_tables(self, summary) -> dict:
        """One trajectory table per protocol, methods as rows."""
        tables = {}
        for name, title in TRAJECTORY_TITLES.items():
            rows = summary[summary["protocol"].eq(name)]
            if rows.empty:
                continue   # no selected method is scored on this protocol
            table = pd.DataFrame({
                "Method": rows["method"],
                r"Rotor-angle RMSE (rad)": [mean_std_text(m, s, 5) for m, s in zip(
                    rows["delta_rmse_rad_mean"], rows["delta_rmse_rad_std"])],
                r"Speed RMSE (p.u.)": [mean_std_text(m, s, 6) for m, s in zip(
                    rows["omega_rmse_pu_mean"], rows["omega_rmse_pu_std"])],
                r"Separation MAE ($^\circ$)": [mean_std_text(m, s, 3) for m, s in zip(
                    rows["max_sep_mae_deg_mean"], rows["max_sep_mae_deg_std"])],
            })
            self._save_table(table, f"case30_restore_{name}_trajectory_metrics",
                             title + r". Values are mean $\pm$ standard deviation over five seeds.",
                             f"tab:case30_restore_{name}_trajectory")
            tables[name] = table
        return tables

    def compact_tables(self, summary) -> dict:
        """Single-column tables with methods as columns (main text and supplement)."""
        def lookup(name, method, column):
            row = summary[summary["protocol"].eq(name) & summary["method"].eq(method)]
            if row.empty:
                return np.nan, np.nan
            return float(row.iloc[0][f"{column}_mean"]), float(row.iloc[0][f"{column}_std"])

        tables = {}
        for name in ["main_offgrid", "matched51", "mild_extrap"]:
            if not summary["protocol"].eq(name).any():
                continue
            specs = [
                (r"Rotor-angle RMSE (rad) $\downarrow$", "delta_rmse_rad", 5),
                (r"Speed RMSE (p.u.) $\downarrow$", "omega_rmse_pu", 6),
                (r"Separation MAE ($^\circ$) $\downarrow$", "max_sep_mae_deg", 3),
            ]
            if name == "mild_extrap":
                specs += [(r"Hard-CCT MAE (ms) $\downarrow$", "cct_mae_ms", 2),
                          (r"Hard-CCT P95 error (ms) $\downarrow$", "cct_p95_error_ms", 2)]
            specs.append((r"mIoU $\uparrow$", "mean_iou", 4))
            rows = []
            for metric, column, decimals in specs:
                row = {"Metric": metric}
                for key in self.methods:
                    if key in DETERMINISTIC and name != "main_offgrid":
                        continue
                    method = METHOD_SPECS[key]["label"]
                    row[method] = mean_std_text(*lookup(name, method, column), decimals, percent=False)
                rows.append(row)
            table = pd.DataFrame(rows)
            self._save_table(table, COMPACT_STEMS[name], COMPACT_CAPTIONS[name],
                             f"tab:case30_restore_{name}_results")
            tables[name] = table
        return tables

    # -- boundary sensitivity --------------------------------------------------

    def _root_sensitivity_run(self, method_key, run_dir, min_abs_dt_clear, event_grid_tol):
        from es_pinns.stability import full_model_graph, learned_smooth_margin_derivatives

        cache_path = run_dir / "report" / "eval_root_sensitivity.csv"
        identity = identity_digest(cases=self._case_identity(method_key, run_dir, "dense101"),
                                   protocol=self.protocol_id, version=SENSITIVITY_VERSION,
                                   min_abs_dt_clear=min_abs_dt_clear, event_grid_tol=event_grid_tol)
        if cache_is_current(cache_path, identity) and not self.force:
            print(f"[CACHE] root sensitivity <- {cache_path}")
            return pd.read_csv(cache_path)

        cases_path, _ = self._case_cache_paths(run_dir, "dense101")
        if not cases_path.exists():
            raise FileNotFoundError(f"Missing {cases_path}; run evaluate() first.")
        alpha_grid, tc_grid, coarse_model = protocol.margin_matrix(pd.read_csv(cases_path), "model_margin")
        if not np.allclose(alpha_grid, protocol.DENSE_ALPHA_GRID):
            raise ValueError("Root sensitivity requires the complete dense alpha grid.")
        model, _, cfg, _, _ = self._load(method_key, run_dir)

        rows = []
        with full_model_graph(model):
            for index, alpha in enumerate(alpha_grid):
                learned = protocol.learned_cct(model, cfg, alpha, tc_grid, coarse_model[index])
                root, status = learned["cct_s"], learned["status"]
                margin = dmargin_da = dmargin_dtc = event_distance = np.nan
                implicit = np.nan
                conditioned = False
                if np.isfinite(root):
                    margin, dmargin_da, dmargin_dtc, event_distance = learned_smooth_margin_derivatives(
                        model, cfg, float(alpha), float(root), h_t=protocol.HT_REF_S,
                        beta=protocol.SMOOTH_BETA, epsilon=protocol.SMOOTH_ABS_EPS)
                    conditioned = (np.isfinite(dmargin_da) and np.isfinite(dmargin_dtc)
                                   and abs(dmargin_dtc) >= min_abs_dt_clear
                                   and event_distance > event_grid_tol)
                    if conditioned:
                        implicit = -dmargin_da / dmargin_dtc
                rows.append({
                    "sensitivity_version": SENSITIVITY_VERSION,
                    "method_key": method_key,
                    "alpha": float(alpha),
                    "root_cct_s": root,
                    "root_status": status,
                    "root_bracket_lo_s": learned["bracket_lo_s"],
                    "root_bracket_hi_s": learned["bracket_hi_s"],
                    "margin_at_root": margin,
                    "dmargin_dalpha": dmargin_da,
                    "dmargin_dtclear": dmargin_dtc,
                    "event_grid_distance_s": event_distance,
                    "conditioned": bool(conditioned),
                    "implicit_s_per_alpha": implicit,
                })
                if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(alpha_grid):
                    print(f"[ROOT SENS] method={METHOD_SPECS[method_key]['label']} "
                          f"seed={_seed_from_run(run_dir)} {index + 1}/{len(alpha_grid)} "
                          f"alpha={alpha:.3f} status={status}")

        result = pd.DataFrame(rows)
        roots = result["root_cct_s"].to_numpy(float)
        fd = np.full(len(result), np.nan, dtype=float)
        for index in range(1, len(result) - 1):
            if np.all(np.isfinite(roots[index - 1:index + 2])):
                fd[index] = ((roots[index + 1] - roots[index - 1])
                             / (alpha_grid[index + 1] - alpha_grid[index - 1]))
        result["fd_s_per_alpha"] = fd
        result["valid"] = (result["conditioned"].astype(bool)
                           & np.isfinite(result["implicit_s_per_alpha"])
                           & np.isfinite(result["fd_s_per_alpha"]))
        result.to_csv(cache_path, index=False)
        mark_cache(cache_path, identity)
        print(f"[CSV] {cache_path}")
        del model
        return result

    def root_sensitivity(self, *, min_abs_dt_clear=1.0e-6, event_grid_tol=1.0e-6) -> dict:
        """Implicit boundary slope at refined learned roots versus centred differences of those roots.

        Valid rows need finite neighbouring roots, a conditioned clearing-time
        derivative and no coincidence with a trajectory sample.
        """
        runs = []
        for method_key in self.methods:
            if method_key in DETERMINISTIC:
                continue   # no autograd through an interpolation table
            for run_dir in self.runs[method_key]:
                frame = self._root_sensitivity_run(method_key, run_dir, min_abs_dt_clear, event_grid_tol)
                valid = frame["valid"].astype(bool).to_numpy()
                implicit = frame.loc[valid, "implicit_s_per_alpha"].to_numpy(float)
                finite_difference = frame.loc[valid, "fd_s_per_alpha"].to_numpy(float)
                error = implicit - finite_difference
                finite_root = np.isfinite(frame["root_cct_s"].to_numpy(float))
                conditioned = frame["conditioned"].astype(bool).to_numpy()
                runs.append({
                    "method_key": method_key,
                    "method": METHOD_SPECS[method_key]["label"],
                    "seed": _seed_from_run(run_dir),
                    "run_dir": str(run_dir),
                    "sensitivity_mae_ms_per_alpha": float(1000.0 * np.mean(np.abs(error))) if error.size else np.nan,
                    "sensitivity_max_abs_ms_per_alpha": float(1000.0 * np.max(np.abs(error))) if error.size else np.nan,
                    "sensitivity_corr": _finite_corr(implicit, finite_difference),
                    "sensitivity_n_valid": int(np.sum(valid)),
                    "sensitivity_n_finite_root": int(np.sum(finite_root)),
                    "sensitivity_n_unconditioned": int(np.sum(finite_root & ~conditioned)),
                })
        if not runs:
            print("No selected method has a differentiable boundary; root sensitivity skipped.")
            return dict(runs=pd.DataFrame(), summary=pd.DataFrame(), paper=pd.DataFrame())
        runs = pd.DataFrame(runs)
        summary = self._aggregate(runs, [
            "sensitivity_mae_ms_per_alpha", "sensitivity_max_abs_ms_per_alpha", "sensitivity_corr",
            "sensitivity_n_valid", "sensitivity_n_finite_root", "sensitivity_n_unconditioned",
        ])
        rank = {key: index for index, key in enumerate(METHOD_ORDER)}
        runs = runs.sort_values(["method_key", "seed"], key=lambda column: (
            column.map(rank) if column.name == "method_key" else column))
        runs.to_csv(self.output_dir / "case30_restore_root_sensitivity_metrics_runs.csv", index=False)
        summary.to_csv(self.output_dir / "case30_restore_root_sensitivity_metrics_summary_raw.csv", index=False)

        paper = pd.DataFrame({
            "Method": summary["method"],
            r"Implicit--FD MAE ($\mathrm{ms}/\alpha$)": [mean_std_text(m, s, 2) for m, s in zip(
                summary["sensitivity_mae_ms_per_alpha_mean"], summary["sensitivity_mae_ms_per_alpha_std"])],
            r"Correlation": [mean_std_text(m, s, 3) for m, s in zip(
                summary["sensitivity_corr_mean"], summary["sensitivity_corr_std"])],
            r"Valid roots": [mean_std_text(m, s, 1) for m, s in zip(
                summary["sensitivity_n_valid_mean"], summary["sensitivity_n_valid_std"])],
        })
        self._save_table(
            paper, "case30_restore_root_sensitivity_metrics_paper",
            ("Root-based implicit--finite-difference consistency on the IEEE 30-bus "
             "restore-clearing benchmark. For every method, derivatives are evaluated "
             "through the full computational graph at root-refined learned zeros, and "
             "finite differences use adjacent root-refined learned CCTs. "
             r"Values are mean $\pm$ standard deviation over five seeds."),
            "tab:case30_restore_sensitivity_metrics",
        )
        return dict(runs=runs, summary=summary, paper=paper)

    def write_manifest(self):
        manifest = {
            "runs_root": str(self.runs_root),
            "method_case_dirs": {key: str(self.runs_root / SETUP / METHOD_SPECS[key]["method"])
                                 for key in self.methods},
            "resolved_runs": {key: [str(path) for path in paths] for key, paths in self.runs.items()},
            "output_dir": str(self.output_dir),
            "main_protocol": {"grid": "101x101", "excluded_training_grid": "51x51",
                              "trajectory_and_map_pairs": 7600, "cct_rows": 50},
            "appendix_protocols": {
                "matched51": {"grid": "51x51",
                              "reported_metrics": "trajectory and sampled-margin mIoU only"},
                "mild_extrap": {"alpha": [1.02, 1.20], "n_alpha": 10, "t_clear": [0.50, 1.50],
                                "n_t_clear": 101,
                                "cct_protocol": "root-refined learned smooth vs 1-ms ODE hard"},
            },
            "sensitivity_protocol": {
                "method": "ES-PINN",
                "alpha_grid": "101 severity values",
                "cct": "root-refined learned sampled-smooth zero",
                "autograd": "directly at the root with Taylor detachment disabled",
                "finite_difference": "centered differences of adjacent root-refined CCTs",
            },
        }
        path = self.output_dir / "case30_restore_table_manifest.json"
        path.write_text(json.dumps(manifest, indent=2))
        return path
