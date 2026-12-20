"""Root-refined physical CCT of the IEEE 30-bus restore benchmark (Table 1 CCT column).

For the held-out severities of the dense grid it computes an independently
root-refined 1 ms reduced-ODE hard-margin CCT, the corresponding ODE
smooth-margin CCT, and each model's root-refined learned smooth-margin CCT,
for ES-PINN and the three baselines. The table reports the physical CCT error
against the ODE hard boundary; the smooth-reference error, the smooth-to-hard
bias and a trajectory-sampling convergence check of the reference are saved
as diagnostics. The coarse 10 ms dense ODE maps written by
:class:`es_pinns.experiments.benchmark_tables.RestoreBenchmark` only locate
the first crossing cell of each root.
"""

from __future__ import annotations

import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from es_pinns.config import load_config
from es_pinns.experiments import benchmark as protocol
from es_pinns.runs import load_run_model, seed_runs
from es_pinns.stability import HighResolutionModelMargin

SETUP = "case30_restore"
REFERENCE_VERSION = "highres_physical_cct"
ANGLE_THRESHOLD_RAD = np.pi

METHOD_SPECS = {
    "vanilla": {"label": "Vanilla", "method": "vanilla_pinn"},
    "xpinn": {"label": "XPINN", "method": "xpinn"},
    "deeponet": {"label": "PI-DeepONet", "method": "pi_deeponet"},
    "ours": {"label": "ES-PINN", "method": "es_pinn"},
}
METHOD_ORDER = ["vanilla", "xpinn", "deeponet", "ours"]
SUMMARY_METRICS = [
    "physical_cct_mae_ms", "physical_cct_p95_ms", "physical_cct_max_ms",
    "surrogate_smooth_mae_ms", "surrogate_smooth_p95_ms", "surrogate_smooth_max_ms",
]
REFERENCE_FIELDS = ["fault_type", "fault_loc", "t_fault", "t_total", "clearing_strategy",
                    "line_fault_lambda"]


def _error_summary(cct_pred, cct_ref):
    """CCT error over severities where both boundaries are finite."""
    stats = protocol.cct_error_stats(cct_pred, cct_ref)
    stats.pop("coverage")
    return stats


def _abs_ms(a, b):
    return 1000.0 * abs(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan


def _mean_std(mean, std, decimals=2):
    if not np.isfinite(mean):
        return "--"
    return f"{mean:.{decimals}f} $\\pm$ {std:.{decimals}f}"


class HighResolutionCCT:
    """Root-refined ODE and learned CCTs on the held-out severities."""

    def __init__(self, runs_root, output_dir, coarse_cache_dir, *, seeds=range(5)):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seeds = {int(seed) for seed in seeds}
        self.config = load_config(SETUP)
        self.runs = {
            key: list(seed_runs(runs_root, SETUP, METHOD_SPECS[key]["method"], self.seeds).values())
            for key in METHOD_ORDER
        }
        self._load_coarse_maps(Path(coarse_cache_dir))

        # The training severities come from an ES-PINN run of the benchmark.
        model, self.system, self.cfg, _, _, _ = self._load("ours", self.runs["ours"][0])
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.alpha_eval = protocol.heldout_severities(self.alpha_grid, self.cfg.alphas)
        if len(self.alpha_eval) == 0:
            raise RuntimeError("No held-out severity rows.")

    def run_table(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"method": METHOD_SPECS[k]["label"], "seed": int(p.name[4:]), "run_dir": str(p)}
            for k in METHOD_ORDER for p in self.runs[k]
        ])

    def _load(self, method_key, run_dir):
        model, system, cfg, checkpoint = load_run_model(run_dir, METHOD_SPECS[method_key]["method"],
                                                        self.config)
        return (model, system, cfg, np.asarray(cfg.alphas, float), np.asarray(cfg.t_clears, float),
                checkpoint)

    def _load_coarse_maps(self, cache_dir):
        """Coarse hard and smooth ODE margin maps of the dense grid."""
        name = (f"case30_restore_ode_dense101_a{len(protocol.DENSE_ALPHA_GRID)}"
                f"_tc{len(protocol.DENSE_T_CLEAR_GRID)}.npz")
        candidates = sorted(cache_dir.glob(name)) or sorted(cache_dir.glob("case30_restore_ode_dense101_*.npz"))
        if not candidates:
            raise FileNotFoundError(
                "The dense ODE cache is required for coarse bracketing. "
                f"Expected it under {cache_dir}. Run evaluation/benchmark.ipynb first.")
        with np.load(candidates[-1]) as data:
            pairs = np.asarray(data["pairs"], dtype=float)
            delta = np.asarray(data["delta_raw"], dtype=float)
            smooth = np.asarray(data["margin"], dtype=float)
        self.alpha_grid = np.unique(np.round(pairs[:, 0], 12))
        self.tc_grid = np.unique(np.round(pairs[:, 1], 12))
        if (len(self.alpha_grid) != len(protocol.DENSE_ALPHA_GRID)
                or len(self.tc_grid) != len(protocol.DENSE_T_CLEAR_GRID)):
            raise ValueError(f"Unexpected cache grid {len(self.alpha_grid)} x {len(self.tc_grid)}")
        frame = pd.DataFrame({
            "alpha": np.round(pairs[:, 0], 12),
            "t_clear": np.round(pairs[:, 1], 12),
            "smooth": smooth,
            "hard": np.max(np.max(delta, axis=2) - np.min(delta, axis=2), axis=1) - ANGLE_THRESHOLD_RAD,
        })
        self.coarse_smooth, self.coarse_hard = (
            frame.pivot(index="alpha", columns="t_clear", values=column)
            .reindex(index=self.alpha_grid, columns=self.tc_grid).to_numpy()
            for column in ("smooth", "hard")
        )

    def _ode_cct(self, alpha, h_t, smooth=True):
        index = int(np.where(np.isclose(self.alpha_grid, alpha))[0][0])
        return protocol.reference_cct(
            self.system, self.cfg, alpha, self.tc_grid, self.coarse_hard[index],
            self.coarse_smooth[index] if smooth else None, h_t=h_t)

    # -- reference -------------------------------------------------------------

    def ode_reference(self, *, force=False) -> pd.DataFrame:
        """1 ms root-refined ODE hard and smooth CCT per held-out severity."""
        path = self.output_dir / "case30_restore_highres_ode_reference.csv"
        if path.exists() and not force:
            saved = pd.read_csv(path)
            if (len(saved) == len(self.alpha_eval)
                    and set(np.round(saved["alpha"], 12)) == set(np.round(self.alpha_eval, 12))
                    and np.allclose(saved["ht_ref_s"], protocol.HT_REF_S)
                    and saved["reference_version"].eq(REFERENCE_VERSION).all()):
                print(f"[RESUME] Loaded {path}")
                self.reference = saved
                return saved
        rows = []
        start = time.perf_counter()
        for index, alpha in enumerate(self.alpha_eval, 1):
            ref = self._ode_cct(alpha, protocol.HT_REF_S)
            hard, smooth = ref["hard_cct_s"], ref["smooth_cct_s"]
            rows.append({
                "reference_version": REFERENCE_VERSION,
                "alpha": float(alpha),
                "ht_ref_s": protocol.HT_REF_S,
                "ode_hard_cct_s": hard,
                "ode_smooth_cct_s": smooth,
                "smooth_to_hard_abs_ms": _abs_ms(smooth, hard),
                "hard_status": ref["hard_status"],
                "smooth_status": ref["smooth_status"],
                "hard_bracket_lo_s": ref["hard_bracket_lo_s"],
                "hard_bracket_hi_s": ref["hard_bracket_hi_s"],
                "smooth_bracket_lo_s": ref["smooth_bracket_lo_s"],
                "smooth_bracket_hi_s": ref["smooth_bracket_hi_s"],
                "n_post_solves": ref["n_post_solves"],
            })
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"[ODE-REF] {index}/{len(self.alpha_eval)} alpha={alpha:.3f} "
                  f"hard={hard:.6f} smooth={smooth:.6f} elapsed={time.perf_counter() - start:.1f}s")
        self.reference = pd.DataFrame(rows)
        return self.reference

    # -- models ----------------------------------------------------------------

    def _saved_coarse_model_map(self, run_dir):
        path = run_dir / "report" / "eval_dense101_cases.csv"
        if not path.exists():
            return None
        frame = pd.read_csv(path)
        if not {"alpha", "t_clear", "model_margin"}.issubset(frame.columns):
            return None
        frame = frame.copy()
        frame["alpha_key"] = np.round(pd.to_numeric(frame["alpha"], errors="coerce"), 12)
        frame["t_clear_key"] = np.round(pd.to_numeric(frame["t_clear"], errors="coerce"), 12)
        frame["model_margin"] = pd.to_numeric(frame["model_margin"], errors="coerce")
        matrix = frame.pivot_table(index="alpha_key", columns="t_clear_key", values="model_margin",
                                   aggfunc="first").reindex(
            index=np.round(self.alpha_grid, 12), columns=np.round(self.tc_grid, 12)).to_numpy(dtype=float)
        if matrix.shape != (len(self.alpha_grid), len(self.tc_grid)):
            warnings.warn(f"Ignoring incomplete coarse cache: {path}")
            return None
        if not np.all(np.isfinite(matrix)):
            n_missing = int(np.size(matrix) - np.isfinite(matrix).sum())
            warnings.warn(f"Ignoring coarse cache with {n_missing} missing values: {path}")
            return None
        return matrix

    def model_ccts(self, *, force=False) -> pd.DataFrame:
        """Root-refined learned CCT of every run at every held-out severity (resumable)."""
        path = self.output_dir / "case30_restore_highres_model_cct_per_alpha.csv"
        resume_columns = ["reference_version", "ht_ref_s", "method_key", "seed", "alpha"]
        existing = pd.DataFrame(columns=resume_columns)
        if path.exists() and not force:
            try:
                loaded = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                loaded = pd.DataFrame()
            if set(resume_columns).issubset(loaded.columns):
                existing = loaded[loaded["reference_version"].eq(REFERENCE_VERSION)
                                  & np.isclose(loaded["ht_ref_s"], protocol.HT_REF_S)].copy()
            elif not loaded.empty:
                warnings.warn(f"Ignoring incompatible resume file: {path}")

        all_rows = existing.to_dict("records")
        lookup = self.reference.set_index(np.round(self.reference["alpha"].to_numpy(), 12))
        for method_key in METHOD_ORDER:
            for run_dir in self.runs[method_key]:
                seed = int(run_dir.name[4:])
                label = METHOD_SPECS[method_key]["label"]
                done = existing[existing["method_key"].eq(method_key) & existing["seed"].eq(seed)]
                if (not force and len(done) == len(self.alpha_eval)
                        and set(np.round(done["alpha"], 12)) == set(np.round(self.alpha_eval, 12))):
                    print(f"[RESUME] {label} seed {seed}")
                    continue
                # Remove incomplete rows of this run before recomputing it.
                all_rows = [row for row in all_rows
                            if not (row.get("method_key") == method_key and int(row.get("seed", -1)) == seed)]
                model, _, cfg, _, _, checkpoint = self._load(method_key, run_dir)
                if not all(getattr(cfg, f) == getattr(self.cfg, f) for f in REFERENCE_FIELDS):
                    raise RuntimeError(f"Reference configuration mismatch in {run_dir}")
                coarse = self._saved_coarse_model_map(run_dir)
                start = time.perf_counter()
                for index, alpha in enumerate(self.alpha_eval, 1):
                    if coarse is None:
                        # Fallback only when a run has no saved dense evaluation.
                        evaluator = HighResolutionModelMargin(model=model, cfg=cfg, alpha=alpha, h_t=0.01)
                        coarse_row = np.asarray([evaluator.smooth(tc) for tc in self.tc_grid], dtype=float)
                    else:
                        coarse_row = coarse[int(np.where(np.isclose(self.alpha_grid, alpha))[0][0])]
                    learned = protocol.learned_cct(model, cfg, alpha, self.tc_grid, coarse_row)
                    model_cct = learned["cct_s"]
                    ref = lookup.loc[round(float(alpha), 12)]
                    ode_hard, ode_smooth = float(ref["ode_hard_cct_s"]), float(ref["ode_smooth_cct_s"])
                    all_rows.append({
                        "reference_version": REFERENCE_VERSION,
                        "method_key": method_key,
                        "method": label,
                        "seed": seed,
                        "alpha": float(alpha),
                        "ht_ref_s": protocol.HT_REF_S,
                        "checkpoint": checkpoint.name,
                        "run_dir": str(run_dir),
                        "model_smooth_cct_s": model_cct,
                        "ode_smooth_cct_s": ode_smooth,
                        "ode_hard_cct_s": ode_hard,
                        "surrogate_smooth_abs_ms": _abs_ms(model_cct, ode_smooth),
                        "physical_cct_abs_ms": _abs_ms(model_cct, ode_hard),
                        "status": learned["status"],
                        "bracket_lo_s": learned["bracket_lo_s"],
                        "bracket_hi_s": learned["bracket_hi_s"],
                        "n_model_predictions": learned["n_predictions"],
                    })
                    print(f"[MODEL] {label} seed={seed} {index}/{len(self.alpha_eval)} alpha={alpha:.3f} "
                          f"physical_err={all_rows[-1]['physical_cct_abs_ms']:.3f} ms "
                          f"elapsed={time.perf_counter() - start:.1f}s")
                pd.DataFrame(all_rows).to_csv(path, index=False)
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        results = pd.DataFrame(all_rows).sort_values(["method_key", "seed", "alpha"]).reset_index(drop=True)
        results.to_csv(path, index=False)
        self.model_results = results
        return results

    # -- tables ----------------------------------------------------------------

    def tables(self) -> dict:
        """Per-seed and per-method CCT errors, the smooth-to-hard bias and the paper table."""
        seed_rows = []
        for (method_key, method, seed), group in self.model_results.groupby(
                ["method_key", "method", "seed"], sort=False):
            physical = _error_summary(group["model_smooth_cct_s"], group["ode_hard_cct_s"])
            surrogate = _error_summary(group["model_smooth_cct_s"], group["ode_smooth_cct_s"])
            seed_rows.append({
                "method_key": method_key, "method": method, "seed": int(seed),
                "physical_cct_mae_ms": physical["mae_ms"],
                "physical_cct_p95_ms": physical["p95_ms"],
                "physical_cct_max_ms": physical["max_ms"],
                "physical_n_valid": physical["n_valid"],
                "surrogate_smooth_mae_ms": surrogate["mae_ms"],
                "surrogate_smooth_p95_ms": surrogate["p95_ms"],
                "surrogate_smooth_max_ms": surrogate["max_ms"],
                "surrogate_n_valid": surrogate["n_valid"],
            })
        by_seed = pd.DataFrame(seed_rows)
        by_seed.to_csv(self.output_dir / "case30_restore_highres_cct_seed_summary.csv", index=False)

        rows = []
        for method, group in by_seed.groupby("method", sort=False):
            row = {"method": method, "n_seeds": len(group)}
            for column in SUMMARY_METRICS:
                values = pd.to_numeric(group[column], errors="coerce")
                row[f"{column}_mean"] = float(values.mean())
                row[f"{column}_std"] = float(values.std(ddof=1))
            row["physical_n_valid_per_seed"] = int(group["physical_n_valid"].min())
            rows.append(row)
        order = {METHOD_SPECS[key]["label"]: i for i, key in enumerate(METHOD_ORDER)}
        summary = pd.DataFrame(rows)
        summary["_order"] = summary["method"].map(order)
        summary = summary.sort_values("_order").drop(columns="_order").reset_index(drop=True)
        summary.to_csv(self.output_dir / "case30_restore_highres_cct_summary.csv", index=False)

        bias = pd.DataFrame([{
            "comparison": "High-resolution ODE smooth CCT vs ODE hard CCT",
            **_error_summary(self.reference["ode_smooth_cct_s"], self.reference["ode_hard_cct_s"]),
            "ht_ref_s": protocol.HT_REF_S,
            "beta": protocol.SMOOTH_BETA,
            "smooth_abs_eps": protocol.SMOOTH_ABS_EPS,
            "root_xtol_s": protocol.ROOT_XTOL_S,
        }])
        bias.to_csv(self.output_dir / "case30_restore_highres_smooth_hard_bias.csv", index=False)

        paper = pd.DataFrame({
            "Method": summary["method"],
            "Physical CCT MAE (ms)": [_mean_std(m, s) for m, s in zip(
                summary["physical_cct_mae_ms_mean"], summary["physical_cct_mae_ms_std"])],
            "Physical CCT P95 err. (ms)": [_mean_std(m, s) for m, s in zip(
                summary["physical_cct_p95_ms_mean"], summary["physical_cct_p95_ms_std"])],
        })
        paper.to_csv(self.output_dir / "case30_restore_highres_physical_cct_paper.csv", index=False)
        paper.to_latex(
            self.output_dir / "case30_restore_highres_physical_cct_paper.tex",
            index=False, escape=False, column_format="lcc",
            caption=("Physical CCT accuracy against independently root-refined, "
                     "high-resolution ODE hard-margin boundaries. Values are mean "
                     "$\\pm$ standard deviation over five seeds."),
            label="tab:case30_restore_highres_physical_cct",
        )
        return dict(by_seed=by_seed, summary=summary, bias=bias, paper=paper)

    def time_convergence(self, ht_values=(2.0e-3, 5.0e-4), alpha_stride=1) -> pd.DataFrame:
        """Change of the ODE hard CCT when the 1 ms trajectory sampling is replaced by ``ht_values``."""
        path = self.output_dir / "case30_restore_highres_time_convergence.csv"
        alphas = self.alpha_eval[::alpha_stride]
        lookup = self.reference.set_index(np.round(self.reference["alpha"].to_numpy(), 12))
        rows = []
        start = time.perf_counter()
        for ht in ht_values:
            for index, alpha in enumerate(alphas, 1):
                ref = self._ode_cct(alpha, ht, smooth=False)
                cct = ref["hard_cct_s"]
                ref_cct = float(lookup.loc[round(float(alpha), 12), "ode_hard_cct_s"])
                rows.append({
                    "reference_version": REFERENCE_VERSION,
                    "alpha": float(alpha),
                    "ht_test_s": float(ht),
                    "ht_reference_s": protocol.HT_REF_S,
                    "hard_cct_test_s": cct,
                    "hard_cct_reference_s": ref_cct,
                    "abs_difference_ms": _abs_ms(cct, ref_cct),
                    "status": ref["hard_status"],
                    "bracket_lo_s": ref["hard_bracket_lo_s"],
                    "bracket_hi_s": ref["hard_bracket_hi_s"],
                    "n_post_solves": ref["n_post_solves"],
                })
                pd.DataFrame(rows).to_csv(path, index=False)
                print(f"[CONVERGENCE] ht={1000.0 * ht:.1f} ms {index}/{len(alphas)} alpha={alpha:.3f} "
                      f"difference={rows[-1]['abs_difference_ms']:.4f} ms "
                      f"elapsed={time.perf_counter() - start:.1f}s")
        summary = (
            pd.DataFrame(rows).groupby("ht_test_s")["abs_difference_ms"]
            .agg(["mean", lambda x: np.quantile(x.dropna(), 0.95), "max", "count"])
            .reset_index()
            .rename(columns={"mean": "mae_ms", "<lambda_0>": "p95_ms", "max": "max_ms", "count": "n_alpha"})
        )
        summary.to_csv(self.output_dir / "case30_restore_highres_time_convergence_summary.csv", index=False)
        return summary
