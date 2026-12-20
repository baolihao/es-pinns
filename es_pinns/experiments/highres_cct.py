"""Root-refined physical CCT of the IEEE 30-bus restore benchmark (Table 1 CCT column).

For the held-out severities of the dense grid it computes an independently
root-refined 1 ms reduced-ODE hard-margin CCT, the corresponding ODE
smooth-margin CCT, and each model's root-refined learned smooth-margin CCT,
for ES-PINN, the three neural baselines and the bilinear interpolation
baseline. The table reports the physical CCT error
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

from es_pinns.config import fault_config, load_config, system_path
from es_pinns.experiments import benchmark as protocol
from es_pinns.runs import (
    cache_record, checkpoint_identity, identity_digest, load_run_model, read_resume_csv, resumable_rows,
    seed_runs, setup_identity,
)
from es_pinns.stability import HighResolutionModelMargin
from es_pinns.system import PowerSystem

SETUP = "case30_restore"
REFERENCE_VERSION = "highres_physical_cct"
ANGLE_THRESHOLD_RAD = np.pi

METHOD_SPECS = {
    "bilinear": {"label": "Bilinear", "method": "bilinear"},
    "vanilla": {"label": "Vanilla", "method": "vanilla_pinn"},
    "xpinn": {"label": "XPINN", "method": "xpinn"},
    "deeponet": {"label": "PI-DeepONet", "method": "pi_deeponet"},
    "ours": {"label": "ES-PINN", "method": "es_pinn"},
}
METHOD_ORDER = ["bilinear", "vanilla", "xpinn", "deeponet", "ours"]
DETERMINISTIC = {"bilinear"}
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
    if not np.isfinite(std):   # a single deterministic evaluation
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} $\\pm$ {std:.{decimals}f}"


class HighResolutionCCT:
    """Root-refined ODE and learned CCTs on the held-out severities."""

    def __init__(self, runs_root, output_dir, coarse_cache_dir, *, seeds=range(5),
                 include_bilinear=True, methods=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seeds = {int(seed) for seed in seeds}
        self.config = load_config(SETUP)
        self.runs_root = Path(runs_root)
        from es_pinns.experiments.benchmark_tables import select_methods

        self.methods = select_methods(methods, include_bilinear)
        self.runs = {
            # The bilinear baseline has no checkpoint; it shares the evaluation
            # caches written by the benchmark collector under runs/.
            key: ([self.runs_root / SETUP / "bilinear" / "seed0"] if key in DETERMINISTIC else
                  list(seed_runs(runs_root, SETUP, METHOD_SPECS[key]["method"], self.seeds).values()))
            for key in self.methods
        }
        self._load_coarse_maps(Path(coarse_cache_dir))

        self.system, self.cfg = PowerSystem(system_path(self.config)), fault_config(self.config)
        self.alpha_eval = protocol.heldout_severities(self.alpha_grid, self.cfg.alphas)
        if len(self.alpha_eval) == 0:
            raise RuntimeError("No held-out severity rows.")

    def run_table(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"method": METHOD_SPECS[k]["label"], "seed": int(p.name[4:]), "run_dir": str(p)}
            for k in self.methods for p in self.runs[k]
        ])

    def _load(self, method_key, run_dir):
        if method_key in DETERMINISTIC:
            from es_pinns.experiments.benchmark_tables import load_bilinear

            model, system, cfg = load_bilinear(self.runs_root, self.config)
            return (model, system, cfg, np.asarray(cfg.alphas, float), np.asarray(cfg.t_clears, float),
                    Path("-"))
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

    def _protocol(self):
        return dict(h_t=protocol.HT_REF_S, ode=(protocol.ODE_RTOL, protocol.ODE_ATOL),
                    root=(protocol.ROOT_XTOL_S, protocol.ROOT_RTOL),
                    smooth=(protocol.SMOOTH_BETA, protocol.SMOOTH_ABS_EPS), tc_grid=self.tc_grid)

    def ode_reference(self, *, force=False) -> pd.DataFrame:
        """1 ms root-refined ODE hard and smooth CCT per held-out severity.

        Rows are saved one severity at a time and reused only while the
        system, scenario, coarse brackets and protocol are unchanged.
        """
        path = self.output_dir / "case30_restore_highres_ode_reference.csv"
        self.reference_identity = identity_digest(
            version=REFERENCE_VERSION, setup=setup_identity(self.system, self.cfg),
            coarse_hard=self.coarse_hard, coarse_smooth=self.coarse_smooth, **self._protocol())
        keys = {(round(float(a), 12),): self.reference_identity for a in self.alpha_eval}
        existing = read_resume_csv(path) if not force else pd.DataFrame()
        if not existing.empty and "alpha" in existing:
            existing = existing.assign(alpha_key=np.round(existing["alpha"], 12))
        rows = resumable_rows(existing, keys, ["alpha_key"]).drop(columns="alpha_key", errors="ignore")
        rows = rows.to_dict("records")
        done = {round(float(row["alpha"]), 12) for row in rows}
        if done:
            print(f"[RESUME] {len(done)}/{len(self.alpha_eval)} severities from {path}")
        start = time.perf_counter()
        for index, alpha in enumerate(self.alpha_eval, 1):
            if round(float(alpha), 12) in done:
                continue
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
                "identity": self.reference_identity,
            })
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"[ODE-REF] {index}/{len(self.alpha_eval)} alpha={alpha:.3f} "
                  f"hard={hard:.6f} smooth={smooth:.6f} elapsed={time.perf_counter() - start:.1f}s")
        reference = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
        reference.to_csv(path, index=False)
        self.reference = reference
        return reference

    # -- models ----------------------------------------------------------------

    def _saved_coarse_model_map(self, run_dir, model_id):
        """Margin map of the benchmark collector, if it was computed for this model."""
        path = run_dir / "report" / "eval_dense101_cases.csv"
        if not path.exists():
            return None
        if cache_record(path).get("model") != model_id:
            warnings.warn(f"Ignoring coarse map computed for another model: {path}")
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

    def _model_identity(self, method_key, run_dir):
        if method_key in DETERMINISTIC:
            from es_pinns.experiments.benchmark_tables import bilinear_identity

            return bilinear_identity(self.runs_root, self.config)
        return checkpoint_identity(run_dir, METHOD_SPECS[method_key]["method"])

    def _run_identity(self, method_key, run_dir):
        return identity_digest(model=self._model_identity(method_key, run_dir),
                               reference=self.reference_identity, **self._protocol())

    def model_ccts(self, *, force=False) -> pd.DataFrame:
        """Root-refined learned CCT of every selected run at every held-out severity.

        A run's saved rows are reused only if they cover every severity and
        were computed from the same checkpoint and ODE reference. Rows of runs
        that are no longer selected are left out of the results.
        """
        path = self.output_dir / "case30_restore_highres_model_cct_per_alpha.csv"
        current = {(key, int(run_dir.name[4:])): self._run_identity(key, run_dir)
                   for key in self.methods for run_dir in self.runs[key]}
        existing = read_resume_csv(path) if not force else pd.DataFrame()
        if not existing.empty and "alpha" in existing:
            existing = existing[np.isin(np.round(existing["alpha"], 12), np.round(self.alpha_eval, 12))]
        saved = resumable_rows(existing, current, ["method_key", "seed"])

        lookup = self.reference.set_index(np.round(self.reference["alpha"].to_numpy(), 12))
        frames = []
        for method_key in self.methods:
            for run_dir in self.runs[method_key]:
                seed = int(run_dir.name[4:])
                label = METHOD_SPECS[method_key]["label"]
                done = saved[saved["method_key"].eq(method_key) & saved["seed"].eq(seed)] \
                    if not saved.empty else saved
                if (len(done) == len(self.alpha_eval)
                        and set(np.round(done["alpha"], 12)) == set(np.round(self.alpha_eval, 12))):
                    print(f"[RESUME] {label} seed {seed}")
                    frames.append(done)
                    continue
                model, _, cfg, _, _, checkpoint = self._load(method_key, run_dir)
                if not all(getattr(cfg, f) == getattr(self.cfg, f) for f in REFERENCE_FIELDS):
                    raise RuntimeError(f"Reference configuration mismatch in {run_dir}")
                coarse = self._saved_coarse_model_map(run_dir, self._model_identity(method_key, run_dir))
                start = time.perf_counter()
                rows = []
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
                    rows.append({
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
                        "identity": current[(method_key, seed)],
                    })
                    print(f"[MODEL] {label} seed={seed} {index}/{len(self.alpha_eval)} alpha={alpha:.3f} "
                          f"physical_err={rows[-1]['physical_cct_abs_ms']:.3f} ms "
                          f"elapsed={time.perf_counter() - start:.1f}s")
                frames.append(pd.DataFrame(rows))
                # Keep other selected runs' saved rows in the resume file.
                pd.concat([saved] + frames, ignore_index=True).drop_duplicates(
                    ["method_key", "seed", "alpha"], keep="last").to_csv(path, index=False)
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        results = (pd.concat(frames, ignore_index=True)
                   .sort_values(["method_key", "seed", "alpha"]).reset_index(drop=True))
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
