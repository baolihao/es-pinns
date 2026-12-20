"""Saved evaluation results are reused only for the setting they were computed in."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from es_pinns.experiments import runtime as runtime_module
from es_pinns.experiments.ablation import _attach_reference
from es_pinns.experiments.beta import EVAL_VERSION, _load_resume
from es_pinns.experiments.highres_cct import HighResolutionCCT
from es_pinns.runs import mark_cache


# -- beta sensitivity -------------------------------------------------------

def _beta_rows(alphas, identity=None):
    frame = pd.DataFrame([{"eval_version": EVAL_VERSION, "case": "case9_ieee", "alpha": a, "beta": 50,
                           "ht_ref_s": 1e-3, "cct_s": 0.7} for a in alphas])
    if identity is not None:
        frame["identity"] = identity
    return frame


@pytest.mark.parametrize("alphas", [[0.61, 0.63], [0.61]])
def test_beta_ignores_cache_without_identity(tmp_path, alphas):
    path = tmp_path / "beta.csv"
    _beta_rows(alphas).to_csv(path, index=False)      # complete or partial legacy file
    required = {"eval_version", "case", "alpha", "beta", "ht_ref_s"}
    with pytest.warns(UserWarning, match="incompatible"):
        assert _load_resume(path, required, [50], 1e-3, False).empty


def test_beta_keeps_cache_with_identity(tmp_path):
    path = tmp_path / "beta.csv"
    _beta_rows([0.61, 0.63], identity="abc").to_csv(path, index=False)
    loaded = _load_resume(path, {"eval_version", "case", "alpha", "beta", "ht_ref_s"}, [50], 1e-3, False)
    assert len(loaded) == 2 and set(loaded["identity"]) == {"abc"}


# -- ablation ---------------------------------------------------------------

def test_ablation_errors_follow_the_current_reference():
    saved = pd.DataFrame({"variant": "full", "seed": 0, "alpha": [0.505, 0.515],
                          "model_smooth_cct_s": [0.701, np.inf],
                          "ode_hard_cct_s": [0.700, np.inf], "cct_abs_error_ms": [1.0, np.nan]})
    reference = pd.DataFrame({"alpha": [0.505, 0.515], "ode_hard_cct_s": [0.710, 1.2]})
    result = _attach_reference(saved, reference)
    assert np.isclose(result["cct_abs_error_ms"].iloc[0], 9.0)
    assert result["ode_hard_cct_s"].tolist() == [0.710, 1.2]
    assert result["valid_boundary"].tolist() == [True, False]


# -- runtime ----------------------------------------------------------------

def _runtime_bench(monkeypatch, threads=1, alphas=(0.5, 0.6), checkpoint="ckpt"):
    monkeypatch.setattr(runtime_module, "setup_identity", lambda system, cfg: "setup")
    bench = runtime_module.RuntimeBenchmark.__new__(runtime_module.RuntimeBenchmark)
    bench.device, bench.cases = "cpu", ["case30_ieee"]
    bench.systems, bench.configs, bench.heads = {"case30_ieee": None}, {"case30_ieee": None}, {}
    bench.runs = {"case30_ieee": Path("runs/case30/es_pinn/seed0")}
    bench.hardware = "test cpu"
    bench.threads = {"torch": threads, "interop": 1, "cpus": threads}
    bench.checkpoint_id = {"case30_ieee": checkpoint}
    bench.alphas = {"case30_ieee": np.asarray(alphas)}
    bench.tc_grid = np.linspace(0.5, 1.5, 101)
    bench.raw_path = Path("does-not-exist") / "runtime_per_repeat.csv"
    bench.beta, bench.smooth_abs_eps, bench.root_xtol = 50.0, 1e-6, 1e-5
    bench.identity = {"case30_ieee": bench._identity("case30_ieee")}
    return bench


def test_runtime_identity_tracks_settings(monkeypatch):
    base = _runtime_bench(monkeypatch).identity["case30_ieee"]
    assert _runtime_bench(monkeypatch).identity["case30_ieee"] == base
    assert _runtime_bench(monkeypatch, threads=4).identity["case30_ieee"] != base
    assert _runtime_bench(monkeypatch, alphas=(0.5,)).identity["case30_ieee"] != base
    assert _runtime_bench(monkeypatch, checkpoint="other").identity["case30_ieee"] != base


def test_runtime_drops_timings_of_other_settings(monkeypatch):
    old = _runtime_bench(monkeypatch, threads=4)
    new = _runtime_bench(monkeypatch, threads=1)

    def row(bench, device, alpha, identity=None):
        return {"case": "case30_ieee", "method": "ES-PINN", "device": device,
                "task": "margin_based_cct", "alpha": alpha,
                "identity": bench.identity["case30_ieee"] if identity is None else identity}

    new.rows = [row(old, "CPU", 0.5), row(old, "CPU", 0.6), row(new, "CPU", 0.5),
                row(old, "CUDA", 0.5, identity="cuda-pass")]
    new._drop_stale_rows()
    assert [(r["device"], r["alpha"]) for r in new.rows] == [("CPU", 0.5), ("CUDA", 0.5)]
    assert new._completed_alphas("case30_ieee", "ES-PINN", "CPU", "margin_based_cct") == {0.5}


# -- high-resolution CCT ----------------------------------------------------

def test_highres_rejects_coarse_map_of_another_model(tmp_path):
    run_dir = tmp_path / "seed0"
    (run_dir / "report").mkdir(parents=True)
    alpha_grid, tc_grid = np.array([0.1, 0.2]), np.array([0.5, 1.0, 1.5])
    pairs = [(a, c) for a in alpha_grid for c in tc_grid]
    path = run_dir / "report" / "eval_dense101_cases.csv"
    pd.DataFrame({"alpha": [a for a, _ in pairs], "t_clear": [c for _, c in pairs],
                  "model_margin": np.arange(len(pairs), dtype=float) - 2.5}).to_csv(path, index=False)
    mark_cache(path, "cases-identity", model="checkpoint-a")

    highres = HighResolutionCCT.__new__(HighResolutionCCT)
    highres.alpha_grid, highres.tc_grid = alpha_grid, tc_grid
    assert highres._saved_coarse_model_map(run_dir, "checkpoint-a").shape == (2, 3)
    with pytest.warns(UserWarning, match="another model"):
        assert highres._saved_coarse_model_map(run_dir, "checkpoint-b") is None
    path.with_name(path.name + ".identity").unlink()              # written before identities
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert highres._saved_coarse_model_map(run_dir, "checkpoint-a") is None
