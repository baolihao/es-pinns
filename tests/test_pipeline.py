"""End-to-end checks on a tiny IEEE 9-bus problem."""

import numpy as np
import pytest

from es_pinns import (
    FaultConfig, ODEDataGenerator, PowerSystem, compute_smooth_margin_sensitivity,
    run_ode_case, run_pinn_case,
)
from es_pinns.config import SYSTEM_DIR, fault_config, load_config
from es_pinns.models import build_model
from es_pinns.runs import set_seed


@pytest.fixture(scope="module")
def tiny():
    config = load_config("case9")
    config["fault"].update(alpha=[0.0, 1.0, 3], t_clear_sweep=[0.5, 1.5, 3])
    config["model"].update(d12=[8, 2], d3=[8, 2])
    config["training"].update(batch_size=64, n_colloc=[8, 16, 16])
    system = PowerSystem(SYSTEM_DIR / "case9_ieee.json")
    cfg = fault_config(config)
    X, Y, _ = ODEDataGenerator(system, cfg).generate()
    return config, system, cfg, X, Y


def test_configs_build_fault_scenarios():
    for name in ["case9", "case14", "case30", "case30_restore"]:
        cfg = fault_config(load_config(name))
        assert isinstance(cfg, FaultConfig)
        assert len(cfg.t_clears) == load_config(name)["fault"]["t_clear_sweep"][2]


def test_ode_rollout_starts_at_equilibrium(tiny):
    _, system, cfg, _, _ = tiny
    traj = run_ode_case(system, cfg, 0.5, 1.0)
    pre = traj.t < cfg.t_fault - 1e-9
    assert np.allclose(traj.delta[pre], system.delta0, atol=1e-8)


def test_untrained_model_has_exact_prefault_state(tiny, tmp_path):
    config, system, cfg, X, Y = tiny
    gen = ODEDataGenerator(system, cfg)
    X, Y, _ = gen.generate()
    gen.save(X, Y, tmp_path)
    import pickle
    params = pickle.load(open(tmp_path / f"pinn_params_{cfg.tag}.pkl", "rb"))
    set_seed(0)
    model = build_model("es_pinn", X, Y, params, system, config)
    traj = run_pinn_case(model, cfg, 0.5, 1.0)
    pre = traj.t < cfg.t_fault - 1e-9
    assert np.allclose(traj.delta[pre], system.delta0, atol=1e-6)
    out = compute_smooth_margin_sensitivity(model, cfg, alpha_grid=np.array([0.25, 0.75]),
                                            tc_grid=np.array([0.6, 1.2]), verbose=False)
    assert all(np.all(np.isfinite(a)) for a in out[2:5])
