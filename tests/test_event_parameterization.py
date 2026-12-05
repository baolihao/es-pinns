import torch

from es_pinns.models.espinn import ESPINN
from es_pinns.models.espinn_moe import ESPINNMoE


def test_single_fault_d1_is_exact_x0_for_every_input():
    model = ESPINN.__new__(ESPINN)
    torch.nn.Module.__init__(model)
    model.delta0 = torch.tensor([[0.2, -0.3]], dtype=torch.float32)
    model.omega0 = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    X = torch.tensor(
        [[0.0, 0.1, 0.5], [0.2, 9.0, 1.5]], dtype=torch.float32
    )

    delta, omega = model._dnn1_raw(X)

    assert torch.equal(delta, model.delta0.expand(2, -1))
    assert torch.equal(omega, model.omega0.expand(2, -1))


def test_single_fault_d2_normalization_has_no_tclear_argument():
    model = ESPINN.__new__(ESPINN)
    torch.nn.Module.__init__(model)
    model.t_fault = 0.2
    model._span2 = 1.3
    t = torch.tensor([[0.4], [0.8]], dtype=torch.float32)

    actual = model._norm_t2_sweep(t)
    expected = 2.0 * (t - 0.2) / 1.3 - 1.0

    assert torch.allclose(actual, expected)


def test_fixed_taylor_gate_uses_physical_time_scale_only():
    model = ESPINN.__new__(ESPINN)
    torch.nn.Module.__init__(model)
    model._taylor_gate_scale = 0.1
    model._taylor_gate_power = 2
    te = torch.tensor([[0.05], [0.10]], dtype=torch.float32)

    actual = model._taylor_gate(te)
    expected = 1.0 - torch.exp(-((te / 0.1) ** 2))

    assert torch.allclose(actual, expected)


def test_constant_exact_d1_has_zero_time_derivative():
    X = torch.tensor([[0.1, 0.5], [0.2, 0.7]], requires_grad=True)
    outputs = torch.tensor([[0.2, 1.0], [0.2, 1.0]])

    single = ESPINN.__new__(ESPINN)
    torch.nn.Module.__init__(single)
    single._use_batched_vjp = True
    moe = ESPINNMoE.__new__(ESPINNMoE)
    torch.nn.Module.__init__(moe)
    moe._use_batched_vjp = True

    assert torch.equal(single._batch_grad(outputs, X), torch.zeros_like(outputs))
    assert torch.equal(moe._batch_grad(outputs, X), torch.zeros_like(outputs))


def test_moe_d2_features_are_causal_but_d3_can_use_tclear():
    model = ESPINNMoE.__new__(ESPINNMoE)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.sweep_mode = True
    model._ft_norm = {
        4: {
            "t_min": 0.0,
            "t_max": 2.0,
            "t_span": 2.0,
            "t_ic": 0.0,
            "t_fault": 0.2,
            "t_clear": 1.0,
            "span1": 0.2,
            "span2": 1.3,
            "span3": 1.0,
            "a_min": 0.0,
            "a_max": 1.0,
            "tc_min": 0.5,
            "tc_span": 1.0,
        }
    }
    X = torch.tensor(
        [[0.4, 0.5, 0.8], [0.4, 0.5, 1.2]], dtype=torch.float32
    )

    d2_features = model._norm_dual(X, 4, domain=2)
    d3_features = model._norm_dual(X, 4, domain=3)

    assert torch.allclose(d2_features[0], d2_features[1])
    assert not torch.allclose(d3_features[0], d3_features[1])
