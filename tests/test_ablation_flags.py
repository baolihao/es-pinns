import torch

from es_pinns.models.espinn import ESPINN


class _ConstantCorrection(torch.nn.Module):
    def __init__(self, output_dim):
        super().__init__()
        self.output_dim = int(output_dim)

    def forward(self, inputs):
        return torch.ones(
            (inputs.shape[0], self.output_dim),
            dtype=inputs.dtype,
            device=inputs.device,
        )


def _taylor_free_stub():
    model = ESPINN.__new__(ESPINN)
    torch.nn.Module.__init__(model)
    model.sweep_mode = True
    model.t_fault = 0.2
    model.t_max = 2.0
    model.tc_min = 0.5
    model._tc_span = 1.0
    model._span2 = 1.3
    model.a_min = 0.0
    model.a_max = 1.0
    model.n_gen = 1
    model.n_out = 2
    model.xi_delta_work = torch.ones(1)
    model.xi_omega_work = torch.ones(1)
    model._taylor_gate_scale = 0.1
    model._taylor_gate_power = 2
    model._use_taylor_terms = False
    model._soft_clearing_interface = False
    model.dnn2 = _ConstantCorrection(2)
    model.dnn3 = _ConstantCorrection(2)
    return model


def test_taylor_free_model_preserves_both_hard_event_states():
    model = _taylor_free_stub()
    ic_delta = torch.tensor([[0.3]])
    ic_omega = torch.tensor([[1.1]])

    X_fault = torch.tensor([[0.2, 0.6, 1.0]])
    delta2, omega2 = model._dnn2_raw(X_fault, ic_delta, ic_omega)

    X_clear = torch.tensor([[1.0, 0.6, 1.0]])
    delta3, omega3 = model._dnn3_raw(X_clear, delta2, omega2)

    assert torch.equal(delta2, ic_delta)
    assert torch.equal(omega2, ic_omega)
    assert torch.equal(delta3, delta2)
    assert torch.equal(omega3, omega2)


def test_state_only_hard_chain_leaves_event_derivative_learnable():
    model = _taylor_free_stub()
    model._taylor_gate_power = 1
    ic_delta = torch.tensor([[0.3]])
    ic_omega = torch.tensor([[1.1]])

    X_event = torch.tensor([[0.2, 0.6, 1.0]])
    X_after = torch.tensor([[0.2001, 0.6, 1.0]])
    delta_event, omega_event = model._dnn2_raw(
        X_event, ic_delta, ic_omega
    )
    delta_after, omega_after = model._dnn2_raw(
        X_after, ic_delta, ic_omega
    )

    assert torch.equal(delta_event, ic_delta)
    assert torch.equal(omega_event, ic_omega)
    assert ((delta_after - delta_event) / 1e-4).item() > 5.0
    assert ((omega_after - omega_event) / 1e-4).item() > 5.0


def test_soft_chain_uses_same_d3_network_for_a_free_right_limit():
    model = _taylor_free_stub()
    model._soft_clearing_interface = True
    model.dnn3 = _ConstantCorrection(2)
    ic_delta = torch.tensor([[0.3]])
    ic_omega = torch.tensor([[1.1]])
    X_clear = torch.tensor([[1.0, 0.6, 1.0]])

    delta3, omega3 = model._dnn3_raw(X_clear, ic_delta, ic_omega)

    assert torch.allclose(delta3, ic_delta + 1.0)
    assert torch.allclose(omega3, ic_omega + 1.0)


def test_no_residual_calibration_is_a_safe_zero_weight_noop():
    model = ESPINN.__new__(ESPINN)
    torch.nn.Module.__init__(model)
    model._use_physics_residual = False
    model._w_pd = 3.0
    model._w_po = 4.0

    result = model.calibrate_loss_weights(n_epochs=2, verbose=False)

    assert model._w_pd == 0.0
    assert model._w_po == 0.0
    assert result["w_pd"] == 0.0
    assert result["w_po"] == 0.0
