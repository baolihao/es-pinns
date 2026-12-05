import types

import torch

from es_pinns.models.espinn import ESPINN


def _make_stub_model():
    model = ESPINN.__new__(ESPINN)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.sweep_mode = True
    model.t_fault = 0.2
    model.t_clear = 1.0
    model.n_gen = 1
    model.delta0 = torch.zeros(1, 1)
    model.omega0 = torch.zeros(1, 1)
    model.alpha_unique = torch.tensor([0.0, 1.0]).numpy()
    model.tclear_unique = torch.tensor([0.5, 1.5]).numpy()
    model._ic1_delta_ng = torch.zeros(2, 1)
    model._ic1_omega_ng = torch.zeros(2, 1)
    model._ic2_delta_ng = torch.zeros(4, 1)
    model._ic2_omega_ng = torch.zeros(4, 1)

    def dnn1(self, X):
        return self.delta0.expand(X.shape[0], -1), self.omega0.expand(X.shape[0], -1)

    def dnn2(self, X, ic_d, ic_o, tbl_idx=None):
        t = X[:, 0:1]
        alpha = X[:, 1:2]
        return ic_d + alpha + 2.0 * t, ic_o - alpha - 2.0 * t

    def dnn3(self, X, ic_d, ic_o):
        elapsed = X[:, 0:1] - X[:, 2:3]
        return ic_d + 3.0 * elapsed, ic_o - 3.0 * elapsed

    model._dnn1_raw = types.MethodType(dnn1, model)
    model._dnn2_raw = types.MethodType(dnn2, model)
    model._dnn3_raw = types.MethodType(dnn3, model)
    return model


def test_direct_eval_preserves_alpha_and_tclear_gradients():
    model = _make_stub_model()
    alpha = torch.tensor(0.54, requires_grad=True)
    t_clear = torch.tensor(1.0, requires_grad=True)
    X = torch.stack(
        [
            torch.tensor(1.8),
            alpha,
            t_clear,
        ]
    ).reshape(1, 3)

    delta, _ = model.NN_eval(X)
    grad_alpha, grad_tclear = torch.autograd.grad(
        delta.sum(),
        (alpha, t_clear),
    )

    assert torch.allclose(grad_alpha, torch.tensor(1.0))
    assert torch.allclose(grad_tclear, torch.tensor(-1.0))


def test_fault_on_state_is_independent_of_future_tclear_at_fixed_time():
    model = _make_stub_model()
    ic_d = torch.zeros(2, 1)
    ic_o = torch.zeros(2, 1)
    X = torch.tensor(
        [
            [0.4, 0.54, 0.8],
            [0.4, 0.54, 1.2],
        ],
        dtype=torch.float32,
    )

    delta, omega = model._dnn2_raw(X, ic_d, ic_o)

    assert torch.allclose(delta[0], delta[1])
    assert torch.allclose(omega[0], omega[1])
