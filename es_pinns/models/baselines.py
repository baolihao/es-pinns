"""Neural-surrogate baselines.

``VanillaPINN`` is one monolithic network over all phases, ``XPINN`` uses the
ES-PINN networks with soft event-interface penalties, and ``PIDeepONet`` is a
physics-informed DeepONet with a branch on (alpha, t_clear) and a trunk on t.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from es_pinns.models.espinn import ESPINN
from es_pinns.models.networks import DNN


class VanillaPINN(ESPINN):
    """Single-network PINN with a soft initial-condition penalty.

    One global network maps ``(t, alpha, t_clear)`` to all rotor angles and
    speeds. The three event regions are used only to select the appropriate
    swing-equation residual; there is no domain decomposition, interface loss,
    event-state inheritance, or local Taylor ansatz.
    """

    def __init__(
        self,
        *args,
        layers,
        initial_loss_weight: float = 5.0,
        initial_samples: int = 512,
        **kwargs,
    ) -> None:
        vanilla_layers = list(layers)
        if len(vanilla_layers) < 2:
            raise ValueError("layers must include input and output dimensions.")

        X_train = kwargs.get("X_train", args[0] if args else None)
        if X_train is None:
            raise ValueError("X_train is required.")
        n_in = int(X_train.shape[1])
        vanilla_layers[0] = n_in

        params = kwargs.get("params")
        if params is None:
            raise ValueError("params is required.")
        n_out = 2 * len(params["gen_buses"])
        vanilla_layers[-1] = n_out

        # Build the shared physics/data machinery with tiny placeholder
        # networks, then replace them with the single monolithic network.
        dummy_layers = [n_in, 1, n_out]
        kwargs.pop("layers_d1", None)
        kwargs.pop("layers_d2", None)
        kwargs.pop("layers_d3", None)
        kwargs.setdefault("boundary_loss_weight", 0.0)
        super().__init__(
            *args,
            layers=dummy_layers,
            layers_d1=dummy_layers,
            layers_d2=dummy_layers,
            layers_d3=dummy_layers,
            **kwargs,
        )

        self.dnn1 = DNN(vanilla_layers, use_siren=False).to(self.device)
        self.dnn2 = nn.Identity().to(self.device)
        self.dnn3 = nn.Identity().to(self.device)
        self._arch_d1 = vanilla_layers
        self._arch_d2 = []
        self._arch_d3 = []
        self._nn_p = list(self.dnn1.parameters())
        self._w_initial = float(initial_loss_weight)
        self._n_initial = int(initial_samples)
        # Vanilla/DeepONet are intentionally global non-causal baselines, so
        # their checkpoints are not subject to the structured PINN's
        # causal-D2 revision guard.
        self._requires_causal_revision = False
        self._checkpoint_revision = "vanilla-global-v1"

        self.optimizer_Adam = torch.optim.Adam(self._nn_p, lr=1e-3)
        self.optimizer_LBFGS = self._make_lbfgs()
        self._scheduler = None

        n_params = sum(p.numel() for p in self._nn_p)
        print(
            "[INFO] Vanilla baseline uses a soft initial-condition penalty and "
            "disables event-state inheritance, interface losses, boundary "
            "anchors, and the local Taylor ansatz."
        )
        print(f"[INFO] Vanilla global network={vanilla_layers} ({n_params} params, Tanh)")

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self._nn_p)

    def _set_colloc_mg_progress(self, frac):
        """Set collocation-growth progress without relying on base internals."""
        self._colloc_mg_frac = float(max(0.0, min(1.0, frac)))

    def _effective_n_colloc(self, domain):
        """Return the current domain collocation budget.

        This local implementation keeps the baseline compatible with older
        server copies of ``ESPINN`` that predate this helper.
        """
        base = (
            self.n_colloc_d1,
            self.n_colloc_d2,
            self.n_colloc_d3,
        )[domain - 1]
        if not getattr(self, "_colloc_mg_enabled", False):
            return int(base)

        final_scales = getattr(self, "_colloc_mg_final", (1.0, 1.0, 1.0))
        start = float(getattr(self, "_colloc_mg_start", 1.0))
        progress = float(getattr(self, "_colloc_mg_frac", 0.0))
        scale = start + progress * (float(final_scales[domain - 1]) - start)
        return max(1, int(round(float(base) * scale)))

    def _norm_t_global(self, t):
        span = max(self.t_max - self.t_ic, 1e-6)
        return 2.0 * (t - self.t_ic) / span - 1.0

    def _global_raw(self, X):
        t = X[:, 0:1]
        alpha = X[:, self.COL_ALPHA : self.COL_ALPHA + 1]
        inputs = [self._norm_t_global(t), self._norm_alpha(alpha)]
        if self.sweep_mode:
            tc = X[:, self.COL_TCLEAR : self.COL_TCLEAR + 1]
            inputs.append(self._norm_tclear(tc))

        out = self.dnn1(torch.cat(inputs, dim=1))
        delta = self.delta0 + out[:, : self.n_gen] * self.xi_delta_work
        omega = self.omega0 + out[:, self.n_gen : self.n_out] * self.xi_omega_work
        return delta, omega

    def _initial_losses(self):
        if self._w_initial <= 0.0 or self._n_initial <= 0:
            zero = torch.tensor(0.0, device=self.device)
            return zero, zero

        alpha = (
            torch.rand(self._n_initial, device=self.device)
            * (self.a_max - self.a_min)
            + self.a_min
        )
        time = torch.full_like(alpha, self.t_ic)
        if self.sweep_mode:
            t_clear = (
                torch.rand(self._n_initial, device=self.device)
                * (self.tc_max - self.tc_min)
                + self.tc_min
            )
            X0 = torch.stack([time, alpha, t_clear], dim=1)
        else:
            X0 = torch.stack([time, alpha], dim=1)

        delta, omega = self._global_raw(X0)
        d_err = (delta - self.delta0.expand_as(delta)) / self.xi_delta
        o_err = (omega - self.omega0.expand_as(omega)) / self.xi_omega
        return (
            self._w_initial * torch.mean(d_err**2),
            self._w_initial * torch.mean(o_err**2),
        )

    def _dnn1_raw(self, X):
        return self._global_raw(X)

    def _dnn2_raw(self, X, ic_d=None, ic_o=None, tbl_idx=None):
        return self._global_raw(X)

    def _dnn3_raw(self, X, ic_d=None, ic_o=None):
        return self._global_raw(X)

    def NN_eval(self, X, tbl_idx=None):
        return self._global_raw(X)

    def _rebuild_ic_cache_nograd(self):
        # The monolithic network has no event-state cache.
        return None

    def _set_trainable(self, dnn1=True, dnn2=True, dnn3=True):
        for parameter in self.dnn1.parameters():
            parameter.requires_grad_(dnn1 or dnn2 or dnn3)

    def _forward_domain(
        self,
        X,
        domain,
        tbl_idx=None,
        flat_idx=None,
        ic1_d=None,
        ic1_o=None,
        ic2_d=None,
        ic2_o=None,
    ):
        delta, omega = self._global_raw(X)
        batch = X.shape[0]

        if domain == 2 and self.fault_type == 3:
            alpha = X[:, self.COL_ALPHA : self.COL_ALPHA + 1]
            Pm = self._compute_Pm_fault(alpha, batch)
        else:
            Pm = self.Pm0.expand(batch, -1)

        if domain == 1 or (domain == 2 and self.fault_type in (0, 3)):
            Ymag = self.Ymag_pre.unsqueeze(0).expand(batch, -1, -1)
            Yphi = self.Yphi_pre.unsqueeze(0).expand(batch, -1, -1)
        elif domain == 2:
            Ymag, Yphi = self._interp_Y(X[:, self.COL_ALPHA])
        elif self.Ymag_post is not None:
            Ymag = self.Ymag_post.unsqueeze(0).expand(batch, -1, -1)
            Yphi = self.Yphi_post.unsqueeze(0).expand(batch, -1, -1)
        else:
            Ymag = self.Ymag_pre.unsqueeze(0).expand(batch, -1, -1)
            Yphi = self.Yphi_pre.unsqueeze(0).expand(batch, -1, -1)

        Pe = self._electrical_power_static(delta, Ymag, Yphi)
        return {"delta": delta, "omega": omega, "Pm": Pm, "Pe": Pe}

    def _compute_losses(self, X_b, Y_b, active_domains=None):
        if active_domains is None:
            active_domains = {1, 2, 3}

        t = X_b[:, self.COL_T]
        if self.sweep_mode:
            tc = X_b[:, self.COL_TCLEAR]
            masks = (
                t <= self.t_fault,
                (t > self.t_fault) & (t <= tc),
                t > tc,
            )
        else:
            masks = (
                t <= self.t_fault,
                (t > self.t_fault) & (t <= self.t_clear),
                t > self.t_clear,
            )

        zero = torch.tensor(0.0, device=self.device)
        L_dd = zero
        L_do = zero
        L_Rd = zero
        L_Ro = zero
        n_active = 0

        for domain, mask in enumerate(masks, start=1):
            if domain not in active_domains or not mask.any():
                continue

            X_sub = X_b[mask]
            fwd = self._forward_domain(X_sub, domain)
            d_err, o_err = self._data_errors(
                fwd["delta"], fwd["omega"], Y_b[mask]
            )
            L_dd = L_dd + torch.mean(d_err**2)
            L_do = L_do + torch.mean(o_err**2)

            rd_data, ro_data = self._swing_residuals_split(fwd, X_sub)
            X_colloc, _, _ = self._sample_colloc_domain(
                self._effective_n_colloc(domain), domain
            )
            fwd_colloc = self._forward_domain(X_colloc, domain)
            rd_colloc, ro_colloc = self._swing_residuals_split(
                fwd_colloc, X_colloc
            )
            L_Rd = L_Rd + 0.5 * (rd_data + rd_colloc)
            L_Ro = L_Ro + 0.5 * (ro_data + ro_colloc)
            n_active += 1

        if n_active > 1:
            L_dd = L_dd / n_active
            L_do = L_do / n_active
            L_Rd = L_Rd / n_active
            L_Ro = L_Ro / n_active

        active = {1, 2, 3} if active_domains is None else set(active_domains)
        if 1 in active:
            L_ic_d, L_ic_o = self._initial_losses()
            L_dd = L_dd + L_ic_d
            L_do = L_do + L_ic_o

        return L_dd, L_do, L_Rd, L_Ro


class XPINN(ESPINN):
    """Three domains with exact pre-fault state and soft event interfaces."""

    def __init__(
        self,
        *args,
        interface_loss_weight: float = 5.0,
        interface_samples: int = 512,
        initial_loss_weight: float = 5.0,
        initial_samples: int = 512,
        **kwargs,
    ) -> None:
        kwargs.setdefault("boundary_loss_weight", 0.0)
        super().__init__(*args, **kwargs)
        self._w_interface = float(interface_loss_weight)
        self._n_interface = int(interface_samples)
        # Kept for checkpoint/config compatibility.  D1 is now the known exact
        # equilibrium, so there is no learned initial-condition penalty.
        self._w_initial = float(initial_loss_weight)
        self._n_initial = int(initial_samples)

    def _dnn1_raw(self, X):
        """Return the exact known equilibrium before fault inception."""
        return super()._dnn1_raw(X)

    def _initial_losses(self):
        zero = torch.tensor(0.0, device=self.device)
        return zero, zero

    def _dnn2_raw(self, X, ic_d=None, ic_o=None, tbl_idx=None):
        """Independent fault-on expert; ``ic_d/ic_o`` are ignored."""
        t = X[:, 0:1]
        a = X[:, 1:2]
        if not self.sweep_mode:
            inp = torch.cat([self._norm_t2(t), self._norm_alpha(a)], dim=1)
        else:
            inp = torch.cat(
                [
                    self._norm_t2_sweep(t),
                    self._norm_alpha(a),
                ],
                dim=1,
            )
        o = self.dnn2(inp)
        delta = self.delta0 + o[:, : self.n_gen] * self.xi_delta_work
        omega = self.omega0 + o[:, self.n_gen : self.n_out] * self.xi_omega_work
        return delta, omega

    def _dnn3_raw(self, X, ic_d=None, ic_o=None):
        """Independent post-clearing expert; ``ic_d/ic_o`` are ignored."""
        t = X[:, 0:1]
        a = X[:, 1:2]
        if not self.sweep_mode:
            inp = torch.cat([self._norm_t3(t), self._norm_alpha(a)], dim=1)
        else:
            tc = X[:, 2:3]
            inp = torch.cat(
                [
                    self._norm_t3_sweep(t, tc),
                    self._norm_alpha(a),
                    self._norm_tclear(tc),
                ],
                dim=1,
            )
        o = self.dnn3(inp)
        delta = self.delta0 + o[:, : self.n_gen] * self.xi_delta_work
        omega = self.omega0 + o[:, self.n_gen : self.n_out] * self.xi_omega_work
        return delta, omega

    def _sample_interface_inputs(self, n: int):
        ar = torch.rand(n, device=self.device) * (self.a_max - self.a_min) + self.a_min
        if self.sweep_mode:
            tc = torch.rand(n, device=self.device) * (self.tc_max - self.tc_min) + self.tc_min
            X_fault = torch.stack(
                [
                    torch.full_like(ar, self.t_fault),
                    ar,
                    tc,
                ],
                dim=1,
            )
            X_clear = torch.stack([tc, ar, tc], dim=1)
        else:
            X_fault = torch.stack(
                [
                    torch.full_like(ar, self.t_fault),
                    ar,
                ],
                dim=1,
            )
            X_clear = torch.stack(
                [
                    torch.full_like(ar, self.t_clear),
                    ar,
                ],
                dim=1,
            )
        return X_fault, X_clear

    def _interface_error(self, d_left, o_left, d_right, o_right):
        d_err = (d_left - d_right) / self.xi_delta
        o_err = (o_left - o_right) / self.xi_omega
        return torch.mean(d_err**2), torch.mean(o_err**2)

    def _interface_losses(self, active_domains):
        if self._w_interface <= 0.0 or self._n_interface <= 0:
            z = torch.tensor(0.0, device=self.device)
            return z, z

        active = {1, 2, 3} if active_domains is None else set(active_domains)
        X_fault, X_clear = self._sample_interface_inputs(self._n_interface)

        Ld = torch.tensor(0.0, device=self.device)
        Lo = torch.tensor(0.0, device=self.device)
        n_terms = 0

        if 2 in active:
            d1, o1 = self._dnn1_raw(X_fault)
            d2, o2 = self._dnn2_raw(X_fault)
            d_loss, o_loss = self._interface_error(d1, o1, d2, o2)
            Ld = Ld + d_loss
            Lo = Lo + o_loss
            n_terms += 1

        if 3 in active:
            d2, o2 = self._dnn2_raw(X_clear)
            d3, o3 = self._dnn3_raw(X_clear)
            d_loss, o_loss = self._interface_error(d2, o2, d3, o3)
            Ld = Ld + d_loss
            Lo = Lo + o_loss
            n_terms += 1

        if n_terms == 0:
            z = torch.tensor(0.0, device=self.device)
            return z, z
        return self._w_interface * Ld / n_terms, self._w_interface * Lo / n_terms

    def _compute_losses(self, X_b, Y_b, active_domains=None):
        L_dd, L_do, L_Rd, L_Ro = super()._compute_losses(
            X_b, Y_b, active_domains=active_domains
        )
        active = {1, 2, 3} if active_domains is None else set(active_domains)
        if 1 in active:
            L_ic_d, L_ic_o = self._initial_losses()
            L_dd = L_dd + L_ic_d
            L_do = L_do + L_ic_o
        L_if_d, L_if_o = self._interface_losses(active_domains)
        return L_dd + L_if_d, L_do + L_if_o, L_Rd, L_Ro


def _tanh_mlp(input_dim: int, hidden_layers: Iterable[int], output_dim: int) -> nn.Sequential:
    dims = [int(input_dim), *[int(v) for v in hidden_layers], int(output_dim)]
    modules: list[nn.Module] = []
    for index, (n_in, n_out) in enumerate(zip(dims[:-1], dims[1:])):
        linear = nn.Linear(n_in, n_out)
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        modules.append(linear)
        if index < len(dims) - 2:
            modules.append(nn.Tanh())
    return nn.Sequential(*modules)


class DeepONetCore(nn.Module):
    """Multi-output DeepONet with product fusion."""

    def __init__(
        self,
        branch_input_dim: int,
        trunk_input_dim: int,
        output_dim: int,
        *,
        branch_hidden: Iterable[int],
        trunk_hidden: Iterable[int],
        latent_dim: int,
    ) -> None:
        super().__init__()
        self.branch_input_dim = int(branch_input_dim)
        self.trunk_input_dim = int(trunk_input_dim)
        self.output_dim = int(output_dim)
        self.branch_hidden = tuple(int(v) for v in branch_hidden)
        self.trunk_hidden = tuple(int(v) for v in trunk_hidden)
        self.latent_dim = int(latent_dim)

        self.branch = _tanh_mlp(
            self.branch_input_dim, self.branch_hidden, self.latent_dim
        )
        self.trunk = _tanh_mlp(
            self.trunk_input_dim, self.trunk_hidden, self.latent_dim
        )
        self.readout = nn.Linear(self.latent_dim, self.output_dim)
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(
        self,
        branch_input: torch.Tensor,
        trunk_input: torch.Tensor,
    ) -> torch.Tensor:
        if branch_input.ndim != 2 or branch_input.shape[1] != self.branch_input_dim:
            raise ValueError(
                "branch_input must have shape "
                f"(batch, {self.branch_input_dim})."
            )
        if trunk_input.ndim != 2 or trunk_input.shape[1] != self.trunk_input_dim:
            raise ValueError(
                "trunk_input must have shape "
                f"(batch, {self.trunk_input_dim})."
            )
        if branch_input.shape[0] != trunk_input.shape[0]:
            raise ValueError("branch_input and trunk_input must share a batch size.")
        return self.readout(self.branch(branch_input) * self.trunk(trunk_input))


class PIDeepONet(VanillaPINN):
    """PI-DeepONet aligned with the Case-30 restore baseline protocol."""

    def __init__(
        self,
        *args,
        branch_hidden: Iterable[int] = (129, 129, 129, 129),
        trunk_hidden: Iterable[int] = (129, 129, 129, 129),
        latent_dim: int = 129,
        **kwargs,
    ) -> None:
        X_train = kwargs.get("X_train", args[0] if args else None)
        params = kwargs.get("params")
        if X_train is None or params is None:
            raise ValueError("X_train and params are required.")
        if np.asarray(X_train).shape[1] < 3:
            raise ValueError(
                "PIDeepONet requires "
                "(t, alpha, t_clear) training inputs."
            )

        branch_hidden = tuple(int(v) for v in branch_hidden)
        trunk_hidden = tuple(int(v) for v in trunk_hidden)
        latent_dim = int(latent_dim)
        n_out = 2 * len(params["gen_buses"])

        # VanillaPINN supplies the matched data/physics losses, soft
        # initial penalty, collocation sampler, and checkpoint machinery.
        kwargs["layers"] = [int(np.asarray(X_train).shape[1]), 1, n_out]
        super().__init__(*args, **kwargs)

        self.branch_hidden = branch_hidden
        self.trunk_hidden = trunk_hidden
        self.latent_dim = latent_dim
        self.dnn1 = DeepONetCore(
            branch_input_dim=2,
            trunk_input_dim=1,
            output_dim=self.n_out,
            branch_hidden=branch_hidden,
            trunk_hidden=trunk_hidden,
            latent_dim=latent_dim,
        ).to(self.device)
        self.dnn2 = nn.Identity().to(self.device)
        self.dnn3 = nn.Identity().to(self.device)

        self._arch_d1 = [
            "pi_deeponet",
            2,
            *branch_hidden,
            latent_dim,
            1,
            *trunk_hidden,
            latent_dim,
            self.n_out,
        ]
        self._arch_d2 = []
        self._arch_d3 = []
        self._nn_p = list(self.dnn1.parameters())
        self.optimizer_Adam = torch.optim.Adam(self._nn_p, lr=1e-3)
        self.optimizer_LBFGS = self._make_lbfgs()
        self._scheduler = None

        print(
            "[INFO] PI-DeepONet branch="
            f"[2, {', '.join(map(str, branch_hidden))}, {latent_dim}] "
            "trunk="
            f"[1, {', '.join(map(str, trunk_hidden))}, {latent_dim}] "
            f"params={self.n_parameters:,}"
        )

    def _global_raw(self, X: torch.Tensor):
        t = self._norm_t_global(X[:, self.COL_T : self.COL_T + 1])
        alpha = self._norm_alpha(
            X[:, self.COL_ALPHA : self.COL_ALPHA + 1]
        )
        t_clear = self._norm_tclear(
            X[:, self.COL_TCLEAR : self.COL_TCLEAR + 1]
        )
        raw = self.dnn1(torch.cat([alpha, t_clear], dim=1), t)
        delta = self.delta0 + raw[:, : self.n_gen] * self.xi_delta_work
        omega = self.omega0 + raw[:, self.n_gen :] * self.xi_omega_work
        return delta, omega

    def save(self, path: str = "deeponet_model.pt", include_data: bool = True):
        super().save(path, include_data=include_data)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        checkpoint.update(
            {
                "baseline_kind": "pi_deeponet",
                "branch_hidden": list(self.branch_hidden),
                "trunk_hidden": list(self.trunk_hidden),
                "latent_dim": int(self.latent_dim),
            }
        )
        torch.save(checkpoint, path)

    def load(
        self,
        path: str = "deeponet_model.pt",
        restore_data: bool = False,
        strict_check: bool = True,
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        expected = {
            "branch_hidden": list(self.branch_hidden),
            "trunk_hidden": list(self.trunk_hidden),
            "latent_dim": int(self.latent_dim),
        }
        mismatches = [
            f"{key}: checkpoint={checkpoint.get(key)!r}, current={value!r}"
            for key, value in expected.items()
            if checkpoint.get(key, value) != value
        ]
        if strict_check and mismatches:
            raise RuntimeError(
                "PI-DeepONet architecture mismatch:\n  - "
                + "\n  - ".join(mismatches)
            )
        return super().load(
            path, restore_data=restore_data, strict_check=strict_check
        )
