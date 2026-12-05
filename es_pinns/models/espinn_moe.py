"""Mixture-of-experts ES-PINN for several fault families.

A shared trunk with one hard-routed expert group per fault type, keeping the
event structure of :class:`ESPINN` within each expert.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

try:
    from es_pinns.models.networks import DNN
except ImportError:
    class DNN(nn.Module):
        """Minimal Tanh/SIREN MLP fallback."""

        def __init__(
            self,
            layers: List[int],
            use_siren: bool = False,
            siren_w0: float = 30.0,
        ):
            super().__init__()
            linears, acts = [], []
            for i in range(len(layers) - 1):
                linears.append(nn.Linear(layers[i], layers[i + 1]))
                if i < len(layers) - 2:
                    acts.append(use_siren)
            self.linears = nn.ModuleList(linears)
            self._use_siren_flags = acts
            self._w0 = siren_w0
            self._reset_weights(use_siren)

        def _reset_weights(self, use_siren: bool):
            for i, lin in enumerate(self.linears):
                fan_in = lin.weight.shape[1]
                if use_siren and i == 0:
                    nn.init.uniform_(lin.weight, -1.0 / fan_in, 1.0 / fan_in)
                elif use_siren:
                    b = math.sqrt(6.0 / fan_in) / self._w0
                    nn.init.uniform_(lin.weight, -b, b)
                else:
                    nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for i, lin in enumerate(self.linears[:-1]):
                x = lin(x)
                if self._use_siren_flags[i]:
                    x = torch.sin(self._w0 * x)
                else:
                    x = torch.tanh(x)
            return self.linears[-1](x)

ArrayLike = Union[np.ndarray, Sequence[float], float]


class SharedTrunk(nn.Module):
    """
    Maps [t_global_norm, t_local_norm, alpha_norm, (tc_norm), domain_emb]
    into a shared hidden representation.
    """

    N_DOMAINS = 3

    def __init__(
        self,
        n_feat_in: int,
        hidden_layers: List[int],
        domain_emb_dim: int = 8,
    ):
        super().__init__()
        self.domain_emb = nn.Embedding(self.N_DOMAINS, domain_emb_dim)
        self.trunk_hidden = hidden_layers[-1]

        dims = [n_feat_in + domain_emb_dim] + list(hidden_layers)
        modules: List[nn.Module] = []
        for i in range(len(dims) - 1):
            modules.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                modules.append(nn.Tanh())
        self.net = nn.Sequential(*modules)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x_feat: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
        emb = self.domain_emb(domain_ids)
        return self.net(torch.cat([x_feat, emb], dim=-1))


class DomainNeck(nn.Module):
    """Two-layer per-domain adapter shared across fault types."""

    def __init__(self, trunk_hidden: int, neck_hidden: int):
        super().__init__()
        self.neck_hidden = neck_hidden
        self.net = nn.Sequential(
            nn.Linear(trunk_hidden, neck_hidden),
            nn.Tanh(),
            nn.Linear(neck_hidden, neck_hidden),
            nn.Tanh(),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class ExpertGroup(nn.Module):
    """Per-fault hard-routed heads for D1, D2, D3."""

    def __init__(
        self,
        neck_hidden: int,
        layers_expert: List[int],
        n_gen: int,
        siren_w0: float = 1.0,
    ):
        super().__init__()
        assert layers_expert[0] == neck_hidden, (
            f"layers_expert[0]={layers_expert[0]} must equal "
            f"neck_hidden={neck_hidden}")
        assert layers_expert[-1] == 2 * n_gen, (
            f"layers_expert[-1]={layers_expert[-1]} must equal 2*n_gen={2*n_gen}")
        self.n_gen = n_gen
        # D1 is the exact pre-fault equilibrium and has no learned head.
        self.head_d1 = nn.Identity()
        self.head_d2 = DNN(layers_expert, use_siren=True, siren_w0=siren_w0)
        self.head_d3 = DNN(layers_expert, use_siren=True, siren_w0=siren_w0)

    def forward(self, h_neck: torch.Tensor, domain: int) -> torch.Tensor:
        if domain == 1:
            return self.head_d1(h_neck)
        if domain == 2:
            return self.head_d2(h_neck)
        return self.head_d3(h_neck)


class ESPINNMoE(nn.Module):
    """Hard-routed MoE PINN aligned with the single-fault physics core."""

    COL_T = 0
    COL_ALPHA = 1
    COL_TCLEAR = 2

    def __init__(
        self,
        X_train_dict: Dict[int, np.ndarray],
        Y_train_dict: Dict[int, np.ndarray],
        fault_types: List[int],
        layers_trunk: List[int],
        layers_expert: List[int],
        params_dict: Dict[int, dict],
        delta0_dict: Dict[int, np.ndarray],
        omega0_dict: Dict[int, np.ndarray],
        domain_emb_dim: int = 8,
        neck_hidden: Optional[int] = None,
        shared_d3: bool = False,
        siren_w0: float = 1.0,
        batch_size: int = 4096,
        n_colloc_d1: int = 1024,
        n_colloc_d2: int = 4096,
        n_colloc_d3: int = 8192,
        colloc_mg_enabled: bool = True,
        colloc_mg_start: float = 0.75,
        colloc_mg_d1_final: float = 1.0,
        colloc_mg_d2_final: float = 2.0,
        colloc_mg_d3_final: float = 1.5,
        colloc_local_ratio: float = 0.20,
        colloc_local_bandwidth: float = 0.03,
        lbfgs_ic_refresh: int = 1,
        lbfgs_batch: int = 32768,
        lbfgs_max_iter: int = 500,
        batch_sample_with_replacement: bool = True,
        diagnostic_max_points: Optional[int] = 65536,
        use_data_residual: bool = True,
        t_ic_dict: Optional[Dict[int, float]] = None,
        xi_delta_floor: float = 1e-2,
        xi_omega_floor: float = 1e-4,
        xi_delta_work: Optional[Union[ArrayLike, Dict[int, ArrayLike]]] = None,
        xi_omega_work: Optional[Union[ArrayLike, Dict[int, ArrayLike]]] = None,
        taylor_gate_scale: float = 0.10,
        taylor_gate_power: int = 2,
        detach_taylor_coeffs: bool = True,
        default_loss_weights: Tuple[float, float, float, float] = (
            1.0, 1.0, 1.0, 1.0),
    ):
        super().__init__()

        self.fault_types = sorted(fault_types)
        self.shared_d3 = shared_d3
        self.domain_emb_dim = domain_emb_dim
        self.siren_w0 = siren_w0
        self.layers_trunk = list(layers_trunk)
        self.layers_expert = list(layers_expert)
        self.batch_size = int(batch_size)
        self.n_colloc_d1 = int(n_colloc_d1)
        self.n_colloc_d2 = int(n_colloc_d2)
        self.n_colloc_d3 = int(n_colloc_d3)
        self._colloc_mg_enabled = bool(colloc_mg_enabled)
        self._colloc_mg_start = float(colloc_mg_start)
        self._colloc_mg_final = (
            float(colloc_mg_d1_final),
            float(colloc_mg_d2_final),
            float(colloc_mg_d3_final),
        )
        self._colloc_mg_frac = 0.0
        self._colloc_local_ratio = float(np.clip(colloc_local_ratio, 0.0, 1.0))
        self._colloc_local_bandwidth = max(float(colloc_local_bandwidth), 0.0)
        self.lbfgs_ic_refresh = max(1, int(lbfgs_ic_refresh))
        self.lbfgs_batch = int(lbfgs_batch)
        self.lbfgs_max_iter = int(lbfgs_max_iter)
        self.batch_sample_with_replacement = bool(batch_sample_with_replacement)
        self.diagnostic_max_points = (
            None if diagnostic_max_points is None else int(diagnostic_max_points))
        self.use_data_residual = bool(use_data_residual)
        self._xi_delta_floor = float(xi_delta_floor)
        self._xi_omega_floor = float(xi_omega_floor)
        self._xi_delta_work_user = xi_delta_work
        self._xi_omega_work_user = xi_omega_work
        self._taylor_gate_scale = max(float(taylor_gate_scale), 1e-6)
        self._taylor_gate_power = int(taylor_gate_power)
        self._detach_taylor_coeffs = bool(detach_taylor_coeffs)
        self._use_batched_vjp = True
        self.default_loss_weights = tuple(float(x) for x in default_loss_weights)

        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print(f"[MoE] device={self.device}")
        if self._colloc_mg_enabled or self._colloc_local_ratio > 0.0:
            print(
                "[MoE] Colloc MG: "
                f"enabled={self._colloc_mg_enabled} "
                f"start={self._colloc_mg_start:.2f} "
                f"final={self._colloc_mg_final} "
                f"local_ratio={self._colloc_local_ratio:.2f} "
                f"local_bw={self._colloc_local_bandwidth:.3f}s")

        sweep_flags = []
        for ft in self.fault_types:
            cols = params_dict[ft].get("x_train_cols", ["t", "alpha"])
            sweep_flags.append(len(cols) == 3 and cols[2] == "t_clear")
        assert len(set(sweep_flags)) == 1, "All fault types must agree on sweep_mode."
        self.sweep_mode = sweep_flags[0]

        self.n_gen = len(params_dict[self.fault_types[0]]["gen_buses"])
        self.n_out = 2 * self.n_gen
        for ft in self.fault_types:
            if len(params_dict[ft]["gen_buses"]) != self.n_gen:
                raise ValueError("All fault types must use the same n_gen.")
            if Y_train_dict[ft].shape[1] != 2 * self.n_gen:
                raise ValueError(
                    f"Y_train_dict[{ft}] has {Y_train_dict[ft].shape[1]} columns; "
                    f"expected {2 * self.n_gen}.")
            if not np.allclose(np.asarray(omega0_dict[ft], dtype=np.float64), 1.0):
                raise ValueError(
                    f"omega0_dict[{ft}] must be 1.0 pu synchronous speed.")

        self.n_feat_in = 4 if self.sweep_mode else 3
        trunk_hidden = layers_trunk[-1]
        self.neck_hidden = trunk_hidden if neck_hidden is None else int(neck_hidden)

        layers_expert = list(layers_expert)
        assert layers_expert[0] == self.neck_hidden
        assert layers_expert[-1] == 2 * self.n_gen

        self.trunk = SharedTrunk(
            n_feat_in=self.n_feat_in,
            hidden_layers=list(layers_trunk),
            domain_emb_dim=domain_emb_dim,
        ).to(self.device)
        self.necks = nn.ModuleList([
            nn.Identity(),
            DomainNeck(trunk_hidden, self.neck_hidden).to(self.device),
            DomainNeck(trunk_hidden, self.neck_hidden).to(self.device),
        ])

        self._shared_d3_head: Optional[DNN] = None
        if shared_d3:
            self._shared_d3_head = DNN(
                layers_expert, use_siren=True, siren_w0=siren_w0
            ).to(self.device)

        expert_groups = {}
        for ft in self.fault_types:
            eg = ExpertGroup(
                self.neck_hidden, layers_expert,
                n_gen=self.n_gen, siren_w0=siren_w0)
            if shared_d3 and self._shared_d3_head is not None:
                eg.head_d3 = self._shared_d3_head
            expert_groups[str(ft)] = eg
        self.expert_groups = nn.ModuleDict(expert_groups).to(self.device)

        self._ft_data: Dict[int, dict] = {}
        self._ft_phys: Dict[int, dict] = {}
        self._ft_norm: Dict[int, dict] = {}
        self._ft_ylookup: Dict[int, dict] = {}
        self._ft_ic: Dict[int, dict] = {}
        self._ft_misc: Dict[int, dict] = {}
        self._params: Dict[int, dict] = {}

        for ft in self.fault_types:
            self._setup_fault_type(
                ft=ft,
                X_train=X_train_dict[ft],
                Y_train=Y_train_dict[ft],
                params=params_dict[ft],
                delta0=delta0_dict[ft],
                omega0=omega0_dict[ft],
                t_ic=None if t_ic_dict is None else t_ic_dict.get(ft),
            )
        self.N = int(sum(int(self._ft_data[ft]["N"]) for ft in self.fault_types))

        self._nn_params = (
            list(self.trunk.parameters())
            + list(self.necks.parameters())
            + list(self.expert_groups.parameters())
        )
        # Align shared helpers with the single-fault model's active parameter API.
        self._nn_p = self._nn_params
        self._adam_init_lr = 1e-3
        self.optimizer_Adam = torch.optim.Adam(self._nn_params, lr=self._adam_init_lr)
        self.optimizer_LBFGS = torch.optim.LBFGS(
            self._nn_params,
            lr=1.0,
            max_iter=self.lbfgs_max_iter,
            max_eval=self.lbfgs_max_iter * 2,
            history_size=50,
            tolerance_grad=1e-7,
            line_search_fn="strong_wolfe",
        )
        self._scheduler = None
        self._stage2_ic1_frozen = False
        self._print_param_counts()

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _print_param_counts(self):
        trunk_p = sum(p.numel() for p in self.trunk.parameters())
        neck_p = sum(p.numel() for p in self.necks.parameters())
        print(f"[MoE] Trunk params: {trunk_p:,}  D2/D3 necks params: {neck_p:,}")
        for ft in self.fault_types:
            eg = self.expert_groups[str(ft)]
            p1 = sum(p.numel() for p in eg.head_d1.parameters())
            p2 = sum(p.numel() for p in eg.head_d2.parameters())
            p3 = sum(p.numel() for p in eg.head_d3.parameters())
            print(f"[MoE]   ft={ft}: D1=exact/{p1:,} D2={p2:,} D3={p3:,}")

    @staticmethod
    def _as_work_scale(
        user_value: Optional[Union[ArrayLike, Dict[int, ArrayLike]]],
        ft: int,
        fallback: np.ndarray,
        n_gen: int,
    ) -> np.ndarray:
        if user_value is None:
            return fallback.astype(np.float32)
        value = user_value[ft] if isinstance(user_value, dict) else user_value
        arr = np.asarray(value, dtype=np.float32)
        return np.broadcast_to(arr, (n_gen,)).astype(np.float32)

    def _setup_fault_type(
        self,
        ft: int,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        params: dict,
        delta0: np.ndarray,
        omega0: np.ndarray,
        t_ic: Optional[float],
    ):
        p: Dict[str, object] = {}
        ph: Dict[str, object] = {}
        nm: Dict[str, object] = {}
        ms: Dict[str, object] = {}

        fault_type = int(params.get("fault_type", ft))
        if fault_type != ft:
            warnings.warn(
                f"params['fault_type']={fault_type} differs from key ft={ft}; "
                f"using key ft={ft}.")
            fault_type = ft

        p["fault_type"] = fault_type
        p["fault_loc"] = int(params.get("fault_loc", 0))
        p["t_fault"] = float(params.get("t_fault", 0.0))
        p["t_clear"] = float(params.get("t_clear", 0.0))
        p["gen_buses"] = list(params["gen_buses"])
        p["load_buses"] = list(params["load_buses"])
        p["Xdp"] = np.asarray(params["Xdp"], dtype=np.float64)
        p["Y_fb_ref"] = complex(params.get("Y_fb_ref", 0.0)) if ft in (1, 2) else 0.0
        p["mech_fault_gen"] = int(params["mech_fault_gen"]) if ft == 3 else None
        p["mech_fault_scale"] = (
            float(params.get("mech_fault_scale", 1.0))
            if ft == 3 else 1.0
        )

        if ft == 4:
            raw_key = tuple(int(x) for x in params["line_fault_key"])
            sorted_key = tuple(sorted(raw_key))
            if raw_key != sorted_key:
                warnings.warn(
                    f"line_fault_key {raw_key} is not sorted; normalising to "
                    f"{sorted_key}.")
            if "line_params" not in params:
                raise KeyError(
                    "fault_type=4 requires params['line_params']; build params_dict "
                    "from PowerSystem.get_pinn_params() so line faults use the "
                    "selected case JSON instead of hidden defaults."
                )
            line_params = params["line_params"]
            if sorted_key not in line_params:
                alt = {tuple(sorted(k)): v for k, v in line_params.items()}
                if sorted_key not in alt:
                    raise ValueError(f"Line {sorted_key} not found in line_params.")
                line_params = alt
            raw_lam = float(params.get("line_fault_lambda", 0.5))
            lam = float(np.clip(raw_lam, 1e-6, 1 - 1e-6))
            if lam != raw_lam:
                warnings.warn(f"line_fault_lambda={raw_lam} clamped to {lam}.")
            r, x, b = line_params[sorted_key]
            p["line_fault_key"] = sorted_key
            p["line_fault_lambda"] = lam
            p["line_r"] = float(r)
            p["line_x"] = float(x)
            p["line_b"] = float(b)
        else:
            p["line_fault_key"] = None
            p["line_fault_lambda"] = 0.5
            p["line_r"] = p["line_x"] = p["line_b"] = 0.0

        X_np = X_train.astype(np.float32)
        Y_np = Y_train.astype(np.float32)
        t_np = X_np[:, self.COL_T]
        a_np = X_np[:, self.COL_ALPHA]

        nm["t_min"] = float(t_np.min())
        nm["t_max"] = float(t_np.max())
        nm["t_span"] = max(float(nm["t_max"]) - float(nm["t_min"]), 1e-6)
        nm["t_ic"] = float(nm["t_min"]) if t_ic is None else float(t_ic)
        if nm["t_ic"] < nm["t_min"] - 1e-9 or nm["t_ic"] > p["t_fault"] + 1e-9:
            warnings.warn(
                f"ft={ft}: t_ic={nm['t_ic']} lies outside "
                f"[t_min={nm['t_min']}, t_fault={p['t_fault']}].")
        nm["t_fault"] = p["t_fault"]
        nm["t_clear"] = p["t_clear"]
        nm["span1"] = max(float(p["t_fault"]) - float(nm["t_ic"]), 1e-6)
        nm["a_min"] = float(a_np.min())
        nm["a_max"] = float(a_np.max())
        if nm["a_max"] == nm["a_min"]:
            nm["a_max"] = float(nm["a_min"]) + 1.0

        if self.sweep_mode:
            tc_np = X_np[:, self.COL_TCLEAR]
            nm["tc_min"] = float(tc_np.min())
            nm["tc_max"] = float(tc_np.max())
            nm["tc_span"] = max(float(nm["tc_max"]) - float(nm["tc_min"]), 1e-6)
            # Fixed causal D2 normalization interval; independent of each
            # queried future clearing time.
            nm["span2"] = max(float(nm["tc_max"]) - float(p["t_fault"]), 1e-6)
            nm["span3"] = None
        else:
            nm["span2"] = max(float(p["t_clear"]) - float(p["t_fault"]), 1e-6)
            nm["span3"] = max(float(nm["t_max"]) - float(p["t_clear"]), 1e-6)
            nm["tc_min"] = nm["tc_max"] = float(p["t_clear"])
            nm["tc_span"] = 1.0

        t_mask = X_np[:, self.COL_T]
        if self.sweep_mode:
            tc_mask = X_np[:, self.COL_TCLEAR]
            m1_np = t_mask <= p["t_fault"]
            m2_np = (t_mask > p["t_fault"]) & (t_mask <= tc_mask)
            m3_np = t_mask > tc_mask
        else:
            m1_np = t_mask <= p["t_fault"]
            m2_np = (t_mask > p["t_fault"]) & (t_mask <= p["t_clear"])
            m3_np = t_mask > p["t_clear"]
        active_mask = m2_np | m3_np

        omega0_np = np.asarray(omega0, dtype=np.float64).reshape(-1)
        if active_mask.sum() >= 2:
            Y_active = Y_np[active_mask]
            std_d = np.std(Y_active[:, :self.n_gen], axis=0)
            std_o = np.std(Y_active[:, self.n_gen:] - omega0_np, axis=0)
        else:
            warnings.warn(
                f"ft={ft}: D2+D3 data is near-empty; xi uses full-dataset std.")
            std_d = np.std(Y_np[:, :self.n_gen], axis=0)
            std_o = np.std(Y_np[:, self.n_gen:] - omega0_np, axis=0)
        xi_d_np = np.maximum(std_d, self._xi_delta_floor).astype(np.float32)
        xi_o_np = np.maximum(std_o, self._xi_omega_floor).astype(np.float32)
        xi_dw_np = self._as_work_scale(
            self._xi_delta_work_user, ft, xi_d_np, self.n_gen)
        xi_ow_np = self._as_work_scale(
            self._xi_omega_work_user, ft, xi_o_np, self.n_gen)

        ms["xi_delta"] = torch.tensor(xi_d_np, dtype=torch.float32, device=self.device)
        ms["xi_omega"] = torch.tensor(xi_o_np, dtype=torch.float32, device=self.device)
        ms["xi_delta_work"] = torch.tensor(
            xi_dw_np, dtype=torch.float32, device=self.device)
        ms["xi_omega_work"] = torch.tensor(
            xi_ow_np, dtype=torch.float32, device=self.device)

        ph["delta0"] = torch.tensor(
            delta0, dtype=torch.float32, device=self.device).view(1, -1)
        ph["omega0"] = torch.tensor(
            omega0, dtype=torch.float32, device=self.device).view(1, -1)
        ph["H"] = torch.tensor(params["H"], dtype=torch.float32, device=self.device).view(1, -1)
        ph["D"] = torch.tensor(params["D"], dtype=torch.float32, device=self.device).view(1, -1)
        ph["wb"] = torch.tensor(float(params["wb"]), dtype=torch.float32, device=self.device)
        ph["V"] = torch.tensor(params["V"], dtype=torch.float32, device=self.device)
        ph["Ymag_pre"] = torch.tensor(
            params["Ymag"], dtype=torch.float32, device=self.device)
        ph["Yphi_pre"] = torch.tensor(
            params["Yphi"], dtype=torch.float32, device=self.device)

        Y_red_post = params.get("Y_red_post", None)
        if Y_red_post is not None:
            ph["Ymag_post"] = torch.tensor(
                np.abs(Y_red_post).astype(np.float32),
                dtype=torch.float32, device=self.device)
            ph["Yphi_post"] = torch.tensor(
                np.angle(Y_red_post).astype(np.float32),
                dtype=torch.float32, device=self.device)
        else:
            ph["Ymag_post"] = None
            ph["Yphi_post"] = None

        Y_bus_np = np.asarray(params["Y_bus"])
        ph["Y_bus_real"] = torch.tensor(
            Y_bus_np.real.astype(np.float32), dtype=torch.float32, device=self.device)
        ph["Y_bus_imag"] = torch.tensor(
            Y_bus_np.imag.astype(np.float32), dtype=torch.float32, device=self.device)

        Yr_pre = self._build_Y_red_np(Y_bus_np, p["gen_buses"], p["Xdp"])
        Ymag_pre_t = torch.tensor(
            np.abs(Yr_pre).astype(np.float32), device=self.device).unsqueeze(0)
        Yphi_pre_t = torch.tensor(
            np.angle(Yr_pre).astype(np.float32), device=self.device).unsqueeze(0)
        with torch.no_grad():
            Pe0 = self._electrical_power_static(
                ph["delta0"], Ymag_pre_t, Yphi_pre_t, ph["V"])
        ph["Pm0"] = Pe0.to(self.device)

        res_delta_scale_np = np.maximum(float(params["wb"]) * xi_o_np, 1e-9)
        res_omega_scale_np = np.maximum(
            1.0 / (2.0 * np.asarray(params["H"], dtype=np.float64).reshape(-1)),
            1e-9,
        ).astype(np.float32)
        ms["res_delta_scale"] = torch.tensor(
            res_delta_scale_np, dtype=torch.float32, device=self.device)
        ms["res_omega_scale"] = torch.tensor(
            res_omega_scale_np, dtype=torch.float32, device=self.device)

        ph["_delta0_np"] = np.asarray(delta0, dtype=np.float64)
        ph["_omega0_np"] = np.asarray(omega0, dtype=np.float64)
        ph["_H_np"] = np.asarray(params["H"], dtype=np.float64)
        ph["_D_np"] = np.asarray(params["D"], dtype=np.float64)
        ph["_wb"] = float(params["wb"])
        ph["_V_np"] = np.asarray(params["V"], dtype=np.float64)
        ph["_Ymag_pre_np"] = np.asarray(params["Ymag"], dtype=np.float64)
        ph["_Yphi_pre_np"] = np.asarray(params["Yphi"], dtype=np.float64)
        ph["_Y_bus_np"] = Y_bus_np
        ph["_Ymag_post_np"] = (
            np.abs(Y_red_post).astype(np.float64) if Y_red_post is not None else None)
        ph["_Yphi_post_np"] = (
            np.angle(Y_red_post).astype(np.float64) if Y_red_post is not None else None)

        data: Dict[str, object] = {
            "X_full": torch.tensor(X_np, dtype=torch.float32, device=self.device),
            "Y_full": torch.tensor(Y_np, dtype=torch.float32, device=self.device),
            "N": X_np.shape[0],
            "m1": torch.tensor(m1_np, dtype=torch.bool, device=self.device),
            "m2": torch.tensor(m2_np, dtype=torch.bool, device=self.device),
            "m3": torch.tensor(m3_np, dtype=torch.bool, device=self.device),
        }

        lu = self._build_Y_lookup_ft(X_np, p, ph)
        if self.sweep_mode:
            tc_col = X_np[:, self.COL_TCLEAR].astype(np.float32)
            tc_unique = np.unique(tc_col)
            ms["tclear_unique"] = tc_unique
            _, tc_idx = self._snap_tclear_np(tc_col, tc_unique)
            data["tclear_idx_full"] = torch.tensor(
                tc_idx, dtype=torch.int64, device=self.device)
            U_tc = len(tc_unique)
            alpha_idx = lu["alpha_idx_full"].detach().cpu().numpy()
            flat_idx = alpha_idx.astype(np.int64) * U_tc + tc_idx.astype(np.int64)
            data["ic2_flat_idx_full"] = torch.tensor(
                flat_idx, dtype=torch.int64, device=self.device)
        else:
            ms["tclear_unique"] = None
            data["tclear_idx_full"] = None
            data["ic2_flat_idx_full"] = None

        self._ft_data[ft] = data
        self._ft_phys[ft] = ph
        self._ft_norm[ft] = nm
        self._ft_ylookup[ft] = lu
        self._ft_ic[ft] = {
            "ic1_delta": None,
            "ic1_omega": None,
            "ic2_delta": None,
            "ic2_omega": None,
        }
        self._ft_misc[ft] = ms
        self._params[ft] = p

        print(
            f"[MoE] ft={ft} xi_delta={xi_d_np} xi_omega={xi_o_np} "
            f"res_delta_scale={res_delta_scale_np} res_omega_scale={res_omega_scale_np}")

    # ------------------------------------------------------------------
    # Network admittance helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_Y_red_np(Y_bus_np, gen_buses, Xdp):
        n_b = Y_bus_np.shape[0]
        n_g = len(gen_buses)
        Y_aug = np.zeros((n_b + n_g, n_b + n_g), dtype=complex)
        Y_aug[:n_b, :n_b] = Y_bus_np.copy()
        for i, gb in enumerate(gen_buses):
            y = 1.0 / (1j * Xdp[i])
            j = n_b + i
            Y_aug[gb, gb] += y
            Y_aug[j, j] += y
            Y_aug[gb, j] -= y
            Y_aug[j, gb] -= y
        Y11 = Y_aug[:n_b, :n_b]
        Y12 = Y_aug[:n_b, n_b:]
        Y21 = Y_aug[n_b:, :n_b]
        Y22 = Y_aug[n_b:, n_b:]
        return Y22 - Y21 @ np.linalg.solve(Y11, Y12)

    @staticmethod
    def _build_Y_bus_line_fault_np(
        Y_base,
        from_bus,
        to_bus,
        r,
        x,
        b,
        alpha,
        lam,
    ):
        """
        Rev-7 line-fault construction.

        Split only the original line's series admittance at the virtual fault
        node. Terminal shunts already live in Y_base and are left untouched.
        Therefore alpha=0 exactly recovers Y_base after Kron elimination.
        """
        del b  # terminal shunts are already in Y_base
        lam = float(np.clip(lam, 1e-6, 1 - 1e-6))
        mu = 1.0 - lam
        n = Y_base.shape[0]
        f = n

        y_s = 1.0 / complex(r, x)
        y_A = y_s / lam
        y_B = y_s / mu
        y_fault = alpha * y_s

        Y_aug = np.zeros((n + 1, n + 1), dtype=complex)
        Y_aug[:n, :n] = Y_base.copy()

        Y_aug[from_bus, to_bus] += y_s
        Y_aug[to_bus, from_bus] += y_s
        Y_aug[from_bus, from_bus] -= y_s
        Y_aug[to_bus, to_bus] -= y_s

        Y_aug[from_bus, from_bus] += y_A
        Y_aug[f, f] += y_A
        Y_aug[from_bus, f] -= y_A
        Y_aug[f, from_bus] -= y_A

        Y_aug[f, f] += y_B
        Y_aug[to_bus, to_bus] += y_B
        Y_aug[f, to_bus] -= y_B
        Y_aug[to_bus, f] -= y_B

        Y_aug[f, f] += y_fault

        Y11 = Y_aug[:n, :n]
        Y12 = Y_aug[:n, f:f + 1]
        Y21 = Y_aug[f:f + 1, :n]
        Y22_ff = Y_aug[f, f]
        if abs(Y22_ff) < 1e-20:
            raise RuntimeError("Fault node self-admittance near zero.")
        return Y11 - (Y12 / Y22_ff) @ Y21

    def _build_Y_lookup_ft(self, X_np, p, ph):
        ft = int(p["fault_type"])
        a_col = X_np[:, self.COL_ALPHA].astype(np.float32)
        alpha_unique = np.unique(a_col)
        n_g = self.n_gen
        Y_c = (
            ph["Y_bus_real"].detach().cpu().numpy()
            + 1j * ph["Y_bus_imag"].detach().cpu().numpy()
        )

        if ft == 3:
            Yr = self._build_Y_red_np(Y_c, p["gen_buses"], p["Xdp"])
            Mg = np.abs(Yr).astype(np.float32)[np.newaxis]
            Ph = np.angle(Yr).astype(np.float32)[np.newaxis]
            _, alpha_idx = self._snap_alpha_np(a_col, alpha_unique)
            fault_idx = np.zeros(X_np.shape[0], dtype=np.int64)
            print("[MoE] ft=3: Y_red lookup is alpha-independent (1 row).")
        else:
            U = len(alpha_unique)
            Mg = np.zeros((U, n_g, n_g), dtype=np.float32)
            Ph = np.zeros((U, n_g, n_g), dtype=np.float32)
            fbus = None
            if ft == 1:
                fbus = p["gen_buses"][p["fault_loc"]]
            elif ft == 2:
                fbus = p["load_buses"][p["fault_loc"]]

            print(
                f"[MoE] pre-computing Y_red[ft={ft}] "
                f"for {U} alpha values ...",
                end=" ",
                flush=True,
            )
            for u, a in enumerate(alpha_unique):
                if ft in (1, 2):
                    Yb = Y_c.copy()
                    Yb[fbus, fbus] += float(a) * p["Y_fb_ref"]
                elif ft == 4:
                    fb, tb = p["line_fault_key"]
                    Yb = self._build_Y_bus_line_fault_np(
                        Y_c, fb, tb,
                        p["line_r"], p["line_x"], p["line_b"],
                        float(a), p["line_fault_lambda"],
                    )
                else:
                    Yb = Y_c.copy()
                Yr = self._build_Y_red_np(Yb, p["gen_buses"], p["Xdp"])
                Mg[u] = np.abs(Yr).astype(np.float32)
                Ph[u] = np.angle(Yr).astype(np.float32)
            print("done.")
            _, fault_idx = self._snap_alpha_np(a_col, alpha_unique)
            alpha_idx = fault_idx.copy()

        return {
            "alpha_unique": alpha_unique,
            "Ymag_table": torch.tensor(Mg, dtype=torch.float32, device=self.device),
            "Yphi_table": torch.tensor(Ph, dtype=torch.float32, device=self.device),
            "fault_idx_full": torch.tensor(fault_idx, dtype=torch.int64, device=self.device),
            "alpha_idx_full": torch.tensor(alpha_idx, dtype=torch.int64, device=self.device),
        }

    # ------------------------------------------------------------------
    # Snap helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _snap_alpha_np(a: np.ndarray, ua: np.ndarray):
        ri = np.clip(np.searchsorted(ua, a), 0, len(ua) - 1)
        li = np.clip(ri - 1, 0, len(ua) - 1)
        b = np.where(np.abs(a - ua[li]) < np.abs(a - ua[ri]), li, ri)
        return ua[b].astype(np.float32), b

    @staticmethod
    def _snap_tclear_np(tc: np.ndarray, tu: np.ndarray):
        ri = np.clip(np.searchsorted(tu, tc), 0, len(tu) - 1)
        li = np.clip(ri - 1, 0, len(tu) - 1)
        b = np.where(np.abs(tc - tu[li]) < np.abs(tc - tu[ri]), li, ri)
        return tu[b].astype(np.float32), b

    def _snap_alpha_y_torch(self, a: torch.Tensor, ft: int) -> torch.Tensor:
        if self._params[ft]["fault_type"] == 3:
            return torch.zeros(a.shape[0], dtype=torch.int64, device=self.device)
        ua = self._ft_ylookup[ft]["alpha_unique"]
        _, b = self._snap_alpha_np(a.detach().cpu().numpy().astype(np.float32), ua)
        return torch.tensor(b, dtype=torch.int64, device=self.device)

    def _snap_alpha_ic_torch(self, a: torch.Tensor, ft: int) -> torch.Tensor:
        ua = self._ft_ylookup[ft]["alpha_unique"]
        _, b = self._snap_alpha_np(a.detach().cpu().numpy().astype(np.float32), ua)
        return torch.tensor(b, dtype=torch.int64, device=self.device)

    def _snap_tclear_torch(self, tc: torch.Tensor, ft: int) -> torch.Tensor:
        tu = self._ft_misc[ft]["tclear_unique"]
        _, b = self._snap_tclear_np(tc.detach().cpu().numpy().astype(np.float32), tu)
        return torch.tensor(b, dtype=torch.int64, device=self.device)

    def _alpha_grid_y_idx(self, ft: int, n_alpha: int) -> torch.Tensor:
        if self._params[ft]["fault_type"] == 3:
            return torch.zeros(n_alpha, dtype=torch.int64, device=self.device)
        return torch.arange(n_alpha, dtype=torch.int64, device=self.device)

    # ------------------------------------------------------------------
    # Continuous interpolation helpers
    # ------------------------------------------------------------------

    def _alpha_weights(
        self,
        a: torch.Tensor,
        ft: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ua = self._ft_ylookup[ft]["alpha_unique"]
        if len(ua) < 2:
            z = torch.zeros(a.shape[0], dtype=torch.int64, device=self.device)
            wz = torch.zeros(a.shape[0], dtype=torch.float32, device=self.device)
            return z, z, wz

        ua_t = torch.tensor(ua, dtype=torch.float32, device=self.device)
        a_clamped = a.clamp(float(ua[0]), float(ua[-1]))
        hi = torch.searchsorted(ua_t.contiguous(), a_clamped.contiguous())
        hi = hi.clamp(1, len(ua) - 1)
        lo = hi - 1

        a_lo = ua_t[lo]
        a_hi = ua_t[hi]
        w_hi = (a_clamped - a_lo) / (a_hi - a_lo).clamp(min=1e-12)
        return lo, hi, w_hi

    def _tclear_weights(
        self,
        tc: torch.Tensor,
        ft: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tu = self._ft_misc[ft]["tclear_unique"]
        if tu is None or len(tu) < 2:
            z = torch.zeros(tc.shape[0], dtype=torch.int64, device=self.device)
            wz = torch.zeros(tc.shape[0], dtype=torch.float32, device=self.device)
            return z, z, wz

        tu_t = torch.tensor(tu, dtype=torch.float32, device=self.device)
        tc_clamped = tc.clamp(float(tu[0]), float(tu[-1]))
        hi = torch.searchsorted(tu_t.contiguous(), tc_clamped.contiguous())
        hi = hi.clamp(1, len(tu) - 1)
        lo = hi - 1

        tc_lo = tu_t[lo]
        tc_hi = tu_t[hi]
        w_hi = (tc_clamped - tc_lo) / (tc_hi - tc_lo).clamp(min=1e-12)
        return lo, hi, w_hi

    def _interp_Y(
        self,
        a: torch.Tensor,
        ft: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lu = self._ft_ylookup[ft]
        Ymag_t = lu["Ymag_table"]
        Yphi_t = lu["Yphi_table"]
        B = a.shape[0]

        if self._params[ft]["fault_type"] == 3 or Ymag_t.shape[0] == 1:
            return (
                Ymag_t[0].unsqueeze(0).expand(B, -1, -1),
                Yphi_t[0].unsqueeze(0).expand(B, -1, -1),
            )

        lo, hi, w_hi = self._alpha_weights(a, ft)
        w_hi = w_hi.view(B, 1, 1)
        w_lo = 1.0 - w_hi
        return (
            w_lo * Ymag_t[lo] + w_hi * Ymag_t[hi],
            w_lo * Yphi_t[lo] + w_hi * Yphi_t[hi],
        )

    def _interp_ic1(
        self,
        a: torch.Tensor,
        ft: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ic = self._ft_ic[ft]
        ic1_d = ic["ic1_delta"]
        ic1_o = ic["ic1_omega"]
        B = a.shape[0]

        if ic1_d is None or ic1_o is None:
            ph = self._ft_phys[ft]
            return ph["delta0"].expand(B, -1), ph["omega0"].expand(B, -1)

        ua = self._ft_ylookup[ft]["alpha_unique"]
        if len(ua) < 2:
            return ic1_d[0:1].expand(B, -1), ic1_o[0:1].expand(B, -1)

        lo, hi, w_hi = self._alpha_weights(a, ft)
        w_hi = w_hi.unsqueeze(1)
        w_lo = 1.0 - w_hi
        return (
            w_lo * ic1_d[lo] + w_hi * ic1_d[hi],
            w_lo * ic1_o[lo] + w_hi * ic1_o[hi],
        )

    def _interp_ic2(
        self,
        a: torch.Tensor,
        tc: Optional[torch.Tensor],
        ft: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ic = self._ft_ic[ft]
        ic2_d = ic["ic2_delta"]
        ic2_o = ic["ic2_omega"]
        B = a.shape[0]

        if ic2_d is None or ic2_o is None:
            ph = self._ft_phys[ft]
            return ph["delta0"].expand(B, -1), ph["omega0"].expand(B, -1)

        ua = self._ft_ylookup[ft]["alpha_unique"]
        if not self.sweep_mode:
            if len(ua) < 2:
                return ic2_d[0:1].expand(B, -1), ic2_o[0:1].expand(B, -1)
            lo, hi, w_hi = self._alpha_weights(a, ft)
            w_hi = w_hi.unsqueeze(1)
            w_lo = 1.0 - w_hi
            return (
                w_lo * ic2_d[lo] + w_hi * ic2_d[hi],
                w_lo * ic2_o[lo] + w_hi * ic2_o[hi],
            )

        if tc is None:
            raise RuntimeError("Sweep-mode IC2 interpolation requires t_clear values.")

        if ic2_d.ndim == 2:
            # A flat cache has the wrong layout; rebuild it per fault type.
            self._rebuild_ic_cache_ft(ft)
            ic2_d = self._ft_ic[ft]["ic2_delta"]
            ic2_o = self._ft_ic[ft]["ic2_omega"]

        a_lo, a_hi, wa_hi = self._alpha_weights(a, ft)
        t_lo, t_hi, wt_hi = self._tclear_weights(tc, ft)
        wa_lo = 1.0 - wa_hi
        wt_lo = 1.0 - wt_hi

        def corner(ai, ti, w):
            ws = w.unsqueeze(1)
            return ic2_d[ai, ti] * ws, ic2_o[ai, ti] * ws

        d00, o00 = corner(a_lo, t_lo, wa_lo * wt_lo)
        d10, o10 = corner(a_hi, t_lo, wa_hi * wt_lo)
        d01, o01 = corner(a_lo, t_hi, wa_lo * wt_hi)
        d11, o11 = corner(a_hi, t_hi, wa_hi * wt_hi)
        return d00 + d10 + d01 + d11, o00 + o10 + o01 + o11

    # ------------------------------------------------------------------
    # Normalisation and elapsed time
    # ------------------------------------------------------------------

    def _norm_dual(
        self,
        X: torch.Tensor,
        ft: int,
        domain: int,
        _ic1_mode: bool = False,
    ) -> torch.Tensor:
        nm = self._ft_norm[ft]
        B = X.shape[0]
        t = X[:, 0:1]
        a = X[:, 1:2]

        t_g = 2.0 * (t - nm["t_min"]) / nm["t_span"] - 1.0
        a_n = 2.0 * (a - nm["a_min"]) / (nm["a_max"] - nm["a_min"]) - 1.0

        if domain == 1:
            t_l = (t - nm["t_ic"]).clamp(min=0.0) / nm["span1"]
        elif domain == 2:
            t_l = (t - nm["t_fault"]).clamp(min=0.0) / nm["span2"]
        else:
            if self.sweep_mode:
                tc = X[:, 2:3]
                span = (nm["t_max"] - tc).clamp(min=1e-6)
                t_l = (t - tc).clamp(min=0.0) / span
            else:
                t_l = (t - nm["t_clear"]).clamp(min=0.0) / nm["span3"]

        if not self.sweep_mode:
            return torch.cat([t_g, t_l, a_n], dim=1)

        tc = X[:, 2:3]
        # D1 is exact and D2 is causal, so neither may receive the future
        # clearing-time coordinate.  Preserve the common trunk width with a
        # constant sentinel; D3 alone receives normalized t_clear.
        tc_n = (
            torch.zeros(B, 1, dtype=X.dtype, device=self.device)
            if domain in (1, 2) or _ic1_mode
            else 2.0 * (tc - nm["tc_min"]) / nm["tc_span"] - 1.0
        )
        return torch.cat([t_g, t_l, a_n, tc_n], dim=1)

    def _elapsed_time(self, X: torch.Tensor, ft: int, domain: int) -> torch.Tensor:
        nm = self._ft_norm[ft]
        t = X[:, 0:1]
        if domain == 1:
            return (t - nm["t_ic"]).clamp(min=0.0)
        if domain == 2:
            return (t - nm["t_fault"]).clamp(min=0.0)
        if self.sweep_mode:
            return (t - X[:, 2:3]).clamp(min=0.0)
        return (t - nm["t_clear"]).clamp(min=0.0)

    # ------------------------------------------------------------------
    # Electrical power and Taylor coefficients
    # ------------------------------------------------------------------

    @staticmethod
    def _electrical_power_static(delta, Ymag, Yphi, V):
        dd = delta.unsqueeze(2) - delta.unsqueeze(1)
        Vi = V.view(1, -1, 1)
        Vj = V.view(1, 1, -1)
        return torch.sum(Vi * Vj * Ymag * torch.cos(dd - Yphi), dim=2)

    def _electrical_power_dot_static(
        self,
        ft: int,
        delta: torch.Tensor,
        delta_t: torch.Tensor,
        Ymag: torch.Tensor,
        Yphi: torch.Tensor,
    ) -> torch.Tensor:
        ph = self._ft_phys[ft]
        V = ph["V"]
        angle = delta.unsqueeze(2) - delta.unsqueeze(1) - Yphi
        delta_t_diff = delta_t.unsqueeze(2) - delta_t.unsqueeze(1)
        Vi = V.view(1, -1, 1)
        Vj = V.view(1, 1, -1)
        return -torch.sum(Vi * Vj * Ymag * torch.sin(angle) * delta_t_diff, dim=2)

    def _taylor_gate(self, te: torch.Tensor) -> torch.Tensor:
        """Fixed-scale local Taylor gate; independent of phase duration."""
        power = max(self._taylor_gate_power, 1)
        z = torch.clamp(te, min=0.0) / self._taylor_gate_scale
        return 1.0 - torch.exp(-(z ** power))

    def _local_taylor_envelope(self, te: torch.Tensor) -> torch.Tensor:
        return 1.0 - self._taylor_gate(te)

    def _swing_taylor_coeffs(
        self,
        ft: int,
        delta_b: torch.Tensor,
        omega_b: torch.Tensor,
        Ymag: torch.Tensor,
        Yphi: torch.Tensor,
        Pm: torch.Tensor,
    ):
        ph = self._ft_phys[ft]
        if self._detach_taylor_coeffs:
            d0 = delta_b.detach()
            o0 = omega_b.detach()
        else:
            d0 = delta_b
            o0 = omega_b

        Pe0 = self._electrical_power_static(d0, Ymag, Yphi, ph["V"])
        s_omega = (
            Pm - Pe0 - ph["D"] * (o0 - ph["omega0"])
        ) / (2.0 * ph["H"])

        delta_t0 = ph["wb"] * (o0 - ph["omega0"])
        Pe_t0 = self._electrical_power_dot_static(ft, d0, delta_t0, Ymag, Yphi)
        q_omega = (-Pe_t0 - ph["D"] * s_omega) / (2.0 * ph["H"])

        if self._detach_taylor_coeffs:
            s_omega = s_omega.detach()
            q_omega = q_omega.detach()
        return delta_t0, s_omega, q_omega

    # ------------------------------------------------------------------
    # Physics helper methods
    # ------------------------------------------------------------------

    def _compute_Pm(
        self,
        ft: int,
        alpha_col: torch.Tensor,
        B: int,
        domain: int,
    ) -> torch.Tensor:
        ph = self._ft_phys[ft]
        p = self._params[ft]
        Pm = ph["Pm0"].expand(B, -1).clone()
        if domain == 2 and p["fault_type"] == 3 and p["mech_fault_gen"] is not None:
            mg = int(p["mech_fault_gen"])
            Pm[:, mg] = ph["Pm0"][0, mg] * (
                1.0 + p["mech_fault_scale"] * alpha_col.squeeze(1)
            )
        return Pm

    def _get_Pe(
        self,
        ft: int,
        delta: torch.Tensor,
        domain: int,
        tbl_idx: Optional[torch.Tensor],
        B: int,
        alpha: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ph = self._ft_phys[ft]
        p = self._params[ft]
        lu = self._ft_ylookup[ft]

        if domain == 1:
            Ym = ph["Ymag_pre"].unsqueeze(0).expand(B, -1, -1)
            Yp = ph["Yphi_pre"].unsqueeze(0).expand(B, -1, -1)
        elif domain == 2:
            if p["fault_type"] in (0, 3):
                Ym = ph["Ymag_pre"].unsqueeze(0).expand(B, -1, -1)
                Yp = ph["Yphi_pre"].unsqueeze(0).expand(B, -1, -1)
            elif alpha is not None:
                Ym, Yp = self._interp_Y(alpha, ft)
            else:
                Ym = lu["Ymag_table"][tbl_idx]
                Yp = lu["Yphi_table"][tbl_idx]
        else:
            if ph["Ymag_post"] is not None:
                Ym = ph["Ymag_post"].unsqueeze(0).expand(B, -1, -1)
                Yp = ph["Yphi_post"].unsqueeze(0).expand(B, -1, -1)
            else:
                Ym = ph["Ymag_pre"].unsqueeze(0).expand(B, -1, -1)
                Yp = ph["Yphi_pre"].unsqueeze(0).expand(B, -1, -1)
        return self._electrical_power_static(delta, Ym, Yp, ph["V"])

    def _get_boundary_Y(
        self,
        ft: int,
        domain: int,
        B: int,
        tbl_idx: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor] = None,
    ):
        ph = self._ft_phys[ft]
        p = self._params[ft]
        lu = self._ft_ylookup[ft]
        if domain == 2:
            if p["fault_type"] in (0, 3):
                Ym = ph["Ymag_pre"].unsqueeze(0).expand(B, -1, -1)
                Yp = ph["Yphi_pre"].unsqueeze(0).expand(B, -1, -1)
            elif alpha is not None:
                Ym, Yp = self._interp_Y(alpha, ft)
            else:
                Ym = lu["Ymag_table"][tbl_idx]
                Yp = lu["Yphi_table"][tbl_idx]
        else:
            if ph["Ymag_post"] is not None:
                Ym = ph["Ymag_post"].unsqueeze(0).expand(B, -1, -1)
                Yp = ph["Yphi_post"].unsqueeze(0).expand(B, -1, -1)
            else:
                Ym = ph["Ymag_pre"].unsqueeze(0).expand(B, -1, -1)
                Yp = ph["Yphi_pre"].unsqueeze(0).expand(B, -1, -1)
        return Ym, Yp

    def _batch_grad_loop(self, outputs: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        if not outputs.requires_grad:
            return torch.zeros_like(outputs)
        grads = []
        for k in range(outputs.shape[1]):
            g = torch.autograd.grad(
                outputs[:, k].sum(),
                X,
                retain_graph=True,
                create_graph=True,
            )[0][:, 0:1]
            grads.append(g)
        return torch.cat(grads, dim=1)

    def _batch_grad(self, outputs: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        if not outputs.requires_grad:
            return torch.zeros_like(outputs)
        if self._use_batched_vjp:
            B, K = outputs.shape
            eye = torch.eye(K, dtype=outputs.dtype, device=outputs.device)
            grad_outputs = eye[:, None, :].expand(-1, B, -1).contiguous()
            try:
                grads = torch.autograd.grad(
                    outputs,
                    X,
                    grad_outputs=grad_outputs,
                    retain_graph=True,
                    create_graph=True,
                    is_grads_batched=True,
                )[0]
                return grads[:, :, 0].transpose(0, 1).contiguous()
            except (RuntimeError, TypeError) as exc:
                warnings.warn(
                    "Batched VJP failed in MoE _batch_grad; falling back to the "
                    f"per-output autograd loop. Original error: {exc}",
                    RuntimeWarning,
                )
                self._use_batched_vjp = False
        return self._batch_grad_loop(outputs, X)

    def _swing_residuals(
        self,
        ft: int,
        X: torch.Tensor,
        delta: torch.Tensor,
        omega: torch.Tensor,
        domain: int,
        tbl_idx: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ph = self._ft_phys[ft]
        ms = self._ft_misc[ft]
        B = X.shape[0]
        all_t = self._batch_grad(torch.cat([delta, omega], dim=1), X)
        dt = all_t[:, :self.n_gen]
        wt = all_t[:, self.n_gen:]
        Pm = self._compute_Pm(ft, X[:, self.COL_ALPHA:self.COL_ALPHA + 1], B, domain)
        alpha = X[:, self.COL_ALPHA] if domain == 2 else None
        Pe = self._get_Pe(ft, delta, domain, tbl_idx, B, alpha=alpha)
        Rd_raw = dt - ph["wb"] * (omega - ph["omega0"])
        Ro_raw = wt - (1.0 / (2.0 * ph["H"])) * (
            Pm - Pe - ph["D"] * (omega - ph["omega0"]))
        Rd = Rd_raw / ms["res_delta_scale"]
        Ro = Ro_raw / ms["res_omega_scale"]
        return torch.mean(Rd ** 2), torch.mean(Ro ** 2)

    # ------------------------------------------------------------------
    # Forward and IC grids
    # ------------------------------------------------------------------

    def _eval_domain_raw(
        self,
        X: torch.Tensor,
        ft: int,
        domain: int,
        ic_d: Optional[torch.Tensor],
        ic_o: Optional[torch.Tensor],
        tbl_idx: Optional[torch.Tensor] = None,
        _ic1_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ph = self._ft_phys[ft]
        ms = self._ft_misc[ft]
        B = X.shape[0]

        if domain == 1:
            return ph["delta0"].expand(B, -1), ph["omega0"].expand(B, -1)

        x_dual = self._norm_dual(X, ft, domain, _ic1_mode=_ic1_mode)
        dom_ids = torch.full((B,), domain - 1, dtype=torch.long, device=self.device)
        h_trunk = self.trunk(x_dual, dom_ids)
        h_neck = self.necks[domain - 1](h_trunk)
        raw = self.expert_groups[str(ft)](h_neck, domain)
        raw_d = raw[:, :self.n_gen]
        raw_o = raw[:, self.n_gen:]

        te = self._elapsed_time(X, ft, domain)

        if ic_d is None or ic_o is None:
            raise RuntimeError(f"Domain {domain} requires IC tensors.")

        alpha = X[:, self.COL_ALPHA] if domain == 2 else None
        if (
            tbl_idx is None
            and alpha is None
            and domain == 2
            and self._params[ft]["fault_type"] not in (0, 3)
        ):
            tbl_idx = self._snap_alpha_y_torch(X[:, self.COL_ALPHA], ft)

        Ym, Yp = self._get_boundary_Y(ft, domain, B, tbl_idx, alpha=alpha)
        Pm = self._compute_Pm(ft, X[:, self.COL_ALPHA:self.COL_ALPHA + 1], B, domain)
        delta_t0, s_omega, q_omega = self._swing_taylor_coeffs(
            ft, ic_d, ic_o, Ym, Yp, Pm)

        gate = self._taylor_gate(te)
        local = 1.0 - gate

        delta = (
            ic_d
            + local * (
                delta_t0 * te
                + 0.5 * ph["wb"] * s_omega * te ** 2
                + (ph["wb"] * q_omega * te ** 3) / 6.0
            )
            + gate * raw_d * ms["xi_delta_work"]
        )
        omega = (
            ic_o
            + local * (s_omega * te + 0.5 * q_omega * te ** 2)
            + gate * raw_o * ms["xi_omega_work"]
        )
        return delta, omega

    def _ic1_grid(self, ft: int) -> Tuple[torch.Tensor, torch.Tensor]:
        nm = self._ft_norm[ft]
        lu = self._ft_ylookup[ft]
        ua = lu["alpha_unique"]
        U_a = len(ua)
        a_t = torch.tensor(ua, dtype=torch.float32, device=self.device)
        tf = torch.full((U_a, 1), nm["t_fault"], dtype=torch.float32, device=self.device)
        if self.sweep_mode:
            tc_sent = torch.zeros(U_a, 1, dtype=torch.float32, device=self.device)
            X1 = torch.cat([tf, a_t.unsqueeze(1), tc_sent], dim=1)
        else:
            X1 = torch.cat([tf, a_t.unsqueeze(1)], dim=1)
        return self._eval_domain_raw(
            X1, ft, 1, None, None, _ic1_mode=self.sweep_mode)

    def _ic2_grid(
        self,
        ft: int,
        ic1_d: torch.Tensor,
        ic1_o: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nm = self._ft_norm[ft]
        lu = self._ft_ylookup[ft]
        ms = self._ft_misc[ft]
        ua = lu["alpha_unique"]
        U_a = len(ua)
        a_t = torch.tensor(ua, dtype=torch.float32, device=self.device)
        a_col = a_t.unsqueeze(1)

        if not self.sweep_mode:
            tc = torch.full((U_a, 1), nm["t_clear"], dtype=torch.float32, device=self.device)
            X2 = torch.cat([tc, a_col], dim=1)
            tbl = self._alpha_grid_y_idx(ft, U_a)
            return self._eval_domain_raw(X2, ft, 2, ic1_d, ic1_o, tbl_idx=tbl)

        tu = ms["tclear_unique"]
        U_tc = len(tu)
        tc_t = torch.tensor(tu, dtype=torch.float32, device=self.device)
        alpha_rep = a_t.unsqueeze(1).expand(U_a, U_tc).reshape(-1)
        tclear_rep = tc_t.unsqueeze(0).expand(U_a, U_tc).reshape(-1)
        X2 = torch.stack([tclear_rep, alpha_rep, tclear_rep], dim=1)
        ic1_d_rep = ic1_d.unsqueeze(1).expand(U_a, U_tc, self.n_gen).reshape(
            U_a * U_tc, self.n_gen)
        ic1_o_rep = ic1_o.unsqueeze(1).expand(U_a, U_tc, self.n_gen).reshape(
            U_a * U_tc, self.n_gen)
        tbl = self._alpha_grid_y_idx(ft, U_a).unsqueeze(1).expand(
            U_a, U_tc).reshape(-1)
        ic2_d_flat, ic2_o_flat = self._eval_domain_raw(
            X2, ft, 2, ic1_d_rep, ic1_o_rep, tbl_idx=tbl)
        return (
            ic2_d_flat.view(U_a, U_tc, self.n_gen),
            ic2_o_flat.view(U_a, U_tc, self.n_gen),
        )

    @torch.no_grad()
    def _rebuild_ic_cache(self):
        for ft in self.fault_types:
            self._rebuild_ic_cache_ft(ft)

    @torch.no_grad()
    def _rebuild_ic_cache_ft(self, ft: int):
        if self._stage2_ic1_frozen and self._ft_ic[ft]["ic1_delta"] is not None:
            ic1_d = self._ft_ic[ft]["ic1_delta"]
            ic1_o = self._ft_ic[ft]["ic1_omega"]
        else:
            ic1_d, ic1_o = self._ic1_grid(ft)
            self._ft_ic[ft]["ic1_delta"] = ic1_d
            self._ft_ic[ft]["ic1_omega"] = ic1_o
        ic2_d, ic2_o = self._ic2_grid(ft, ic1_d, ic1_o)
        self._ft_ic[ft]["ic2_delta"] = ic2_d
        self._ft_ic[ft]["ic2_omega"] = ic2_o

    @torch.no_grad()
    def _rebuild_ic1_only(self, ft: int):
        if self._stage2_ic1_frozen and self._ft_ic[ft]["ic1_delta"] is not None:
            return
        ic1_d, ic1_o = self._ic1_grid(ft)
        self._ft_ic[ft]["ic1_delta"] = ic1_d
        self._ft_ic[ft]["ic1_omega"] = ic1_o


    def NN_eval(
        self,
        X: torch.Tensor,
        ft: int,
        tbl_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nm = self._ft_norm[ft]
        B = X.shape[0]
        t_col = X[:, self.COL_T]
        a_col = X[:, self.COL_ALPHA]

        if self.sweep_mode:
            tc_col = X[:, self.COL_TCLEAR]
            m1 = t_col <= nm["t_fault"]
            m2 = (t_col > nm["t_fault"]) & (t_col <= tc_col)
            m3 = t_col > tc_col
        else:
            m1 = t_col <= nm["t_fault"]
            m2 = (t_col > nm["t_fault"]) & (t_col <= nm["t_clear"])
            m3 = t_col > nm["t_clear"]

        delta = torch.zeros(B, self.n_gen, device=self.device)
        omega = torch.zeros(B, self.n_gen, device=self.device)

        if m1.any():
            dd, ww = self._eval_domain_raw(
                X[m1], ft, 1, None, None, _ic1_mode=self.sweep_mode)
            delta[m1] = dd
            omega[m1] = ww

        if m2.any():
            icd, ico = self._interp_ic1(a_col[m2], ft)
            ti = tbl_idx[m2] if tbl_idx is not None else None
            dd, ww = self._eval_domain_raw(X[m2], ft, 2, icd, ico, tbl_idx=ti)
            delta[m2] = dd
            omega[m2] = ww

        if m3.any():
            tc_m3 = X[m3, self.COL_TCLEAR] if self.sweep_mode else None
            icd, ico = self._interp_ic2(a_col[m3], tc_m3, ft)
            dd, ww = self._eval_domain_raw(X[m3], ft, 3, icd, ico)
            delta[m3] = dd
            omega[m3] = ww

        return delta, omega

    # ------------------------------------------------------------------
    # Collocation and losses
    # ------------------------------------------------------------------

    def _set_colloc_mg_progress(self, frac: float):
        self._colloc_mg_frac = float(np.clip(frac, 0.0, 1.0))

    def _effective_n_colloc(self, domain: int) -> int:
        base = [self.n_colloc_d1, self.n_colloc_d2, self.n_colloc_d3][domain - 1]
        if not self._colloc_mg_enabled:
            return int(base)
        final = self._colloc_mg_final[domain - 1]
        scale = self._colloc_mg_start + self._colloc_mg_frac * (
            final - self._colloc_mg_start)
        return max(1, int(round(float(base) * scale)))

    def _local_bandwidth(self, span: torch.Tensor) -> torch.Tensor:
        bw = self._colloc_local_bandwidth
        if bw <= 0.0:
            return torch.clamp(0.15 * span, min=1e-6)
        return torch.minimum(
            torch.full_like(span, bw),
            torch.clamp(0.15 * span, min=1e-6),
        )

    def _as_sample_vector(self, value, n: int) -> torch.Tensor:
        if torch.is_tensor(value):
            return value
        return torch.full((n,), float(value), dtype=torch.float32, device=self.device)

    def _mix_local_time_samples(
        self,
        t_uniform: torch.Tensor,
        lo,
        hi,
        centers: Sequence,
    ) -> torch.Tensor:
        ratio = self._colloc_local_ratio
        if ratio <= 0.0 or t_uniform.numel() == 0:
            return t_uniform

        n = t_uniform.numel()
        lo_v = self._as_sample_vector(lo, n)
        hi_v = self._as_sample_vector(hi, n)
        span = torch.clamp(hi_v - lo_v, min=1e-6)
        bw = self._local_bandwidth(span)

        if len(centers) == 1:
            center = self._as_sample_vector(centers[0], n)
        else:
            center_a = self._as_sample_vector(centers[0], n)
            center_b = self._as_sample_vector(centers[1], n)
            choose_b = torch.rand(n, device=self.device) < 0.5
            center = torch.where(choose_b, center_b, center_a)

        t_local = center + torch.randn(n, device=self.device) * bw
        t_local = torch.minimum(torch.maximum(t_local, lo_v), hi_v)
        use_local = torch.rand(n, device=self.device) < ratio
        return torch.where(use_local, t_local, t_uniform)

    def _sample_colloc(
        self,
        ft: int,
        n: int,
        domain: int,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        nm = self._ft_norm[ft]

        ar = torch.rand(n, device=self.device) * (nm["a_max"] - nm["a_min"]) + nm["a_min"]
        ac = ar

        if self.sweep_mode:
            tcc = torch.rand(n, device=self.device) * (
                nm["tc_max"] - nm["tc_min"]) + nm["tc_min"]
        else:
            tcc = None

        frac = torch.rand(n, device=self.device)
        if domain == 1:
            t_samp = nm["t_ic"] + frac * (nm["t_fault"] - nm["t_ic"])
        elif domain == 2:
            lo = nm["t_fault"]
            hi = tcc if self.sweep_mode else nm["t_clear"]
            t_samp = lo + frac * (hi - lo)
            t_samp = self._mix_local_time_samples(t_samp, lo, hi, (lo, hi))
        else:
            lo = tcc if self.sweep_mode else nm["t_clear"]
            hi = nm["t_max"]
            t_samp = lo + frac * (hi - lo)
            t_samp = self._mix_local_time_samples(t_samp, lo, hi, (lo,))

        if self.sweep_mode:
            Xc = torch.stack([t_samp, ac, tcc], dim=1)
        else:
            Xc = torch.stack([t_samp, ac], dim=1)
        return Xc.detach().requires_grad_(True), None, None, None

    def _compute_losses_ft(
        self,
        ft: int,
        X_b: torch.Tensor,
        Y_b: torch.Tensor,
        idx_b: torch.Tensor,
        active_domains: Optional[set] = None,
        live_ic: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if active_domains is None:
            active_domains = {1, 2, 3}

        nm = self._ft_norm[ft]
        lu = self._ft_ylookup[ft]
        ms = self._ft_misc[ft]
        ic = self._ft_ic[ft]

        if live_ic:
            ic1_d, ic1_o = self._ic1_grid(ft)
            ic2_d, ic2_o = self._ic2_grid(ft, ic1_d, ic1_o)
            ic["ic1_delta"] = ic1_d
            ic["ic1_omega"] = ic1_o
            ic["ic2_delta"] = ic2_d
            ic["ic2_omega"] = ic2_o
        else:
            if ic["ic1_delta"] is None or ic["ic2_delta"] is None:
                self._rebuild_ic_cache_ft(ft)

        t_b = X_b[:, self.COL_T]
        if self.sweep_mode:
            tc_b = X_b[:, self.COL_TCLEAR]
            m1 = t_b <= nm["t_fault"]
            m2 = (t_b > nm["t_fault"]) & (t_b <= tc_b)
            m3 = t_b > tc_b
        else:
            m1 = t_b <= nm["t_fault"]
            m2 = (t_b > nm["t_fault"]) & (t_b <= nm["t_clear"])
            m3 = t_b > nm["t_clear"]

        L_dd = torch.tensor(0.0, device=self.device)
        L_do = torch.tensor(0.0, device=self.device)
        L_Rd = torch.tensor(0.0, device=self.device)
        L_Ro = torch.tensor(0.0, device=self.device)
        n_active = 0

        domain_masks = [(m1, 1), (m2, 2), (m3, 3)]
        for mask, dom in domain_masks:
            if dom not in active_domains or not mask.any():
                continue

            X_sub = X_b[mask]
            a_sub = X_sub[:, self.COL_ALPHA]
            tc_sub = X_sub[:, self.COL_TCLEAR] if self.sweep_mode else None

            if dom == 1:
                icd = ico = None
                tbl_sub = None
            elif dom == 2:
                icd, ico = self._interp_ic1(a_sub, ft)
                tbl_sub = None
            else:
                icd, ico = self._interp_ic2(a_sub, tc_sub, ft)
                tbl_sub = None

            delta, omega = self._eval_domain_raw(
                X_sub, ft, dom, icd, ico, tbl_idx=tbl_sub,
                _ic1_mode=(dom == 1 and self.sweep_mode))

            xi_d = ms["xi_delta"]
            xi_o = ms["xi_omega"]
            L_dd = L_dd + torch.mean(((delta - Y_b[mask][:, :self.n_gen]) / xi_d) ** 2)
            L_do = L_do + torch.mean(((omega - Y_b[mask][:, self.n_gen:]) / xi_o) ** 2)

            if self.use_data_residual:
                rd_d, ro_d = self._swing_residuals(
                    ft, X_sub, delta, omega, dom, tbl_sub if dom > 1 else None)
            else:
                rd_d = ro_d = None

            nc = self._effective_n_colloc(dom)
            Xc, tbl_c, flat_c, a_ic_c = self._sample_colloc(ft, nc, dom)
            if dom == 1:
                icd_c = ico_c = None
                tbl_c_use = None
            elif dom == 2:
                icd_c, ico_c = self._interp_ic1(Xc[:, self.COL_ALPHA], ft)
                tbl_c_use = None
            else:
                tc_c = Xc[:, self.COL_TCLEAR] if self.sweep_mode else None
                icd_c, ico_c = self._interp_ic2(Xc[:, self.COL_ALPHA], tc_c, ft)
                tbl_c_use = None

            dc, oc = self._eval_domain_raw(
                Xc, ft, dom, icd_c, ico_c, tbl_idx=tbl_c_use,
                _ic1_mode=(dom == 1 and self.sweep_mode))
            rd_c, ro_c = self._swing_residuals(
                ft, Xc, dc, oc, dom, tbl_c_use if dom > 1 else None)

            if self.use_data_residual:
                L_Rd = L_Rd + 0.5 * (rd_d + rd_c)
                L_Ro = L_Ro + 0.5 * (ro_d + ro_c)
            else:
                L_Rd = L_Rd + rd_c
                L_Ro = L_Ro + ro_c
            n_active += 1

        if n_active > 1:
            L_dd = L_dd / n_active
            L_do = L_do / n_active
            L_Rd = L_Rd / n_active
            L_Ro = L_Ro / n_active

        return L_dd, L_do, L_Rd, L_Ro

    def _get_batch_idx(self, ft: int) -> torch.Tensor:
        N = self._ft_data[ft]["N"]
        if self.batch_size >= N:
            return torch.arange(N, dtype=torch.int64, device=self.device)
        if self.batch_sample_with_replacement:
            return torch.randint(
                low=0,
                high=N,
                size=(self.batch_size,),
                dtype=torch.int64,
                device=self.device,
            )
        return torch.randperm(N, device=self.device)[:self.batch_size]

    def _get_lbfgs_batch_idx(self, ft: int) -> torch.Tensor:
        N = self._ft_data[ft]["N"]
        if N > self.lbfgs_batch:
            return torch.randperm(N, device=self.device)[:self.lbfgs_batch]
        return torch.arange(N, dtype=torch.int64, device=self.device)

    def loss_func(
        self,
        loss_weights: Optional[Tuple[float, float, float, float]] = None,
        ft_mask: Optional[List[int]] = None,
        ft_loss_mult: Optional[Dict[int, float]] = None,
        active_domains: Optional[set] = None,
        live_ic: bool = True,
        batch_idx_dict: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w_dd, w_do, w_rd, w_ro = loss_weights or self.default_loss_weights
        fts = ft_mask if ft_mask is not None else self.fault_types
        mult = ft_loss_mult or {}

        total = torch.tensor(0.0, device=self.device)
        total_weight = 0.0
        ldd_s = torch.tensor(0.0, device=self.device)
        ldo_s = torch.tensor(0.0, device=self.device)
        lrd_s = torch.tensor(0.0, device=self.device)
        lro_s = torch.tensor(0.0, device=self.device)

        for ft in fts:
            d = self._ft_data[ft]
            idx = (
                batch_idx_dict[ft]
                if batch_idx_dict is not None and ft in batch_idx_dict
                else self._get_batch_idx(ft)
            )
            X_b = d["X_full"][idx].detach().requires_grad_(True)
            Y_b = d["Y_full"][idx]
            L_dd, L_do, L_Rd, L_Ro = self._compute_losses_ft(
                ft, X_b, Y_b, idx,
                active_domains=active_domains,
                live_ic=live_ic,
            )
            ft_weight = mult.get(ft, 1.0)
            total_weight += float(ft_weight)
            total = total + ft_weight * (
                w_dd * L_dd + w_do * L_do + w_rd * L_Rd + w_ro * L_Ro)
            ldd_s = ldd_s + L_dd
            ldo_s = ldo_s + L_do
            lrd_s = lrd_s + L_Rd
            lro_s = lro_s + L_Ro

        n = max(len(fts), 1)
        total = total / max(total_weight, 1e-12)
        return total, ldd_s / n, ldo_s / n, lrd_s / n, lro_s / n

    def _loss_grad_norm(self, loss, params, retain_graph=True):
        grads = torch.autograd.grad(
            loss, params, retain_graph=retain_graph, allow_unused=True)
        total = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        for g in grads:
            if g is not None:
                total = total + torch.sum(g.detach() ** 2)
        return torch.sqrt(total).detach()

    def calibrate_loss_weights(
        self,
        n_epochs: int = 100,
        ft_mask: Optional[List[int]] = None,
        ft_loss_mult: Optional[Dict[int, float]] = None,
        set_default: bool = True,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """
        Dry-run gradient-norm calibration for residual weights.

        Network parameters are not updated. Data weights remain fixed at the
        current default values; residual weights are chosen so their mean
        gradient norms roughly match data-gradient norms.
        """
        fts = ft_mask if ft_mask is not None else self.fault_types
        was_training = self.training
        self.train()
        dd_list, do_list, rd_list, ro_list = [], [], [], []
        gdd_list, gdo_list, grd_list, gro_list = [], [], [], []
        active_params = [p for p in self._nn_params if p.requires_grad]

        try:
            for _ in range(n_epochs):
                total_dd = total_do = total_rd = total_ro = None
                for ft in fts:
                    d = self._ft_data[ft]
                    idx = self._get_batch_idx(ft)
                    X_b = d["X_full"][idx].detach().requires_grad_(True)
                    Y_b = d["Y_full"][idx]
                    L_dd, L_do, L_Rd, L_Ro = self._compute_losses_ft(
                        ft, X_b, Y_b, idx, live_ic=True)
                    m = 1.0 if ft_loss_mult is None else ft_loss_mult.get(ft, 1.0)
                    if total_dd is None:
                        total_dd = m * L_dd
                        total_do = m * L_do
                        total_rd = m * L_Rd
                        total_ro = m * L_Ro
                    else:
                        total_dd = total_dd + m * L_dd
                        total_do = total_do + m * L_do
                        total_rd = total_rd + m * L_Rd
                        total_ro = total_ro + m * L_Ro
                total_dd = total_dd / len(fts)
                total_do = total_do / len(fts)
                total_rd = total_rd / len(fts)
                total_ro = total_ro / len(fts)
                dd_list.append(total_dd.detach().item())
                do_list.append(total_do.detach().item())
                rd_list.append(total_rd.detach().item())
                ro_list.append(total_ro.detach().item())
                gdd_list.append(self._loss_grad_norm(total_dd, active_params).item())
                gdo_list.append(self._loss_grad_norm(total_do, active_params).item())
                grd_list.append(self._loss_grad_norm(total_rd, active_params).item())
                gro_list.append(self._loss_grad_norm(total_ro, active_params, retain_graph=False).item())
        finally:
            self.train(was_training)

        w_dd, w_do, _, _ = self.default_loss_weights
        mean_gdd = float(np.mean(gdd_list))
        mean_gdo = float(np.mean(gdo_list))
        mean_grd = float(np.mean(grd_list))
        mean_gro = float(np.mean(gro_list))
        w_rd = (w_dd * mean_gdd) / max(mean_grd, 1e-12)
        w_ro = (w_do * mean_gdo) / max(mean_gro, 1e-12)

        if set_default:
            self.default_loss_weights = (w_dd, w_do, w_rd, w_ro)

        result = {
            "w_dd": w_dd,
            "w_do": w_do,
            "w_rd": w_rd,
            "w_ro": w_ro,
            "mean_dd": float(np.mean(dd_list)),
            "mean_do": float(np.mean(do_list)),
            "mean_Rd": float(np.mean(rd_list)),
            "mean_Ro": float(np.mean(ro_list)),
            "mean_grad_dd": mean_gdd,
            "mean_grad_do": mean_gdo,
            "mean_grad_Rd": mean_grd,
            "mean_grad_Ro": mean_gro,
        }
        if verbose:
            print("[MoE] Calibration:")
            for k, v in result.items():
                print(f"  {k}: {v:.3e}" if isinstance(v, float) else f"  {k}: {v}")
            if set_default:
                print(f"[MoE] default_loss_weights -> {self.default_loss_weights}")
        return result

    # ------------------------------------------------------------------
    # Baseline-aligned staged training
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _rebuild_ic_cache_nograd(self):
        """Compatibility alias matching the single-fault PINN API."""
        self._rebuild_ic_cache()

    def _active_trainable_params(self) -> List[torch.nn.Parameter]:
        """Return unique parameters that are currently trainable."""
        seen = set()
        active: List[torch.nn.Parameter] = []
        for p in self._nn_params:
            if not p.requires_grad:
                continue
            marker = id(p)
            if marker in seen:
                continue
            seen.add(marker)
            active.append(p)
        return active

    def _set_trainable_domains(
        self,
        d1: bool = True,
        d2: bool = True,
        d3: bool = True,
    ):
        """
        Freeze/unfreeze domain-specific MoE pieces.

        D1 is exact and has no learned neck or head. The shared trunk is
        trainable whenever D2 or D3 is active.
        """
        d1 = False
        trunk_on = bool(d2 or d3)
        for p in self.trunk.parameters():
            p.requires_grad_(trunk_on)

        for idx, neck in enumerate(self.necks, start=1):
            flag = {1: d1, 2: d2, 3: d3}[idx]
            for p in neck.parameters():
                p.requires_grad_(flag)

        for ft in self.fault_types:
            eg = self.expert_groups[str(ft)]
            for p in eg.head_d1.parameters():
                p.requires_grad_(d1)
            for p in eg.head_d2.parameters():
                p.requires_grad_(d2)
            for p in eg.head_d3.parameters():
                p.requires_grad_(d3)

    def _make_adam(self, lr: float = 1e-3) -> torch.optim.Adam:
        active = self._active_trainable_params()
        if not active:
            raise RuntimeError("No trainable MoE parameters for this stage.")
        return torch.optim.Adam(active, lr=lr)

    def _compute_data_loss_only(
        self,
        ft_mask: Optional[List[int]] = None,
        max_points_per_fault: Optional[int] = None,
    ) -> torch.Tensor:
        """Normalized data loss, used for training diagnostics.

        By default this uses at most ``self.diagnostic_max_points`` samples per
        fault type.  It is a logging metric only; training batches are not
        affected.  Set ``max_points_per_fault=0`` to force a full-dataset pass.
        """
        was_training = self.training
        self.eval()
        fts = ft_mask if ft_mask is not None else self.fault_types
        losses = []
        if max_points_per_fault is None:
            max_points_per_fault = self.diagnostic_max_points
        try:
            self._rebuild_ic_cache()
            with torch.no_grad():
                for ft in fts:
                    d = self._ft_data[ft]
                    ms = self._ft_misc[ft]
                    N = d["N"]
                    if max_points_per_fault is not None and max_points_per_fault > 0 and N > max_points_per_fault:
                        idx = torch.randint(
                            low=0,
                            high=N,
                            size=(int(max_points_per_fault),),
                            dtype=torch.int64,
                            device=self.device,
                        )
                        X_eval = d["X_full"][idx]
                        target = d["Y_full"][idx]
                    else:
                        X_eval = d["X_full"]
                        target = d["Y_full"]
                    delta, omega = self.NN_eval(X_eval, ft)
                    d_err = (delta - target[:, :self.n_gen]) / ms["xi_delta"]
                    o_err = (omega - target[:, self.n_gen:]) / ms["xi_omega"]
                    losses.append(torch.mean(d_err ** 2) + torch.mean(o_err ** 2))
        finally:
            self.train(was_training)
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=self.device)

    def _run_adam_stage(
        self,
        n_iter: int,
        lr: float,
        stage_name: str,
        active_domains: Optional[set],
        loss_weights: Optional[Tuple[float, float, float, float]] = None,
        ft_loss_mult: Optional[Dict[int, float]] = None,
    ):
        opt = self._make_adam(lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(n_iter, 1), eta_min=lr * 1e-2)
        dom_str = str(sorted(active_domains)) if active_domains else "all"
        self._set_colloc_mg_progress(0.0)
        eff_colloc = tuple(self._effective_n_colloc(d) for d in (1, 2, 3))
        print(
            f"[MoE STAGE {stage_name}] {n_iter} Adam epochs  "
            f"lr={lr}  domains={dom_str}  batch={self.batch_size}  "
            f"colloc_start={eff_colloc}")

        for epoch in range(1, n_iter + 1):
            self._set_colloc_mg_progress(epoch / max(n_iter, 1))
            opt.zero_grad()
            total, ldd, ldo, lrd, lro = self.loss_func(
                loss_weights=loss_weights,
                ft_loss_mult=ft_loss_mult,
                active_domains=active_domains,
                live_ic=True,
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(self._active_trainable_params(), max_norm=1.0)
            opt.step()
            sched.step()

            if epoch % 500 == 0:
                full_data_loss = self._compute_data_loss_only()
                print(
                    f"  [{stage_name}] ep {epoch:6d}"
                    f" | total {total.item():.3e}"
                    f" | Ldelta_data {ldd.item():.3e}"
                    f" Lomega_data {ldo.item():.3e}"
                    f" | LRd {lrd.item():.3e} LRo {lro.item():.3e}"
                    f" | full {full_data_loss.item():.3e}"
                    f" | lr {sched.get_last_lr()[0]:.2e}")

        self._rebuild_ic_cache()
        self._set_colloc_mg_progress(1.0)

    def train_staged(
        self,
        n1: int = 300,
        n2: int = 3000,
        n3: int = 8000,
        n4: int = 45000,
        lr1: float = 1e-3,
        lr2: float = 1e-3,
        lr3: float = 7e-4,
        lr4: float = 7e-5,
        lbfgs: bool = False,
        stage3_all_domains: bool = False,
        stage4_batch_size: Optional[int] = None,
        stage4_batch_multiplier: float = 2.0,
        loss_weights: Optional[Tuple[float, float, float, float]] = None,
        ft_loss_mult: Optional[Dict[int, float]] = None,
    ):
        """
        Baseline-aligned staged MoE training.

        This mirrors ``ESPINN.train_staged``. D1 is exact and has no
        optimizer stage, so the ``n1`` budget is used as an initial D2
        warm-up. D3 then warms up with live IC2 before joint D2+D3 tuning.
        """
        weights = loss_weights or self.default_loss_weights
        print(f"\n{'=' * 60}")
        print(
            f"  MoE staged training  N={self.N}  sweep={self.sweep_mode}  "
            f"fault_types={self.fault_types}")
        print(f"  Stages: n1={n1} n2={n2} n3={n3} n4={n4}  LBFGS={lbfgs}")
        print(f"  Loss weights: w_dd={weights[0]} w_do={weights[1]} "
              f"w_pd={weights[2]} w_po={weights[3]}")
        print(f"{'=' * 60}\n")

        if n1 > 0:
            self._set_trainable_domains(d1=False, d2=True, d3=False)
            self._run_adam_stage(
                n1, lr1, "1:D2Warmup", {2},
                loss_weights=weights, ft_loss_mult=ft_loss_mult)

        if n2 > 0:
            self._set_trainable_domains(d1=False, d2=True, d3=False)
            self._run_adam_stage(
                n2, lr2, "2:D2", {2},
                loss_weights=weights, ft_loss_mult=ft_loss_mult)

        if n3 > 0:
            self._set_trainable_domains(d1=False, d2=True, d3=True)
            domains = {2, 3} if stage3_all_domains else {3}
            stage3_name = "3:D2+D3" if stage3_all_domains else "3:D3Only"
            self._run_adam_stage(
                n3, lr3, stage3_name, domains,
                loss_weights=weights, ft_loss_mult=ft_loss_mult)

        if n4 > 0:
            self._set_trainable_domains(d1=False, d2=True, d3=True)
            old_batch_size = self.batch_size
            if stage4_batch_size is None:
                new_batch_size = int(np.ceil(old_batch_size * float(stage4_batch_multiplier)))
            else:
                new_batch_size = int(stage4_batch_size)
            new_batch_size = max(1, min(self.N, new_batch_size))
            try:
                self.batch_size = new_batch_size
                if self.batch_size != old_batch_size:
                    print(f"[MoE STAGE 4] temporary batch_size: {old_batch_size} -> {self.batch_size}")
                self._run_adam_stage(
                    n4, lr4, "4:JointD2+D3", {2, 3},
                    loss_weights=weights, ft_loss_mult=ft_loss_mult)
            finally:
                self.batch_size = old_batch_size

        self._set_trainable_domains(d1=False, d2=True, d3=True)
        if lbfgs:
            self._run_lbfgs(loss_weights=weights, ft_loss_mult=ft_loss_mult)

    def _run_lbfgs(
        self,
        loss_weights: Optional[Tuple[float, float, float, float]] = None,
        ft_loss_mult: Optional[Dict[int, float]] = None,
        lbfgs_seed: int = 12345,
    ):
        """Deterministic mini-batch L-BFGS, kept aligned with MoE loss_func."""
        weights = loss_weights or self.default_loss_weights
        fixed_batches = {ft: self._get_lbfgs_batch_idx(ft) for ft in self.fault_types}
        self.optimizer_LBFGS = torch.optim.LBFGS(
            self._active_trainable_params(),
            lr=1.0,
            max_iter=self.lbfgs_max_iter,
            max_eval=self.lbfgs_max_iter * 2,
            history_size=50,
            tolerance_grad=1e-7,
            line_search_fn="strong_wolfe",
        )
        print(
            f"[MoE LBFGS] max_iter={self.lbfgs_max_iter} "
            f"batch={self.lbfgs_batch} deterministic seed={lbfgs_seed}")
        counter = {"n": 0}

        def closure():
            counter["n"] += 1
            torch.manual_seed(lbfgs_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(lbfgs_seed)
            self.optimizer_LBFGS.zero_grad()
            total, *_ = self.loss_func(
                loss_weights=weights,
                ft_loss_mult=ft_loss_mult,
                live_ic=True,
                batch_idx_dict=fixed_batches,
            )
            total.backward()
            return total

        self.optimizer_LBFGS.step(closure)
        self._rebuild_ic_cache()
        full_data_loss = self._compute_data_loss_only()
        print(
            f"[MoE LBFGS] done  closure_calls={counter['n']} "
            f"full_data_loss={full_data_loss.item():.3e}")

    # ------------------------------------------------------------------
    # Single-stage training APIs
    # ------------------------------------------------------------------

    def train_warmup(
        self,
        n_epochs: int = 100,
        loss_weights: Optional[Tuple[float, float, float, float]] = None,
        ft0: int = 0,
    ):
        assert ft0 in self.fault_types, "train_warmup() requires ft0 in fault_types."
        print(f"[MoE] Stage 0 warm-up ft={ft0} | epochs={n_epochs}")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_Adam, T_max=max(n_epochs, 1), eta_min=1e-5)

        for epoch in range(n_epochs):
            self._set_colloc_mg_progress((epoch + 1) / max(n_epochs, 1))
            self.optimizer_Adam.zero_grad()
            total, ldd, ldo, lrd, lro = self.loss_func(
                loss_weights=loss_weights,
                ft_mask=[ft0],
                live_ic=True,
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(self._nn_params, max_norm=1.0)
            self.optimizer_Adam.step()
            scheduler.step()
            if (epoch + 1) % max(1, n_epochs // 4) == 0:
                print(
                    f"  Warmup {epoch + 1:5d}/{n_epochs}"
                    f" | total {total.item():.3e}"
                    f" | Lδd {ldd.item():.3e} Lωd {ldo.item():.3e}"
                    f" | LRd {lrd.item():.3e} LRo {lro.item():.3e}"
                    f" | lr {scheduler.get_last_lr()[0]:.2e}")

        for pg in self.optimizer_Adam.param_groups:
            pg["lr"] = self._adam_init_lr
        self._rebuild_ic_cache()
        self._set_colloc_mg_progress(1.0)
        print(f"[MoE] Stage 0 done. Adam lr reset to {self._adam_init_lr}.\n")

    def train_model(
        self,
        nIter: int = 5000,
        lbfgs: bool = True,
        loss_weights: Optional[Tuple[float, float, float, float]] = None,
        ft_loss_mult: Optional[Dict[int, float]] = None,
        live_ic: bool = True,
        lbfgs_seed: int = 12345,
    ):
        weights = loss_weights or self.default_loss_weights
        mult_str = str(ft_loss_mult) if ft_loss_mult else "uniform"
        print(
            f"[MoE] Stage 1 joint Adam | epochs={nIter} "
            f"| sweep={self.sweep_mode} | ft_mult={mult_str} "
            f"| weights={weights} | live_ic={live_ic}")

        self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_Adam, T_max=max(nIter, 1), eta_min=1e-5)

        for epoch in range(nIter):
            self._set_colloc_mg_progress((epoch + 1) / max(nIter, 1))
            self.optimizer_Adam.zero_grad()
            total, ldd, ldo, lrd, lro = self.loss_func(
                loss_weights=weights,
                ft_loss_mult=ft_loss_mult,
                live_ic=live_ic,
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(self._nn_params, max_norm=1.0)
            self.optimizer_Adam.step()
            self._scheduler.step()
            if (epoch + 1) % 500 == 0:
                print(
                    f"Epoch {epoch + 1:6d}"
                    f" | total {total.item():.3e}"
                    f" | Lδd {ldd.item():.3e} Lωd {ldo.item():.3e}"
                    f" | LRd {lrd.item():.3e} LRo {lro.item():.3e}"
                    f" | lr {self._scheduler.get_last_lr()[0]:.2e}")

        self._rebuild_ic_cache()
        self._set_colloc_mg_progress(1.0)
        if not lbfgs:
            print("[MoE] L-BFGS skipped.\n")
            return

        fixed_batches = {ft: self._get_lbfgs_batch_idx(ft) for ft in self.fault_types}
        print(
            f"[MoE] L-BFGS | max_iter={self.lbfgs_max_iter} "
            f"| deterministic seed={lbfgs_seed}")
        counter = {"n": 0}

        def closure():
            counter["n"] += 1
            torch.manual_seed(lbfgs_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(lbfgs_seed)
            self.optimizer_LBFGS.zero_grad()
            total, *_ = self.loss_func(
                loss_weights=weights,
                ft_loss_mult=ft_loss_mult,
                live_ic=live_ic,
                batch_idx_dict=fixed_batches,
            )
            total.backward()
            return total

        self.optimizer_LBFGS.step(closure)
        self._rebuild_ic_cache()
        print(f"[MoE] L-BFGS done | calls={counter['n']}\n")

    def stage2_finetune(
        self,
        n_iter: int = 2000,
        loss_weights: Optional[Tuple[float, float, float, float]] = None,
        ft_epochs: Optional[Dict[int, int]] = None,
        lr: float = 1e-4,
    ):
        weights = loss_weights or self.default_loss_weights
        if ft_epochs is None:
            ft_epochs = {ft: n_iter for ft in self.fault_types}

        for p in self.trunk.parameters():
            p.requires_grad_(False)
        for neck in self.necks:
            for p in neck.parameters():
                p.requires_grad_(False)
        for ft in self.fault_types:
            for p in self.expert_groups[str(ft)].head_d1.parameters():
                p.requires_grad_(False)

        self._stage2_ic1_frozen = False
        with torch.no_grad():
            for ft in self.fault_types:
                self._rebuild_ic1_only(ft)
        self._stage2_ic1_frozen = True
        print("[MoE] Stage 2: trunk + necks + head_d1 frozen.")

        optimizers: Dict[int, torch.optim.Optimizer] = {}
        schedulers: Dict[int, torch.optim.lr_scheduler._LRScheduler] = {}
        active_fts = [ft for ft in self.fault_types if ft_epochs.get(ft, n_iter) > 0]
        shared_d3_opt: Optional[torch.optim.Optimizer] = None
        if self.shared_d3 and self._shared_d3_head is not None:
            shared_d3_opt = torch.optim.Adam(list(self._shared_d3_head.parameters()), lr=lr)

        for ft in active_fts:
            eg = self.expert_groups[str(ft)]
            params = list(eg.head_d2.parameters())
            if not (self.shared_d3 and self._shared_d3_head is not None):
                params += list(eg.head_d3.parameters())
            optimizers[ft] = torch.optim.Adam(params, lr=lr)
            schedulers[ft] = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizers[ft], T_max=max(ft_epochs.get(ft, n_iter), 1), eta_min=lr * 1e-2)

        max_iter = max((ft_epochs.get(ft, n_iter) for ft in self.fault_types), default=0)
        w_dd, w_do, w_rd, w_ro = weights

        for epoch in range(max_iter):
            active_this_epoch = [
                ft for ft in active_fts
                if ft in optimizers and epoch < ft_epochs.get(ft, n_iter)
            ]

            if shared_d3_opt is not None and active_this_epoch:
                shared_d3_opt.zero_grad()

            for ft in active_this_epoch:
                d = self._ft_data[ft]
                idx = self._get_batch_idx(ft)
                X_b = d["X_full"][idx].detach().requires_grad_(True)
                Y_b = d["Y_full"][idx]

                optimizers[ft].zero_grad()
                L_dd, L_do, L_Rd, L_Ro = self._compute_losses_ft(
                    ft, X_b, Y_b, idx, live_ic=True)
                loss_ft = w_dd * L_dd + w_do * L_do + w_rd * L_Rd + w_ro * L_Ro
                loss_ft.backward()

                eg = self.expert_groups[str(ft)]
                clip_params = list(eg.head_d2.parameters())
                if not (self.shared_d3 and self._shared_d3_head is not None):
                    clip_params += list(eg.head_d3.parameters())
                torch.nn.utils.clip_grad_norm_(clip_params, max_norm=1.0)
                optimizers[ft].step()
                schedulers[ft].step()

            if shared_d3_opt is not None and active_this_epoch:
                torch.nn.utils.clip_grad_norm_(
                    list(self._shared_d3_head.parameters()), max_norm=1.0)
                shared_d3_opt.step()

            if (epoch + 1) % 500 == 0:
                parts = [f"Stage2 epoch {epoch + 1:5d}"]
                for ft in sorted(optimizers.keys()):
                    if epoch < ft_epochs.get(ft, n_iter):
                        parts.append(f"ft{ft} lr={schedulers[ft].get_last_lr()[0]:.2e}")
                print(" | ".join(parts))

        self._stage2_ic1_frozen = False
        for p in self.parameters():
            p.requires_grad_(True)
        self._rebuild_ic_cache()
        print("[MoE] Stage 2 done.\n")

    # ------------------------------------------------------------------
    # Prediction, diagnostics, serialisation
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray, fault_type: int) -> Tuple[np.ndarray, np.ndarray]:
        assert fault_type in self.fault_types, (
            f"fault_type={fault_type} not in {self.fault_types}")
        was_training = self.training
        self.eval()
        try:
            self._rebuild_ic_cache()
            Xt = torch.tensor(
                X.astype(np.float32), dtype=torch.float32, device=self.device)
            with torch.no_grad():
                d, w = self.NN_eval(Xt, fault_type)
            return d.cpu().numpy(), w.cpu().numpy()
        finally:
            self.train(was_training)


    def save(self, path: str = "pinn_moe.pt", include_data: bool = True):
        ft_phys_np = {}
        ft_ylookup_np = {}
        ft_train_data = {}
        ft_misc_np = {}

        for ft in self.fault_types:
            ph = self._ft_phys[ft]
            ph_ser = {}
            for k, v in ph.items():
                if k.startswith("_"):
                    ph_ser[k] = v
                elif isinstance(v, torch.Tensor):
                    ph_ser[k] = v.detach().cpu().numpy()
                else:
                    ph_ser[k] = v
            ft_phys_np[ft] = ph_ser

            lu = self._ft_ylookup[ft]
            ft_ylookup_np[ft] = {
                "alpha_unique": lu["alpha_unique"],
                "Ymag_table": lu["Ymag_table"].detach().cpu().numpy(),
                "Yphi_table": lu["Yphi_table"].detach().cpu().numpy(),
                "fault_idx_full": lu["fault_idx_full"].detach().cpu().numpy(),
                "alpha_idx_full": lu["alpha_idx_full"].detach().cpu().numpy(),
            }

            if include_data:
                d = self._ft_data[ft]
                ft_train_data[ft] = {
                    "X_full": d["X_full"].detach().cpu().numpy(),
                    "Y_full": d["Y_full"].detach().cpu().numpy(),
                }

            ms = self._ft_misc[ft]
            ft_misc_np[ft] = {
                "tclear_unique": ms["tclear_unique"],
                "xi_delta": ms["xi_delta"].detach().cpu().numpy(),
                "xi_omega": ms["xi_omega"].detach().cpu().numpy(),
                "xi_delta_work": ms["xi_delta_work"].detach().cpu().numpy(),
                "xi_omega_work": ms["xi_omega_work"].detach().cpu().numpy(),
                "res_delta_scale": ms["res_delta_scale"].detach().cpu().numpy(),
                "res_omega_scale": ms["res_omega_scale"].detach().cpu().numpy(),
            }

        ck = {
            "model_state": self.state_dict(),
            "fault_types": self.fault_types,
            "sweep_mode": self.sweep_mode,
            "shared_d3": self.shared_d3,
            "n_gen": self.n_gen,
            "n_out": self.n_out,
            "n_feat_in": self.n_feat_in,
            "layers_trunk": self.layers_trunk,
            "layers_expert": self.layers_expert,
            "domain_emb_dim": self.domain_emb_dim,
            "neck_hidden": self.neck_hidden,
            "siren_w0": self.siren_w0,
            "default_loss_weights": self.default_loss_weights,
            "batch_sample_with_replacement": self.batch_sample_with_replacement,
            "diagnostic_max_points": self.diagnostic_max_points,
            "use_data_residual": self.use_data_residual,
            "colloc_mg_enabled": self._colloc_mg_enabled,
            "colloc_mg_start": self._colloc_mg_start,
            "colloc_mg_final": self._colloc_mg_final,
            "colloc_local_ratio": self._colloc_local_ratio,
            "colloc_local_bandwidth": self._colloc_local_bandwidth,
            "taylor_gate_scale": self._taylor_gate_scale,
            "taylor_gate_power": self._taylor_gate_power,
            "detach_taylor_coeffs": self._detach_taylor_coeffs,
            "ft_norm": {ft: dict(self._ft_norm[ft]) for ft in self.fault_types},
            "ft_params": {
                ft: {
                    k: v for k, v in self._params[ft].items()
                    if isinstance(v, (int, float, str, list, tuple, type(None), complex))
                }
                for ft in self.fault_types
            },
            "ft_phys_np": ft_phys_np,
            "ft_ylookup_np": ft_ylookup_np,
            "ft_misc_np": ft_misc_np,
            "revision": "causal-d2-exact-d1-fixed-gate-v1",
        }
        if include_data:
            ck["ft_train_data"] = ft_train_data
        torch.save(ck, path)
        print(f"[MoE] saved -> {path}  (include_data={include_data})")

    def load(
        self,
        path: str = "pinn_moe.pt",
        restore_data: bool = False,
        strict_check: bool = True,
    ):
        ck = torch.load(path, map_location=self.device, weights_only=False)

        problems = []
        if ck.get("revision") != "causal-d2-exact-d1-fixed-gate-v1":
            problems.append(
                "checkpoint predates the causal-D2/exact-D1/fixed-gate model "
                f"revision (checkpoint={ck.get('revision')!r})")
        if list(ck["fault_types"]) != list(self.fault_types):
            problems.append(
                f"fault_types mismatch: checkpoint={ck['fault_types']}, "
                f"current={self.fault_types}")
        if bool(ck["sweep_mode"]) != bool(self.sweep_mode):
            problems.append(
                f"sweep_mode mismatch: checkpoint={ck['sweep_mode']}, "
                f"current={self.sweep_mode}")
        if bool(ck["shared_d3"]) != bool(self.shared_d3):
            problems.append(
                f"shared_d3 mismatch: checkpoint={ck['shared_d3']}, "
                f"current={self.shared_d3}")
        if int(ck["n_gen"]) != int(self.n_gen):
            problems.append(
                f"n_gen mismatch: checkpoint={ck['n_gen']}, current={self.n_gen}")
        if int(ck["n_feat_in"]) != int(self.n_feat_in):
            problems.append(
                f"n_feat_in mismatch: checkpoint={ck['n_feat_in']}, "
                f"current={self.n_feat_in}")
        if int(ck["domain_emb_dim"]) != int(self.domain_emb_dim):
            problems.append(
                f"domain_emb_dim mismatch: checkpoint={ck['domain_emb_dim']}, "
                f"current={self.domain_emb_dim}")
        if int(ck["neck_hidden"]) != int(self.neck_hidden):
            problems.append(
                f"neck_hidden mismatch: checkpoint={ck['neck_hidden']}, "
                f"current={self.neck_hidden}")
        if ck.get("layers_trunk") is not None and list(ck["layers_trunk"]) != self.layers_trunk:
            problems.append(
                f"layers_trunk mismatch: checkpoint={ck['layers_trunk']}, "
                f"current={self.layers_trunk}")
        if ck.get("layers_expert") is not None and list(ck["layers_expert"]) != self.layers_expert:
            problems.append(
                f"layers_expert mismatch: checkpoint={ck['layers_expert']}, "
                f"current={self.layers_expert}")
        if problems:
            msg = (
                "[MoE load] Structural mismatch:\n  - "
                + "\n  - ".join(problems)
                + "\nReconstruct the MoE with matching architecture and fault tasks."
            )
            if strict_check:
                raise RuntimeError(msg)
            warnings.warn(msg)

        self.default_loss_weights = tuple(ck.get(
            "default_loss_weights", self.default_loss_weights))
        self.batch_sample_with_replacement = bool(ck.get(
            "batch_sample_with_replacement", self.batch_sample_with_replacement))
        self.diagnostic_max_points = ck.get(
            "diagnostic_max_points", self.diagnostic_max_points)
        self.use_data_residual = bool(ck.get(
            "use_data_residual", self.use_data_residual))
        if "colloc_mg_enabled" in ck:
            self._colloc_mg_enabled = bool(ck["colloc_mg_enabled"])
            self._colloc_mg_start = float(ck["colloc_mg_start"])
            self._colloc_mg_final = tuple(float(x) for x in ck["colloc_mg_final"])
            self._colloc_local_ratio = float(ck["colloc_local_ratio"])
            self._colloc_local_bandwidth = float(ck["colloc_local_bandwidth"])
            self._colloc_mg_frac = 1.0
        self._taylor_gate_scale = max(float(ck.get(
            "taylor_gate_scale", self._taylor_gate_scale)), 1e-6)
        self._taylor_gate_power = ck.get("taylor_gate_power", self._taylor_gate_power)
        self._detach_taylor_coeffs = ck.get(
            "detach_taylor_coeffs", self._detach_taylor_coeffs)

        if restore_data and "ft_train_data" not in ck:
            raise RuntimeError(
                "[MoE load] restore_data=True but checkpoint has no ft_train_data. "
                "Save with include_data=True or re-init with the desired data.")

        tensor_keys = {
            "delta0", "omega0", "H", "D", "wb", "V",
            "Ymag_pre", "Yphi_pre", "Ymag_post", "Yphi_post",
            "Y_bus_real", "Y_bus_imag", "Pm0",
        }

        if restore_data:
            self.fault_types = list(ck["fault_types"])
            self.sweep_mode = ck["sweep_mode"]
            self.shared_d3 = ck["shared_d3"]
            self.n_gen = ck["n_gen"]
            self.n_out = ck.get("n_out", 2 * self.n_gen)
            self.n_feat_in = ck["n_feat_in"]
            self.domain_emb_dim = ck["domain_emb_dim"]
            self.neck_hidden = ck["neck_hidden"]
            self.siren_w0 = ck["siren_w0"]

        for ft in self.fault_types:
            if not restore_data:
                continue
            self._ft_norm[ft] = ck["ft_norm"][ft]
            self._params[ft] = ck["ft_params"][ft]

            ph = {}
            for k, v in ck["ft_phys_np"][ft].items():
                if k in tensor_keys:
                    if v is None:
                        ph[k] = None
                    elif np.ndim(v) == 0:
                        ph[k] = torch.tensor(float(v), dtype=torch.float32, device=self.device)
                    else:
                        ph[k] = torch.tensor(
                            np.asarray(v, dtype=np.float32),
                            dtype=torch.float32,
                            device=self.device,
                        )
                else:
                    ph[k] = v
            self._ft_phys[ft] = ph

            lu_s = ck["ft_ylookup_np"][ft]
            self._ft_ylookup[ft] = {
                "alpha_unique": lu_s["alpha_unique"],
                "Ymag_table": torch.tensor(
                    lu_s["Ymag_table"], dtype=torch.float32, device=self.device),
                "Yphi_table": torch.tensor(
                    lu_s["Yphi_table"], dtype=torch.float32, device=self.device),
                "fault_idx_full": torch.tensor(
                    lu_s["fault_idx_full"], dtype=torch.int64, device=self.device),
                "alpha_idx_full": torch.tensor(
                    lu_s["alpha_idx_full"], dtype=torch.int64, device=self.device),
            }

            ms_s = ck["ft_misc_np"][ft]
            self._ft_misc[ft] = {
                "tclear_unique": ms_s["tclear_unique"],
                "xi_delta": torch.tensor(ms_s["xi_delta"], dtype=torch.float32, device=self.device),
                "xi_omega": torch.tensor(ms_s["xi_omega"], dtype=torch.float32, device=self.device),
                "xi_delta_work": torch.tensor(
                    ms_s["xi_delta_work"], dtype=torch.float32, device=self.device),
                "xi_omega_work": torch.tensor(
                    ms_s["xi_omega_work"], dtype=torch.float32, device=self.device),
                "res_delta_scale": torch.tensor(
                    ms_s["res_delta_scale"], dtype=torch.float32, device=self.device),
                "res_omega_scale": torch.tensor(
                    ms_s["res_omega_scale"], dtype=torch.float32, device=self.device),
            }

            self._restore_ft_data(ft, ck["ft_train_data"][ft])
            self._ft_ic[ft] = {
                "ic1_delta": None,
                "ic1_omega": None,
                "ic2_delta": None,
                "ic2_omega": None,
            }

        self.load_state_dict(ck["model_state"])
        self._rebuild_ic_cache()
        print(
            f"[MoE] loaded <- {path}  (restore_data={restore_data}, "
            f"checkpoint revision: {ck.get('revision', 'pre-aligned')})")

    def _restore_ft_data(self, ft: int, train_np: dict):
        X_np = train_np["X_full"].astype(np.float32)
        Y_np = train_np["Y_full"].astype(np.float32)
        p = self._params[ft]
        lu = self._ft_ylookup[ft]
        ms = self._ft_misc[ft]

        t_np = X_np[:, self.COL_T]
        if self.sweep_mode:
            tc_np = X_np[:, self.COL_TCLEAR]
            m1_np = t_np <= p["t_fault"]
            m2_np = (t_np > p["t_fault"]) & (t_np <= tc_np)
            m3_np = t_np > tc_np
        else:
            m1_np = t_np <= p["t_fault"]
            m2_np = (t_np > p["t_fault"]) & (t_np <= p["t_clear"])
            m3_np = t_np > p["t_clear"]

        data = {
            "X_full": torch.tensor(X_np, dtype=torch.float32, device=self.device),
            "Y_full": torch.tensor(Y_np, dtype=torch.float32, device=self.device),
            "N": X_np.shape[0],
            "m1": torch.tensor(m1_np, dtype=torch.bool, device=self.device),
            "m2": torch.tensor(m2_np, dtype=torch.bool, device=self.device),
            "m3": torch.tensor(m3_np, dtype=torch.bool, device=self.device),
        }

        ua = lu["alpha_unique"]
        _, alpha_idx = self._snap_alpha_np(
            X_np[:, self.COL_ALPHA].astype(np.float32), ua)
        if p["fault_type"] == 3:
            fault_idx = np.zeros(X_np.shape[0], dtype=np.int64)
        else:
            fault_idx = alpha_idx
        lu["fault_idx_full"] = torch.tensor(fault_idx, dtype=torch.int64, device=self.device)
        lu["alpha_idx_full"] = torch.tensor(alpha_idx, dtype=torch.int64, device=self.device)

        if self.sweep_mode:
            tc_np_col = X_np[:, self.COL_TCLEAR].astype(np.float32)
            tu = ms["tclear_unique"]
            if tu is None:
                tu = np.unique(tc_np_col)
                ms["tclear_unique"] = tu
            _, tc_idx = self._snap_tclear_np(tc_np_col, tu)
            data["tclear_idx_full"] = torch.tensor(tc_idx, dtype=torch.int64, device=self.device)
            data["ic2_flat_idx_full"] = torch.tensor(
                alpha_idx.astype(np.int64) * len(tu) + tc_idx.astype(np.int64),
                dtype=torch.int64,
                device=self.device,
            )
        else:
            data["tclear_idx_full"] = None
            data["ic2_flat_idx_full"] = None

        self._ft_data[ft] = data
