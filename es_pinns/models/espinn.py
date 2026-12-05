"""Event-structured physics-informed neural network (ES-PINN).

The pre-fault phase is the exact equilibrium, the fault-on phase starts from a
hard initial condition with a Taylor-gated correction, and the post-clearing
phase is chained exactly onto the clearing state, so the event structure is
part of the architecture rather than a penalty.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn as nn

from es_pinns.models.networks import DNN


class ESPINN(nn.Module):
    """
    Event-structured PINN for power-system transient stability.

    Domain 1 (D1): t in [t_ic, t_fault]    -- pre-fault
    Domain 2 (D2): t in [t_fault, t_clear] -- fault-on
    Domain 3 (D3): t in [t_clear, t_max]   -- post-clearing

    Ansatz:
        D1: delta = delta0, omega = omega0 (exact pre-fault equilibrium)

        D2: delta = ic_d + wb * (omega_ic - omega0) * te
                    + te^2 * NN_delta * xi_delta
            omega = ic_o + te * NN_omega * xi_omega

        D3: delta = ic_d + wb * (omega_ic - omega0) * te
                    + te^2 * NN_delta * xi_delta
            omega = ic_o + te * NN_omega * xi_omega
    """

    # Column indices
    COL_T = 0
    COL_ALPHA = 1
    COL_TCLEAR = 2

    def __init__(self,
                 X_train,
                 Y_train,
                 layers,
                 params,
                 delta0_const,
                 omega0_const,
                 batch_size=4096,
                 n_colloc_d1=1024,
                 n_colloc_d2=4096,
                 n_colloc_d3=8192,
                 colloc_mg_enabled=True,
                 colloc_mg_start=0.75,
                 colloc_mg_d1_final=1.0,
                 colloc_mg_d2_final=2.0,
                 colloc_mg_d3_final=1.5,
                 colloc_local_ratio=0.20,
                 colloc_local_bandwidth=0.03,
                 layers_d1=None,
                 layers_d2=None,
                 layers_d3=None,
                 siren_w0=1.5,
                 lbfgs_ic_refresh=1,
                 lbfgs_batch=32768,
                 lbfgs_max_iter=500,
                 t_ic=None,
                 xi_delta_floor=1e-2,
                 xi_omega_floor=1e-4,
                 xi_delta_work=None,
                 xi_omega_work=None,
                 # Fixed physical Taylor-gate length scale in seconds.
                 taylor_gate_scale=0.10,
                 taylor_gate_power=2,
                 detach_taylor_coeffs=True,
                 use_taylor_terms=True,
                 use_physics_residual=True,
                 soft_clearing_interface=False,
                 interface_loss_weight=0.0,
                 boundary_loss_weight=0.0,
                 w_dd=1.0,
                 w_do=1.0,
                 w_pd=0.01,
                 w_po=100.0):
        super().__init__()

        # -- Sweep mode detection ---------------------------------------------
        x_train_cols = params.get("x_train_cols", ["t", "alpha"])
        self.sweep_mode = (
            len(x_train_cols) == 3 and x_train_cols[2] == "t_clear"
        )

        # -- Fault type --------------------------------------------------------
        fault_type = int(params["fault_type"])
        assert fault_type in (0, 1, 2, 3, 4), f"Unknown fault_type={fault_type}"
        self.n_gen = len(params["gen_buses"])
        self.n_out = 2 * self.n_gen
        if len(layers) < 2:
            raise ValueError("layers must include input and output dimensions.")
        assert np.allclose(np.asarray(omega0_const, dtype=np.float64), 1.0), (
            "omega0_const must be 1.0 (pu synchronous speed).")

        # -- Device ------------------------------------------------------------
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print(f"[INFO] Using device: {self.device}")

        # -- Hyperparameters ---------------------------------------------------
        self.batch_size = batch_size
        self.n_colloc_d1 = n_colloc_d1
        self.n_colloc_d2 = n_colloc_d2
        self.n_colloc_d3 = n_colloc_d3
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
        self.fault_type = fault_type
        self.fault_loc = int(params.get("fault_loc", 0))
        self.t_fault = float(params.get("t_fault", 0.0))
        self.t_clear = float(params.get("t_clear", 0.0))
        self.gen_buses = list(params["gen_buses"])
        self.load_buses = list(params["load_buses"])
        self._Xdp = np.asarray(params["Xdp"], dtype=np.float64)

        self._w_dd = float(w_dd)
        self._w_do = float(w_do)
        self._w_pd = float(w_pd)
        self._w_po = float(w_po)

        self._xi_delta_floor = float(xi_delta_floor)
        self._xi_omega_floor = float(xi_omega_floor)
        self._xi_delta_work_user = xi_delta_work
        self._xi_omega_work_user = xi_omega_work
        self._taylor_gate_scale = max(float(taylor_gate_scale), 1e-6)
        self._taylor_gate_power = int(taylor_gate_power)
        self._detach_taylor_coeffs = bool(detach_taylor_coeffs)
        self._use_taylor_terms = bool(use_taylor_terms)
        self._use_physics_residual = bool(use_physics_residual)
        self._soft_clearing_interface = bool(soft_clearing_interface)
        self._w_interface = float(interface_loss_weight)
        if self._w_interface < 0.0:
            raise ValueError("interface_loss_weight must be nonnegative.")
        if not self._soft_clearing_interface and self._w_interface != 0.0:
            raise ValueError(
                "interface_loss_weight must be zero when "
                "soft_clearing_interface=False."
            )
        self._siren_w0 = float(siren_w0)
        self._w_bc = float(boundary_loss_weight)
        self._use_batched_vjp = True
        self._requires_causal_revision = True
        self._checkpoint_revision = "causal-d2-exact-d1-fixed-gate-v1"

        if fault_type in (0, 1, 2):
            self._Y_fb_ref = complex(params["Y_fb_ref"])
        else:
            self._Y_fb_ref = 0.0

        if fault_type == 3:
            self._mech_fault_gen = int(params["mech_fault_gen"])
            self._mech_fault_scale = float(
                params.get("mech_fault_scale", 1.0)
            )
            print(
                "[INFO] Fault type 3: mechanical fault on "
                f"gen {self._mech_fault_gen}, scale={self._mech_fault_scale:g}"
            )
        else:
            self._mech_fault_gen = None
            self._mech_fault_scale = 1.0

        if fault_type == 4:
            raw_key = tuple(int(x) for x in params["line_fault_key"])
            sorted_key = tuple(sorted(raw_key))
            if raw_key != sorted_key:
                warnings.warn(
                    f"line_fault_key {raw_key} is not sorted; normalising to "
                    f"{sorted_key}.")
            self._line_fault_key = sorted_key

            raw_lambda = float(params.get("line_fault_lambda", 0.5))
            self._line_fault_lambda = float(np.clip(raw_lambda, 1e-6, 1 - 1e-6))
            if self._line_fault_lambda != raw_lambda:
                warnings.warn(
                    f"line_fault_lambda={raw_lambda} clamped to "
                    f"{self._line_fault_lambda}.")

            if "line_params" not in params:
                raise KeyError(
                    "fault_type=4 requires params['line_params']; build pinn_params "
                    "from PowerSystem.get_pinn_params() so line faults use the "
                    "selected case JSON instead of hidden defaults."
                )
            line_params_dict = params["line_params"]
            if self._line_fault_key not in line_params_dict:
                alt = {tuple(sorted(k)): v for k, v in line_params_dict.items()}
                if self._line_fault_key not in alt:
                    raise ValueError(
                        f"Line {self._line_fault_key} not found in line_params.")
                line_params_dict = alt

            self._line_r, self._line_x, self._line_b = (
                line_params_dict[self._line_fault_key])
            print(f"[INFO] Fault type 4: line {self._line_fault_key}  "
                  f"lambda={self._line_fault_lambda:.4f}  "
                  f"r={self._line_r} x={self._line_x} b={self._line_b}")
        else:
            self._line_fault_key = None
            self._line_fault_lambda = 0.5
            self._line_r = self._line_x = self._line_b = 0.0

        print(f"[INFO] Fault type: {fault_type}")
        print(f"[INFO] Sweep mode: {self.sweep_mode}")
        print(f"[INFO] Colloc pts: D1={n_colloc_d1}, D2={n_colloc_d2}, D3={n_colloc_d3}")
        if self._colloc_mg_enabled or self._colloc_local_ratio > 0.0:
            print(
                "[INFO] Colloc MG: "
                f"enabled={self._colloc_mg_enabled} "
                f"start={self._colloc_mg_start:.2f} "
                f"final={self._colloc_mg_final} "
                f"local_ratio={self._colloc_local_ratio:.2f} "
                f"local_bw={self._colloc_local_bandwidth:.3f}s")
        print(f"[INFO] Loss weights: w_dd={w_dd} w_do={w_do} w_pd={w_pd} w_po={w_po}")
        print(f"[INFO] Taylor ansatz: fixed_gate_scale={self._taylor_gate_scale}s "
              f"gate_power={self._taylor_gate_power} "
              f"detach_coeffs={self._detach_taylor_coeffs} "
              f"enabled={self._use_taylor_terms}")
        print(f"[INFO] Physics residual enabled: {self._use_physics_residual}")
        print(
            "[INFO] Clearing interface: "
            f"{'soft' if self._soft_clearing_interface else 'hard'} "
            f"(penalty={self._w_interface:g})"
        )
        print(f"[INFO] Boundary anchor loss weight: {self._w_bc}")

        # -- Raw data ----------------------------------------------------------
        self.X_np = X_train.astype(np.float32)
        self.Y_np = Y_train.astype(np.float32)
        self.N = X_train.shape[0]

        # -- Time boundaries ---------------------------------------------------
        self.t_min = float(X_train[:, 0].min())
        self.t_max = float(X_train[:, 0].max())

        if t_ic is None:
            self.t_ic = self.t_min
        else:
            self.t_ic = float(t_ic)
            if self.t_ic < self.t_min - 1e-9 or self.t_ic > self.t_fault + 1e-9:
                warnings.warn(
                    f"t_ic={self.t_ic} lies outside [t_min={self.t_min}, "
                    f"t_fault={self.t_fault}].")

        self._span1 = max(self.t_fault - self.t_ic, 1e-6)

        if not self.sweep_mode:
            self._span2 = max(self.t_clear - self.t_fault, 1e-6)
            self._span3 = max(self.t_max - self.t_clear, 1e-6)
        else:
            # Causal D2 uses one fixed physical interval for normalization;
            # it must not depend on the queried future clearing time.
            self._span2 = None
            self._span3 = None

        # -- Alpha / t_clear bounds -------------------------------------------
        a_min = float(X_train[:, self.COL_ALPHA].min())
        a_max = float(X_train[:, self.COL_ALPHA].max())
        self.a_min = a_min
        self.a_max = a_max if a_max != a_min else a_min + 1.0

        if self.sweep_mode:
            tc_col = X_train[:, self.COL_TCLEAR].astype(np.float32)
            self.tc_min = float(tc_col.min())
            self.tc_max = float(tc_col.max())
            self._tc_span = max(self.tc_max - self.tc_min, 1e-6)
            self._span2 = max(self.tc_max - self.t_fault, 1e-6)
        else:
            self.tc_min = self.tc_max = self.t_clear
            self._tc_span = 1.0

        # -- Tensors -----------------------------------------------------------
        self.X_full = torch.tensor(self.X_np, dtype=torch.float32).to(self.device)
        self.Y_full = torch.tensor(self.Y_np, dtype=torch.float32).to(self.device)

        t_np = X_train[:, 0].astype(np.float32)
        if self.sweep_mode:
            tc_np = X_train[:, self.COL_TCLEAR].astype(np.float32)
            m1 = t_np <= self.t_fault
            m2 = (t_np > self.t_fault) & (t_np <= tc_np)
            m3 = t_np > tc_np
        else:
            m1 = t_np <= self.t_fault
            m2 = (t_np > self.t_fault) & (t_np <= self.t_clear)
            m3 = t_np > self.t_clear

        self.register_buffer("mask1_full", torch.tensor(m1, dtype=torch.bool))
        self.register_buffer("mask2_full", torch.tensor(m2, dtype=torch.bool))
        self.register_buffer("mask3_full", torch.tensor(m3, dtype=torch.bool))

        # -- Output scale: use D2+D3 data only -------------------------
        m_active = m2 | m3

        if m_active.sum() >= 2:
            Y_active = Y_train[m_active]
            std_d = np.std(Y_active[:, :self.n_gen], axis=0)
            omega0_np = np.asarray(omega0_const, dtype=np.float64)
            std_o = np.std(Y_active[:, self.n_gen:self.n_out] - omega0_np, axis=0)
        else:
            warnings.warn(
                " D2+D3 mask is near-empty; falling back to full-dataset "
                "std for xi computation. Check t_fault / t_clear settings.")
            std_d = np.std(Y_train[:, :self.n_gen], axis=0)
            omega0_np = np.asarray(omega0_const, dtype=np.float64)
            std_o = np.std(Y_train[:, self.n_gen:self.n_out] - omega0_np, axis=0)

        xi_d = np.maximum(std_d, self._xi_delta_floor)
        xi_o = np.maximum(std_o, self._xi_omega_floor)

        if np.any(std_d < self._xi_delta_floor):
            print(f"[INFO] xi_delta floored; D2+D3 std={std_d}, used={xi_d}")
        if np.any(std_o < self._xi_omega_floor):
            print(f"[INFO] xi_omega floored; D2+D3 std(omega-omega0)={std_o}, used={xi_o}")

        print(f"[INFO] xi_delta (from D2+D3): {xi_d}")
        print(f"[INFO] xi_omega (from D2+D3 omega-omega0): {xi_o}")

        self.xi_delta = torch.tensor(xi_d, dtype=torch.float32).to(self.device)
        self.xi_omega = torch.tensor(xi_o, dtype=torch.float32).to(self.device)
        xi_dw = xi_d if xi_delta_work is None else np.broadcast_to(
            np.asarray(xi_delta_work, dtype=np.float32), (self.n_gen,))
        xi_ow = xi_o if xi_omega_work is None else np.broadcast_to(
            np.asarray(xi_omega_work, dtype=np.float32), (self.n_gen,))
        self.xi_delta_work = torch.tensor(xi_dw, dtype=torch.float32).to(self.device)
        self.xi_omega_work = torch.tensor(xi_ow, dtype=torch.float32).to(self.device)

        # -- Physics constants -------------------------------------------------
        self.delta0 = torch.tensor(delta0_const, dtype=torch.float32).to(self.device).view(1, -1)
        self.omega0 = torch.tensor(omega0_const, dtype=torch.float32).to(self.device).view(1, -1)
        self.H = torch.tensor(params["H"], dtype=torch.float32).to(self.device).view(1, -1)
        self.D = torch.tensor(params["D"], dtype=torch.float32).to(self.device).view(1, -1)
        self.wb = torch.tensor(float(params["wb"]), dtype=torch.float32).to(self.device)
        self.V = torch.tensor(params["V"], dtype=torch.float32).to(self.device)

        self.Ymag_pre = torch.tensor(params["Ymag"], dtype=torch.float32).to(self.device)
        self.Yphi_pre = torch.tensor(params["Yphi"], dtype=torch.float32).to(self.device)

        Y_red_post_np = params.get("Y_red_post", None)
        self._has_Y_red_post = Y_red_post_np is not None
        if self._has_Y_red_post:
            self.register_buffer(
                "Ymag_post",
                torch.tensor(np.abs(Y_red_post_np).astype(np.float32),
                             dtype=torch.float32))
            self.register_buffer(
                "Yphi_post",
                torch.tensor(np.angle(Y_red_post_np).astype(np.float32),
                             dtype=torch.float32))
            print("[INFO] Post-fault Y_red loaded.")
        else:
            self.Ymag_post = None
            self.Yphi_post = None

        Y_bus_np = np.asarray(params["Y_bus"])
        self.register_buffer("Y_bus_real",
                             torch.tensor(Y_bus_np.real, dtype=torch.float32))
        self.register_buffer("Y_bus_imag",
                             torch.tensor(Y_bus_np.imag, dtype=torch.float32))

        self.to(self.device)

        with torch.no_grad():
            Pe0 = self._electrical_power_static(
                self.delta0,
                self.Ymag_pre.unsqueeze(0),
                self.Yphi_pre.unsqueeze(0))
        self.register_buffer("Pm0", Pe0.to(self.device))

        # -- Pre-compute residual normalisation scales ------------------
        H_np = np.asarray(params["H"], dtype=np.float64).ravel()
        wb_val = float(params["wb"])

        res_delta_scale_np = wb_val * xi_o
        res_omega_scale_np = 1.0 / (2.0 * H_np)

        res_delta_scale_np = np.maximum(res_delta_scale_np, 1e-9)
        res_omega_scale_np = np.maximum(res_omega_scale_np, 1e-9)

        self.register_buffer(
            "_res_delta_scale",
            torch.tensor(res_delta_scale_np, dtype=torch.float32).to(self.device))
        self.register_buffer(
            "_res_omega_scale",
            torch.tensor(res_omega_scale_np, dtype=torch.float32).to(self.device))

        print(f"[INFO] res_delta_scale (wb*xi_omega): {res_delta_scale_np}")
        print(f"[INFO] res_omega_scale (1/(2H)):      {res_omega_scale_np}")

        self._build_Y_lookup(X_train)
        self._build_boundary_targets(X_train, Y_train)

        self._ic1_delta_ng = self._ic1_omega_ng = None
        self._ic2_delta_ng = self._ic2_omega_ng = None

        # -- Network architectures --------------------------------------------
        # D1 is the exact equilibrium and has no trainable network.  Keep an
        # Identity module so older helper code can still address ``dnn1``.
        arch_d1 = []
        n_in_d2 = 2
        n_in_d3 = 3 if self.sweep_mode else 2

        if layers_d2 is not None:
            arch_d2 = list(layers_d2)
        else:
            arch_d2 = list(layers)

        if layers_d3 is not None:
            arch_d3 = list(layers_d3)
        else:
            arch_d3 = list(layers)

        arch_d2[0] = n_in_d2
        arch_d3[0] = n_in_d3
        arch_d2[-1] = self.n_out
        arch_d3[-1] = self.n_out

        assert arch_d2[-1] == self.n_out and arch_d3[-1] == self.n_out

        self.dnn1 = nn.Identity().to(self.device)
        self.dnn2 = DNN(arch_d2, use_siren=True, siren_w0=siren_w0).to(self.device)
        self.dnn3 = DNN(arch_d3, use_siren=True, siren_w0=siren_w0).to(self.device)

        self._arch_d1 = arch_d1
        self._arch_d2 = arch_d2
        self._arch_d3 = arch_d3

        print("[INFO] D1=exact pre-fault equilibrium (0 params)")
        print(f"[INFO] D2={arch_d2} ({sum(p.numel() for p in self.dnn2.parameters())} params, SIREN w0={siren_w0})")
        print(f"[INFO] D3={arch_d3} ({sum(p.numel() for p in self.dnn3.parameters())} params, SIREN w0={siren_w0})")

        nn_p = (list(self.dnn2.parameters())
                + list(self.dnn3.parameters()))

        self.optimizer_Adam = torch.optim.Adam(nn_p, lr=1e-3)
        self.optimizer_LBFGS = torch.optim.LBFGS(
            nn_p, lr=1.0,
            max_iter=self.lbfgs_max_iter,
            max_eval=self.lbfgs_max_iter * 2,
            history_size=50, tolerance_grad=1e-7,
            line_search_fn="strong_wolfe")

        self._scheduler = None
        self._nn_p = nn_p

    # ==========================================================================
    # Normalisation helpers
    # ==========================================================================

    def _norm_alpha(self, a):
        return 2.0 * (a - self.a_min) / (self.a_max - self.a_min) - 1.0

    def _norm_t1(self, t):
        return 2.0 * (t - self.t_ic) / self._span1 - 1.0

    def _norm_t2(self, t):
        if self.sweep_mode:
            raise RuntimeError("_norm_t2 called in sweep mode.")
        return 2.0 * (t - self.t_fault) / self._span2 - 1.0

    def _norm_t3(self, t):
        if self.sweep_mode:
            raise RuntimeError("_norm_t3 called in sweep mode.")
        return 2.0 * (t - self.t_clear) / self._span3 - 1.0

    def _norm_t2_sweep(self, t):
        """Normalize fault-on time without using the future clearing time."""
        return 2.0 * (t - self.t_fault) / self._span2 - 1.0

    def _norm_t3_sweep(self, t, tc):
        span3 = (self.t_max - tc).clamp(min=1e-6)
        return 2.0 * (t - tc) / span3 - 1.0

    def _norm_tclear(self, tc):
        return 2.0 * (tc - self.tc_min) / self._tc_span - 1.0

    # ==========================================================================
    # Y_red helpers
    # ==========================================================================

    def _build_Y_red_np(self, Y_bus_np):
        n_b = Y_bus_np.shape[0]
        n_g = len(self.gen_buses)
        Y_aug = np.zeros((n_b + n_g, n_b + n_g), dtype=complex)
        Y_aug[:n_b, :n_b] = Y_bus_np.copy()
        for i, gb in enumerate(self.gen_buses):
            y = 1.0 / (1j * self._Xdp[i])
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
    def _build_Y_bus_line_fault_np(Y_base, from_bus, to_bus,
                                   r, x, b, alpha, lam):
        """
        Synced with power_system.py build_Y_bus_line_fault().

        Formulation: split ONLY the series admittance at the virtual fault
        node f.  Terminal shunts (jb/2 at from_bus and to_bus) remain in
        Y_base and are NOT modified here.  This guarantees that alpha=0
        exactly recovers Y_base via Kron elimination.

        Proof (alpha=0, y_fault=0):
            Y22 = y_A + y_B = y_s/lam + y_s/(1-lam) = y_s / (lam*(1-lam))
            Kron correction to [from_bus, to_bus]:
                y_A * y_B / Y22
                = (y_s/lam) * (y_s/(1-lam)) / (y_s/(lam*(1-lam)))
                = y_s  ✓  (restores the removed series term)
        """
        lam = float(np.clip(lam, 1e-6, 1 - 1e-6))
        mu = 1.0 - lam
        n = Y_base.shape[0]
        f = n  # index of virtual fault node

        y_s = 1.0 / complex(r, x)   # total series admittance of original line
        y_A = y_s / lam              # segment A (from_bus → f) series admittance
        y_B = y_s / mu               # segment B (f → to_bus) series admittance
        y_fault = alpha * y_s        # fault shunt at node f

        # Start from Y_base (terminal shunts jb/2 already in place).
        # Step 1: remove the SERIES contribution of the original line.
        Y_aug = np.zeros((n + 1, n + 1), dtype=complex)
        Y_aug[:n, :n] = Y_base.copy()
        Y_aug[from_bus, to_bus]   += y_s
        Y_aug[to_bus,   from_bus] += y_s
        Y_aug[from_bus, from_bus] -= y_s
        Y_aug[to_bus,   to_bus]   -= y_s

        # Step 2: add sub-segment A (pure series, no shunt at f).
        Y_aug[from_bus, from_bus] += y_A
        Y_aug[f,        f       ] += y_A
        Y_aug[from_bus, f       ] -= y_A
        Y_aug[f,        from_bus] -= y_A

        # Step 3: add sub-segment B (pure series, no shunt at f).
        Y_aug[f,      f     ] += y_B
        Y_aug[to_bus, to_bus] += y_B
        Y_aug[f,      to_bus] -= y_B
        Y_aug[to_bus, f     ] -= y_B

        # Step 4: add fault shunt at f.
        Y_aug[f, f] += y_fault

        # Step 5: Kron-eliminate node f.
        Y11 = Y_aug[:n, :n]
        Y12 = Y_aug[:n, f:f + 1]
        Y21 = Y_aug[f:f + 1, :n]
        Y22_ff = Y_aug[f, f]
        if abs(Y22_ff) < 1e-20:
            raise RuntimeError("Fault node self-admittance near zero.")
        return Y11 - (Y12 / Y22_ff) @ Y21

    def _build_Y_lookup(self, X_train):
        # ── Compute true alpha indices for IC cache (always) ──────────
        # For fault_type=3, fault_idx_full stays all-zeros (Y lookup is
        # alpha-independent), but alpha_idx_full stores the real nearest-alpha
        # index so ic2_flat_idx_full can be built correctly.
        a_col = X_train[:, self.COL_ALPHA].astype(np.float32)

        # fault_type=3: Y_bus is alpha-independent.
        if self.fault_type == 3:
            Yci = (self.Y_bus_real.cpu().numpy()
                   + 1j * self.Y_bus_imag.cpu().numpy())
            Yr = self._build_Y_red_np(Yci)
            Mg = np.abs(Yr).astype(np.float32)[np.newaxis]
            Ph = np.angle(Yr).astype(np.float32)[np.newaxis]
            self.register_buffer("Ymag_table",
                                 torch.tensor(Mg, dtype=torch.float32).to(self.device))
            self.register_buffer("Yphi_table",
                                 torch.tensor(Ph, dtype=torch.float32).to(self.device))
            self.alpha_unique = np.unique(a_col)
            N = X_train.shape[0]
            # fault_idx_full = 0 for Y lookup (single-row table).
            self.register_buffer("fault_idx_full",
                                 torch.zeros(N, dtype=torch.int64, device=self.device))
            # alpha_idx_full = true nearest-alpha index for IC cache.
            _, alpha_idx = self._snap_alpha_np(a_col)
            self.register_buffer(
                "alpha_idx_full",
                torch.tensor(alpha_idx, dtype=torch.int64, device=self.device))

            if self.sweep_mode:
                tc_col = X_train[:, self.COL_TCLEAR].astype(np.float32)
                self.tclear_unique = np.unique(tc_col)
                _, tc_idx = self._snap_tclear_np(tc_col)
                self.register_buffer("tclear_idx_full",
                                     torch.tensor(tc_idx, dtype=torch.int64).to(self.device))
                U_tc = len(self.tclear_unique)
                # Use alpha_idx (not fault_idx which is 0) for flat index.
                flat = alpha_idx.astype(np.int64) * U_tc + tc_idx.astype(np.int64)
                self.register_buffer("ic2_flat_idx_full",
                                     torch.tensor(flat, dtype=torch.int64).to(self.device))
            else:
                self.tclear_unique = None
                self.tclear_idx_full = None
                self.ic2_flat_idx_full = None
            print("[INFO] fault_type=3: Y_red lookup is alpha-independent (1 row).")
            return

        # ── Non-type-3: compute Y_red per alpha ──────────────────────────────
        ua = np.unique(a_col)
        U = len(ua)
        Yci = (self.Y_bus_real.cpu().numpy()
               + 1j * self.Y_bus_imag.cpu().numpy())

        if self.fault_type == 1:
            fbus = self.gen_buses[self.fault_loc]
        elif self.fault_type == 2:
            fbus = self.load_buses[self.fault_loc]
        else:
            fbus = None

        Mg = np.zeros((U, self.n_gen, self.n_gen), dtype=np.float32)
        Ph = np.zeros((U, self.n_gen, self.n_gen), dtype=np.float32)

        print(f"[INFO] Pre-computing Y_red for {U} alpha values ...", end=" ", flush=True)
        for u, a in enumerate(ua):
            if self.fault_type in (1, 2):
                Yb = Yci.copy()
                Yb[fbus, fbus] += a * self._Y_fb_ref
            elif self.fault_type == 4:
                fb, tb = self._line_fault_key
                Yb = self._build_Y_bus_line_fault_np(
                    Yci, fb, tb,
                    self._line_r, self._line_x, self._line_b,
                    float(a), self._line_fault_lambda)
            else:
                Yb = Yci.copy()
            Yr = self._build_Y_red_np(Yb)
            Mg[u] = np.abs(Yr).astype(np.float32)
            Ph[u] = np.angle(Yr).astype(np.float32)
        print("done.")

        self.register_buffer("Ymag_table",
                             torch.tensor(Mg, dtype=torch.float32).to(self.device))
        self.register_buffer("Yphi_table",
                             torch.tensor(Ph, dtype=torch.float32).to(self.device))
        self.alpha_unique = ua

        _, idx = self._snap_alpha_np(a_col)
        self.register_buffer("fault_idx_full",
                             torch.tensor(idx, dtype=torch.int64, device=self.device))
        # For non-type-3, alpha_idx_full == fault_idx_full.
        self.register_buffer("alpha_idx_full",
                             torch.tensor(idx, dtype=torch.int64, device=self.device))

        if self.sweep_mode:
            tc_col = X_train[:, self.COL_TCLEAR].astype(np.float32)
            self.tclear_unique = np.unique(tc_col)
            _, tc_idx = self._snap_tclear_np(tc_col)
            self.register_buffer("tclear_idx_full",
                                 torch.tensor(tc_idx, dtype=torch.int64).to(self.device))
            U_tc = len(self.tclear_unique)
            # Use true alpha idx (== fault_idx for non-type-3).
            flat = idx.astype(np.int64) * U_tc + tc_idx.astype(np.int64)
            self.register_buffer("ic2_flat_idx_full",
                                 torch.tensor(flat, dtype=torch.int64).to(self.device))
        else:
            self.tclear_unique = None
            self.tclear_idx_full = None
            self.ic2_flat_idx_full = None

    # ==========================================================================
    # Trajectory indexing / data-loss scaling
    # ==========================================================================

    # ==========================================================================
    # Boundary anchors
    # ==========================================================================

    def _nearest_row(self, X_np, time_target, alpha_target, tclear_target=None):
        a_col = X_np[:, self.COL_ALPHA].astype(np.float32)
        mask = np.isclose(a_col, np.float32(alpha_target), atol=1e-6, rtol=0.0)
        if tclear_target is not None and self.sweep_mode:
            tc_col = X_np[:, self.COL_TCLEAR].astype(np.float32)
            mask &= np.isclose(tc_col, np.float32(tclear_target),
                               atol=1e-6, rtol=0.0)
        if not np.any(mask):
            return None

        rows = np.flatnonzero(mask)
        t_col = X_np[rows, self.COL_T].astype(np.float32)
        return int(rows[np.argmin(np.abs(t_col - np.float32(time_target)))])

    def _register_boundary_buffer(self, name, value, dtype=torch.float32):
        self.register_buffer(
            name,
            torch.tensor(value, dtype=dtype, device=self.device),
            persistent=False,
        )

    def _build_boundary_targets(self, X_train, Y_train):
        """
        Cache supervised targets at the two switching boundaries.

        The three-network ansatz enforces continuity, so a small error at
        t_fault or t_clear is carried into the next domain.  These non-persistent
        buffers add cheap anchors for every alpha / clearing-time grid point.
        """
        ua = np.asarray(self.alpha_unique, dtype=np.float32)
        n_out = self.n_out

        bc1 = np.zeros((len(ua), n_out), dtype=np.float32)
        bc1_valid = np.zeros(len(ua), dtype=bool)
        for i, alpha in enumerate(ua):
            row = self._nearest_row(X_train, self.t_fault, alpha)
            if row is not None:
                bc1[i] = Y_train[row, :n_out].astype(np.float32)
                bc1_valid[i] = True

        if self.sweep_mode:
            tu = np.asarray(self.tclear_unique, dtype=np.float32)
            bc2 = np.zeros((len(ua) * len(tu), n_out), dtype=np.float32)
            bc2_valid = np.zeros(len(ua) * len(tu), dtype=bool)
            k = 0
            for alpha in ua:
                for tc in tu:
                    row = self._nearest_row(X_train, tc, alpha, tc)
                    if row is not None:
                        bc2[k] = Y_train[row, :n_out].astype(np.float32)
                        bc2_valid[k] = True
                    k += 1
        else:
            bc2 = np.zeros((len(ua), n_out), dtype=np.float32)
            bc2_valid = np.zeros(len(ua), dtype=bool)
            for i, alpha in enumerate(ua):
                row = self._nearest_row(X_train, self.t_clear, alpha)
                if row is not None:
                    bc2[i] = Y_train[row, :n_out].astype(np.float32)
                    bc2_valid[i] = True

        self._register_boundary_buffer("bc1_target", bc1)
        self._register_boundary_buffer("bc1_valid", bc1_valid, dtype=torch.bool)
        self._register_boundary_buffer("bc2_target", bc2)
        self._register_boundary_buffer("bc2_valid", bc2_valid, dtype=torch.bool)

        print("[INFO] Boundary anchors: "
              f"t_fault={int(bc1_valid.sum())}/{len(bc1_valid)}, "
              f"t_clear={int(bc2_valid.sum())}/{len(bc2_valid)}")

    # ==========================================================================
    # Alpha / t_clear snap
    # ==========================================================================

    def _snap_alpha_np(self, a):
        ri = np.clip(np.searchsorted(self.alpha_unique, a),
                     0, len(self.alpha_unique) - 1)
        li = np.clip(ri - 1, 0, len(self.alpha_unique) - 1)
        b = np.where(
            np.abs(a - self.alpha_unique[li]) < np.abs(a - self.alpha_unique[ri]),
            li, ri)
        return self.alpha_unique[b].astype(np.float32), b

    def _snap_tclear_np(self, tc):
        tu = self.tclear_unique
        ri = np.clip(np.searchsorted(tu, tc), 0, len(tu) - 1)
        li = np.clip(ri - 1, 0, len(tu) - 1)
        b = np.where(np.abs(tc - tu[li]) < np.abs(tc - tu[ri]), li, ri)
        return tu[b].astype(np.float32), b

    def _snap_alpha_torch(self, a):
        """
        Returns the Y_red table index for each sample.
        For fault_type=3 this is always 0 (single-row table).
        For all other fault types it is the nearest alpha index.
        """
        if self.fault_type == 3:
            return torch.zeros(a.shape[0], dtype=torch.int64, device=self.device)
        _, b = self._snap_alpha_np(a.detach().cpu().numpy().astype(np.float32))
        return torch.tensor(b, dtype=torch.int64, device=self.device)

    def _snap_alpha_ic_torch(self, a):
        """
        Returns the TRUE nearest-alpha index for IC cache lookups.
        Unlike _snap_alpha_torch, this never returns zeros for fault_type=3;
        it always snaps to the closest value in alpha_unique.
        Used when building the D3 flat index in sweep_mode NN_eval().
        """
        _, b = self._snap_alpha_np(a.detach().cpu().numpy().astype(np.float32))
        return torch.tensor(b, dtype=torch.int64, device=self.device)

    def _snap_tclear_torch(self, tc):
        _, b = self._snap_tclear_np(tc.detach().cpu().numpy().astype(np.float32))
        return torch.tensor(b, dtype=torch.int64, device=self.device)

    def _alpha_grid_tbl_idx(self, n_alpha):
        if self.fault_type == 3:
            return torch.zeros(n_alpha, dtype=torch.int64, device=self.device)
        return torch.arange(n_alpha, dtype=torch.int64, device=self.device)

    # ==========================================================================
    # Continuous interpolation helpers
    # ==========================================================================

    def _alpha_weights(self, a):
        a = a.reshape(-1)
        ua = self.alpha_unique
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

    def _tclear_weights(self, tc):
        tc = tc.reshape(-1)
        tu = self.tclear_unique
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

    def _table_Y(self, tbl_idx):
        return self.Ymag_table[tbl_idx], self.Yphi_table[tbl_idx]

    def _interp_Y(self, a):
        a = a.reshape(-1)
        B = a.shape[0]
        if self.fault_type == 3 or self.Ymag_table.shape[0] == 1:
            return (
                self.Ymag_table[0].unsqueeze(0).expand(B, -1, -1),
                self.Yphi_table[0].unsqueeze(0).expand(B, -1, -1),
            )

        lo, hi, w_hi = self._alpha_weights(a)
        w_hi = w_hi.view(B, 1, 1)
        w_lo = 1.0 - w_hi
        return (
            w_lo * self.Ymag_table[lo] + w_hi * self.Ymag_table[hi],
            w_lo * self.Yphi_table[lo] + w_hi * self.Yphi_table[hi],
        )

    def _interp_ic1(self, a, ic1_d=None, ic1_o=None):
        a = a.reshape(-1)
        B = a.shape[0]
        if ic1_d is None or ic1_o is None:
            ic1_d = self._ic1_delta_ng
            ic1_o = self._ic1_omega_ng
        if ic1_d is None or ic1_o is None:
            return self.delta0.expand(B, -1), self.omega0.expand(B, -1)
        if len(self.alpha_unique) < 2:
            return ic1_d[0:1].expand(B, -1), ic1_o[0:1].expand(B, -1)

        lo, hi, w_hi = self._alpha_weights(a)
        w_hi = w_hi.unsqueeze(1)
        w_lo = 1.0 - w_hi
        return (
            w_lo * ic1_d[lo] + w_hi * ic1_d[hi],
            w_lo * ic1_o[lo] + w_hi * ic1_o[hi],
        )

    def _interp_ic2(self, a, tc=None, ic2_d=None, ic2_o=None):
        a = a.reshape(-1)
        B = a.shape[0]
        if ic2_d is None or ic2_o is None:
            ic2_d = self._ic2_delta_ng
            ic2_o = self._ic2_omega_ng
        if ic2_d is None or ic2_o is None:
            return self.delta0.expand(B, -1), self.omega0.expand(B, -1)

        if not self.sweep_mode:
            if len(self.alpha_unique) < 2:
                return ic2_d[0:1].expand(B, -1), ic2_o[0:1].expand(B, -1)
            lo, hi, w_hi = self._alpha_weights(a)
            w_hi = w_hi.unsqueeze(1)
            w_lo = 1.0 - w_hi
            return (
                w_lo * ic2_d[lo] + w_hi * ic2_d[hi],
                w_lo * ic2_o[lo] + w_hi * ic2_o[hi],
            )

        if tc is None:
            raise RuntimeError("Sweep-mode IC2 interpolation requires t_clear.")

        U_a = len(self.alpha_unique)
        U_tc = len(self.tclear_unique)
        ic2_d_grid = ic2_d.reshape(U_a, U_tc, self.n_gen)
        ic2_o_grid = ic2_o.reshape(U_a, U_tc, self.n_gen)

        a_lo, a_hi, wa_hi = self._alpha_weights(a)
        t_lo, t_hi, wt_hi = self._tclear_weights(tc)
        wa_lo = 1.0 - wa_hi
        wt_lo = 1.0 - wt_hi

        def corner(ai, ti, weight):
            ws = weight.unsqueeze(1)
            return ic2_d_grid[ai, ti] * ws, ic2_o_grid[ai, ti] * ws

        d00, o00 = corner(a_lo, t_lo, wa_lo * wt_lo)
        d10, o10 = corner(a_hi, t_lo, wa_hi * wt_lo)
        d01, o01 = corner(a_lo, t_hi, wa_lo * wt_hi)
        d11, o11 = corner(a_hi, t_hi, wa_hi * wt_hi)
        return d00 + d10 + d01 + d11, o00 + o10 + o01 + o11

    # ==========================================================================
    # IC cache
    # ==========================================================================

    @torch.no_grad()
    def _rebuild_ic_cache_nograd(self):
        U_a = len(self.alpha_unique)
        a_t = torch.tensor(self.alpha_unique,
                           dtype=torch.float32, device=self.device)
        tf = torch.full((U_a, 1), self.t_fault,
                        dtype=torch.float32, device=self.device)
        X1 = torch.cat([tf, a_t.unsqueeze(1)], 1)
        d1, o1 = self._dnn1_raw(X1)
        self._ic1_delta_ng = d1
        self._ic1_omega_ng = o1

        if not self.sweep_mode:
            tc = torch.full((U_a, 1), self.t_clear,
                            dtype=torch.float32, device=self.device)
            X2 = torch.cat([tc, a_t.unsqueeze(1)], 1)
            tbl = self._alpha_grid_tbl_idx(U_a)
            d2, o2 = self._dnn2_raw(X2, d1, o1, tbl_idx=tbl)
            self._ic2_delta_ng = d2
            self._ic2_omega_ng = o2
        else:
            U_tc = len(self.tclear_unique)
            tc_t = torch.tensor(self.tclear_unique,
                                dtype=torch.float32, device=self.device)
            alpha_rep = a_t.unsqueeze(1).expand(U_a, U_tc).reshape(-1)
            tclear_rep = tc_t.unsqueeze(0).expand(U_a, U_tc).reshape(-1)
            X2 = torch.stack([tclear_rep, alpha_rep, tclear_rep], dim=1)
            ic1_d = d1.unsqueeze(1).expand(U_a, U_tc, self.n_gen).reshape(
                U_a * U_tc, self.n_gen)
            ic1_o = o1.unsqueeze(1).expand(U_a, U_tc, self.n_gen).reshape(
                U_a * U_tc, self.n_gen)
            if self.fault_type == 3:
                tbl = torch.zeros(U_a * U_tc, dtype=torch.int64, device=self.device)
            else:
                tbl = (torch.arange(U_a, device=self.device)
                       .unsqueeze(1).expand(U_a, U_tc).reshape(-1))
            d2, o2 = self._dnn2_raw(X2, ic1_d, ic1_o, tbl_idx=tbl)
            self._ic2_delta_ng = d2
            self._ic2_omega_ng = o2

    def _ic1_with_grad(self):
        U_a = len(self.alpha_unique)
        a_t = torch.tensor(self.alpha_unique,
                           dtype=torch.float32, device=self.device)
        tf = torch.full((U_a, 1), self.t_fault,
                        dtype=torch.float32, device=self.device)
        X1 = torch.cat([tf, a_t.unsqueeze(1)], 1)
        return self._dnn1_raw(X1)

    def _ic2_with_grad(self, ic1_d, ic1_o):
        U_a = len(self.alpha_unique)
        a_t = torch.tensor(self.alpha_unique,
                           dtype=torch.float32, device=self.device)

        if not self.sweep_mode:
            tc = torch.full((U_a, 1), self.t_clear,
                            dtype=torch.float32, device=self.device)
            X2 = torch.cat([tc, a_t.unsqueeze(1)], 1)
            tbl = self._alpha_grid_tbl_idx(U_a)
            return self._dnn2_raw(X2, ic1_d, ic1_o, tbl_idx=tbl)

        U_tc = len(self.tclear_unique)
        tc_t = torch.tensor(self.tclear_unique,
                            dtype=torch.float32, device=self.device)
        alpha_rep = a_t.unsqueeze(1).expand(U_a, U_tc).reshape(-1)
        tclear_rep = tc_t.unsqueeze(0).expand(U_a, U_tc).reshape(-1)
        X2 = torch.stack([tclear_rep, alpha_rep, tclear_rep], dim=1)
        ic1_d_rep = ic1_d.unsqueeze(1).expand(U_a, U_tc, self.n_gen).reshape(
            U_a * U_tc, self.n_gen)
        ic1_o_rep = ic1_o.unsqueeze(1).expand(U_a, U_tc, self.n_gen).reshape(
            U_a * U_tc, self.n_gen)
        if self.fault_type == 3:
            tbl = torch.zeros(U_a * U_tc, dtype=torch.int64, device=self.device)
        else:
            tbl = (torch.arange(U_a, device=self.device)
                   .unsqueeze(1).expand(U_a, U_tc).reshape(-1))
        return self._dnn2_raw(X2, ic1_d_rep, ic1_o_rep, tbl_idx=tbl)

    # ==========================================================================
    # DNN raw evaluators
    # ==========================================================================

    def _dnn1_raw(self, X):
        """Exact pre-fault equilibrium, independent of alpha and t_clear."""
        B = X.shape[0]
        return self.delta0.expand(B, -1), self.omega0.expand(B, -1)

    def _taylor_gate(self, te):
        """Fixed-scale local Taylor gate; independent of phase duration."""
        power = max(self._taylor_gate_power, 1)
        z = torch.clamp(te, min=0.0) / self._taylor_gate_scale
        return 1.0 - torch.exp(-(z ** power))

    def _local_taylor_envelope(self, te):
        return 1.0 - self._taylor_gate(te)

    def _electrical_power_dot_static(self, delta, delta_t, Ymag, Yphi):
        angle = delta.unsqueeze(2) - delta.unsqueeze(1) - Yphi
        delta_t_diff = delta_t.unsqueeze(2) - delta_t.unsqueeze(1)
        Vi = self.V.view(1, -1, 1)
        Vj = self.V.view(1, 1, -1)
        return -torch.sum(
            Vi * Vj * Ymag * torch.sin(angle) * delta_t_diff,
            dim=2)

    def _swing_taylor_coeffs(self, delta_b, omega_b, Ymag, Yphi, Pm):
        if self._detach_taylor_coeffs:
            d0 = delta_b.detach()
            o0 = omega_b.detach()
        else:
            d0 = delta_b
            o0 = omega_b

        Pe0 = self._electrical_power_static(d0, Ymag, Yphi)
        s_omega = (Pm - Pe0 - self.D * (o0 - self.omega0)) / (2.0 * self.H)

        delta_t0 = self.wb * (o0 - self.omega0)
        Pe_t0 = self._electrical_power_dot_static(d0, delta_t0, Ymag, Yphi)
        q_omega = (-Pe_t0 - self.D * s_omega) / (2.0 * self.H)

        if self._detach_taylor_coeffs:
            s_omega = s_omega.detach()
            q_omega = q_omega.detach()
        return delta_t0, s_omega, q_omega

    def _dnn2_raw(self, X, ic_d, ic_o, tbl_idx=None):
        """
        D2 ansatz (fault-on) with local boundary Taylor physics.
        """
        t = X[:, 0:1]
        a = X[:, 1:2]
        te = t - self.t_fault

        if not self.sweep_mode:
            inp = torch.cat([self._norm_t2(t), self._norm_alpha(a)], dim=1)
        else:
            inp = torch.cat([
                self._norm_t2_sweep(t),
                self._norm_alpha(a),
            ], dim=1)

        o = self.dnn2(inp)

        g = self._taylor_gate(te)
        delta = ic_d + g * o[:, :self.n_gen] * self.xi_delta_work
        omega = ic_o + g * o[:, self.n_gen:self.n_out] * self.xi_omega_work

        if self._use_taylor_terms:
            B = ic_d.shape[0]
            if self.fault_type in (0, 3):
                Ymag = self.Ymag_pre.unsqueeze(0).expand(B, -1, -1)
                Yphi = self.Yphi_pre.unsqueeze(0).expand(B, -1, -1)
            elif tbl_idx is None:
                Ymag, Yphi = self._interp_Y(a.squeeze(1))
            else:
                Ymag, Yphi = self._table_Y(tbl_idx)
            Pm = (self._compute_Pm_fault(a, B)
                  if self.fault_type == 3
                  else self.Pm0.expand(B, -1))
            delta_t0, s_omega, q_omega = self._swing_taylor_coeffs(
                ic_d, ic_o, Ymag, Yphi, Pm)
            h = self._local_taylor_envelope(te)
            delta = (delta
                     + h * (delta_t0 * te
                            + 0.5 * self.wb * s_omega * te**2
                            + (self.wb * q_omega * te**3) / 6.0))
            omega = (omega
                     + h * (s_omega * te
                            + 0.5 * q_omega * te**2))
        return delta, omega

    def _dnn3_raw(self, X, ic_d, ic_o):
        """
        D3 ansatz (post-clearing) with local boundary Taylor physics.
        """
        t = X[:, 0:1]
        a = X[:, 1:2]

        if not self.sweep_mode:
            te = t - self.t_clear
            inp = torch.cat([self._norm_t3(t), self._norm_alpha(a)], dim=1)
            tc = torch.full_like(t, self.t_clear)
            inp_b = torch.cat([
                self._norm_t3(tc),
                self._norm_alpha(a),
            ], dim=1)
        else:
            tc = X[:, 2:3]
            te = t - tc
            inp = torch.cat([
                self._norm_t3_sweep(t, tc),
                self._norm_alpha(a),
                self._norm_tclear(tc)
            ], dim=1)
            inp_b = torch.cat([
                self._norm_t3_sweep(tc, tc),
                self._norm_alpha(a),
                self._norm_tclear(tc),
            ], dim=1)

        o = self.dnn3(inp)

        if self._soft_clearing_interface:
            # Use the same D3 network to parameterize a free right-limit state
            # at clearing.  Subtracting its boundary output from the gated
            # correction makes the far-from-event representation identical to
            # the hard-chain model while permitting a softly penalized state
            # defect at s=0.  No extra trainable parameters are introduced.
            o_b = self.dnn3(inp_b)
            boundary_d = (
                ic_d + o_b[:, :self.n_gen] * self.xi_delta_work
            )
            boundary_o = (
                ic_o + o_b[:, self.n_gen:self.n_out] * self.xi_omega_work
            )
            correction = o - o_b
        else:
            boundary_d = ic_d
            boundary_o = ic_o
            correction = o

        g = self._taylor_gate(te)
        delta = (
            boundary_d
            + g * correction[:, :self.n_gen] * self.xi_delta_work
        )
        omega = (
            boundary_o
            + g * correction[:, self.n_gen:self.n_out] * self.xi_omega_work
        )

        if self._use_taylor_terms:
            B = ic_d.shape[0]
            if self.Ymag_post is not None:
                Ymag = self.Ymag_post.unsqueeze(0).expand(B, -1, -1)
                Yphi = self.Yphi_post.unsqueeze(0).expand(B, -1, -1)
            else:
                Ymag = self.Ymag_pre.unsqueeze(0).expand(B, -1, -1)
                Yphi = self.Yphi_pre.unsqueeze(0).expand(B, -1, -1)
            Pm = self.Pm0.expand(B, -1)
            delta_t0, s_omega, q_omega = self._swing_taylor_coeffs(
                boundary_d, boundary_o, Ymag, Yphi, Pm)
            h = self._local_taylor_envelope(te)
            delta = (delta
                     + h * (delta_t0 * te
                            + 0.5 * self.wb * s_omega * te**2
                            + (self.wb * q_omega * te**3) / 6.0))
            omega = (omega
                     + h * (s_omega * te
                            + 0.5 * q_omega * te**2))
        return delta, omega

    # ==========================================================================
    # Unified evaluation
    # ==========================================================================

    def _direct_ic1(self, alpha):
        """Evaluate the fault-on initial state at the queried alpha values."""
        alpha = alpha.reshape(-1)
        t_fault = torch.full_like(alpha, self.t_fault)
        X_fault = torch.stack([t_fault, alpha], dim=1)
        return self._dnn1_raw(X_fault)

    def _direct_ic2(self, alpha, t_clear=None):
        """Propagate queried parameters through D1 and D2 at clearing."""
        alpha = alpha.reshape(-1)
        ic1_d, ic1_o = self._direct_ic1(alpha)

        if self.sweep_mode:
            if t_clear is None:
                raise RuntimeError(
                    "Sweep-mode direct event propagation requires t_clear."
                )
            t_clear = t_clear.reshape(-1)
            X_clear = torch.stack([t_clear, alpha, t_clear], dim=1)
        else:
            t_clear = torch.full_like(alpha, self.t_clear)
            X_clear = torch.stack([t_clear, alpha], dim=1)

        return self._dnn2_raw(
            X_clear,
            ic1_d,
            ic1_o,
            tbl_idx=None,
        )


    def NN_eval(self, X, tbl_idx=None):
        """Evaluate with continuous event-state propagation.

        Boundary states are recomputed at each queried ``alpha`` and
        ``t_clear`` instead of interpolated from the training-grid cache. This
        preserves the full differentiable path

            (alpha, t_clear) -> D1(t_fault) -> D2(t_clear) -> D3(t)

        for off-grid trajectories, CCT extraction, and sensitivity analysis.
        Training may still use detached caches internally for efficiency.
        """
        t_col = X[:, self.COL_T]
        B = X.shape[0]

        if self.sweep_mode:
            tc_col = X[:, self.COL_TCLEAR]
            m1 = t_col <= self.t_fault
            m2 = (t_col > self.t_fault) & (t_col <= tc_col)
            m3 = t_col > tc_col
        else:
            m1 = t_col <= self.t_fault
            m2 = (t_col > self.t_fault) & (t_col <= self.t_clear)
            m3 = t_col > self.t_clear

        d = torch.zeros(B, self.n_gen, device=self.device, dtype=X.dtype)
        w = torch.zeros(B, self.n_gen, device=self.device, dtype=X.dtype)

        if m1.any():
            dd, ww = self._dnn1_raw(X[m1])
            d[m1] = dd
            w[m1] = ww

        if m2.any():
            alpha = X[m2, self.COL_ALPHA]
            icd, ico = self._direct_ic1(alpha)
            dd, ww = self._dnn2_raw(X[m2], icd, ico, tbl_idx=None)
            d[m2] = dd
            w[m2] = ww

        if m3.any():
            alpha = X[m3, self.COL_ALPHA]
            tc_sub = X[m3, self.COL_TCLEAR] if self.sweep_mode else None
            icd, ico = self._direct_ic2(alpha, tc_sub)
            dd, ww = self._dnn3_raw(X[m3], icd, ico)
            d[m3] = dd
            w[m3] = ww

        return d, w

    # ==========================================================================
    # Physics
    # ==========================================================================

    def _electrical_power_static(self, delta, Ymag, Yphi):
        dd = delta.unsqueeze(2) - delta.unsqueeze(1)
        Vi = self.V.view(1, -1, 1)
        Vj = self.V.view(1, 1, -1)
        return torch.sum(Vi * Vj * Ymag * torch.cos(dd - Yphi), dim=2)

    def _compute_Pm_fault(self, alpha_col, B):
        Pm = self.Pm0.expand(B, -1).clone()
        mg = self._mech_fault_gen
        Pm[:, mg] = self.Pm0[0, mg] * (
            1.0 + self._mech_fault_scale * alpha_col.squeeze(1)
        )
        return Pm

    def _forward_domain(self, X, domain, tbl_idx=None, flat_idx=None,
                        ic1_d=None, ic1_o=None, ic2_d=None, ic2_o=None):
        if domain == 1:
            d, w = self._dnn1_raw(X)
        elif domain == 2:
            icd, ico = self._interp_ic1(
                X[:, self.COL_ALPHA], ic1_d=ic1_d, ic1_o=ic1_o)
            d, w = self._dnn2_raw(X, icd, ico, tbl_idx=None)
        else:
            tc = X[:, self.COL_TCLEAR] if self.sweep_mode else None
            icd, ico = self._interp_ic2(
                X[:, self.COL_ALPHA], tc=tc, ic2_d=ic2_d, ic2_o=ic2_o)
            d, w = self._dnn3_raw(X, icd, ico)

        B = X.shape[0]
        Pm = (self._compute_Pm_fault(X[:, self.COL_ALPHA:self.COL_ALPHA + 1], B)
              if (domain == 2 and self.fault_type == 3)
              else self.Pm0.expand(B, -1))

        if domain == 1:
            Pe = self._electrical_power_static(
                d,
                self.Ymag_pre.unsqueeze(0).expand(B, -1, -1),
                self.Yphi_pre.unsqueeze(0).expand(B, -1, -1))
        elif domain == 2:
            if self.fault_type in (0, 3):
                Pe = self._electrical_power_static(
                    d,
                    self.Ymag_pre.unsqueeze(0).expand(B, -1, -1),
                    self.Yphi_pre.unsqueeze(0).expand(B, -1, -1))
            else:
                Pe = self._electrical_power_static(
                    d, *self._interp_Y(X[:, self.COL_ALPHA]))
        else:
            if self.Ymag_post is not None:
                Pe = self._electrical_power_static(
                    d,
                    self.Ymag_post.unsqueeze(0).expand(B, -1, -1),
                    self.Yphi_post.unsqueeze(0).expand(B, -1, -1))
            else:
                Pe = self._electrical_power_static(
                    d,
                    self.Ymag_pre.unsqueeze(0).expand(B, -1, -1),
                    self.Yphi_pre.unsqueeze(0).expand(B, -1, -1))

        return dict(delta=d, omega=w, Pm=Pm, Pe=Pe)

    def _batch_grad_loop(self, outputs, X):
        if not outputs.requires_grad:
            return torch.zeros_like(outputs)
        K = outputs.shape[1]
        gs = []
        for k in range(K):
            g = torch.autograd.grad(
                outputs[:, k].sum(), X,
                retain_graph=True, create_graph=True)[0][:, 0:1]
            gs.append(g)
        return torch.cat(gs, dim=1)

    def _batch_grad(self, outputs, X):
        if not outputs.requires_grad:
            return torch.zeros_like(outputs)
        if self._use_batched_vjp:
            B, K = outputs.shape
            eye = torch.eye(K, dtype=outputs.dtype, device=outputs.device)
            grad_outputs = eye[:, None, :].expand(-1, B, -1).contiguous()
            try:
                grads = torch.autograd.grad(
                    outputs, X,
                    grad_outputs=grad_outputs,
                    retain_graph=True,
                    create_graph=True,
                    is_grads_batched=True,
                )[0]
                return grads[:, :, 0].transpose(0, 1).contiguous()
            except (RuntimeError, TypeError) as exc:
                warnings.warn(
                    "Batched VJP failed in _batch_grad; falling back to the "
                    f"per-output autograd loop. Original error: {exc}",
                    RuntimeWarning,
                )
                self._use_batched_vjp = False
        return self._batch_grad_loop(outputs, X)

    def _swing_residuals_split(self, fwd, X):
        """
        Compute normalised swing-equation residuals.

        Both residuals are divided by their physical characteristic
        scales so they are dimensionless and O(1).
        """
        delta = fwd["delta"]
        omega = fwd["omega"]
        all_t = self._batch_grad(torch.cat([delta, omega], dim=1), X)
        dt = all_t[:, :self.n_gen]
        wt = all_t[:, self.n_gen:]

        Rd_raw = dt - self.wb * (omega - self.omega0)
        Ro_raw = wt - (1.0 / (2.0 * self.H)) * (
            fwd["Pm"] - fwd["Pe"] - self.D * (omega - self.omega0))

        Rd_norm = Rd_raw / self._res_delta_scale
        Ro_norm = Ro_raw / self._res_omega_scale

        return torch.mean(Rd_norm**2), torch.mean(Ro_norm**2)

    def _data_errors(self, pred_delta, pred_omega, target):
        target_delta = target[:, :self.n_gen]
        target_omega = target[:, self.n_gen:self.n_out]
        d_err = (pred_delta - target_delta) / self.xi_delta
        o_err = (pred_omega - target_omega) / self.xi_omega
        return d_err, o_err

    def _boundary_anchor_losses(self, active_domains, ic1_d, ic1_o,
                                ic2_d, ic2_o):
        if self._w_bc <= 0.0:
            z = torch.tensor(0.0, device=self.device)
            return z, z

        Ld = torch.tensor(0.0, device=self.device)
        Lo = torch.tensor(0.0, device=self.device)
        n_terms = 0

        if 1 in active_domains and self.bc1_valid.any():
            v = self.bc1_valid
            y = self.bc1_target[v]
            d_err, o_err = self._data_errors(ic1_d[v], ic1_o[v], y)
            Ld = Ld + torch.mean(d_err**2)
            Lo = Lo + torch.mean(o_err**2)
            n_terms += 1

        if ({2, 3} & set(active_domains)) and self.bc2_valid.any():
            v = self.bc2_valid
            y = self.bc2_target[v]
            d_err, o_err = self._data_errors(ic2_d[v], ic2_o[v], y)
            Ld = Ld + torch.mean(d_err**2)
            Lo = Lo + torch.mean(o_err**2)
            n_terms += 1

        if n_terms > 1:
            Ld = Ld / n_terms
            Lo = Lo / n_terms
        return self._w_bc * Ld, self._w_bc * Lo

    def _soft_interface_losses(self, active_domains, ic2_d, ic2_o):
        """Penalty for the D3 right-limit defect at the clearing interface."""
        if (
            not self._soft_clearing_interface
            or self._w_interface <= 0.0
            or 3 not in active_domains
        ):
            z = torch.tensor(0.0, device=self.device)
            return z, z

        U_a = len(self.alpha_unique)
        a_t = torch.tensor(
            self.alpha_unique, dtype=torch.float32, device=self.device
        )
        if not self.sweep_mode:
            tc = torch.full(
                (U_a,), self.t_clear, dtype=torch.float32, device=self.device
            )
            X_boundary = torch.stack([tc, a_t], dim=1)
        else:
            U_tc = len(self.tclear_unique)
            tc_t = torch.tensor(
                self.tclear_unique, dtype=torch.float32, device=self.device
            )
            alpha_rep = a_t.unsqueeze(1).expand(U_a, U_tc).reshape(-1)
            tclear_rep = tc_t.unsqueeze(0).expand(U_a, U_tc).reshape(-1)
            X_boundary = torch.stack(
                [tclear_rep, alpha_rep, tclear_rep], dim=1
            )

        d3_right, o3_right = self._dnn3_raw(X_boundary, ic2_d, ic2_o)
        target = torch.cat([ic2_d, ic2_o], dim=1)
        d_err, o_err = self._data_errors(d3_right, o3_right, target)
        return (
            self._w_interface * torch.mean(d_err**2),
            self._w_interface * torch.mean(o_err**2),
        )

    # ==========================================================================
    # Collocation sampler
    # ==========================================================================

    def _set_colloc_mg_progress(self, frac):
        self._colloc_mg_frac = float(np.clip(frac, 0.0, 1.0))

    def _effective_n_colloc(self, domain):
        base = [self.n_colloc_d1, self.n_colloc_d2, self.n_colloc_d3][domain - 1]
        if not self._colloc_mg_enabled:
            return int(base)
        final = self._colloc_mg_final[domain - 1]
        scale = self._colloc_mg_start + self._colloc_mg_frac * (
            final - self._colloc_mg_start)
        return max(1, int(round(float(base) * scale)))

    def _local_bandwidth(self, span):
        bw = self._colloc_local_bandwidth
        if bw <= 0.0:
            return torch.clamp(0.15 * span, min=1e-6)
        return torch.minimum(
            torch.full_like(span, bw),
            torch.clamp(0.15 * span, min=1e-6),
        )

    def _as_sample_vector(self, value, n):
        if torch.is_tensor(value):
            return value
        return torch.full((n,), float(value), dtype=torch.float32, device=self.device)

    def _mix_local_time_samples(self, t_uniform, lo, hi, centers):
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

    def _sample_colloc_domain(self, n, domain):
        ar = torch.rand(n, device=self.device) * (self.a_max - self.a_min) + self.a_min
        ac = ar

        if self.sweep_mode:
            tc_raw = (torch.rand(n, device=self.device)
                      * (self.tc_max - self.tc_min) + self.tc_min)
            tcc = tc_raw
        else:
            tcc = None

        frac = torch.rand(n, device=self.device)

        if domain == 1:
            tc = frac * (self.t_fault - self.t_ic) + self.t_ic
        elif domain == 2:
            if self.sweep_mode:
                lo = self.t_fault
                hi = tcc
                tc = lo + frac * (hi - lo)
                tc = self._mix_local_time_samples(tc, lo, hi, (lo, hi))
            else:
                lo = self.t_fault
                hi = self.t_clear
                tc = lo + frac * (hi - lo)
                tc = self._mix_local_time_samples(tc, lo, hi, (lo, hi))
        else:
            if self.sweep_mode:
                lo = tcc
                hi = self.t_max
                tc = lo + frac * (hi - lo)
                tc = self._mix_local_time_samples(tc, lo, hi, (lo,))
            else:
                lo = self.t_clear
                hi = self.t_max
                tc = lo + frac * (hi - lo)
                tc = self._mix_local_time_samples(tc, lo, hi, (lo,))

        if self.sweep_mode:
            Xc = torch.stack([tc, ac, tcc], dim=1).detach().requires_grad_(True)
        else:
            Xc = torch.stack([tc, ac], dim=1).detach().requires_grad_(True)

        return Xc, None, None

    # ==========================================================================
    # Loss computation
    # ==========================================================================

    def _compute_losses(self, X_b, Y_b, active_domains=None):
        """
        Compute data + PDE losses.

        active_domains: set or None
            Which domains (1, 2, 3) to include. None means all three.
        """
        if active_domains is None:
            active_domains = {1, 2, 3}

        ic1_d, ic1_o = self._ic1_with_grad()
        ic2_d, ic2_o = self._ic2_with_grad(ic1_d, ic1_o)

        t_b = X_b[:, 0]

        if self.sweep_mode:
            tc_b = X_b[:, self.COL_TCLEAR]
            m1 = t_b <= self.t_fault
            m2 = (t_b > self.t_fault) & (t_b <= tc_b)
            m3 = t_b > tc_b
        else:
            m1 = t_b <= self.t_fault
            m2 = (t_b > self.t_fault) & (t_b <= self.t_clear)
            m3 = t_b > self.t_clear

        L_dd = torch.tensor(0.0, device=self.device)
        L_do = torch.tensor(0.0, device=self.device)
        L_Rd = torch.tensor(0.0, device=self.device)
        L_Ro = torch.tensor(0.0, device=self.device)
        n_active = 0

        domain_masks = [(m1, 1), (m2, 2), (m3, 3)]
        for mask, dom in domain_masks:
            if dom not in active_domains:
                continue
            if not mask.any():
                continue

            X_sub = X_b[mask]

            fwd = self._forward_domain(
                X_sub, dom,
                tbl_idx=None,
                flat_idx=None,
                ic1_d=ic1_d, ic1_o=ic1_o,
                ic2_d=ic2_d, ic2_o=ic2_o)

            d_err, o_err = self._data_errors(
                fwd["delta"], fwd["omega"], Y_b[mask])
            L_dd += torch.mean(d_err**2)
            L_do += torch.mean(o_err**2)

            if self._use_physics_residual:
                rd_d, ro_d = self._swing_residuals_split(fwd, X_sub)

                nc = self._effective_n_colloc(dom)
                Xc, tc_tbl, flat_c = self._sample_colloc_domain(nc, dom)
                fwd_c = self._forward_domain(
                    Xc, dom,
                    tbl_idx=None,
                    flat_idx=None,
                    ic1_d=ic1_d, ic1_o=ic1_o,
                    ic2_d=ic2_d, ic2_o=ic2_o)
                rd_c, ro_c = self._swing_residuals_split(fwd_c, Xc)

                L_Rd += 0.5 * (rd_d + rd_c)
                L_Ro += 0.5 * (ro_d + ro_c)
            n_active += 1

        if n_active > 1:
            L_dd /= n_active
            L_do /= n_active
            L_Rd /= n_active
            L_Ro /= n_active

        L_bc_d, L_bc_o = self._boundary_anchor_losses(
            active_domains, ic1_d, ic1_o, ic2_d, ic2_o)
        L_int_d, L_int_o = self._soft_interface_losses(
            active_domains, ic2_d, ic2_o)
        L_dd += L_bc_d
        L_do += L_bc_o
        L_dd += L_int_d
        L_do += L_int_o

        return L_dd, L_do, L_Rd, L_Ro

    def _compute_data_loss_only(self, X, Y, tbl_idx=None):
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                delta, omega = self.NN_eval(X, tbl_idx=None)
                d_err, o_err = self._data_errors(delta, omega, Y)
                loss = torch.mean(d_err**2) + torch.mean(o_err**2)
        finally:
            self.train(was_training)
        return loss

    def loss_func(self, X_b, Y_b, active_domains=None):
        L_dd, L_do, L_Rd, L_Ro = self._compute_losses(
            X_b, Y_b, active_domains=active_domains)
        total = (self._w_dd * L_dd
                 + self._w_do * L_do
                 + self._w_pd * L_Rd
                 + self._w_po * L_Ro)
        return total, L_dd, L_do, L_Rd, L_Ro

    def _get_batch(self):
        if self.batch_size >= self.N:
            idx = torch.arange(self.N, dtype=torch.int64, device=self.device)
        else:
            idx = torch.randperm(self.N, device=self.device)[:self.batch_size]
        X_b = self.X_full[idx].detach().requires_grad_(True)
        return X_b, self.Y_full[idx]

    # ==========================================================================
    # Gradient-norm dry-run weight calibration
    # ==========================================================================

    def _loss_grad_norm(self, loss, params, retain_graph=True):
        grads = torch.autograd.grad(
            loss, params,
            retain_graph=retain_graph,
            allow_unused=True)
        total = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        for g in grads:
            if g is not None:
                total = total + torch.sum(g.detach() ** 2)
        return torch.sqrt(total).detach()

    def calibrate_loss_weights(self, n_epochs=200, verbose=True):
        """
        Calibrate w_pd / w_po from gradient norms without parameter updates.

        Because swing residuals are now normalised by physical scales,
        the calibrated w_pd and w_po are expected to be closer to each other
        and to the data weights (typically O(1)).
        """
        if not self._use_physics_residual:
            if verbose:
                print("[CALIBRATE] skipped: physics residual is disabled.")
            self._w_pd = 0.0
            self._w_po = 0.0
            return {
                "w_pd": 0.0,
                "w_po": 0.0,
                "mean_dd": float("nan"),
                "mean_do": float("nan"),
            }

        print(f"\n[CALIBRATE] Sampling {n_epochs} batches for gradient-norm weights ...")

        was_training = self.training
        trainable_state = [p.requires_grad for p in self._nn_p]
        self._set_trainable(dnn1=True, dnn2=True, dnn3=True)
        self.train()

        dd_list, do_list, rd_list, ro_list = [], [], [], []
        gdd_list, gdo_list, grd_list, gro_list = [], [], [], []

        try:
            for _ in range(n_epochs):
                self._rebuild_ic_cache_nograd()
                X_b, Y_b = self._get_batch()
                with torch.enable_grad():
                    L_dd, L_do, L_Rd, L_Ro = self._compute_losses(X_b, Y_b)
                    active_params = [p for p in self._nn_p if p.requires_grad]
                    g_dd = self._loss_grad_norm(L_dd, active_params)
                    g_do = self._loss_grad_norm(L_do, active_params)
                    g_Rd = self._loss_grad_norm(L_Rd, active_params)
                    g_Ro = self._loss_grad_norm(L_Ro, active_params)
                dd_list.append(L_dd.detach().item())
                do_list.append(L_do.detach().item())
                rd_list.append(L_Rd.detach().item())
                ro_list.append(L_Ro.detach().item())
                gdd_list.append(g_dd.item())
                gdo_list.append(g_do.item())
                grd_list.append(g_Rd.item())
                gro_list.append(g_Ro.item())
        finally:
            for p, flag in zip(self._nn_p, trainable_state):
                p.requires_grad_(flag)
            self.train(was_training)

        mean_dd = float(np.mean(dd_list))
        mean_do = float(np.mean(do_list))
        mean_Rd = float(np.mean(rd_list))
        mean_Ro = float(np.mean(ro_list))
        mean_gdd = float(np.mean(gdd_list))
        mean_gdo = float(np.mean(gdo_list))
        mean_gRd = float(np.mean(grd_list))
        mean_gRo = float(np.mean(gro_list))

        w_pd_new = mean_gdd / max(mean_gRd, 1e-12)
        w_po_new = mean_gdo / max(mean_gRo, 1e-12)

        self._w_pd = w_pd_new
        self._w_po = w_po_new

        if verbose:
            print(f"[CALIBRATE] mean L_delta_data = {mean_dd:.3e}")
            print(f"[CALIBRATE] mean L_omega_data = {mean_do:.3e}")
            print(f"[CALIBRATE] mean L_Rd (normalised) = {mean_Rd:.3e} ")
            print(f"[CALIBRATE] mean L_Ro (normalised) = {mean_Ro:.3e} ")
            print(f"[CALIBRATE] mean ||grad L_delta_data|| = {mean_gdd:.3e}")
            print(f"[CALIBRATE] mean ||grad L_omega_data|| = {mean_gdo:.3e}")
            print(f"[CALIBRATE] mean ||grad L_Rd||         = {mean_gRd:.3e}")
            print(f"[CALIBRATE] mean ||grad L_Ro||         = {mean_gRo:.3e}")
            print(f"[CALIBRATE] -> w_pd = {w_pd_new:.3e}  w_po = {w_po_new:.3e}")
            print("[CALIBRATE] weighted gradient norms at calibration scale:")
            print(f"            w_dd*||grad L_delta_data|| ~= {self._w_dd * mean_gdd:.3e}")
            print(f"            w_do*||grad L_omega_data|| ~= {self._w_do * mean_gdo:.3e}")
            print(f"            w_pd*||grad L_Rd||         ~= {w_pd_new * mean_gRd:.3e}")
            print(f"            w_po*||grad L_Ro||         ~= {w_po_new * mean_gRo:.3e}")
            print("[CALIBRATE] Network parameters were not updated.\n")

        self._rebuild_ic_cache_nograd()

        return {
            "w_pd": w_pd_new,
            "w_po": w_po_new,
            "mean_dd": mean_dd,
            "mean_do": mean_do,
            "mean_Rd": mean_Rd,
            "mean_Ro": mean_Ro,
            "mean_grad_dd": mean_gdd,
            "mean_grad_do": mean_gdo,
            "mean_grad_Rd": mean_gRd,
            "mean_grad_Ro": mean_gRo,
        }

    # ==========================================================================
    # Helpers for staged training
    # ==========================================================================

    def _set_trainable(self, dnn1=True, dnn2=True, dnn3=True):
        for p in self.dnn1.parameters():
            p.requires_grad_(dnn1)
        for p in self.dnn2.parameters():
            p.requires_grad_(dnn2)
        for p in self.dnn3.parameters():
            p.requires_grad_(dnn3)

    def _make_adam(self, lr=1e-3):
        active = [p for p in self._nn_p if p.requires_grad]
        return torch.optim.Adam(active, lr=lr)

    def _make_lbfgs(self):
        active = [p for p in self._nn_p if p.requires_grad]
        return torch.optim.LBFGS(
            active, lr=1.0,
            max_iter=self.lbfgs_max_iter,
            max_eval=self.lbfgs_max_iter * 2,
            history_size=50, tolerance_grad=1e-7,
            line_search_fn="strong_wolfe")

    def _run_adam_stage(self, nIter, lr=1e-3, stage_name="", active_domains=None):
        opt = self._make_adam(lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(nIter, 1), eta_min=lr * 1e-2)
        dom_str = str(sorted(active_domains)) if active_domains else "all"
        self._set_colloc_mg_progress(0.0)
        eff_colloc = tuple(self._effective_n_colloc(d) for d in (1, 2, 3))
        print(
            f"[STAGE {stage_name}] {nIter} Adam epochs  lr={lr}  "
            f"domains={dom_str}  batch={self.batch_size}  "
            f"colloc_start={eff_colloc}")

        for epoch in range(nIter):
            self._set_colloc_mg_progress((epoch + 1) / max(nIter, 1))
            self._rebuild_ic_cache_nograd()
            X_b, Y_b = self._get_batch()
            opt.zero_grad()
            total, ldd, ldo, lrd, lro = self.loss_func(
                X_b, Y_b, active_domains=active_domains)
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self._nn_p if p.requires_grad], max_norm=1.0)
            opt.step()
            sched.step()

            if (epoch + 1) % 500 == 0:
                self._rebuild_ic_cache_nograd()
                ld_full = self._compute_data_loss_only(self.X_full, self.Y_full)
                print(f"  [{stage_name}] ep {epoch + 1:6d}"
                      f" | total {total.item():.3e}"
                      f" | Ldelta_data {ldd.item():.3e} Lomega_data {ldo.item():.3e}"
                      f" | LRd {lrd.item():.3e} LRo {lro.item():.3e}"
                      f" | full {ld_full.item():.3e}"
                      f" | lr {sched.get_last_lr()[0]:.2e}")

        self._rebuild_ic_cache_nograd()
        self._set_colloc_mg_progress(1.0)

    # ==========================================================================
    # Four-stage training (recommended entry point)
    # ==========================================================================

    def train_staged(self,
                     n1=200, n2=1000, n3=2000, n4=8000,
                     lr1=1e-3, lr2=1e-3, lr3=1e-3, lr4=5e-4,
                     lbfgs=True,
                     stage3_all_domains=True,
                     stage4_batch_size=None,
                     stage4_batch_multiplier=2.0):
        """
        Staged warm-start + joint fine-tune.

        D1 is the exact pre-fault equilibrium and has no optimizer stage.
        The ``n1`` budget is used as an initial D2 warm-up.

        Stage 1 -- DNN2 initial warm-up        (D2 data + D2 PDE)
        Stage 2 -- DNN2 continuation           (D2 data + D2 PDE)
        Stage 3 -- DNN2+DNN3                   (D2+D3 by default)
        Stage 4 -- DNN2+DNN3, larger batch     (D2+D3)           
        """
        print(f"\n{'=' * 60}")
        print(f"  Staged training  N={self.N}  sweep={self.sweep_mode}  ft={self.fault_type}")
        print(f"  Stages: n1={n1} n2={n2} n3={n3} n4={n4}  LBFGS={lbfgs}")
        print(f"  Loss weights: w_dd={self._w_dd} w_do={self._w_do} "
              f"w_pd={self._w_pd} w_po={self._w_po}")
        print(f"{'=' * 60}\n")

        if n1 > 0:
            self._set_trainable(dnn1=False, dnn2=True, dnn3=False)
            self._run_adam_stage(n1, lr=lr1, stage_name="1:DNN2Warmup",
                                 active_domains={2})

        if n2 > 0:
            self._set_trainable(dnn1=False, dnn2=True, dnn3=False)
            self._run_adam_stage(n2, lr=lr2, stage_name="2:DNN2",
                                 active_domains={2})

        if n3 > 0:
            self._set_trainable(dnn1=False, dnn2=True, dnn3=True)
            stage3_domains = {2, 3} if stage3_all_domains else {3}
            stage3_name = "3:D2+D3" if stage3_all_domains else "3:D3Only"
            self._run_adam_stage(n3, lr=lr3, stage_name=stage3_name,
                                 active_domains=stage3_domains)

        if n4 > 0:
            self._set_trainable(dnn1=False, dnn2=True, dnn3=True)
            old_batch_size = self.batch_size
            if stage4_batch_size is None:
                new_batch_size = int(np.ceil(old_batch_size * float(stage4_batch_multiplier)))
            else:
                new_batch_size = int(stage4_batch_size)
            new_batch_size = max(1, min(self.N, new_batch_size))
            try:
                self.batch_size = new_batch_size
                if self.batch_size != old_batch_size:
                    print(f"[STAGE 4] temporary batch_size: {old_batch_size} -> {self.batch_size}")
                self._run_adam_stage(n4, lr=lr4, stage_name="4:JointD2+D3",
                                     active_domains={2, 3})
            finally:
                self.batch_size = old_batch_size

        if lbfgs:
            self._set_trainable(dnn1=False, dnn2=True, dnn3=True)
            self._run_lbfgs()

    def _run_lbfgs(self):
        """
        Memory-safe L-BFGS.
        """
        use_minibatch = self.sweep_mode and (self.N > self.lbfgs_batch)
        if use_minibatch:
            print(f"[LBFGS] sweep_mode + N={self.N} > lbfgs_batch={self.lbfgs_batch}: "
                  f"using mini-batch LBFGS  max_iter={self.lbfgs_max_iter}")
        else:
            print(f"[LBFGS] full-dataset  N={self.N}  max_iter={self.lbfgs_max_iter}")

        opt = self._make_lbfgs()
        count = {"n": 0}

        if use_minibatch:
            perm = torch.randperm(self.N, device=self.device)[:self.lbfgs_batch]
            Xfg = self.X_full[perm].detach().requires_grad_(True)
            Yfg = self.Y_full[perm]
        else:
            Xfg = self.X_full.detach().requires_grad_(True)
            Yfg = self.Y_full

        def closure():
            if count["n"] % self.lbfgs_ic_refresh == 0:
                self._rebuild_ic_cache_nograd()
            count["n"] += 1
            opt.zero_grad()
            t, *_ = self.loss_func(Xfg, Yfg)
            t.backward()
            return t

        opt.step(closure)
        self._rebuild_ic_cache_nograd()
        print(f"[LBFGS] done  closure_calls={count['n']}"
              f"  full_data_loss={self._compute_data_loss_only(self.X_full, self.Y_full).item():.3e}")

    # ==========================================================================
    # Single-stage joint training
    # ==========================================================================

    def train_model(self, nIter, lbfgs=True):
        """
        Original joint training loop. Prefer train_staged() for new code.
        """
        print(f"[INFO] Joint training | N={self.N} | batch={self.batch_size} "
              f"| sweep={self.sweep_mode} | ft={self.fault_type}")

        self._set_trainable(dnn1=True, dnn2=True, dnn3=True)
        self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_Adam, T_max=nIter, eta_min=1e-5)

        for epoch in range(nIter):
            self._set_colloc_mg_progress((epoch + 1) / max(nIter, 1))
            self._rebuild_ic_cache_nograd()

            X_b, Y_b = self._get_batch()

            self.optimizer_Adam.zero_grad()
            total, ldd, ldo, lrd, lro = self.loss_func(X_b, Y_b)
            total.backward()

            torch.nn.utils.clip_grad_norm_(self._nn_p, max_norm=1.0)
            self.optimizer_Adam.step()
            self._scheduler.step()

            if (epoch + 1) % 500 == 0:
                self._rebuild_ic_cache_nograd()
                ld_full = self._compute_data_loss_only(self.X_full, self.Y_full)
                lr = self._scheduler.get_last_lr()[0]
                print(f"Epoch {epoch + 1:6d}"
                      f" | total {total.item():.3e}"
                      f" | Ldelta_data {ldd.item():.3e} Lomega_data {ldo.item():.3e}"
                      f" | LRd {lrd.item():.3e} LRo {lro.item():.3e}"
                      f" | full {ld_full.item():.3e}"
                      f" | lr {lr:.2e}")

        if not lbfgs:
            print("L-BFGS skipped.")
            return

        self._run_lbfgs()

    # ==========================================================================
    # Predict / Save / Load
    # ==========================================================================

    def predict(self, X):
        was_training = self.training
        self.eval()
        try:
            self._rebuild_ic_cache_nograd()
            Xt = torch.tensor(X.astype(np.float32),
                              dtype=torch.float32).to(self.device)
            with torch.no_grad():
                d, w = self.NN_eval(Xt, tbl_idx=None)
        finally:
            self.train(was_training)
        return d.cpu().numpy(), w.cpu().numpy()

    def save(self, path="pinn_model.pt", include_data=True):
        sd = {
            "_arch_d1": self._arch_d1,
            "_arch_d2": self._arch_d2,
            "_arch_d3": self._arch_d3,
            "sweep_mode": self.sweep_mode,
            "_has_Y_red_post": self._has_Y_red_post,
            "model_state": self.state_dict(),
            "t_min": self.t_min,
            "t_max": self.t_max,
            "t_ic": self.t_ic,
            "t_fault": self.t_fault,
            "t_clear": self.t_clear,
            "_span1": self._span1,
            "_span2": self._span2,
            "_span3": self._span3,
            "a_min": self.a_min,
            "a_max": self.a_max,
            "alpha_unique": self.alpha_unique,
            "Y_fb_ref": self._Y_fb_ref,
            "Xdp": self._Xdp,
            "gen_buses": self.gen_buses,
            "load_buses": self.load_buses,
            "fault_type": self.fault_type,
            "fault_loc": self.fault_loc,
            "xi_delta_floor": self._xi_delta_floor,
            "xi_omega_floor": self._xi_omega_floor,
            "xi_delta_work": self.xi_delta_work.detach().cpu().numpy(),
            "xi_omega_work": self.xi_omega_work.detach().cpu().numpy(),
            "taylor_gate_scale": self._taylor_gate_scale,
            "taylor_gate_power": self._taylor_gate_power,
            "detach_taylor_coeffs": self._detach_taylor_coeffs,
            "use_taylor_terms": self._use_taylor_terms,
            "use_physics_residual": self._use_physics_residual,
            "soft_clearing_interface": self._soft_clearing_interface,
            "interface_loss_weight": self._w_interface,
            "siren_w0": self._siren_w0,
            "boundary_loss_weight": self._w_bc,
            "w_dd": self._w_dd,
            "w_do": self._w_do,
            "w_pd": self._w_pd,
            "w_po": self._w_po,
            "lbfgs_batch": self.lbfgs_batch,
            "lbfgs_max_iter": self.lbfgs_max_iter,
            "colloc_mg_enabled": self._colloc_mg_enabled,
            "colloc_mg_start": self._colloc_mg_start,
            "colloc_mg_final": self._colloc_mg_final,
            "colloc_local_ratio": self._colloc_local_ratio,
            "colloc_local_bandwidth": self._colloc_local_bandwidth,
            "revision": self._checkpoint_revision,
        }
        if self.fault_type == 3:
            sd["mech_fault_gen"] = self._mech_fault_gen
            sd["mech_fault_scale"] = self._mech_fault_scale
        if self.fault_type == 4:
            sd["line_fault_key"] = self._line_fault_key
            sd["line_fault_lambda"] = self._line_fault_lambda
            sd["line_r"] = self._line_r
            sd["line_x"] = self._line_x
            sd["line_b"] = self._line_b
        if self.sweep_mode:
            sd["tclear_unique"] = self.tclear_unique
            sd["tc_min"] = self.tc_min
            sd["tc_max"] = self.tc_max
            sd["_tc_span"] = self._tc_span
        if include_data:
            sd["X_np"] = self.X_np
            sd["Y_np"] = self.Y_np

        torch.save(sd, path)
        print(f"Model saved -> {path}  (include_data={include_data})")

    def load(self, path="pinn_model.pt", restore_data=False, strict_check=True):
        ck = torch.load(path, map_location=self.device, weights_only=False)

        ck_sweep = ck.get("sweep_mode", False)
        ck_yrp = ck.get("_has_Y_red_post", False)
        ck_d1 = ck.get("_arch_d1", None)
        ck_d2 = ck.get("_arch_d2", None)
        ck_d3 = ck.get("_arch_d3", None)
        ck_siren_w0 = ck.get("siren_w0", None)
        ck_gate_power = int(ck.get("taylor_gate_power", 2))
        ck_use_taylor = bool(ck.get("use_taylor_terms", True))
        ck_use_residual = bool(ck.get("use_physics_residual", True))
        ck_soft_interface = bool(ck.get("soft_clearing_interface", False))
        ck_interface_weight = float(ck.get("interface_loss_weight", 0.0))
        ck_revision = ck.get("revision")

        problems = []
        if (
            self._requires_causal_revision
            and ck_revision != "causal-d2-exact-d1-fixed-gate-v1"
        ):
            problems.append(
                "checkpoint predates the causal-D2/exact-D1/fixed-gate model "
                f"revision (checkpoint={ck_revision!r})")
        if ck_sweep != self.sweep_mode:
            problems.append(
                f"sweep_mode mismatch: checkpoint={ck_sweep}, "
                f"current={self.sweep_mode}")
        if ck_yrp != self._has_Y_red_post:
            problems.append(
                f"Y_red_post buffer presence mismatch: checkpoint={ck_yrp}, "
                f"current={self._has_Y_red_post}")
        if ck_d1 is not None and ck_d1 != self._arch_d1:
            problems.append(
                f"DNN1 architecture mismatch: ckpt={ck_d1}, current={self._arch_d1}")
        if ck_d2 is not None and ck_d2 != self._arch_d2:
            problems.append(
                f"DNN2 architecture mismatch: ckpt={ck_d2}, current={self._arch_d2}")
        if ck_d3 is not None and ck_d3 != self._arch_d3:
            problems.append(
                f"DNN3 architecture mismatch: ckpt={ck_d3}, current={self._arch_d3}")
        if (
            ck_siren_w0 is not None
            and not np.isclose(float(ck_siren_w0), self._siren_w0)
        ):
            problems.append(
                "SIREN frequency mismatch: "
                f"ckpt={float(ck_siren_w0):g}, current={self._siren_w0:g}"
            )
        if ck_use_taylor != self._use_taylor_terms:
            problems.append(
                "Taylor-ablation mismatch: "
                f"checkpoint={ck_use_taylor}, current={self._use_taylor_terms}")
        if ck_gate_power != self._taylor_gate_power:
            problems.append(
                "event-gate-power mismatch: "
                f"checkpoint={ck_gate_power}, current={self._taylor_gate_power}")
        if ck_use_residual != self._use_physics_residual:
            problems.append(
                "physics-residual ablation mismatch: "
                f"checkpoint={ck_use_residual}, current={self._use_physics_residual}")
        if ck_soft_interface != self._soft_clearing_interface:
            problems.append(
                "clearing-interface mismatch: "
                f"checkpoint={ck_soft_interface}, "
                f"current={self._soft_clearing_interface}")
        if not np.isclose(ck_interface_weight, self._w_interface):
            problems.append(
                "interface-loss-weight mismatch: "
                f"checkpoint={ck_interface_weight:g}, "
                f"current={self._w_interface:g}")

        if problems:
            msg = ("[load] Structural mismatch:\n  - "
                   + "\n  - ".join(problems)
                   + "\nReconstruct the instance with matching params before loading.")
            if strict_check:
                raise RuntimeError(msg)
            warnings.warn(msg)

        self.t_min = ck["t_min"]
        self.t_max = ck["t_max"]
        self.t_ic = ck.get("t_ic", ck.get("t_min"))
        self.t_fault = ck.get("t_fault", self.t_fault)
        self.t_clear = ck.get("t_clear", self.t_clear)
        self._span1 = ck.get("_span1", max(self.t_fault - self.t_ic, 1e-6))
        self._span2 = ck.get("_span2", None)
        self._span3 = ck.get("_span3", None)
        self.a_min = ck["a_min"]
        self.a_max = ck["a_max"]
        self.alpha_unique = ck["alpha_unique"]
        self._Y_fb_ref = ck["Y_fb_ref"]
        self._Xdp = ck["Xdp"]
        self.gen_buses = ck["gen_buses"]
        self.load_buses = ck["load_buses"]
        self.fault_type = ck["fault_type"]
        self.fault_loc = ck["fault_loc"]
        self.sweep_mode = ck.get("sweep_mode", False)
        self._has_Y_red_post = ck.get("_has_Y_red_post", self._has_Y_red_post)
        if "xi_delta_floor" in ck:
            self._xi_delta_floor = ck["xi_delta_floor"]
        if "xi_omega_floor" in ck:
            self._xi_omega_floor = ck["xi_omega_floor"]
        if "xi_delta_work" in ck:
            self.xi_delta_work = torch.tensor(
                ck["xi_delta_work"], dtype=torch.float32, device=self.device)
        if "xi_omega_work" in ck:
            self.xi_omega_work = torch.tensor(
                ck["xi_omega_work"], dtype=torch.float32, device=self.device)
        if "taylor_gate_scale" in ck:
            self._taylor_gate_scale = max(float(ck["taylor_gate_scale"]), 1e-6)
            self._taylor_gate_power = ck["taylor_gate_power"]
            self._detach_taylor_coeffs = ck.get("detach_taylor_coeffs", True)
        if "boundary_loss_weight" in ck:
            self._w_bc = ck["boundary_loss_weight"]
        self._soft_clearing_interface = ck_soft_interface
        self._w_interface = ck_interface_weight
        if "w_dd" in ck:
            self._w_dd = ck["w_dd"]
            self._w_do = ck["w_do"]
            self._w_pd = ck["w_pd"]
            self._w_po = ck["w_po"]
        if "lbfgs_batch" in ck:
            self.lbfgs_batch = ck["lbfgs_batch"]
            self.lbfgs_max_iter = ck["lbfgs_max_iter"]
        if "colloc_mg_enabled" in ck:
            self._colloc_mg_enabled = bool(ck["colloc_mg_enabled"])
            self._colloc_mg_start = float(ck["colloc_mg_start"])
            self._colloc_mg_final = tuple(float(x) for x in ck["colloc_mg_final"])
            self._colloc_local_ratio = float(ck["colloc_local_ratio"])
            self._colloc_local_bandwidth = float(ck["colloc_local_bandwidth"])
            self._colloc_mg_frac = 1.0

        if not self.sweep_mode:
            if self._span2 is None:
                self._span2 = max(self.t_clear - self.t_fault, 1e-6)
            if self._span3 is None:
                self._span3 = max(self.t_max - self.t_clear, 1e-6)

        if "mech_fault_gen" in ck:
            self._mech_fault_gen = ck["mech_fault_gen"]
            self._mech_fault_scale = float(
                ck.get("mech_fault_scale", 1.0)
            )
        if "line_fault_key" in ck:
            self._line_fault_key = ck["line_fault_key"]
            self._line_fault_lambda = ck["line_fault_lambda"]
            self._line_r = ck["line_r"]
            self._line_x = ck["line_x"]
            self._line_b = ck["line_b"]
        if self.sweep_mode and "tclear_unique" in ck:
            self.tclear_unique = ck["tclear_unique"]
            self.tc_min = ck["tc_min"]
            self.tc_max = ck["tc_max"]
            self._tc_span = ck.get("_tc_span",
                                   max(self.tc_max - self.tc_min, 1e-6))
            if self._span2 is None:
                self._span2 = max(self.tc_max - self.t_fault, 1e-6)

        if restore_data:
            if "X_np" not in ck or "Y_np" not in ck:
                raise RuntimeError(
                    "[load] restore_data=True but checkpoint has no X_np/Y_np.")
            self.X_np = ck["X_np"]
            self.Y_np = ck["Y_np"]
            self.N = self.X_np.shape[0]
            self.X_full = torch.tensor(self.X_np, dtype=torch.float32).to(self.device)
            self.Y_full = torch.tensor(self.Y_np, dtype=torch.float32).to(self.device)

            t_np = self.X_np[:, 0].astype(np.float32)
            if self.sweep_mode:
                tc_np = self.X_np[:, self.COL_TCLEAR].astype(np.float32)
                m1 = t_np <= self.t_fault
                m2 = (t_np > self.t_fault) & (t_np <= tc_np)
                m3 = t_np > tc_np
            else:
                m1 = t_np <= self.t_fault
                m2 = (t_np > self.t_fault) & (t_np <= self.t_clear)
                m3 = t_np > self.t_clear
            self.mask1_full = torch.tensor(m1, dtype=torch.bool, device=self.device)
            self.mask2_full = torch.tensor(m2, dtype=torch.bool, device=self.device)
            self.mask3_full = torch.tensor(m3, dtype=torch.bool, device=self.device)
            self._build_boundary_targets(self.X_np, self.Y_np)
        else:
            if "X_np" in ck:
                cur_au = np.unique(self.X_np[:, self.COL_ALPHA].astype(np.float32))
                if (len(cur_au) != len(self.alpha_unique)
                        or not np.allclose(cur_au, self.alpha_unique, atol=1e-6)):
                    warnings.warn(
                        "[load] alpha_unique mismatch. Pass restore_data=True "
                        "or re-init with saved training data.")
                if self.sweep_mode and "tclear_unique" in ck:
                    cur_tu = np.unique(
                        self.X_np[:, self.COL_TCLEAR].astype(np.float32))
                    if (len(cur_tu) != len(ck["tclear_unique"])
                            or not np.allclose(cur_tu, ck["tclear_unique"], atol=1e-6)):
                        warnings.warn(
                            "[load] tclear_unique mismatch. Pass restore_data=True.")

        self.load_state_dict(ck["model_state"])
        self._rebuild_ic_cache_nograd()
        print(f"Model loaded <- {path}  (restore_data={restore_data})")
