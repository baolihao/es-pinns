"""Helpers shared by :class:`ESPINN` and :class:`ESPINNMoE`."""

from __future__ import annotations

import warnings

import numpy as np
import torch


def kron_reduce(Y_bus, gen_buses, Xdp):
    """Reduce a bus admittance matrix to the generator internal buses."""
    n_b = Y_bus.shape[0]
    n_g = len(gen_buses)
    Y_aug = np.zeros((n_b + n_g, n_b + n_g), dtype=complex)
    Y_aug[:n_b, :n_b] = Y_bus.copy()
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


def electrical_power(delta, Ymag, Yphi, V):
    """Electrical power of every generator for a batch of rotor angles."""
    dd = delta.unsqueeze(2) - delta.unsqueeze(1)
    Vi = V.view(1, -1, 1)
    Vj = V.view(1, 1, -1)
    return torch.sum(Vi * Vj * Ymag * torch.cos(dd - Yphi), dim=2)


def snap_to_grid(values, grid):
    """Nearest grid value and its index for every entry of ``values``."""
    ri = np.clip(np.searchsorted(grid, values), 0, len(grid) - 1)
    li = np.clip(ri - 1, 0, len(grid) - 1)
    b = np.where(np.abs(values - grid[li]) < np.abs(values - grid[ri]), li, ri)
    return grid[b].astype(np.float32), b


def interpolation_weights(values, grid, device):
    """Bracketing indices ``(lo, hi)`` and weight of ``hi`` for linear
    interpolation of ``values`` on a sorted ``grid``."""
    if grid is None or len(grid) < 2:
        z = torch.zeros(values.shape[0], dtype=torch.int64, device=device)
        wz = torch.zeros(values.shape[0], dtype=torch.float32, device=device)
        return z, z, wz
    grid_t = torch.tensor(grid, dtype=torch.float32, device=device)
    clamped = values.clamp(float(grid[0]), float(grid[-1]))
    hi = torch.searchsorted(grid_t.contiguous(), clamped.contiguous())
    hi = hi.clamp(1, len(grid) - 1)
    lo = hi - 1
    w_hi = (clamped - grid_t[lo]) / (grid_t[hi] - grid_t[lo]).clamp(min=1e-12)
    return lo, hi, w_hi


class EventStructureMixin:
    """Collocation sampling, Taylor gate and autograd helpers."""

    def _taylor_gate(self, te):
        """Fixed-scale local Taylor gate; independent of phase duration."""
        power = max(self._taylor_gate_power, 1)
        z = torch.clamp(te, min=0.0) / self._taylor_gate_scale
        return 1.0 - torch.exp(-(z ** power))

    def _batch_grad(self, outputs: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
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
