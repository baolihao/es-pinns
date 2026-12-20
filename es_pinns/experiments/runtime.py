"""CCT-query runtime of ES-PINN, the reduced ODE and the full-network DAE (Table 2).

:class:`RuntimeBenchmark` times, on the same interleaved unseen severities,
(i) margin-based CCT extraction with the reduced ODE and with ES-PINN (a
101-point clearing-time scan followed by root refinement of the first smooth
margin zero), (ii) fresh full-network DAE hard-CCT extraction, (iii) the
distilled CCT head, and optionally (iv) one complete trajectory. Every timing
is appended to ``runtime_per_repeat.csv`` as soon as it is measured, and
completed blocks are skipped when the benchmark is rerun. A timing is reused
only if it was measured on the same hardware, with the same number of threads,
for the same checkpoint, severities, clearing-time grid and evaluation
settings; anything else is measured again.
"""

from __future__ import annotations

import functools
import json
import os
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import logsumexp

from es_pinns.cct_head import load_cct_head, predict_cct_head
from es_pinns.config import load_config
from es_pinns.faults import build_fault_dynamics, build_post_fault_y_red
from es_pinns.runs import (
    checkpoint_identity, file_digest, identity_digest, load_run_model, seed_runs, setup_identity,
)
from es_pinns.simulation import (
    assert_event_grid_aligned, run_dae_case, run_ode_case, run_pinn_case,
)

PROTOCOL = "matched50_unseen_dt0.01_T2_tc101_beta50_root1e-5"
SUCCESSFUL = {"ok", "finite", "left_censored", "right_censored"}

# Case key -> setup in configs/, and the scenario of the single-trajectory timing.
RUNTIME_CASES = {
    "case9_ieee": {"system": "IEEE 9-bus", "setup": "case9", "alpha": 0.90, "t_clear": 0.80},
    "case14_ieee": {"system": "IEEE 14-bus", "setup": "case14", "alpha": 0.90, "t_clear": 1.00},
    "case30_ieee": {"system": "IEEE 30-bus", "setup": "case30", "alpha": 0.70, "t_clear": 0.70},
}


def _swing_rhs(system, x, Y_red, Pm):
    """Reduced swing right-hand side used on the timed ODE CCT path."""
    n_gen = system.n_gen
    delta, omega = x[:n_gen], x[n_gen:]
    Ymag, Yphi = np.abs(Y_red), np.angle(Y_red)
    Pe = np.zeros(n_gen, dtype=float)
    for i in range(n_gen):
        for j in range(n_gen):
            Pe[i] += (
                system.E_mag[i] * system.E_mag[j] * Ymag[i, j]
                * np.cos(delta[i] - delta[j] - Yphi[i, j])
            )
    ddelta = system.wb * (omega - system.omega0)
    domega = (Pm - Pe - system.D * (omega - system.omega0)) / (2.0 * system.H)
    return np.concatenate([ddelta, domega])


def _assert_finite_trajectory(traj):
    if not (np.all(np.isfinite(traj.t)) and np.all(np.isfinite(traj.delta))
            and np.all(np.isfinite(traj.omega))):
        raise FloatingPointError(f"{traj.source} trajectory contains non-finite values.")


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()


def _first_transition(row):
    row = np.asarray(row, dtype=float)
    if not np.all(np.isfinite(row)):
        raise FloatingPointError("Margin row contains non-finite values.")
    stable = row < 0.0
    if not stable[0]:
        return "left_censored", None
    indices = np.flatnonzero(stable[:-1] & ~stable[1:])
    if len(indices) == 0:
        return "right_censored", None
    return "finite", int(indices[0])


def _hard_angle_margin(traj):
    delta = np.asarray(traj.delta, dtype=float)
    separation = np.max(delta, axis=1) - np.min(delta, axis=1)
    return float(np.max(separation) - np.pi)


def dae_hard_cct(system, cfg, alpha, tc_values, cct_hint):
    """Fresh full-network DAE hard CCT on a clearing-time grid.

    The hint (an ODE CCT) changes only the rollout order; every stability sign
    and the final root come from DAE rollouts. The root is interpolated
    linearly between the two bracketing hard margins.
    """
    tc_values = np.asarray(tc_values, dtype=float)
    cache, failures = {}, {}

    def margin_at(index):
        index = int(index)
        if index not in cache:
            try:
                traj = run_dae_case(system, cfg, float(alpha), float(tc_values[index]))
                value = _hard_angle_margin(traj)
                if not np.isfinite(value):
                    raise FloatingPointError("non-finite DAE hard margin")
                cache[index] = value
            except (RuntimeError, FloatingPointError, ValueError) as exc:
                cache[index] = np.nan
                failures[index] = f"{type(exc).__name__}: {exc}"
        return cache[index]

    def result(status, cct=np.nan, lo=None, hi=None, m_lo=np.nan, m_hi=np.nan):
        return {
            "status": status, "dae_cct_s": float(cct),
            "bracket_lo_s": np.nan if lo is None else float(tc_values[lo]),
            "bracket_hi_s": np.nan if hi is None else float(tc_values[hi]),
            "margin_lo_rad": float(m_lo), "margin_hi_rad": float(m_hi),
            "n_dae_rollouts": len(cache),
            "n_solver_failures": len(failures),
            "solver_message": next(iter(failures.values()), ""),
        }

    if len(tc_values) < 2 or not np.isfinite(cct_hint):
        return result("invalid_bracket")
    insertion = int(np.searchsorted(tc_values, cct_hint, side="right"))
    lo = int(np.clip(insertion - 1, 0, len(tc_values) - 2))
    hi = lo + 1
    m_lo, m_hi = margin_at(lo), margin_at(hi)
    if not (np.isfinite(m_lo) and np.isfinite(m_hi)):
        return result("solver_failure", lo=lo, hi=hi, m_lo=m_lo, m_hi=m_hi)

    if m_lo < 0.0 <= m_hi:
        pass
    elif m_lo < 0.0 and m_hi < 0.0:
        lo, m_lo = hi, m_hi
        step = 1
        while lo < len(tc_values) - 1:
            candidate = min(len(tc_values) - 1, lo + step)
            value = margin_at(candidate)
            if not np.isfinite(value):
                return result("solver_failure", lo=lo, hi=candidate, m_lo=m_lo)
            if value >= 0.0:
                hi, m_hi = candidate, value
                break
            lo, m_lo = candidate, value
            step *= 2
        else:
            return result("right_censored", cct=tc_values[lo], lo=lo, m_lo=m_lo)
    elif m_lo >= 0.0 and m_hi >= 0.0:
        hi, m_hi = lo, m_lo
        step = 1
        while hi > 0:
            candidate = max(0, hi - step)
            value = margin_at(candidate)
            if not np.isfinite(value):
                return result("solver_failure", lo=candidate, hi=hi, m_hi=m_hi)
            if value < 0.0:
                lo, m_lo = candidate, value
                break
            hi, m_hi = candidate, value
            step *= 2
        else:
            return result("left_censored", cct=tc_values[hi], hi=hi, m_hi=m_hi)
    else:
        return result("nonmonotone_local_signs", lo=lo, hi=hi, m_lo=m_lo, m_hi=m_hi)

    while hi - lo > 1:
        mid = (lo + hi) // 2
        m_mid = margin_at(mid)
        if not np.isfinite(m_mid):
            return result("solver_failure", lo=lo, hi=hi, m_lo=m_lo, m_hi=m_hi)
        if m_mid < 0.0:
            lo, m_lo = mid, m_mid
        else:
            hi, m_hi = mid, m_mid
    t_lo, t_hi = float(tc_values[lo]), float(tc_values[hi])
    denom = m_hi - m_lo
    root = 0.5 * (t_lo + t_hi) if abs(denom) < 1e-12 else t_lo - m_lo * (t_hi - t_lo) / denom
    return result("finite", cct=root, lo=lo, hi=hi, m_lo=m_lo, m_hi=m_hi)


class RuntimeBenchmark:
    """Resumable CCT-query timing for one device pass (``"cpu"`` or ``"cuda"``).

    Reduced-ODE, DAE and distilled-head timings are taken only in the CPU
    pass; the ES-PINN timings are taken in both.
    """

    def __init__(self, runs_root, output_dir, *, cases=("case30_ieee",), device="cpu",
                 beta=50.0, smooth_abs_eps=1.0e-6, root_xtol=1.0e-5, tc_grid=None,
                 n_severities=50, force=False):
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda.")
        self.device = device
        self.cases = list(cases)
        self.beta, self.smooth_abs_eps, self.root_xtol = beta, smooth_abs_eps, root_xtol
        self.tc_grid = np.linspace(0.50, 1.50, 101) if tc_grid is None else np.asarray(tc_grid)
        self.n_severities = int(n_severities)
        self.force = force
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.raw_path = self.output_dir / "runtime_per_repeat.csv"
        self.summary_path = self.output_dir / "runtime_summary.csv"
        self.table_path = self.output_dir / "runtime_table_case30.tex"
        self.dae_detail_path = self.output_dir / "matched50_dae_cct_runtime.csv"

        if self.raw_path.exists():
            try:
                rows = pd.read_csv(self.raw_path)
            except pd.errors.EmptyDataError:
                rows = pd.DataFrame()
        else:
            rows = pd.DataFrame()
        self.rows = rows.to_dict("records")

        self.runs = {key: seed_runs(runs_root, RUNTIME_CASES[key]["setup"], "es_pinn", [0])[0]
                     for key in self.cases}
        self.models, self.systems, self.configs, self.heads = {}, {}, {}, {}
        for case in self.cases:
            model, system, cfg, checkpoint = self._load_model(case)
            if str(model.device) != device:
                raise RuntimeError(f"Model loaded on {model.device}, expected {device}. "
                                   "Restart the kernel.")
            self.models[case], self.systems[case], self.configs[case] = model, system, cfg
            head_path = self.runs[case] / "report" / "cct_head.pt"
            if device == "cpu" and head_path.exists():
                self.heads[case] = load_cct_head(head_path, map_location="cpu")
            print(case, "checkpoint=", checkpoint.name, "head=", head_path.exists())
        self.alphas = {case: self._unseen_alphas(self.configs[case]) for case in self.cases}
        self.hardware = (torch.cuda.get_device_name(0) if device == "cuda" else _cpu_name())
        self.threads = {"torch": torch.get_num_threads(),
                        "interop": torch.get_num_interop_threads(), "cpus": _cpu_count()}
        self.checkpoint_id = {case: checkpoint_identity(self.runs[case], "es_pinn")
                              for case in self.cases}
        self.identity = {case: self._identity(case) for case in self.cases}
        self._drop_stale_rows()

    # -- setup -----------------------------------------------------------------

    def _load_model(self, case):
        original_cuda, original_mps = torch.cuda.is_available, torch.backends.mps.is_available
        if self.device == "cpu":
            # ESPINN selects CUDA or MPS automatically; mask both for a CPU pass.
            # The stand-ins keep ``__wrapped__``, which torch._dynamo reads on import.
            def unavailable(original):
                @functools.wraps(original)
                def is_available():
                    return False
                return is_available

            torch.cuda.is_available = unavailable(original_cuda)
            torch.backends.mps.is_available = unavailable(original_mps)
        try:
            return load_run_model(self.runs[case], "es_pinn",
                                  load_config(RUNTIME_CASES[case]["setup"]))
        finally:
            torch.cuda.is_available, torch.backends.mps.is_available = original_cuda, original_mps

    def _identity(self, case):
        """Everything a timing of this pass depends on."""
        head_path = self.runs[case] / "report" / "cct_head.pt"
        return identity_digest(
            protocol=PROTOCOL, device=self.device, hardware=self.hardware, threads=self.threads,
            setup=setup_identity(self.systems[case], self.configs[case]),
            checkpoint=self.checkpoint_id[case],
            head=file_digest(head_path) if case in self.heads else None,
            alphas=self.alphas[case], tc_grid=self.tc_grid, beta=self.beta,
            smooth_abs_eps=self.smooth_abs_eps, root_xtol=self.root_xtol)

    def _drop_stale_rows(self):
        """Forget timings of this pass measured under another identity."""
        device = self.device.upper()
        kept = [r for r in self.rows if not (
            r.get("case") in self.identity and r.get("device") == device
            and str(r.get("identity")) != self.identity[r["case"]])]
        if len(kept) != len(self.rows):
            print(f"Discarding {len(self.rows) - len(kept)} {device} timings measured "
                  "under other settings.")
            self.rows = kept
            if self.raw_path.exists():
                self._save()

    def _unseen_alphas(self, cfg):
        """Midpoints between training severities, thinned to ``n_severities``."""
        alpha_train = np.asarray(cfg.alphas, dtype=float)
        unseen = 0.5 * (alpha_train[:-1] + alpha_train[1:])
        if len(unseen) < self.n_severities:
            raise ValueError(f"Only {len(unseen)} interleaved unseen severities are available; "
                             f"{self.n_severities} requested.")
        if len(unseen) > self.n_severities:
            indices = np.unique(np.rint(np.linspace(
                0, len(unseen) - 1, self.n_severities)).astype(int))
            unseen = unseen[indices]
        if len(unseen) != self.n_severities:
            raise RuntimeError(f"Expected {self.n_severities} severities, got {len(unseen)}.")
        return unseen

    def severities(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"case": case, "run_dir": str(self.runs[case]), "n_severities": len(values),
             "alpha_min": values.min(), "alpha_max": values.max()}
            for case, values in self.alphas.items()
        ])

    # -- timing primitives -----------------------------------------------------

    def _synchronize(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def _timed(self, fn):
        self._synchronize()
        start = time.perf_counter()
        result = fn()
        self._synchronize()
        return result, time.perf_counter() - start

    def _smooth_margin(self, delta):
        delta = np.asarray(delta, dtype=float)
        values = []
        for i in range(delta.shape[-1]):
            for j in range(i + 1, delta.shape[-1]):
                diff = delta[..., i] - delta[..., j]
                values.append(np.sqrt(diff * diff + self.smooth_abs_eps ** 2))
        values = np.stack(values, axis=-1)
        axes = tuple(range(1, values.ndim)) if values.ndim > 2 else (0, 1)
        return logsumexp(self.beta * values, axis=axes) / self.beta - np.pi

    def ode_cct(self, system, cfg, alpha):
        """Reduced-ODE smooth-margin CCT: grid scan, then Brent refinement."""
        t_eval = np.linspace(0.0, cfg.t_total, int(round(cfg.t_total / cfg.dt)) + 1)
        x0 = np.concatenate([system.delta0, system.omega0])
        dynamics = build_fault_dynamics(system, cfg, float(alpha))
        Y_post = build_post_fault_y_red(system, cfg)
        fault_solution = solve_ivp(
            lambda t, x: _swing_rhs(system, x, dynamics.Y_fault, dynamics.Pm_fault),
            (cfg.t_fault, float(self.tc_grid[-1])), x0, dense_output=True,
            rtol=1e-6, atol=1e-9,
        )
        if not fault_solution.success:
            raise RuntimeError(fault_solution.message)
        cache = {}

        def margin(t_clear):
            tc = float(t_clear)
            key = round(tc, 12)
            if key in cache:
                return cache[key]
            post = solve_ivp(
                lambda t, x: _swing_rhs(system, x, Y_post, system.Pm0),
                (tc, cfg.t_total), fault_solution.sol(tc), dense_output=True,
                rtol=1e-6, atol=1e-9,
            )
            if not post.success:
                raise RuntimeError(post.message)
            n_gen = system.n_gen
            delta = np.empty((len(t_eval), n_gen), dtype=float)
            pre = t_eval < cfg.t_fault
            fault = (t_eval >= cfg.t_fault) & (t_eval <= tc)
            after = t_eval > tc
            delta[pre] = x0[:n_gen]
            delta[fault] = fault_solution.sol(t_eval[fault])[:n_gen].T
            delta[after] = post.sol(t_eval[after])[:n_gen].T
            cache[key] = float(self._smooth_margin(delta))
            return cache[key]

        margins = np.asarray([margin(tc) for tc in self.tc_grid])
        status, index = _first_transition(margins)
        if status != "finite":
            return np.nan, status
        root = brentq(margin, self.tc_grid[index], self.tc_grid[index + 1], xtol=self.root_xtol)
        return float(root), status

    def pinn_cct(self, model, cfg, alpha):
        """Learned smooth-margin CCT: one batched grid scan, then Brent refinement."""
        t_eval = np.linspace(0.0, cfg.t_total, int(round(cfg.t_total / cfg.dt)) + 1)
        n_tc, n_t = len(self.tc_grid), len(t_eval)
        X = np.column_stack([
            np.tile(t_eval, n_tc),
            np.full(n_tc * n_t, float(alpha)),
            np.repeat(self.tc_grid, n_t),
        ])
        delta, _ = model.predict(X)
        delta = np.asarray(delta).reshape(n_tc, n_t, model.n_gen)
        margins = np.asarray(self._smooth_margin(delta), dtype=float)
        status, index = _first_transition(margins)
        if status != "finite":
            return np.nan, status

        def margin_fn(tc):
            traj = run_pinn_case(model, cfg, float(alpha), float(tc))
            return float(self._smooth_margin(traj.delta))

        root = brentq(margin_fn, self.tc_grid[index], self.tc_grid[index + 1], xtol=self.root_xtol)
        return float(root), status

    # -- bookkeeping -----------------------------------------------------------

    def _mask(self, frame, case, method, device, task):
        return (frame["case"].eq(case) & frame["method"].eq(method)
                & frame["device"].eq(device) & frame["task"].eq(task)
                & frame["identity"].astype(str).eq(self.identity[case]))

    def _block_count(self, case, method, device, task):
        frame = pd.DataFrame(self.rows)
        if frame.empty or not {"case", "method", "device", "task", "identity"}.issubset(frame.columns):
            return 0
        return int(self._mask(frame, case, method, device, task).sum())

    def _clear_block(self, case, method, device, task):
        self.rows = [r for r in self.rows if not (
            r.get("case") == case and r.get("method") == method
            and r.get("device") == device and r.get("task") == task
        )]

    def _completed_alphas(self, case, method, device, task):
        frame = pd.DataFrame(self.rows)
        required = {"case", "method", "device", "task", "identity", "alpha"}
        if frame.empty or not required.issubset(frame.columns):
            return set()
        mask = self._mask(frame, case, method, device, task)
        return set(np.round(frame.loc[mask, "alpha"].astype(float), 12))

    def _append(self, case, method, device, task, repeat, elapsed, alpha, t_clear=np.nan,
                source="timed", cct_s=np.nan, n_dae_rollouts=np.nan,
                n_solver_failures=np.nan, status="ok", inner_repeats=1, message=""):
        self.rows.append({
            "case": case, "system": RUNTIME_CASES[case]["system"],
            "method": method, "device": device, "task": task,
            "repeat": repeat, "elapsed_s": float(elapsed),
            "alpha": float(alpha), "t_clear_s": float(t_clear),
            "protocol": PROTOCOL, "identity": self.identity[case],
            "checkpoint_id": self.checkpoint_id[case], "hardware": self.hardware,
            "torch_threads": self.threads["torch"], "cpus": self.threads["cpus"],
            "source": source, "cct_s": float(cct_s),
            "n_dae_rollouts": float(n_dae_rollouts),
            "n_solver_failures": float(n_solver_failures),
            "status": str(status), "inner_repeats": int(inner_repeats),
            "message": str(message),
        })

    def _save(self):
        pd.DataFrame(self.rows).to_csv(self.raw_path, index=False)

    # -- benchmarks ------------------------------------------------------------

    def time_trajectories(self, *, ode=(3, 30), pinn=(10, 100), dae=(0, 1), run_dae=True):
        """Optional diagnostic: one complete trajectory, ``(warmup, repeats)`` per solver."""
        for case in self.cases:
            spec, system = RUNTIME_CASES[case], self.systems[case]
            cfg, model = self.configs[case], self.models[case]
            alpha, tc = spec["alpha"], spec["t_clear"]
            assert_event_grid_aligned(cfg, [tc])
            blocks = []
            if self.device == "cpu":
                blocks.append(("Reduced ODE", "CPU", ode, lambda: run_ode_case(system, cfg, alpha, tc), False))
                if run_dae:
                    blocks.append(("Full-network DAE", "CPU", dae,
                                   lambda: run_dae_case(system, cfg, alpha, tc), True))
            blocks.append(("ES-PINN", self.device.upper(), pinn,
                           lambda: run_pinn_case(model, cfg, alpha, tc), False))
            task = "one_scenario_trajectory"
            for method, device, (warmup, repeats), run, save_each in blocks:
                if self.force:
                    self._clear_block(case, method, device, task)
                if self._block_count(case, method, device, task) >= repeats:
                    continue
                for _ in range(warmup):
                    run()
                self._clear_block(case, method, device, task)
                for repeat in range(repeats):
                    traj, elapsed = self._timed(run)
                    _assert_finite_trajectory(traj)
                    self._append(case, method, device, task, repeat, elapsed, alpha, tc)
                    if save_each:
                        self._save()
                self._save()
        print("saved:", self.raw_path)

    def time_margin_cct(self, *, ode_warmup=1, pinn_warmup=3):
        """Margin-based CCT per severity: reduced ODE (CPU pass) and ES-PINN."""
        task = "margin_based_cct"
        for case in self.cases:
            system, cfg, model = self.systems[case], self.configs[case], self.models[case]
            alphas = self.alphas[case]
            evaluators = []
            if self.device == "cpu":
                evaluators.append(("Reduced ODE", "CPU", ode_warmup,
                                   lambda a: self.ode_cct(system, cfg, a), "ODE CCT"))
            evaluators.append(("ES-PINN", self.device.upper(), pinn_warmup,
                               lambda a: self.pinn_cct(model, cfg, a), None))
            for method, device, warmup, cct_fn, tag in evaluators:
                tag = tag or f"ES-PINN {device}"
                if self.force:
                    self._clear_block(case, method, device, task)
                done = self._completed_alphas(case, method, device, task)
                pending = [a for a in alphas if round(float(a), 12) not in done]
                if pending:
                    for _ in range(warmup):
                        cct_fn(float(pending[0]))
                for index, alpha in enumerate(alphas):
                    alpha = float(alpha)
                    if round(alpha, 12) in done:
                        continue
                    (cct, status), elapsed = self._timed(lambda: cct_fn(alpha))
                    self._append(case, method, device, task, index, elapsed, alpha,
                                 source="matched_unseen_severity", cct_s=cct, status=status)
                    self._save()
                    print(f"[{tag}] {case} {index + 1}/{len(alphas)} alpha={alpha:.3f} "
                          f"status={status} elapsed={elapsed:.3f}s")
        print("saved:", self.raw_path)

    def time_dae_cct(self):
        """Fresh full-network DAE hard CCT per severity (CPU pass only)."""
        if self.device != "cpu":
            return
        method, device, task = "Full-network DAE", "CPU", "margin_based_cct"
        for case in self.cases:
            system, cfg = self.systems[case], self.configs[case]
            alphas = self.alphas[case]
            if self.force:
                self._clear_block(case, method, device, task)
            done = self._completed_alphas(case, method, device, task)
            for index, alpha in enumerate(alphas):
                alpha = float(alpha)
                if round(alpha, 12) in done:
                    print(f"[DAE RESUME] {case} {index + 1}/{len(alphas)} alpha={alpha:.3f}")
                    continue
                self._synchronize()
                start = time.perf_counter()
                result = None
                try:
                    ode_hint, ode_status = self.ode_cct(system, cfg, alpha)
                    if ode_status == "right_censored":
                        ode_hint = float(self.tc_grid[-1])
                    elif ode_status == "left_censored":
                        ode_hint = float(self.tc_grid[0])
                    elif ode_status != "finite":
                        raise RuntimeError(f"Unsupported ODE hint status {ode_status}.")
                    result = dae_hard_cct(system, cfg, alpha, self.tc_grid, ode_hint)
                    status = result["status"]
                    message = result["solver_message"]
                except Exception as exc:
                    status = "solver_failure"
                    message = f"{type(exc).__name__}: {exc}"
                elapsed = time.perf_counter() - start
                self._append(
                    case, method, device, task, index, elapsed, alpha,
                    source="matched_unseen_fresh_dae",
                    cct_s=np.nan if result is None else result["dae_cct_s"],
                    n_dae_rollouts=np.nan if result is None else result["n_dae_rollouts"],
                    n_solver_failures=np.nan if result is None else result["n_solver_failures"],
                    status=status, message=message,
                )
                self._save()
                pd.DataFrame([r for r in self.rows if (
                    r.get("identity") == self.identity[case] and r.get("method") == method
                    and r.get("task") == task
                )]).to_csv(self.dae_detail_path, index=False)
                rollouts = np.nan if result is None else result["n_dae_rollouts"]
                print(f"[DAE CCT] {case} {index + 1}/{len(alphas)} alpha={alpha:.3f} "
                      f"status={status} rollouts={rollouts} elapsed={elapsed:.2f}s")
        print("saved:", self.raw_path)

    def time_distilled_head(self, *, warmup=1000, inner_repeats=2000):
        """Per-query latency of the distilled CCT head (CPU pass only).

        For each severity, ``inner_repeats`` batch-size-one forwards are
        timed together and the total is divided by ``inner_repeats``.
        """
        if self.device != "cpu":
            return
        method, device, task = "Distilled head", "CPU", "distilled_head_cct"
        for case in self.cases:
            if case not in self.heads:
                print(f"[WARN] {case}: cct_head.pt missing; distilled-head timing skipped.")
                continue
            head, meta = self.heads[case]
            alphas = self.alphas[case]
            if self.force:
                self._clear_block(case, method, device, task)
            done = self._completed_alphas(case, method, device, task)
            pending = [a for a in alphas if round(float(a), 12) not in done]
            if pending:
                warmup_query = np.asarray([pending[0]], dtype=np.float32)
                for _ in range(warmup):
                    predict_cct_head(warmup_query, head, meta)
            for index, alpha in enumerate(alphas):
                alpha = float(alpha)
                if round(alpha, 12) in done:
                    continue
                query = np.asarray([alpha], dtype=np.float32)
                start = time.perf_counter()
                for _ in range(inner_repeats):
                    predict_cct_head(query, head, meta)
                elapsed = (time.perf_counter() - start) / inner_repeats
                self._append(case, method, device, task, index, elapsed, alpha,
                             source="matched_unseen_inner_loop", status="ok",
                             inner_repeats=inner_repeats)
                self._save()
                print(f"[HEAD] {case} {index + 1}/{len(alphas)} alpha={alpha:.3f} "
                      f"latency={1e3 * elapsed:.4f}ms")
        print("saved:", self.raw_path)

    # -- results ---------------------------------------------------------------

    def summary(self) -> pd.DataFrame:
        """Median and spread of the successful timings per case, method, device and task."""
        frame = pd.read_csv(self.raw_path)
        if "identity" not in frame.columns:
            raise RuntimeError(f"{self.raw_path} predates timing identities; rerun the benchmark.")
        frame = frame[frame["protocol"].eq(PROTOCOL) & frame["identity"].notna()].copy()
        # Within this pass only current timings remain; rows of the other pass must
        # come from the same checkpoint and a single setting.
        for case, rows in frame.groupby("case"):
            if rows["checkpoint_id"].nunique() > 1:
                warnings.warn(f"{case}: CPU and CUDA timings come from different checkpoints; "
                              "rerun the other device pass.")
        mixed = frame.groupby(["case", "device"])["identity"].nunique()
        if (mixed > 1).any():
            raise RuntimeError(f"Timings measured under different settings: {mixed[mixed > 1]}")
        group_cols = ["case", "system", "method", "device", "task"]
        coverage = frame.groupby(group_cols, as_index=False).agg(
            attempted=("status", "size"),
            successful=("status", lambda x: x.isin(SUCCESSFUL).sum()),
        )
        successful = frame[frame["status"].isin(SUCCESSFUL)].copy()
        summary = successful.groupby(group_cols, as_index=False).agg(
            n=("elapsed_s", "size"),
            mean_s=("elapsed_s", "mean"),
            std_s=("elapsed_s", "std"),
            median_s=("elapsed_s", "median"),
            q1_s=("elapsed_s", lambda x: x.quantile(0.25)),
            q3_s=("elapsed_s", lambda x: x.quantile(0.75)),
            median_dae_rollouts=(
                "n_dae_rollouts",
                lambda x: np.nan if x.dropna().empty else x.dropna().median(),
            ),
        )
        summary = summary.merge(coverage, on=group_cols, how="outer")
        settings = frame.groupby(group_cols, as_index=False)[["hardware", "torch_threads", "cpus"]].first()
        summary = summary.merge(settings, on=group_cols, how="left")
        summary.to_csv(self.summary_path, index=False)
        return summary

    def latex_table(self, summary, case="case30_ieee") -> str:
        """LaTeX runtime table of one case, written to ``runtime_table_case30.tex``."""
        n_total = self.n_severities

        def lookup(method, device, task):
            rows = summary[(summary["case"].eq(case)) & summary["method"].eq(method)
                           & summary["device"].eq(device) & summary["task"].eq(task)]
            return None if rows.empty else rows.iloc[0]

        def latency(row):
            value_ms = 1e3 * float(row["median_s"])
            if value_ms >= 1e3:
                return f"{value_ms:,.1f}".replace(",", "{,}")
            if value_ms >= 1.0:
                return f"{value_ms:.1f}"
            return f"{value_ms:.3f}"

        def speedup(reference_row, row):
            if reference_row is None or row is None:
                return "--"
            ratio = float(reference_row["median_s"]) / float(row["median_s"])
            if ratio >= 1.0e3:
                exponent = int(np.floor(np.log10(ratio)))
                mantissa = ratio / (10.0 ** exponent)
                return f"${mantissa:.2f}\\times10^{{{exponent}}}$"
            return f"${ratio:.2f}\\times$"

        def completed(row):
            return "--" if row is None else f"{int(row['successful'])}/{n_total}"

        ode_row = lookup("Reduced ODE", "CPU", "margin_based_cct")
        dae_row = lookup("Full-network DAE", "CPU", "margin_based_cct")
        boundary_rows = [
            ("Full-network DAE", "CPU", dae_row, "--"),
            ("Reduced ODE", "CPU", ode_row, speedup(ode_row, ode_row)),
            ("ES-PINN", "CPU", lookup("ES-PINN", "CPU", "margin_based_cct"), None),
            ("ES-PINN", "CUDA", lookup("ES-PINN", "CUDA", "margin_based_cct"), None),
        ]
        head_row = lookup("Distilled head", "CPU", "distilled_head_cct")
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Median CCT-query runtime over the same 50 interleaved unseen severity values on the IEEE 30-bus system. ODE and ES-PINN evaluate 101 clearing-time candidates followed by root refinement. Full-network DAE is recomputed with adaptive hard-margin rollouts and is included as a physical reference. Each distilled-head latency is obtained from 2,000 batch-size-one forwards per severity. Speedups are relative to reduced-ODE CCT extraction.}",
            r"\label{tab:runtime_case30}",
            r"\scriptsize",
            r"\resizebox{\columnwidth}{!}{%",
            r"\begin{tabular}{llccc}",
            r"\toprule",
            r"Evaluator & Device & Median runtime (ms) & Completed & Speedup vs. ODE \\",
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\textit{Boundary extraction}}\\",
        ]
        for method, device, row, gain in boundary_rows:
            if row is None:
                continue
            if gain is None:
                gain = speedup(ode_row, row)
            lines.append(f"{method} & {device} & {latency(row)} & {completed(row)} & {gain} " + "\\\\")
        lines += [r"\addlinespace[2pt]", r"\multicolumn{5}{@{}l}{\textit{Direct deployment readout}}\\"]
        if head_row is not None:
            lines.append(f"Distilled CCT head & CPU & {latency(head_row)} & "
                         f"{completed(head_row)} & {speedup(ode_row, head_row)} " + "\\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"}%", r"\end{table}"]
        latex = "\n".join(lines)
        self.table_path.write_text(latex)
        return latex

    def write_environment(self, n_cpu: int) -> dict:
        environment = {
            "python": platform.python_version(), "pytorch": torch.__version__,
            "runtime_device": self.device, "cpu_affinity": n_cpu,
            "cpu": platform.processor() or platform.machine(),
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "protocol": PROTOCOL,
        }
        path = self.output_dir / f"runtime_environment_{self.device}.json"
        path.write_text(json.dumps(environment, indent=2))
        return environment
