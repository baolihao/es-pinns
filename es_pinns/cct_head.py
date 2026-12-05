"""Distilled CCT readout head.

A small MLP is fitted to the root-refined learned CCT curve of a trained
ES-PINN, giving a direct severity-to-CCT map for fast boundary queries.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

from es_pinns.metrics import cct_error_summary


def _plot_cct_head_curve(
    report_dir: Path,
    alpha: np.ndarray,
    finite: np.ndarray,
    cct_head: np.ndarray,
    cct_label: np.ndarray,
    arr,
    *,
    label_key: str,
) -> None:
    """Save a compact visual comparison of the distilled CCT head."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    if "cct_ode_smooth" in arr.files:
        ref = np.asarray(arr["cct_ode_smooth"], dtype=float)
        ax.plot(alpha, ref, "k--", lw=2, label="ODE smooth")
    if "cct_dae_smooth" in arr.files:
        dae = np.asarray(arr["cct_dae_smooth"], dtype=float)
        ax.plot(alpha, dae, "b-.", lw=1.7, label="DAE smooth")
    ax.plot(alpha[finite], cct_label[finite], "o", ms=3.5, label=label_key)
    ax.plot(alpha[finite], cct_head[finite], "r-", lw=2, label="CCT head")
    ax.set_xlabel("alpha (fault severity)")
    ax.set_ylabel("CCT [s]")
    ax.set_title("Distilled CCT curve")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    err_ms = np.full_like(cct_head, np.nan, dtype=float)
    err_ms[finite] = 1000.0 * (cct_head[finite] - cct_label[finite])
    ax.plot(alpha[finite], err_ms[finite], "r-", lw=1.8)
    ax.axhline(0.0, color="gray", ls=":")
    ax.set_xlabel("alpha (fault severity)")
    ax.set_ylabel(f"error vs {label_key} [ms]")
    ax.set_title("Distillation error")
    ax.grid(True, alpha=0.3)

    fig.suptitle("CCT Head Distillation", fontsize=11, y=1.03)
    fig.tight_layout()
    out = report_dir / "cct_head_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] saved -> {out}")


class CCTHeadMLP(nn.Module):
    """Small scalar MLP mapping normalized alpha to normalized CCT."""

    def __init__(
        self,
        *,
        hidden: int = 64,
        depth: int = 2,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1.")
        activations = {
            "silu": nn.SiLU,
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
        }
        if activation not in activations:
            raise ValueError(f"Unsupported activation={activation!r}.")
        act = activations[activation]

        layers: list[nn.Module] = []
        in_dim = 1
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(act())
            in_dim = hidden
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, alpha_norm: torch.Tensor) -> torch.Tensor:
        if alpha_norm.ndim == 1:
            alpha_norm = alpha_norm[:, None]
        return self.net(alpha_norm).squeeze(-1)


@dataclass
class CCTHeadMetrics:
    n_alpha: int
    n_finite_train: int
    n_censored: int
    distill_mae_ms: float
    distill_max_ms: float
    vs_ode_smooth_mae_ms: float | None
    vs_ode_smooth_max_ms: float | None
    vs_dae_smooth_mae_ms: float | None
    vs_dae_smooth_max_ms: float | None
    eval_ms_per_curve: float
    eval_ms_per_point: float


def _write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str] | None = None) -> None:
    rows = list(rows)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _summary_pair(pred: np.ndarray, ref: np.ndarray) -> tuple[float | None, float | None]:
    summary = cct_error_summary(pred, ref)
    if summary.n_valid == 0:
        return None, None
    return summary.mean_abs_ms, summary.max_abs_ms


def _time_head_eval(
    model: CCTHeadMLP,
    alpha_norm: torch.Tensor,
    *,
    repeats: int = 200,
) -> tuple[float, float]:
    if repeats <= 0:
        repeats = 1
    model.eval()
    with torch.no_grad():
        # Warmup for fairer timing.
        for _ in range(min(10, repeats)):
            _ = model(alpha_norm)
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = model(alpha_norm)
        elapsed = time.perf_counter() - t0
    ms_per_curve = 1000.0 * elapsed / repeats
    ms_per_point = ms_per_curve / max(int(alpha_norm.numel()), 1)
    return float(ms_per_curve), float(ms_per_point)


def train_cct_head_from_report(
    report_dir: str | Path,
    *,
    label_key: str = "cct_pinn",
    hidden: int = 64,
    depth: int = 2,
    activation: str = "silu",
    steps: int = 5000,
    lr: float = 1e-3,
    weight_decay: float = 1e-6,
    seed: int = 0,
    timing_repeats: int = 200,
    device: str | torch.device = "cpu",
) -> CCTHeadMetrics:
    """
    Train a CCT distillation head from ``report_arrays.npz``.

    The head fits finite values of ``label_key`` only.  Rows where the extracted
    CCT is ``+inf`` are preserved as censored in the saved prediction curve.
    """
    report_dir = Path(report_dir)
    arrays_path = report_dir / "report_arrays.npz"
    if not arrays_path.exists():
        raise FileNotFoundError(f"Missing {arrays_path}; run the report cell first.")

    arr = np.load(arrays_path)
    alpha = np.asarray(arr["alpha_grid"], dtype=np.float32)
    if label_key not in arr.files:
        raise KeyError(f"{label_key!r} not found in {arrays_path}.")
    cct_label = np.asarray(arr[label_key], dtype=np.float32)
    finite = np.isfinite(cct_label)
    if int(np.sum(finite)) < 4:
        raise ValueError(
            f"Need at least 4 finite CCT rows to distill; got {int(np.sum(finite))}."
        )

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = torch.device(device)

    alpha_min = float(np.min(alpha))
    alpha_max = float(np.max(alpha))
    alpha_center = 0.5 * (alpha_min + alpha_max)
    alpha_scale = 0.5 * max(alpha_max - alpha_min, 1e-12)
    alpha_norm_np = (alpha - alpha_center) / alpha_scale

    y = cct_label[finite].astype(np.float32)
    y_mean = float(np.mean(y))
    y_std = float(np.std(y))
    if y_std < 1e-8:
        y_std = 1.0

    x_train = torch.tensor(alpha_norm_np[finite], dtype=torch.float32, device=device)
    y_train = torch.tensor((y - y_mean) / y_std, dtype=torch.float32, device=device)

    model = CCTHeadMLP(hidden=hidden, depth=depth, activation=activation).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        pred = model(x_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        opt.step()

    alpha_norm = torch.tensor(alpha_norm_np, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        pred_norm = model(alpha_norm).detach().cpu().numpy()
    cct_head_raw = pred_norm.astype(np.float64) * y_std + y_mean
    cct_head = np.full_like(cct_label, np.inf, dtype=np.float64)
    cct_head[finite] = cct_head_raw[finite]

    distill = cct_error_summary(cct_head, cct_label)
    ode_mae, ode_max = (None, None)
    dae_mae, dae_max = (None, None)
    if "cct_ode_smooth" in arr.files:
        ode_mae, ode_max = _summary_pair(cct_head, np.asarray(arr["cct_ode_smooth"], dtype=float))
    if "cct_dae_smooth" in arr.files:
        dae_mae, dae_max = _summary_pair(cct_head, np.asarray(arr["cct_dae_smooth"], dtype=float))

    ms_curve, ms_point = _time_head_eval(model, alpha_norm, repeats=timing_repeats)
    metrics = CCTHeadMetrics(
        n_alpha=int(alpha.shape[0]),
        n_finite_train=int(np.sum(finite)),
        n_censored=int(np.sum(~finite)),
        distill_mae_ms=distill.mean_abs_ms,
        distill_max_ms=distill.max_abs_ms,
        vs_ode_smooth_mae_ms=ode_mae,
        vs_ode_smooth_max_ms=ode_max,
        vs_dae_smooth_mae_ms=dae_mae,
        vs_dae_smooth_max_ms=dae_max,
        eval_ms_per_curve=ms_curve,
        eval_ms_per_point=ms_point,
    )

    ckpt = {
        "state_dict": model.cpu().state_dict(),
        "hidden": int(hidden),
        "depth": int(depth),
        "activation": activation,
        "alpha_center": alpha_center,
        "alpha_scale": alpha_scale,
        "y_mean": y_mean,
        "y_std": y_std,
        "label_key": label_key,
    }
    torch.save(ckpt, report_dir / "cct_head.pt")

    np.savez_compressed(
        report_dir / "cct_head_predictions.npz",
        alpha_grid=alpha.astype(float),
        finite_mask=finite,
        cct_head=cct_head,
        cct_label=cct_label.astype(float),
        label_key=np.asarray(label_key),
    )

    curve_rows = []
    for i, a in enumerate(alpha.astype(float)):
        row = {
            "alpha": float(a),
            "finite_label": bool(finite[i]),
            "cct_head": float(cct_head[i]),
            label_key: float(cct_label[i]),
        }
        for key in ("cct_ode", "cct_ode_smooth", "cct_dae", "cct_dae_smooth"):
            if key in arr.files:
                row[key] = float(np.asarray(arr[key], dtype=float)[i])
        curve_rows.append(row)
    _write_csv(report_dir / "cct_head_curve.csv", curve_rows)
    _plot_cct_head_curve(
        report_dir,
        alpha.astype(float),
        finite,
        cct_head,
        cct_label.astype(float),
        arr,
        label_key=label_key,
    )

    metric_rows = [{"metric": k, "value": v} for k, v in asdict(metrics).items()]
    _write_csv(report_dir / "cct_head_metrics.csv", metric_rows, ["metric", "value"])

    config = {
        "label_key": label_key,
        "hidden": int(hidden),
        "depth": int(depth),
        "activation": activation,
        "steps": int(steps),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "timing_repeats": int(timing_repeats),
    }
    with open(report_dir / "cct_head_config.json", "w") as f:
        json.dump(config, f, indent=2)

    return metrics


def load_cct_head(path: str | Path, *, map_location: str | torch.device = "cpu") -> tuple[CCTHeadMLP, dict]:
    """Load a saved CCT distillation head and its normalization metadata."""
    ckpt = torch.load(path, map_location=map_location)
    model = CCTHeadMLP(
        hidden=int(ckpt["hidden"]),
        depth=int(ckpt["depth"]),
        activation=str(ckpt["activation"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_cct_head(alpha: np.ndarray, model: CCTHeadMLP, meta: dict) -> np.ndarray:
    """Evaluate a loaded CCT head on alpha values."""
    alpha = np.asarray(alpha, dtype=np.float32)
    alpha_norm = (alpha - float(meta["alpha_center"])) / float(meta["alpha_scale"])
    with torch.no_grad():
        pred_norm = model(torch.tensor(alpha_norm, dtype=torch.float32)).cpu().numpy()
    return pred_norm * float(meta["y_std"]) + float(meta["y_mean"])
