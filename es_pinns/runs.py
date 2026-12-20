"""Run directories, shared caches and small I/O helpers.

Every trained model lives in ``runs/<setup>/<method>/seed<k>/``.  Training
arrays generated once per setup are cached in ``runs/<setup>/_data/`` and
linked into each run directory, and deterministic ODE boundary references
are cached in ``runs/<setup>/_reference/``.
"""

from __future__ import annotations

import csv
import fcntl
import json
import os
import pickle
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from es_pinns.data.ode import ODEDataGenerator
from es_pinns.faults import FaultConfig, build_post_fault_y_red


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_dir(runs_root: str | Path, setup: str, method: str, seed: int) -> Path:
    return Path(runs_root) / setup / method / f"seed{int(seed)}"


def data_dir(runs_root: str | Path, setup: str) -> Path:
    return Path(runs_root) / setup / "_data"


def reference_dir(runs_root: str | Path, setup: str) -> Path:
    return Path(runs_root) / setup / "_reference"


@contextmanager
def file_lock(path: str | Path):
    """Exclusive inter-process lock, used when several jobs share a cache."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def guard_run_dir(path: str | Path, *, allow_existing: bool, training: bool) -> None:
    """Refuse to overwrite a finished run unless explicitly recovering it."""
    path = Path(path)
    protected = []
    if path.exists():
        protected.extend(path.glob("*model*.pt"))
        protected.extend((path / "report").glob("*.npz"))
        protected.extend((path / "report").glob("metrics_summary.csv"))
    if protected and not allow_existing:
        raise FileExistsError(
            f"Refusing to overwrite {path}. Use a new seed, or set "
            "allow_existing=True with training disabled to rebuild the report."
        )
    if protected and allow_existing and training:
        raise RuntimeError("Rebuilding an existing run requires training to be disabled.")


def training_data_paths(directory: str | Path, cfg: FaultConfig) -> tuple[Path, Path, Path]:
    directory = Path(directory)
    return (
        directory / f"X_train_{cfg.tag}.npy",
        directory / f"Y_train_{cfg.tag}.npy",
        directory / f"pinn_params_{cfg.tag}.pkl",
    )


def load_training_data(system, cfg: FaultConfig, directory: str | Path, *, regenerate: bool = False):
    """Load the reduced-ODE training set for ``cfg``, generating it once if needed.

    Returns ``(X_train, Y_train, params)``.
    """
    directory = Path(directory)
    x_path, y_path, params_path = training_data_paths(directory, cfg)
    generator = ODEDataGenerator(system, cfg)
    with file_lock(directory / ".generation.lock"):
        if regenerate or not (x_path.exists() and y_path.exists() and params_path.exists()):
            print(f"[DATA] generating -> {directory}")
            X_train, Y_train, _ = generator.generate()
            generator.save(X_train, Y_train, directory)
        else:
            X_train = np.load(x_path)
            Y_train = np.load(y_path)
    with open(params_path, "rb") as handle:
        params = pickle.load(handle)
    if cfg.clearing_strategy != "restore" and "Y_red_post" not in params:
        params["Y_red_post"] = generator._build_Y_red_post()
    return X_train, Y_train, params


def link_training_data(run_path: str | Path, directory: str | Path, cfg: FaultConfig) -> None:
    """Symlink the shared training arrays into a run directory."""
    run_path = Path(run_path)
    for shared in training_data_paths(directory, cfg):
        link = run_path / shared.name
        if link.is_symlink() and not link.exists():
            link.unlink()
        if not link.exists():
            link.symlink_to(shared.resolve())


def write_csv(path: str | Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"[CSV] saved -> {path}")


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    print(f"[JSON] saved -> {path}")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def save_trajectory(traj, path: str | Path) -> None:
    """Save one :class:`TrajectoryResult` as a compressed ``.npz`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        t=np.asarray(traj.t),
        delta=np.asarray(traj.delta),
        omega=np.asarray(traj.omega),
        alpha=float(traj.alpha),
        t_clear=float(traj.t_clear),
        source=str(traj.source),
    )


def runtime_environment() -> dict:
    """Threads, devices and library versions of the current process."""
    return dict(
        cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        pytorch=str(torch.__version__),
        intraop_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        slurm_cpus=os.environ.get("SLURM_CPUS_ON_NODE"),
        cuda_build=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )


# ---------------------------------------------------------------------------
# Loading trained runs
# ---------------------------------------------------------------------------

CHECKPOINTS = {
    "es_pinn": "pinn_model",
    "vanilla_pinn": "vanilla_model",
    "xpinn": "xpinn_model",
    "pi_deeponet": "deeponet_model",
}


def checkpoint_stem(method: str) -> str:
    """Checkpoint file stem of a method (ablations use the ES-PINN stem)."""
    return CHECKPOINTS.get(method, "pinn_model")


def seed_runs(runs_root: str | Path, setup: str, method: str, seeds=None) -> dict[int, Path]:
    """Map seed -> run directory for every trained run of ``setup/method``."""
    root = Path(runs_root) / setup / method
    stem = checkpoint_stem(method)
    found = {}
    for path in sorted(root.glob("seed*")):
        seed = int(path.name[4:])
        if seeds is not None and seed not in seeds:
            continue
        if (path / f"{stem}.pt").exists() or (path / f"{stem}_best.pt").exists():
            found[seed] = path
    if seeds is not None and set(found) != set(seeds):
        missing = sorted(set(seeds) - set(found))
        raise FileNotFoundError(f"No trained {setup}/{method} run for seeds {missing} under {root}")
    return found


def checkpoint_paths(run_path: str | Path, method: str) -> tuple[Path, Path]:
    """``(evaluated, full)`` checkpoints: the best-validation one if present."""
    run_path = Path(run_path)
    stem = checkpoint_stem(method)
    best, full = run_path / f"{stem}_best.pt", run_path / f"{stem}.pt"
    target = best if best.exists() else full
    if not target.exists():
        raise FileNotFoundError(f"No {stem} checkpoint in {run_path}")
    return target, (full if full.exists() else target)


# ---------------------------------------------------------------------------
# Cache identities
# ---------------------------------------------------------------------------
#
# Evaluation results are cached so that long collections resume. A cache is
# reused only while everything that determines its numbers is unchanged: the
# evaluated checkpoint (by content), the system and fault scenario, the
# reference it is compared with and the protocol parameters. Each cache file
# gets a ``<name>.identity`` sidecar holding a digest of these parts;
# row-based resume files carry the digest in a column instead.

def _identity_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def identity_digest(**parts) -> str:
    """Short digest of everything that determines a cached result."""
    import hashlib

    text = json.dumps(parts, sort_keys=True, default=_identity_default)
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def file_digest(*paths: str | Path) -> str:
    """Digest of file contents (checkpoints, training arrays, system files)."""
    import hashlib

    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()[:20]


def checkpoint_identity(run_path: str | Path, method: str) -> str:
    """Content digest of the checkpoint that evaluation loads for a run."""
    target, _ = checkpoint_paths(run_path, method)
    return file_digest(target)


def setup_identity(system, cfg: FaultConfig) -> str:
    """Digest of a power system file and fault scenario."""
    return identity_digest(system=file_digest(system.params_path), cfg=cfg)


def resumable_rows(frame, current: dict, key_columns, identity_column="identity"):
    """Rows of a resume file that still belong to the current selection.

    ``current`` maps a key tuple (values of ``key_columns``, e.g. method and
    seed) to its current identity. Rows of keys outside ``current``, or written
    for another identity, are dropped.
    """
    import pandas as pd

    if frame is None or frame.empty or identity_column not in frame.columns \
            or not set(key_columns).issubset(frame.columns):
        return pd.DataFrame(columns=list(frame.columns) if frame is not None else [])
    keys = list(frame[list(key_columns)].itertuples(index=False, name=None))
    keep = [current.get(tuple(_plain(v) for v in key)) == ident
            for key, ident in zip(keys, frame[identity_column].astype(str))]
    return frame.loc[keep].reset_index(drop=True)


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def read_resume_csv(path: str | Path):
    """A resume CSV, or an empty frame when it is missing or empty."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _identity_path(cache_path: Path) -> Path:
    return cache_path.with_name(cache_path.name + ".identity")


def cache_record(cache_path: str | Path) -> dict:
    """What the sidecar of ``cache_path`` records: its identity and any components."""
    sidecar = _identity_path(Path(cache_path))
    if not sidecar.exists():
        return {}
    text = sidecar.read_text().strip()
    try:
        record = json.loads(text)
    except ValueError:
        record = None
    return record if isinstance(record, dict) else {"identity": text}


def cache_is_current(cache_path: str | Path, identity: str) -> bool:
    """True if ``cache_path`` exists and was written for ``identity``."""
    return Path(cache_path).exists() and cache_record(cache_path).get("identity") == identity


def mark_cache(cache_path: str | Path, identity: str, **components) -> None:
    """Record the identity of a cache file that has just been written.

    ``components`` (for example the checkpoint digest) let other collectors
    check the part of the identity they depend on.
    """
    record = {"identity": identity, **components}
    _identity_path(Path(cache_path)).write_text(json.dumps(record, sort_keys=True) + "\n")


def load_run_arrays(run_path: str | Path, full_checkpoint: str | Path):
    """Training arrays of a run, from the linked ``.npy`` files or the checkpoint."""
    run_path = Path(run_path)
    xs, ys = sorted(run_path.glob("X_train_*.npy")), sorted(run_path.glob("Y_train_*.npy"))
    if xs and ys:
        return np.load(xs[0]), np.load(ys[0])
    payload = torch.load(full_checkpoint, map_location="cpu", weights_only=False)
    if payload.get("X_np") is None or payload.get("Y_np") is None:
        raise FileNotFoundError(f"Training arrays are missing for {run_path}")
    return np.asarray(payload["X_np"]), np.asarray(payload["Y_np"])


def load_run_model(run_path: str | Path, method: str, config: dict):
    """Rebuild a trained model for evaluation.

    Returns ``(model, system, cfg, checkpoint)``.  The architecture and
    structural options are read from the checkpoint, the fault scenario from
    the setup configuration.
    """
    from es_pinns.config import fault_config, system_path
    from es_pinns.models import ESPINN, PIDeepONet, VanillaPINN, XPINN
    from es_pinns.system import PowerSystem

    run_path = Path(run_path)
    target, full = checkpoint_paths(run_path, method)
    X, Y = load_run_arrays(run_path, full)
    cfg = fault_config(config)
    trained_alpha = np.unique(np.round(X[:, 1], 12))
    if len(trained_alpha) != cfg.n_alpha:
        raise ValueError(f"{run_path} was trained on {len(trained_alpha)} severities, "
                         f"the configuration has {cfg.n_alpha}.")
    with open(sorted(run_path.glob("pinn_params_*.pkl"))[0], "rb") as handle:
        params = pickle.load(handle)
    system = PowerSystem(system_path(config))
    if cfg.clearing_strategy != "restore" and "Y_red_post" not in params:
        params["Y_red_post"] = build_post_fault_y_red(system, cfg)
    ck = torch.load(target, map_location="cpu", weights_only=False)
    common = dict(
        X_train=X, Y_train=Y, params=params,
        delta0_const=system.delta0, omega0_const=system.omega0,
        batch_size=min(1024, len(X)), n_colloc_d1=1, n_colloc_d2=1, n_colloc_d3=1,
        boundary_loss_weight=float(ck.get("boundary_loss_weight", 0.0)),
    )
    if method == "vanilla_pinn":
        model = VanillaPINN(layers=ck["_arch_d1"], **common)
    elif method == "pi_deeponet":
        model = PIDeepONet(
            branch_hidden=ck["branch_hidden"], trunk_hidden=ck["trunk_hidden"],
            latent_dim=int(ck["latent_dim"]),
            initial_loss_weight=float(ck.get("initial_loss_weight", 5.0)), **common,
        )
    elif method == "xpinn":
        model = XPINN(layers=ck["_arch_d2"], layers_d2=ck["_arch_d2"], layers_d3=ck["_arch_d3"],
                      siren_w0=float(ck.get("siren_w0", 5.0)), **common)
    else:
        model = ESPINN(
            layers=ck["_arch_d2"], layers_d2=ck["_arch_d2"], layers_d3=ck["_arch_d3"],
            siren_w0=float(ck.get("siren_w0", 5.0)),
            taylor_gate_scale=float(ck.get("taylor_gate_scale", 0.10)),
            taylor_gate_power=int(ck.get("taylor_gate_power", 2)),
            detach_taylor_coeffs=bool(ck.get("detach_taylor_coeffs", True)),
            use_taylor_terms=bool(ck.get("use_taylor_terms", True)),
            use_physics_residual=bool(ck.get("use_physics_residual", True)),
            soft_clearing_interface=bool(ck.get("soft_clearing_interface", False)),
            interface_loss_weight=float(ck.get("interface_loss_weight", 0.0)),
            w_dd=float(ck.get("w_dd", 1.0)), w_do=float(ck.get("w_do", 1.0)),
            w_pd=float(ck.get("w_pd", 0.01)), w_po=float(ck.get("w_po", 100.0)),
            **common,
        )
    model.load(str(target), restore_data=False)
    model.eval()
    return model, system, cfg, target


class Run:
    """A trained model together with its power system and fault scenario.

    Created by :func:`load_run`. ``model``, ``system`` and ``cfg`` are the
    objects returned by :func:`load_run_model`, for use with the lower-level
    functions of the package.
    """

    def __init__(self, path: Path, setup: str, method: str, model, system, cfg: FaultConfig,
                 checkpoint: Path):
        self.path = path
        self.setup = setup
        self.method = method
        self.model = model
        self.system = system
        self.cfg = cfg
        self.checkpoint = checkpoint

    def __repr__(self) -> str:
        return f"Run(setup={self.setup!r}, method={self.method!r}, path='{self.path}')"

    def trajectory(self, alpha: float, t_clear: float):
        """Learned rotor angles and speeds for one severity and clearing time."""
        from es_pinns.simulation import run_pinn_case

        return run_pinn_case(self.model, self.cfg, alpha, t_clear)

    def reference_trajectory(self, alpha: float, t_clear: float):
        """Reduced-ODE trajectory of the same case, for comparison."""
        from es_pinns.simulation import run_ode_case

        return run_ode_case(self.system, self.cfg, alpha, t_clear)

    def clearing_boundary(self, alpha, t_clear_grid=None, **kwargs):
        """CCT and boundary slope ``dCCT/dalpha`` per severity as a DataFrame.

        See :func:`es_pinns.stability.clearing_boundary` for the method,
        the ``status`` values and the keyword arguments.
        """
        from es_pinns.stability import clearing_boundary

        return clearing_boundary(self.model, self.cfg, alpha, t_clear_grid, **kwargs)


def load_run(path: str | Path, *, setup: str | None = None, method: str | None = None) -> Run:
    """Load a trained run directory such as ``runs/case30_restore/es_pinn/seed0``.

    The setup and method are read from ``report/config.json`` when present,
    otherwise from the directory layout ``runs/<setup>/<method>/seed<k>``.
    """
    from es_pinns.config import load_config

    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"No run directory at {path}")
    recorded = {}
    config_path = path / "report" / "config.json"
    if config_path.exists():
        recorded = json.loads(config_path.read_text())
    setup = setup or recorded.get("setup") or path.parent.parent.name
    method = method or recorded.get("method") or path.parent.name
    model, system, cfg, checkpoint = load_run_model(path, method, load_config(setup))
    return Run(path, setup, method, model, system, cfg, checkpoint)
