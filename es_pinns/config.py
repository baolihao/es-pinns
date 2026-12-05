"""Experiment configuration files.

Each setup in ``configs/`` is a YAML file with four sections: ``system``
(the case JSON in ``systems/``), ``fault`` (the scenario family),
``model`` and ``training`` (architecture and optimisation budget), and
``evaluation`` (report grids, probes and boundary settings).  Grids are
written as ``[start, stop, num]`` and expanded with ``numpy.linspace``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from es_pinns.faults import FaultConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
SYSTEM_DIR = REPO_ROOT / "systems"


def load_config(name: str | Path) -> dict:
    """Load ``configs/<name>.yaml`` (or an explicit YAML path)."""
    path = Path(name)
    if path.suffix not in {".yaml", ".yml"}:
        path = CONFIG_DIR / f"{name}.yaml"
    with open(path) as handle:
        config = yaml.safe_load(handle)
    config.setdefault("name", path.stem)
    return config


def linspace(spec) -> np.ndarray:
    """Expand a ``[start, stop, num]`` grid specification."""
    start, stop, num = spec
    return np.linspace(float(start), float(stop), int(num))


def system_path(config: dict) -> Path:
    return SYSTEM_DIR / f"{config['system']}.json"


def fault_config(config: dict) -> FaultConfig:
    """Build the :class:`FaultConfig` described by ``config['fault']``."""
    fault = dict(config["fault"])
    alpha_low, alpha_high, n_alpha = fault.pop("alpha")
    sweep = fault.pop("t_clear_sweep", None)
    removed = fault.pop("removed_line", None)
    return FaultConfig(
        alpha_low=float(alpha_low),
        alpha_high=float(alpha_high),
        n_alpha=int(n_alpha),
        removed_line=None if removed is None else tuple(removed),
        t_clear_sweep=None if sweep is None else linspace(sweep),
        **fault,
    )
