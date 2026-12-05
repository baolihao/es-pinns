# Event-Structured PINNs

Event-structured physics-informed neural networks for differentiable critical
clearing boundaries in power-system transient stability.

This repository is the reference implementation of

> **Event-Structured Physics-Informed Neural Networks for Differentiable
> Critical Clearing Boundaries.** Baoli Hao, Chenxi Hu, Ming Zhong, Ren Wang.
> AAAI 2027. [arXiv:2607.27681](https://arxiv.org/abs/2607.27681)

ES-PINN represents the pre-fault, fault-on and post-clearing swing dynamics
with an architecture that enforces the event structure exactly: the pre-fault
state is the equilibrium, the fault-on phase starts from a hard initial
condition with a Taylor-gated correction, and the post-clearing phase is
chained onto the clearing state. One model covers the two-dimensional scenario
space of fault severity α and clearing time t_c, and a smooth stability margin
makes the critical clearing time (CCT) boundary differentiable.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/baolihao/es-pinns.git
cd es-pinns
pip install -e ".[notebooks]"
```

PyTorch is installed from PyPI; install a CUDA build first if you want GPU
training (see https://pytorch.org).

## Repository layout

```
es_pinns/            the library
  system.py          case loading, Y-bus, Kron reduction, equilibrium
  faults.py          FaultConfig and fault / clearing operators
  data/              reduced-ODE training data and the full-network DAE solver
  models/            ESPINN, ESPINNMoE and the baselines
  training.py        training loops with off-grid validation
  stability.py       smooth margins, CCT root refinement, sensitivities
  metrics.py         trajectory, CCT and stability-map metrics
  report.py          per-run evaluation report
  runs.py            run directories and checkpoint loading
configs/             one YAML file per experimental setup
systems/             IEEE 9-, 14- and 30-bus cases
notebooks/           training, evaluation, tables and figures
tests/
```

Trained models are written to `runs/<setup>/<method>/seed<k>/`, tables and
figures to `results/`. Both directories are created by the notebooks and are
not tracked.

## Reproducing the paper

Run the notebooks from `notebooks/` in this order. Training notebooks take
`SETUP`, `METHOD`, `VARIANT`, `MODEL` and `SEED` from the first cell or from the
environment variables `ES_PINNS_SETUP`, `ES_PINNS_METHOD`, `ES_PINNS_VARIANT`,
`ES_PINNS_MODEL` and `ES_PINNS_SEED`, which is convenient for batch jobs.

| Notebook | Produces |
| --- | --- |
| `01_train_es_pinn` | ES-PINN for `case9`, `case14`, `case30` (Fig. 3, seed 0) and `case30_restore` (Table 1, seeds 0-4) |
| `02_train_baseline` | Vanilla PINN, Enhanced XPINN, PI-DeepONet on `case30_restore` (seeds 0-4) |
| `03_train_ablation` | soft-chain, state-only hard-chain and w/o-residual ablations (seeds 0-4) |
| `04_train_low_data` | separate and MoE ES-PINNs on nested data subsets (seeds 0-4) |
| `05_table_benchmark` | Table 1 and the supplement matched-grid, extrapolation and sensitivity tables |
| `06_table_ablation` | ablation rows of Table 1 |
| `07_table_low_data` | supplement low-data multi-fault table |
| `08_highres_cct` | supplement high-resolution CCT MAE and P95 |
| `09_beta_sensitivity` | supplement smooth-margin sharpness study and figure |
| `10_fig3_sensitivity` | sensitivity insets of Fig. 3 |
| `11_runtime` | runtime table |
| `12_dae_timestep` | supplement DAE time-step convergence table |
| `13_make_figures` | Fig. 3, Fig. 4, the CCT-head figure and supplement figures |

`08` reuses the dense ODE reference cached by `05`, and `13` reads the inset
data written by `10`. Every evaluation notebook resumes from its caches, so an
interrupted run can simply be restarted.

Smooth-margin settings (β = 50, ε = 1e-6, 1 ms trajectory sampling, 0.01 ms
root tolerance) and all training budgets are recorded in `configs/`.

## Using the library

```python
from es_pinns import PowerSystem, compute_smooth_margin_sensitivity
from es_pinns.config import fault_config, load_config, system_path
from es_pinns.runs import load_run_model, run_dir

config = load_config("case30_restore")
model, system, cfg, _ = load_run_model(
    run_dir("runs", "case30_restore", "es_pinn", 0), "es_pinn", config
)
alpha, cct, margin, dM_dalpha, dM_dtc, tc = compute_smooth_margin_sensitivity(model, cfg)
```

## Tests

```bash
pip install -e ".[test]"
pytest tests
```

## Citation

```bibtex
@inproceedings{hao2027espinn,
  title     = {Event-Structured Physics-Informed Neural Networks for
               Differentiable Critical Clearing Boundaries},
  author    = {Hao, Baoli and Hu, Chenxi and Zhong, Ming and Wang, Ren},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2607.27681},
  archivePrefix = {arXiv},
}
```

## License

MIT. See [`LICENSE`](LICENSE).
