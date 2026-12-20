<div align="center">

# Event-Structured PINNs

**Event-Structured Physics-Informed Neural Networks for Differentiable Critical Clearing Boundaries**

Baoli Hao · Chenxi Hu · Ming Zhong · Ren Wang

*AAAI 2027*

<a href="https://arxiv.org/abs/2607.27681"><img src="https://img.shields.io/badge/arXiv-2607.27681-b31b1b.svg" alt="arXiv"></a>
<img src="https://img.shields.io/badge/AAAI-2027-1f6feb.svg" alt="AAAI 2027">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
<a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg" alt="Python 3.10+"></a>
<a href="https://pytorch.org/get-started/locally/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch 2.0+"></a>
<a href="https://github.com/baolihao/es-pinns/actions/workflows/tests.yml"><img src="https://github.com/baolihao/es-pinns/actions/workflows/tests.yml/badge.svg" alt="tests"></a>

<!-- When available: [Paper](AAAI proceedings URL) · [Supplement](assets/supplement.pdf) -->

<br>

<img src="assets/es_pinn_boundary.gif" width="820" alt="As the clearing time crosses the critical boundary, the rotor angle stops recovering and loses synchronism">

<sub>Schematic on a single-machine swing model. Clearing before the boundary CCT(α), the rotor angle recovers; clearing after it, synchronism is lost.</sub>

</div>

Transient-stability assessment asks whether a power system can recover after a
disturbance. Its key quantity is the critical clearing time (CCT), the maximum
time available to clear a fault before synchronism is lost. Estimating it
normally requires repeated simulation over many fault severities and clearing
times.

ES-PINN is a physics-informed neural network whose structure follows the
pre-fault, fault-on and post-clearing phases of the swing dynamics, with the
state passed exactly across each event. A single model covers all fault
severities and clearing times. A smooth stability margin computed from its
trajectories makes the CCT boundary differentiable, which gives accurate
boundary extraction, local sensitivity analysis and, optionally, direct CCT
prediction through a distilled readout.

## Installation

```bash
git clone https://github.com/baolihao/es-pinns.git
cd es-pinns
pip install -e ".[notebooks]"
```

Requires Python 3.10+ and PyTorch 2.0+.

## Examples

Three short notebooks run without a trained model:

- [`critical_clearing_time`](examples/critical_clearing_time.ipynb) shows how
  a 10 ms change in clearing time decides between recovery and loss of
  synchronism, and traces the CCT boundary by simulation.
- [`event_structure`](examples/event_structure.ipynb) checks on an untrained
  ES-PINN that the event conditions hold before any training.
- [`bilinear_baseline`](examples/bilinear_baseline.ipynb) builds the
  training-free interpolation baseline of Table 1 and extracts its CCT
  boundary.

## Usage

After training seed 0 of `case30_restore` with
[`paper/training/train_es_pinn`](paper/training/train_es_pinn.ipynb):

```python
from es_pinns import load_run

run = load_run("runs/case30_restore/es_pinn/seed0")
trajectory = run.trajectory(alpha=0.67, t_clear=0.87)   # rotor angles and speeds
boundary = run.clearing_boundary(alpha=[0.25, 0.50, 0.75])
print(boundary[["alpha", "cct_s", "dcct_dalpha", "status"]])
```

`clearing_boundary` finds the first root of the learned smooth stability
margin $M(\alpha, t_c)$ for each severity and returns the critical clearing
time together with the boundary slope
$\mathrm{d}\,\mathrm{CCT}/\mathrm{d}\alpha = -\partial_\alpha M / \partial_{t_c} M$,
with both derivatives taken by autograd through the model. `status` explains
any row without a slope: no crossing in the clearing-time range
(`left_censored`, `right_censored`), a vanishing $\partial_{t_c} M$
(`ill_conditioned`), or a root that falls on a trajectory sample
(`on_time_grid`). `run.model`, `run.system` and `run.cfg` give access to the
lower-level functions in `es_pinns.stability`.

## Reproducing the paper

[`paper/`](paper/README.md) contains the notebooks that train every model and
recompute every table and figure, with a map from each result to its notebook.

## Layout

<details>
<summary>Repository structure</summary>

```
es_pinns/            the library
  system.py          case loading, Y-bus, Kron reduction, equilibrium
  faults.py          fault scenarios and clearing operators
  data/              reduced-ODE training data and the full-network DAE solver
  models/            ES-PINN, its mixture-of-experts variant and the baselines
  training.py        training loops with off-grid validation
  stability.py       smooth margins, CCT root refinement, sensitivities
  metrics.py         trajectory, CCT and stability-map metrics
  runs.py            run directories, load_run and evaluation-cache identities
  check_runs.py      which paper runs and outputs are present
  experiments/       computations behind the paper tables and figures
configs/             one YAML file per experimental setup
systems/             IEEE 9-, 14- and 30-bus cases
examples/            short notebooks that need no trained model
paper/               training, evaluation and figure notebooks of the paper
tests/
```

Trained models go to `runs/`, tables and figures to `results/`.

</details>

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

This code is released under the [MIT License](LICENSE).
