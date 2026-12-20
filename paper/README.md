# Reproducing the paper

The notebooks in this folder train every model of the paper and recompute its
tables and figures. Run them in three stages:

1. `training/` trains the models and writes them to `runs/`.
2. `evaluation/` loads the trained models and writes tables to `results/tables/`.
3. `figures/` draws the figures into `results/figures/`.

Nothing in `evaluation/` or `figures/` trains a model. The setup, method and
seed of a training notebook are set in its first cell or through the
`ES_PINNS_SETUP`, `ES_PINNS_METHOD`, `ES_PINNS_VARIANT`, `ES_PINNS_MODEL` and
`ES_PINNS_SEED` environment variables, so each run can be submitted as a
separate batch job. All settings of a setup live in `configs/<setup>.yaml`.

To see which trained runs and evaluation outputs are already present:

```bash
python -m es_pinns.check_runs
```

## Training

| Notebook | Trains | Runs used in the paper |
| --- | --- | --- |
| [`train_es_pinn`](training/train_es_pinn.ipynb) | ES-PINN | `case30_restore` seeds 0-4; `case9`, `case14`, `case30` seed 0 |
| [`train_baseline`](training/train_baseline.ipynb) | Vanilla PINN, Enhanced XPINN, PI-DeepONet | `case30_restore` seeds 0-4 |
| [`train_ablation`](training/train_ablation.ipynb) | the three component ablations | `case30_restore` seeds 0-4 |
| [`train_low_data`](training/train_low_data.ipynb) | separate ES-PINNs and the MoE ES-PINN | `case30_low_data` seeds 0-4 |

## Paper

| Result | Notebook | Requires |
| --- | --- | --- |
| Table 1, method rows (RMSE) | [`evaluation/benchmark`](evaluation/benchmark.ipynb) | ES-PINN and baselines on `case30_restore`; the bilinear baseline needs only the training data (`methods=["bilinear"]` evaluates it alone) |
| Table 1, method rows (CCT MAE) | [`evaluation/highres_cct`](evaluation/highres_cct.ipynb) | the same runs, and the ODE cache written by `benchmark` |
| Table 1, ablation rows | [`evaluation/ablation`](evaluation/ablation.ipynb) | ES-PINN and ablations on `case30_restore` |
| Table 2, CCT-query runtime | [`evaluation/runtime`](evaluation/runtime.ipynb) | ES-PINN on `case30`; run on one allocated CPU core |
| Table 3, low-data multi-fault | [`evaluation/low_data`](evaluation/low_data.ipynb) | low-data runs |
| Fig. 2, IEEE 30-bus trajectory | [`figures/make_figures`](figures/make_figures.ipynb) | ES-PINN on `case30_restore`, seed 0 |
| Fig. 3, stability landscape and CCT curves | [`figures/make_figures`](figures/make_figures.ipynb) | ES-PINN on `case9`, `case14`, `case30`; the inset data of `boundary_sensitivity` |
| Fig. 3 insets and their correlations | [`evaluation/boundary_sensitivity`](evaluation/boundary_sensitivity.ipynb) | ES-PINN on `case9`, `case14`, `case30` |
| Relative sensitivity error on the restore benchmark (text) | [`evaluation/boundary_sensitivity`](evaluation/boundary_sensitivity.ipynb) | ES-PINN on `case30_restore`, seeds 0-4 |
| Fig. 4, distilled CCT head | [`figures/make_figures`](figures/make_figures.ipynb) | ES-PINN on `case9`, `case14`, `case30` |

## Extended version

| Result | Source |
| --- | --- |
| Architecture and training-setting tables | [`configs/case30_restore.yaml`](../configs/case30_restore.yaml) |
| Matched-grid and mild-extrapolation tables | [`evaluation/benchmark`](evaluation/benchmark.ipynb) |
| Implicit versus finite-difference sensitivity table | [`evaluation/benchmark`](evaluation/benchmark.ipynb) |
| Sampling-resolution check of the ODE reference CCT | [`evaluation/highres_cct`](evaluation/highres_cct.ipynb) |
| Smooth-maximum sharpness figure | [`evaluation/beta_sensitivity`](evaluation/beta_sensitivity.ipynb) |
| Full-network DAE time-step table | [`evaluation/dae_timestep`](evaluation/dae_timestep.ipynb) (no trained model needed) |
| Low-data multi-fault table | [`evaluation/low_data`](evaluation/low_data.ipynb) |
| Full-generator trajectory figure | [`figures/make_figures`](figures/make_figures.ipynb) |

Apart from the trained runs, two notebooks depend on another one:
`evaluation/highres_cct` reads the ODE cache of `evaluation/benchmark`, and
`figures/make_figures` reads the inset data of `evaluation/boundary_sensitivity`. Evaluation notebooks cache their expensive
reference computations under `results/tables/`, so an interrupted run resumes
where it stopped.
