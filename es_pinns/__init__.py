"""Event-structured physics-informed neural networks (ES-PINN) for
differentiable critical clearing boundaries in power-system transient
stability.
"""

from es_pinns.faults import FaultConfig
from es_pinns.data.ode import ODEDataGenerator
from es_pinns.metrics import (
    boundary_sensitivity_comparison,
    cct_error_summary,
    max_rotor_angle_separation_error,
    sensitivity_finite_difference_check,
    stability_map_metrics,
    stable_map_from_margin,
    trajectory_error,
)
from es_pinns.models.espinn import ESPINN
from es_pinns.models.espinn_moe import ESPINNMoE
from es_pinns.simulation import (
    TrajectoryResult,
    run_dae_case,
    run_moe_case,
    run_ode_case,
    run_pinn_case,
)
from es_pinns.runs import Run, load_run
from es_pinns.stability import (
    MaxAngleDiffCriterion,
    clearing_boundary,
    compute_smooth_margin_map,
    compute_smooth_margin_sensitivity,
    compute_stability_map,
    right_censor_cct_from_margin,
)
from es_pinns.system import PowerSystem
from es_pinns.training import (
    ValidationCase,
    make_off_grid_validation_cases,
    train_joint_with_validation,
    train_moe_staged_with_validation,
    train_staged_with_validation,
)

__version__ = "1.0.0"
