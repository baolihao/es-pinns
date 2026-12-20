"""ES-PINN, its multi-fault mixture-of-experts variant, and the neural
surrogate baselines used for comparison, and the training-free bilinear
interpolation baseline.
"""

from __future__ import annotations

from es_pinns.models.baselines import PIDeepONet, VanillaPINN, XPINN
from es_pinns.models.espinn import ESPINN
from es_pinns.models.espinn_moe import ESPINNMoE
from es_pinns.models.interpolation import BilinearTrajectoryInterpolator

# method name -> (checkpoint file stem, report label)
METHODS = {
    "es_pinn": ("pinn_model", "pinn"),
    "vanilla_pinn": ("vanilla_model", "vanilla"),
    "xpinn": ("xpinn_model", "xpinn"),
    "pi_deeponet": ("deeponet_model", "deeponet"),
}


def build_model(method, X_train, Y_train, params, system, config, *, options=None):
    """Construct an untrained model from a setup configuration.

    ``method`` is ``"es_pinn"`` or a baseline name from ``config['baselines']``.
    ``options`` are extra ES-PINN keyword arguments, used by the ablations.
    """
    model_cfg, train_cfg = config["model"], config["training"]
    n_in, n_out = X_train.shape[1], 2 * system.n_gen
    common = dict(
        X_train=X_train,
        Y_train=Y_train,
        params=params,
        delta0_const=system.delta0,
        omega0_const=system.omega0,
        batch_size=min(int(train_cfg["batch_size"]), int(X_train.shape[0])),
        n_colloc_d1=int(train_cfg["n_colloc"][0]),
        n_colloc_d2=int(train_cfg["n_colloc"][1]),
        n_colloc_d3=int(train_cfg["n_colloc"][2]),
        boundary_loss_weight=0.0,
    )
    curriculum = train_cfg.get("collocation_curriculum")
    if curriculum:
        common.update(
            colloc_mg_enabled=True,
            colloc_mg_start=float(curriculum["start"]),
            colloc_mg_d1_final=float(curriculum["final"][0]),
            colloc_mg_d2_final=float(curriculum["final"][1]),
            colloc_mg_d3_final=float(curriculum["final"][2]),
        )
    else:
        common["colloc_mg_enabled"] = False

    width12, depth12 = model_cfg["d12"]
    width3, depth3 = model_cfg["d3"]
    layers12 = [n_in] + [int(width12)] * int(depth12) + [n_out]
    layers3 = [n_in] + [int(width3)] * int(depth3) + [n_out]
    structured = dict(layers=layers12, layers_d2=layers12, layers_d3=layers3,
                      siren_w0=float(model_cfg["siren_w0"]))

    if method == "es_pinn":
        return ESPINN(**common, **structured, **(options or {}))
    spec = dict(config["baselines"][method])
    if method == "xpinn":
        return XPINN(**common, **structured, **spec)
    if method == "vanilla_pinn":
        width, depth = spec.pop("width"), spec.pop("depth")
        return VanillaPINN(**common, layers=[n_in] + [int(width)] * int(depth) + [n_out], **spec)
    if method == "pi_deeponet":
        width, depth = spec.pop("width"), spec.pop("depth")
        hidden = [int(width)] * int(depth)
        return PIDeepONet(**common, branch_hidden=hidden, trunk_hidden=hidden, **spec)
    raise ValueError(f"Unknown method {method!r}")


__all__ = ["BilinearTrajectoryInterpolator", "ESPINN", "ESPINNMoE", "METHODS", "PIDeepONet", "VanillaPINN", "XPINN", "build_model"]
