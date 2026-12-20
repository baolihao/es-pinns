"""The Fig. 3 inset metrics equal those of the boundary-sensitivity collector."""

import numpy as np
import pandas as pd

from es_pinns.experiments.figures import fig3_inset_data
from es_pinns.experiments.sensitivity import sensitivity_metrics


def test_inset_metrics_match_sensitivity_summary(tmp_path):
    rng = np.random.default_rng(0)
    alpha = np.round(np.linspace(0.3, 0.9, 25), 10)
    ode = -1.0 / alpha + rng.normal(0, 0.05, alpha.size)
    model = ode + rng.normal(0, 0.1, alpha.size)
    valid_reference = rng.random(alpha.size) > 0.2
    valid_model = rng.random(alpha.size) > 0.2
    pd.DataFrame({
        "margin_kind": "smooth", "alpha": alpha, "valid_reference": valid_reference,
        "reference_s_per_alpha": np.where(valid_reference, ode, np.nan),
    }).to_csv(tmp_path / "case9_ieee_ode_sensitivity_reference.csv", index=False)
    pd.DataFrame({
        "case": "case9_ieee", "system": "IEEE 9-bus", "run_name": "seed0", "seed": 0, "alpha": alpha,
        "ode_s_per_alpha": np.where(valid_reference, ode, np.nan),
        "model_s_per_alpha": np.where(valid_model, model, np.nan),
        "valid_comparison": valid_model & valid_reference,
    }).to_csv(tmp_path / "inset_data.csv", index=False)

    _, inset = fig3_inset_data([{"key": "case9_ieee", "system": "IEEE 9-bus"}], tmp_path)
    reference = sensitivity_metrics(np.where(valid_model, model, np.nan),
                                    np.where(valid_reference, ode, np.nan), valid_model & valid_reference)
    row = inset.iloc[0]
    assert row["n"] == reference["n_valid"]
    assert np.isclose(row["corr"], reference["sensitivity_corr"])
    assert np.isclose(row["rel_l2"], reference["sensitivity_nrmse"])
    assert np.isclose(row["sign"], reference["sign_agreement"])
