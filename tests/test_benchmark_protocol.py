"""The held-out protocol of the IEEE 30-bus restore tables."""

import numpy as np
import pandas as pd

from es_pinns.config import fault_config, load_config
from es_pinns.experiments.benchmark import (
    DENSE_ALPHA_GRID,
    DENSE_T_CLEAR_GRID,
    cct_error_stats,
    grid_pairs,
    heldout_severities,
    membership,
    nested_dense_grid,
    protocol_mask,
    smooth_margin_batch,
    stability_map_miou,
)


def test_restore_protocol_sizes():
    cfg = fault_config(load_config("case30_restore"))
    train_alpha, train_tc, dense_alpha, dense_tc = nested_dense_grid(cfg)
    assert np.allclose(dense_alpha, DENSE_ALPHA_GRID)
    assert np.allclose(dense_tc, DENSE_T_CLEAR_GRID)
    assert len(heldout_severities(DENSE_ALPHA_GRID, train_alpha)) == 50

    pairs = grid_pairs(DENSE_ALPHA_GRID, DENSE_T_CLEAR_GRID)
    frame = pd.DataFrame({
        "is_training_pair": membership(pairs[:, 0], train_alpha)
        & membership(pairs[:, 1], train_tc),
    })
    assert protocol_mask(frame, "main_offgrid").sum() == 7600
    assert protocol_mask(frame, "matched51").sum() == 2601
    assert protocol_mask(frame, "mild_extrap").sum() == len(pairs)


def test_cct_errors_use_rows_where_both_boundaries_are_finite():
    stats = cct_error_stats([0.70, np.inf, 0.90, np.nan], [0.71, np.inf, 0.90, 0.80])
    assert stats["n_valid"] == 2
    assert np.isclose(stats["mae_ms"], 5.0)
    assert np.isclose(stats["coverage"], 0.75)


def test_smooth_margin_and_map():
    delta = np.zeros((2, 5, 3))
    delta[1, :, 0] = 4.0
    margin = smooth_margin_batch(delta)
    assert margin[0] < 0.0 < margin[1]
    assert stability_map_miou(margin, margin) == 1.0
