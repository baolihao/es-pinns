"""Resumed evaluation results must not mix in runs, checkpoints or references
that differ from the current selection."""

import numpy as np
import pandas as pd

from es_pinns.runs import (
    cache_is_current, file_digest, identity_digest, mark_cache, resumable_rows,
)


def _saved_rows(identity_by_seed, reference_cct):
    return pd.DataFrame([
        {"method_key": "ours", "seed": seed, "alpha": alpha, "ode_hard_cct_s": reference_cct,
         "identity": identity}
        for seed, identity in identity_by_seed.items() for alpha in (0.61, 0.63)
    ])


def test_resume_drops_unselected_seeds():
    saved = _saved_rows({0: "a", 1: "b"}, 0.85)
    kept = resumable_rows(saved, {("ours", 0): "a"}, ["method_key", "seed"])
    assert set(kept["seed"]) == {0}
    assert len(kept) == 2


def test_resume_recomputes_after_reference_change():
    # Seeds 0 and 1 were computed against an ODE reference of 0.85 s. The
    # reference is now 0.87 s and only seed 0 is selected: nothing is reused.
    old_reference = identity_digest(reference=0.85)
    new_reference = identity_digest(reference=0.87)
    saved = _saved_rows({0: identity_digest(model="ckpt0", reference=old_reference),
                         1: identity_digest(model="ckpt1", reference=old_reference)}, 0.85)
    current = {("ours", 0): identity_digest(model="ckpt0", reference=new_reference)}
    assert resumable_rows(saved, current, ["method_key", "seed"]).empty


def test_resume_recomputes_after_retraining():
    saved = _saved_rows({0: identity_digest(model="old-checkpoint")}, 0.85)
    current = {("ours", 0): identity_digest(model="new-checkpoint")}
    assert resumable_rows(saved, current, ["method_key", "seed"]).empty


def test_resume_without_identity_column_reuses_nothing():
    saved = _saved_rows({0: "a"}, 0.85).drop(columns="identity")
    assert resumable_rows(saved, {("ours", 0): "a"}, ["method_key", "seed"]).empty


def test_cache_sidecar_tracks_identity(tmp_path):
    cache = tmp_path / "eval_dense101_cases.csv"
    cache.write_text("alpha\n0.5\n")
    assert not cache_is_current(cache, "id-1")      # written without an identity
    mark_cache(cache, "id-1")
    assert cache_is_current(cache, "id-1")
    assert not cache_is_current(cache, "id-2")


def test_identity_reflects_content(tmp_path):
    checkpoint = tmp_path / "pinn_model.pt"
    checkpoint.write_bytes(b"weights-1")
    first = file_digest(checkpoint)
    checkpoint.write_bytes(b"weights-2")
    assert file_digest(checkpoint) != first
    grid = np.linspace(0.0, 1.0, 5)
    assert identity_digest(alpha=grid) == identity_digest(alpha=grid.copy())
    assert identity_digest(alpha=grid) != identity_digest(alpha=grid[:-1])
