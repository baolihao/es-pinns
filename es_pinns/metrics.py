"""Trajectory, CCT, stability-map and boundary-sensitivity metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from es_pinns.simulation import TrajectoryResult


@dataclass
class TrajectoryError:
    rmse_delta: np.ndarray
    rmse_omega: np.ndarray
    max_err_delta: np.ndarray
    max_err_omega: np.ndarray


@dataclass
class CCTErrorSummary:
    mean_abs_ms: float
    max_abs_ms: float
    median_abs_ms: float
    n_valid: int
    n_both_unbounded: int = 0   # rows where both pred and ref are +inf (fully stable)
    n_one_unbounded: int = 0    # rows where exactly one of pred/ref is +inf (disagreement)


@dataclass
class MaxAngleSeparationError:
    mean_abs_rad: float
    max_abs_rad: float
    rmse_rad: float
    mean_abs_deg: float
    max_abs_deg: float
    rmse_deg: float
    n_time: int


@dataclass
class StabilityMapMetrics:
    accuracy: float
    stable_iou: float
    unstable_iou: float
    mean_iou: float
    n_valid: int
    n_agree: int
    true_stable: int
    true_unstable: int
    pred_stable_ref_unstable: int
    pred_unstable_ref_stable: int


@dataclass
class SensitivityFDCheck:
    mae_alpha: float
    max_abs_alpha: float
    corr_alpha: float
    mae_tclear: float
    max_abs_tclear: float
    corr_tclear: float
    n_alpha: int
    n_tclear: int
    n_valid_alpha: int
    n_valid_tclear: int


@dataclass
class BoundarySensitivitySummary:
    mae: float
    max_abs: float
    corr: float
    n_valid: int
    n_unconditioned: int


def _interp_like(reference_t: np.ndarray, query_t: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.zeros((len(reference_t), values.shape[1]), dtype=float)
    for k in range(values.shape[1]):
        out[:, k] = np.interp(reference_t, query_t, values[:, k])
    return out


def trajectory_error(
    reference: TrajectoryResult,
    prediction: TrajectoryResult,
) -> TrajectoryError:
    """Compute generator-wise RMSE and max error against a reference trajectory."""
    pred_delta = _interp_like(reference.t, prediction.t, prediction.delta)
    pred_omega = _interp_like(reference.t, prediction.t, prediction.omega)
    d_err = pred_delta - reference.delta
    o_err = pred_omega - reference.omega
    return TrajectoryError(
        rmse_delta=np.sqrt(np.mean(d_err ** 2, axis=0)),
        rmse_omega=np.sqrt(np.mean(o_err ** 2, axis=0)),
        max_err_delta=np.max(np.abs(d_err), axis=0),
        max_err_omega=np.max(np.abs(o_err), axis=0),
    )


def max_rotor_angle_separation(delta: np.ndarray) -> np.ndarray:
    """
    Return the maximum pairwise rotor-angle separation at each time.

    Parameters
    ----------
    delta:
        Array with shape ``(n_time, n_gen)``.
    """
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 2:
        raise ValueError("delta must have shape (n_time, n_gen).")
    if delta.shape[1] < 2:
        return np.zeros(delta.shape[0], dtype=float)
    return np.max(delta, axis=1) - np.min(delta, axis=1)


def max_rotor_angle_separation_error(
    reference: TrajectoryResult,
    prediction: TrajectoryResult,
) -> MaxAngleSeparationError:
    """
    Compare max rotor-angle separation time series between two trajectories.

    The prediction is interpolated onto the reference time grid before the
    separation is computed.
    """
    pred_delta = _interp_like(reference.t, prediction.t, prediction.delta)
    sep_ref = max_rotor_angle_separation(reference.delta)
    sep_pred = max_rotor_angle_separation(pred_delta)
    err = sep_pred - sep_ref
    abs_err = np.abs(err)
    mean_abs_rad = float(np.mean(abs_err))
    max_abs_rad = float(np.max(abs_err))
    rmse_rad = float(np.sqrt(np.mean(err ** 2)))
    scale = 180.0 / np.pi
    return MaxAngleSeparationError(
        mean_abs_rad=mean_abs_rad,
        max_abs_rad=max_abs_rad,
        rmse_rad=rmse_rad,
        mean_abs_deg=float(mean_abs_rad * scale),
        max_abs_deg=float(max_abs_rad * scale),
        rmse_deg=float(rmse_rad * scale),
        n_time=int(len(reference.t)),
    )


def cct_error_summary(cct_pred: np.ndarray, cct_ref: np.ndarray) -> CCTErrorSummary:
    """
    Summarize absolute CCT error in milliseconds.

    cct_from_margin_map may return +inf for rows that are fully stable on
    the grid.  We treat those carefully:

    * Both pred and ref +inf  -> agreement at "unbounded CCT", counted in
      ``n_both_unbounded`` but excluded from the millisecond error so the
      mean/max are not polluted by inf-inf NaNs.
    * Exactly one +inf       -> disagreement at the grid boundary, counted
      in ``n_one_unbounded`` and EXCLUDED from the millisecond error (an
      inf - finite difference is not a meaningful scalar; report it
      separately and decide what to do upstream).
    * Any NaN                 -> excluded as before.
    """
    cct_pred = np.asarray(cct_pred, dtype=float)
    cct_ref = np.asarray(cct_ref, dtype=float)

    p_inf = np.isposinf(cct_pred)
    r_inf = np.isposinf(cct_ref)
    p_nan = np.isnan(cct_pred)
    r_nan = np.isnan(cct_ref)

    both_unbounded = int(np.sum(p_inf & r_inf))
    one_unbounded = int(np.sum((p_inf ^ r_inf) & ~(p_nan | r_nan)))

    finite = np.isfinite(cct_pred) & np.isfinite(cct_ref)
    if not np.any(finite):
        return CCTErrorSummary(
            mean_abs_ms=np.nan,
            max_abs_ms=np.nan,
            median_abs_ms=np.nan,
            n_valid=0,
            n_both_unbounded=both_unbounded,
            n_one_unbounded=one_unbounded,
        )
    err_ms = np.abs(cct_pred[finite] - cct_ref[finite]) * 1000.0
    return CCTErrorSummary(
        mean_abs_ms=float(np.mean(err_ms)),
        max_abs_ms=float(np.max(err_ms)),
        median_abs_ms=float(np.median(err_ms)),
        n_valid=int(np.sum(finite)),
        n_both_unbounded=both_unbounded,
        n_one_unbounded=one_unbounded,
    )


def stable_map_from_margin(margin_map: np.ndarray) -> np.ndarray:
    """Convert a margin map to a stable/unstable boolean map."""
    return np.asarray(margin_map, dtype=float) < 0.0


def _class_iou(pred: np.ndarray, ref: np.ndarray, class_value: bool) -> float:
    pred_c = pred == class_value
    ref_c = ref == class_value
    union = np.sum(pred_c | ref_c)
    if union == 0:
        return np.nan
    return float(np.sum(pred_c & ref_c) / union)


def stability_map_metrics(
    pred_stable: np.ndarray,
    ref_stable: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> StabilityMapMetrics:
    """
    Compare two stable/unstable maps.

    ``True`` means stable and ``False`` means unstable.  The returned IoU
    values are class-wise IoU for stable and unstable regions.
    """
    pred = np.asarray(pred_stable, dtype=bool)
    ref = np.asarray(ref_stable, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError("pred_stable and ref_stable must have matching shapes.")
    if valid_mask is None:
        valid = np.ones(pred.shape, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != pred.shape:
            raise ValueError("valid_mask must have the same shape as the maps.")

    pred_v = pred[valid]
    ref_v = ref[valid]
    n_valid = int(pred_v.size)
    if n_valid == 0:
        return StabilityMapMetrics(
            accuracy=np.nan,
            stable_iou=np.nan,
            unstable_iou=np.nan,
            mean_iou=np.nan,
            n_valid=0,
            n_agree=0,
            true_stable=0,
            true_unstable=0,
            pred_stable_ref_unstable=0,
            pred_unstable_ref_stable=0,
        )

    agree = pred_v == ref_v
    stable_iou = _class_iou(pred_v, ref_v, True)
    unstable_iou = _class_iou(pred_v, ref_v, False)
    ious = np.array([stable_iou, unstable_iou], dtype=float)
    mean_iou = float(np.nanmean(ious)) if np.any(np.isfinite(ious)) else np.nan
    return StabilityMapMetrics(
        accuracy=float(np.mean(agree)),
        stable_iou=stable_iou,
        unstable_iou=unstable_iou,
        mean_iou=mean_iou,
        n_valid=n_valid,
        n_agree=int(np.sum(agree)),
        true_stable=int(np.sum(ref_v)),
        true_unstable=int(np.sum(~ref_v)),
        pred_stable_ref_unstable=int(np.sum(pred_v & ~ref_v)),
        pred_unstable_ref_stable=int(np.sum(~pred_v & ref_v)),
    )


def _finite_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 2:
        return np.nan
    x = x[mask]
    y = y[mask]
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _fd_error(pred_grad: np.ndarray, fd_grad: np.ndarray) -> tuple[float, float, float, int]:
    pred = np.asarray(pred_grad, dtype=float)
    fd = np.asarray(fd_grad, dtype=float)
    mask = np.isfinite(pred) & np.isfinite(fd)
    if not np.any(mask):
        return np.nan, np.nan, np.nan, 0
    err = pred[mask] - fd[mask]
    return (
        float(np.mean(np.abs(err))),
        float(np.max(np.abs(err))),
        _finite_corr(pred[mask], fd[mask]),
        int(np.sum(mask)),
    )


def sensitivity_finite_difference_check(
    margin_map: np.ndarray,
    dmargin_dalpha: np.ndarray,
    dmargin_dtclear: np.ndarray,
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    *,
    interior_only: bool = True,
) -> SensitivityFDCheck:
    """
    Compare autograd smooth-margin sensitivities against finite differences.

    This is a sanity check for figures based on
    ``compute_smooth_margin_sensitivity``.  It differentiates the already
    computed ``margin_map`` with central finite differences via
    ``np.gradient`` and compares those finite-difference fields to the supplied
    autograd fields.
    """
    margin = np.asarray(margin_map, dtype=float)
    da = np.asarray(dmargin_dalpha, dtype=float)
    dtc = np.asarray(dmargin_dtclear, dtype=float)
    alpha = np.asarray(alpha_grid, dtype=float)
    tc = np.asarray(tc_grid, dtype=float)

    if margin.shape != da.shape or margin.shape != dtc.shape:
        raise ValueError("margin_map and sensitivity fields must have matching shapes.")
    if margin.shape != (len(alpha), len(tc)):
        raise ValueError("margin_map shape must match (len(alpha_grid), len(tc_grid)).")
    if len(alpha) < 2 or len(tc) < 2:
        raise ValueError("alpha_grid and tc_grid must each contain at least two points.")

    edge_order = 2 if len(alpha) >= 3 and len(tc) >= 3 else 1
    fd_alpha = np.gradient(margin, alpha, axis=0, edge_order=edge_order)
    fd_tc = np.gradient(margin, tc, axis=1, edge_order=edge_order)

    if interior_only and margin.shape[0] > 2 and margin.shape[1] > 2:
        sl = (slice(1, -1), slice(1, -1))
        da_eval = da[sl]
        dtc_eval = dtc[sl]
        fd_alpha_eval = fd_alpha[sl]
        fd_tc_eval = fd_tc[sl]
    else:
        da_eval = da
        dtc_eval = dtc
        fd_alpha_eval = fd_alpha
        fd_tc_eval = fd_tc

    mae_a, max_a, corr_a, n_a = _fd_error(da_eval, fd_alpha_eval)
    mae_t, max_t, corr_t, n_t = _fd_error(dtc_eval, fd_tc_eval)
    return SensitivityFDCheck(
        mae_alpha=mae_a,
        max_abs_alpha=max_a,
        corr_alpha=corr_a,
        mae_tclear=mae_t,
        max_abs_tclear=max_t,
        corr_tclear=corr_t,
        n_alpha=int(len(alpha)),
        n_tclear=int(len(tc)),
        n_valid_alpha=n_a,
        n_valid_tclear=n_t,
    )


def _interp_field_on_boundary(
    field: np.ndarray,
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    cct_curve: np.ndarray,
) -> np.ndarray:
    """Interpolate a field sampled on (alpha, t_clear) onto a CCT curve."""
    field = np.asarray(field, dtype=float)
    alpha = np.asarray(alpha_grid, dtype=float)
    tc = np.asarray(tc_grid, dtype=float)
    cct = np.asarray(cct_curve, dtype=float)
    out = np.full_like(cct, np.nan, dtype=float)
    if field.shape != (len(alpha), len(tc)):
        raise ValueError("field must have shape (len(alpha_grid), len(tc_grid)).")
    for i, t_star in enumerate(cct):
        if not np.isfinite(t_star):
            continue
        if t_star < tc[0] or t_star > tc[-1]:
            continue
        out[i] = float(np.interp(t_star, tc, field[i, :]))
    return out


def boundary_sensitivity_comparison(
    alpha_grid: np.ndarray,
    tc_grid: np.ndarray,
    cct_curve: np.ndarray,
    dmargin_dalpha: np.ndarray,
    dmargin_dtclear: np.ndarray,
    *,
    min_abs_dtclear: float = 1e-6,
) -> tuple[dict[str, np.ndarray], BoundarySensitivitySummary]:
    """
    Compare IFT/autograd CCT sensitivity against finite-difference CCT slope.

    The IFT estimate is evaluated on the extracted zero contour:

        d CCT / d alpha = - M_alpha / M_tclear.

    The finite-difference estimate differentiates the extracted CCT curve
    directly with respect to ``alpha``.  Rows with censored/non-finite CCT
    values or poorly conditioned ``|M_tclear|`` are excluded from the summary.
    """
    alpha = np.asarray(alpha_grid, dtype=float)
    tc = np.asarray(tc_grid, dtype=float)
    cct = np.asarray(cct_curve, dtype=float)
    if cct.shape != alpha.shape:
        raise ValueError("cct_curve must match alpha_grid shape.")
    if len(alpha) < 2:
        raise ValueError("alpha_grid must contain at least two points.")

    m_alpha_on_cct = _interp_field_on_boundary(
        dmargin_dalpha, alpha, tc, cct)
    m_tc_on_cct = _interp_field_on_boundary(
        dmargin_dtclear, alpha, tc, cct)

    ift_slope = np.full_like(cct, np.nan, dtype=float)
    conditioned = (
        np.isfinite(m_alpha_on_cct)
        & np.isfinite(m_tc_on_cct)
        & (np.abs(m_tc_on_cct) >= float(min_abs_dtclear))
    )
    ift_slope[conditioned] = -m_alpha_on_cct[conditioned] / m_tc_on_cct[conditioned]

    fd_slope = np.full_like(cct, np.nan, dtype=float)
    finite_cct = np.isfinite(cct)
    if np.sum(finite_cct) >= 2:
        alpha_f = alpha[finite_cct]
        cct_f = cct[finite_cct]
        edge_order = 2 if len(alpha_f) >= 3 else 1
        fd_slope[finite_cct] = np.gradient(cct_f, alpha_f, edge_order=edge_order)

    valid = conditioned & np.isfinite(fd_slope)
    err = ift_slope[valid] - fd_slope[valid]
    corr = _finite_corr(ift_slope[valid], fd_slope[valid]) if np.any(valid) else np.nan
    summary = BoundarySensitivitySummary(
        mae=float(np.mean(np.abs(err))) if err.size else np.nan,
        max_abs=float(np.max(np.abs(err))) if err.size else np.nan,
        corr=corr,
        n_valid=int(np.sum(valid)),
        n_unconditioned=int(np.sum(np.isfinite(cct) & ~conditioned)),
    )
    arrays = {
        "alpha": alpha,
        "cct": cct,
        "m_alpha_on_cct": m_alpha_on_cct,
        "m_tclear_on_cct": m_tc_on_cct,
        "ift_slope": ift_slope,
        "fd_slope": fd_slope,
        "valid": valid,
        "conditioned": conditioned,
    }
    return arrays, summary
