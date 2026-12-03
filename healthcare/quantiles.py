"""Prepare empirical model bounds; calibration belongs to the MCCP stages."""

import numpy as np


DEFAULT_ALPHA = .05


def model_quantile_levels(alpha):
    """Return the HYGEIA base quantiles for a given alpha."""
    try:
        alpha = float(alpha)
    except (TypeError, ValueError) as error:
        raise ValueError("alpha must be finite and in (0, 0.5)") from error
    if not np.isfinite(alpha) or not 0 < alpha < .5:
        raise ValueError("alpha must be finite and in (0, 0.5)")
    return alpha, 1 - alpha


def prediction_quantiles(draws, alpha=DEFAULT_ALPHA, *, base_quantiles=None):
    """Convert an observation-by-draw matrix to ordered initial model bounds.

    These are quantiles of model draws, not the calibration-score quantile.
    The latter is calculated only by ``mccp_lib.conformal_prediction.cqr``.
    """
    draws = np.asarray(draws, dtype=float)
    if (draws.ndim != 2 or min(draws.shape) == 0 or draws.shape[1] < 2
            or not np.isfinite(draws).all()):
        raise ValueError("Draws must be finite nonempty matrices with at least two draws")
    levels = model_quantile_levels(alpha)
    quantiles = np.asarray(levels if base_quantiles is None else base_quantiles, dtype=float)
    if (quantiles.shape != (2,) or not np.isfinite(quantiles).all()
            or not 0 <= quantiles[0] < quantiles[1] <= 1):
        raise ValueError("base_quantiles must contain two increasing probabilities in [0, 1]")
    return np.quantile(draws, quantiles, axis=1).T


def bootstrap_inputs(calibration_draws, validation_draws, alpha=DEFAULT_ALPHA, *, base_quantiles=None):
    """Return initial calibration/test bounds and the ensemble point prediction."""
    calibration = prediction_quantiles(calibration_draws, alpha, base_quantiles=base_quantiles)
    validation = prediction_quantiles(validation_draws, alpha, base_quantiles=base_quantiles)
    # Preserve the caller's point-mean precision while validating bounds as float.
    original = np.asarray(validation_draws)
    mean_source = original if original.dtype.kind in "biuf" else np.asarray(validation_draws, float)
    return calibration, validation, mean_source.mean(axis=1)
