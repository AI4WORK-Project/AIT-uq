"""Box-level split conformal scores with training-set coordinate scales."""

from typing import Tuple

import numpy as np

from .sc import sc_calibration_additive, sc_quantile


def fit_sigma(predictions: np.ndarray, labels: np.ndarray, alpha: float) -> np.ndarray:
    """Fit four global xyxy absolute-error quantiles on matched training boxes."""
    if len(predictions) == 0:
        raise ValueError("Sigma estimation needs matched training boxes.")
    sigma = sc_calibration_additive(predictions, labels, n=len(predictions), alpha=alpha)
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError(f"Training coordinate quantiles must be finite and positive, got {sigma}")
    return sigma


def calibrate_bin(predictions: np.ndarray, labels: np.ndarray, sigma: np.ndarray,
                  alpha: float) -> Tuple[float, np.ndarray]:
    """Use one maximum normalized error per box and one quantile per bin."""
    scores = np.max(np.abs(predictions - labels) / sigma, axis=1)
    return float(sc_quantile(scores, len(scores), alpha)), scores


def area_bins(areas: np.ndarray, n_bins: int):
    """Keep equal areas together and cover unseen test areas without gaps."""
    if not len(areas):
        raise ValueError("Calibration needs matched boxes.")
    order = np.argsort(areas)
    sorted_areas = areas[order]
    targets = np.arange(1, n_bins) * len(areas) // n_bins
    cuts = np.unique(np.searchsorted(sorted_areas, sorted_areas[targets]))
    cuts = cuts[cuts > 0]
    edges = (sorted_areas[cuts - 1] + sorted_areas[cuts]) / 2
    bounds = np.r_[0., edges, np.inf]
    for i, indices in enumerate(np.split(order, cuts)):
        yield indices, (bounds[i], bounds[i + 1])
