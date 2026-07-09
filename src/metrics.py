# -*- coding: utf-8 -*-
"""
Evaluation metrics for blendshape compression quality.

All functions accept original X and reconstructed Xr of the same shape (N, D)
and return either a single float or a dictionary of summary statistics.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_mse(X: np.ndarray, Xr: np.ndarray) -> float:
    """
    Mean Squared Error over all elements.

    MSE = (1 / (N*D)) * Σ (X - Xr)²
    """
    return float(np.mean((X - Xr) ** 2))


def compute_mae(X: np.ndarray, Xr: np.ndarray) -> float:
    """
    Mean Absolute Error over all elements.

    MAE = (1 / (N*D)) * Σ |X - Xr|
    """
    return float(np.mean(np.abs(X - Xr)))


def compute_max_error(X: np.ndarray, Xr: np.ndarray) -> float:
    """
    Maximum absolute per-element error.

    MaxErr = max_{i,j} |X_{i,j} - Xr_{i,j}|
    """
    return float(np.max(np.abs(X - Xr)))


def compute_per_channel_errors(X: np.ndarray, Xr: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute per-channel (per-blendshape) error statistics.

    Returns
    -------
    dict with keys 'mae' and 'max_error', each a 1-D array of length D.
    """
    abs_diff = np.abs(X - Xr)
    return {
        "mae": np.mean(abs_diff, axis=0),        # shape (D,)
        "max_error": np.max(abs_diff, axis=0),    # shape (D,)
    }


def summarize_errors(
    X: np.ndarray,
    Xr: np.ndarray,
    label: str | None = None,
) -> Dict[str, float]:
    """
    Compute a standard set of error metrics.

    Parameters
    ----------
    X : np.ndarray, shape (N, D)
    Xr : np.ndarray, shape (N, D)
    label : str, optional
        If provided, included in the output dict.

    Returns
    -------
    dict with keys 'MSE', 'MAE', 'Max_Error' (and optionally 'label').
    """
    result = {
        "MSE": compute_mse(X, Xr),
        "MAE": compute_mae(X, Xr),
        "Max_Error": compute_max_error(X, Xr),
    }
    if label is not None:
        result["label"] = label
    return result


def summarize_errors_with_clipping(
    X: np.ndarray,
    Xr_raw: np.ndarray,
    clip_range: tuple = (0.0, 1.0),
    label: str | None = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute errors both before and after clipping to a valid range.

    Returns
    -------
    dict with keys 'raw' and 'clipped', each containing the dict from
    summarize_errors().
    """
    Xr_clipped = np.clip(Xr_raw, clip_range[0], clip_range[1])
    return {
        "raw": summarize_errors(X, Xr_raw, label=label),
        "clipped": summarize_errors(X, Xr_clipped, label=label),
    }
