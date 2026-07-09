# -*- coding: utf-8 -*-
"""
Sparse residual compensation for bounding worst-case PCA reconstruction error.

Core idea:
    PCA minimizes mean squared error but can produce large per-element errors
    on a few frame–channel positions. We compute the residual matrix, threshold
    it to keep only large errors, and store a sparse set of corrections.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def compute_residual(
    X_original: np.ndarray,
    X_reconstructed: np.ndarray,
) -> np.ndarray:
    """
    Compute element-wise residual between original and reconstructed data.

    Parameters
    ----------
    X_original : np.ndarray, shape (N, D)
    X_reconstructed : np.ndarray, shape (N, D)

    Returns
    -------
    residual : np.ndarray, shape (N, D)
    """
    return X_original - X_reconstructed


def build_sparse_residual(
    residual: np.ndarray,
    threshold: float,
) -> Dict:
    """
    Build a sparse residual map by thresholding.

    Only frame–channel positions where |residual| > threshold are kept.

    Parameters
    ----------
    residual : np.ndarray, shape (N, D)
    threshold : float
        Absolute error threshold.

    Returns
    -------
    sparse : dict
        'mask'          — bool ndarray (N, D), True where corrected.
        'entries'       — list of (frame_idx, channel_idx, residual_value).
        'n_corrected'   — int, number of corrected positions.
        'threshold'     — float.
    """
    mask = np.abs(residual) > threshold
    positions = np.argwhere(mask)

    entries = [
        (int(frame), int(channel), float(residual[frame, channel]))
        for frame, channel in positions
    ]

    return {
        "mask": mask,
        "entries": entries,
        "n_corrected": len(entries),
        "threshold": threshold,
    }


def apply_sparse_residual(
    X_reconstructed: np.ndarray,
    sparse_residual: Dict,
    clip: bool = True,
    clip_range: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """
    Apply sparse residual corrections to a PCA-reconstructed matrix.

    Parameters
    ----------
    X_reconstructed : np.ndarray, shape (N, D)
    sparse_residual : dict
        Output of build_sparse_residual().
    clip : bool
        Whether to clip corrected values to a valid range.
    clip_range : tuple
        (min, max) for clipping.

    Returns
    -------
    X_corrected : np.ndarray, shape (N, D)
    """
    X_corrected = X_reconstructed.copy()
    for frame, channel, value in sparse_residual["entries"]:
        X_corrected[frame, channel] += value

    if clip:
        X_corrected = np.clip(X_corrected, clip_range[0], clip_range[1])

    return X_corrected


def compute_correction_ratio(
    sparse_residual: Dict,
    total_positions: int | None = None,
) -> float:
    """
    Compute the fraction of positions that required correction.

    Parameters
    ----------
    sparse_residual : dict
        Output of build_sparse_residual().
    total_positions : int, optional
        If None, computed from mask.shape (N * D).

    Returns
    -------
    ratio : float
        In [0, 1].
    """
    if total_positions is None:
        total_positions = int(np.prod(sparse_residual["mask"].shape))
    return sparse_residual["n_corrected"] / max(total_positions, 1)


def correct_and_evaluate(
    X_original: np.ndarray,
    X_reconstructed: np.ndarray,
    threshold: float,
) -> Dict:
    """
    Full pipeline: compute residual, build sparse map, apply correction.

    Returns
    -------
    result : dict
        'X_corrected'      — corrected array.
        'sparse_residual'  — sparse residual dict.
        'correction_ratio' — fraction of positions corrected.
    """
    residual = compute_residual(X_original, X_reconstructed)
    sparse = build_sparse_residual(residual, threshold)
    X_corrected = apply_sparse_residual(X_reconstructed, sparse)
    ratio = compute_correction_ratio(sparse)
    return {
        "X_corrected": X_corrected,
        "sparse_residual": sparse,
        "correction_ratio": ratio,
    }


def sparse_entries_to_dataframe(
    sparse_residual: Dict,
    coeff_names: List[str] | None = None,
    csv_meta: List[Dict] | None = None,
) -> "pd.DataFrame":
    """
    Convert sparse residual entries to a DataFrame for inspection / export.

    Parameters
    ----------
    sparse_residual : dict
    coeff_names : list of str, optional
        Channel names for labelling.
    csv_meta : list of dict, optional
        Per-file metadata with 'csv_name', 'start', 'end' for mapping
        global frame indices to local per-file indices.

    Returns
    -------
    pd.DataFrame
    """
    import pandas as pd

    rows = []
    for frame, channel, value in sparse_residual["entries"]:
        row = {
            "global_frame": frame,
            "channel": channel,
            "residual_value": value,
        }
        if coeff_names and channel < len(coeff_names):
            row["coefficient"] = coeff_names[channel]

        if csv_meta:
            local_frame = frame
            csv_name = ""
            for item in csv_meta:
                if item["start"] <= frame < item["end"]:
                    csv_name = item["csv_name"]
                    local_frame = frame - item["start"]
                    break
            row["csv_name"] = csv_name
            row["local_frame"] = local_frame

        rows.append(row)

    return pd.DataFrame(rows)
