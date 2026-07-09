# -*- coding: utf-8 -*-
"""
PCA encoder / decoder for blendshape compression.

Implements SVD-based PCA fitting, encoding (projection to low-dimensional
latent space), decoding (reconstruction from latent code), and clipping.
No external ML framework required — uses only NumPy.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def fit_pca_model(
    X_train: np.ndarray,
    n_components: int | None = None,
) -> Dict[str, np.ndarray]:
    """
    Fit a PCA model on training data via SVD.

    Parameters
    ----------
    X_train : np.ndarray, shape (N, D)
        Training data matrix.
    n_components : int, optional
        Number of principal components to retain. If None, retains all.

    Returns
    -------
    model : dict
        'mean'            — shape (1, D), per-channel mean.
        'components'      — shape (K, D), top-K principal directions (Vt[:K]).
        'explained_variance_ratio' — shape (K,), fraction of variance per component.
        'cumulative_variance'      — shape (K,), cumulative sum of the above.
        'n_components'    — int, K actually used.
        'original_dim'    — int, original feature dimension D.
    """
    N, D = X_train.shape
    mean = X_train.mean(axis=0, keepdims=True)  # (1, D)
    X_centered = X_train - mean

    # SVD: X_centered = U @ diag(S) @ Vt  (Vt rows = right singular vectors)
    _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

    # Explained variance from singular values
    if N > 1:
        ev = (S ** 2) / (N - 1)
    else:
        ev = S ** 2
    total_var = ev.sum()
    evr = ev / total_var if total_var > 0 else np.zeros_like(ev)
    cum = np.cumsum(evr)

    if n_components is not None:
        K = min(n_components, len(evr))
    else:
        K = len(evr)

    return {
        "mean": mean,
        "components": Vt[:K, :],          # (K, D)
        "explained_variance_ratio": evr[:K],
        "cumulative_variance": cum[:K],
        "n_components": K,
        "original_dim": D,
    }


def encode_blendshape(
    X: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """
    Encode blendshape frames into low-dimensional latent codes.

    Parameters
    ----------
    X : np.ndarray, shape (N, D)
        Input blendshape frames.
    mean : np.ndarray, shape (1, D)
        Per-channel mean from training.
    components : np.ndarray, shape (K, D)
        Top-K principal component directions.

    Returns
    -------
    Z : np.ndarray, shape (N, K)
        Low-dimensional latent codes.
    """
    X_centered = X - mean
    Z = X_centered @ components.T   # (N, D) @ (D, K) → (N, K)
    return Z


def decode_blendshape(
    Z: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """
    Decode latent codes back to blendshape space.

    Parameters
    ----------
    Z : np.ndarray, shape (N, K)
        Low-dimensional latent codes.
    mean : np.ndarray, shape (1, D)
        Per-channel mean from training.
    components : np.ndarray, shape (K, D)
        Top-K principal component directions.

    Returns
    -------
    X_rec : np.ndarray, shape (N, D)
        Reconstructed blendshape frames.
    """
    X_rec = Z @ components + mean    # (N, K) @ (K, D) → (N, D)
    return X_rec


def reconstruct_blendshape(
    X: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience: encode then decode in one call.

    Returns
    -------
    X_rec : np.ndarray, shape (N, D)
        Reconstructed blendshape frames.
    Z : np.ndarray, shape (N, K)
        Latent codes (useful for inspection / export).
    """
    Z = encode_blendshape(X, mean, components)
    X_rec = decode_blendshape(Z, mean, components)
    return X_rec, Z


def clip_blendshape(
    X: np.ndarray,
    min_value: float = 0.0,
    max_value: float = 1.0,
) -> np.ndarray:
    """
    Clip blendshape coefficients to a valid range (default [0, 1]).

    This is typically applied to PCA-reconstructed values before evaluation,
    since blendshape coefficients are defined on [0, 1].
    """
    return np.clip(X, min_value, max_value)
