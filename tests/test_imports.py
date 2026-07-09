# -*- coding: utf-8 -*-
"""Basic import sanity test for src/ modules."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_import_data_io():
    from src.data_io import (
        ARKIT_BLENDSHAPES,
        find_csv_files,
        load_csv_list,
        load_folder,
        read_csv_robust,
        find_blendshape_columns,
    )
    assert len(ARKIT_BLENDSHAPES) == 52


def test_import_pca_codec():
    from src.pca_codec import (
        fit_pca_model,
        encode_blendshape,
        decode_blendshape,
        reconstruct_blendshape,
        clip_blendshape,
    )
    assert callable(fit_pca_model)


def test_import_residual_compensation():
    from src.residual_compensation import (
        compute_residual,
        build_sparse_residual,
        apply_sparse_residual,
        compute_correction_ratio,
        correct_and_evaluate,
    )
    assert callable(correct_and_evaluate)


def test_import_metrics():
    from src.metrics import (
        compute_mse,
        compute_mae,
        compute_max_error,
        summarize_errors,
        summarize_errors_with_clipping,
    )
    assert callable(summarize_errors_with_clipping)


def test_pca_roundtrip_shapes():
    """Verify PCA encode → decode preserves shape."""
    from src.pca_codec import fit_pca_model, reconstruct_blendshape, clip_blendshape

    rng = np.random.default_rng(42)
    X = rng.uniform(0, 1, size=(100, 52)).astype(np.float64)

    model = fit_pca_model(X, n_components=20)
    Xr, Z = reconstruct_blendshape(X, model["mean"], model["components"])

    assert Z.shape == (100, 20)
    assert Xr.shape == (100, 52)
    # Clipped values must be in [0, 1]
    Xr_clip = clip_blendshape(Xr)
    assert Xr_clip.min() >= 0.0
    assert Xr_clip.max() <= 1.0


def test_residual_correction():
    """Verify sparse residual correction reduces max error."""
    from src.pca_codec import fit_pca_model, reconstruct_blendshape, clip_blendshape
    from src.residual_compensation import correct_and_evaluate
    from src.metrics import summarize_errors

    rng = np.random.default_rng(42)
    X = rng.uniform(0, 1, size=(100, 52)).astype(np.float64)

    model = fit_pca_model(X, n_components=10)
    Xr, _ = reconstruct_blendshape(X, model["mean"], model["components"])
    Xr_clip = clip_blendshape(Xr)

    before = summarize_errors(X, Xr_clip)

    result = correct_and_evaluate(X, Xr_clip, threshold=0.30)
    after = summarize_errors(X, result["X_corrected"])

    # Max error should not increase after correction
    assert after["Max_Error"] <= before["Max_Error"] + 1e-10
    # Correction ratio should be reasonable
    assert 0.0 <= result["correction_ratio"] <= 1.0


def test_metrics_values():
    """Verify metric functions return sane values."""
    from src.metrics import compute_mse, compute_mae, compute_max_error

    rng = np.random.default_rng(42)
    X = rng.uniform(0, 1, size=(50, 52)).astype(np.float64)
    Xr = X + rng.normal(0, 0.01, size=X.shape)

    mse = compute_mse(X, Xr)
    mae = compute_mae(X, Xr)
    max_err = compute_max_error(X, Xr)

    assert mse > 0
    assert mae > 0
    assert max_err > 0
    assert mae <= max_err


def test_data_io_blendshape_detection():
    """Verify blendshape column detection on a synthetic DataFrame."""
    from src.data_io import find_blendshape_columns, ARKIT_BLENDSHAPES

    rng = np.random.default_rng(42)
    # Use exactly ARKIT names
    df = pd.DataFrame({
        name: rng.uniform(0, 1, size=10) for name in ARKIT_BLENDSHAPES
    })
    df["frame"] = np.arange(10)

    cols = find_blendshape_columns(df)
    assert len(cols) == 52  # ARKIT names detected, metadata excluded
