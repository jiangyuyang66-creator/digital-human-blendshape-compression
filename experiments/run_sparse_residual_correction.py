# -*- coding: utf-8 -*-
"""
Sparse Residual Correction — evaluate Max Error reduction with varying thresholds.

Usage:
    python experiments/run_sparse_residual_correction.py \
        --train_dir data/train --test_dir data/test \
        --k 20 --thresholds 0.30 0.20 0.10

Outputs:
    experiments/sparse_residual_correction/
        summary.csv                  — per-threshold metrics
        sparse_corrections.csv       — detailed correction entries
        max_error_reduction.png      — Max Error vs threshold plot
        correction_density.png       — correction count vs threshold plot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_io import load_folder
from src.pca_codec import fit_pca_model, reconstruct_blendshape, clip_blendshape
from src.residual_compensation import correct_and_evaluate, sparse_entries_to_dataframe
from src.metrics import summarize_errors


# ── Plots ────────────────────────────────────────────────────────────────────

def plot_results(result_df: pd.DataFrame, out_dir: Path):
    """Plot Max Error and correction density vs threshold."""
    base = result_df[result_df["method"] == "base_clipped"]

    # Max Error
    fig, ax = plt.subplots(figsize=(8, 5))
    if not base.empty:
        ax.axhline(base["Max_Error"].iloc[0], linestyle="--", color="red",
                    label=f"Base PCA (MaxErr={base['Max_Error'].iloc[0]:.4f})")
    corrected = result_df[result_df["method"] != "base_clipped"]
    ax.plot(corrected["threshold"], corrected["Max_Error"], marker="o", linewidth=2)
    ax.set_xlabel("Residual threshold T")
    ax.set_ylabel("Max Error (clipped)")
    ax.set_title("Max Error Reduction via Sparse Residual Correction")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(out_dir / "max_error_reduction.png", dpi=200)
    plt.close(fig)

    # Correction count
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        [str(t) for t in corrected["threshold"]],
        corrected["n_corrected"],
        color="steelblue",
    )
    ax.set_xlabel("Residual threshold T")
    ax.set_ylabel("Number of corrected positions")
    ax.set_title("Sparse Correction Count vs Threshold")
    fig.tight_layout()
    fig.savefig(out_dir / "correction_count.png", dpi=200)
    plt.close(fig)

    # Correction ratio (log scale for readability)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(corrected["threshold"], corrected["correction_ratio_pct"], marker="s", linewidth=2)
    ax.set_xlabel("Residual threshold T")
    ax.set_ylabel("Correction ratio (%)")
    ax.set_title("Correction Ratio vs Threshold")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(out_dir / "correction_ratio.png", dpi=200)
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate sparse residual correction for PCA blendshape compression."
    )
    parser.add_argument(
        "--train_dir", type=str, required=True,
        help="Directory containing training blendshape CSV files.",
    )
    parser.add_argument(
        "--test_dir", type=str, required=True,
        help="Directory containing test blendshape CSV files.",
    )
    parser.add_argument(
        "--k", type=int, default=20,
        help="PCA latent dimension (default: 20).",
    )
    parser.add_argument(
        "--thresholds", type=float, nargs="*", default=[0.30, 0.20, 0.10, 0.05],
        help="Residual thresholds to evaluate (default: 0.30 0.20 0.10 0.05).",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory (default: experiments/sparse_residual_correction/).",
    )
    args = parser.parse_args()

    train_dir = Path(args.train_dir).expanduser().resolve()
    test_dir = Path(args.test_dir).expanduser().resolve()

    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    else:
        out_dir = Path(__file__).resolve().parent / "sparse_residual_correction"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────
    print("Loading data...")
    X_train_df, train_meta, coeff_cols, _ = load_folder(train_dir)
    X_test_df, test_meta, _, _ = load_folder(test_dir, base_cols=coeff_cols)

    X_train = X_train_df.to_numpy(dtype=np.float64)
    X_test = X_test_df.to_numpy(dtype=np.float64)
    D = X_train.shape[1]
    total_positions = X_test.shape[0] * D

    print(f"Train: {X_train.shape[0]} frames")
    print(f"Test:  {X_test.shape[0]} frames, D={D}, total positions={total_positions}")
    print(f"PCA k: {args.k}")
    print(f"Thresholds: {args.thresholds}")

    # ── Fit PCA ──────────────────────────────────────────────────────────
    print("\nFitting PCA model...")
    model = fit_pca_model(X_train, n_components=args.k)
    mean = model["mean"]
    components = model["components"]  # (k, D)

    # ── Baseline PCA ─────────────────────────────────────────────────────
    Xr_test_raw, _ = reconstruct_blendshape(X_test, mean, components)
    Xr_test_clipped = clip_blendshape(Xr_test_raw)
    base_metrics = summarize_errors(X_test, Xr_test_clipped)

    print(f"\nBaseline PCA k={args.k}:")
    print(f"  MAE      = {base_metrics['MAE']:.6f}")
    print(f"  Max Error = {base_metrics['Max_Error']:.6f}")

    result_rows = []
    all_corrections = []

    # Baseline row
    result_rows.append({
        "method": "base_clipped",
        "k": args.k,
        "threshold": None,
        "n_corrected": 0,
        "correction_ratio_pct": 0.0,
        "MAE": base_metrics["MAE"],
        "MSE": base_metrics["MSE"],
        "Max_Error": base_metrics["Max_Error"],
    })

    # ── Evaluate thresholds ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Evaluating sparse residual correction...")

    for T in sorted(args.thresholds, reverse=True):
        result = correct_and_evaluate(X_test, Xr_test_clipped, threshold=T)
        X_corr = result["X_corrected"]
        sparse = result["sparse_residual"]
        ratio = result["correction_ratio"]

        m = summarize_errors(X_test, X_corr)

        result_rows.append({
            "method": f"residual_T{T}",
            "k": args.k,
            "threshold": T,
            "n_corrected": sparse["n_corrected"],
            "correction_ratio_pct": ratio * 100,
            "MAE": m["MAE"],
            "MSE": m["MSE"],
            "Max_Error": m["Max_Error"],
        })

        # Build detailed correction table
        corrections_df = sparse_entries_to_dataframe(sparse, coeff_names=coeff_cols, csv_meta=test_meta)
        corrections_df["k"] = args.k
        corrections_df["threshold"] = T
        all_corrections.append(corrections_df)

        print(f"  T={T:.2f}:  MaxErr {base_metrics['Max_Error']:.6f} → {m['Max_Error']:.6f},  "
              f"corrected={sparse['n_corrected']}/{total_positions} ({ratio*100:.3f}%)")

    result_df = pd.DataFrame(result_rows)

    # ── Save ─────────────────────────────────────────────────────────────
    result_df.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")

    if all_corrections:
        pd.concat(all_corrections, ignore_index=True).to_csv(
            out_dir / "sparse_corrections.csv", index=False, encoding="utf-8-sig"
        )

    # Save model
    np.savez(out_dir / "pca_model.npz", mean=mean, components=components)
    pd.DataFrame({"coeff_columns": coeff_cols}).to_csv(
        out_dir / "coeff_columns.csv", index=False, encoding="utf-8-sig"
    )

    # ── Plots ────────────────────────────────────────────────────────────
    plot_results(result_df, out_dir)

    # ── Done ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Summary:")
    print(result_df.to_string(index=False))
    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()
