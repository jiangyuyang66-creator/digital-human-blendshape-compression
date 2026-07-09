# -*- coding: utf-8 -*-
"""
PCA Holdout Evaluation — compare multiple k values on a train/test split.

Usage:
    python experiments/run_holdout_evaluation.py --train_dir data/train --test_dir data/test --ks 5 10 15 20 30

Outputs:
    experiments/holdout_evaluation/
        summary.csv          — per-k metrics (MSE, MAE, Max_Error, compression ratio)
        per_csv_detail.csv   — per-CSV breakdown
        *_mae.png, *_max_error.png  — plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

# Allow running from project root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_io import load_folder
from src.pca_codec import fit_pca_model, reconstruct_blendshape, clip_blendshape
from src.metrics import summarize_errors, summarize_errors_with_clipping


# ── Plots ────────────────────────────────────────────────────────────────────

def plot_metrics(summary: pd.DataFrame, out_dir: Path):
    """Generate MAE and Max Error vs k curves."""
    # MAE
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(summary["k"], summary["MAE_raw"], marker="o", label="Raw PCA")
    ax.plot(summary["k"], summary["MAE_clipped"], marker="s", label="PCA + clip [0,1]")
    ax.set_xlabel("PCA dimension k")
    ax.set_ylabel("MAE")
    ax.set_title("PCA Holdout Evaluation — MAE vs k")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "holdout_mae_vs_k.png", dpi=200)
    plt.close(fig)

    # Max Error
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(summary["k"], summary["Max_Error_raw"], marker="o", label="Raw PCA")
    ax.plot(summary["k"], summary["Max_Error_clipped"], marker="s", label="PCA + clip [0,1]")
    ax.set_xlabel("PCA dimension k")
    ax.set_ylabel("Max Error")
    ax.set_title("PCA Holdout Evaluation — Max Error vs k")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "holdout_max_error_vs_k.png", dpi=200)
    plt.close(fig)


def plot_cumulative_variance(cum: np.ndarray, out_dir: Path):
    """Plot cumulative explained variance."""
    x = np.arange(1, len(cum) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, cum, marker="o", markersize=3)
    for y in (0.90, 0.95, 0.99):
        ax.axhline(y, linestyle="--", linewidth=1, color="gray")
    ax.set_xlabel("Number of principal components k")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("Cumulative Explained Variance of Blendshape PCA")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "cumulative_variance.png", dpi=200)
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train PCA on a training set and evaluate on a holdout test set."
    )
    parser.add_argument(
        "--train_dir", type=str, required=True,
        help="Directory containing training blendshape CSV files.",
    )
    parser.add_argument(
        "--test_dir", type=str, required=True,
        help="Directory containing holdout test blendshape CSV files.",
    )
    parser.add_argument(
        "--ks", type=int, nargs="*", default=[5, 10, 15, 20, 25, 30],
        help="PCA dimensions to evaluate (default: 5 10 15 20 25 30).",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory (default: experiments/holdout_evaluation/).",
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
        out_dir = Path(__file__).resolve().parent / "holdout_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────
    print("=" * 60)
    print("Loading training data...")
    X_train_df, train_meta, coeff_cols, train_csvs = load_folder(train_dir)

    print("\nLoading test data...")
    X_test_df, test_meta, _, test_csvs = load_folder(test_dir, base_cols=coeff_cols)

    X_train = X_train_df.to_numpy(dtype=np.float64)
    X_test = X_test_df.to_numpy(dtype=np.float64)
    D = X_train.shape[1]

    ks = [k for k in args.ks if 1 <= k <= D]
    if not ks:
        raise ValueError(f"No valid k values. Data dimension is D={D}.")

    print(f"\nTrain: {X_train.shape[0]} frames, {len(train_meta)} CSVs")
    print(f"Test:  {X_test.shape[0]} frames, {len(test_meta)} CSVs")
    print(f"Blendshape dimension: {D}")
    print(f"Evaluating k: {ks}")
    print(f"Output: {out_dir}")

    # ── Fit PCA ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Fitting PCA model on training data...")
    model = fit_pca_model(X_train)
    mean = model["mean"]
    components = model["components"]
    cum = model["cumulative_variance"]

    # Save model
    np.savez(out_dir / "pca_model.npz", **{k: v for k, v in model.items() if isinstance(v, np.ndarray)})
    pd.DataFrame({"coeff_columns": coeff_cols}).to_csv(
        out_dir / "coeff_columns.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(train_meta).to_csv(out_dir / "train_meta.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(test_meta).to_csv(out_dir / "test_meta.csv", index=False, encoding="utf-8-sig")

    # ── Evaluate ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Evaluating...")

    summary_rows = []
    per_csv_rows = []

    for k in ks:
        # Use top-k components
        Vk = components[:k, :]

        Xr_test_raw, _ = reconstruct_blendshape(X_test, mean, Vk)
        errs = summarize_errors_with_clipping(X_test, Xr_test_raw, label=f"test_k{k}")
        comp_ratio = D / k

        summary_rows.append({
            "k": k,
            "original_dim": D,
            "compression_ratio": comp_ratio,
            "cumulative_variance": float(cum[k - 1]) if k - 1 < len(cum) else None,
            "MAE_raw": errs["raw"]["MAE"],
            "MSE_raw": errs["raw"]["MSE"],
            "Max_Error_raw": errs["raw"]["Max_Error"],
            "MAE_clipped": errs["clipped"]["MAE"],
            "MSE_clipped": errs["clipped"]["MSE"],
            "Max_Error_clipped": errs["clipped"]["Max_Error"],
        })

        # Per-CSV breakdown
        for item in test_meta:
            s, e = item["start"], item["end"]
            X_sub = X_test[s:e, :]
            Xr_sub = clip_blendshape(Xr_test_raw[s:e, :])
            m = summarize_errors(X_sub, Xr_sub)
            per_csv_rows.append({
                "csv_name": item["csv_name"],
                "k": k,
                "frames": item["frames"],
                "compression_ratio": comp_ratio,
                "MSE": m["MSE"],
                "MAE": m["MAE"],
                "Max_Error": m["Max_Error"],
            })

        print(f"  k={k:>3d}  MAE={errs['clipped']['MAE']:.6f}  "
              f"MaxErr={errs['clipped']['Max_Error']:.6f}  compression={comp_ratio:.2f}x")

    summary = pd.DataFrame(summary_rows)
    per_csv = pd.DataFrame(per_csv_rows)

    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    per_csv.to_csv(out_dir / "per_csv_detail.csv", index=False, encoding="utf-8-sig")

    # ── Plots ────────────────────────────────────────────────────────────
    plot_cumulative_variance(cum, out_dir)
    plot_metrics(summary, out_dir)

    # ── Done ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Summary:")
    print(summary.to_string(index=False))
    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()
