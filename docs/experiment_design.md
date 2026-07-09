# Experiment Design

## Dataset

- **Source**: A sequence of blendshape coefficient frames extracted from facial performance capture data.
- **Format**: Each frame is a 52-dimensional vector of ARKit-compatible blendshape coefficients, each in [0, 1] (clipped).
- **Size**: The dataset is split into training and holdout sets (see below).

> The full dataset is not included in this repository. See `data_sample/` for a small synthetic sample.

## Data Splits

| Split | Purpose |
|---|---|
| **Training set** (C_train) | Fit PCA (compute **μ** and **V**<sub>k</sub>); determine residual threshold behavior |
| **Holdout test set** (C_holdout) | Evaluate final compression performance (all metrics reported on this set) |

The split is temporal: training frames come from an earlier segment of the sequence, and holdout frames from a later segment, simulating a realistic deployment where PCA is fit offline and applied to future unseen data.

## Evaluation Metrics

### 1. Per-Frame Error (before clipping)

For a single frame **x** and its reconstruction **x̂**:

- **MAE** (Mean Absolute Error):

  MAE(**x**, **x̂**) = (1/52) Σ<sub>j=1</sub><sup>52</sup> |**x**<sub>j</sub> − **x̂**<sub>j</sub>|

- **Max Error** (maximum per-channel absolute error):

  MaxErr(**x**, **x̂**) = max<sub>j</sub> |**x**<sub>j</sub> − **x̂**<sub>j</sub>|

### 2. Aggregate Metrics (over all test frames)

- **MAE (clipped)**: Mean of per-frame MAE over all test frames, after clipping reconstructed values to [0, 1].
- **Max Error (clipped)**: Maximum per-channel error observed across ALL test frames and ALL 52 channels, after clipping.
- **Correction Ratio**: Number of frame–channel positions corrected by sparse residuals divided by total positions (N × 52).

### 3. Compression Efficiency

- **Dimension compression ratio**: 52 / *k* (ratio of original to latent dimensionality).
- **Correction ratio**: Fraction of positions requiring residual correction.

## Protocol

1. **Fit PCA**: Compute **μ** and **V**<sub>k</sub> on C_train for a chosen *k* (e.g., *k* = 5, 10, 15, 20, 30).
2. **Evaluate Baseline PCA**: Reconstruct C_holdout frames, clip to [0, 1], compute MAE and Max Error.
3. **Apply Sparse Residual Compensation**: For each *T* (e.g., 0.05, 0.10, 0.15, 0.20, 0.30), encode sparse residuals. Measure correction ratio and post-compensation max error.
4. **Select Operating Point**: Choose (*k*, *T*) that balances compression ratio and error tolerance.

## Reproducibility

- Random seed is fixed for any stochastic components.
- All metrics are computed with NumPy/SciPy standard routines.
- Experiment scripts are provided under `experiments/` for full reproduction.
