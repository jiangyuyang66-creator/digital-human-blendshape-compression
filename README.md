# Digital Human Blendshape Compression with PCA and Sparse Residual Compensation

**Efficient compression of ARKit-compatible blendshape coefficients for real-time digital human driving.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Overview

Real-time facial animation for digital humans typically relies on high-dimensional blendshape coefficient vectors (e.g., 52 ARKit parameters per frame). Transmitting these coefficients over a network at high frame rates introduces non-trivial bandwidth overhead. This project explores a lightweight compression pipeline that **reduces per-frame dimensionality via PCA** and **selectively compensates large reconstruction errors with sparse residuals**, achieving low average error while tightly bounding the worst-case per-channel error.

### Key Idea

| Stage | Description |
|---|---|
| **PCA Encoder** | Project each 52-D blendshape frame into a compact *k*-dimensional latent code |
| **PCA Decoder** | Reconstruct the 52-D blendshape vector from the latent code |
| **Sparse Residual Compensation** | For frame–channel positions where PCA reconstruction error exceeds threshold *T*, transmit an additional sparse correction |

This two-stage scheme preserves the **low average error** of PCA while **capping the maximum per-channel error** at a user-defined threshold with minimal extra cost.

---

## Key Results

Experiments conducted on a holdout test set (details in [`docs/experiment_design.md`](docs/experiment_design.md)):

| Metric | PCA k=20 (Baseline) | PCA k=20 + Sparse Residual (T=0.2) |
|---|---|---|
| **Dimension compression ratio** | 52 / 20 = **2.60×** | — |
| **MAE (clipped)** | 0.0143 | ≈ 0.0143 (same) |
| **Max Error (clipped)** | 0.5364 | **0.1998** |
| **Correction ratio** | — | **0.194%** (126 positions) |

- PCA alone reduces the per-frame payload from 52 to 20 floats — a **2.60× compression**.
- With sparse residual compensation at *T* = 0.2, the **maximum error drops from 0.536 → 0.200** (62.7% reduction) while correcting only **0.194%** of all frame–channel positions.
- The sparse correction overhead is negligible: the residual map is highly sparse and can be efficiently encoded (e.g., using coordinate list / COO format).

---

## Project Structure

```
.
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore
├── src/                               # Core implementation (encoder, decoder, residual compensation)
├── experiments/                       # Experiment scripts & configs
├── notebooks/                         # Jupyter notebooks for exploratory analysis & visualization
├── docs/                              # Detailed documentation
│   ├── method.md                      # Mathematical formulation of the method
│   ├── experiment_design.md           # Dataset, splits, metrics, and protocol
│   ├── results.md                     # Full result tables and analysis
│   └── presentation_summary.md        # Slide-friendly summary
├── figures/                           # Saved plots and diagrams
├── data_sample/                       # Small sample data for quickstart / CI
└── tests/                             # Unit tests
```

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/<your-username>/digital-human-blendshape-compression.git
cd digital-human-blendshape-compression

# Install dependencies
pip install -r requirements.txt

# Run unit tests
pytest tests/ -v

# Run the notebook (requires Jupyter)
jupyter notebook notebooks/01_pca_blendshape_compression.ipynb

# Run experiments on your own data
python experiments/run_holdout_evaluation.py --train_dir data/train --test_dir data/test --ks 5 10 15 20 30
python experiments/run_sparse_residual_correction.py --train_dir data/train --test_dir data/test --k 20 --thresholds 0.30 0.20 0.10
```

> **Note:** The full blendshape sequence dataset is not included in this repository. A small synthetic sample is provided under `data_sample/` for demonstration and testing. Replace `data/train` and `data/test` with paths to your own blendshape CSV directories.

---

## Method (Brief)

See [`docs/method.md`](docs/method.md) for the full mathematical derivation.

1. **PCA Compression**: Given an *N* × 52 blendshape matrix **X**, compute the top-*k* principal components **V**<sub>k</sub> ∈ ℝ<sup>52×k</sup>. Each frame **x**<sub>i</sub> is encoded as **z**<sub>i</sub> = **V**<sub>k</sub><sup>T</sup> (**x**<sub>i</sub> − **μ**) and decoded as **x̂**<sub>i</sub> = **V**<sub>k</sub> **z**<sub>i</sub> + **μ**.

2. **Sparse Residual Compensation**: For each frame *i* and channel *j*, if |**x**<sub>i,j</sub> − **x̂**<sub>i,j</sub>| > *T*, store the residual *r*<sub>i,j</sub> = **x**<sub>i,j</sub> − **x̂**<sub>i,j</sub>. The decoder adds back these sparse corrections to the PCA reconstruction.

3. **Trade-off**: Increasing *k* lowers average error; decreasing *T* lowers max error but increases correction density. The sweet spot depends on the application tolerance.

---

## Future Work

- **End-to-end real-time pipeline**: MediaPipe face tracking → blendshape extraction → compression → network transmission → UE MetaHuman driving.
- **Quantization-aware encoding**: Combine with fixed-point quantization for further bitrate reduction.
- **Temporal prediction**: Exploit inter-frame redundancy (delta encoding, Kalman filtering) beyond per-frame static compression.
- **Learned compression**: Replace PCA with a lightweight autoencoder for potential non-linear gain.

---

## Related Resources

- [Apple ARKit Blendshape Reference](https://developer.apple.com/documentation/arkit/arfaceanchor/blendshapelocation)
- [Epic Games MetaHuman Documentation](https://dev.epicgames.com/documentation/en-us/metahuman)

---

## License

MIT License. See [LICENSE](LICENSE) for details.
