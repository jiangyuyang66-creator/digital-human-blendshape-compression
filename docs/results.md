# Results

## Experimental Setup

- **PCA latent dimension**: *k* = 20
- **Dataset**: C_train (PCA fitting), C_holdout (evaluation)
- **Evaluation**: All metrics reported on C_holdout with values clipped to [0, 1]

---

## 1. PCA Baseline (k = 20)

| Metric | Value |
|---|---|
| Dimension compression ratio | 52 / 20 = **2.60×** |
| MAE (clipped) | **0.0143** |
| Max Error (clipped) | **0.5364** |

**Observation**: PCA alone achieves low average error (MAE ~0.014), but the **worst-case per-channel error reaches 0.536** — over half the valid [0,1] range. This is problematic for applications sensitive to visible artifacts on specific blendshape channels (e.g., jaw-open, eye-blink).

---

## 2. Sparse Residual Compensation

| Threshold *T* | Max Error (clipped) | Positions Corrected | Correction Ratio |
|---|---|---|---|
| No correction (PCA only) | 0.5364 | 0 | 0% |
| *T* = 0.20 | **0.1998** | **126** | **0.194%** |

**Key finding**: With *T* = 0.20, the **maximum error drops from 0.536 → 0.200** (a **62.7% reduction**) while requiring corrections for only **0.194%** of all frame–channel positions.

### Interpretation

- For a test set of, say, several thousand frames, only **126** individual `(frame, channel)` pairs out of *N* × 52 total positions exceed the *T* = 0.20 threshold.
- The per-frame overhead from residual transmission is negligible for the vast majority of frames (most frames require zero corrections).
- The sparse correction map can be efficiently encoded using coordinate list (COO) format: `[(frame_idx, channel_idx, value), ...]`.

---

## 3. Effect of Varying Threshold T

> **Note:** A full threshold sweep is planned. The table below shows the confirmed result for *T* = 0.20; remaining entries are placeholders to be filled by running `experiments/run_sparse_residual_correction.py`.

| *T* | Max Error (clipped) | Correction Ratio |
|---|---|---|
| 0.30 | (pending) | (pending) |
| **0.20** | **0.1998** | **0.194%** |
| 0.10 | (pending) | (pending) |
| 0.05 | (pending) | (pending) |

---

## 4. Summary

- **PCA k=20** provides 2.60× dimension compression with MAE ~0.014, but with a worst-case error of 0.536.
- **Sparse residual compensation at T=0.20** caps the max error at ~0.20 while adding negligible overhead (0.194% correction density).
- The two-stage scheme achieves the best of both worlds: **low bitrate (PCA)** and **bounded worst-case error (sparse residuals)**.

---

## Future Experiments

- Vary *k* to characterize the rate–distortion trade-off.
- Compare against uniform quantization baselines.
- Evaluate temporal smoothness of reconstructed sequences.
- Profile encoding/decoding latency for real-time feasibility.
