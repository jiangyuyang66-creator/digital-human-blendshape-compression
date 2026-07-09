# Presentation Summary

## Title

**Digital Human Blendshape Compression with PCA and Sparse Residual Compensation**

---

## 1. Motivation

- Digital human facial animation uses 52-dimensional ARKit blendshape coefficients **per frame**.
- Real-time transmission (e.g., from mobile capture to UE rendering) requires compression.
- **Goal**: Reduce per-frame payload while keeping reconstruction errors visually imperceptible.

---

## 2. Method (Two-Stage Pipeline)

### Stage 1: PCA Compression

- Project 52-D blendshape → *k*-D latent code (e.g., *k* = 20).
- **Compression ratio**: 52 / *k* = 2.60× for *k* = 20.
- **Limitation**: PCA minimizes average error, but worst-case per-channel error can be large.

### Stage 2: Sparse Residual Compensation

- Transmit per-element residual only when PCA reconstruction error > threshold *T*.
- **Idea**: Sparse corrections target the few "hard" positions, leaving well-reconstructed positions untouched.

---

## 3. Key Results

| | PCA k=20 | PCA + Sparse (T=0.20) |
|---|---|---|
| **MAE** | 0.014 | 0.014 |
| **Max Error** | 0.536 | **0.200** ↓ 62.7% |
| **Correction overhead** | 0% | **0.194%** |

---

## 4. Takeaway

> A small number of sparse corrections (0.194% of positions) cuts the worst-case error by over 60%, making PCA-based blendshape compression practical for quality-sensitive applications.

---

## 5. Current Status & Next Steps

- **Done**: Offline validation on recorded blendshape sequences.
- **Next**: End-to-end real-time pipeline:
  ```
  MediaPipe Face Tracker → Blendshape Extraction → PCA Encoder
      → Network (compressed) → PCA Decoder + Residual Compensation
      → UE MetaHuman Driving
  ```
- **Future**: Quantization, temporal prediction, learned autoencoder baselines.
