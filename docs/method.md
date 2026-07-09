# Method: PCA + Sparse Residual Compensation

## Problem Formulation

Let **X** ∈ ℝ<sup>N×52</sup> be a matrix of *N* consecutive frames of blendshape coefficients, where each row **x**<sub>i</sub> ∈ ℝ<sup>52</sup> corresponds to one frame and each column corresponds to one ARKit blendshape channel.

The goal is to transmit each frame **x**<sub>i</sub> using significantly fewer than 52 floating-point numbers while ensuring the reconstruction error at the decoder is below an acceptable threshold both on average and in the worst case.

---

## Stage 1: PCA Dimensionality Reduction

### Encoding

Compute the mean vector **μ** ∈ ℝ<sup>52</sup> and the top-*k* principal components **V**<sub>k</sub> ∈ ℝ<sup>52×k</sup> from the training data. For each frame **x**<sub>i</sub>:

**z**<sub>i</sub> = **V**<sub>k</sub><sup>T</sup> (**x**<sub>i</sub> − **μ**)  ∈ ℝ<sup>k</sup>

The low-dimensional code **z**<sub>i</sub> is what gets transmitted.

### Decoding

**x̂**<sub>i</sub><sup>PCA</sup> = **V**<sub>k</sub> **z**<sub>i</sub> + **μ**  ∈ ℝ<sup>52</sup>

### Compression Ratio

The per-frame payload is reduced from 52 floats (original) to *k* floats (latent code), giving a **dimension compression ratio of 52 / k**.

Additionally, **V**<sub>k</sub> and **μ** must be shared once between encoder and decoder (static overhead, amortized over all frames).

### Limitation

PCA minimizes the global mean squared reconstruction error, but it provides **no per-element guarantee**. Some individual frame–channel positions can exhibit large errors, especially for channels with high variance or frames far from the training distribution.

---

## Stage 2: Sparse Residual Compensation

To bound the worst-case per-element error, we transmit a sparse set of residual corrections.

### Encoding the Residual

For each frame *i* and channel *j*, compute the PCA reconstruction residual:

*r*<sub>i,j</sub> = **x**<sub>i,j</sub> − **x̂**<sub>i,j</sub><sup>PCA</sup>

Given a threshold *T* ≥ 0, keep only the residuals whose absolute value exceeds *T*:

*r̃*<sub>i,j</sub> = { *r*<sub>i,j</sub>,  if |*r*<sub>i,j</sub>| > *T*
{ 0,   otherwise

The sparse residual map is transmitted as a list of `(frame_index, channel_index, residual_value)` triples.

### Decoding with Compensation

**x̂**<sub>i</sub><sup>final</sup> = **x̂**<sub>i</sub><sup>PCA</sup> + **r̃**<sub>i</sub>

where **r̃**<sub>i</sub> ∈ ℝ<sup>52</sup> contains the sparse corrections for frame *i*.

### Correction Ratio

The fraction of frame–channel positions that require correction is:

correction_ratio = (# of corrected positions) / (N × 52)

A small *T* guarantees lower max error but increases the correction ratio. A large *T* yields sparser corrections but allows larger errors to pass through unaddressed.

### Trade-off

| Threshold *T* | Max Error | Correction Density |
|---|---|---|
| High | Higher | Sparser (lower overhead) |
| Low | Lower | Denser (higher overhead) |

The operating point is chosen based on the application's error tolerance.

---

## Encoding Format (Conceptual)

```
[Header]
  k: int                     # PCA latent dimension
  μ: float[52]               # Mean vector
  V_k: float[52 × k]         # Principal components

[Per-Frame Payload]
  Frame i:
    z_i: float[k]            # PCA latent code
    residuals: list of (channel_j: int, value: float)  # Sparse corrections
```

The residual list is empty for most frames when *T* is well-chosen, keeping the average per-frame payload close to *k* floats.

---

## Discussion

### Why PCA instead of a learned autoencoder?

- PCA is **deterministic, interpretable, and computationally lightweight** — well-suited for real-time mobile-to-desktop pipelines.
- The principal components directly reveal which blendshape channels carry the most variance, providing insight into facial animation dynamics.

### Why sparse residuals instead of uniform quantization?

- Uniformly allocating extra bits to all positions wastes bandwidth on the vast majority of well-reconstructed positions.
- Sparse compensation targets only the "problematic" frame–channel pairs, achieving a sharp max-error reduction at minimal overhead.

### Limitations

- PCA is a linear method; non-linear facial expression correlations may be better captured by a shallow autoencoder.
- The current scheme treats frames independently. Temporal redundancy (adjacent frames are highly correlated) is not yet exploited.
