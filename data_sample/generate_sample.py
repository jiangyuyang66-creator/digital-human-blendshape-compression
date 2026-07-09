# -*- coding: utf-8 -*-
"""
Generate a small synthetic blendshape CSV for quickstart / CI testing.

Run:  python data_sample/generate_sample.py

This creates data_sample/sample_blendshapes.csv — a tiny 52-column CSV with
200 frames of plausible-looking blendshape coefficients.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ARKIT_BLENDSHAPES = [
    "_neutral",
    "BrowDownLeft", "BrowDownRight", "BrowInnerUp", "BrowOuterUpLeft", "BrowOuterUpRight",
    "CheekPuff", "CheekSquintLeft", "CheekSquintRight",
    "EyeBlinkLeft", "EyeBlinkRight", "EyeLookDownLeft", "EyeLookDownRight",
    "EyeLookInLeft", "EyeLookInRight", "EyeLookOutLeft", "EyeLookOutRight",
    "EyeLookUpLeft", "EyeLookUpRight", "EyeSquintLeft", "EyeSquintRight",
    "EyeWideLeft", "EyeWideRight",
    "JawForward", "JawLeft", "JawOpen", "JawRight",
    "MouthClose", "MouthDimpleLeft", "MouthDimpleRight", "MouthFrownLeft", "MouthFrownRight",
    "MouthFunnel", "MouthLeft", "MouthLowerDownLeft", "MouthLowerDownRight",
    "MouthPressLeft", "MouthPressRight", "MouthPucker", "MouthRight",
    "MouthRollLower", "MouthRollUpper", "MouthShrugLower", "MouthShrugUpper",
    "MouthSmileLeft", "MouthSmileRight", "MouthStretchLeft", "MouthStretchRight",
    "MouthUpperUpLeft", "MouthUpperUpRight",
    "NoseSneerLeft", "NoseSneerRight",
]

N_FRAMES = 200
SAMPLE_RATE = 30  # Hz
OUT_PATH = Path(__file__).resolve().parent / "sample_blendshapes.csv"
RNG = np.random.default_rng(42)


def generate_synthetic() -> pd.DataFrame:
    t = np.arange(N_FRAMES) / SAMPLE_RATE  # seconds

    data = {}
    for name in ARKIT_BLENDSHAPES:
        # Each channel: combination of slow drift, a few sine waves, and noise
        freqs = RNG.uniform(0.1, 1.5, size=RNG.integers(1, 4))
        amps = RNG.uniform(0.05, 0.35)
        signal = amps * np.sum(
            [np.sin(2 * np.pi * f * t + RNG.uniform(0, 2 * np.pi)) for f in freqs],
            axis=0,
        )
        # Add slow random walk baseline
        walk = np.cumsum(RNG.normal(0, 0.01, size=N_FRAMES))
        signal += walk - walk.mean()
        # Clamp to plausible range
        signal = np.clip(signal, 0.0, 1.0)
        data[name] = signal

    df = pd.DataFrame(data)
    # Add a frame index column
    df.insert(0, "frame", np.arange(N_FRAMES))
    return df


def main():
    df = generate_synthetic()
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Generated {len(df)} frames × {len(ARKIT_BLENDSHAPES)} channels → {OUT_PATH}")


if __name__ == "__main__":
    main()
