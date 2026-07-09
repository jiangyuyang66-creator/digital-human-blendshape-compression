# -*- coding: utf-8 -*-
"""
Data I/O utilities for loading blendshape CSV files.

Provides robust CSV reading, automatic blendshape column detection,
and batched loading of multiple CSV files with shared column alignment.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ── Constants ────────────────────────────────────────────────────────────────

EXCLUDE_PATTERNS = [
    "frame", "timestamp", "time", "fps", "index", "idx",
    "source", "video", "file", "path", "confidence", "score",
    "landmark", "joint", "pose", "x_", "y_", "z_",
]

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


# ── Helpers ──────────────────────────────────────────────────────────────────

def _norm_name(name: str) -> str:
    """Normalize column name for case-insensitive matching."""
    return re.sub(r"[^a-z0-9_]+", "", str(name).strip().lower())


ARKIT_NORM_SET = {_norm_name(x) for x in ARKIT_BLENDSHAPES}


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read a CSV file, trying common encodings."""
    for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise RuntimeError(f"Failed to read CSV with any supported encoding: {path}")


def is_excluded_column(col: str) -> bool:
    """Check whether a column name looks like metadata (frame, timestamp, etc.)."""
    c = _norm_name(col)
    return any(pattern in c for pattern in EXCLUDE_PATTERNS)


def find_blendshape_columns(df: pd.DataFrame) -> List[str]:
    """
    Identify blendshape coefficient columns in a DataFrame.

    Prefers known ARKit/MediaPipe blendshape names. Falls back to numeric
    columns that pass a validity threshold, excluding metadata columns.
    """
    cols = list(df.columns)

    # 1) Try matching known ARKit blendshape names
    arkit_cols = [c for c in cols if _norm_name(c) in ARKIT_NORM_SET]
    if len(arkit_cols) >= 20:
        order = {_norm_name(name): i for i, name in enumerate(ARKIT_BLENDSHAPES)}
        return sorted(arkit_cols, key=lambda c: order.get(_norm_name(c), 9999))

    # 2) Fallback: numeric columns that are at least 90% parseable
    numeric_cols = []
    for c in cols:
        if is_excluded_column(c):
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() >= 0.90:
            numeric_cols.append(c)
    return numeric_cols


# ── Single-CSV loading ──────────────────────────────────────────────────────

def load_one_csv(
    path: Path,
    base_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, List[str], pd.DataFrame]:
    """
    Load a single blendshape CSV.

    Parameters
    ----------
    path : Path
        Path to the CSV file.
    base_cols : list of str, optional
        If provided, use these columns (matched by normalized name).
        If None, auto-detect blendshape columns from this file.

    Returns
    -------
    X_df : pd.DataFrame
        Numeric blendshape data (N_frames × D).
    cols : list of str
        Final column names used.
    original_df : pd.DataFrame
        The raw DataFrame as read (keeps non-coefficient columns for export).
    """
    df = read_csv_robust(path)

    if base_cols is None:
        cols = find_blendshape_columns(df)
    else:
        actual_map = {_norm_name(c): c for c in df.columns}
        cols = [actual_map[_norm_name(c)] for c in base_cols if _norm_name(c) in actual_map]

    if len(cols) < 2:
        raise RuntimeError(f"Insufficient blendshape columns detected in: {path}")

    X_df = df[cols].apply(pd.to_numeric, errors="coerce")
    X_df = X_df.interpolate(limit_direction="both").fillna(0.0)
    return X_df, cols, df


# ── Batch loading ───────────────────────────────────────────────────────────

def load_csv_list(
    csv_paths: List[Path],
    base_cols: List[str] | None = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, List[Dict], List[str]]:
    """
    Load multiple CSV files into a single feature matrix.

    Parameters
    ----------
    csv_paths : list of Path
        CSV files to load.
    base_cols : list of str, optional
        If None, detect from the first CSV. Otherwise use these column names.
    verbose : bool
        Print per-file progress.

    Returns
    -------
    X_all : pd.DataFrame
        Concatenated (N_total × D) blendshape data.
    meta : list of dict
        Per-file metadata: csv_name, path, frames, start, end, used_dim.
    coeff_cols : list of str
        Final column names used.
    """
    if not csv_paths:
        raise RuntimeError("CSV path list is empty.")

    if base_cols is None:
        first_df = read_csv_robust(csv_paths[0])
        base_cols = find_blendshape_columns(first_df)

    blocks = []
    meta = []
    cursor = 0

    for path in csv_paths:
        X_df, cols, _ = load_one_csv(path, base_cols)
        blocks.append(X_df)
        meta.append({
            "csv_name": path.name,
            "path": str(path),
            "frames": len(X_df),
            "start": cursor,
            "end": cursor + len(X_df),
            "used_dim": len(cols),
        })
        cursor += len(X_df)
        if verbose:
            print(f"[load] {path.name}: {len(X_df)} frames, {len(cols)} dims")

    X_all = pd.concat(blocks, axis=0, ignore_index=True)
    return X_all, meta, list(X_all.columns)


def find_csv_files(directory: Path) -> List[Path]:
    """Recursively find all CSV files under a directory."""
    if not directory.exists():
        return []
    return sorted(directory.rglob("*.csv"))


def load_folder(
    folder: Path,
    base_cols: List[str] | None = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, List[Dict], List[str], List[Path]]:
    """
    Convenience wrapper: find & load all CSVs in a folder.

    Returns
    -------
    X_all, meta, coeff_cols, csv_files
    """
    csv_files = find_csv_files(folder)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under: {folder}")
    X_all, meta, coeff_cols = load_csv_list(csv_files, base_cols=base_cols, verbose=verbose)
    return X_all, meta, coeff_cols, csv_files
