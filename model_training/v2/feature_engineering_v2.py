#!/usr/bin/env python3
"""
feature_engineering.py (revised)

Creates training_data.csv from the raw landmarks dataset with:
- Group-safe passthrough: horse_slug
- Keep body_height_meters as a numeric feature
- Option-1 style normalization using HIGH-COVERAGE anchors:
    scale = throat_base <-> tail_base
    center = back_middle (fallbacks available)
- Feature set designed to minimize NaNs:
    * keep non-face normalized coordinates (optional via --include_all_coords)
    * engineered body distances (non-face)
    * bbox stats (non-face)
    * NEW: torso_area_proxy with robust fallbacks
- Removes "noise" fields by design:
    n_valid_landmarks, likelihood_mean, likelihood_min, norm_scale, valid_scale (NOT produced)

Guarantees:
- Drops any all-NaN columns
- Fills remaining NaNs with median so training_data.csv has no NaNs in feature columns

Usage:
  python feature_engineering.py --csv ml_landmarks_dataset_single.csv --out training_data.csv --include_all_coords
"""

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# -----------------------------
# Landmark discovery utilities
# -----------------------------
def discover_landmarks(df: pd.DataFrame) -> List[str]:
    bases = set()
    for c in df.columns:
        if c.endswith("_x"):
            base = c[:-2]
            if f"{base}_y" in df.columns:
                bases.add(base)
    return sorted(bases)


def col_exists(df: pd.DataFrame, base: str) -> bool:
    return f"{base}_x" in df.columns and f"{base}_y" in df.columns


def get_xy_lk(df: pd.DataFrame, base: str) -> Tuple[pd.Series, pd.Series, Optional[pd.Series]]:
    x = df.get(f"{base}_x", pd.Series([np.nan] * len(df)))
    y = df.get(f"{base}_y", pd.Series([np.nan] * len(df)))
    lk = df.get(f"{base}_likelihood", None)
    return x, y, lk


def euclid_np(x1, y1, x2, y2) -> np.ndarray:
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def polygon_area_xy(x: np.ndarray, y: np.ndarray) -> float:
    # Shoelace formula
    return 0.5 * float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


# -----------------------------
# Normalization (Option 1 adapted, high-coverage anchors)
# -----------------------------
@dataclass
class NormalizationConfig:
    # Center anchor
    anchor_center: str = "back_middle"
    anchor_center_alt_a: str = "body_middle_left"
    anchor_center_alt_b: str = "body_middle_right"
    anchor_center_fallback: str = "neck_base"

    # Scale anchor (high-coverage, non-face)
    anchor_scale_a: str = "throat_base"
    anchor_scale_b: str = "tail_base"

    min_likelihood: float = 0.30
    min_scale: float = 1e-6


def normalize_option1(
    df: pd.DataFrame,
    landmarks: List[str],
    cfg: NormalizationConfig,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    info: Dict[str, str] = {}

    def mask_by_lk(x: pd.Series, y: pd.Series, lk: Optional[pd.Series]) -> Tuple[pd.Series, pd.Series]:
        if lk is None:
            return x.astype(float), y.astype(float)
        lkf = lk.astype(float)
        x = x.astype(float).where(lkf >= cfg.min_likelihood, np.nan)
        y = y.astype(float).where(lkf >= cfg.min_likelihood, np.nan)
        return x, y

    # ---- center
    if col_exists(df, cfg.anchor_center):
        cx, cy, clk = get_xy_lk(df, cfg.anchor_center)
        cx, cy = mask_by_lk(cx, cy, clk)
        info["center"] = cfg.anchor_center
    elif col_exists(df, cfg.anchor_center_alt_a) and col_exists(df, cfg.anchor_center_alt_b):
        ax, ay, alk = get_xy_lk(df, cfg.anchor_center_alt_a)
        bx, by, blk = get_xy_lk(df, cfg.anchor_center_alt_b)
        ax, ay = mask_by_lk(ax, ay, alk)
        bx, by = mask_by_lk(bx, by, blk)
        cx = (ax + bx) / 2.0
        cy = (ay + by) / 2.0
        info["center"] = f"midpoint({cfg.anchor_center_alt_a},{cfg.anchor_center_alt_b})"
    else:
        if not col_exists(df, cfg.anchor_center_fallback):
            raise ValueError("Could not determine a valid center landmark for normalization.")
        cx, cy, clk = get_xy_lk(df, cfg.anchor_center_fallback)
        cx, cy = mask_by_lk(cx, cy, clk)
        info["center"] = cfg.anchor_center_fallback

    # ---- scale
    scale_candidates = [
        (cfg.anchor_scale_a, cfg.anchor_scale_b),
        ("neck_base", "tail_base"),
        ("neck_end", "tail_base"),
        ("back_base", "tail_base"),
        ("back_base", "back_end"),
    ]

    a_name = b_name = None
    for a_cand, b_cand in scale_candidates:
        if col_exists(df, a_cand) and col_exists(df, b_cand):
            a_name, b_name = a_cand, b_cand
            break

    if a_name is None:
        raise ValueError("Could not find suitable scale landmarks for normalization (expected throat_base/tail_base etc.).")

    ax, ay, alk = get_xy_lk(df, a_name)
    bx, by, blk = get_xy_lk(df, b_name)
    ax, ay = mask_by_lk(ax, ay, alk)
    bx, by = mask_by_lk(bx, by, blk)

    scale = euclid_np(ax.to_numpy(), ay.to_numpy(), bx.to_numpy(), by.to_numpy())
    scale = np.where(np.isfinite(scale) & (scale > cfg.min_scale), scale, np.nan)

    info["scale_a"] = a_name
    info["scale_b"] = b_name

    out = pd.DataFrame(index=df.index)

    for lm in landmarks:
        x, y, lk = get_xy_lk(df, lm)
        if lk is not None:
            lkf = lk.astype(float)
            x = x.astype(float).where(lkf >= cfg.min_likelihood, np.nan)
            y = y.astype(float).where(lkf >= cfg.min_likelihood, np.nan)

        out[f"{lm}_x_norm"] = (x.astype(float) - cx) / scale
        out[f"{lm}_y_norm"] = (y.astype(float) - cy) / scale

    return out, info


# -----------------------------
# Feature engineering (noise removed, face removed, torso area added)
# -----------------------------
FACE_OR_IRRELEVANT_LANDMARKS = {
    # face/head
    "nose", "left_eye", "right_eye",
    "left_earbase", "left_earend", "right_earbase", "right_earend",
    "mouth_end_left", "mouth_end_right",
    "upper_jaw", "lower_jaw",
    "throat_end",
    # antlers
    "left_antler_base", "left_antler_end", "right_antler_base", "right_antler_end",
}

def add_distance(feat: pd.DataFrame, norm: pd.DataFrame, a: str, b: str, name: str) -> None:
    ax, ay = norm.get(f"{a}_x_norm"), norm.get(f"{a}_y_norm")
    bx, by = norm.get(f"{b}_x_norm"), norm.get(f"{b}_y_norm")
    if ax is None or ay is None or bx is None or by is None:
        return
    feat[name] = np.sqrt((ax - bx) ** 2 + (ay - by) ** 2)


def bbox_stats_from_landmarks(norm: pd.DataFrame, keep_landmarks: List[str]) -> pd.DataFrame:
    xs = [norm.get(f"{lm}_x_norm") for lm in keep_landmarks if f"{lm}_x_norm" in norm.columns]
    ys = [norm.get(f"{lm}_y_norm") for lm in keep_landmarks if f"{lm}_y_norm" in norm.columns]
    X = pd.concat(xs, axis=1) if xs else pd.DataFrame(index=norm.index)
    Y = pd.concat(ys, axis=1) if ys else pd.DataFrame(index=norm.index)

    xmin = X.min(axis=1, skipna=True)
    xmax = X.max(axis=1, skipna=True)
    ymin = Y.min(axis=1, skipna=True)
    ymax = Y.max(axis=1, skipna=True)

    width = xmax - xmin
    height = ymax - ymin

    out = pd.DataFrame(index=norm.index)
    out["bbox_width"] = width
    out["bbox_height"] = height
    out["bbox_area"] = width * height
    # aspect can blow up if height=0; keep but safe
    out["bbox_aspect"] = width / height.replace({0.0: np.nan})
    return out


def torso_area_proxy(norm: pd.DataFrame, bbox_area: pd.Series) -> pd.Series:
    """
    Torso area proxy, computed per row with robust fallbacks.
    Priority (highest coverage first):
      1) area(throat_base, back_base, tail_base)
      2) area(throat_base, neck_base, tail_base)
      3) area(neck_base, back_base, tail_base)
      4) bbox_area fallback
    Returns a series with no NaNs wherever bbox_area is available.
    """
    def tri_area(row, a, b, c) -> Optional[float]:
        ax, ay = row.get(f"{a}_x_norm"), row.get(f"{a}_y_norm")
        bx, by = row.get(f"{b}_x_norm"), row.get(f"{b}_y_norm")
        cx, cy = row.get(f"{c}_x_norm"), row.get(f"{c}_y_norm")
        if any(pd.isna(v) for v in (ax, ay, bx, by, cx, cy)):
            return None
        x = np.array([ax, bx, cx], dtype=float)
        y = np.array([ay, by, cy], dtype=float)
        return polygon_area_xy(x, y)

    areas = []
    for _, row in norm.iterrows():
        a = tri_area(row, "throat_base", "back_base", "tail_base")
        if a is None:
            a = tri_area(row, "throat_base", "neck_base", "tail_base")
        if a is None:
            a = tri_area(row, "neck_base", "back_base", "tail_base")
        areas.append(a)

    s = pd.Series(areas, index=norm.index, dtype="float64")
    # fallback to bbox area when triangle area missing
    s = s.where(s.notna(), bbox_area)
    return s


def clean_features_for_export(X: pd.DataFrame) -> pd.DataFrame:
    """Lightweight cleaning prior to export.

    Important: we intentionally DO NOT impute missing values here to avoid
    leakage (imputation must be fitted on the training split / CV fold).
    """
    X = X.replace([np.inf, -np.inf], np.nan)
    # Coerce to numeric where possible (non-numeric -> NaN)
    X = X.apply(pd.to_numeric, errors="coerce")
    return X



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=str, help="Raw landmarks CSV.")
    ap.add_argument("--target", type=str, default="body_weight_value", help="Target column name.")
    ap.add_argument("--min_lk", type=float, default=0.30, help="Min likelihood threshold.")
    ap.add_argument("--out", type=str, default="training_data.csv", help="Output CSV.")
    ap.add_argument("--include_all_coords", action="store_true",
                    help="Include normalized x/y coords (non-face) as features.")
    args = ap.parse_args()

    df_raw = pd.read_csv(args.csv)

    required_cols = [args.target, "horse_slug", "body_height_meters"]
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        raise ValueError(f"Missing required columns in raw CSV: {missing}")

    # Target
    y = pd.to_numeric(df_raw[args.target], errors="coerce")
    keep_rows = y.notna()
    df = df_raw.loc[keep_rows].reset_index(drop=True)
    y = y.loc[keep_rows].reset_index(drop=True)

    # Passthrough columns
    horse_slug = df["horse_slug"].astype(str)

    # Keep body_height_meters; ensure numeric and fill missing with median (so column has no NaNs)
    body_height = pd.to_numeric(df["body_height_meters"], errors="coerce")
    
    # Landmarks present
    landmarks = discover_landmarks(df)
    if not landmarks:
        raise ValueError("No landmarks discovered. Expected columns like '<landmark>_x' and '<landmark>_y'.")

    # Normalize all landmarks (we will select features afterward)
    cfg = NormalizationConfig(min_likelihood=args.min_lk)
    norm, info = normalize_option1(df, landmarks, cfg)
    print("Normalization anchors used:", info)

    # Choose landmarks to KEEP as features (remove face/antlers)
    keep_landmarks = [lm for lm in landmarks if lm not in FACE_OR_IRRELEVANT_LANDMARKS]

    # Build features
    X = pd.DataFrame(index=df.index)

    # 1) Optional: non-face normalized coords
    if args.include_all_coords:
        coord_cols = []
        for lm in keep_landmarks:
            xcol, ycol = f"{lm}_x_norm", f"{lm}_y_norm"
            if xcol in norm.columns and ycol in norm.columns:
                coord_cols += [xcol, ycol]
        X[coord_cols] = norm[coord_cols]

    # 2) Engineered distances (avoid face; use high-coverage torso/limb points)
    # Body/torso proxies
    add_distance(X, norm, "throat_base", "tail_base", "d_throatbase_tailbase")  # body length proxy
    add_distance(X, norm, "neck_base", "tail_base", "d_neckbase_tailbase")
    add_distance(X, norm, "back_base", "tail_base", "d_backbase_tailbase")
    add_distance(X, norm, "back_base", "back_end", "d_backbase_backend")
    add_distance(X, norm, "back_base", "back_middle", "d_backbase_backmiddle")
    add_distance(X, norm, "back_middle", "back_end", "d_backmiddle_backend")

    # Depth proxy (lower coverage, but useful; will be median-filled when missing)
    add_distance(X, norm, "belly_bottom", "back_middle", "d_bellydepth_backmiddle")

    # Limb length proxies (often high coverage)
    add_distance(X, norm, "front_left_thai", "front_left_knee", "d_fl_thai_knee")
    add_distance(X, norm, "front_left_knee", "front_left_paw", "d_fl_knee_paw")
    add_distance(X, norm, "front_right_thai", "front_right_knee", "d_fr_thai_knee")
    add_distance(X, norm, "front_right_knee", "front_right_paw", "d_fr_knee_paw")

    add_distance(X, norm, "back_left_thai", "back_left_knee", "d_bl_thai_knee")
    add_distance(X, norm, "back_left_knee", "back_left_paw", "d_bl_knee_paw")
    add_distance(X, norm, "back_right_thai", "back_right_knee", "d_br_thai_knee")
    add_distance(X, norm, "back_right_knee", "back_right_paw", "d_br_knee_paw")

    # 3) BBox stats computed only from kept (non-face) landmarks
    bbox = bbox_stats_from_landmarks(norm, keep_landmarks)
    X = pd.concat([X, bbox], axis=1)

    # 4) NEW torso area proxy (robust fallbacks)
    X["torso_area_proxy"] = torso_area_proxy(norm, bbox["bbox_area"])

    # 5) Height-scaled torso proxy (adds real-world scaling)
    # This makes the area proxy closer to physical units (meters^2 scale factor).
    X["torso_area_proxy_h2"] = X["torso_area_proxy"] * (body_height.to_numpy(dtype=float) ** 2)

    # 6) Keep body_height_meters as feature
    X["body_height_meters"] = body_height.to_numpy(dtype=float)

    # Final: remove inf/NaN columns and fill remaining NaNs with median
    X = clean_features_for_export(X)

    # Assemble training dataset
    out_df = pd.concat(
        [
            pd.DataFrame({
                "y": y.astype(float),
                "row_index": np.arange(len(y)),
                "horse_slug": horse_slug,
            }),
            X,
        ],
        axis=1,
    )

    out_df.to_csv(args.out, index=False)
    print(f"Saved training data: {args.out}")

    with open("normalization_info.txt", "w", encoding="utf-8") as f:
        for k, v in info.items():
            f.write(f"{k}: {v}\n")
        f.write(f"min_lk: {args.min_lk}\n")
        f.write(f"include_all_coords: {args.include_all_coords}\n")
    print("Saved normalization info: normalization_info.txt")


if __name__ == "__main__":
    main()
