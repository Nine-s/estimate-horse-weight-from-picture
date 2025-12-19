#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import cv2

import deeplabcut


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def slugify_horse_name(name: str) -> str:
    s = str(name).strip().lower()
    s = s.replace("&", "and")
    s = re.sub(r"[^\w\s-]", "", s)  # keep underscore, drop other punctuation
    s = s.replace(" ", "_")
    s = re.sub(r"_+", "_", s)
    return s


def list_images(folder: Path) -> List[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    imgs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    imgs.sort(key=lambda p: p.name)
    return imgs


def ensure_even(w: int, h: int) -> Tuple[int, int]:
    w2 = w - (w % 2)
    h2 = h - (h % 2)
    return max(w2, 2), max(h2, 2)


def resize_max_side(img, max_side: int):
    if max_side <= 0:
        return img
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    new_w, new_h = ensure_even(new_w, new_h)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def normalize_frame_index(idx: pd.Index) -> pd.Index:
    """
    DLC sometimes uses index like: frame0.
    Convert to Int64Index [0].
    """
    try:
        return pd.Index(idx.astype(int), dtype="int64")
    except Exception:
        pass
    s = idx.astype(str)
    nums = s.str.extract(r"(\d+)$", expand=False)
    if nums.isna().any():
        bad = s[nums.isna()].unique()[:5]
        raise ValueError(f"Could not parse frame indices from: {bad}")
    return pd.Index(nums.astype(int), dtype="int64")


def write_single_frame_video(image_path: Path, out_mp4: Path, fps: float, max_side: int) -> Tuple[int, int]:
    """
    Writes an MP4 containing exactly ONE frame derived from image_path.
    """
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img = resize_max_side(img, max_side)
    h, w = img.shape[:2]
    w, h = ensure_even(w, h)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_mp4), fourcc, fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_mp4}")

    try:
        vw.write(img)  # single frame
    finally:
        vw.release()

    return (w, h)


def find_latest_dlc_prediction_file(video_path: Path) -> Tuple[Optional[Path], Optional[Path]]:
    parent = video_path.parent
    stem = video_path.stem
    csv_candidates = sorted(parent.glob(f"{stem}*DLC*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if csv_candidates:
        return csv_candidates[0], None
    h5_candidates = sorted(parent.glob(f"{stem}*DLC*.h5"), key=lambda p: p.stat().st_mtime, reverse=True)
    if h5_candidates:
        return None, h5_candidates[0]
    return None, None


def load_dlc_predictions(pred_csv: Optional[Path], pred_h5: Optional[Path]) -> pd.DataFrame:
    if pred_csv is not None:
        return pd.read_csv(pred_csv, header=[0, 1, 2], index_col=0)
    if pred_h5 is not None:
        return pd.read_hdf(pred_h5)
    raise FileNotFoundError("No DLC prediction file (.csv or .h5) found.")


def flatten_single_frame_prediction(
    dlc_df: pd.DataFrame,
    meta_row: Dict[str, object],
    model_name: str,
    image_filename: str,
) -> pd.DataFrame:
    """
    Output one row for this image with columns:
      <bodypart>_x, <bodypart>_y, <bodypart>_likelihood
    """
    if not isinstance(dlc_df.columns, pd.MultiIndex) or dlc_df.columns.nlevels != 3:
        raise ValueError("Unexpected DLC prediction format. Expected 3-level MultiIndex columns.")

    df = dlc_df.copy()
    df.columns = df.columns.droplevel(0)  # (bodypart, coord)
    df.index = normalize_frame_index(df.index)

    # Expect exactly one frame; if more, take frame 0
    if 0 not in df.index:
        first_idx = int(df.index.min())
    else:
        first_idx = 0

    bodyparts = sorted({bp for (bp, coord) in df.columns})
    coords = ["x", "y", "likelihood"]

    out = {
        "frame": 0,
        "image_filename": image_filename,
        "model": model_name,
    }
    out.update(meta_row)

    for bp in bodyparts:
        for coord in coords:
            key = f"{bp}_{coord}"
            out[key] = float(df.loc[first_idx, (bp, coord)]) if (bp, coord) in df.columns else np.nan

    return pd.DataFrame([out])


def annotate_single_image(
    preprocessed_img_path: Path,
    dlc_df: pd.DataFrame,
    out_path: Path,
    pcutoff: float = 0.1,
    radius: int = 4,
) -> None:
    """
    Draw keypoints on the preprocessed image used for inference and save it.
    """
    img = cv2.imread(str(preprocessed_img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read preprocessed image: {preprocessed_img_path}")

    if not isinstance(dlc_df.columns, pd.MultiIndex) or dlc_df.columns.nlevels != 3:
        raise ValueError("Unexpected DLC prediction format. Expected 3-level MultiIndex columns.")

    df = dlc_df.copy()
    df.columns = df.columns.droplevel(0)
    df.index = normalize_frame_index(df.index)

    frame_idx = 0 if 0 in df.index else int(df.index.min())

    bodyparts = sorted({bp for (bp, coord) in df.columns if coord in ("x", "y", "likelihood")})

    for bp in bodyparts:
        if (bp, "x") not in df.columns or (bp, "y") not in df.columns:
            continue
        x = df.loc[frame_idx, (bp, "x")]
        y = df.loc[frame_idx, (bp, "y")]
        lik = df.loc[frame_idx, (bp, "likelihood")] if (bp, "likelihood") in df.columns else 1.0

        # Skip invalid / low confidence
        if pd.isna(x) or pd.isna(y) or not np.isfinite(x) or not np.isfinite(y):
            continue
        if pd.isna(lik) or not np.isfinite(lik) or float(lik) < pcutoff:
            continue

        xi = int(round(float(x)))
        yi = int(round(float(y)))
        cv2.circle(img, (xi, yi), radius, (0, 255, 0), -1)
        cv2.putText(img, bp, (xi + 6, yi - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def write_preprocessed_image(original_image: Path, out_img: Path, max_side: int, target_size: Tuple[int, int]) -> None:
    img = cv2.imread(str(original_image), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {original_image}")
    img = resize_max_side(img, max_side)
    w, h = target_size
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), img)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="One MP4 per image + DLC SuperAnimal inference + ML-ready landmark CSV + per-image QC overlays."
    )
    ap.add_argument("--root", type=Path, default=Path("/home/nine/test_horses"))
    ap.add_argument("--csv", type=str, default="famous_horses.csv")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out-dir", type=str, default="out")

    ap.add_argument("--superanimal-name", type=str, default="superanimal_quadruped")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-side", type=int, default=1280, help="0 disables resizing.")
    ap.add_argument("--scale-list", type=float, nargs="*", default=[0.6, 0.8, 1.0, 1.2])
    ap.add_argument("--pcutoff", type=float, default=0.1)
    ap.add_argument("--video-adapt", action="store_true")
    ap.add_argument("--plot-trajectories", action="store_true")
    ap.add_argument("--max-images", type=int, default=0, help="Debug: limit total images processed.")
    args = ap.parse_args()

    root = args.root
    csv_path = root / args.csv
    data_root = root / args.data_dir
    out_root = root / args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    videos_dir = out_root / "videos_single"
    pre_dir = out_root / "preprocessed_single"
    ann_dir = out_root / "annotated_single"

    df_meta = pd.read_csv(csv_path)
    if "horse_name" not in df_meta.columns:
        raise SystemExit("CSV must contain a 'horse_name' column.")

    df_meta["horse_slug"] = df_meta["horse_name"].map(slugify_horse_name)

    rows_out: List[pd.DataFrame] = []
    processed = 0

    for _, meta in df_meta.iterrows():
        horse_slug = meta["horse_slug"]
        folder = data_root / horse_slug
        img_paths = list_images(folder)
        if not img_paths:
            print(f"[SKIP] {horse_slug}: no images found in {folder}")
            continue

        # process every image in that folder (or limit)
        for img_path in img_paths:
            if args.max_images and processed >= args.max_images:
                break

            processed += 1
            image_id = f"{horse_slug}__{img_path.stem}"

            out_mp4 = videos_dir / horse_slug / f"{image_id}.mp4"
            print(f"[BUILD] {image_id} -> {out_mp4}")
            w, h = write_single_frame_video(img_path, out_mp4, args.fps, args.max_side)

            # Run inference
            print(f"[INFER] {image_id}")
            deeplabcut.video_inference_superanimal(
                [str(out_mp4)],
                args.superanimal_name,
                scale_list=list(args.scale_list),
                videotype=".mp4",
                video_adapt=bool(args.video_adapt),
                plot_trajectories=bool(args.plot_trajectories),
                pcutoff=float(args.pcutoff),
            )

            pred_csv, pred_h5 = find_latest_dlc_prediction_file(out_mp4)
            if pred_csv is None and pred_h5 is None:
                raise RuntimeError(f"No DLC outputs found for {out_mp4}.")

            dlc_df = load_dlc_predictions(pred_csv, pred_h5)

            # Write the exact preprocessed frame used for inference (for QC + consistent coordinates)
            pre_img = pre_dir / horse_slug / img_path.name
            write_preprocessed_image(img_path, pre_img, args.max_side, target_size=(w, h))

            # Annotate and save
            ann_img = ann_dir / horse_slug / img_path.name
            annotate_single_image(pre_img, dlc_df, ann_img, pcutoff=float(args.pcutoff))

            # Build ML row (include all metadata cols)
            meta_dict = {col: meta[col] for col in df_meta.columns}
            row_df = flatten_single_frame_prediction(
                dlc_df=dlc_df,
                meta_row=meta_dict,
                model_name=args.superanimal_name,
                image_filename=img_path.name,
            )
            rows_out.append(row_df)

        if args.max_images and processed >= args.max_images:
            break

    if not rows_out:
        raise SystemExit("No outputs produced.")

    final = pd.concat(rows_out, ignore_index=True)

    # Put key identifiers first
    first_cols = ["horse_name", "horse_slug", "image_filename", "frame", "model"]
    ordered = [c for c in first_cols if c in final.columns] + [c for c in final.columns if c not in first_cols]
    final = final[ordered]

    out_csv = out_root / "ml_landmarks_dataset_single.csv"
    final.to_csv(out_csv, index=False)
    print(f"[OK] Wrote ML dataset: {out_csv}")
    print(f"[OK] Single-image videos: {videos_dir}")
    print(f"[OK] Preprocessed frames: {pre_dir}")
    print(f"[OK] Annotated QC images: {ann_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
