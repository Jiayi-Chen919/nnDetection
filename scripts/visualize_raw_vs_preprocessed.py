#!/usr/bin/env python3
"""Visualize random samples with mask overlays for all foreground slices.

For each selected case, this script renders:
- raw image slices that contain foreground mask, with mask contour overlay
- preprocessed image slices that contain foreground mask, with mask contour overlay
"""

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import SimpleITK as sitk


def _load_nii(path: Path) -> np.ndarray:
    """Load a nii.gz image into numpy array with shape [z, y, x]."""
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def _find_matching_preprocessed_seg(preprocessed_labels_tr: Path, case_id: str) -> Optional[Path]:
    """Try common conventions for corresponding preprocessed segmentation file."""
    candidates = [
        preprocessed_labels_tr / f"{case_id}.npz",
        preprocessed_labels_tr / f"{case_id}_seg.npz",
        preprocessed_labels_tr / f"{case_id}_seg_gt.npz",
        preprocessed_labels_tr / f"{case_id}.seg.npz",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _extract_preprocessed_data(npz_path: Path) -> np.ndarray:
    """Extract image tensor from preprocessed npz."""
    data = np.load(npz_path)
    if "data" in data:
        arr = data["data"]
    elif "image" in data:
        arr = data["image"]
    else:
        arr = data[data.files[0]]
    if arr.ndim < 3:
        raise ValueError(f"Unexpected preprocessed image ndim={arr.ndim} in {npz_path}")
    if arr.ndim == 3:
        arr = arr[None]
    return arr


def _extract_preprocessed_seg(npz_path: Path) -> np.ndarray:
    """Extract segmentation tensor from segmentation npz."""
    data = np.load(npz_path)
    if "seg" in data:
        arr = data["seg"]
    elif "data" in data:
        arr = data["data"]
    else:
        arr = data[data.files[0]]
    if arr.ndim < 3:
        raise ValueError(f"Unexpected preprocessed seg ndim={arr.ndim} in {npz_path}")
    if arr.ndim == 3:
        arr = arr[None]
    return arr


def _normalize_for_display(img: np.ndarray) -> np.ndarray:
    p1, p99 = np.percentile(img, [1, 99])
    if p99 <= p1:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - p1) / (p99 - p1), 0, 1)


def _foreground_slices(mask_zyx: np.ndarray) -> List[int]:
    """Return all z indices containing any foreground voxel."""
    sums = (mask_zyx > 0).reshape(mask_zyx.shape[0], -1).sum(axis=1)
    return np.where(sums > 0)[0].astype(int).tolist()


def _draw_overlay(ax, image2d: np.ndarray, mask2d: np.ndarray, title: str):
    ax.imshow(_normalize_for_display(image2d), cmap="gray")
    if np.any(mask2d > 0):
        ax.contour(mask2d > 0, levels=[0.5], colors=["red"], linewidths=0.8)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def _save_all_fg_slices_overlay(image_zyx: np.ndarray, mask_zyx: np.ndarray, out_file: Path, panel_title: str):
    """Save a grid figure containing all mask-positive slices with mask overlays."""
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "matplotlib is required for visualization. Install it with `pip install matplotlib`."
        ) from e

    z_indices = _foreground_slices(mask_zyx)
    if not z_indices:
        z_indices = [image_zyx.shape[0] // 2]

    n = len(z_indices)
    ncols = 4
    nrows = int(math.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax_idx, z in enumerate(z_indices):
        _draw_overlay(axes[ax_idx], image_zyx[z], mask_zyx[z], f"z={z}")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(f"{panel_title} | foreground slices: {len(z_indices)}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def collect_cases(
    raw_images_tr: Path,
    raw_labels_tr: Path,
    preprocessed_images_tr: Path,
    preprocessed_labels_tr: Path,
) -> List[Dict[str, Path]]:
    """Collect case triplets available in all required locations."""
    raw_masks = sorted(raw_labels_tr.glob("*.nii.gz"))
    out = []
    for mask_path in raw_masks:
        case_id = mask_path.name.replace(".nii.gz", "")
        raw_img = raw_images_tr / f"{case_id}_0000.nii.gz"
        prep_img = preprocessed_images_tr / f"{case_id}.npz"
        prep_seg = _find_matching_preprocessed_seg(preprocessed_labels_tr, case_id)
        if raw_img.is_file() and prep_img.is_file() and prep_seg is not None:
            out.append(
                {
                    "case_id": case_id,
                    "raw_img": raw_img,
                    "raw_seg": mask_path,
                    "prep_img": prep_img,
                    "prep_seg": prep_seg,
                }
            )
    return out


def visualize_case(case: Dict[str, Path], out_dir: Path):
    case_id = case["case_id"]

    raw_img = _load_nii(case["raw_img"])
    raw_seg = _load_nii(case["raw_seg"])

    prep_img = _extract_preprocessed_data(case["prep_img"])[0]
    prep_seg = _extract_preprocessed_seg(case["prep_seg"])[0]

    raw_out = out_dir / f"{case_id}_raw_all_fg_overlay.png"
    prep_out = out_dir / f"{case_id}_preprocessed_all_fg_overlay.png"

    _save_all_fg_slices_overlay(raw_img, raw_seg, raw_out, f"RAW: {case_id}")
    _save_all_fg_slices_overlay(prep_img, prep_seg, prep_out, f"PREPROCESSED: {case_id}")

    return raw_out, prep_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Randomly visualize raw vs preprocessed samples")
    parser.add_argument("--raw-images-tr", type=Path, required=True, help="Path to raw_splitted/imagesTr")
    parser.add_argument("--raw-labels-tr", type=Path, required=True, help="Path to raw_splitted/labelsTr")
    parser.add_argument(
        "--preprocessed-images-tr",
        type=Path,
        required=True,
        help="Path to preprocessed/<plan_data_identifier>/imagesTr",
    )
    parser.add_argument(
        "--preprocessed-labels-tr",
        type=Path,
        default=None,
        help=(
            "Path to preprocessed/<plan_data_identifier>/labelsTr. "
            "If omitted, defaults to --preprocessed-images-tr"
        ),
    )
    parser.add_argument("--num-samples", type=int, default=3, help="Number of random cases to visualize")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out-dir", type=Path, default=Path("./debug_vis"), help="Output directory for figures")
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    preprocessed_labels_tr = args.preprocessed_labels_tr
    if preprocessed_labels_tr is None:
        preprocessed_labels_tr = args.preprocessed_images_tr

    for req_path in [args.raw_images_tr, args.raw_labels_tr, args.preprocessed_images_tr, preprocessed_labels_tr]:
        if not req_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {req_path}")

    cases = collect_cases(
        args.raw_images_tr,
        args.raw_labels_tr,
        args.preprocessed_images_tr,
        preprocessed_labels_tr,
    )
    if not cases:
        raise RuntimeError("No matching cases found. Please verify folder paths and preprocessing outputs.")

    n = min(args.num_samples, len(cases))
    random.seed(args.seed)
    selected = random.sample(cases, n)

    print(f"Found {len(cases)} matching cases, plotting {n} random samples...")
    for c in selected:
        raw_out, prep_out = visualize_case(c, args.out_dir)
        print(f"Saved RAW overlays: {raw_out}")
        print(f"Saved PRE overlays: {prep_out}")

    print("Done.")


if __name__ == "__main__":
    main()
