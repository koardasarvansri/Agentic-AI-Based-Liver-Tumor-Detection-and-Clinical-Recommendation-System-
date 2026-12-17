"""Convert an extracted 3Dircadb case (DICOM + DICOM masks) into LiverVision 2-D datasets.

Expected source layout (the exact outer folder names may vary):
  PATIENT_DICOM/.../image_0 ... image_N
  MASKS_DICOM/.../liver/image_0 ... image_N
  MASKS_DICOM/.../livertumor01 ... livertumor07/image_0 ... image_N

Creates (see --only):
  liver/{train,val}/<id>.png + <id>_mask.png              (whole-liver masks)
  liver_tumour/{train,val}/<id>.png + <id>_mask.png       (union of all livertumor* masks)

IMPORTANT: A single 3Dircadb1.1 archive is one annotated case. The script makes a block split with a
buffer of dropped slices so the prototype trainer can run, but validation slices still come from the
same patient and are NOT an independent patient-level evaluation.
Use multiple distinct cases for research-grade validation.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_RE = re.compile(r"^image_(\d+)$", re.IGNORECASE)
TUMOUR_PREFIX = "livertumo"          # livertumor01 ... livertumor07, livertumors, livertumor (case-insensitive)


def _tumour_dirs(masks_root: Path) -> list:
    return sorted(d for d in masks_root.iterdir() if d.is_dir() and d.name.lower().startswith(TUMOUR_PREFIX))


def _image_index(path: Path) -> int | None:
    m = IMAGE_RE.match(path.name)
    return int(m.group(1)) if m else None


def _find_patient_dir(root: Path) -> Path:
    candidates = []
    for p in root.rglob("image_0"):
        if p.is_file() and "PATIENT_DICOM" in {x.name.upper() for x in p.parents}:
            candidates.append(p.parent)
    if not candidates:
        raise FileNotFoundError("Could not find PATIENT_DICOM/.../image_0. Extract the full 3Dircadb RAR first.")
    # Prefer the directory with the most image_N files.
    return max(candidates, key=lambda d: sum(1 for f in d.iterdir() if f.is_file() and _image_index(f) is not None))


def _find_masks_root(root: Path) -> Path:
    candidates = []
    for p in root.rglob("liver"):
        if p.is_dir() and "MASKS_DICOM" in {x.name.upper() for x in p.parents} and (p / "image_0").is_file():
            candidates.append(p.parent)
    if not candidates:
        raise FileNotFoundError("Could not find MASKS_DICOM/.../liver/image_0 in the extracted dataset.")
    return max(candidates, key=lambda d: 1 + len(_tumour_dirs(d)))


def _read_pixel(path: Path, pydicom):
    try:
        ds = pydicom.dcmread(str(path), force=True)
        arr = np.asarray(ds.pixel_array)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot decode DICOM file {path.name}: {exc}. If it uses compressed pixels, install "
            "the codecs with: python -m pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg"
        ) from exc
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D DICOM slice in {path}, got shape {arr.shape}.")
    return arr, ds


def _window_ct(arr: np.ndarray, ds, level: float = 40.0, width: float = 400.0) -> np.ndarray:
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    hu = arr.astype(np.float32) * slope + intercept
    lo, hi = level - width / 2.0, level + width / 2.0
    return (np.clip((hu - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _read_mask(mask_dir: Path, index: int, pydicom, expected_shape: tuple[int, int]) -> np.ndarray:
    path = mask_dir / f"image_{index}"
    if not path.is_file():
        raise FileNotFoundError(f"Missing aligned mask slice: {path}")
    arr, _ = _read_pixel(path, pydicom)
    if arr.shape != expected_shape:
        raise ValueError(f"Mask shape {arr.shape} does not match CT shape {expected_shape}: {path}")
    return arr > 0


def _resize_image(a: np.ndarray, size: int) -> Image.Image:
    return Image.fromarray(a.astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR)


def _resize_mask(a: np.ndarray, size: int) -> Image.Image:
    return Image.fromarray((a.astype(np.uint8) * 255)).resize((size, size), Image.Resampling.NEAREST)


def _split_indices(tumour_present: list, val_fraction: float, seed: int, gap: int = 3):
    """
    Block split for ONE scan: validation = a contiguous run of tumour slices + a contiguous run of tumour-free
    slices; training slices within `gap` slices of any validation slice are dropped (buffer). A random per-slice
    split would put neighbouring, nearly identical slices on both sides and inflate the validation scores.
    This reduces, but cannot remove, same-patient leakage. Returns (train, val, buffer).
    """
    rng = np.random.RandomState(seed)
    n = len(tumour_present)
    pos = np.flatnonzero(tumour_present).tolist()
    neg = np.flatnonzero(np.logical_not(tumour_present)).tolist()

    def run(values):
        if len(values) < 2:
            return []
        k = max(1, min(len(values) - 1, int(round(len(values) * val_fraction))))
        start = int(rng.randint(0, len(values) - k + 1))
        return values[start:start + k]

    val = set(run(pos)) | set(run(neg))
    if not val:
        val = set(range(max(0, n - max(1, int(round(n * val_fraction)))), n))
    for g in (gap, 1, 0):                                   # shrink the buffer if it would leave no tumour in training
        buffer = {i for v in val for i in range(v - g, v + g + 1) if 0 <= i < n and i not in val}
        train = set(range(n)) - val - buffer
        if train and (not pos or any(tumour_present[i] for i in train) or len(pos) < 2):
            break
    return train, val, buffer


def prepare(src: Path, out: Path, size: int = 256, val_fraction: float = 0.2, seed: int = 42, overwrite: bool = False,
            only: str = "both", gap: int = 3):
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError("pydicom is missing. Run RUN.bat once, or: python -m pip install pydicom") from exc

    patient_dir = _find_patient_dir(src)
    masks_root = _find_masks_root(src)
    ct_files = {idx: p for p in patient_dir.iterdir() if p.is_file() and (idx := _image_index(p)) is not None}
    liver_dir = masks_root / "liver"
    tumour_dirs = _tumour_dirs(masks_root)
    if not ct_files:
        raise FileNotFoundError(f"No image_N DICOM slices found in {patient_dir}")
    if not (liver_dir / "image_0").is_file():
        raise FileNotFoundError(f"Liver masks not found in {liver_dir}")
    indices = sorted(ct_files)

    # Keep the existing liver/ Python package intact; only replace its dataset splits.
    structures = {"both": ("liver", "liver_tumour"), "liver": ("liver",), "tumour": ("liver_tumour",)}[only]
    targets = [out / st / sp for st in structures for sp in ("train", "val")]
    if not overwrite and any(p.exists() and any(p.rglob("*.png")) for p in targets):
        raise FileExistsError("Output dataset already contains PNG files. Use --overwrite to replace only the train/val dataset folders.")
    if overwrite:
        import shutil
        for p in targets:
            if p.exists():
                shutil.rmtree(p)

    images, liver_masks, tumour_masks, tumour_present = [], [], [], []
    for pos, idx in enumerate(indices, 1):
        ct, ds = _read_pixel(ct_files[idx], pydicom)
        liver = _read_mask(liver_dir, idx, pydicom, ct.shape)
        tumour = np.zeros(ct.shape, dtype=bool)
        for td in tumour_dirs:
            tumour |= _read_mask(td, idx, pydicom, ct.shape)
        images.append(_window_ct(ct, ds))
        liver_masks.append(liver)
        tumour_masks.append(tumour)
        tumour_present.append(bool(tumour.any()))
        if pos % 20 == 0 or pos == len(indices):
            print(f"[IRCAD] decoded {pos}/{len(indices)} slices")

    train_idx, val_idx, buffer_idx = _split_indices(tumour_present, val_fraction, seed, gap)
    stats = {"total_slices": len(indices), "tumour_positive_slices": int(sum(tumour_present)),
             "train_slices": len(train_idx), "val_slices": len(val_idx),
             "train_tumour_slices": int(sum(tumour_present[i] for i in train_idx)),
             "val_tumour_slices": int(sum(tumour_present[i] for i in val_idx)),
             "buffer_slices_excluded": len(buffer_idx)}

    for structure, masks in (("liver", liver_masks), ("liver_tumour", tumour_masks)):
        if structure not in structures:
            continue
        for split, chosen in (("train", train_idx), ("val", val_idx)):
            folder = out / structure / split
            folder.mkdir(parents=True, exist_ok=True)
            for i in sorted(chosen):
                base = f"ircad_{indices[i]:04d}"
                _resize_image(images[i], size).save(folder / f"{base}.png")
                _resize_mask(masks[i], size).save(folder / f"{base}_mask.png")

    manifest = {
        "dataset": "3Dircadb1.1",
        "source_directory": str(src.resolve()),
        "ct_directory": str(patient_dir.resolve()),
        "mask_directory": str(masks_root.resolve()),
        "tumour_mask_series": [p.name for p in tumour_dirs],
        "slice_indices": indices,
        "image_size": size,
        "window": {"level": 40, "width": 400},
        "seed": seed,
        "split_method": f"block split with {gap}-slice buffer (single case)", "structures_written": list(structures),
        "independent_patient_validation": False,
        "warning": "This archive contains one annotated scan case. The block split with a buffer reduces, but does not remove, leakage between neighbouring slices; validation slices still come from the same patient. Do not present these scores as independent multi-patient generalisation results.",
        "stats": stats,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "ircad_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n[IRCAD] Dataset preparation completed.")
    print(json.dumps(stats, indent=2))
    for st in structures:
        print(f"[IRCAD] {st} data: {out / st}")
    print("[IRCAD] WARNING: validation comes from the same single patient (block split with buffer), not independent patients.")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Extracted 3Dircadb folder (or a parent folder containing PATIENT_DICOM and MASKS_DICOM)")
    ap.add_argument("--out", default=".", help="Project folder; creates liver/ and liver_tumour/ here (default: current folder)")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true", help="Replace the existing train/val folders of the selected structures")
    ap.add_argument("--only", choices=["both", "liver", "tumour"], default="both",
                    help="'tumour' writes only liver_tumour/ and never touches your existing liver/ dataset")
    ap.add_argument("--gap", type=int, default=3, help="slices dropped around validation slices (leakage buffer)")
    args = ap.parse_args()
    if not 0.05 <= args.val_fraction <= 0.5:
        ap.error("--val-fraction must be between 0.05 and 0.5")
    try:
        prepare(Path(args.src), Path(args.out), args.size, args.val_fraction, args.seed, args.overwrite, args.only, args.gap)
    except Exception as exc:
        print(f"\n[IRCAD] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
