"""
Builds the data that ships INSIDE the project, so nothing has to be copied in by hand:

    liver/train|val           slice + liver-mask pairs        (trains the liver models)
    liver_tumour/train|val    slice + tumour-mask pairs       (trains the tumour models)
    dataset/videos/*.mp4      tumour / healthy CT scroll-through videos, with ground-truth masks and thumbnails
    dataset/videos/manifest.json

All of it is SYNTHETIC (see extensions/studio/synth.py): realistic enough to train and demonstrate every model and the
video tumour detection, but not patient data. The files are already included in the project; this script only runs again
if they are missing (RUN.bat does that check for you), or with --force.

    python build_demo_assets.py            # build whatever is missing
    python build_demo_assets.py --force    # rebuild everything
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from extensions.studio.synth import make_volume                     # noqa: E402

N_SLICES = 48
LIVER_TRAIN, LIVER_VAL = list(range(1000, 1010)), list(range(2000, 2003))
TUM_TRAIN, TUM_VAL = list(range(3000, 3010)), list(range(3100, 3103))
NEG_PER_VOLUME = 6

# (file name, seed, n_tumours, title, description)
VIDEOS = [
    ("ct_sweep_single_tumour", 5001, 1, "Single tumour", "CT scroll-through with one liver tumour."),
    ("ct_sweep_two_tumours", 5002, 2, "Two tumours", "CT scroll-through with two separate tumours."),
    ("ct_sweep_three_tumours", 5003, 3, "Three tumours", "CT scroll-through with three tumours of different sizes."),
    ("ct_sweep_large_tumour", 5004, 1, "Large tumour", "One large tumour that stays visible for many frames."),
    ("ct_sweep_small_tumours", 5005, 2, "Small tumours", "Two small tumours: a harder detection case."),
    ("ct_sweep_healthy_a", 5006, 0, "Healthy liver (control A)", "No tumour. A good analysis should report none."),
    ("ct_sweep_healthy_b", 5007, 0, "Healthy liver (control B)", "No tumour. Second control video."),
    ("ct_sweep_mixed", 5008, 3, "Multiple lesions", "Three tumours spread over the liver."),
]


def _save(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path, optimize=True)


def build_liver(root: str) -> dict:
    out = os.path.join(root, "liver")
    stats = {}
    for split, seeds in (("train", LIVER_TRAIN), ("val", LIVER_VAL)):
        k = 0
        for sd in seeds:
            vol, liver, _t, _ = make_volume(sd, N_SLICES, n_tumours=0 if sd % 2 else 1)
            for z in range(0, N_SLICES, 2):
                if liver[z].sum() < 600:
                    continue
                _save(os.path.join(out, split, f"{k:04d}.png"), vol[z])
                _save(os.path.join(out, split, f"{k:04d}_mask.png"), (liver[z] * 255).astype(np.uint8))
                k += 1
        stats[split] = k
    json.dump({"source": "synthetic (extensions/studio/synth.py)", "train_patients": LIVER_TRAIN, "val_patients": LIVER_VAL,
               "stats": stats, "labels": "mask = liver organ"}, open(os.path.join(out, "split.json"), "w"), indent=2)
    return stats


def build_tumour(root: str) -> dict:
    out = os.path.join(root, "liver_tumour")
    stats = {}
    for split, seeds in (("train", TUM_TRAIN), ("val", TUM_VAL)):
        k, tum_n = 0, 0
        for j, sd in enumerate(seeds):
            vol, liver, tum, _ = make_volume(sd, N_SLICES, n_tumours=0 if (split == "train" and j in (4, 9)) else None)
            has_t = {z for z in range(N_SLICES) if tum[z].sum() >= 12}
            neg = [z for z in range(N_SLICES) if liver[z].sum() > 600 and z not in has_t]
            if len(neg) > NEG_PER_VOLUME:
                neg = [neg[i] for i in np.linspace(0, len(neg) - 1, NEG_PER_VOLUME).astype(int)]
            for z in sorted(has_t | set(neg)):
                base = os.path.join(out, split, f"{k:04d}")
                _save(base + ".png", vol[z])
                _save(base + "_mask.png", (tum[z] * 255).astype(np.uint8))
                _save(base + "_liver.png", (liver[z] * 255).astype(np.uint8))
                k += 1
                tum_n += int(z in has_t)
        stats[split] = {"slices": k, "tumour_slices": tum_n}
    json.dump({"source": "synthetic (extensions/studio/synth.py)", "train_patients": TUM_TRAIN, "val_patients": TUM_VAL,
               "stats": stats, "labels": "mask = tumour; liver = organ"}, open(os.path.join(out, "split.json"), "w"), indent=2)
    return stats


def _write_mp4(path, frames, fps=10):
    import cv2
    h, w = frames[0].shape
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("OpenCV could not open an MP4 writer on this machine.")
    for f in frames:
        vw.write(np.stack([f] * 3, -1))
    vw.release()


def build_videos(root: str) -> list:
    out = os.path.join(root, "dataset", "videos")
    os.makedirs(os.path.join(out, "gt"), exist_ok=True)
    os.makedirs(os.path.join(out, "thumbs"), exist_ok=True)
    manifest = []
    for name, seed, nt, title, desc in VIDEOS:
        vol, liver, tum, info = make_volume(seed, 64, n_tumours=nt)
        frames = [vol[z] for z in range(len(vol))]
        _write_mp4(os.path.join(out, name + ".mp4"), frames)
        gt = [Image.fromarray((tum[z] * 255).astype(np.uint8)) for z in range(len(vol))]
        gt[0].save(os.path.join(out, "gt", name + "_gt.tif"), save_all=True, append_images=gt[1:], compression="tiff_adobe_deflate")
        areas = tum.reshape(len(vol), -1).sum(1)
        key = int(np.argmax(areas)) if areas.max() else int(np.argmax(liver.reshape(len(vol), -1).sum(1)))
        thumb = Image.fromarray(vol[key]).convert("RGB").resize((192, 192), Image.LANCZOS)
        thumb.save(os.path.join(out, "thumbs", name + ".png"), optimize=True)
        with_t = np.flatnonzero(areas > 0)
        manifest.append({"name": name, "title": title, "description": desc, "file": name + ".mp4",
                         "ground_truth": f"gt/{name}_gt.tif", "thumbnail": f"thumbs/{name}.png",
                         "frames": int(len(vol)), "fps": 10, "modality": "CT", "synthetic": True,
                         "has_tumour": bool(len(with_t)), "n_tumours": int(info["n_tumours"]),
                         "tumour_frames": [int(with_t[0]) + 1, int(with_t[-1]) + 1] if len(with_t) else None})
    json.dump({"note": "Synthetic CT scroll-through videos for demonstrating tumour detection. Not patient data.",
               "videos": manifest}, open(os.path.join(out, "manifest.json"), "w"), indent=2)
    return manifest


def have_all(root: str = HERE) -> bool:
    def n(p):
        try:
            return sum(1 for f in os.listdir(p) if f.endswith(".png"))
        except OSError:
            return 0
    return (n(os.path.join(root, "liver", "train")) >= 20 and n(os.path.join(root, "liver_tumour", "train")) >= 20
            and os.path.isfile(os.path.join(root, "dataset", "videos", "manifest.json")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--root", default=HERE)
    a = ap.parse_args(argv)
    if have_all(a.root) and not a.force:
        print("[assets] bundled dataset and videos already in place.")
        return 0
    if a.force:
        for d in ("liver", "liver_tumour", os.path.join("dataset", "videos")):
            shutil.rmtree(os.path.join(a.root, d), ignore_errors=True)
    print("[assets] building the bundled dataset (one time, about a minute)...")
    print("[assets] liver slices     :", build_liver(a.root))
    print("[assets] tumour slices    :", build_tumour(a.root))
    print("[assets] tumour videos    :", len(build_videos(a.root)), "files in dataset/videos/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
