"""
Fair benchmark of every available model (+ their ensemble) on ONE validation split.

    python benchmark_models.py --data liver --split val
    python benchmark_models.py --data liver_tumour --split val --structure tumour --mask-suffix _mask

Same images, same preprocessing, same threshold for every model. Writes weights/benchmark.json
(read by Studio's model selector and the Models page) and weights/benchmark_<structure>.md (paste into your report).

Metrics: Dice, IoU, precision, recall (mean over slices), HD95 (pixels, mean over slices where defined),
inference time (ms/slice, after a warm-up run, batch 8), plus the standard deviation of per-slice Dice.
Use a split of unseen PATIENTS; with a handful of validation slices the differences between models are
usually within noise: look at the standard deviations before declaring a winner.
"""
import argparse
import json
import os
import time
from datetime import date

import numpy as np

from extensions.studio import metrics
from extensions.studio.backends import REGISTRY
from extensions.studio.config import WEIGHTS_DIR
from extensions.studio.dataset import load_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="liver")
    ap.add_argument("--split", default="val")
    ap.add_argument("--mask-suffix", default="_mask")
    ap.add_argument("--structure", default="liver")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--models", nargs="*", default=None, help="subset of model keys")
    args = ap.parse_args()

    try:                                                   # loads the baseline exactly like the Flask app does
        import ml.segmentation  # noqa: F401
    except Exception as e:
        print("note: baseline model not loaded:", e)

    x, y, pairs = load_split(os.path.join(args.data, args.split), args.mask_suffix, args.limit)
    print(f"{len(x)} slices from {args.data}/{args.split}")
    rows, probs = {}, {}
    for st in REGISTRY.status():
        key = st["key"]
        if not st["available"] or st["structure"] != args.structure or (args.models and key not in args.models):
            print(f"skip {key}: {'not selected' if st['available'] else st['reason']}")
            continue
        b = REGISTRY.get(key)
        b.predict_proba(x[:8])                              # warm-up
        t0 = time.time()
        p = np.concatenate([b.predict_proba(x[i:i + 8]) for i in range(0, len(x), 8)])
        ms = (time.time() - t0) * 1000.0 / len(x)
        probs[key] = p
        rows[key] = row(p, y, args.threshold, ms)
        print(f"{key:16s} Dice {rows[key]['dice']:.4f} ± {rows[key]['dice_std']:.3f}  IoU {rows[key]['iou']:.4f}  HD95 {rows[key]['hd95']}  {ms:.0f} ms/slice")
    if len(probs) > 1:
        ens = np.mean(list(probs.values()), axis=0)
        rows["ensemble"] = row(ens, y, args.threshold, None)
        print(f"{'ensemble':16s} Dice {rows['ensemble']['dice']:.4f}")

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    path = os.path.join(WEIGHTS_DIR, "benchmark.json")
    try:
        existing = json.load(open(path))
    except (OSError, ValueError):
        existing = {}
    out = merge_results(existing, args.structure, f"{args.data}/{args.split}", len(x), args.threshold, rows)
    json.dump(out, open(path, "w"), indent=2)
    md = ["| Model | Dice | IoU | Precision | Sensitivity (recall) | HD95 (px) | ms/slice |", "|---|---|---|---|---|---|---|"]
    for k, v in rows.items():
        md.append(f"| {k} | {v['dice']:.4f} ± {v['dice_std']:.3f} | {v['iou']:.4f} | {v['precision']:.4f} | {v['recall']:.4f} | {v['hd95']} | {v['inference_ms'] or '-'} |")
    open(os.path.join(WEIGHTS_DIR, f"benchmark_{args.structure}.md"), "w").write("\n".join(md) + f"\n\nSplit: {args.data}/{args.split} ({len(x)} slices), threshold {args.threshold}.\n")
    print("\n".join(md))
    print(f"saved weights/benchmark.json and weights/benchmark_{args.structure}.md")


def merge_results(existing: dict, structure: str, split: str, n: int, thr: float, rows: dict) -> dict:
    """Keep earlier results (e.g. liver models) when benchmarking another structure (tumour models)."""
    out = dict(existing)
    out.setdefault("models", {}).update({k: v for k, v in rows.items() if k != "ensemble"})
    out.setdefault("splits", {})[structure] = {"split": split, "n_slices": int(n), "threshold": thr, "date": str(date.today()),
                                               "ensemble": rows.get("ensemble")}
    return out


def row(p, y, thr, ms):
    m = metrics.mean_slicewise(p > thr, y)
    per = [metrics.overlap_metrics(a, b)["dice"] for a, b in zip(p > thr, y)]
    return {"dice": m["dice"], "dice_std": round(float(np.std(per)), 4), "iou": m["iou"], "precision": m["precision"], "recall": m["recall"],
            "hd95": m["hd95"], "inference_ms": round(ms, 1) if ms else None, "n_slices": m["n_slices"]}


if __name__ == "__main__":
    main()
