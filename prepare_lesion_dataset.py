"""
Build the tumour training folder from CT volumes with tumour labels.

    python prepare_lesion_dataset.py --src C:\\data\\Task03_Liver --out liver_tumour

Get the data (free): Medical Segmentation Decathlon, Task03_Liver (131 CTs), or LiTS (needs registration).
The Models page of the app can run this for you (Tumour tab, "Prepare dataset").
"""
import argparse

from extensions.studio.lesion_data import prepare

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", required=True, help="folder containing imagesTr/labelsTr (MSD) or volume-N/segmentation-N (LiTS)")
ap.add_argument("--out", default="liver_tumour")
ap.add_argument("--val-fraction", type=float, default=0.2)
ap.add_argument("--neg-per-volume", type=int, default=20, help="tumour-free liver slices kept per patient")
ap.add_argument("--window", default="abdomen", choices=["abdomen", "liver", "wide"])
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
m = prepare(a.src, a.out, a.val_fraction, a.neg_per_volume, a.seed, a.window)
print(f"Done. train patients {len(m['train_patients'])}, val patients {len(m['val_patients'])}; slices: {m['stats']}")
print("Next: python train_models.py --model unet --structure tumour --data", a.out)
