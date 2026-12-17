"""
Train a segmentation model on your slice dataset and register it with LiverVision Studio.

    python train_models.py --model unet            --data liver --epochs 30
    python train_models.py --model attention_unet  --data liver --epochs 30
    python train_models.py --model unetpp          --data liver --epochs 30
    python train_models.py --model swin_unetr      --data liver --lr 3e-4          (needs: pip install monai)

  Tumour models (after prepare_lesion_dataset.py has built the liver_tumour folder):
    python train_models.py --model unet --structure tumour --data liver_tumour

DATA   liver/train/NNN.png + NNN_mask.png ,  liver/val/...   (exactly your current folders)
OUTPUT weights/<model>.pth  (tumour models: <model>_tumour.pth)  +  .json  (structure, modality, best validation Dice)

IMPORTANT
 * train/ and val/ must contain different PATIENTS, otherwise validation Dice is inflated.
 * Your dataset masks outline the WHOLE LIVER. Training on them gives a liver model (--structure liver).
   A tumour model needs lesion masks: put them in a folder with the same layout and use
   --structure tumour --mask-suffix _lesion (e.g. from LiTS / MSD Task03). Studio will then offer 'tumour'.
 * FCN-ResNet50 can be trained here too (liver and tumour). If you have your own fcn_resnet50_liver_segmentation.pth in the
   project root, the app keeps using YOUR file for the liver baseline; the trained weights/fcn_resnet50.pth is the fallback.
 * nnU-Net has its own training pipeline (nnunetv2). Train it separately, then set NNUNET_MODEL_DIR.
"""
import argparse
import json
import os
import random
import time
from datetime import date

import numpy as np

from extensions.studio.config import WEIGHTS_DIR
from extensions.studio.dataset import adjacent_overlap_warning, find_pairs, load_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["unet", "attention_unet", "unetpp", "swin_unetr", "fcn_resnet50"])
    ap.add_argument("--data", default="liver")
    ap.add_argument("--structure", default="liver", choices=["liver", "tumour"])
    ap.add_argument("--mask-suffix", default="_mask")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 U-Net family, 1e-4 FCN, 3e-4 Swin UNETR")
    ap.add_argument("--base", type=int, default=32, help="U-Net family base channels (32 = ~7.8M params)")
    ap.add_argument("--pretrained", action="store_true", help="ImageNet backbone for fcn_resnet50 (downloads weights; falls back to random init if offline)")
    ap.add_argument("--crop", type=int, default=0, help="train on random CROPxCROP patches (e.g. 128): ~4x faster on CPU, validation stays at 256x256")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--patience", type=int, default=8, help="early stopping on validation Dice")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--modality", default="CT")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    from torch.utils.data import DataLoader, Dataset

    from extensions.studio.nets import build_model

    name = args.model if args.structure == "liver" else f"{args.model}_tumour"      # weights/<name>.pth
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr or {"fcn_resnet50": 3e-4 if not args.pretrained else 1e-4, "swin_unetr": 3e-4}.get(args.model, 1e-3)

    tr_dir, va_dir = os.path.join(args.data, "train"), os.path.join(args.data, "val")
    warn = adjacent_overlap_warning(find_pairs(tr_dir, args.mask_suffix))
    if warn:
        print("WARNING:", warn)
    xtr, ytr, _ = load_split(tr_dir, args.mask_suffix)
    xva, yva, _ = load_split(va_dir, args.mask_suffix)
    print(f"train {len(xtr)} slices, val {len(xva)} slices, device {device}, lr {lr}")

    class DS(Dataset):
        def __init__(self, x, y, aug):
            self.x, self.y, self.aug = x, y, aug

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            img = torch.from_numpy(self.x[i]).float().div(255).unsqueeze(0)
            msk = torch.from_numpy(self.y[i]).float().unsqueeze(0)
            if self.aug:
                ang, sc = random.uniform(-10, 10), random.uniform(0.9, 1.1)
                tx, ty = random.randint(-12, 12), random.randint(-12, 12)
                img = TF.affine(img, ang, [tx, ty], sc, 0.0, interpolation=TF.InterpolationMode.BILINEAR)
                msk = TF.affine(msk, ang, [tx, ty], sc, 0.0, interpolation=TF.InterpolationMode.NEAREST)
                img = (img * random.uniform(0.9, 1.1) + random.uniform(-0.05, 0.05)).clamp(0, 1)
            if self.aug and args.crop and args.crop < img.shape[-1]:
                c = args.crop
                for _ in range(8):                          # prefer a patch that contains foreground
                    oy, ox = random.randint(0, img.shape[-2] - c), random.randint(0, img.shape[-1] - c)
                    if msk[:, oy:oy + c, ox:ox + c].sum() > 0 or random.random() < 0.25:
                        break
                img, msk = img[:, oy:oy + c, ox:ox + c], msk[:, oy:oy + c, ox:ox + c]
            return img.repeat(3, 1, 1), msk

    tl = DataLoader(DS(xtr, ytr, not args.no_augment), batch_size=args.batch, shuffle=True, num_workers=0,
                    drop_last=len(xtr) > args.batch and len(xtr) % args.batch == 1)
    vl = DataLoader(DS(xva, yva, False), batch_size=args.batch, shuffle=False, num_workers=0)

    model = build_model(args.model, base=args.base, pretrained=args.pretrained).to(device)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    except (AttributeError, TypeError):                    # older PyTorch
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    def loss_fn(logits, y):
        p = torch.sigmoid(logits)
        inter = (p * y).sum((1, 2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        pw = torch.tensor(4.0, device=logits.device) if args.structure == "tumour" else None
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw) + dice.mean()

    def val_dice():
        model.eval()
        ds = []
        with torch.no_grad():
            for x, y in vl:
                p = (torch.sigmoid(model(x.to(device))) > 0.5).float().cpu()
                inter = (p * y).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
                ds += torch.where(den > 0, 2 * inter / den.clamp(min=1), torch.ones_like(den)).tolist()
        return float(np.mean(ds))

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    out_pth, out_json = os.path.join(WEIGHTS_DIR, f"{name}.pth"), os.path.join(WEIGHTS_DIR, f"{name}.json")
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item()
        sched.step()
        d = val_dice()
        print(f"epoch {ep:3d}/{args.epochs}  loss {run / len(tl):.4f}  val Dice {d:.4f}  ({time.time() - t0:.0f}s)" + ("  *best*" if d > best else ""), flush=True)
        if d > best:
            best, bad = d, 0
            torch.save({"arch": args.model, "base": args.base, "state_dict": model.state_dict()}, out_pth)
            json.dump({"structure": args.structure, "modality": args.modality, "val_dice": round(d, 4), "epoch": ep,
                       "image_size": 256, "trained_on": os.path.basename(os.path.abspath(args.data)), "date": str(date.today()),
                       "train_slices": len(xtr), "val_slices": len(xva), "seconds": int(time.time() - t0),
                       "note": "val_dice is the best validation epoch (selected on the same split): run benchmark_models.py for the final numbers."},
                      open(out_json, "w"), indent=2)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break
    print(f"saved {out_pth} (best val Dice {best:.4f}). Next: python benchmark_models.py")


if __name__ == "__main__":
    main()
