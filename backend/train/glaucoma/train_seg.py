#!/usr/bin/env python3
"""Train the disc locator and the disc/cup outliner (build plan, phase 3).

    python backend/train/glaucoma/train_seg.py locator
    python backend/train/glaucoma/train_seg.py segmenter

Both learn from Chákṣu train and are selected on Chákṣu val. PAPILA is not
loaded by this file at all; evaluate.py scores it once, at the end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset

from common import (FRAME, WIDE, WIDE_DIAMETERS, export, fit, geo, load_cache, normalise,
                    photometric, pretrained_state, read_manifest, select_device,
                    update_bundle, warp, write_json)

ROOT = Path(__file__).resolve().parents[3]
LOCATOR_INPUT, SEG_INPUT = 288, 256
# Input pixels per cached pixel when the crop is exactly CROP_DISC_DIAMETERS wide.
SEG_SCALE = SEG_INPUT / WIDE * WIDE_DIAMETERS / geo.CROP_DISC_DIAMETERS


class LocatorSet(Dataset):
    """Whole-retina frames. Chákṣu photos are disc-centred, but DR photos are
    centred on the macula, so the retina is shifted and re-masked hard enough
    that the disc can appear anywhere, including near the edge."""

    def __init__(self, frames, train: bool, repeat: int = 1) -> None:
        self.frames, self.train, self.repeat = frames, train, repeat

    def __len__(self):
        return len(self.frames) * self.repeat

    def __getitem__(self, i):
        stack = np.asarray(self.frames[i % len(self.frames)])
        base = LOCATOR_INPUT / FRAME
        if not self.train:
            out = warp(stack, LOCATOR_INPUT, base, 0, 0, 0, False)
            return normalise(out[..., :3]), torch.from_numpy(out[..., 3:] / 255.0).float().permute(2, 0, 1)
        rng = np.random.default_rng(np.random.SeedSequence([torch.randint(2**31, ()).item(), i]))
        scale = base * float(np.exp(rng.uniform(np.log(0.55), np.log(1.5))))
        shift = rng.uniform(-0.32, 0.32, 2) * FRAME
        out = warp(stack, LOCATOR_INPUT, scale, rng.uniform(-35, 35), *shift, rng.random() < 0.5)
        if rng.random() < 0.7:      # a new circular field of view
            fov = np.zeros(out.shape[:2], np.uint8)
            c = LOCATOR_INPUT / 2
            cv2.circle(fov, (int(c + rng.normal(0, 6)), int(c + rng.normal(0, 6))),
                       int(c * rng.uniform(0.85, 1.05)), 1, -1)
            out = out * fov[..., None]
        rgb = photometric(out[..., :3], rng)
        rgb[out[..., :3].max(axis=2) < 6] = 0
        return normalise(rgb), torch.from_numpy(out[..., 3:] / 255.0).float().permute(2, 0, 1)


class SegSet(Dataset):
    """Disc crops, jittered by more than the locator's own error."""

    def __init__(self, wides, train: bool) -> None:
        self.wides, self.train = wides, train

    def __len__(self):
        return len(self.wides)

    def __getitem__(self, i):
        stack = np.asarray(self.wides[i])
        if not self.train:
            out = warp(stack, SEG_INPUT, SEG_SCALE, 0, 0, 0, False)
            return normalise(out[..., :3]), torch.from_numpy(out[..., 3:] / 255.0).float().permute(2, 0, 1)
        rng = np.random.default_rng(np.random.SeedSequence([torch.randint(2**31, ()).item(), i]))
        shift = rng.normal(0, 0.1, 2).clip(-0.25, 0.25) * WIDE / WIDE_DIAMETERS
        scale = SEG_SCALE * float(np.exp(rng.normal(0, 0.12)))
        out = warp(stack, SEG_INPUT, scale, rng.uniform(-20, 20), *shift, rng.random() < 0.5)
        return (normalise(photometric(out[..., :3], rng)),
                torch.from_numpy(out[..., 3:] / 255.0).float().permute(2, 0, 1))


def seg_loss(logits, target):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid()
    dims = (0, 2, 3)
    dice = 1 - (2 * (p * target).sum(dims) + 1) / ((p + target).sum(dims) + 1)
    return bce + dice.mean()


def predict_all(model, loader, device):
    xs, ys = [], []
    for x, y in loader:
        xs.append(model(x.to(device)).sigmoid().cpu().numpy())
        ys.append(y.numpy() > 0.5)
    return np.concatenate(xs), np.concatenate(ys)


def dice(a, b):
    return 2 * (a & b).sum() / max(1, a.sum() + b.sum())


def build(arch_encoder, weights, folder, classes):
    model = smp.Unet(arch_encoder, encoder_weights=None, classes=classes,
                     decoder_channels=(128, 64, 48, 24, 16))
    # smp drops the classifier keys itself; anything else missing raises.
    model.encoder.load_state_dict(pretrained_state(folder, weights))
    return model.to(memory_format=torch.channels_last)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["locator", "segmenter"])
    ap.add_argument("--data", type=Path, default=ROOT / "data/glaucoma")
    ap.add_argument("--pretrained", type=Path, default=ROOT / "data/pretrained")
    ap.add_argument("--out", type=Path, default=ROOT / "backend/models/glaucoma")
    ap.add_argument("--runs", type=Path, default=ROOT / "backend/runs/glaucoma")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(0)
    device = select_device()

    rows = [r for r in read_manifest(args.data) if r["dataset"] == "chaksu"]
    cache = load_cache(args.data, rows, "chaksu")
    pick = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in ("train", "val")}
    key = "frame" if args.part == "locator" else "wide"
    arrays = {s: np.asarray(cache[key][idx]) for s, idx in pick.items()}
    make = LocatorSet if args.part == "locator" else SegSet
    train = DataLoader(make(arrays["train"], True), 12, shuffle=True, drop_last=True,
                       num_workers=args.workers, persistent_workers=args.workers > 0)
    val = DataLoader(make(arrays["val"], False), 16, num_workers=0)

    if args.part == "locator":
        model = build("timm-tf_efficientnet_lite0", "tf_efficientnet_lite0", args.pretrained, 1)

        def validate(m):
            p, y = predict_all(m, val, device)
            errors = []
            for a, b in zip(p[:, 0], y[:, 0]):
                got, want = geo.box_from_mask(a > 0.5 * a.max()), geo.box_from_mask(b)
                errors.append(9.0 if got is None or a.max() < 0.5 else
                              np.hypot(got.cx - want.cx, got.cy - want.cy) / want.diameter)
            errors = np.array(errors)
            info = {"found": float((errors < 0.5).mean()), "centre_err": float(np.median(errors)),
                    "dice": float(np.mean([dice(a > 0.5, b) for a, b in zip(p, y)]))}
            return info["found"] + info["dice"], info

        epochs = args.epochs or 12
        model, history = fit(model, train, epochs, 2e-3, seg_loss, device, validate, "locator", 6e-4)
        export(model, LOCATOR_INPUT, args.out / "locator.pt", next(iter(val))[0])
        update_bundle(args.out, locator={"file": "locator.pt", "input": LOCATOR_INPUT, "min_peak": 0.5,
                                         "min_diameter": 0.05, "max_diameter": 0.5})
    else:
        model = build("timm-efficientnet-b0", "tf_efficientnet_b0_ns", args.pretrained, 2)

        def validate(m):
            p, y = predict_all(m, val, device)
            errors = []
            for a, b in zip(p, y):
                f, g = geo.disc_features(a[0] > 0.5, a[1] > 0.5), geo.disc_features(b[0], b[1])
                errors.append(abs(f["vcdr"] - g["vcdr"]) if f else 1.0)
            info = {"dice_disc": float(np.mean([dice(a[0] > 0.5, b[0]) for a, b in zip(p, y)])),
                    "dice_cup": float(np.mean([dice(a[1] > 0.5, b[1]) for a, b in zip(p, y)])),
                    "vcdr_mae": float(np.mean(errors))}
            return info["dice_disc"] + info["dice_cup"] - 2 * info["vcdr_mae"], info

        epochs = args.epochs or 20
        model, history = fit(model, train, epochs, 1.5e-3, seg_loss, device, validate, "segmenter", 5e-4)
        export(model, SEG_INPUT, args.out / "segmenter.pt", next(iter(val))[0])
        update_bundle(args.out, segmenter={"file": "segmenter.pt", "input": SEG_INPUT, "min_peak": 0.6,
                                           "flip_tta": True})
    write_json(args.runs / f"{args.part}_history.json", {"epochs": history})


if __name__ == "__main__":
    main()
