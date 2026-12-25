#!/usr/bin/env python3
"""Train the small "is this a retina?" network behind app/quality.py.

    python backend/train/quality/train_retina_gate.py

Why it exists: colour rules alone could not do the job. Measured on real
photos, rules loose enough for the bluish Remidio and Bosch cameras also let
40% of food photos through. (Build plan, phase 1: "propose a small classifier
instead of loosening the tests".)

Retinas come from Chákṣu train, APTOS and Mendeley. Everything else comes from
data/negatives/<kind>/. Three kinds (HELD_OUT) are never trained on, so the
test shows what happens with pictures the network has no idea about. PAPILA is
not used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend/train/glaucoma"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from common import (export, fit, geo, normalise, photometric, pretrained_state,  # noqa: E402
                    read_manifest, read_rgb, select_device, write_json)

SIZE = 160
# 0.5 let one selfie in (score 0.55). 0.7 keeps it out and costs about 1 in 90
# APTOS or Mendeley photos. So for this one number, selfies are not unseen.
THRESHOLD = 0.7
HELD_OUT = ("selfie", "pets", "xray")
EXT = {".jpg", ".jpeg", ".png"}


def thumb(path: Path, side: int = 256) -> np.ndarray:
    """Letterboxed square thumbnail, as in app/quality.py."""
    rgb = read_rgb(path)
    s = max(rgb.shape[:2])
    return geo.crop_square(rgb, -(s - rgb.shape[1]) // 2, -(s - rgb.shape[0]) // 2, s, side)


def drawn_negative(rng: np.random.Generator, n: int = 256) -> np.ndarray:
    """Flat colours, blank discs, gradients, noise and printed text."""
    base = np.ones((n, n, 3), np.float32) * rng.uniform(0, 255, 3)
    if rng.random() < 0.6:      # retina-coloured on purpose
        base = np.ones((n, n, 3), np.float32) * np.sort(rng.uniform(10, 255, 3))[::-1]
    kind = rng.integers(5)
    if kind == 1:
        yy, xx = np.mgrid[0:n, 0:n] / n
        base = base * (1 - rng.uniform(0, 0.8) * np.hypot(xx - 0.5, yy - 0.5))[..., None]
    elif kind == 2:
        base = base * rng.uniform(0, 1, (n, n, 1 if rng.random() < 0.5 else 3))
    elif kind == 3:
        base = cv2.resize(rng.uniform(0, 1, (int(rng.integers(3, 40)),) * 2 + (1,)).astype(np.float32),
                          (n, n), interpolation=cv2.INTER_CUBIC)[..., None] * base
    elif kind == 4:
        img = np.ascontiguousarray(base.astype(np.uint8))
        for y in range(12, n, int(rng.integers(9, 22))):
            cv2.putText(img, "".join(rng.choice(list("abdeghiklmnoprstuz  "), 40)), (4, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (base[0, 0] * 0.15).tolist(), 1, cv2.LINE_AA)
        base = img
    return np.clip(base, 0, 255).astype(np.uint8)


class GateSet(Dataset):
    def __init__(self, images, labels, train: bool, length: int | None = None) -> None:
        self.images, self.labels, self.train = images, np.asarray(labels), train
        self.pos, self.neg = np.flatnonzero(self.labels == 1), np.flatnonzero(self.labels == 0)
        self.length = length or len(images)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if not self.train:
            return normalise(cv2.resize(self.images[i], (SIZE, SIZE), interpolation=cv2.INTER_AREA)), \
                torch.tensor(float(self.labels[i]))
        rng = np.random.default_rng(np.random.SeedSequence([torch.randint(2**31, ()).item(), i]))
        label = i % 2
        if label == 0 and rng.random() < 0.2:
            img = drawn_negative(rng)
        else:
            img = self.images[rng.choice(self.pos if label else self.neg)]
        n = img.shape[0]
        # Zoom in often: a retina without its black border is still a retina.
        side = int(n * rng.uniform(0.45, 1.0)) if rng.random() < 0.6 else n
        x, y = rng.integers(0, n - side + 1, 2)
        img = cv2.resize(img[y:y + side, x:x + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            img = img[:, ::-1]
        img = photometric(img, rng, 1.1)
        if label == 0 and rng.random() < 0.35:      # warm light must not be a giveaway
            img = np.clip(img * np.array([1.0, rng.uniform(.45, .8), rng.uniform(.2, .6)]), 0, 255).astype(np.uint8)
        if rng.random() < (0.4 if label == 0 else 0.2):     # nor the round black border
            fov = np.zeros((SIZE, SIZE), np.uint8)
            cv2.circle(fov, (SIZE // 2,) * 2, int(SIZE * rng.uniform(0.38, 0.52)), 1, -1)
            img = img * fov[..., None]
        return normalise(img), torch.tensor(float(label))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "backend/models/quality")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--test-only", action="store_true", help="score the exported file again, no training")
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(0)
    device = select_device()
    rng = np.random.default_rng(0)

    items: list[tuple[Path, int, str]] = []
    for r in read_manifest(args.data / "glaucoma"):
        if r["dataset"] == "chaksu" and r["split"] in ("train", "val"):
            items.append((args.data / "glaucoma" / r["image"], 1, f"chaksu_{r['camera']}"))
    remidio = [i for i in items if i[2].endswith("Remidio")]
    items = [i for i in items if i not in set(remidio)] + [remidio[i] for i in range(0, len(remidio), 3)]
    items += [(p, 1, "aptos") for p in sorted((args.data / "aptos/images").iterdir())]
    for kind in ("Healthy", "Glaucoma", "Myopia", "Diabetic Retinopathy", "Disc Edema"):
        found = sorted((args.data / "mendeley/Original_Dataset" / kind).iterdir())
        items += [(p, 1, "mendeley") for p in found[:: max(1, len(found) // 80)]]
    for folder in sorted((args.data / "negatives").iterdir()):
        items += [(p, 0, folder.name) for p in sorted(folder.iterdir()) if p.suffix.lower() in EXT]

    test = np.array([k in HELD_OUT for _, _, k in items]) | (rng.random(len(items)) < 0.2)
    print(f"{len(items)} pictures, {(~test).sum()} for training", flush=True)
    images = [thumb(p) for p, _, _ in items]
    labels = np.array([y for _, y, _ in items])
    kinds = np.array([k for _, _, k in items])
    train = GateSet([images[i] for i in np.flatnonzero(~test)], labels[~test], True, 1600)
    val = GateSet([images[i] for i in np.flatnonzero(test)], labels[test], False)
    val_loader = DataLoader(val, 32)

    def scores(m):
        return np.concatenate([m(x.to(device)).sigmoid().cpu().numpy()[:, 0] for x, _ in val_loader])

    if not args.test_only:
        model = timm.create_model("mobilenetv3_large_100", num_classes=1)
        state = pretrained_state(args.data / "pretrained", "mobilenetv3_large_100")
        missing, _ = model.load_state_dict({k: v for k, v in state.items() if "classifier" not in k}, strict=False)
        if any("classifier" not in k for k in missing):
            raise SystemExit(f"pretrained weights incomplete: {missing}")
        model = model.to(memory_format=torch.channels_last).to(device)

        def validate(m):
            p, y = scores(m), val.labels
            info = {"keep_retina": float((p[y == 1] > 0.5).mean()), "reject_other": float((p[y == 0] <= 0.5).mean()),
                    "margin": float(np.percentile(p[y == 1], 2) - np.percentile(p[y == 0], 98))}
            return sum(info.values()), info

        def loss(out, y):
            return torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], y * 0.98 + 0.01)

        loader = DataLoader(train, 32, shuffle=False, num_workers=1, drop_last=True)
        model, history = fit(model, loader, args.epochs, 8e-4, loss, device, validate, "retina-gate")
        mixed = np.linspace(0, len(val) - 1, 64).astype(int)
        export(model, SIZE, args.out / "retina_gate.pt", torch.stack([val[i][0] for i in mixed]))
    # The numbers describe the file that ships, not the network in memory.
    shipped = torch.jit.load(str(args.out / "retina_gate.pt"), map_location="cpu").float().eval()
    device = torch.device("cpu")
    with torch.inference_mode():
        p = scores(shipped)
    report = {}
    for k in sorted(set(kinds[test])):
        q = p[kinds[test] == k]
        is_retina = bool(labels[test][kinds[test] == k][0])
        report[k] = {"n": len(q), "retina": is_retina, "accepted": int((q > THRESHOLD).sum()),
                     "trained_on_this_kind": k not in HELD_OUT}
        print(f"  {k:18s} n={len(q):3d} accepted {report[k]['accepted']:3d}  "
              + ("(retina)" if is_retina else "(not retina)" + ("" if k not in HELD_OUT else ", unseen kind")))
    write_json(args.out / "retina_gate.json", {"input": SIZE, "threshold": THRESHOLD, "held_out_test": report})


if __name__ == "__main__":
    main()
