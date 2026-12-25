#!/usr/bin/env python3
"""Train the disc-crop classifier and fit the final combination (phase 4).

    python backend/train/glaucoma/train_cls.py train
    python backend/train/glaucoma/train_cls.py combine

Training data
  Chákṣu train   suspect / normal. The target is the share of the five
                 graders who said "suspect", not just the majority.
  Mendeley       glaucoma / healthy, CC BY 4.0 (doi 10.17632/s9bfhswzjb.1).
                 Its folders contain the same photo under different labels;
                 every such photo is dropped, and near-duplicates never
                 straddle the split.

`combine` fits a logistic regression of classifier score, vCDR and rim width on
Chákṣu val ONLY, freezes the threshold there, and writes bundle.json. PAPILA is
never opened here.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Dataset

from common import (WIDE, WIDE_DIAMETERS, export, fit, geo, load_cache, normalise, photometric,
                    pretrained_state, read_manifest, read_rgb, select_device, update_bundle,
                    warp, write_json)

ROOT = Path(__file__).resolve().parents[3]
CLS_INPUT = 224
CLS_SCALE = CLS_INPUT / WIDE * WIDE_DIAMETERS / geo.CROP_DISC_DIAMETERS
COMBINE_ON = ("cls_logit", "vcdr", "rim_min")
TARGET_SENSITIVITY = 0.85


# ---------------------------------------------------------------------------
# Mendeley: clean, find discs with our own locator, cache
# ---------------------------------------------------------------------------
def _hash(path: str) -> np.ndarray:
    cv2.setNumThreads(1)
    img = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    g = cv2.resize(img, (33, 32), interpolation=cv2.INTER_AREA).astype(int)
    return (g[:, 1:] > g[:, :-1]).reshape(-1)


def mendeley_items(folder: Path) -> list[dict]:
    """Photos with one unambiguous label, plus a duplicate-group number."""
    kinds = {"Glaucoma": 1, "Healthy": 0, "Myopia": None, "Diabetic Retinopathy": None, "Disc Edema": None}
    paths, labels = [], []
    for kind, label in kinds.items():
        for p in sorted((folder / kind).glob("*.jpg")):
            paths.append(p)
            labels.append(kind)
    with ProcessPoolExecutor() as pool:
        bits = np.stack(list(pool.map(_hash, map(str, paths), chunksize=32))).astype(np.float32)
    distance = bits @ (1 - bits).T + (1 - bits) @ bits.T
    parent = list(range(len(paths)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(*np.where(np.triu(distance < 80, 1))):
        parent[root(a)] = root(b)
    groups = defaultdict(list)
    for i in range(len(paths)):
        groups[root(i)].append(i)
    items, conflicts = [], 0
    for g, members in groups.items():
        found = {labels[i] for i in members}
        if len(found) > 1:
            conflicts += sum(kinds[labels[i]] is not None for i in members)
            continue
        i = members[0]              # one copy per photo
        if kinds[labels[i]] is not None:
            items.append({"id": f"mendeley_{paths[i].stem}", "path": str(paths[i]),
                          "label": kinds[labels[i]], "patient": f"m{g}"})
    print(f"Mendeley: {len(items)} usable photos, {conflicts} dropped for conflicting labels", flush=True)
    return items


def _wide_from_locator(job):
    path, folder = job
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from app.glaucoma_runner import GlaucomaModel, _Ungradable
    global _MODEL
    if "_MODEL" not in globals():
        _MODEL = GlaucomaModel()
        bundle = json.loads((Path(folder) / "bundle.json").read_text("utf-8"))
        _MODEL._bundle = bundle
        _MODEL._nets = {"locator": torch.jit.load(str(Path(folder) / "locator.pt")).float().eval()}
    rgb = read_rgb(path)
    try:
        box = _MODEL.locate(rgb)
    except _Ungradable:
        return None
    side = int(round(WIDE_DIAMETERS * box.diameter))
    return geo.crop_square(rgb, int(round(box.cx - side / 2)), int(round(box.cy - side / 2)), side, WIDE)


def mendeley_cache(folder: Path, data: Path, bundle: Path) -> tuple[np.ndarray, list[dict]]:
    meta, store = data / "cache/mendeley.json", data / "cache/mendeley_wide.npy"
    if not meta.exists():
        t = time.time()
        items = mendeley_items(folder)
        with ProcessPoolExecutor() as pool:
            crops = list(pool.map(_wide_from_locator, [(i["path"], str(bundle)) for i in items], chunksize=16))
        keep = [k for k, c in enumerate(crops) if c is not None]
        print(f"Mendeley: disc found in {len(keep)}/{len(items)} ({time.time() - t:.0f}s)", flush=True)
        np.save(store, np.stack([crops[k] for k in keep]))
        meta.write_text(json.dumps([items[k] for k in keep]))
    return np.load(store, mmap_mode="r"), json.loads(meta.read_text())


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
class ClsSet(Dataset):
    def __init__(self, crops, targets, train: bool) -> None:
        self.crops, self.targets, self.train = crops, np.asarray(targets, np.float32), train

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        stack = np.asarray(self.crops[i])[..., :3]
        if not self.train:
            return normalise(warp(stack, CLS_INPUT, CLS_SCALE, 0, 0, 0, False)), torch.tensor(self.targets[i])
        rng = np.random.default_rng(np.random.SeedSequence([torch.randint(2**31, ()).item(), i]))
        shift = rng.normal(0, 0.1, 2).clip(-0.25, 0.25) * WIDE / WIDE_DIAMETERS
        out = warp(stack, CLS_INPUT, CLS_SCALE * float(np.exp(rng.normal(0, 0.12))),
                   rng.uniform(-20, 20), *shift, rng.random() < 0.5)
        return normalise(photometric(out, rng)), torch.tensor(self.targets[i])


def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def train(args) -> None:
    device = select_device()
    rows = [r for r in read_manifest(args.data) if r["dataset"] == "chaksu"]
    wide = load_cache(args.data, rows, "chaksu")["wide"]
    ci = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in ("train", "val")}
    # Majority label decides the side of 0.5, the vote share decides how far.
    soft = lambda r: 0.02 + 0.96 * (int(r["votes"]) / 5)  # noqa: E731
    crops = [np.asarray(wide[i][..., :3]) for i in ci["train"]]
    targets = [soft(rows[i]) for i in ci["train"]]
    weight = [3.0 if rows[i]["label"] else 1.0 for i in ci["train"]]

    m_crops, m_items = mendeley_cache(args.mendeley, args.data, args.out)
    m_val = np.array([int(it["patient"][1:]) % 6 == 0 for it in m_items])
    if not args.no_mendeley:
        for i in np.flatnonzero(~m_val):
            crops.append(np.asarray(m_crops[i]))
            targets.append(0.97 if m_items[i]["label"] else 0.03)
            weight.append(0.8)
    print(f"training on {len(crops)} crops", flush=True)

    sampler = torch.utils.data.WeightedRandomSampler(weight, args.samples, replacement=True)
    loader = DataLoader(ClsSet(crops, targets, True), 24, sampler=sampler, num_workers=args.workers,
                        drop_last=True, persistent_workers=args.workers > 0)
    val_c = DataLoader(ClsSet([wide[i] for i in ci["val"]], [rows[i]["label"] for i in ci["val"]], False), 32)
    mi = np.flatnonzero(m_val)
    val_m = DataLoader(ClsSet([m_crops[i] for i in mi], [m_items[i]["label"] for i in mi], False), 32)

    model = timm.create_model(args.arch, num_classes=1, drop_rate=0.3, drop_path_rate=0.1)
    state = pretrained_state(args.pretrained, args.weights)
    missing, _ = model.load_state_dict({k: v for k, v in state.items() if "classifier" not in k}, strict=False)
    if any("classifier" not in k for k in missing):
        raise SystemExit(f"pretrained weights incomplete: {missing[:4]}")
    model = model.to(memory_format=torch.channels_last).to(device)

    def scores(m, loader):
        out = [(m(x.to(device))[:, 0].cpu().numpy(), y.numpy()) for x, y in loader]
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])

    def validate(m):
        s, y = scores(m, val_c)
        sm, ym = scores(m, val_m)
        info = {"auc_chaksu_val": auc(y, s), "auc_mendeley_val": auc(ym, sm)}
        return sum(info.values()), info

    def loss(out, y):
        return torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], y)

    model, history = fit(model, loader, args.epochs, 6e-4, loss, device, validate, args.tag)
    export(model, CLS_INPUT, args.out / "classifier.pt", next(iter(val_c))[0])
    update_bundle(args.out, classifier={"file": "classifier.pt", "input": CLS_INPUT, "flip_tta": True})
    write_json(args.runs / f"{args.tag}_history.json", {"epochs": history})


# ---------------------------------------------------------------------------
# Combination
# ---------------------------------------------------------------------------
def combine(args) -> None:
    """Runs the real serving pipeline on Chákṣu val and fits the last step."""
    from sklearn.linear_model import LogisticRegression
    from evaluate import run_pipeline

    rows = [r for r in read_manifest(args.data) if r["dataset"] == "chaksu" and r["split"] == "val"]
    neutral = {"features": [], "weights": [], "means": [], "stds": [], "intercept": 0.0}
    update_bundle(args.out, combiner=neutral, threshold=0.5, min_disc_px=40, model_version=args.version)
    results = run_pipeline(args.data, rows, args.out)
    good = [(r, f) for r, f in zip(rows, results) if f["ok"]]
    y = np.array([r["label"] for r, _ in good])
    x = np.array([[f["features"][k] for k in COMBINE_ON] for _, f in good])
    means, stds = x.mean(0), x.std(0)
    z = (x - means) / stds
    # Strong regularisation: there are only a few dozen suspects here.
    # No class weighting, so the output stays calibrated to Chákṣu's own mix.
    model = LogisticRegression(C=0.3).fit(z, y)
    p = model.predict_proba(z)[:, 1]
    order = np.sort(p[y == 1])[::-1]
    threshold = float(order[int(np.ceil(TARGET_SENSITIVITY * len(order))) - 1]) - 1e-6
    bundle = update_bundle(
        args.out, threshold=threshold,
        combiner={"features": list(COMBINE_ON), "weights": model.coef_[0].tolist(),
                  "means": means.tolist(), "stds": stds.tolist(), "intercept": float(model.intercept_[0])},
        combiner_fit={"on": "Chákṣu val only", "photos": int(len(y)), "suspects": int(y.sum()),
                      "threshold_rule": f"highest cut with sensitivity >= {TARGET_SENSITIVITY} on this set",
                      "sensitivity": float((p[y == 1] >= threshold).mean()),
                      "specificity": float((p[y == 0] < threshold).mean()), "auc": auc(y, p)})
    print(json.dumps({k: bundle[k] for k in ("threshold", "combiner", "combiner_fit")}, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["train", "combine"])
    ap.add_argument("--data", type=Path, default=ROOT / "data/glaucoma")
    ap.add_argument("--mendeley", type=Path, default=ROOT / "data/mendeley/Original_Dataset")
    ap.add_argument("--no-mendeley", action="store_true", help="ablation: Chákṣu only")
    ap.add_argument("--pretrained", type=Path, default=ROOT / "data/pretrained")
    ap.add_argument("--out", type=Path, default=ROOT / "backend/models/glaucoma")
    ap.add_argument("--runs", type=Path, default=ROOT / "backend/runs/glaucoma")
    ap.add_argument("--arch", default="tf_efficientnetv2_b0")
    ap.add_argument("--weights", default="tf_efficientnetv2_b0")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--samples", type=int, default=2400, help="crops drawn per epoch")
    ap.add_argument("--tag", default="classifier")
    ap.add_argument("--version", default="glaucoma-0.1.0")
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(0)
    {"train": train, "combine": combine}[args.step](args)


if __name__ == "__main__":
    main()
