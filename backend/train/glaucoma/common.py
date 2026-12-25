"""Shared pieces of the glaucoma training scripts: paths, cache, augmentation,
training loop helpers and export. Geometry comes from app/, so training and
serving cut exactly the same crops."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np
import torch

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
from app import glaucoma_geometry as geo  # noqa: E402

FRAME = 448              # cached retina frame for the locator
WIDE = 512               # cached disc neighbourhood ...
WIDE_DIAMETERS = 4.0     # ... this many disc diameters wide
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def select_device() -> torch.device:
    """Same order as finetune_aptos.py."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def read_rgb(path: Path) -> np.ndarray:
    # IMREAD_COLOR applies the EXIF rotation, like exif_transpose when serving.
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_manifest(data: Path) -> list[dict]:
    with open(data / "manifest.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"] = int(r["label"])
        r["expert_vcdr"] = float(r["expert_vcdr"]) if r["expert_vcdr"] else math.nan
    return rows


# ---------------------------------------------------------------------------
# Cache: decode each large photo once
# ---------------------------------------------------------------------------
def _cache_one(job: tuple[str, dict]) -> tuple[np.ndarray, np.ndarray]:
    data, row = Path(job[0]), job[1]
    cv2.setNumThreads(1)
    rgb = read_rgb(data / row["image"])
    disc = cv2.imread(str(data / row["disc_mask"]), 0)
    cup = cv2.imread(str(data / row["cup_mask"]), 0)
    if disc.shape != rgb.shape[:2]:
        raise SystemExit(f"{row['id']}: mask {disc.shape} does not match photo {rgb.shape}")
    sq = geo.retina_square(rgb)
    frame = np.dstack([geo.crop_square(rgb, *sq, FRAME), geo.crop_square(disc, *sq, FRAME)])
    box = geo.box_from_mask(disc > 127)
    side = int(round(WIDE_DIAMETERS * box.diameter))
    sq = (int(round(box.cx - side / 2)), int(round(box.cy - side / 2)), side)
    wide = np.dstack([geo.crop_square(a, *sq, WIDE) for a in (rgb, disc, cup)])
    return frame, wide


def load_cache(data: Path, rows: list[dict], name: str) -> dict[str, np.ndarray]:
    """{'frame': N,H,W,4  'wide': N,H,W,5} for `rows`, built once per name."""
    cache = data / "cache"
    cache.mkdir(exist_ok=True)
    ids = [r["id"] for r in rows]
    index = cache / f"{name}.json"
    paths = {k: cache / f"{name}_{k}.npy" for k in ("frame", "wide")}
    if not (index.exists() and json.loads(index.read_text()) == ids):
        t = time.time()
        with ProcessPoolExecutor(os.cpu_count()) as pool:
            out = list(pool.map(_cache_one, [(str(data), r) for r in rows], chunksize=8))
        for i, k in enumerate(("frame", "wide")):
            np.save(paths[k], np.stack([o[i] for o in out]))
        index.write_text(json.dumps(ids))
        print(f"cached {len(rows)} photos as '{name}' in {time.time() - t:.0f}s", flush=True)
    return {k: np.load(p, mmap_mode="r") for k, p in paths.items()}


# ---------------------------------------------------------------------------
# Augmentation. Strong on colour, light and sharpness: clinic cameras differ.
# ---------------------------------------------------------------------------
def photometric(rgb: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    x = rgb.astype(np.float32) / 255
    s = strength
    if rng.random() < 0.8:      # camera colour balance
        x = x * np.exp(rng.normal(0, 0.16 * s, 3)).astype(np.float32)
    if rng.random() < 0.8:      # exposure and tone curve
        x = np.clip(x, 0, None) ** np.float32(np.exp(rng.normal(0, 0.25 * s)))
        x = x * np.float32(np.exp(rng.normal(0, 0.2 * s)))
    if rng.random() < 0.5:      # contrast around the mean
        m = x.mean(axis=(0, 1), keepdims=True)
        x = (x - m) * np.float32(rng.uniform(1 - 0.35 * s, 1 + 0.35 * s)) + m
    if rng.random() < 0.3:      # saturation
        g = x.mean(axis=2, keepdims=True)
        x = g + (x - g) * np.float32(rng.uniform(1 - 0.6 * s, 1 + 0.4 * s))
    if rng.random() < 0.3:      # uneven illumination
        h, w = x.shape[:2]
        ramp = np.linspace(-1, 1, w, dtype=np.float32)[None, :] * rng.normal(0, 0.25 * s)
        ramp = ramp + np.linspace(-1, 1, h, dtype=np.float32)[:, None] * rng.normal(0, 0.25 * s)
        x = x * (1 + ramp[..., None].astype(np.float32))
    if rng.random() < 0.35:
        x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.4, 2.2 * s)))
    if rng.random() < 0.25:
        x = x + rng.normal(0, rng.uniform(0.005, 0.03 * s), x.shape).astype(np.float32)
    x = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.35:
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 90))])
        x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return x


def warp(stack: np.ndarray, out: int, scale: float, angle: float, dx: float, dy: float,
         flip: bool) -> np.ndarray:
    """Affine resample. scale = output pixels per input pixel; dx, dy in input px."""
    c = stack.shape[0] / 2
    m = cv2.getRotationMatrix2D((c + dx, c + dy), angle, scale)
    m[:, 2] += out / 2 - np.array([c + dx, c + dy])
    if flip:
        m = np.array([[-1, 0, out - 1], [0, 1, 0]], np.float64) @ np.vstack([m, [0, 0, 1]])
    interp = cv2.INTER_AREA if scale < 0.6 else cv2.INTER_LINEAR
    parts = [cv2.warpAffine(stack[..., i:i + 3], m, (out, out), flags=interp)
             for i in range(0, stack.shape[2], 3)]
    return np.dstack(parts)


def normalise(rgb: np.ndarray) -> torch.Tensor:
    x = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
class Ema:
    """Moving average of the weights; the averaged copy is what we export."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay, self.step = decay, 0
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.state[k].mul_(d).add_(v, alpha=1 - d)
            else:
                self.state[k].copy_(v)


def fit(model, loader, epochs, lr, loss_fn, device, validate, tag, lr_encoder=None):
    """AdamW + one cosine cycle + EMA. Returns the EMA state with the best score."""
    encoder = list(model.encoder.parameters()) if lr_encoder else []
    ids = {id(p) for p in encoder}
    groups = [{"params": [p for p in model.parameters() if id(p) not in ids], "lr": lr}]
    if encoder:
        groups.append({"params": encoder, "lr": lr_encoder})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (0.05 * total + 1))
                                              * (0.5 + 0.5 * math.cos(math.pi * min(1, s / total))) + 1e-3)
    ema = Ema(model)
    best, best_state, history = -math.inf, None, []
    live = {k: v.clone() for k, v in model.state_dict().items()}
    for epoch in range(epochs):
        t, losses = time.time(), []
        model.train()
        for batch in loader:
            batch = [b.to(device) for b in batch]
            loss = loss_fn(model(batch[0].to(memory_format=torch.channels_last)), *batch[1:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            ema.update(model)
            losses.append(loss.item())
        if epoch < epochs // 3 and epoch != epochs - 1 and epoch % 2:
            continue        # early epochs: validate every other one
        live = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.state)
        model.eval()
        with torch.inference_mode():
            score, info = validate(model)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "score": score, **info})
        print(f"[{tag}] epoch {epoch + 1}/{epochs} loss {np.mean(losses):.4f} "
              + " ".join(f"{k} {v:.4f}" for k, v in info.items())
              + f" ({time.time() - t:.0f}s)", flush=True)
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in ema.state.items()}
        model.load_state_dict(live)
    model.load_state_dict(best_state)
    return model.eval(), history


MAX_EXPORT_SHIFT = 0.05     # in probability, on real photos


def export(model: torch.nn.Module, size: int, path: Path, photos: torch.Tensor) -> None:
    """Self-contained TorchScript with half-precision weights.

    The server needs no training library, and the file is small enough for git.
    The file is loaded back and compared on real validation `photos`, in
    probability: logits of +-25 move by tenths through rounding alone, which
    changes no answer. Full-precision weights are saved to runs/ first, so a
    failed check never costs a training run.
    """
    model = model.cpu().eval()
    keep = _BACKEND / "runs/exports" / f"{path.stem}.pth"
    keep.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), keep)
    assert photos.shape[-1] == size, (photos.shape, size)
    with torch.inference_mode(False), torch.no_grad():
        x = photos.clone()
        want = model(x).sigmoid()
        traced = torch.jit.trace(model, x[:1], check_trace=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.jit.save(traced.half(), str(path))
        got = torch.jit.load(str(path), map_location="cpu").float().eval()(x).sigmoid()
    # 99.9% of outputs: every score of a classifier, all but a few edge pixels of a mask.
    shift = float(np.quantile((got - want).abs().numpy(), 0.999))
    if not shift <= MAX_EXPORT_SHIFT:
        raise SystemExit(f"export of {path.name} moves probabilities by {shift:.3f}; full weights in {keep}")
    print(f"exported {path.name}: {path.stat().st_size / 1e6:.1f} MB, probability shift {shift:.4f}")


def pretrained_state(folder: Path, prefix: str) -> dict:
    """ImageNet weights from timm's official GitHub releases (see README)."""
    files = sorted(folder.glob(f"{prefix}*.pth"))
    if not files:
        raise SystemExit(f"no {prefix}*.pth in {folder}; see backend/train/glaucoma/README.md")
    return torch.load(files[0], map_location="cpu", weights_only=True)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def update_bundle(folder: Path, **parts) -> dict:
    """Merge `parts` into bundle.json, the file the server reads."""
    path = folder / "bundle.json"
    bundle = json.loads(path.read_text("utf-8")) if path.exists() else {}
    bundle.update(parts)
    write_json(path, bundle)
    return bundle
