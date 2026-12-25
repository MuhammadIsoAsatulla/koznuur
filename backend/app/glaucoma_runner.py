"""KoʻzNur glaucoma-suspect branch.

Deliberately separate from model_runner.py: own weights folder, own code path,
no shared state and no import in either direction. Same load() / is_loaded /
predict() shape as DRModel, with one difference: `predict()` NEVER raises. Any
failure becomes status "ungradable", so this branch cannot take the DR result
down with it.

Pipeline (ARCHITECTURE.md §10):
  locate disc on the whole photo -> cut 2.5 disc diameters from the ORIGINAL
  pixels -> outline disc and cup -> score the same crop -> combine.

Triage only. The strongest statement this module makes is "suspect".
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import threading

import numpy as np
import torch
from PIL import Image, ImageOps

from . import config
from . import glaucoma_geometry as geo

logger = logging.getLogger("koznur.glaucoma")

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> normalised 1x3xHxW. Training uses this function too."""
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255
    return (x - _MEAN) / _STD


def combine(features: dict[str, float], model: dict) -> float:
    """Calibrated logistic regression, stored as plain numbers in bundle.json."""
    z = model["intercept"]
    for name, weight, mean, std in zip(model["features"], model["weights"],
                                       model["means"], model["stds"]):
        z += weight * (features[name] - mean) / std
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class _Ungradable(Exception):
    """Raised inside the branch when no honest answer is possible."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class GlaucomaModel:
    """Three small TorchScript networks plus a calibrated combination.

    Runs on CPU on every machine, so results do not depend on the device and
    match the published evaluation.
    """

    def __init__(self) -> None:
        self.device = "cpu"
        self._bundle: dict | None = None
        self._nets: dict[str, torch.jit.ScriptModule] = {}
        self._lock = threading.Lock()
        self.load_error: str | None = None

    # -- lifecycle ----------------------------------------------------------
    def load(self) -> None:
        if self.is_loaded:
            return
        bundle = json.loads((config.GLAUCOMA_DIR / "bundle.json").read_text("utf-8"))
        nets = {}
        for name in ("locator", "segmenter", "classifier"):
            net = torch.jit.load(str(config.GLAUCOMA_DIR / bundle[name]["file"]),
                                 map_location="cpu")
            nets[name] = net.float().eval()
        self._nets, self._bundle, self.load_error = nets, bundle, None
        logger.info("Glaucoma module %s loaded.", bundle["model_version"])

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def version(self) -> str | None:
        return self._bundle["model_version"] if self._bundle else None

    # -- public API ---------------------------------------------------------
    def ungradable(self, reason: str) -> dict:
        return {
            "status": "ungradable",
            "reasons": [reason],
            "score": None,
            "vcdr": None,
            "overlay_png_base64": None,
            "model_version": self.version,
        }

    def predict(self, pil_img: Image.Image) -> dict:
        """The `glaucoma` object of the /predict contract. Never raises."""
        if not self.is_loaded:
            return self.ungradable("model_unavailable")
        try:
            r = self.analyse(np.asarray(ImageOps.exif_transpose(pil_img).convert("RGB")))
        except _Ungradable as exc:
            return self.ungradable(exc.reason)
        except Exception:  # noqa: BLE001 — must not affect the DR result
            logger.exception("Glaucoma branch failed.")
            return self.ungradable("model_error")
        return {
            "status": "suspect" if r["score"] >= self._bundle["threshold"] else "no_signs",
            "reasons": [],
            "score": round(r["score"], 4),
            "vcdr": round(r["features"]["vcdr"], 3),
            "overlay_png_base64": _png(geo.draw_overlay(r["crop"], r["disc"], r["cup"])),
            "model_version": self.version,
        }

    # -- pipeline (evaluate.py calls analyse() directly) --------------------
    def analyse(self, rgb: np.ndarray) -> dict:
        box = self.locate(rgb)
        crop = geo.crop_square(rgb, *geo.disc_square(box), geo.CROP_SIZE)
        disc, cup, disc_peak = self.segment(crop)
        features = geo.disc_features(disc, cup)
        if features is None or disc_peak < self._bundle["segmenter"]["min_peak"]:
            raise _Ungradable("disc_unclear")
        # The disc fills 1/2.5 of the crop by construction. A very different
        # size means the two networks disagree about what the disc is.
        size = _extent(disc) * geo.CROP_DISC_DIAMETERS / geo.CROP_SIZE
        if not 0.55 <= size <= 1.6:
            raise _Ungradable("disc_unclear")
        features["cls_logit"] = self.classify(crop)
        return {"box": box, "crop": crop, "disc": disc, "cup": cup,
                "features": features,
                "score": combine(features, self._bundle["combiner"])}

    def locate(self, rgb: np.ndarray) -> geo.DiscBox:
        spec = self._bundle["locator"]
        x0, y0, side = geo.retina_square(rgb)
        frame = geo.crop_square(rgb, x0, y0, side, spec["input"])
        prob = self._run("locator", frame)[0, 0].numpy()
        if float(prob.max()) < spec["min_peak"]:
            raise _Ungradable("disc_not_found")
        box = geo.box_from_mask(prob > 0.5 * float(prob.max()))
        if box is None or not (spec["min_diameter"] <= box.diameter / spec["input"]
                               <= spec["max_diameter"]):
            raise _Ungradable("disc_not_found")
        k = side / spec["input"]
        found = geo.DiscBox(x0 + box.cx * k, y0 + box.cy * k, box.diameter * k)
        h, w = rgb.shape[:2]
        if not (0 <= found.cx < w and 0 <= found.cy < h):
            raise _Ungradable("disc_not_found")
        if found.diameter < self._bundle.get("min_disc_px", 40):
            raise _Ungradable("disc_too_small")
        return found

    def segment(self, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Disc mask, cup mask (both CROP_SIZE square) and peak disc score."""
        prob = self._run("segmenter", crop)
        prob = torch.nn.functional.interpolate(
            prob, size=(geo.CROP_SIZE, geo.CROP_SIZE), mode="bilinear",
            align_corners=False)[0].numpy()
        disc = geo.main_blob(prob[0] > 0.5)
        return disc, geo.main_blob((prob[1] > 0.5) & disc), float(prob[0].max())

    def classify(self, crop: np.ndarray) -> float:
        return float(self._run("classifier", crop, probability=False)[0, 0])

    def _run(self, name: str, rgb: np.ndarray, probability: bool = True) -> torch.Tensor:
        size = self._bundle[name]["input"]
        x = to_tensor(rgb)
        if x.shape[-1] != size:
            x = torch.nn.functional.interpolate(x, size=(size, size), mode="area"
                                                if x.shape[-1] > size else "bilinear")
        with self._lock, torch.inference_mode():
            y = self._nets[name](x)
            if self._bundle[name].get("flip_tta"):
                flipped = self._nets[name](x.flip(-1))
                y = (y + (flipped.flip(-1) if y.dim() == 4 else flipped)) / 2
        return y.sigmoid() if probability else y


def _extent(mask: np.ndarray) -> float:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return float(max(rows[-1] - rows[0], cols[-1] - cols[0]) + 1)


def _png(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# Module-level singleton used by main.py.
glaucoma_model = GlaucomaModel()
