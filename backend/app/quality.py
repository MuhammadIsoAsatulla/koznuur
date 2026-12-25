"""Input quality gate, shared by the DR and glaucoma branches.

Runs before any model. It answers one question: is this a retina photograph
that is sharp, bright and complete enough to grade? It knows nothing about
either disease and imports neither model.

`check_quality()` returns machine-readable reasons, in the order found:

  not_retina   colour, layout or vessel pattern does not fit a fundus photo
  no_colour    greyscale; both models read colour
  too_small    fewer pixels than the models can use
  too_dark     retina under-exposed
  too_bright   retina washed out
  blurred      no fine detail
  cropped      only a small part of the retina is in the frame

Two parts, because neither is enough alone (measured on real photos, see
backend/train/quality/):

  * OpenCV measurements decide light, sharpness, size and framing.
  * A small network decides "is this a retina?". Colour rules that keep the
    bluish Remidio and Bosch photos also let food and skin through.

If the network file is missing, strict colour rules take over. They reject
some good photos, which is the safe direction for a triage tool.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from PIL import Image

from . import config

logger = logging.getLogger("koznur.quality")

# All measurements are made at one working scale, so that a 20-megapixel
# photo and a 1-megapixel photo of the same eye give the same numbers.
WORK_DIAMETER = 512

MIN_SIDE_PX = 224            # original short side
MIN_FOV_AREA = 0.18          # retina area / image area
MIN_MEAN_RED = 38.0          # exposure floor (0-255)
MAX_CLIPPED = 0.35           # share of pixels blown out in red AND green
MIN_SHARPNESS = 1.0          # fine detail, contrast-normalised
MAX_SHARPNESS = 20.0         # more than this is noise or print, not tissue
FAINT_SHARPNESS = 1.4        # below this, some vessels must still be visible
MIN_VESSEL_LENGTH = 0.5      # vessel length / retina diameter
MIN_SATURATION = 0.08        # greyscale is 0; the palest real camera photos are near 0.2

# Strict colour rules, used only when the network is not available.
STRICT_RED_OVER_GREEN = 1.25
STRICT_GREEN_OVER_BLUE = 1.10
STRICT_ORDERED_FRACTION = 0.90
STRICT_VESSEL_LENGTH = 1.2
STRICT_MAX_FOV_AREA = 0.93   # a visible dark border is required


@dataclass
class QualityResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def as_response(self) -> dict:
        """The `quality` object of the /predict contract."""
        return {"ok": self.ok, "reasons": list(self.reasons)}


def field_of_view(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of the illuminated retina (largest bright region, filled)."""
    peak = cv2.GaussianBlur(rgb.max(axis=2), (0, 0), 2)
    level = max(12.0, 0.18 * float(np.percentile(peak, 95)))
    mask = (peak > level).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == largest).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    return filled.astype(bool)


def _working_scale(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resize so the retina is WORK_DIAMETER wide; return image and mask."""
    side = max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=512 / side, fy=512 / side,
                       interpolation=cv2.INTER_AREA) if side > 512 else rgb
    mask = field_of_view(small)
    if not mask.any():
        return small, mask
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    diameter = max(cols[-1] - cols[0], rows[-1] - rows[0]) + 1
    scale = WORK_DIAMETER / (diameter * max(rgb.shape[:2]) / max(small.shape[:2]))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    work = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=interp)
    return work, field_of_view(work)


def _vessel_length(green: np.ndarray, inner: np.ndarray) -> float:
    """Total length of long, thin, dark, connected lines / retina diameter.

    Vessels are ridges: dark along a line, brighter on both sides. The largest
    Hessian eigenvalue is high on such ridges and low on plain edges. Only
    components that are long for their width are counted, which drops texture.
    """
    background = cv2.GaussianBlur(green, (0, 0), 14)
    flat = green / np.maximum(background, 8.0)
    smooth = cv2.GaussianBlur(flat, (0, 0), 2.0)
    dxx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3)
    half_gap = np.sqrt(((dxx - dyy) / 2) ** 2 + dxy ** 2)
    mean = (dxx + dyy) / 2
    ridge, across = mean + half_gap, mean - half_gap
    lines = ((ridge > 0.035) & (np.abs(across) < 0.6 * ridge) & inner).astype(np.uint8)
    # Length and thickness come from the outline (holes included), so a whole
    # branching tree counts at its full length.
    contours, hierarchy = cv2.findContours(lines, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    total = 0.0
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] != -1:      # a hole, handled with its parent
            continue
        _, _, w, h = cv2.boundingRect(contour)
        if np.hypot(w, h) < 40:
            continue
        outline, area = cv2.arcLength(contour, True), cv2.contourArea(contour)
        hole = hierarchy[0][i][2]
        while hole != -1:
            outline += cv2.arcLength(contours[hole], True)
            area -= cv2.contourArea(contours[hole])
            hole = hierarchy[0][hole][0]
        if 2 * area / outline <= 10:
            total += outline / 2
    return total / WORK_DIAMETER


def _sharpness(green: np.ndarray, inner: np.ndarray) -> float:
    """Energy of fine detail relative to local brightness, in percent."""
    fine = cv2.GaussianBlur(green, (0, 0), 1.0) - cv2.GaussianBlur(green, (0, 0), 3.0)
    local = np.maximum(cv2.GaussianBlur(green, (0, 0), 14), 8.0)
    return float(100.0 * np.std((fine / local)[inner]))


def measure(pil_img: Image.Image) -> dict[str, float]:
    """All raw measurements. Kept separate so thresholds can be calibrated."""
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    out = {"short_side": float(min(rgb.shape[:2])), "fov_area": 0.0}
    if min(rgb.shape[:2]) < 32:
        return out
    work, mask = _working_scale(rgb)
    out["fov_area"] = float(mask.mean())
    if mask.sum() < 500:
        return out

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 12, 12, 12, 12, cv2.BORDER_CONSTANT)
    inner = cv2.erode(padded, k)[12:-12, 12:-12].astype(bool)
    if inner.sum() < 500:
        return out

    px = work[inner].astype(np.float32)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    green = work[:, :, 1].astype(np.float32)
    out.update(
        mean_red=float(r.mean()),
        red_over_green=float(r.mean() / max(g.mean(), 1.0)),
        green_over_blue=float(g.mean() / max(b.mean(), 1.0)),
        ordered=float(np.mean((r > g) & (g >= b))),
        clipped=float(np.mean((r > 250) & (g > 235))),
        saturation=float(np.mean((px.max(axis=1) - px.min(axis=1)) / np.maximum(px.max(axis=1), 1.0))),
        colour_spread=float(px.std(axis=0).mean()),
        vessels=_vessel_length(green, inner),
        sharpness=_sharpness(green, inner),
    )
    return out


class RetinaGate:
    """The "is this a retina?" network. Independent of both disease models."""

    def __init__(self) -> None:
        self._net = None
        self._spec: dict = {}
        self._tried = False
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._tried:
                return
            self._tried = True
            try:
                self._spec = json.loads((config.QUALITY_DIR / "retina_gate.json").read_text("utf-8"))
                self._net = torch.jit.load(str(config.QUALITY_DIR / "retina_gate.pt"),
                                           map_location="cpu").float().eval()
            except Exception:  # noqa: BLE001 — fall back to the strict rules
                self._net = None
                logger.exception("Retina gate network unavailable; using strict colour rules.")

    @property
    def is_loaded(self) -> bool:
        return self._net is not None

    def score(self, rgb: np.ndarray) -> float | None:
        """0..1, or None when the network is not available."""
        self.load()
        if self._net is None:
            return None
        size, side = self._spec["input"], max(rgb.shape[:2])
        k = 256 / side
        small = cv2.resize(rgb, None, fx=k, fy=k,
                           interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        canvas = np.zeros((256, 256, 3), np.uint8)
        h, w = min(256, small.shape[0]), min(256, small.shape[1])
        y, x = (256 - h) // 2, (256 - w) // 2
        canvas[y:y + h, x:x + w] = small[:h, :w]
        t = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        t = (t - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        batch = torch.from_numpy(t.transpose(2, 0, 1)[None].astype(np.float32))
        with self._lock, torch.inference_mode():
            return float(self._net(batch).sigmoid()[0, 0])


retina_gate = RetinaGate()


def _strict_colour(m: dict[str, float]) -> bool:
    return (m["red_over_green"] >= STRICT_RED_OVER_GREEN
            and m["green_over_blue"] >= STRICT_GREEN_OVER_BLUE
            and m["ordered"] >= STRICT_ORDERED_FRACTION
            and m["vessels"] >= STRICT_VESSEL_LENGTH
            and m["fov_area"] <= STRICT_MAX_FOV_AREA)


def judge(m: dict[str, float], retina_score: float | None = None) -> list[str]:
    """Turn measurements into rejection reasons (empty list = gradable)."""
    if "mean_red" not in m:
        return ["not_retina"]
    # Light first: a black or white frame says nothing about its subject.
    reasons: list[str] = []
    if m["mean_red"] < MIN_MEAN_RED:
        reasons.append("too_dark")
    if m["clipped"] > MAX_CLIPPED:
        reasons.append("too_bright")
    if not reasons:
        is_retina = (_strict_colour(m) if retina_score is None
                     else retina_score > retina_gate._spec.get("threshold", 0.5))
        if not is_retina or m["sharpness"] > MAX_SHARPNESS:
            # With no detail left, blur may be the only thing wrong. Say so too.
            return ["not_retina"] + (["blurred"] if m["sharpness"] < MIN_SHARPNESS else [])
        if m["saturation"] < MIN_SATURATION:
            reasons.append("no_colour")
    if m["sharpness"] < MIN_SHARPNESS or (m["sharpness"] < FAINT_SHARPNESS
                                          and m["vessels"] < MIN_VESSEL_LENGTH):
        reasons.append("blurred")
    if m["fov_area"] < MIN_FOV_AREA:
        reasons.append("cropped")
    if m["short_side"] < MIN_SIDE_PX:
        reasons.append("too_small")
    return reasons


def check_quality(pil_img: Image.Image) -> QualityResult:
    metrics = measure(pil_img)
    score = None
    if "mean_red" in metrics:
        score = retina_gate.score(np.asarray(pil_img.convert("RGB"), dtype=np.uint8))
        if score is not None:
            metrics["retina_score"] = score
    reasons = judge(metrics, score)
    return QualityResult(ok=not reasons, reasons=reasons, metrics=metrics)
