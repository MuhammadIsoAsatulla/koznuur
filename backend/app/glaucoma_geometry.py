"""Optic-disc geometry for the glaucoma branch.

Pure NumPy/OpenCV, no models. Training (backend/train/glaucoma) and serving
(glaucoma_runner.py) both import THIS file, so the crop a network was trained
on and the crop it is served are produced by the same code.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CROP_DISC_DIAMETERS = 2.5
CROP_SIZE = 512


@dataclass(frozen=True)
class DiscBox:
    """Disc centre and diameter, in pixels of the image it was found on."""

    cx: float
    cy: float
    diameter: float

    def scaled(self, factor: float) -> "DiscBox":
        return DiscBox(self.cx * factor, self.cy * factor, self.diameter * factor)


# ---------------------------------------------------------------------------
# Retina frame: the locator sees the retina at a fixed size, whatever the
# camera resolution or the amount of black border.
# ---------------------------------------------------------------------------
def retina_square(rgb: np.ndarray) -> tuple[int, int, int]:
    """(x0, y0, side) of a square around the lit retina, in original pixels."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 512 / max(h, w))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    peak = cv2.GaussianBlur(small.max(axis=2), (0, 0), 2)
    mask = peak > max(12.0, 0.15 * float(np.percentile(peak, 95)))
    # Ignore rows/columns with only a few lit pixels (camera text, dust).
    cols = np.flatnonzero(mask.mean(axis=0) > 0.03)
    rows = np.flatnonzero(mask.mean(axis=1) > 0.03)
    if cols.size == 0 or rows.size == 0:
        return 0, 0, max(h, w)
    x0, x1 = cols[0] / scale, (cols[-1] + 1) / scale
    y0, y1 = rows[0] / scale, (rows[-1] + 1) / scale
    side = max(x1 - x0, y1 - y0)
    return (int(round((x0 + x1 - side) / 2)), int(round((y0 + y1 - side) / 2)),
            max(8, int(round(side))))


def crop_square(img: np.ndarray, x0: int, y0: int, side: int, out: int,
                nearest: bool = False) -> np.ndarray:
    """Cut a square (black outside the image) and resize it to out x out."""
    h, w = img.shape[:2]
    pad = (max(0, -y0), max(0, y0 + side - h), max(0, -x0), max(0, x0 + side - w))
    part = img[max(0, y0):min(h, y0 + side), max(0, x0):min(w, x0 + side)]
    if any(pad):
        part = cv2.copyMakeBorder(part, *pad, cv2.BORDER_CONSTANT, value=0)
    if nearest:
        interp = cv2.INTER_NEAREST
    else:
        interp = cv2.INTER_AREA if side > out else cv2.INTER_CUBIC
    return cv2.resize(part, (out, out), interpolation=interp)


def disc_square(box: DiscBox) -> tuple[int, int, int]:
    """Crop square, CROP_DISC_DIAMETERS wide, centred on the disc."""
    side = max(8, int(round(CROP_DISC_DIAMETERS * box.diameter)))
    return int(round(box.cx - side / 2)), int(round(box.cy - side / 2)), side


# ---------------------------------------------------------------------------
# Masks -> measurements
# ---------------------------------------------------------------------------
def main_blob(mask: np.ndarray) -> np.ndarray:
    """Largest connected region with holes filled (bool)."""
    m = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    m = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    return filled.astype(bool)


def box_from_mask(mask: np.ndarray) -> DiscBox | None:
    """Centre and diameter of the largest blob; None if there is none."""
    blob = main_blob(mask)
    if not blob.any():
        return None
    rows = np.flatnonzero(blob.any(axis=1))
    cols = np.flatnonzero(blob.any(axis=0))
    height, width = rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1
    return DiscBox(cx=(cols[0] + cols[-1]) / 2, cy=(rows[0] + rows[-1]) / 2,
                   diameter=float(max(height, width)))


def _height(mask: np.ndarray) -> float:
    rows = np.flatnonzero(mask.any(axis=1))
    return float(rows[-1] - rows[0] + 1) if rows.size else 0.0


def _width(mask: np.ndarray) -> float:
    cols = np.flatnonzero(mask.any(axis=0))
    return float(cols[-1] - cols[0] + 1) if cols.size else 0.0


def disc_features(disc: np.ndarray, cup: np.ndarray) -> dict[str, float] | None:
    """Cup-to-disc ratios and rim widths. None if there is no usable disc.

    Rim widths are measured above, below and to the sides of the cup and
    divided by the disc height, so they do not depend on camera resolution.
    """
    disc = main_blob(disc)
    cup = main_blob(cup & disc)
    disc_h, disc_w = _height(disc), _width(disc)
    if disc_h < 8 or disc_w < 8:
        return None
    disc_rows = np.flatnonzero(disc.any(axis=1))
    if cup.any():
        cup_rows = np.flatnonzero(cup.any(axis=1))
        rim_top = (cup_rows[0] - disc_rows[0]) / disc_h
        rim_bottom = (disc_rows[-1] - cup_rows[-1]) / disc_h
    else:
        rim_top = rim_bottom = 0.5
    return {
        "vcdr": _height(cup) / disc_h,
        "hcdr": _width(cup) / disc_w,
        "acdr": float(cup.sum()) / float(disc.sum()),
        "rim_top": float(rim_top),
        "rim_bottom": float(rim_bottom),
        "rim_min": float(min(rim_top, rim_bottom)),
        "disc_aspect": disc_h / disc_w,
    }


# ---------------------------------------------------------------------------
# Overlay for the result card
# ---------------------------------------------------------------------------
DISC_COLOUR = (91, 155, 255)   # frontend "instrument.bright"
CUP_COLOUR = (255, 196, 61)


def draw_overlay(crop_rgb: np.ndarray, disc: np.ndarray, cup: np.ndarray) -> np.ndarray:
    """Outline of disc and cup drawn on the crop."""
    canvas = crop_rgb.copy()
    thickness = max(2, crop_rgb.shape[0] // 220)
    for mask, colour in ((disc, DISC_COLOUR), (cup, CUP_COLOUR)):
        contours, _ = cv2.findContours(main_blob(mask).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, contours, -1, colour, thickness, cv2.LINE_AA)
    return canvas
