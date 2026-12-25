"""Drawn test images. No patient photographs live in this repository."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw


def fake_fundus(size: int = 900, brightness: float = 1.0, blur: float = 0.0,
                vessels: bool = True, disc: bool = True) -> Image.Image:
    """A cartoon retina: lit circle, optic disc and branching vessels."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c, radius = size / 2, size * 0.47
    r = np.hypot(xx - c, yy - c) / radius
    img = np.stack([185 - 45 * r, 92 - 26 * r, 48 - 14 * r], axis=2)
    dx, dy = c + 0.28 * size, c
    if disc:
        d = np.hypot(xx - dx, yy - dy)[..., None]
        for radius_px, colour in ((0.075 * size, (238, 178, 112)), (0.035 * size, (250, 224, 176))):
            w = 1 / (1 + np.exp(np.clip((d - radius_px) / (0.004 * size), -50, 50)))
            img = img * (1 - w) + np.array(colour, np.float32) * w
    if vessels:
        layer = np.zeros((size, size), np.uint8)
        for i in range(12):
            angle, x, y = 2 * np.pi * i / 12 + 0.2, dx, dy
            for step in range(70):
                angle += float(rng.normal(0, 0.09))
                nx, ny = x + np.cos(angle) * size / 75, y + np.sin(angle) * size / 75
                width = max(2, int(size / 110 * (1 - step / 90)))
                cv2.line(layer, (int(x), int(y)), (int(nx), int(ny)), 255, width)
                x, y = nx, ny
        w = cv2.GaussianBlur(layer, (0, 0), size / 900).astype(np.float32)[..., None] / 255
        img = img * (1 - w) + np.array([112, 34, 22], np.float32) * w
    img += rng.normal(0, 2.5, img.shape)
    img[r > 1] = 0
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return Image.fromarray(np.clip(img * brightness, 0, 255).astype(np.uint8))


def text_document() -> Image.Image:
    img = Image.new("RGB", (900, 1200), "white")
    draw = ImageDraw.Draw(img)
    for row in range(40):
        draw.text((60, 50 + row * 27), "Bemor kartasi: natija va izohlar 12345 " * 3, fill=(20, 20, 20))
    return img


def warm_text_document() -> Image.Image:
    """The same page photographed under orange light."""
    page = np.asarray(text_document()).astype(np.float32)
    return Image.fromarray((page * np.array([0.92, 0.6, 0.35])).astype(np.uint8))


def selfie_like() -> Image.Image:
    """Skin-coloured oval with eyes, mouth and hair in front of a wall."""
    img = np.full((1000, 800, 3), (176, 186, 190), np.float32)
    cv2.ellipse(img, (400, 330), (270, 300), 0, 0, 360, (52, 36, 28), -1)
    cv2.ellipse(img, (400, 480), (225, 300), 0, 0, 360, (214, 158, 126), -1)
    cv2.rectangle(img, (170, 830), (630, 1000), (60, 80, 140), -1)
    for x in (310, 490):
        cv2.ellipse(img, (x, 430), (42, 20), 0, 0, 360, (240, 238, 235), -1)
        cv2.circle(img, (x, 430), 17, (60, 40, 30), -1)
        cv2.ellipse(img, (x, 380), (55, 14), 0, 180, 360, (60, 42, 34), 8)
    cv2.ellipse(img, (400, 630), (75, 26), 0, 0, 360, (170, 70, 70), -1)
    cv2.line(img, (400, 450), (385, 550), (180, 126, 100), 6)
    img = cv2.GaussianBlur(img, (0, 0), 3) + np.random.default_rng(1).normal(0, 4, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def blank_disc() -> Image.Image:
    img = Image.new("RGB", (800, 800), "black")
    ImageDraw.Draw(img).ellipse((40, 40, 760, 760), fill=(190, 95, 45))
    return img


def unsuitable() -> dict[str, Image.Image]:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (800, 800, 3), dtype=np.uint8)
    warm = (noise * np.array([0.9, 0.5, 0.25])).astype(np.uint8)
    return {
        "black": Image.new("RGB", (800, 800), "black"),
        "white": Image.new("RGB", (800, 800), "white"),
        "noise": Image.fromarray(noise),
        "warm_noise": Image.fromarray(warm),
        "flat_orange": Image.new("RGB", (800, 800), (200, 100, 40)),
        "blank_disc": blank_disc(),
        "text_document": text_document(),
        "warm_text_document": warm_text_document(),
        "selfie_like": selfie_like(),
        "no_vessels": fake_fundus(vessels=False),
        "grey_fundus": fake_fundus().convert("L").convert("RGB"),
    }
