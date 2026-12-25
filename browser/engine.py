"""KoʻzNur without a server: the same pipeline, driven from a web page.

app/quality.py and app/glaucoma_geometry.py run here unchanged (Pyodide). Only
the glue around the networks is rewritten, because torch does not exist in a
browser. `run()` is a generator: it yields (network name, input array), the
caller runs that ONNX network and sends its outputs back.
browser/check_parity.py compares the results with the server's.

As on the server, DR and glaucoma are two separate functions that share
nothing, and a glaucoma failure never touches the DR result.
"""

from __future__ import annotations

import base64
import io
import math
import sys
import types

try:
    import torch  # noqa: F401
except ImportError:     # quality.py imports it, but the parts used here do not call it
    sys.modules["torch"] = types.ModuleType("torch")

import cv2
import numpy as np
from PIL import Image, ImageOps

from app import config
from app import glaucoma_geometry as geo
from app import quality as q

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DR_CUTS = [0.5, 1.5, 2.5, 3.5]


def tensor(rgb: np.ndarray) -> np.ndarray:
    return ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def png(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def area_resize(x: np.ndarray, size: int) -> np.ndarray:
    """torch interpolate(mode='area'): mean over [floor, ceil) windows."""
    n = x.shape[-1]
    w = np.zeros((size, n), np.float32)
    for i in range(size):
        a, b = i * n // size, -(-(i + 1) * n // size)
        w[i, a:b] = 1 / (b - a)
    return np.ascontiguousarray(np.einsum("ij,ncjk,lk->ncil", w, x, w, optimize=True).astype(np.float32))


# -- quality -----------------------------------------------------------------
def quality(img: Image.Image, spec: dict):
    m, score = q.measure(img), None
    if "mean_red" in m:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        k = 256 / max(rgb.shape[:2])
        small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        canvas = np.zeros((256, 256, 3), np.uint8)
        h, w = min(256, small.shape[0]), min(256, small.shape[1])
        y, x = (256 - h) // 2, (256 - w) // 2
        canvas[y:y + h, x:x + w] = small[:h, :w]
        out = yield "gate", tensor(cv2.resize(canvas, (spec["input"],) * 2, interpolation=cv2.INTER_AREA))
        score = float(sigmoid(out[0].ravel()[0]))
        q.retina_gate._spec = spec
    return q.judge(m, score)


# -- diabetic retinopathy ----------------------------------------------------
def scale_radius(src: np.ndarray, size: int = 288) -> np.ndarray:
    """Copy of model_runner._scale_radius."""
    try:
        x = src[src.shape[0] // 2, ...].sum(axis=1)
        r = int((x > x.mean() / 10).sum() // 2)
        if r < 10:
            raise ValueError("tiny radius")
        yx = src.sum(axis=2)
        ys, xs = np.nonzero(yx > yx.mean() / 10)
        yc, xc = int(round(ys.mean())), int(round(xs.mean()))
        x1, x2 = max(xc - r, 0), min(xc + r, src.shape[1] - 1)
        y1, y2 = max(yc - r, 0), min(yc + r, src.shape[0] - 1)
        return cv2.resize(src[y1:y2, x1:x2], None, fx=size / (2 * r), fy=size / (2 * r))
    except Exception:  # noqa: BLE001
        return cv2.resize(src, (size, size))


def retinopathy(img: Image.Image):
    cropped = scale_radius(np.asarray(img.convert("RGB")))
    x = tensor(np.asarray(Image.fromarray(cropped).resize((256, 256), Image.BILINEAR)))
    values, cam = [], None
    for fold in range(1, 6):
        out = yield f"dr{fold}", x
        values.append(float(out[0].ravel()[0]))
        if fold == 2:       # the fold the server draws its heatmap from
            cam = out[1].reshape(out[1].shape[-2:])
    reg = float(np.mean(values))
    grade = int(np.digitize([reg], DR_CUTS)[0])
    p = np.exp(-((np.arange(5) - reg) ** 2) / (2 * 0.7 * 0.7))
    p /= p.sum()
    unit = lambda a: (a - a.min()) / (1e-7 + (a - a.min()).max())  # noqa: E731
    cam = unit(cv2.resize(unit(cam).astype(np.float32), (256, 256)))
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    mix = 0.5 * heat.astype(np.float32) / 255 + 0.5 * cv2.resize(cropped, (256, 256)).astype(np.float32) / 255
    return {
        "grade": grade, "grade_label": config.ICDR_LABELS[grade], "referable": bool(reg >= DR_CUTS[1]),
        "confidence": round(float(p[grade]), 4), "probabilities": [round(float(v), 4) for v in p],
        "gradcam_png_base64": png(np.uint8(255 * mix / mix.max())),
        "recommendation": config.RECOMMENDATION_REFERABLE if reg >= DR_CUTS[1] else config.RECOMMENDATION_OK,
        "_value": reg,
    }


# -- glaucoma ----------------------------------------------------------------
class Ungradable(Exception):
    pass


def ungradable(reason: str, version: str) -> dict:
    return {"status": "ungradable", "reasons": [reason], "score": None, "vcdr": None,
            "overlay_png_base64": None, "model_version": version}


def _both_ways(name: str, x: np.ndarray, flip: bool):
    y = (yield name, x)[0]
    if flip:
        z = (yield name, np.ascontiguousarray(x[..., ::-1]))[0]
        y = (y + (z[..., ::-1] if z.ndim == 4 else z)) / 2
    return y


def _glaucoma(rgb: np.ndarray, b: dict):
    s = b["locator"]
    x0, y0, side = geo.retina_square(rgb)
    prob = sigmoid((yield from _both_ways("locator", tensor(geo.crop_square(rgb, x0, y0, side, s["input"])),
                                          s.get("flip_tta")))[0, 0])
    if prob.max() < s["min_peak"]:
        raise Ungradable("disc_not_found")
    box = geo.box_from_mask(prob > 0.5 * prob.max())
    if box is None or not s["min_diameter"] <= box.diameter / s["input"] <= s["max_diameter"]:
        raise Ungradable("disc_not_found")
    k = side / s["input"]
    box = geo.DiscBox(x0 + box.cx * k, y0 + box.cy * k, box.diameter * k)
    if not (0 <= box.cx < rgb.shape[1] and 0 <= box.cy < rgb.shape[0]):
        raise Ungradable("disc_not_found")
    if box.diameter < b.get("min_disc_px", 40):
        raise Ungradable("disc_too_small")

    crop = geo.crop_square(rgb, *geo.disc_square(box), geo.CROP_SIZE)
    full, s = tensor(crop), b["segmenter"]
    prob = sigmoid((yield from _both_ways("segmenter", area_resize(full, s["input"]), s.get("flip_tta")))[0])
    prob = [cv2.resize(c.astype(np.float32), (geo.CROP_SIZE,) * 2, interpolation=cv2.INTER_LINEAR) for c in prob]
    disc = geo.main_blob(prob[0] > 0.5)
    cup = geo.main_blob((prob[1] > 0.5) & disc)
    f = geo.disc_features(disc, cup)
    if f is None or prob[0].max() < s["min_peak"]:
        raise Ungradable("disc_unclear")
    rows, cols = np.flatnonzero(disc.any(axis=1)), np.flatnonzero(disc.any(axis=0))
    extent = float(max(rows[-1] - rows[0], cols[-1] - cols[0]) + 1)
    if not 0.55 <= extent * geo.CROP_DISC_DIAMETERS / geo.CROP_SIZE <= 1.6:
        raise Ungradable("disc_unclear")
    s = b["classifier"]
    f["cls_logit"] = float((yield from _both_ways("classifier", area_resize(full, s["input"]), s.get("flip_tta"))).ravel()[0])
    c = b["combiner"]
    z = c["intercept"] + sum(w * (f[n] - m) / d for n, w, m, d in zip(c["features"], c["weights"], c["means"], c["stds"]))
    score = 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))
    return {"status": "suspect" if score >= b["threshold"] else "no_signs", "reasons": [], "score": round(score, 4),
            "vcdr": round(f["vcdr"], 3), "overlay_png_base64": png(geo.draw_overlay(crop, disc, cup)),
            "model_version": b["model_version"]}


def glaucoma(img: Image.Image, bundle: dict):
    try:
        return (yield from _glaucoma(np.asarray(ImageOps.exif_transpose(img).convert("RGB")), bundle))
    except Ungradable as exc:
        return ungradable(str(exc), bundle["model_version"])
    except Exception as exc:  # noqa: BLE001 — must not affect the DR result
        print("glaucoma branch failed:", repr(exc))
        return ungradable("model_error", bundle["model_version"])


# -- the /predict contract ---------------------------------------------------
def run(raw: bytes, bundle: dict, gate: dict):
    img = Image.open(io.BytesIO(raw))
    img.load()
    reasons = yield from quality(img, gate)
    if reasons:
        return {**dict.fromkeys(("grade", "grade_label", "referable", "confidence", "probabilities",
                                 "gradcam_png_base64", "recommendation")),
                "quality": {"ok": False, "reasons": reasons}, "glaucoma": ungradable("image_quality", bundle["model_version"])}
    dr = yield from retinopathy(img)
    return {**dr, "quality": {"ok": True, "reasons": []}, "glaucoma": (yield from glaucoma(img, bundle))}
