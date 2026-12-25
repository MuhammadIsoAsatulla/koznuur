"""Quality gate (build plan, phase 1).

Real photographs are never committed. To run the acceptance half, point
KOZNUR_FUNDUS_DIR at a local folder with one sub-folder per camera.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

from app.quality import check_quality

from .images import fake_fundus, unsuitable

UNSUITABLE = unsuitable()


@pytest.mark.parametrize("name", sorted(UNSUITABLE))
def test_unsuitable_images_are_rejected(name):
    result = check_quality(UNSUITABLE[name])
    assert not result.ok, result.metrics
    assert result.reasons


def test_drawn_retina_is_accepted():
    result = check_quality(fake_fundus())
    assert result.ok, (result.reasons, result.metrics)


def test_dark_retina_is_rejected_with_reason():
    assert "too_dark" in check_quality(fake_fundus(brightness=0.15)).reasons


def test_blurred_retina_is_rejected_with_reason():
    assert "blurred" in check_quality(fake_fundus(blur=16)).reasons


def test_tiny_image_is_rejected():
    assert not check_quality(fake_fundus(size=120)).ok


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "CMYK"])
def test_every_colour_mode_is_handled(mode):
    check_quality(fake_fundus().convert(mode))


_REAL = os.environ.get("KOZNUR_FUNDUS_DIR")


@pytest.mark.skipif(not _REAL, reason="KOZNUR_FUNDUS_DIR not set (local photos only)")
def test_real_photos_are_accepted_per_camera():
    failures = []
    for camera in sorted(p for p in Path(_REAL).iterdir() if p.is_dir()):
        files = [p for p in camera.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"}]
        rejected = [p.name for p in files if not check_quality(Image.open(p)).ok]
        if len(rejected) > 0.05 * len(files):
            failures.append(f"{camera.name}: {len(rejected)}/{len(files)} rejected")
    assert not failures, failures
