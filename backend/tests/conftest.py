from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

DR_RESULT = {
    "grade": 0,
    "grade_label": "No DR",
    "referable": False,
    "confidence": 0.81,
    "probabilities": [0.81, 0.15, 0.03, 0.01, 0.0],
    "gradcam_png_base64": "ZHI=",
    "recommendation": "stub",
}
GLAUCOMA_RESULT = {
    "status": "suspect",
    "reasons": [],
    "score": 0.71,
    "vcdr": 0.77,
    "overlay_png_base64": "Z2w=",
    "model_version": "glaucoma-stub",
}


class StubDR:
    device = "cpu"
    is_loaded = True

    def __init__(self):
        self.calls = 0

    def load(self):
        pass

    def predict(self, _img):
        self.calls += 1
        return dict(DR_RESULT)


class StubGlaucoma:
    is_loaded = True
    version = "glaucoma-stub"
    load_error = None

    def __init__(self):
        self.calls = 0

    def load(self):
        pass

    def ungradable(self, reason):
        return {"status": "ungradable", "reasons": [reason], "score": None, "vcdr": None,
                "overlay_png_base64": None, "model_version": self.version}

    def predict(self, _img):
        self.calls += 1
        return dict(GLAUCOMA_RESULT)


@pytest.fixture
def stubs(monkeypatch):
    from app import main

    dr, glaucoma = StubDR(), StubGlaucoma()
    monkeypatch.setattr(main, "dr_model", dr)
    monkeypatch.setattr(main, "glaucoma_model", glaucoma)
    return dr, glaucoma


@pytest.fixture
def client(stubs):
    from app import main

    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def post(client):
    def _post(img, fmt="PNG"):
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return client.post("/predict", files={"file": ("eye.png", buf.getvalue(), "image/png")})
    return _post
