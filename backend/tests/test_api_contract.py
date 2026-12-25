"""/predict contract: ARCHITECTURE.md §5 (DR keys) and §10 (new keys)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from app import config, main
from app.glaucoma_runner import GlaucomaModel

from .conftest import DR_RESULT, GLAUCOMA_RESULT
from .images import fake_fundus, unsuitable

APP = Path(main.__file__).parent


def test_good_photo_keeps_every_dr_key_and_adds_two(post):
    body = post(fake_fundus()).json()
    assert {k: body[k] for k in DR_RESULT} == DR_RESULT
    assert set(body) == set(DR_RESULT) | {"quality", "glaucoma"}
    assert body["quality"] == {"ok": True, "reasons": []}
    assert body["glaucoma"] == GLAUCOMA_RESULT


@pytest.mark.parametrize("name", ["black", "white", "noise", "text_document"])
def test_unsuitable_photo_reaches_no_model(post, stubs, name):
    body = post(unsuitable()[name]).json()
    assert all(body[k] is None for k in DR_RESULT)
    assert body["quality"]["ok"] is False and body["quality"]["reasons"]
    assert body["glaucoma"]["status"] == "ungradable"
    assert [s.calls for s in stubs] == [0, 0]


def test_missing_glaucoma_model_leaves_dr_untouched(post, monkeypatch):
    monkeypatch.setattr(main, "glaucoma_model", GlaucomaModel())  # never loaded
    r = post(fake_fundus())
    assert r.status_code == 200
    body = r.json()
    assert {k: body[k] for k in DR_RESULT} == DR_RESULT
    assert body["glaucoma"]["status"] == "ungradable"
    assert body["glaucoma"]["reasons"] == ["model_unavailable"]


def test_crashing_glaucoma_model_leaves_dr_untouched(post, monkeypatch):
    broken = GlaucomaModel()
    broken._bundle = {"model_version": "broken"}  # loaded, but every lookup fails
    monkeypatch.setattr(main, "glaucoma_model", broken)
    body = post(fake_fundus()).json()
    assert {k: body[k] for k in DR_RESULT} == DR_RESULT
    assert body["glaucoma"]["reasons"] == ["model_error"]


def test_health_reports_both_models_separately(client, monkeypatch):
    monkeypatch.setattr(main, "glaucoma_model", GlaucomaModel())
    body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert body["glaucoma"]["model_loaded"] is False


def _imports(module: str) -> set[str]:
    tree = ast.parse((APP / f"{module}.py").read_text("utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names |= {node.module or ""} | {a.name for a in node.names}
        elif isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
    return names


def test_branches_do_not_import_each_other():
    glaucoma = {"glaucoma_runner", "glaucoma_geometry", "glaucoma_model"}
    dr = {"model_runner", "dr_model", "preprocessing"}
    assert not _imports("model_runner") & glaucoma
    assert not _imports("glaucoma_runner") & dr
    assert not _imports("glaucoma_geometry") & dr
    assert not _imports("quality") & (dr | glaucoma)


def test_dr_wording_never_clears_the_whole_eye():
    text = config.RECOMMENDATION_OK.lower()
    assert "diabetik retinopatiya" in text
    assert "istisno qilmaydi" in text
