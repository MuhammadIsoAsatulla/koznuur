#!/usr/bin/env python3
"""Compare the browser engine with the server on the same photos.

    python browser/check_parity.py <folder with *.onnx> <photo> [<photo> ...]
"""
import base64
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "browser")]


def init(nets):
    global SERVER, DR, NETS, BUNDLE, GATE
    import onnxruntime as ort
    import torch
    torch.set_num_threads(1)
    from app.glaucoma_runner import glaucoma_model
    from app.model_runner import dr_model
    dr_model.load(); glaucoma_model.load()
    DR, SERVER = dr_model, glaucoma_model
    o = ort.SessionOptions(); o.intra_op_num_threads = 1
    NETS = {p.stem: ort.InferenceSession(str(p), o) for p in Path(nets).glob("*.onnx")}
    BUNDLE = json.loads((ROOT / "backend/models/glaucoma/bundle.json").read_text("utf-8"))
    GATE = json.loads((ROOT / "backend/models/quality/retina_gate.json").read_text("utf-8"))


def one(path):
    import engine
    import numpy as np
    from PIL import Image
    from app.quality import check_quality
    raw = Path(path).read_bytes()
    img = Image.open(io.BytesIO(raw)); img.load()
    ok = check_quality(img)
    want = {"quality": ok.as_response(), "glaucoma": SERVER.predict(img) if ok.ok else {"status": "ungradable"},
            **(DR.predict(img) if ok.ok else {"grade": None})}
    gen, reply = engine.run(raw, BUNDLE, GATE), None
    while True:
        try:
            name, x = gen.send(reply)
        except StopIteration as stop:
            got = stop.value
            break
        reply = NETS[name].run(None, {"x": x})
    px = lambda b: np.asarray(Image.open(io.BytesIO(base64.b64decode(b)))).astype(float)  # noqa: E731
    r = {"name": Path(path).name, "quality": got["quality"] == want["quality"], "grade": got["grade"] == want["grade"],
         "status": got["glaucoma"]["status"] == want["glaucoma"]["status"], "graded": ok.ok, "pair": (want["grade"], got["grade"])}
    if ok.ok:
        r["referable"] = got["referable"] == want["referable"]
        r["prob"] = max(abs(a - b) for a, b in zip(got["probabilities"], want["probabilities"]))
        r["value"] = got["_value"]
        r["heat"] = float(np.abs(px(got["gradcam_png_base64"]) - px(want["gradcam_png_base64"])).mean())
        if got["glaucoma"]["score"] is not None and want["glaucoma"]["score"] is not None:
            r["score"] = abs(got["glaucoma"]["score"] - want["glaucoma"]["score"])
            r["vcdr"] = abs(got["glaucoma"]["vcdr"] - want["glaucoma"]["vcdr"])
    return r


if __name__ == "__main__":
    with ProcessPoolExecutor(3, initializer=init, initargs=(sys.argv[1],)) as pool:
        rows = list(pool.map(one, sys.argv[2:], chunksize=4))
    print(len(rows), "photos,", sum(r["graded"] for r in rows), "passed the quality gate on the server")
    for key in ("quality", "grade", "referable", "status"):
        has = [r for r in rows if key in r]
        bad = [(r["name"], r["pair"], round(r.get("value", 0), 3)) for r in has if not r[key]]
        print(f"  same {key}: {len(has) - len(bad)}/{len(has)}", bad[:6])
    for key in ("prob", "heat", "score", "vcdr"):
        v = [r[key] for r in rows if key in r]
        print(f"  {key} difference: mean {sum(v) / len(v):.4f}, largest {max(v):.4f}")
