#!/usr/bin/env python3
"""Build the no-server site as a flat folder, ready for any static host.

    cd frontend && npm run build
    python browser/export_onnx.py site
    npm install --prefix runtime pyodide@314.0.8 onnxruntime-web@1.31.1
    # numpy, pillow and opencv_python wheels from the matching Pyodide release go in wheels/
    python browser/build.py site runtime/node_modules wheels

Everything is served from one folder: no CDN, no server. Names ending in .mjs are
changed to .js because some static hosts send .mjs with a type browsers refuse.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

SPACE = """---
title: KozNur
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Research prototype. It sorts retina photos for referral: a diabetic retinopathy grade and a separate glaucoma-suspect flag.

The models run in the visitor's browser. Photos are not uploaded. It is not a diagnosis and has not been validated on local patients.

Includes Pyodide (MPL-2.0), ONNX Runtime (MIT), NumPy, Pillow and OpenCV. The retinopathy weights are a third-party MIT-licensed release: see REFERENCE_MODEL.md.
"""
WORDS = {"Server ulangan": "Modellar tayyor", "Server bilan aloqa yo‘q": "Modellar yuklanmadi",
         "Server holati tekshirilmoqda": "Modellar yuklanmoqda", "Tekshirilmoqda": "Yuklanmoqda",
         "Namuna rasmlar topilmadi.": "Bu versiyada namunalar yo‘q. O‘z suratingizni yuklang.",
         "Backend (/predict) ishlayotganini va server ulanganini tekshiring.": "Sahifani yangilab, qayta urinib ko‘ring."}


def runtime(out: Path, modules: Path, wheels: Path) -> None:
    ort, py = modules / "onnxruntime-web/dist", modules / "pyodide"
    shutil.copy(ort / "ort.wasm.min.mjs", out / "ort.js")
    shutil.copy(ort / "ort-wasm-simd-threaded.mjs", out / "ort-wasm-simd-threaded.js")
    shutil.copy(ort / "ort-wasm-simd-threaded.wasm", out)
    main = (py / "pyodide.mjs").read_text("utf-8")
    assert "pyodide.asm.mjs" in main
    (out / "pyodide-main.js").write_text(main.replace("pyodide.asm.mjs", "pyodide.asm.js"), "utf-8")
    shutil.copy(py / "pyodide.asm.mjs", out / "pyodide.asm.js")
    for name in ("pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"):
        shutil.copy(py / name, out)
    lock = json.loads((py / "pyodide-lock.json").read_text("utf-8"))["packages"]
    for name in ("numpy", "pillow", "opencv-python"):
        shutil.copy(wheels / lock[name]["file_name"], out)
    shutil.copy(ROOT / "REFERENCE_MODEL.md" if (ROOT / "REFERENCE_MODEL.md").exists() else ROOT / "backend/REFERENCE_MODEL.md", out)


def main() -> None:
    out = Path(sys.argv[1])
    runtime(out, Path(sys.argv[2]), Path(sys.argv[3]))
    models = {p.name: p.stat().st_size for p in sorted(out.glob("*.onnx"))}
    assert len(models) == 9, f"expected 9 networks in {out}, found {len(models)}"
    app = ROOT / "backend/app"
    files = {"engine.py": (HERE / "engine.py").read_text("utf-8"), "app/__init__.py": "",
             **{f"app/{n}.py": (app / f"{n}.py").read_text("utf-8") for n in ("config", "quality", "glaucoma_geometry")},
             "bundle.json": (ROOT / "backend/models/glaucoma/bundle.json").read_text("utf-8"),
             "gate.json": (ROOT / "backend/models/quality/retina_gate.json").read_text("utf-8")}
    digest = hashlib.sha256(b"".join((out / n).read_bytes() for n in models)).hexdigest()[:12]
    pack = json.dumps({"version": f"koznur-{digest}", "models": models, "files": files}, ensure_ascii=False)
    (out / "worker.js").write_text(f"const PACK = {pack}\n" + (HERE / "worker.js").read_text("utf-8"), "utf-8")

    dist = ROOT / "frontend/dist"
    page = (dist / "index.html").read_text("utf-8")
    js = (dist / re.search(r'src="/(assets/[^"]+\.js)"', page)[1]).read_text("utf-8")
    css = (dist / re.search(r'href="/(assets/[^"]+\.css)"', page)[1]).read_text("utf-8")
    for old, new in WORDS.items():
        assert old in js, old
        js = js.replace(old, new)
    page = re.sub(r"\s*<script type=\"module\".*?</script>|\s*<link rel=\"stylesheet\" crossorigin[^>]*>|\s*<link rel=\"icon\"[^>]*>", "", page)
    page = page.replace("</head>", f"<style>{css}</style></head>")
    bar = ('<div id="koznur-bar" role="status" style="background:#fff3cd;color:#4a3600;font:600 13px Inter,system-ui,sans-serif;'
           'padding:7px 16px;text-align:center">Modellar yuklanmoqda…</div>')
    shim = (HERE / "page.js").read_text("utf-8").replace("PACK_MB", str(round(sum(p.stat().st_size for p in out.iterdir()) / 1e6)))
    esc = lambda s: s.replace("</script", "<\\/script")  # noqa: E731
    page = page.replace("<body>", "<body>" + bar)
    page = page.replace("</body>", f'<script>{esc(shim)}</script><script type="module">{esc(js)}</script></body>')
    (out / "index.html").write_text(page, "utf-8")
    (out / "README.md").write_text(SPACE, "utf-8")
    total = sum(p.stat().st_size for p in out.iterdir())
    print(f"{len(list(out.iterdir()))} files, {total / 1e6:.0f} MB, no folders: {all(p.is_file() for p in out.iterdir())}")


if __name__ == "__main__":
    main()
