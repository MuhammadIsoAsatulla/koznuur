#!/usr/bin/env python3
"""Pack the real page and recorded results of the real models into one HTML file.

    (server running on :8000, frontend built)
    python backend/scripts/build_offline_demo.py out.html

For showing the product without a server. Results are what /predict returned
for the gallery photos. A banner says they are recorded, and a new upload gets
an error, never an invented result. The file contains photos: do not commit it.
"""
import base64
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = "http://127.0.0.1:8000"

SHIM = """
(() => {
  const D = JSON.parse(document.getElementById('recorded').textContent), real = window.fetch.bind(window)
  const json = (b, s = 200) => new Response(JSON.stringify(b), { status: s, headers: { 'content-type': 'application/json' } })
  window.fetch = async (u, o) => {
    u = String(u.url || u)
    if (u.startsWith('data:')) return new Response(new Blob([Uint8Array.from(atob(u.split(',')[1]), c => c.charCodeAt(0))], { type: 'image/jpeg' }))
    if (u.endsWith('/health')) return json({ model_loaded: true })
    if (u.endsWith('/samples')) return json({ samples: D.samples })
    if (u.endsWith('/predict')) {
      const r = D.results[o.body.get('file').size]
      await new Promise(f => setTimeout(f, 500))
      return r ? json(r) : json({ detail: 'Bu oflayn namoyish. Yangi suratni baholash uchun server kerak. Namuna suratlardan birini tanlang.' }, 503)
    }
    return real(u, o)
  }
})()
"""


def get(path: str, data: bytes | None = None, headers: dict | None = None) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(API + path, data, headers or {})).read()


def main() -> None:
    dist = ROOT / "frontend/dist"
    page = (dist / "index.html").read_text("utf-8")
    listed = json.loads(get("/samples"))
    listed = listed if isinstance(listed, list) else listed.get("samples") or listed.get("items")
    samples, results = [], {}
    for s in listed:
        photo = get(s["url"]) if s["url"].startswith("/") else get("/" + s["url"])
        body = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\nContent-Type: image/jpeg\r\n\r\n' + photo + b"\r\n--x--\r\n"
        r = json.loads(get("/predict", body, {"Content-Type": "multipart/form-data; boundary=x"}))
        assert len(photo) not in results
        results[len(photo)] = r
        samples.append({**s, "url": "data:image/jpeg;base64," + base64.b64encode(photo).decode()})
        print(s.get("name") or s.get("id"), "| DR", r["grade"], "|", r["glaucoma"]["status"], r["glaucoma"]["vcdr"])
    js = (dist / re.search(r'src="/(assets/[^"]+\.js)"', page)[1]).read_text("utf-8").replace("</script", "<\\/script")
    css = (dist / re.search(r'href="/(assets/[^"]+\.css)"', page)[1]).read_text("utf-8")
    recorded = json.dumps({"samples": samples, "results": results}, ensure_ascii=False).replace("<", "\\u003c")
    page = re.sub(r"\s*<script type=\"module\".*?</script>|\s*<link rel=\"stylesheet\" crossorigin[^>]*>|\s*<link rel=\"icon\"[^>]*>", "", page)
    page = page.replace("</head>", f"<style>{css}</style></head>")
    note = ('<div style="background:#fff3cd;color:#4a3600;font:600 13px Inter,system-ui,sans-serif;padding:7px 16px;text-align:center">'
            "Oflayn namoyish: haqiqiy modellarning oldindan yozib olingan natijalari. Tadqiqot prototipi, tashxis emas.</div>")
    page = page.replace("<body>", "<body>" + note)
    page = page.replace("</body>", f'<script id="recorded" type="application/json">{recorded}</script>'
                                   f'<script>{SHIM}</script><script type="module">{js}</script></body>')
    Path(sys.argv[1]).write_text(page, "utf-8")
    print(f"{sys.argv[1]}: {len(page) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
