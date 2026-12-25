# KoʻzNur backend

FastAPI service. One fundus photo in, two independent results out:

1. **Diabetic retinopathy (DR):** ICDR grade 0–4, referable flag, Grad-CAM. Model: SE-ResNeXt50 5-fold ensemble, see [`REFERENCE_MODEL.md`](../REFERENCE_MODEL.md).
2. **Glaucoma suspect:** disc and cup outline, vertical cup-to-disc ratio, and `suspect` / `no_signs` / `ungradable`.

A shared quality gate runs first and turns away pictures that are not a usable retina photo.

This is **triage, never diagnosis**. The response contract is in [`ARCHITECTURE.md`](../ARCHITECTURE.md) §5 and §10.

## Run

Python 3.11 to 3.13. From the repository root:

```bash
python3 -m venv backend/.venv && source backend/.venv/bin/activate && pip install -r backend/requirements.txt
```

```bash
bash scripts/fetch_reference_model.sh
```

```bash
python backend/scripts/fetch_samples.py
```

```bash
cd frontend && npm ci && VITE_API_BASE= npm run build && cd ..
```

```bash
cd backend && uvicorn app.main:app --port 8000
```

Open <http://localhost:8000>. The second command downloads the DR weights (454 MB). The third fills the demo gallery and is optional. The gate and glaucoma weights are already in the repository.

## Test

```bash
pip install pytest httpx && cd backend && python -m pytest -q
```

To also check that real photos are accepted, set `KOZNUR_FUNDUS_DIR` to a local folder with one sub-folder per camera.

## Layout

```
app/main.py               routes; the only file that knows both models
app/quality.py            quality gate
app/model_runner.py       DR branch
app/glaucoma_runner.py    glaucoma branch
app/glaucoma_geometry.py  disc crops and measurements, shared with training
app/samples.py            demo gallery
models/aptos_winner/      DR weights (downloaded)
models/quality/           gate weights (in git)
models/glaucoma/          glaucoma weights and bundle.json (in git)
models/glaucoma_metrics.json  written by train/glaucoma/evaluate.py, never by hand
train/                    training code: DR, glaucoma/, quality/
```

## Settings

| Variable | Default | Purpose |
|---|---|---|
| `KOZNUR_GLAUCOMA` | `1` | `0` turns the glaucoma branch off; DR is unaffected |
| `KOZNUR_GLAUCOMA_DIR` | `models/glaucoma` | other glaucoma weights |
| `KOZNUR_QUALITY_DIR` | `models/quality` | other gate weights |
| `KOZNUR_CORS_ORIGINS` | none | extra origins, comma-separated |
