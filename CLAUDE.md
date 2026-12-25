# KoʻzNur

Triage of fundus photos: diabetic retinopathy (DR) grade, plus a separate glaucoma-suspect flag.

- **Triage, never diagnosis.** No text may say a disease was found or ruled out, or that the eye is healthy. The glaucoma module says "suspect" at most.
- **`ARCHITECTURE.md` is the contract.** Change it in the same commit as the behaviour it describes.
- **No invented metrics.** Quote only numbers written by an evaluation script. Never edit a metrics JSON by hand.
- **No patient images in git.** `data/`, `runs/` and sample photos are ignored. Tests use drawn images.
- **Keep the two models apart.** `model_runner.py` (DR) and `glaucoma_runner.py` never import each other; only `main.py` joins them. DR outputs must not change when the glaucoma module does.
- **PAPILA is external test only.** Never train, tune or pick a threshold on it.

Before calling work done:

```bash
cd backend && python -m pytest -q
```

```bash
cd frontend && npm run build
```
