# KoʻzNur: glaucoma-suspect module

Build plan for Claude Code. Save as `docs/GLAUCOMA_BUILD_PLAN.md` in the repo.
Run one phase per session. Do not start a phase until the previous gate passes.

## 1. What we are building

One fundus photo goes in. The existing DR result comes out as before, plus a second, separate result:

| `glaucoma.status` | Shown to the user (Uzbek, to be checked by an ophthalmologist) |
|---|---|
| `suspect` | Glaukoma shubhasi. Oftalmolog koʻrigi kerak: koʻz ichi bosimi, koʻrish maydoni, OCT |
| `no_signs` | Suratda glaukoma belgilari aniqlanmadi. Bu glaukomani istisno qilmaydi |
| `ungradable` | Suratni baholab boʻlmadi. Qayta suratga oling |

Triage only. The output never says "glaucoma" as a finding, only "suspect".

Out of scope for v1: AMD, hypertensive retinopathy, OCT input, glaucoma staging, automatic use of eye pressure.

## 2. Facts measured on the current code (25 Dec 2026)

Commit `2af0a1f`, five-fold reference model, torch 2.8.0, CPU.

1. **No input check.** All-black, all-white, random noise, a plain orange square, a blank disc and a picture of a text document each returned a DR grade of 0 or 1 and "Yo'naltirish shart emas; rejali kuzatuv".
2. **Unsafe wording.** Four eyes labelled glaucoma or glaucoma suspect (two from Chákṣu, two clinically diagnosed from PAPILA) all got the same "no referral needed" from the API. The page shows "Rejali kuzatuv" (routine follow-up). The DR model is not expected to find glaucoma, but the sentence reads as if the whole eye is clear.
3. **Local install breaks.** `requirements.txt` allows `torch>=2.2`. On torch 2.16.0 the checkpoints fail to load because of their old file format. The Dockerfile pin (2.8.0) works.
4. **The DR input is too small for this task.** The DR pipeline shrinks the whole retina to 256 px, which leaves the optic disc only a few dozen pixels wide. Glaucoma needs a crop taken from the original upload.
5. **Cup-to-disc ratio alone is not enough.** In that small sample, one eye with diagnosed glaucoma has an expert vertical ratio of 0.516 and one healthy eye has 0.574. A single cutoff gets that pair wrong.

## 3. Design

```
upload (original resolution)
  -> quality gate: is it a retina? sharp and bright enough?
       fail -> DR and glaucoma both "ungradable"
  -> existing DR ensemble (unchanged)
  -> glaucoma branch
       1. find optic disc on the full image          not found -> glaucoma "ungradable"
       2. crop about 2.5 disc diameters from the ORIGINAL image, resize to 512
       3. segment disc and cup -> vertical cup-to-disc ratio, rim widths
       4. classify the same crop -> suspect score
       5. calibrated combination of 3 and 4 -> status
```

New files, following the current layout:

```
backend/app/quality.py               input gate, shared by both modules
backend/app/glaucoma_runner.py       same load() / is_loaded / predict() shape as DRModel
backend/train/glaucoma/              prepare_data.py, train_seg.py, train_cls.py, evaluate.py
backend/tests/                       does not exist yet
frontend/src/components/GlaucomaCard.jsx
```

`/predict` stays backward compatible: every existing key remains, new keys are added. On an ungradable
image the existing DR keys are `null` and `quality.ok` is `false`.

```jsonc
{
  "grade": 0, "referable": false, "...": "all existing DR keys",
  "quality": { "ok": true, "reasons": [] },
  "glaucoma": {
    "status": "suspect",
    "score": 0.71,
    "vcdr": 0.77,
    "overlay_png_base64": "...",
    "model_version": "glaucoma-0.1.0"
  }
}
```

## 4. Data

| Dataset | Content | Role | Licence |
|---|---|---|---|
| Chákṣu, doi 10.6084/m9.figshare.20123135 | 1,345 disc-centred photos, 3 cameras, 5 graders, disc and cup outlines | Train and validate | Paper is CC BY 4.0. **Confirm the licence shown on the Figshare record** |
| PAPILA, doi 10.6084/m9.figshare.14798004 | 488 photos, 244 patients: 333 healthy, 87 glaucoma, 68 suspect; clinical labels | **External test only** | Same: confirm on Figshare |
| Local clinic photos | None yet | Final validation | Needs a signed agreement and consent |

Rules:

- Split by patient. PAPILA has two eyes per patient.
- Never tune anything on PAPILA, including the threshold.
- Do not train on ORIGA, REFUGE or G1020 copies from Kaggle: that mirror is marked non-commercial.
- `pamixsun/segformer_for_optic_disc_cup_segmentation` is Apache-2.0 but was trained on REFUGE. Use it only as a comparison until a lawyer clears it.
- `madhur0770/Glaucoma-using-DL` is a useful reference for this design but has no licence file. Do not copy its code or weights.
- Do not feed PAPILA eye pressure to the model. Pressure was part of the clinical work-up behind the labels, so it would inflate the results.

## 5. Phases and prompts

### Phase 0: contract and safety fixes

```
Read ARCHITECTURE.md, docs/GLAUCOMA_BUILD_PLAN.md, backend/app/*.py and
frontend/src/components/ResultCard.jsx. Plan first, then implement:

1. Pin torch==2.8.0 and torchvision==0.23.0 in backend/requirements.txt.
2. Scope all DR wording. "Yo'naltirish shart emas" must become a statement about
   diabetic retinopathy only, in backend/app/config.py and frontend/src/lib/grades.js.
3. Add a glaucoma section to ARCHITECTURE.md with the JSON contract from section 3.
   ARCHITECTURE.md also still says EfficientNet softmax is the serving model; correct
   it to match model_runner.py.
4. Create a root CLAUDE.md: triage never diagnosis, no invented metrics, ARCHITECTURE.md
   is the contract, no patient images in git, run pytest and npm run build before done.
5. Add backend/tests with a /predict contract test that uses a stub model.
```

**Gate:** tests pass; no string on the page implies the whole eye is healthy.

### Phase 1: quality gate

```
Implement backend/app/quality.py and call it in /predict before any model runs.
It must reject non-retina images and retinas too dark, blurred or cropped to grade,
and return machine-readable reasons. Start with OpenCV checks: circular field of view,
colour distribution, sharpness, exposure, presence of vessels. Write the tests first:
black, white, noise, flat colour, blank disc, text document, a selfie-like photo must
be rejected; the real fundus photos in the local test folder must be accepted.
Report false rejections per camera. If simple checks cannot separate them, say so and
propose a small classifier instead of loosening the tests.
```

**Gate:** 100% of the unsuitable test images rejected; at most 5% of good photos wrongly rejected, counted per camera.

### Phase 2: data

```
Write backend/train/glaucoma/prepare_data.py. Input: local folders for Chaksu and
PAPILA. Output: one CSV with image path, dataset, camera, patient id, eye, label,
label source, mask paths, expert vCDR, split. Inspect the real folder structure and
annotation format before writing the parser. Fuse the five Chaksu graders by majority
vote. PAPILA is split=external_test, always. Fail loudly on a patient appearing in two
splits. Save a contact sheet of 40 images with outlines drawn so I can check them by eye.
Make sure data/ is git-ignored. Print label counts per camera.
```

**Gate:** you have looked at the contact sheet and the outlines sit on the disc and cup.

### Phase 3: segmentation

```
Write train_seg.py: (a) disc localiser on the full photo, (b) disc and cup segmentation
on the crop taken from the original image. ImageNet-pretrained encoder, MPS/CUDA/CPU
selection as in finetune_aptos.py. Augment brightness, colour, blur and JPEG quality,
because clinic cameras will differ. Report Dice for disc and cup, and mean absolute
vCDR error, on Chaksu test and on PAPILA. Save metrics JSON and the 20 worst cases.
```

**Gate:** disc found in at least 98% of gradable photos; vCDR error at most 0.08 on PAPILA. A published system reports 0.031 on its own test mix.

### Phase 4: suspect classifier and evaluation

```
Write train_cls.py and evaluate.py. Classifier input is the disc crop. Combine its score
with vCDR and rim width using logistic regression fitted on Chaksu validation only, then
calibrate. Freeze the threshold on Chaksu validation, THEN run PAPILA once.
Report AUC, sensitivity, specificity with 95% bootstrap intervals resampled by patient,
twice: glaucoma vs healthy, and glaucoma+suspect vs healthy. Add results per camera, and
baselines: vCDR cutoff alone, classifier alone. Add PPV at 1.3%, 5% and 10% prevalence.
Write backend/models/glaucoma_metrics.json only from this run. Never edit it by hand.
```

**Gate (glaucoma vs healthy on PAPILA):** AUC at least 0.80 and better than the vCDR cutoff alone. A strong published model scored 0.88 there, and 0.77 when suspects counted as positive. A result above 0.95 more likely means a leak than a breakthrough.

### Phase 5: serving and UI

```
Add glaucoma_runner.py and wire it into main.py. If the glaucoma model is missing or
fails, DR must still work and glaucoma.status must be "ungradable". /health reports both
models separately. Add GlaucomaCard.jsx next to the DR result: status, disc and cup
outline, vCDR, next step. DR and glaucoma each keep their own banner; never merge them
into one "healthy" message. Uzbek copy as in section 1. Test all three states in the
browser at phone and desktop width. Measure CPU time and memory before and after.
```

**Gate:** DR outputs are identical to before on the same images; three states checked by eye.
**Hosting:** Vercel limits the request to 4.5 MB, so large camera files need another host.

### Phase 6: local check

500 to 1,000 local photos, each graded by two ophthalmologists who do not see the model output, with pressure, visual field or OCT where available. Until this is done, no accuracy claim for Uzbek patients.

## 6. Why the threshold matters

At 1.3% prevalence, a model with 85% sensitivity and 85% specificity gives this per 1,000 people screened:

- 13 have glaucoma, 11 are caught, 2 are missed
- 148 healthy people are flagged
- about 7 in 100 flagged people actually have glaucoma

At 10% prevalence the last figure becomes about 39 in 100. So run it on people already in an eye or diabetes clinic, aged 40+, with family history or raised pressure, rather than on the general public.

## 7. Stop conditions

- No site confirms it can export a colour fundus photo: finish phases 0 and 1, then stop.
- The Phase 4 gate fails: ship the disc outline and ratio as a measuring aid for doctors, without a "suspect" label.
