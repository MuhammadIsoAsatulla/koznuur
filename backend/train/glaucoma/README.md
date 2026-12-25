# Glaucoma-suspect module: training

Separate from the DR training in `backend/train/`. Contract: `ARCHITECTURE.md` §10. Plan: `docs/GLAUCOMA_BUILD_PLAN.md`.

## Data (kept in `data/`, never in git)

| Set | Used for | Source | Licence |
|---|---|---|---|
| Chákṣu, 1,345 photos | training, validation, internal test | [Figshare 20123135](https://doi.org/10.6084/m9.figshare.20123135) | **Unconfirmed.** The paper is CC BY 4.0, but the Figshare record's licence field was empty when checked on 25 Dec 2026 |
| PAPILA, 488 photos | external test only | [Figshare 14798004](https://doi.org/10.6084/m9.figshare.14798004) | **Unconfirmed**, same reason |
| Mendeley fundus set, 1,349 glaucoma and 1,024 healthy | classifier training | [10.17632/s9bfhswzjb.1](https://data.mendeley.com/datasets/s9bfhswzjb/1), copy at Hugging Face `DoB24/fundus-10class-augmented` | CC BY 4.0, as stated on that copy |
| timm ImageNet weights | starting point | [timm releases](https://github.com/huggingface/pytorch-image-models/releases) | check per file |

Ask the Chákṣu and PAPILA authors to confirm the licence before any use beyond research.

Looked at and not used: `Nj-1111/Glaucoma_Dataset` says CC BY 4.0, but its file names show repackaged EyePACS/AIROGS photos.

## Steps

```bash
pip install -r backend/requirements.txt -r backend/train/requirements.txt
```

```bash
python backend/train/glaucoma/prepare_data.py --chaksu-train data/raw/Chaksu_Train.zip --chaksu-test data/raw/Chaksu_Test.zip --papila data/raw/PAPILA.zip --out data/glaucoma
```

```bash
python backend/train/glaucoma/find_same_eyes.py
```

Chákṣu gives returning patients a new number. This step matches vessels, merges those patients and takes them out of validation and test (split `excluded`). Skipping it puts the same eye on both sides.

Look at `data/glaucoma/contact_sheet.jpg` before going on. Then, in this order:

```bash
python backend/train/glaucoma/train_seg.py locator
```

```bash
python backend/train/glaucoma/train_seg.py segmenter
```

```bash
python backend/train/glaucoma/train_cls.py train
```

```bash
python backend/train/glaucoma/train_cls.py combine
```

```bash
python backend/train/glaucoma/evaluate.py --papila
```

The last command opens the external test set and writes `backend/models/glaucoma_metrics.json`. Run it once per finished model. In version 0.1.0 the first training run came before `find_same_eyes.py` existed; that step changed no training photo, so only `combine` was run again. Without `--papila` it scores the Chákṣu test set only.

The shared quality gate is trained and measured in `backend/train/quality/`.
