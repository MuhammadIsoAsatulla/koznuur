#!/usr/bin/env python3
"""Build one manifest from Chákṣu and PAPILA (build plan, phase 2).

    python backend/train/glaucoma/prepare_data.py \
        --chaksu-train data/raw/Chaksu_Train.zip \
        --chaksu-test  data/raw/Chaksu_Test.zip \
        --papila       data/raw/PAPILA.zip \
        --out          data/glaucoma

Each input is the published .zip or the folder it unpacks to. (Chákṣu's masks
are ~80 GB as loose TIFFs, so reading the zip directly is the easy way.)

Output: <out>/manifest.csv, images/, masks/, contact_sheet.jpg

What the real files look like, and what is done about it
  * Chákṣu publishes a train and a test part. Bosch file names carry a patient
    number and patient P10 is in BOTH parts; all P10 photos go to test here.
  * Remidio and Forus names are only shot numbers. Both eyes of one person are
    normally shot back to back, so shots are kept in order, neighbours share a
    patient group, and validation is cut out as contiguous blocks. A buffer of
    shots next to every cut is dropped. This lowers the risk of one person
    sitting on both sides; without real IDs nobody can prove it is zero.
  * The Bosch label table lists all 145 photos in both parts; rows are matched
    by file name, never by position.
  * PAPILA is split=external_test, always.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # Chákṣu TIFFs carry harmless odd tags
import cv2  # noqa: E402
import numpy as np

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
from app import glaucoma_geometry as geo  # noqa: E402

CAMERAS = ("Bosch", "Forus", "Remidio")
IMAGE_EXT = (".jpg", ".jpeg", ".png")
VAL_BLOCKS = 5          # contiguous validation blocks per camera
VAL_FRACTION = 0.20
BUFFER = 2              # shots dropped on each side of a cut
FIELDS = ["id", "image", "dataset", "camera", "patient", "eye", "split", "label",
          "label_name", "label_source", "votes", "disc_mask", "cup_mask", "expert_vcdr"]


class Tree:
    """Read-only view of a folder or a zip with the same relative names."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.zip = zipfile.ZipFile(path) if self.path.suffix == ".zip" else None
        if self.zip:
            names = self.zip.namelist()
        else:
            names = [str(p.relative_to(self.path)) for p in self.path.rglob("*") if p.is_file()]
        self.names = sorted(n for n in names if not n.endswith("/")
                            and "__MACOSX" not in n and not Path(n).name.startswith("."))

    def read(self, name: str) -> bytes:
        return self.zip.read(name) if self.zip else (self.path / name).read_bytes()

    def image(self, name: str, flags=cv2.IMREAD_COLOR) -> np.ndarray:
        img = cv2.imdecode(np.frombuffer(self.read(name), np.uint8), flags)
        if img is None:
            raise SystemExit(f"cannot decode {self.path}:{name}")
        return img


# ---------------------------------------------------------------------------
# Chákṣu
# ---------------------------------------------------------------------------
def natural(stem: str) -> tuple:
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", stem))


def chaksu_labels(tree: Tree, camera: str) -> dict[str, tuple[int, int]]:
    """stem -> (majority label, number of graders voting 'suspect')."""
    pattern = re.compile(rf"6\.0_.*/Glaucoma_Decision_Comparison_{camera}(_majority)?\.csv$")
    tables = [n for n in tree.names if pattern.search(n)]
    if not tables:
        raise SystemExit(f"no decision table for {camera} in {tree.path}")
    votes: dict[str, int] = {}
    rows = csv.reader(io.StringIO(tree.read(sorted(tables)[-1]).decode("utf-8-sig")))
    next(rows)
    for row in rows:
        if not row or not row[0].strip():
            continue
        stem = re.sub(r"\.(jpe?g|tif|png)$", "", row[0].split("-")[0].strip(), flags=re.I)
        decisions = [c.strip().upper() for c in row[1:6]]
        if len(decisions) != 5 or not all("NORMAL" in d or "GLAUCOMA" in d for d in decisions):
            raise SystemExit(f"unexpected decision row for {stem}: {row}")
        votes[stem] = sum("GLAUCOMA" in d for d in decisions)
    return {stem: (int(v >= 3), v) for stem, v in votes.items()}


def chaksu_rows(tree: Tree, part: str) -> list[dict]:
    rows = []
    for camera in CAMERAS:
        labels = chaksu_labels(tree, camera)
        photos = [n for n in tree.names
                  if f"/1.0_Original_Fundus_Images/{camera}/" in f"/{n}" and n.lower().endswith(IMAGE_EXT)]
        masks: dict[tuple[str, str], list[str]] = defaultdict(list)
        for n in tree.names:
            m = re.search(rf"3\.0_[^/]*/Expert [1-5]/{camera}/(Disc|Cup)/([^/]+)\.\w+$", n)
            if m:
                masks[m[2], m[1]].append(n)
        for n in photos:
            stem = Path(n).stem
            if stem not in labels:
                raise SystemExit(f"{camera}/{stem}: photo has no label row")
            label, votes = labels[stem]
            rows.append({
                "id": f"chaksu_{camera}_{stem}", "_photo": n, "_part": part, "_stem": stem,
                "_disc": masks[stem, "Disc"], "_cup": masks[stem, "Cup"],
                "dataset": "chaksu", "camera": camera, "eye": "", "label": label,
                "label_name": "suspect" if label else "normal",
                "label_source": "majority of 5 ophthalmologists, photo only", "votes": votes,
            })
    return rows


def split_chaksu(rows: list[dict]) -> list[dict]:
    """Patient groups plus train / val / test. Returns the rows that are kept."""
    kept = []
    for camera in CAMERAS:
        group = sorted((r for r in rows if r["camera"] == camera),
                       key=lambda r: (r["_part"] == "test", natural(r["_stem"])))
        order = {id(r): i for i, r in enumerate(group)}
        for r in group:
            m = re.match(r"P(\d+)_Image\d+$", r["_stem"])
            r["patient"] = f"chaksu_{camera}_" + (f"P{m[1]}" if m else f"pair{order[id(r)] // 2}")
        in_test = {r["patient"] for r in group if r["_part"] == "test"}
        for r in group:
            r["split"] = "test" if r["_part"] == "test" or r["patient"] in in_test else "train"

        train = [r for r in group if r["split"] == "train"]
        block, length = len(train) / VAL_BLOCKS, len(train) / VAL_BLOCKS * VAL_FRACTION
        for b in range(VAL_BLOCKS):
            lo = int(b * block + (block - length) / 2)
            wanted = {r["patient"] for r in train[lo:lo + int(round(length))]}
            for r in train:
                if r["patient"] in wanted:
                    r["split"] = "val"
        numbered = [r for r in group if "_P" not in r["patient"]]
        drop = set()
        for a, b in zip(range(len(numbered)), range(1, len(numbered))):
            if numbered[a]["split"] != numbered[b]["split"]:
                # Drop training shots where possible; they are the plentiful ones.
                side = range(a, a - BUFFER, -1) if numbered[a]["split"] == "train" else range(b, b + BUFFER)
                drop |= {id(numbered[i]) for i in side if 0 <= i < len(numbered)}
        kept += [r for r in group if id(r) not in drop]
        print(f"  {camera}: {len(group)} photos, {len(drop)} dropped next to a split boundary")
    return kept


# ---------------------------------------------------------------------------
# PAPILA
# ---------------------------------------------------------------------------
def papila_rows(tree: Tree) -> list[dict]:
    import pandas as pd

    names = {Path(n).name: n for n in tree.names}
    rows = []
    for eye in ("OD", "OS"):
        table = next(n for n in tree.names if n.endswith(f"ClinicalData/patient_data_{eye.lower()}.xlsx"))
        frame = pd.read_excel(io.BytesIO(tree.read(table)), header=None)
        frame = frame[frame[0].astype(str).str.fullmatch(r"#\d+")]
        for pid, diagnosis in zip(frame[0], frame[3]):
            number, code = pid.lstrip("#"), int(diagnosis)
            photo = f"RET{number}{eye}.jpg"
            if photo not in names:
                raise SystemExit(f"PAPILA photo missing: {photo}")
            contours = {part: [names[c] for e in (1, 2)
                               if (c := f"RET{number}{eye}_{part}_exp{e}.txt") in names]
                        for part in ("disc", "cup")}
            # Dataset paper: 0 = healthy, 1 = glaucoma, 2 = suspect.
            rows.append({
                "id": f"papila_{number}{eye}", "_photo": names[photo],
                "_disc": contours["disc"], "_cup": contours["cup"],
                "dataset": "papila", "camera": "Topcon", "eye": eye,
                "patient": f"papila_{number}", "split": "external_test",
                "label": code, "label_name": ("healthy", "glaucoma", "suspect")[code],
                "label_source": "clinical work-up", "votes": "",
            })
    return rows


# ---------------------------------------------------------------------------
# Mask fusion
# ---------------------------------------------------------------------------
def _signed_distance(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)


_TREES: dict[str, Tree] = {}


def _tree(path: str) -> Tree:
    if path not in _TREES:
        _TREES[path] = Tree(Path(path))
    return _TREES[path]


def _vcdr(disc: np.ndarray, cup: np.ndarray) -> float | None:
    f = geo.disc_features(disc, cup)
    return f["vcdr"] if f else None


def fuse(job: tuple[str, str, dict]) -> dict:
    """Write photo and fused masks for one row; return the manifest row."""
    source, out, row = job
    cv2.setNumThreads(1)
    tree, out = _tree(source), Path(out)
    image_path = out / "images" / f"{row['id']}{Path(row['_photo']).suffix.lower()}"
    raw = tree.read(row["_photo"])
    if not image_path.exists():
        image_path.write_bytes(raw)
    h, w = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).shape[:2]

    masks = {}
    if row["dataset"] == "chaksu":
        for part in ("disc", "cup"):
            votes = np.zeros((h, w), np.uint8)
            for name in row[f"_{part}"]:
                m = tree.image(name, cv2.IMREAD_GRAYSCALE)
                if m.shape != (h, w):
                    return {**row, "_error": f"mask size {m.shape} differs from photo {(h, w)}: {name}"}
                votes += m > 127
            need = len(row[f"_{part}"]) // 2 + 1
            masks[part] = geo.main_blob(votes >= need) if len(row[f"_{part}"]) >= 3 else None
        ratio = None if masks["disc"] is None or masks["cup"] is None else _vcdr(masks["disc"], masks["cup"])
    else:
        per_expert = {}
        for part in ("disc", "cup"):
            per_expert[part] = []
            for name in row[f"_{part}"]:
                points = np.loadtxt(io.BytesIO(tree.read(name)))
                m = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m, [np.round(points).astype(np.int32)], 1)
                per_expert[part].append(m.astype(bool))
            m = per_expert[part]
            masks[part] = (sum(map(_signed_distance, m)) > 0) if m else None
        ratios = [r for d, c in zip(per_expert["disc"], per_expert["cup"]) if (r := _vcdr(d, c)) is not None]
        ratio = float(np.mean(ratios)) if ratios else None

    for part in ("disc", "cup"):
        row[f"{part}_mask"] = ""
        if masks[part] is not None and masks[part].any():
            path = out / "masks" / f"{row['id']}_{part}.png"
            cv2.imwrite(str(path), masks[part].astype(np.uint8) * 255)
            row[f"{part}_mask"] = str(path.relative_to(out))
    row["image"] = str(image_path.relative_to(out))
    row["expert_vcdr"] = "" if ratio is None else round(ratio, 4)
    return row


# ---------------------------------------------------------------------------
# Checks and contact sheet
# ---------------------------------------------------------------------------
def check_no_patient_overlap(rows: list[dict]) -> None:
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        seen[r["patient"]].add(r["split"])
    bad = {p: s for p, s in seen.items() if len(s) > 1}
    if bad:
        raise SystemExit(f"LEAK: {len(bad)} patients in more than one split, e.g. {list(bad.items())[:5]}")
    if any(r["split"] != "external_test" for r in rows if r["dataset"] == "papila"):
        raise SystemExit("LEAK: PAPILA must be external_test only")


def contact_sheet(rows: list[dict], out: Path, n: int = 40) -> Path:
    rng = np.random.default_rng(0)
    usable = [r for r in rows if r["disc_mask"] and r["cup_mask"]]
    per = {c: [r for r in usable if r["camera"] == c] for c in (*CAMERAS, "Topcon")}
    picks = [r for c in per for r in rng.choice(per[c], n // len(per), replace=False)]
    tiles = []
    for r in picks:
        rgb = cv2.cvtColor(cv2.imread(str(out / r["image"])), cv2.COLOR_BGR2RGB)
        disc = cv2.imread(str(out / r["disc_mask"]), 0) > 127
        cup = cv2.imread(str(out / r["cup_mask"]), 0) > 127
        sq = geo.disc_square(geo.box_from_mask(disc))
        tile = geo.draw_overlay(geo.crop_square(rgb, *sq, 300),
                                geo.crop_square(disc.astype(np.uint8), *sq, 300, nearest=True) > 0,
                                geo.crop_square(cup.astype(np.uint8), *sq, 300, nearest=True) > 0)
        text = f"{r['id'].split('_', 1)[1]} {r['label_name']} {r['expert_vcdr']}"
        cv2.putText(tile, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    path = out / "contact_sheet.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chaksu-train", type=Path, required=True)
    ap.add_argument("--chaksu-test", type=Path, required=True)
    ap.add_argument("--papila", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    for d in ("images", "masks"):
        (args.out / d).mkdir(parents=True, exist_ok=True)

    train, test = Tree(args.chaksu_train), Tree(args.chaksu_test)
    chaksu = split_chaksu(chaksu_rows(train, "train") + chaksu_rows(test, "test"))
    papila = papila_rows(Tree(args.papila))
    source = {"train": args.chaksu_train, "test": args.chaksu_test}
    jobs = [(str(source[r["_part"]]), str(args.out), r) for r in chaksu]
    jobs += [(str(args.papila), str(args.out), r) for r in papila]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(fuse, jobs, chunksize=4))

    for r in [r for r in rows if "_error" in r]:
        print("  SKIPPED", r["id"], r["_error"])
    rows = [r for r in rows if "_error" not in r]
    check_no_patient_overlap(rows)
    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} photos -> {args.out / 'manifest.csv'}")
    counts = Counter((r["dataset"], r["camera"], r["split"], r["label_name"]) for r in rows)
    for key, n in sorted(counts.items()):
        print("  " + " / ".join(key) + f": {n}")
    print("  without both masks:", sum(not (r["disc_mask"] and r["cup_mask"]) for r in rows))
    print("  contact sheet:", contact_sheet(rows, args.out))


if __name__ == "__main__":
    main()
