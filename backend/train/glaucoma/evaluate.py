#!/usr/bin/env python3
"""Score the finished glaucoma module (build plan, phases 3 and 4).

    python backend/train/glaucoma/evaluate.py              # Chákṣu test only
    python backend/train/glaucoma/evaluate.py --papila     # + the external test

Every photo goes through the code that serves requests: the quality gate, then
GlaucomaModel.analyse(). Nothing is fitted or chosen here. Thresholds were
frozen on Chákṣu val by `train_cls.py combine`.

PAPILA is meant to be opened once per model. Each opening is appended to
papila_log.jsonl with the bundle's fingerprint, and the count goes into the
metrics file, so repeated peeking cannot stay invisible.

--papila writes backend/models/glaucoma_metrics.json. Never edit it by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

from common import geo, read_manifest, read_rgb, write_json

ROOT = Path(__file__).resolve().parents[3]
N_BOOT = 2000


# ---------------------------------------------------------------------------
# The serving pipeline, photo by photo
# ---------------------------------------------------------------------------
_MODEL = None


def _init(folder: str) -> None:
    global _MODEL
    os.environ["KOZNUR_GLAUCOMA_DIR"] = folder
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from app import config
    from app.glaucoma_runner import GlaucomaModel
    config.GLAUCOMA_DIR = Path(folder)
    _MODEL = GlaucomaModel()
    _MODEL.load()


def _run_one(job: tuple[str, dict]) -> dict:
    from PIL import Image

    from app.glaucoma_runner import _Ungradable
    from app.quality import check_quality

    data, row = Path(job[0]), job[1]
    rgb = read_rgb(data / row["image"])
    out = {"id": row["id"], "quality": check_quality(Image.fromarray(rgb)).reasons}
    try:
        r = _MODEL.analyse(rgb)
    except _Ungradable as exc:
        return {**out, "ok": False, "reason": exc.reason}
    disc = cv2.imread(str(data / row["disc_mask"]), 0)
    cup = cv2.imread(str(data / row["cup_mask"]), 0)
    truth = geo.box_from_mask(disc > 127)
    sq = geo.disc_square(r["box"])
    disc = geo.crop_square(disc, *sq, geo.CROP_SIZE) > 127
    cup = geo.crop_square(cup, *sq, geo.CROP_SIZE) > 127
    offset = np.hypot(r["box"].cx - truth.cx, r["box"].cy - truth.cy) / truth.diameter
    dice = lambda a, b: float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))  # noqa: E731
    return {**out, "ok": True, "score": r["score"], "features": r["features"],
            "centre_error": float(offset), "dice_disc": dice(r["disc"], disc), "dice_cup": dice(r["cup"], cup)}


def run_pipeline(data: Path, rows: list[dict], folder: Path, workers: int | None = None) -> list[dict]:
    with ProcessPoolExecutor(workers or os.cpu_count(), initializer=_init, initargs=(str(folder),)) as pool:
        return list(pool.map(_run_one, [(str(data), r) for r in rows], chunksize=4))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank AUC with ties. NaN when one class is missing."""
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def with_interval(fn, patients: np.ndarray, *arrays) -> dict:
    """Point value and 95% interval, resampling whole patients."""
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    draws = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        draws.append(fn(*[a[idx] for a in arrays]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"value": round(float(fn(*arrays)), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def ppv(sens: float, spec: float, prevalence: float) -> float:
    hit, false = sens * prevalence, (1 - spec) * (1 - prevalence)
    return hit / (hit + false) if hit + false else float("nan")


def score_task(name: str, rows, results, positive: set[int], cuts: dict[str, float]) -> dict:
    """AUC, sensitivity, specificity and PPV for one definition of 'positive'."""
    keep = [(r, f) for r, f in zip(rows, results)
            if f["ok"] and not f["quality"] and (r["label"] in positive or r["label"] == 0)]
    y = np.array([int(r["label"] in positive) for r, _ in keep])
    pat = np.array([r["patient"] for r, _ in keep])
    out = {"task": name, "photos": len(y), "positives": int(y.sum()), "patients": len(set(pat))}
    columns = {"combined": [f["score"] for _, f in keep], "vcdr_only": [f["features"]["vcdr"] for _, f in keep],
               "classifier_only": [f["features"]["cls_logit"] for _, f in keep]}
    for key, s in columns.items():
        s = np.array(s)
        flag = s >= cuts[key]
        entry = {"auc": with_interval(auc, pat, y, s),
                 "threshold": round(float(cuts[key]), 4),
                 "sensitivity": with_interval(lambda a, b: b[a == 1].mean() if (a == 1).any() else np.nan, pat, y, flag),
                 "specificity": with_interval(lambda a, b: (~b[a == 0]).mean() if (a == 0).any() else np.nan, pat, y, flag)}
        se, sp = entry["sensitivity"]["value"], entry["specificity"]["value"]
        entry["ppv_at_prevalence"] = {f"{p:.1%}": round(ppv(se, sp, p), 3) for p in (0.013, 0.05, 0.10)}
        out[key] = entry
    return out


def geometry(rows, results) -> dict:
    ok = [(r, f) for r, f in zip(rows, results) if f["ok"] and not f["quality"]]
    gradable = [f for f in results if not f["quality"]]
    err = np.array([f["features"]["vcdr"] - r["expert_vcdr"] for r, f in ok])
    found = [f["ok"] and f["centre_error"] < 0.5 for f in gradable]
    return {"photos": len(results), "rejected_by_quality_gate": len(results) - len(gradable),
            "quality_reasons": dict(Counter(q for f in results for q in f["quality"])),
            "ungradable_disc": dict(Counter(f["reason"] for f in gradable if not f["ok"])),
            "disc_found_correctly": round(float(np.mean(found)), 4),
            "dice_disc": round(float(np.mean([f["dice_disc"] for _, f in ok])), 4),
            "dice_cup": round(float(np.mean([f["dice_cup"] for _, f in ok])), 4),
            "vcdr_mae": round(float(np.nanmean(np.abs(err))), 4), "vcdr_bias": round(float(np.nanmean(err)), 4)}


def reference_cuts(data: Path, rows: list[dict], folder: Path, bundle: dict) -> dict[str, float]:
    """Cutoffs for the two baselines, by the same rule on the same Chákṣu val
    photos as the frozen threshold of the combined score."""
    from train_cls import TARGET_SENSITIVITY
    val = [r for r in rows if r["dataset"] == "chaksu" and r["split"] == "val"]
    res = run_pipeline(data, val, folder)
    cuts = {"combined": bundle["threshold"]}
    for key, feature in (("vcdr_only", "vcdr"), ("classifier_only", "cls_logit")):
        s = np.sort([f["features"][feature] for r, f in zip(val, res) if f["ok"] and r["label"] == 1])[::-1]
        cuts[key] = float(s[int(np.ceil(TARGET_SENSITIVITY * len(s))) - 1])
    return cuts


def worst_cases(data: Path, rows, results, path: Path, n: int = 20) -> None:
    pairs = [(abs(f["features"]["vcdr"] - r["expert_vcdr"]), r, f) for r, f in zip(rows, results) if f["ok"]]
    pairs.sort(key=lambda t: -t[0])
    _init(str(ROOT / "backend/models/glaucoma"))
    tiles = []
    for _, r, f in pairs[:n]:
        rgb = read_rgb(data / r["image"])
        a = _MODEL.analyse(rgb)
        sq = geo.disc_square(a["box"])
        truth = [geo.crop_square(cv2.imread(str(data / r[k]), 0), *sq, geo.CROP_SIZE) > 127
                 for k in ("disc_mask", "cup_mask")]
        both = np.hstack([geo.draw_overlay(a["crop"], a["disc"], a["cup"]), geo.draw_overlay(a["crop"], *truth)])
        both = cv2.resize(both, (480, 240), interpolation=cv2.INTER_AREA)
        cv2.putText(both, f"{r['id'].split('_', 1)[1]} {r['label_name']}  model {f['features']['vcdr']:.2f} | "
                    f"expert {r['expert_vcdr']:.2f}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(both)
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)])
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def fingerprint(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.iterdir()):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/glaucoma")
    ap.add_argument("--bundle", type=Path, default=ROOT / "backend/models/glaucoma")
    ap.add_argument("--runs", type=Path, default=ROOT / "backend/runs/glaucoma")
    ap.add_argument("--papila", action="store_true", help="open the external test set")
    args = ap.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    t = time.time()
    rows = read_manifest(args.data)
    bundle = json.loads((args.bundle / "bundle.json").read_text("utf-8"))
    cuts = reference_cuts(args.data, rows, args.bundle, bundle)

    test = [r for r in rows if r["dataset"] == "chaksu" and r["split"] == "test"]
    res = run_pipeline(args.data, test, args.bundle)
    report = {
        "written_by": "backend/train/glaucoma/evaluate.py",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "model_version": bundle["model_version"], "bundle_fingerprint": fingerprint(args.bundle),
        "threshold_frozen_on": "Chákṣu val", "note": "Triage research prototype. Not validated on Uzbek patients.",
        "chaksu_test": {"labels": "majority of 5 ophthalmologists looking at the photo only",
                        "geometry": geometry(test, res),
                        "suspect_vs_normal": score_task("suspect vs normal", test, res, {1}, cuts),
                        "geometry_per_camera": {c: geometry([r for r in test if r["camera"] == c],
                                                            [f for r, f in zip(test, res) if r["camera"] == c])
                                                for c in ("Bosch", "Forus", "Remidio")}}}
    everything = {"chaksu_test": res}
    if args.papila:
        ext = [r for r in rows if r["dataset"] == "papila"]
        log = args.runs / "papila_log.jsonl"
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "bundle": report["bundle_fingerprint"]}) + "\n")
        res = run_pipeline(args.data, ext, args.bundle)
        everything["papila"] = res
        report["papila_external_test"] = {
            "labels": "clinical work-up; never used for training or tuning",
            "times_opened_so_far": len(log.read_text("utf-8").splitlines()),
            "geometry": geometry(ext, res),
            "glaucoma_vs_healthy": score_task("glaucoma vs healthy", ext, res, {1}, cuts),
            "glaucoma_or_suspect_vs_healthy": score_task("glaucoma or suspect vs healthy", ext, res, {1, 2}, cuts)}
        write_json(args.bundle.parent / "glaucoma_metrics.json", report)
        worst_cases(args.data, ext, res, args.runs / "worst_papila.jpg")
    write_json(args.runs / "last_evaluation.json", report)
    write_json(args.runs / "per_photo.json", everything)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
