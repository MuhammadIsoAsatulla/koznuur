#!/usr/bin/env python3
"""Measure the quality gate on local photos (build plan, phase 1).

    python backend/train/quality/calibrate.py \
        --good remidio=DIR forus=DIR ... --bad food=DIR faces=DIR ... --per 80

Prints, per folder, how many photos app/quality.py accepts, why the others were
turned down, and the 2nd/50th/98th percentile of every measurement. It changes
nothing: the thresholds live in app/quality.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import quality  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".tif"}


def one(path: str) -> dict:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    r = quality.check_quality(Image.open(path))
    return {"path": path, "reasons": r.reasons, **r.metrics}


def files(spec: str, per: int) -> tuple[str, list[str]]:
    name, folder = spec.split("=", 1)
    base, _, pattern = folder.partition("::")
    found = sorted(str(p) for p in Path(base).rglob(pattern or "*") if p.suffix.lower() in EXT)
    pick = np.linspace(0, len(found) - 1, min(per, len(found))).astype(int)
    return name, [found[i] for i in pick]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--good", nargs="*", default=[], help="name=folder or name=folder::glob")
    ap.add_argument("--bad", nargs="*", default=[])
    ap.add_argument("--per", type=int, default=80, help="photos per folder, evenly spaced")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    dump = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for kind, specs in (("good", args.good), ("bad", args.bad)):
            for name, paths in (files(s, args.per) for s in specs):
                ms = list(pool.map(one, paths, chunksize=4))
                dump[f"{kind}:{name}"] = ms
                verdicts = [m["reasons"] for m in ms]
                accepted = sum(not v for v in verdicts)
                why = Counter(r for v in verdicts for r in v)
                print(f"\n{kind.upper()} {name}: accepted {accepted}/{len(ms)}  {dict(why)}")
                for key in ("fov_area", "mean_red", "red_over_green", "green_over_blue", "ordered",
                            "clipped", "vessels", "sharpness", "retina_score"):
                    vals = [m[key] for m in ms if key in m]
                    if vals:
                        print(f"    {key:16s}" + " ".join(f"{q:8.2f}" for q in np.percentile(vals, [2, 50, 98])))
    if args.save:
        args.save.write_text(json.dumps(dump))


if __name__ == "__main__":
    main()
