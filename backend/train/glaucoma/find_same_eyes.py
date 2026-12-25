#!/usr/bin/env python3
"""Find the same eye under two patient numbers, and close the leak.

    python backend/train/glaucoma/find_same_eyes.py      # after prepare_data.py

Chákṣu numbers photos, not people. Some people came back, or were photographed
with a second camera, and got a new number, so a split by number alone puts one
eye on both sides. Vessels are as individual as a fingerprint: this script
matches them around the disc and

  1. merges the patient groups of matching photos in manifest.csv,
  2. sets split = "excluded" for val/test photos of a group that is also in
     train (and for test photos of a group that is also in val).

Training photos never change here. Matching is a shortlist by correlation of
the vessel pattern, then landmark matching with one shift + turn + scale.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from common import load_cache, read_manifest

ROOT = Path(__file__).resolve().parents[3]
SAME_EYE = 15       # shared landmarks. True repeats have 30+, strangers under 11.
RANK = {"train": 0, "val": 1, "test": 2}
_WIDE = None
_FEATURES: dict = {}


def _open(path: str) -> None:
    global _WIDE
    cv2.setNumThreads(1)
    _WIDE = np.load(path, mmap_mode="r")


def vessel_map(i: int) -> np.ndarray:
    """Small, contrast-normalised vessel picture at three rotations."""
    g = cv2.resize(np.asarray(_WIDE[i][..., 1]).astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    v = np.clip(cv2.GaussianBlur(g, (0, 0), 0.6) - cv2.GaussianBlur(g, (0, 0), 3), -15, 5)
    v *= cv2.erode((g > 15).astype(np.uint8), np.ones((5, 5)))
    v = np.stack([cv2.warpAffine(v, cv2.getRotationMatrix2D((32, 32), a, 1), (64, 64)) for a in (0, -8, 8)])
    v -= v.mean((1, 2), keepdims=True)
    return v / (np.sqrt((v ** 2).sum((1, 2), keepdims=True)) + 1e-6)


def _features(i: int):
    if i not in _FEATURES:
        g = cv2.createCLAHE(4, (8, 8)).apply(np.asarray(_WIDE[i][..., 1]))
        _FEATURES[i] = cv2.SIFT_create(1500, contrastThreshold=0.02).detectAndCompute(g, None)
    return _FEATURES[i]


def shared_landmarks(pair: tuple[int, int]) -> int:
    (ka, da), (kb, db) = _features(pair[0]), _features(pair[1])
    if da is None or db is None or min(len(ka), len(kb)) < 10:
        return 0
    good = [a for a, b in cv2.BFMatcher().knnMatch(da, db, k=2) if a.distance < 0.8 * b.distance]
    if len(good) < 6:
        return 0
    m, inliers = cv2.estimateAffinePartial2D(np.float32([ka[g.queryIdx].pt for g in good]),
                                             np.float32([kb[g.trainIdx].pt for g in good]),
                                             ransacReprojThreshold=6)
    if m is None:
        return 0
    scale, turn = np.hypot(m[0, 0], m[0, 1]), abs(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    return int(inliers.sum()) if 0.8 < scale < 1.25 and turn < 25 else 0


def shortlist(maps: np.ndarray, cameras: np.ndarray, same: int = 6, other: int = 3) -> list[tuple[int, int]]:
    f = torch.fft.rfft2(torch.from_numpy(maps))
    n = len(maps)
    c = np.full((n, n), -1.0, np.float32)
    for i in range(n - 1):
        x = torch.fft.irfft2(f[i][None] * f[i + 1:, 0][:, None].conj(), s=(64, 64))
        x = torch.cat([x[..., :10, :], x[..., -10:, :]], -2)
        x = torch.cat([x[..., :10], x[..., -10:]], -1)
        c[i, i + 1:] = c[i + 1:, i] = x.amax((1, 2, 3)).numpy()
    pairs = set()
    for i in range(n):
        for camera in set(cameras):
            j = np.flatnonzero(cameras == camera)
            j = j[np.argsort(-c[i, j])][:same if camera == cameras[i] else other]
            pairs |= {tuple(sorted((i, int(k)))) for k in j if k != i}
    return sorted(pairs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/glaucoma")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    everything = read_manifest(args.data)
    rows = [r for r in everything if r["dataset"] == "chaksu"]
    load_cache(args.data, rows, "chaksu")
    with ProcessPoolExecutor(args.workers, initializer=_open,
                             initargs=(str(args.data / "cache/chaksu_wide.npy"),)) as pool:
        maps = np.stack(list(pool.map(vessel_map, range(len(rows)), chunksize=16)))
        pairs = shortlist(maps, np.array([r["camera"] for r in rows]))
        shared = list(pool.map(shared_landmarks, pairs, chunksize=64))

    parent = {r["patient"]: r["patient"] for r in rows}

    def root(p):
        while parent[p] != p:
            p = parent[p]
        return p

    found = Counter()
    for (a, b), n in zip(pairs, shared):
        a, b = rows[a], rows[b]
        if a["patient"] == b["patient"]:
            continue
        found["8-14, taken as strangers" if 8 <= n < SAME_EYE else "15-29" if SAME_EYE <= n < 30
              else "30+" if n >= 30 else "under 8"] += 1
        if n >= SAME_EYE:
            if a["split"] != b["split"]:
                print(f"  {n:4d} shared landmarks: {a['id']} ({a['split']}) = {b['id']} ({b['split']})")
            parent[root(a["patient"])] = root(b["patient"])
    print("pairs with different patient numbers, by shared landmarks:", dict(found))

    first: dict[str, int] = {}
    for r in rows:
        r["patient"] = root(r["patient"])
        first[r["patient"]] = min(first.get(r["patient"], 9), RANK.get(r["split"], 9))
    removed = Counter()
    for r in rows:
        if r["split"] in RANK and RANK[r["split"]] > first[r["patient"]]:
            removed[(r["camera"], r["split"], r["label_name"])] += 1
            r["split"] = "excluded"
    with open(args.data / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(everything[0]))
        w.writeheader()
        w.writerows(everything)
    print("removed:", {" / ".join(k): v for k, v in sorted(removed.items())} or "nothing")
    print("now:", dict(Counter((r["split"], r["label_name"]) for r in rows)))


if __name__ == "__main__":
    sys.exit(main())
