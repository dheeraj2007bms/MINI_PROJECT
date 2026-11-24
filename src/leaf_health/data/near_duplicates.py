"""Content-based near-duplicate detection: is the same PHYSICAL leaf present under two ids?

Why not whole-image perceptual hashes: in this dataset every photo is a centred oval leaf on
white paper, so global pHash distances are uniformly small (visually distinct leaves score
Hamming 2–6). Instead we use local-feature matching with geometric verification:

1. SIFT keypoints/descriptors on the grayscale working image, **restricted to the eroded
   leaf mask** (paper texture and leaf outline excluded).
2. Lowe ratio test (0.75) on 2-NN matches.
3. RANSAC similarity transform (``estimateAffinePartial2D``: rotation+scale+translation —
   what re-photographing a flat leaf on paper produces). Inlier count = evidence.

The same leaf re-photographed (any rotation, moderate scale/brightness change) yields
dozens–hundreds of consistent inliers; different leaves yield only a handful.
Limitation: a leaf photographed on its OTHER side, or a software mirror image, would not match.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

N_FEATURES = 800
RATIO = 0.75
RANSAC_REPROJ_PX = 5.0
MASK_ERODE_PX = 7
MIN_SCALE, MAX_SCALE = 0.5, 2.0  # similarity-transform scale accepted as a genuine re-photograph

_G: dict = {}


def leaf_sift(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (points Nx2 float32, descriptors Nx128 float32) restricted to the leaf."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = cv2.erode(mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                  (2 * MASK_ERODE_PX + 1, 2 * MASK_ERODE_PX + 1)))
    sift = cv2.SIFT_create(nfeatures=N_FEATURES)
    kps, des = sift.detectAndCompute(gray, m)
    if des is None or len(kps) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([k.pt for k in kps]), des.astype(np.float32)


def match_inliers(pa, da, pb, db) -> tuple[int, int]:
    """Return (ratio-test matches, RANSAC inliers) between two feature sets."""
    if len(da) < 4 or len(db) < 4:
        return 0, 0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < RATIO * n.distance]
    # One-to-one: keep only the best query per train keypoint. Without this, many query points
    # can collapse onto one target point and a degenerate zero-scale transform "explains" them all.
    best: dict[int, cv2.DMatch] = {}
    for m in good:
        if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
            best[m.trainIdx] = m
    good = sorted(best.values(), key=lambda m: m.queryIdx)
    if len(good) < 4:
        return len(good), 0
    src = pa[[m.queryIdx for m in good]]
    dst = pb[[m.trainIdx for m in good]]
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                         ransacReprojThreshold=RANSAC_REPROJ_PX,
                                         maxIters=2000, confidence=0.99, refineIters=0)
    if M is None or inl is None:
        return len(good), 0
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if not (MIN_SCALE <= scale <= MAX_SCALE):  # physically implausible for a re-photographed leaf
        return len(good), 0
    return len(good), int(inl.sum())


def _init(features):
    cv2.setNumThreads(1)
    _G["f"] = features


def _row(i):
    cv2.setRNGSeed(12345 + i)
    f = _G["f"]
    pa, da = f[i]
    out = []
    for j in range(i + 1, len(f)):
        pb, db = f[j]
        out.append((i, j, *match_inliers(pa, da, pb, db)))
    return out


def all_pairs_inliers(features: list[tuple[np.ndarray, np.ndarray]], workers: int = 4):
    """Exhaustive pairwise matching. Returns list of (i, j, n_good, n_inliers)."""
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(features,)) as ex:
        for r in ex.map(_row, range(len(features)), chunksize=4):
            rows.extend(r)
    return rows
