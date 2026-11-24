"""Exact and perceptual image hashing for duplicate / leakage detection.

- ``sha256_file``: exact byte-level duplicates.
- ``phash``: 64-bit DCT perceptual hash (32x32 grayscale -> 8x8 low-frequency block,
  median-thresholded, DC term excluded).
- ``dihedral_phashes``: pHash of all 8 rotations/flips, so the same leaf re-photographed
  rotated or flipped is still caught. Distance between two images = min over the 8 variants.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def phash(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()
    ac = dct[1:]  # drop DC
    bits = np.concatenate([[False], ac > np.median(ac)])
    return int("".join("1" if b else "0" for b in bits), 2)


def _dihedral(img: np.ndarray) -> Iterable[np.ndarray]:
    for k in range(4):
        r = np.rot90(img, k)
        yield r
        yield r[:, ::-1]


def dihedral_phashes(rgb: np.ndarray) -> list[int]:
    return [phash(np.ascontiguousarray(v)) for v in _dihedral(rgb)]


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def min_dihedral_distance(ref: int, variants: list[int]) -> int:
    return min(hamming(ref, v) for v in variants)
