"""Zero-shot leaf detector and cropper (Grounding DINO tiny, via transformers).

    from leaf_health.validation.leaf_detector import detect_leaf, crop_detected_leaf
    det = detect_leaf("leaf.jpg")                 # JSON-serialisable dict
    crop = crop_detected_leaf(rgb, det["primary_box"])

Images given as a path are loaded with the same loader as the SPAD pipeline
(``load_working_rgb``: EXIF orientation applied, longest side resized to 1024 px), so box
coordinates are pixel coordinates of that working image (``image_size`` = [width, height]).

Important (measured in Phase 4A): the detector LOCALISES leaves but does not by itself reject
non-leaf inputs: on synthetic blank paper, noise, a green rectangle and a line sketch it still
returns "a plant leaf" boxes. Rejection of such inputs is the validator's job.

CLI:  PYTHONPATH=src .venv/bin/python -m leaf_health.validation.leaf_detector <image> [--device mps]
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
DEFAULT_PROMPT = "a plant leaf."      # Grounding DINO: lowercase, terminated by a period
BOX_THRESHOLD = 0.35                  # IDEA-Research reference defaults
TEXT_THRESHOLD = 0.25


def normalise_prompt(prompt: str) -> str:
    p = prompt.strip().lower()
    return p if p.endswith(".") else p + "."


def resolve_device(device: str = "cpu") -> str:
    if device == "mps":
        import torch
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
    elif device != "cpu":
        raise ValueError("device must be 'cpu' (default, deterministic) or 'mps'")
    return device


@lru_cache(maxsize=2)
def _load(device: str = "cpu"):
    """Load processor + model once per device (downloads to the HF cache on first use only)."""
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model


def as_rgb(image) -> np.ndarray:
    """Path -> working RGB (same loader as SPAD); ndarray (H,W,3 uint8 RGB) passes through."""
    if isinstance(image, (str, Path)):
        from leaf_health.preprocessing.io import load_working_rgb
        return load_working_rgb(image)
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("expected an RGB image array of shape (H, W, 3)")
    return arr.astype(np.uint8, copy=False)


def _box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def summarize_detections(boxes, scores, labels, image_size: tuple[int, int], *, prompt: str = DEFAULT_PROMPT,
                         box_threshold: float = BOX_THRESHOLD, text_threshold: float = TEXT_THRESHOLD,
                         device: str = "cpu") -> dict:
    """Pure decision logic (no model): build the result dict from raw detections.

    Detections below ``box_threshold`` are discarded. The primary leaf is the highest-scoring box;
    ties are broken by the larger box area (most prominent).
    """
    w, h = image_size
    dets = []
    for b, s, lab in zip(boxes, scores, labels):
        s = float(s)
        if s < box_threshold:
            continue
        b = [float(np.clip(b[0], 0, w)), float(np.clip(b[1], 0, h)), float(np.clip(b[2], 0, w)), float(np.clip(b[3], 0, h))]
        if _box_area(b) <= 0:
            continue
        dets.append({"box": [round(v, 2) for v in b], "score": round(s, 6), "label": str(lab)})
    dets.sort(key=lambda d: (-d["score"], -_box_area(d["box"])))
    primary = dets[0] if dets else None
    return {
        "leaf_detected": primary is not None,
        "num_detections": len(dets),
        "primary_box": primary["box"] if primary else None,
        "primary_score": primary["score"] if primary else None,
        "box_area_fraction": round(_box_area(primary["box"]) / float(w * h), 6) if primary else 0.0,
        "all_detections": dets,
        "image_size": [int(w), int(h)],
        "model_id": MODEL_ID,
        "prompt": prompt,
        "thresholds": {"box_threshold": box_threshold, "text_threshold": text_threshold},
        "device": device,
    }


def detect_leaf(image, *, prompt: str = DEFAULT_PROMPT, box_threshold: float = BOX_THRESHOLD,
                text_threshold: float = TEXT_THRESHOLD, device: str = "cpu") -> dict:
    import torch
    from PIL import Image
    device = resolve_device(device)
    prompt = normalise_prompt(prompt)
    rgb = as_rgb(image)
    h, w = rgb.shape[:2]
    processor, model = _load(device)
    inputs = processor(images=Image.fromarray(rgb), text=prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    res = processor.post_process_grounded_object_detection(
        outputs, inputs["input_ids"], threshold=box_threshold, text_threshold=text_threshold, target_sizes=[(h, w)])[0]
    labels = res["text_labels"] if "text_labels" in res else res["labels"]
    return summarize_detections(res["boxes"].cpu().tolist(), res["scores"].cpu().tolist(), labels, (w, h),
                                prompt=prompt, box_threshold=box_threshold, text_threshold=text_threshold, device=device)


def padded_box(box, image_shape, pad_fraction: float = 0.08) -> tuple[int, int, int, int]:
    """Integer (x1, y1, x2, y2) after padding each side by pad_fraction of the box size, clamped to the image."""
    if box is None or len(box) != 4:
        raise ValueError("box must be [x1, y1, x2, y2]")
    if pad_fraction < 0:
        raise ValueError("pad_fraction must be >= 0")
    h, w = image_shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    if not all(np.isfinite([x1, y1, x2, y2])):
        raise ValueError("box contains non-finite values")
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    px, py = pad_fraction * (x2 - x1), pad_fraction * (y2 - y1)
    X1, Y1 = int(np.floor(max(0.0, x1 - px))), int(np.floor(max(0.0, y1 - py)))
    X2, Y2 = int(np.ceil(min(float(w), x2 + px))), int(np.ceil(min(float(h), y2 + py)))
    if X2 - X1 < 1 or Y2 - Y1 < 1:
        raise ValueError(f"box {box} lies outside the {w}x{h} image or is empty")
    return X1, Y1, X2, Y2


def crop_detected_leaf(image_rgb: np.ndarray, box, pad_fraction: float = 0.08) -> np.ndarray:
    """Crop the detected leaf with padding and safe boundary clamping (returns a contiguous copy)."""
    x1, y1, x2, y2 = padded_box(box, image_rgb.shape, pad_fraction)
    return np.ascontiguousarray(image_rgb[y1:y2, x1:x2])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-shot leaf detection (Grounding DINO tiny)")
    ap.add_argument("image")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--box-threshold", type=float, default=BOX_THRESHOLD)
    ap.add_argument("--text-threshold", type=float, default=TEXT_THRESHOLD)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    a = ap.parse_args(argv)
    print(json.dumps(detect_leaf(a.image, prompt=a.prompt, box_threshold=a.box_threshold,
                                 text_threshold=a.text_threshold, device=a.device), indent=2))


if __name__ == "__main__":
    sys.exit(main())
