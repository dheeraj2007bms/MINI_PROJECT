"""Image preparation + in-memory BRACOL dataset (shared by training, evaluation and inference)."""

from __future__ import annotations

import numpy as np

CACHE_HW = (288, 576)      # stored size (H, W), 2:1 like BRACOL's 1024x2048 frames
INPUT_HW = (256, 512)      # network input size
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def prepare_image(rgb: np.ndarray, out_hw: tuple[int, int] = CACHE_HW) -> np.ndarray:
    """Geometry-only normalisation of any leaf photo to the BRACOL frame: portrait -> landscape (90° rotation),
    pad to 2:1 with the median border colour (no stretching), then area-resize. Colours are untouched."""
    import cv2
    img = np.ascontiguousarray(rgb[..., :3])
    if img.shape[0] > img.shape[1]:
        img = np.ascontiguousarray(np.rot90(img))
    h, w = img.shape[:2]
    target_w = 2 * h
    if w != target_w:
        border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
        fill = tuple(int(v) for v in np.median(border, axis=0))
        if w < target_w:
            l = (target_w - w) // 2
            img = cv2.copyMakeBorder(img, 0, 0, l, target_w - w - l, cv2.BORDER_CONSTANT, value=fill)
        else:
            target_h = w // 2
            t = (target_h - h) // 2
            img = cv2.copyMakeBorder(img, t, target_h - h - t, 0, 0, cv2.BORDER_CONSTANT, value=fill)
    return cv2.resize(img, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_AREA)


def load_rgb(path) -> np.ndarray:
    import cv2
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"unreadable image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def eval_tensor(rgb: np.ndarray):
    """Deterministic inference preprocessing - identical to the validation path of CachedLeafDataset."""
    return CachedLeafDataset(prepare_image(rgb)[None], np.zeros((1, 4), np.float32), train=False)[0][0]


class CachedLeafDataset:
    """Holds prepared uint8 images in RAM. ``train=True`` applies geometry-only augmentation
    (flips, small rotation, mild scale / aspect jitter) - no colour changes, so lesion colour cues survive."""

    def __init__(self, images: np.ndarray, targets: np.ndarray, train: bool):
        import torch
        from torchvision.transforms import v2
        self.images, self.targets, self.train = images, torch.tensor(np.array(targets, dtype=np.float32)), train
        self.aug = v2.Compose([
            v2.RandomResizedCrop(INPUT_HW, scale=(0.80, 1.0), ratio=(1.8, 2.2), antialias=True),
            v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
            v2.RandomRotation(10, fill=210),
        ])
        self.resize = v2.Resize(INPUT_HW, antialias=True)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import torch
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1)   # uint8 3xHxW
        x = self.aug(x) if self.train else self.resize(x)
        x = x.float().div_(255.0)
        x = (x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
        return x, self.targets[i]


def cache_images(paths, out_hw: tuple[int, int] = CACHE_HW) -> np.ndarray:
    arr = np.empty((len(paths), *out_hw, 3), np.uint8)
    for i, p in enumerate(paths):
        arr[i] = prepare_image(load_rgb(p), out_hw)
    return arr
