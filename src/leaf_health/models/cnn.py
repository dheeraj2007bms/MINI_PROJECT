"""Image-to-SPAD regression with a pretrained ResNet18 (torchvision).

Input preparation (``leaf_crop``):
  load_working_rgb (1024 px, EXIF-oriented) -> segment_leaf -> feature_mask (eroded 3 px, same as
  the tabular features) -> background pixels set to the ImageNet mean colour (so they normalise
  to ~0 and carry no paper/shadow signal) -> tight bbox crop -> pad to square with the same fill
  -> resize to ``IMG_SIZE`` (INTER_AREA). Aspect ratio is preserved.

Augmentation (train only) is GEOMETRY ONLY: random h/v flips, random 90° rotations, mild affine
(scale 0.9–1.1, translate ±5 %), fill = ImageNet mean. NO colour/brightness/hue jitter — colour
intensity is the SPAD signal.

Weights: ``ResNet18_Weights.IMAGENET1K_V1`` downloaded once from download.pytorch.org into the
torch hub cache (~45 MB). The final FC is replaced by Dropout(0.2) + Linear(512, 1).
Targets are standardised with train-only mean/std; loss = SmoothL1 on standardised targets.
"""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.v2 import functional as TF

from leaf_health.features.pipeline import feature_mask

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FILL_RGB = tuple(int(round(m * 255)) for m in IMAGENET_MEAN)  # (124, 116, 104)


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    huber_beta: float = 0.25  # in standardised-target units (~4.4 SPAD)
    seed: int = 20261124
    device: str = "auto"
    pretrained: bool = True
    snapshot_epochs: list[int] = field(default_factory=list)  # 1-based epochs whose weights to keep

    def to_dict(self):
        return asdict(self)


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------- input preparation ----------------

def leaf_crop(rgb: np.ndarray, mask: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Masked, tightly cropped, square-padded leaf image (uint8 HxWx3)."""
    fm = feature_mask(mask)
    if not fm.any():
        raise ValueError("empty leaf mask")
    img = rgb.copy()
    img[~fm] = FILL_RGB
    ys, xs = np.nonzero(fm)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    sq = cv2.copyMakeBorder(crop, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=FILL_RGB)
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


def to_tensor(batch_uint8: np.ndarray) -> torch.Tensor:
    """N x H x W x 3 uint8 -> N x 3 x H x W float, ImageNet-normalised."""
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Geometry-only augmentation on a normalised batch (N,3,H,W). Fill value 0 == ImageNet mean."""
    out = []
    for img in x:
        if torch.rand(1, generator=gen).item() < 0.5:
            img = torch.flip(img, dims=[2])
        if torch.rand(1, generator=gen).item() < 0.5:
            img = torch.flip(img, dims=[1])
        k = int(torch.randint(0, 4, (1,), generator=gen).item())
        img = torch.rot90(img, k, dims=[1, 2])
        scale = float(0.9 + 0.2 * torch.rand(1, generator=gen).item())
        tx, ty = ((torch.rand(2, generator=gen) - 0.5) * 0.10 * img.shape[-1]).tolist()
        img = TF.affine(img, angle=0.0, translate=[int(round(tx)), int(round(ty))], scale=scale, shear=[0.0, 0.0],
                        interpolation=TF.InterpolationMode.BILINEAR, fill=0.0)
        out.append(img)
    return torch.stack(out)


# ---------------- model ----------------

def build_model(pretrained: bool = True) -> nn.Module:
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, 1))
    return m


@torch.no_grad()
def predict(model: nn.Module, images: np.ndarray, y_mean: float, y_std: float, device: torch.device,
            batch_size: int = 64) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(images), batch_size):
        xb = to_tensor(images[i:i + batch_size]).to(device)
        preds.append(model(xb).squeeze(1).float().cpu())
    return torch.cat(preds).numpy().astype(np.float64) * y_std + y_mean


def train_model(train_imgs: np.ndarray, train_y: np.ndarray, cfg: TrainConfig,
                eval_sets: dict[str, tuple[np.ndarray, np.ndarray]] | None = None, log=print):
    """Train on ``train_imgs`` only. ``eval_sets`` are scored every epoch (no gradient, no influence
    on training). Returns (final_model, history, snapshots, target_stats)."""
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    y_mean, y_std = float(np.mean(train_y)), float(np.std(train_y))
    model = build_model(cfg.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    loss_fn = nn.SmoothL1Loss(beta=cfg.huber_beta)
    gen = torch.Generator().manual_seed(cfg.seed)
    yt = torch.tensor((train_y - y_mean) / y_std, dtype=torch.float32)
    xt = to_tensor(train_imgs)
    n = len(xt)
    history, snapshots = [], {}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 2:  # BatchNorm needs >1 sample
                continue
            xb = augment(xt[idx], gen).to(device)
            yb = yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        sched.step()
        rec = {"epoch": epoch, "train_loss": total / n, "lr": opt.param_groups[0]["lr"]}
        for name, (imgs, y) in (eval_sets or {}).items():
            p = predict(model, imgs, y_mean, y_std, device)
            rec[f"{name}_mae"] = float(np.mean(np.abs(p - y)))
            rec[f"{name}_rmse"] = float(np.sqrt(np.mean((p - y) ** 2)))
            rec[f"{name}_pred"] = p
        history.append(rec)
        if epoch in cfg.snapshot_epochs:
            snapshots[epoch] = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        log(f"  epoch {epoch:3d} loss {rec['train_loss']:.4f} " +
            " ".join(f"{k}={v:.2f}" for k, v in rec.items() if k.endswith(("_mae", "_rmse"))))
    return model, history, snapshots, {"y_mean": y_mean, "y_std": y_std, "device": str(device)}
