"""Environment checks: interpreter version and that every required dependency imports and works on CPU."""

import importlib
import sys

import pytest

REQUIRED = [
    "torch",
    "torchvision",
    "cv2",
    "numpy",
    "pandas",
    "sklearn",
    "openpyxl",
    "matplotlib",
    "pytest",
]


def test_python_is_313():
    assert sys.version_info[:2] == (3, 13), f"Expected Python 3.13, got {sys.version}"


def test_running_inside_project_venv():
    assert sys.prefix != sys.base_prefix, "Tests must run inside the project .venv"


@pytest.mark.parametrize("module", REQUIRED)
def test_dependency_imports(module):
    mod = importlib.import_module(module)
    assert getattr(mod, "__version__", None), f"{module} has no __version__"


def test_torch_cpu_tensor_ops():
    import torch

    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    y = x @ x.T
    assert y.device.type == "cpu"
    assert torch.equal(y, torch.tensor([[5.0, 14.0], [14.0, 50.0]]))


def test_torchvision_model_builds_on_cpu_without_download():
    import torch
    import torchvision

    model = torchvision.models.resnet18(weights=None)  # random init: no network, no training
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 64, 64))
    assert out.shape == (1, 1000)


def test_opencv_basic_ops():
    import cv2
    import numpy as np

    img = np.zeros((8, 8, 3), dtype=np.uint8)
    img[..., 1] = 200
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    assert hsv.shape == img.shape
    assert hsv[0, 0, 0] == 60  # pure green hue in OpenCV's 0-179 scale


def test_matplotlib_headless_backend():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    plt.close(fig)
