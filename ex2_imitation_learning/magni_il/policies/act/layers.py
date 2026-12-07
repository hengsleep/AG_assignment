"""Building blocks for ACT.

* :func:`build_image_backbone` - **yours** (Task 3): the image backbone;
* provided: :func:`sinusoidal_1d` / :func:`sinusoidal_2d` (fixed position
  encodings), :func:`conv1d_output_length` (token count of the LiDAR encoder),
  :func:`resolve_device`, :func:`set_seed`, :func:`count_parameters`.
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn


# your own modules for the backbone may go here
class ConvBackbone(nn.Module):
    """Lightweight strided ConvNet mapping ``(B, 3, H, W) -> (B, C, h, w)``."""

    def __init__(self, channels: Sequence[int] = (32, 64, 128, 256)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 3
        for out_ch in channels:
            layers.extend([
                nn.Conv2d(in_ch, int(out_ch), kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(int(out_ch)),
                nn.GELU(),
                nn.Conv2d(int(out_ch), int(out_ch), kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(int(out_ch)),
                nn.GELU(),
            ])
            in_ch = int(out_ch)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_image_backbone(options: Mapping[str, Any],
                         image_size: Sequence[int]) -> tuple[nn.Module, int, tuple[int, int]]:
    """Your image backbone: preprocessed images ``(B, 3, H, W) -> (B, C, h, w)``.

    Returns ``(module, C, (h, w))`` for input images of ``image_size = (H, W)``.
    ``options`` is the ``act.model.backbone`` section of ``configs/act.yaml``:
    settings you define yourself (an empty mapping gives your default design).

    * The architecture is your choice: your own network, or a pretrained or
      library image model wrapped here.
    * The module must follow from ``options`` and ``image_size`` alone: a
      checkpoint rebuilds it this way and then loads the trained weights (so
      pretrained weights are loaded again when a checkpoint is loaded, and then
      replaced by the stored ones).
    * Every cell of the feature map becomes one transformer token (``h * w``
      tokens), and the whole policy must stay below 50 ms per control step on
      average.
    * It is trained together with the rest of ACT, with learning rate
      ``act.train.lr_backbone``; you may freeze it.
    """
    # build your image backbone
    h_in, w_in = int(image_size[0]), int(image_size[1])
    if h_in < 1 or w_in < 1:
        raise ValueError("image_size must be positive")

    allowed = {"channels"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unknown backbone option(s): {sorted(unknown)}")

    channels = tuple(int(c) for c in options.get("channels", (32, 64, 128, 256)))
    if not channels or any(c < 1 for c in channels):
        raise ValueError("backbone channels must be non-empty positive integers")

    module = ConvBackbone(channels=channels)
    with torch.no_grad():
        was_training = module.training
        module.eval()
        dummy = torch.zeros(1, 3, h_in, w_in)
        out = module(dummy)
        module.train(was_training)

    _, c_out, h_out, w_out = out.shape
    return module, int(c_out), (int(h_out), int(w_out))



def sinusoidal_1d(n: int, d: int) -> torch.Tensor:
    """``(n, d)`` sine/cosine position encoding; ``d`` must be even."""
    if d % 2:
        raise ValueError("d must be even")
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    out = torch.zeros(n, d)
    out[:, 0::2] = torch.sin(pos * freq)
    out[:, 1::2] = torch.cos(pos * freq)
    return out


def sinusoidal_2d(h: int, w: int, d: int) -> torch.Tensor:
    """``(h * w, d)`` encoding of a feature-map grid in row-major order (cell ``(r, c)`` is
    row ``r * w + c``): the first ``d / 2`` channels encode the row, the rest the column.
    ``d`` must be divisible by 4."""
    if d % 4:
        raise ValueError("d must be divisible by 4")
    rows = sinusoidal_1d(h, d // 2)[:, None, :].expand(h, w, d // 2)
    cols = sinusoidal_1d(w, d // 2)[None, :, :].expand(h, w, d // 2)
    return torch.cat([rows, cols], dim=-1).reshape(h * w, d)


def conv1d_output_length(n: int, layers: int) -> int:
    """Length after ``layers`` Conv1d layers with kernel 5, stride 2, padding 2 (each: ``ceil(n / 2)``)."""
    for _ in range(int(layers)):
        n = (int(n) + 1) // 2
    return int(n)


def resolve_device(name: str = "auto") -> torch.device:
    """``"auto"``: CUDA if available, else Apple MPS, else CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only))
