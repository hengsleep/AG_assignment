"""Task 2 - training-time data augmentation.

Augmentation is applied to **training** samples only, on raw values (images in
``[0, 1]``, LiDAR in metres) *before* normalisation; validation samples and the
recorded data are never changed. Actions are never augmented.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import AugmentationConfig


class Augmenter:
    """Random image and LiDAR perturbations of one sample.

    Parameters: ``cfg`` (strengths, see ``configs/dataset.yaml``), ``max_range`` /
    ``min_range`` of the LiDAR (m) and ``seed`` for the internal ``torch.Generator``
    - two augmenters with the same seed applied to the same inputs in the same
    order produce identical outputs.

    image(x): takes a camera image (values from 0 to 1) and returns a new, slightly
    changed copy of the same size. Each time it is called, it makes small random
    changes to make the policy less sensitive to exact lighting and framing:
    - it nudges the picture a few pixels in a random direction,
    - it varies the brightness, the contrast and how colourful the image looks,
    each by a small random amount within limits set in the configuration.

    lidar(r): takes the laser distance readings (in metres) and returns a new, slightly
    changed copy. It adds a little random noise to each reading, sometimes replaces a
    reading with the maximum range (as if the beam saw nothing), and keeps every
    result within the sensor's minimum and maximum range.

    If augmentation is switched off in the configuration, both functions return
    unchanged copies.
    """

    def __init__(self, cfg: AugmentationConfig, max_range: float, min_range: float = 0.05,
                 seed: int = 0) -> None:
        self.cfg = cfg
        self.max_range, self.min_range = float(max_range), float(min_range)
        self.generator = torch.Generator().manual_seed(int(seed))

    def _u(self, scale: float) -> float:
        return float((torch.rand((), generator=self.generator) * 2.0 - 1.0) * scale)

    def image(self, x: torch.Tensor) -> torch.Tensor:
        y = x.clone()
        if not self.cfg.enabled:
            return y
        shift = self.cfg.image_shift
        if shift:
            offsets = torch.randint(0, 2 * shift + 1, (2,), generator=self.generator)
            padded = F.pad(y.unsqueeze(0), (shift, shift, shift, shift), mode="replicate")[0]
            top, left = offsets.tolist()
            y = padded[:, top:top+x.shape[-2], left:left+x.shape[-1]]
        y = y * (1 + self._u(self.cfg.brightness))
        mean = y.mean(dim=(-3, -2, -1), keepdim=True)
        y = mean + (y - mean) * (1 + self._u(self.cfg.contrast))
        gray = (y * y.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(-3, keepdim=True)
        return (gray + (y - gray) * (1 + self._u(self.cfg.saturation))).clamp(0, 1)

    def lidar(self, r: torch.Tensor) -> torch.Tensor:
        y = r.clone()
        if self.cfg.enabled:
            noise = torch.randn(r.shape, generator=self.generator).to(r)
            y += noise * self.cfg.lidar_noise_std * self.max_range
            dropout = torch.rand(r.shape, generator=self.generator).to(r.device) < self.cfg.lidar_dropout
            y = torch.where(dropout, self.max_range, y)
            y = y.clamp(self.min_range, self.max_range)
        return y
