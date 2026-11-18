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
        # TODO(student): shift + colour jitter
        raise NotImplementedError("TODO(student): shift + colour jitter")

    def lidar(self, r: torch.Tensor) -> torch.Tensor:
        # TODO(student): range noise + dropouts
        raise NotImplementedError("TODO(student): range noise + dropouts")
