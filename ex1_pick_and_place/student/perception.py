"""T1.2 - RGB perception: find coloured cubes in an RGB image.

Use only NumPy and SciPy to implement the solution, without relying on the depth image. Use the
material colour palette from pickplace.config.COLORS as a reference, accounting for differences
between the configured and rendered colours by calibrating colour thresholds against actual
observations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Detection:
    color: str
    mask: np.ndarray            # (H, W) bool, pixels belonging to this cube
    centroid_px: tuple          # (u, v) of the mask centroid
    area_px: int


def detect_cubes(rgb: np.ndarray, colors: list[str]) -> list[Detection]:
    """
    TODO(T1): detect objects of the requested colours in the image using HSV-based colour
    segmentation and connected-component analysis. Filter out small or irrelevant regions and return
    one `Detection` per valid blob, including only the requested colours. Return an empty list if no
    valid detections are found.
    """
    raise NotImplementedError("TODO: implement perception:detect_cubes")
