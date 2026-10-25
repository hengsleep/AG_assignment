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
    x = np.asarray(rgb)
    if x.dtype.kind in "ui":
        x = x.astype(float) / np.iinfo(x.dtype).max
    x = np.clip(x[..., :3].astype(float), 0, 1)
    mx, mn = x.max(axis=2), x.min(axis=2)
    delta = mx - mn
    hue = np.zeros_like(mx)
    nz = delta > 1e-8
    r, g, b = x[...,0], x[...,1], x[...,2]
    m = nz & (mx == r); hue[m] = ((g[m]-b[m])/delta[m]) % 6
    m = nz & (mx == g); hue[m] = (b[m]-r[m])/delta[m] + 2
    m = nz & (mx == b); hue[m] = (r[m]-g[m])/delta[m] + 4
    hue /= 6
    sat = np.divide(delta, mx, out=np.zeros_like(delta), where=mx>1e-8)
    # Hue centres measured from the six rendered material colours; wrap-around red handled circularly.
    centers = {"red":0.0, "orange":0.075, "yellow":0.15, "green":0.34, "blue":0.60, "purple":0.79}
    out = []
    for color in colors:
        if color not in centers: continue
        dist = np.abs(hue-centers[color]); dist = np.minimum(dist, 1-dist)
        mask = (dist < (0.055 if color in ("orange", "yellow", "green") else 0.075)) & (sat > .28) & (mx > .12)
        # Close small holes, then label independently by requested color.
        mask = ndimage.binary_closing(mask, structure=np.ones((3,3)))
        labels, n = ndimage.label(mask)
        for k in range(1, n+1):
            yy, xx = np.nonzero(labels == k)
            area = len(xx)
            if area < 25: continue
            out.append(Detection(color, labels == k, (float(xx.mean()), float(yy.mean())), area))
    return out
