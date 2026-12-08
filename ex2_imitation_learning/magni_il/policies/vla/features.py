"""Task 4 - turning the robot's sensors into SmolVLA inputs.

SmolVLA reads camera images, a short list of numbers (the "state", at most 32)
and an instruction. It has no LiDAR input, so you design how the scan gets in:

* variant ``B``: as an **image**, given to SmolVLA as a second camera (:func:`lidar_image`);
* variant ``C``: as **numbers in the state**, after ``[v, w]`` (:func:`lidar_state`).

Variant ``A`` uses the camera only. The same functions build the training data
and run the trained policy, so both always see identical inputs.
"""
from __future__ import annotations

import numpy as np

from ...config import LidarSensorConfig, VLAInputsConfig
from ...data.schema import IMAGE_KEY, STATE_KEY
from ...sim.lidar import beam_angles
from .settings import LIDAR_IMAGE_KEY


def _clean_ranges(ranges: np.ndarray, lidar_cfg: LidarSensorConfig) -> np.ndarray:
    """Sanitize a 1D LiDAR scan to finite floats in ``[0, max_range]``."""
    max_r = float(lidar_cfg.max_range)
    arr = np.asarray(ranges, dtype=np.float32).reshape(-1)
    arr = np.where(np.isfinite(arr), arr, max_r)
    return np.clip(arr, 0.0, max_r).astype(np.float32)

def lidar_state(ranges: np.ndarray, lidar_cfg: LidarSensorConfig, size: int) -> np.ndarray:
    """Your summary of one scan as ``size`` numbers (variant C).

    ``ranges`` is one scan as recorded (metres, one value per beam, in the order
    of ``beam_angles(lidar_cfg)``; readings may be missing: ``inf`` or ``nan``).
    Returns a finite ``float32`` array of shape ``(size,)``; the same scan always
    gives the same values.
    """

    if not isinstance(size, (int, np.integer)) or not 1 <= size <= 30:
        raise ValueError("LiDAR state size must be in [1, 30]")
    r = np.asarray(ranges, dtype=np.float32)
    if r.shape != (lidar_cfg.num_beams,):
        raise ValueError("scan shape differs from sensor settings")
    r = np.clip(np.where(np.isfinite(r), r, lidar_cfg.max_range), lidar_cfg.min_range, lidar_cfg.max_range)
    # Angular sectors retain the nearest return, rather than averaging away obstacles.
    boundaries = np.linspace(0, len(r), size + 1)
    values = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        lo, hi = int(np.floor(a)), min(len(r), max(int(np.ceil(b)), int(np.floor(a))+1))
        values.append(float(r[lo:hi].min()) / lidar_cfg.max_range)
    return np.asarray(values, dtype=np.float32)

    src_x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, size, dtype=np.float32)
    return np.interp(dst_x, src_x, clean).astype(np.float32)

def lidar_image(ranges: np.ndarray, lidar_cfg: LidarSensorConfig, size: int) -> np.ndarray:
    """Your picture of one scan (variant B).

    ``ranges`` as for :func:`lidar_state`. Returns a ``uint8`` RGB image of shape
    ``(size, size, 3)``; the same scan always gives the same picture.
    """

    if not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("image size must be positive")
    r = np.asarray(ranges, dtype=np.float32)
    if r.shape != (lidar_cfg.num_beams,):
        raise ValueError("scan shape differs from sensor settings")
    r = np.clip(np.where(np.isfinite(r), r, lidar_cfg.max_range), lidar_cfg.min_range, lidar_cfg.max_range)
    angles = beam_angles(lidar_cfg)
    image = np.zeros((size, size, 3), dtype=np.uint8)
    centre = (size-1)/2
    radius = centre * .95
    # Robot-centric view: forward is up, left is left. Grey rays mark observed free space.
    for distance, angle in zip(r, angles):
        length = float(distance) / lidar_cfg.max_range * radius
        x = centre - np.sin(angle)*length
        y = centre - np.cos(angle)*length
        t = np.linspace(0, 1, max(2, int(np.ceil(length))+1))
        xx = np.clip(np.rint(centre+(x-centre)*t).astype(int), 0, size-1)
        yy = np.clip(np.rint(centre+(y-centre)*t).astype(int), 0, size-1)
        image[yy, xx] = (55, 55, 55)
    # Draw returns after rays so later rays cannot erase obstacles.
    for distance, angle in zip(r, angles):
        if distance >= lidar_cfg.max_range:
            continue
        x = int(round(centre - np.sin(angle)*distance/lidar_cfg.max_range*radius))
        y = int(round(centre - np.cos(angle)*distance/lidar_cfg.max_range*radius))
        image[max(0,y-1):min(size,y+2), max(0,x-1):min(size,x+2)] = (255, 100, 40)
    c = int(round(centre))
    image[max(0,c-1):min(size,c+2), max(0,c-1):min(size,c+2)] = (40, 200, 255)
    return image

    free_mask = steps < clean[:, None]
    rows = np.rint(cy - (steps * cos_a / max_r) * radius).astype(np.int32)
    cols = np.rint(cx - (steps * sin_a / max_r) * radius).astype(np.int32)
    in_bounds = free_mask & (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
    img[rows[in_bounds], cols[in_bounds]] = (215, 225, 220)

    # Draw obstacle hits as 3x3 high-contrast red markers
    hit_mask = clean < (max_r - 1e-3)
    if np.any(hit_mask):
        hit_r = clean[hit_mask]
        hit_a = angles[hit_mask]
        h_rows = np.rint(cy - (hit_r * np.cos(hit_a) / max_r) * radius).astype(np.int32)
        h_cols = np.rint(cx - (hit_r * np.sin(hit_a) / max_r) * radius).astype(np.int32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr = h_rows + dr
                cc = h_cols + dc
                valid = (rr >= 0) & (rr < size) & (cc >= 0) & (cc < size)
                img[rr[valid], cc[valid]] = (240, 45, 45)

    # Draw robot center + forward heading indicator in blue
    rc, cc = int(round(cy)), int(round(cx))
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, ccc = rc + dr, cc + dc
            if 0 <= rr < size and 0 <= ccc < size:
                img[rr, ccc] = (40, 110, 255)
    if rc - 2 >= 0:
        img[rc - 2, cc] = (40, 110, 255)

    return img

def vla_observation(image: np.ndarray, lidar: np.ndarray, velocity: np.ndarray, inputs: VLAInputsConfig,
                    lidar_cfg: LidarSensorConfig) -> dict[str, np.ndarray]:
    """Everything SmolVLA sees at one step, under the dataset's feature names.

    * ``IMAGE_KEY``: the camera image, unchanged (``uint8``, height x width x 3);
    * ``LIDAR_IMAGE_KEY`` (variant B only): :func:`lidar_image`, ``inputs.lidar_image_size`` pixels square;
    * ``STATE_KEY``: ``float32``, ``[v, w]`` followed (variant C only) by
      :func:`lidar_state` with ``inputs.lidar_state_size`` values - ``inputs.state_dim`` values in all.
    """

    inputs.validate()
    state = np.asarray(velocity, dtype=np.float32).reshape(2)
    if inputs.uses_lidar_state:
        state = np.concatenate([state, lidar_state(lidar, lidar_cfg, inputs.lidar_state_size)])
    result = {IMAGE_KEY: image, STATE_KEY: state}
    if inputs.uses_lidar_image:
        result[LIDAR_IMAGE_KEY] = lidar_image(lidar, lidar_cfg, inputs.lidar_image_size)
    return result
