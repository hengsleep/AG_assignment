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
    #your LiDAR summary
    if size <= 0:
        return np.zeros((0,), dtype=np.float32)

    clean = _clean_ranges(ranges, lidar_cfg)
    n = clean.shape[0]
    if n == 0:
        return np.full((size,), float(lidar_cfg.max_range), dtype=np.float32)
    if n == size:
        return clean
    if n > size:
        sectors = np.array_split(clean, size)
        return np.asarray([float(s.min()) for s in sectors], dtype=np.float32)

    src_x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, size, dtype=np.float32)
    return np.interp(dst_x, src_x, clean).astype(np.float32)

def lidar_image(ranges: np.ndarray, lidar_cfg: LidarSensorConfig, size: int) -> np.ndarray:
    """Your picture of one scan (variant B).

    ``ranges`` as for :func:`lidar_state`. Returns a ``uint8`` RGB image of shape
    ``(size, size, 3)``; the same scan always gives the same picture.
    """
    #  your LiDAR image
    img = np.full((size, size, 3), (28, 30, 36), dtype=np.uint8)
    if size <= 0:
        return img

    clean = _clean_ranges(ranges, lidar_cfg)
    angles = np.asarray(beam_angles(lidar_cfg), dtype=np.float32).reshape(-1)
    max_r = max(float(lidar_cfg.max_range), 1e-6)

    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    radius = max((size - 3) / 2.0, 1.0)

    # Raycast free space (robot faces up: +x_fwd -> -row, +y_left -> -col)
    steps = np.linspace(0.0, max_r, size, dtype=np.float32)[None, :]  # (1, S)
    cos_a = np.cos(angles)[:, None]  # (N, 1)
    sin_a = np.sin(angles)[:, None]  # (N, 1)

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
    # assemble the dictionary
    variant = inputs.variant.strip().upper()
    obs: dict[str, np.ndarray] = {
        IMAGE_KEY: np.asarray(image, dtype=np.uint8),
    }
    if variant == "B":
        obs[LIDAR_IMAGE_KEY] = lidar_image(lidar, lidar_cfg, inputs.lidar_image_size)

    vel = np.asarray(velocity, dtype=np.float32).reshape(-1)
    if variant == "C":
        extra = lidar_state(lidar, lidar_cfg, inputs.lidar_state_size)
        obs[STATE_KEY] = np.concatenate([vel, extra], axis=0).astype(np.float32)
    else:
        obs[STATE_KEY] = vel.astype(np.float32)

    return obs