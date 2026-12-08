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
