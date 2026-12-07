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
    # TODO(student): your LiDAR summary
    raise NotImplementedError("TODO(student): your LiDAR summary")


def lidar_image(ranges: np.ndarray, lidar_cfg: LidarSensorConfig, size: int) -> np.ndarray:
    """Your picture of one scan (variant B).

    ``ranges`` as for :func:`lidar_state`. Returns a ``uint8`` RGB image of shape
    ``(size, size, 3)``; the same scan always gives the same picture.
    """
    # TODO(student): your LiDAR image
    raise NotImplementedError("TODO(student): your LiDAR image")


def vla_observation(image: np.ndarray, lidar: np.ndarray, velocity: np.ndarray, inputs: VLAInputsConfig,
                    lidar_cfg: LidarSensorConfig) -> dict[str, np.ndarray]:
    """Everything SmolVLA sees at one step, under the dataset's feature names.

    * ``IMAGE_KEY``: the camera image, unchanged (``uint8``, height x width x 3);
    * ``LIDAR_IMAGE_KEY`` (variant B only): :func:`lidar_image`, ``inputs.lidar_image_size`` pixels square;
    * ``STATE_KEY``: ``float32``, ``[v, w]`` followed (variant C only) by
      :func:`lidar_state` with ``inputs.lidar_state_size`` values - ``inputs.state_dim`` values in all.
    """
    # TODO(student): assemble the dictionary
    raise NotImplementedError("TODO(student): assemble the dictionary")
