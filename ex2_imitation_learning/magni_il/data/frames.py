"""Task 1 - dataset schema and synchronised frame capture."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import EnvConfig
from ..sim.env import RawObservation
from .schema import ACTION_KEY, IMAGE_KEY, LIDAR_KEY, STATE_KEY, TASK_KEY


def dataset_features(env_cfg: EnvConfig, use_videos: bool = True) -> dict[str, dict[str, Any]]:
    """LeRobot feature specification of the Magni demonstrations.

    Returns a dict with exactly the four keys ``IMAGE_KEY``, ``LIDAR_KEY``,
    ``STATE_KEY`` and ``ACTION_KEY`` (the task string is not a feature: LeRobot
    stores it separately).  Every value is a dict with ``"dtype"``, ``"shape"``
    (a tuple) and ``"names"``:

    * image: dtype ``"video"`` if ``use_videos`` else ``"image"``, shape
      ``(height, width, 3)`` from ``env_cfg.camera``, names
      ``["height", "width", "channels"]``;
    * LiDAR: ``"float32"``, shape ``(env_cfg.lidar.num_beams,)``, names
      ``["beam_000", "beam_001", ...]`` (three digits, or more if needed);
    * state: ``"float32"``, shape ``(2,)``, names ``["v", "w"]`` (measured velocity);
    * action: ``"float32"``, shape ``(2,)``, names ``["v", "w"]`` (commanded velocity).
    """
    # TODO(student): build the feature dictionary
    raise NotImplementedError("TODO(student): build the feature dictionary")


def make_frame(raw: RawObservation, action: np.ndarray, instruction: str) -> dict[str, Any]:
    """One dataset frame from one synchronised observation and the action applied after it.

    Returns ``{IMAGE_KEY: uint8 (H, W, 3), LIDAR_KEY: float32 (N,), STATE_KEY:
    float32 (2,), ACTION_KEY: float32 (2,), TASK_KEY: str}`` where the image is
    ``raw.image``, the LiDAR scan ``raw.lidar``, the state ``raw.velocity`` and the
    task ``instruction``.  All arrays are new, C-contiguous copies, so changing
    ``raw`` or ``action`` afterwards never changes the frame.

    Raises ``ValueError`` if ``raw`` has no camera image, if the image is not
    ``(H, W, 3)``, if ``action`` does not hold exactly two finite numbers, if the
    LiDAR scan or the velocity contain non-finite values, or if ``instruction``
    is not a non-empty string.
    """
    # TODO(student): validate and copy the synchronised data
    raise NotImplementedError("TODO(student): validate and copy the synchronised data")
