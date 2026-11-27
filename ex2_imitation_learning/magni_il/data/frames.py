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
    camera = env_cfg.camera
    n = env_cfg.lidar.num_beams
    return {
        IMAGE_KEY: dict(dtype="video" if use_videos else "image", shape=(camera.height, camera.width, 3),
                        names=["height", "width", "channels"]),
        LIDAR_KEY: dict(dtype="float32", shape=(n,), names=[f"beam_{i:03d}" for i in range(n)]),
        STATE_KEY: dict(dtype="float32", shape=(2,), names=["v", "w"]),
        ACTION_KEY: dict(dtype="float32", shape=(2,), names=["v", "w"]),
    }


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
    image = np.asarray(raw.image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an RGB camera image")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    frame = {IMAGE_KEY: np.array(image, dtype=np.uint8, order="C", copy=True), TASK_KEY: instruction}
    for key, values in ((LIDAR_KEY, raw.lidar), (STATE_KEY, raw.velocity), (ACTION_KEY, action)):
        array = np.array(values, dtype=np.float32, order="C", copy=True)
        array.shape = (-1,) if key == LIDAR_KEY else (2,)
        if not np.isfinite(array).all():
            raise ValueError(f"{key} contains non-finite values")
        frame[key] = array
    return frame
