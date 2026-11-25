"""Task 4 - a SmolVLA version of your dataset.

SmolVLA is fine-tuned with LeRobot's own training script, which reads a
LeRobotDataset directly. Its inputs differ from ACT's (see ``features.py``),
so you write a **derived dataset**: the same episodes, frame by frame, with the
inputs of the chosen variant. Your original recordings stay untouched.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ...config import VLAInputsConfig
from ...data.schema import ACTION_KEY, IMAGE_KEY, LIDAR_KEY, ROBOT_TYPE, SIDECAR_FILE, STATE_KEY, TASK_KEY
from ...dataset.episodes import env_config_for_dataset, open_dataset
from ...paths import DEFAULT_REPO_ID
from .features import vla_observation
from .settings import LIDAR_IMAGE_KEY, SETTINGS_FILE, VLASettings, write_settings

SPLITS_FILE = "splits.json"


def vla_features(inputs: VLAInputsConfig, image_shape: tuple[int, int, int], use_videos: bool = True
                 ) -> dict[str, dict[str, Any]]:
    """LeRobot feature description of the derived dataset.

    * ``IMAGE_KEY``: the camera, ``image_shape`` (height, width, 3);
    * ``LIDAR_IMAGE_KEY`` (variant B): the LiDAR image, square;
    * ``STATE_KEY``: ``float32``, ``inputs.state_dim`` values; the first two named
      ``v``, ``w``, the others as you like (distinct names);
    * ``ACTION_KEY``: ``float32``, 2 values named ``v``, ``w``.

    Images are stored as ``"video"`` if ``use_videos``, otherwise ``"image"``,
    with names ``["height", "width", "channels"]``.
    """
    # TODO(student): feature dictionary
    raise NotImplementedError("TODO(student): feature dictionary")


def build_vla_dataset(src_root: str | Path, dst_root: str | Path, inputs: VLAInputsConfig, *,
                      src_repo_id: str = DEFAULT_REPO_ID, dst_repo_id: str = "local/magni_vla",
                      log: Callable[[str], None] = print) -> Path:
    """Write the derived dataset for ``inputs`` to ``dst_root`` (which must not exist yet).

    Implementation guidelines:
      Create a derived dataset at dst_root. The destination directory must not already exist.
      Process all source episodes in their original order, preserving their episode numbers.
      Preserve each frame's action and instruction (TASK_KEY), and generate its inputs using vla_observation with the source dataset's sensor settings.
      Preserve the source dataset's frame rate and image storage format, as well as its robot type (ROBOT_TYPE).
      Copy the episode notes (SIDECAR_FILE) and splits.json, if available.
      Save the dataset settings in the destination using write_settings.
      
    Returns:
      The destination path dst_root.

    Raises:
      FileExistsError if the destination directory already exists.
    """
    # TODO(student): copy episode by episode
    raise NotImplementedError("TODO(student): copy episode by episode")
