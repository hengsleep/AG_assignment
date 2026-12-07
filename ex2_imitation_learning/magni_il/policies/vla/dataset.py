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
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from ...config import VLAInputsConfig
from ...data.schema import ACTION_KEY, IMAGE_KEY, LIDAR_KEY, ROBOT_TYPE, SIDECAR_FILE, STATE_KEY, TASK_KEY
from ...data.windows_fixes import apply_windows_fixes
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
    # feature dictionary
    inputs.validate()
    variant = inputs.variant.strip().upper()
    img_dtype = "video" if use_videos else "image"
    img_names = ["height", "width", "channels"]

    features: dict[str, dict[str, Any]] = {
        IMAGE_KEY: {
            "dtype": img_dtype,
            "shape": tuple(int(x) for x in image_shape),
            "names": img_names,
        },
    }
    if variant == "B":
        s = int(inputs.lidar_image_size)
        features[LIDAR_IMAGE_KEY] = {
            "dtype": img_dtype,
            "shape": (s, s, 3),
            "names": img_names,
        }

    state_names = ["v", "w"] + [f"lidar_{i}" for i in range(max(0, inputs.state_dim - 2))]
    features[STATE_KEY] = {
        "dtype": "float32",
        "shape": (int(inputs.state_dim),),
        "names": state_names,
    }
    features[ACTION_KEY] = {
        "dtype": "float32",
        "shape": (2,),
        "names": ["v", "w"],
    }
    return features


def _to_hwc_uint8(img: Any) -> np.ndarray:
    """Convert a LeRobot image sample (CHW float [0, 1] or HWC uint8) to HWC uint8."""
    if isinstance(img, torch.Tensor):
        arr = img.detach().cpu().numpy()
    else:
        arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)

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
    #copy episode by episode
    src_root = Path(src_root)
    dst_root = Path(dst_root)
    if dst_root.exists():
        raise FileExistsError(f"destination dataset directory already exists: {dst_root}")

    inputs.validate()
    apply_windows_fixes()

    env_cfg = env_config_for_dataset(src_root)
    src_ds = open_dataset(src_root, repo_id=src_repo_id)

    img_feat = src_ds.features[IMAGE_KEY]
    image_shape = tuple(int(x) for x in img_feat["shape"])
    use_videos = img_feat.get("dtype") == "video"
    fps = int(src_ds.fps)

    features = vla_features(inputs, image_shape=image_shape, use_videos=use_videos)
    dst_ds = LeRobotDataset.create(
        repo_id=dst_repo_id,
        fps=fps,
        features=features,
        root=dst_root,
        robot_type=ROBOT_TYPE,
        use_videos=use_videos,
    )

    episodes_meta = src_ds.meta.episodes
    num_episodes = len(episodes_meta)
    for ep_idx in range(num_episodes):
        ep_info = episodes_meta[ep_idx]
        from_idx = int(ep_info["dataset_from_index"])
        to_idx = int(ep_info["dataset_to_index"])

        for global_idx in range(from_idx, to_idx):
            row = src_ds[global_idx]
            img = _to_hwc_uint8(row[IMAGE_KEY])
            lidar = np.asarray(row[LIDAR_KEY], dtype=np.float32).reshape(-1)
            vel = np.asarray(row[STATE_KEY], dtype=np.float32).reshape(-1)
            action = np.asarray(row[ACTION_KEY], dtype=np.float32).reshape(-1)
            task = str(row[TASK_KEY])

            obs = vla_observation(img, lidar, vel, inputs, env_cfg.lidar)
            frame: dict[str, Any] = {
                **obs,
                ACTION_KEY: action,
                TASK_KEY: task,
            }
            dst_ds.add_frame(frame)

        dst_ds.save_episode()
        log(f"converted episode {ep_idx + 1}/{num_episodes} ({to_idx - from_idx} frames)")

    dst_ds.finalize()

    src_sidecar = src_root / SIDECAR_FILE
    if src_sidecar.is_file():
        dst_sidecar = dst_root / SIDECAR_FILE
        dst_sidecar.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_sidecar, dst_sidecar)

    src_splits = src_root / SPLITS_FILE
    if src_splits.is_file():
        shutil.copy2(src_splits, dst_root / SPLITS_FILE)

    settings = VLASettings(
        inputs=inputs,
        sensors=env_cfg.sensor_settings(),
        source_root=str(src_root),
    )
    write_settings(dst_root / SETTINGS_FILE, settings)

    return dst_root