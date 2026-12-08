"""Task 4 - a SmolVLA version of your dataset.

SmolVLA is fine-tuned with LeRobot's own training script, which reads a
LeRobotDataset directly. Its inputs differ from ACT's (see ``features.py``),
so you write a **derived dataset**: the same episodes, frame by frame, with the
inputs of the chosen variant. Your original recordings stay untouched.
"""
from __future__ import annotations

import shutil
import json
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

    inputs.validate()
    image_dtype = "video" if use_videos else "image"
    features = {IMAGE_KEY: {"dtype": image_dtype, "shape": tuple(image_shape), "names": ["height", "width", "channels"]},
                STATE_KEY: {"dtype": "float32", "shape": (inputs.state_dim,), "names": ["v", "w"] + [f"lidar_{i}" for i in range(inputs.state_dim-2)]},
                ACTION_KEY: {"dtype": "float32", "shape": (2,), "names": ["v", "w"]}}
    if inputs.uses_lidar_image:
        features[LIDAR_IMAGE_KEY] = {"dtype": image_dtype, "shape": (inputs.lidar_image_size, inputs.lidar_image_size, 3), "names": ["height", "width", "channels"]}
    return features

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

    src_root, dst_root = Path(src_root), Path(dst_root)
    if dst_root.exists():
        raise FileExistsError(dst_root)
    from lerobot.datasets import LeRobotDataset
    source = open_dataset(src_root, src_repo_id)
    env_cfg = env_config_for_dataset(src_root)
    image_feature = source.meta.features[IMAGE_KEY]
    use_videos = image_feature["dtype"] == "video"
    features = vla_features(inputs, tuple(image_feature["shape"]), use_videos)
    destination = LeRobotDataset.create(repo_id=dst_repo_id, root=dst_root, fps=source.meta.fps,
                                       robot_type=ROBOT_TYPE, features=features, use_videos=use_videos)
    def array(value):
        return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    current = None
    try:
        for index in range(len(source)):
            row = source[index]
            episode = int(row["episode_index"])
            if episode != current:
                if current is not None:
                    destination.save_episode()
                    log(f"saved episode {current}")
                if episode != (0 if current is None else current+1):
                    raise ValueError("source episodes must be contiguous and ordered from zero")
                current = episode
            image = array(row[IMAGE_KEY])
            if image.shape[0] == 3 and image.dtype != np.uint8:
                image = np.rint(np.clip(image.transpose(1,2,0),0,1)*255).astype(np.uint8)
            frame = vla_observation(image, array(row[LIDAR_KEY]), array(row[STATE_KEY]), inputs, env_cfg.lidar)
            frame[ACTION_KEY] = array(row[ACTION_KEY]).astype(np.float32)
            frame[TASK_KEY] = row[TASK_KEY]
            destination.add_frame(frame)
        if current is not None:
            destination.save_episode()
    finally:
        destination.finalize()
    for relative in (SIDECAR_FILE, SPLITS_FILE):
        src, dst = src_root / relative, dst_root / relative
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    # LeRobot normalizes from meta/stats.json even when episodes are filtered.
    # Exclude held-out episodes from those aggregate statistics in this derived copy.
    if (src_root / SPLITS_FILE).is_file():
        _training_only_stats(dst_root, src_root)
    write_settings(dst_root / SETTINGS_FILE, VLASettings(inputs, env_cfg.sensor_settings(), str(src_root)))
    return dst_root


def _training_only_stats(dst_root: Path, src_root: Path) -> None:
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import aggregate_stats
    from ...data.schema import read_sidecar
    from ...dataset.splits import load_splits, check_no_leakage
    from ...dataset.episodes import load_episode_table

    splits = load_splits(src_root / SPLITS_FILE)
    check_no_leakage(splits, load_episode_table(src_root), ("train", "train_multi"))
    allowed = {int(r["episode_index"]) for r in read_sidecar(src_root)
               if r.get("outcome") == "success" and r.get("split") in ("train", "train_multi")}
    train = set(splits["train"]) & allowed
    stats, included = [], []
    for path in sorted((dst_root / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            if int(row["episode_index"]) not in train:
                continue
            episode = {}
            for key, value in row.items():
                if key.startswith("stats/"):
                    feature, stat = key[len("stats/"):].rsplit("/", 1)
                    episode.setdefault(feature, {})[stat] = np.asarray(value)
            if not episode:
                raise ValueError("missing training-episode statistics")
            stats.append(episode)
            included.append(int(row["episode_index"]))
    if not stats:
        raise ValueError("no successful training episodes for VLA normalization")
    merged = aggregate_stats(stats)
    payload = {key: {stat: np.asarray(value).tolist() for stat, value in item.items()}
               for key, item in merged.items()}
    (dst_root / "meta/stats.json").write_text(json.dumps(payload), encoding="utf-8")
    (dst_root / "meta/normalization_episodes.json").write_text(
        json.dumps({"train_episodes": sorted(included), "validation_excluded": True}), encoding="utf-8")
