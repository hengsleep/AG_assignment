"""Task 2 - PyTorch datasets and data loaders for chunked imitation learning.

Two output formats share one implementation:

* ``fmt="act"`` - normalised tensors for your own models (Task 3, ACT)::

      image          float32 (3, h, w)    preprocessed camera image
      lidar          float32 (n,)          preprocessed LiDAR
      state          float32 (2,)          normalised measured velocity
      actions        float32 (K, 2)        normalised actions a_t ... a_{t+K-1}
      action_is_pad  bool    (K,)          True where t+k is past the end of the episode
      task           str                   instruction
      episode_index, frame_index   int

* ``fmt="vla"`` - LeRobot key names and **physical units** for pretrained
  vision-language-action policies (Task 4), which normalise inputs themselves::

      observation.images.front  float32 (3, h, w) in [0, 1] (resized, not normalised)
      observation.lidar         float32 (N,)  metres (cleaned and clipped, all raw beams)
      observation.state         float32 (2,)  measured [v, w]
      action                    float32 (K, 2) [v, w]
      action_is_pad             bool    (K,)
      task                      str
      episode_index, frame_index   int

Padded chunk positions (``action_is_pad``) hold copies of the episode's last
action, as LeRobot returns them; losses must ignore them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from ..config import DatasetConfig, EnvConfig
from ..data.schema import ACTION_KEY, IMAGE_KEY, LIDAR_KEY, STATE_KEY, TASK_KEY
from ..paths import DEFAULT_REPO_ID
from .episodes import env_config_for_dataset, load_episode_table, open_dataset
from .normalization import ImagePreprocessor, Preprocessor, build_preprocessor, compute_stats
from .transforms import Augmenter

FORMATS = ("act", "vla")


class NavChunkDataset(Dataset):
    """Frames of selected episodes with the next ``chunk_size`` actions.

    Parameters
    ----------
    root, repo_id:
        The LeRobotDataset.
    episodes:
        Episode indices to use (non-empty, ``ValueError`` otherwise).  Open the
        dataset with exactly these episodes and with
        ``delta_timestamps = {ACTION_KEY: [k / fps for k in range(chunk_size)]}``
        (``fps`` of the dataset), so LeRobot returns the action chunk and
        ``action_is_pad`` for every frame.
    preprocessor:
        Turns raw values into network inputs (format ``"act"``); for ``"vla"`` only
        its image size and LiDAR ranges are used.
    chunk_size:
        ``K >= 1`` (``ValueError`` otherwise).
    augmenter:
        Applied to every sample's image (in ``[0, 1]``) and LiDAR (in metres) before
        preprocessing; ``None`` for validation data.
    fmt:
        ``"act"`` or ``"vla"`` (``ValueError`` otherwise), see the module docstring.

    ``len(dataset)`` is the number of frames of the selected episodes.
    """

    def __init__(self, root: str | Path, episodes: Sequence[int], preprocessor: Preprocessor, chunk_size: int,
                 *, augmenter: Augmenter | None = None, fmt: str = "act", repo_id: str = DEFAULT_REPO_ID) -> None:
        self.root, self.repo_id = Path(root), repo_id
        self.preprocessor, self.augmenter = preprocessor, augmenter
        self.chunk_size, self.fmt = int(chunk_size), fmt
        if not episodes or self.chunk_size < 1 or fmt not in FORMATS:
            raise ValueError("invalid episodes, chunk size or format")
        from lerobot.datasets import LeRobotDatasetMetadata

        fps = LeRobotDatasetMetadata(repo_id, root=self.root).fps
        self.dataset = open_dataset(root, repo_id, episodes=list(episodes),
                                    delta_timestamps={ACTION_KEY: [k / fps for k in range(self.chunk_size)]})
        self.unit_image = ImagePreprocessor(preprocessor.image.height, preprocessor.image.width, "unit")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> dict[str, Any]:
        row = self.dataset[i]
        image = self.unit_image(row[IMAGE_KEY])
        lidar = row[LIDAR_KEY].float()
        lidar = torch.where(torch.isfinite(lidar), lidar, self.preprocessor.lidar.max_range)
        lidar = lidar.clamp(self.preprocessor.lidar.min_range, self.preprocessor.lidar.max_range)
        if self.augmenter is not None:
            image, lidar = self.augmenter.image(image), self.augmenter.lidar(lidar)
        result = {"task": row[TASK_KEY], "action_is_pad": row["action_is_pad"].bool(),
                  "episode_index": int(row["episode_index"]), "frame_index": int(row["frame_index"])}
        if self.fmt == "act":
            result.update(image=self.preprocessor.image(image), lidar=self.preprocessor.lidar(lidar),
                          state=self.preprocessor.state.normalize(row[STATE_KEY]),
                          actions=self.preprocessor.action.normalize(row[ACTION_KEY]))
        else:
            result.update({IMAGE_KEY: image, LIDAR_KEY: lidar,
                           STATE_KEY: row[STATE_KEY].float(), ACTION_KEY: row[ACTION_KEY].float()})
        return result


def collate_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensors along a new batch dimension; ``str`` and ``int`` fields become lists / long tensors.

    Every sample must have the same keys.  ``task`` becomes a ``list[str]``,
    ``episode_index`` / ``frame_index`` ``int64`` tensors of shape ``(B,)``.
    """
    if not samples or any(s.keys() != samples[0].keys() for s in samples):
        raise ValueError("empty or inconsistent samples")
    result = {}
    for key in samples[0]:
        values = [s[key] for s in samples]
        if isinstance(values[0], torch.Tensor):
            result[key] = torch.stack(values)
        elif isinstance(values[0], str):
            result[key] = values
        else:
            result[key] = torch.tensor(values, dtype=torch.int64)
    return result


def make_dataloaders(root: str | Path, cfg: DatasetConfig, splits: dict[str, Sequence[int]], *, fmt: str = "act",
                     env_cfg: EnvConfig | None = None, seed: int = 0, repo_id: str = DEFAULT_REPO_ID
                     ) -> tuple[DataLoader, DataLoader | None, Preprocessor]:
    """Training and validation loaders plus the preprocessor fitted on the training split.

    1. Keep only episodes of ``splits["train"]`` / ``splits["val"]`` whose outcome
       is in ``cfg.outcomes`` (episode table); ``ValueError`` if no training episode is left.
    2. ``env_cfg`` defaults to :func:`~magni_il.dataset.episodes.env_config_for_dataset`
       (the sensors the data was recorded with).
    3. If any normalisation is ``"mean_std"``: statistics with :func:`compute_stats`
       on the **training** episodes only; then :func:`build_preprocessor`.
    4. Training loader: :class:`NavChunkDataset` with an :class:`Augmenter`
       (``cfg.augmentation``, LiDAR ranges of ``env_cfg``, ``seed``), shuffled with a
       ``torch.Generator`` seeded with ``seed``; validation loader: no augmentation,
       no shuffling, or ``None`` if there are no validation episodes.  Both use
       ``cfg.batch_size``, ``cfg.num_workers``, ``cfg.chunk_size`` and :func:`collate_batch`.
    """
    from .splits import check_no_leakage

    table = load_episode_table(root, repo_id)
    env_cfg = env_cfg or env_config_for_dataset(root)
    check_no_leakage(splits, table, env_cfg.recordable_splits)
    allowed = {e.episode_index for e in table if e.outcome in cfg.outcomes}
    selected = {key: [i for i in splits[key] if i in allowed] for key in ("train", "val")}
    if not selected["train"]:
        raise ValueError("no training episodes")
    stats = None
    if "mean_std" in (cfg.action_normalization, cfg.state_normalization):
        stats = compute_stats(open_dataset(root, repo_id), selected["train"])
    pre = build_preprocessor(cfg, env_cfg, stats)
    augmenter = Augmenter(cfg.augmentation, env_cfg.lidar.max_range, env_cfg.lidar.min_range, seed)
    loaders = []
    for key in ("train", "val"):
        if not selected[key]:
            loaders.append(None)
            continue
        dataset = NavChunkDataset(root, selected[key], pre, cfg.chunk_size,
                                  augmenter=augmenter if key == "train" else None, fmt=fmt, repo_id=repo_id)
        loaders.append(DataLoader(dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                                  shuffle=key == "train",generator=torch.Generator().manual_seed(seed) if key == "train" else None,
                                  collate_fn=collate_batch))
    return loaders[0], loaders[1], pre
