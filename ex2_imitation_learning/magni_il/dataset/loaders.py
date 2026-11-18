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
        # TODO(student): validate and open the LeRobotDataset with action chunks
        raise NotImplementedError("TODO(student): validate and open the LeRobotDataset with action chunks")

    def __len__(self) -> int:
        # TODO(student): number of frames
        raise NotImplementedError("TODO(student): number of frames")

    def __getitem__(self, i: int) -> dict[str, Any]:
        # TODO(student): one preprocessed sample
        raise NotImplementedError("TODO(student): one preprocessed sample")


def collate_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensors along a new batch dimension; ``str`` and ``int`` fields become lists / long tensors.

    Every sample must have the same keys.  ``task`` becomes a ``list[str]``,
    ``episode_index`` / ``frame_index`` ``int64`` tensors of shape ``(B,)``.
    """
    # TODO(student): stack a batch
    raise NotImplementedError("TODO(student): stack a batch")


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
    # TODO(student): filter episodes, fit the preprocessor, build the loaders
    raise NotImplementedError("TODO(student): filter episodes, fit the preprocessor, build the loaders")
