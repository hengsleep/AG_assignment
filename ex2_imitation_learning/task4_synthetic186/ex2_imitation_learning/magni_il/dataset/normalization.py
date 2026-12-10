"""Task 2 - preprocessing and normalisation of observations and actions.

One :class:`Preprocessor` turns raw dataset values into network inputs and
targets (and normalised actions back into ``[v, w]``). It is built from
``configs/dataset.yaml`` and, for ``mean_std`` normalisation, statistics of the
**training episodes only**; :meth:`Preprocessor.to_dict` stores everything that
defines it, so a trained policy can rebuild exactly the same transform at
evaluation time.

All transforms take and return ``torch.Tensor`` and work on any number of
leading batch dimensions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..actions import ActionSpec
from ..config import DatasetConfig, EnvConfig
from ..data.schema import ACTION_KEY, LIDAR_KEY, STATE_KEY

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STAT_KEYS = (LIDAR_KEY, STATE_KEY, ACTION_KEY)


class BoundsNormalizer:
    """Affine map of the box ``[low, high]`` onto ``[-1, 1]`` (per dimension).

    ``normalize(x) = 2 (x - low) / (high - low) - 1`` and ``denormalize`` its
    exact inverse.  Values outside the box map outside ``[-1, 1]`` (no clipping).
    ``low`` and ``high`` are 1-D sequences of equal length with ``high > low``
    everywhere (``ValueError`` otherwise).
    """

    def __init__(self, low: Sequence[float], high: Sequence[float]) -> None:
        self.low, self.high = torch.as_tensor(low, dtype=torch.float32), torch.as_tensor(high, dtype=torch.float32)
        if self.low.ndim != 1 or self.low.shape != self.high.shape or not torch.all(self.high > self.low):
            raise ValueError("invalid bounds")

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * (x - self.low.to(x)) / (self.high.to(x) - self.low.to(x)) - 1

    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        return (y + 1) * (self.high.to(y) - self.low.to(y)) / 2 + self.low.to(y)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "bounds", "low": self.low.tolist(), "high": self.high.tolist()}


class MeanStdNormalizer:
    """Standardisation ``(x - mean) / std`` with ``std`` floored at ``eps``.

    ``mean`` and ``std`` are 1-D sequences of equal length; ``denormalize`` is
    the exact inverse of ``normalize`` (with the floored std).
    """

    def __init__(self, mean: Sequence[float], std: Sequence[float], eps: float = 1e-6) -> None:
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)
        if self.mean.ndim != 1 or self.mean.shape != self.std.shape or eps <= 0:
            raise ValueError("invalid mean/std")
        self.eps = eps
        self.std = self.std.clamp_min(eps)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x)) / self.std.to(x)

    def denormalize(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std.to(y) + self.mean.to(y)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "mean_std", "mean": self.mean.tolist(), "std": self.std.tolist(), "eps": self.eps}


def normalizer_from_dict(d: dict[str, Any]) -> BoundsNormalizer | MeanStdNormalizer:
    """Rebuild a normaliser written by ``to_dict`` (provided)."""
    if d["type"] == "bounds":
        return BoundsNormalizer(d["low"], d["high"])
    if d["type"] == "mean_std":
        return MeanStdNormalizer(d["mean"], d["std"], d.get("eps", 1e-6))
    raise ValueError(f"unknown normaliser type {d['type']!r}")


class LidarPreprocessor:
    """Raw ranges ``(..., raw_beams)`` in metres -> normalised features ``(..., beams)``.

    1. non-finite readings become ``max_range``; then clip to ``[min_range, max_range]``;
    2. if ``beams`` is given, it must divide ``raw_beams`` (``ValueError`` otherwise):
       output beam ``i`` is the **minimum** of raw beams ``i*k ... i*k+k-1``
       (``k = raw_beams // beams``) - min-pooling keeps the closest obstacle of
       each sector, averaging would hide thin obstacles;
    3. ``mode="linear"``: ``r / max_range`` (in ``(0, 1]``); ``mode="inverse"``:
       ``min_range / r`` (in ``[min_range / max_range, 1]``, large for near obstacles).
       Other modes: ``ValueError``.

    The output is ``float32``.  :attr:`num_outputs` is the number of output beams.
    """

    def __init__(self, raw_beams: int, min_range: float, max_range: float, mode: str = "linear",
                 beams: int | None = None) -> None:
        if raw_beams < 1 or not 0 < min_range < max_range or mode not in ("linear", "inverse"):
            raise ValueError("invalid LiDAR configuration")
        if beams is not None and (beams < 1 or raw_beams % beams):
            raise ValueError("output beams must divide raw beams")
        self.raw_beams, self.min_range, self.max_range = raw_beams, min_range, max_range
        self.mode, self.beams = mode, beams

    @property
    def num_outputs(self) -> int:
        return self.beams or self.raw_beams

    def __call__(self, ranges: torch.Tensor) -> torch.Tensor:
        r = ranges.float()
        r = torch.where(torch.isfinite(r), r, self.max_range).clamp(self.min_range, self.max_range)
        r = r.reshape(*r.shape[:-1], self.num_outputs, self.raw_beams // self.num_outputs).amin(-1)
        return r / self.max_range if self.mode == "linear" else self.min_range / r

    def to_dict(self) -> dict[str, Any]:
        return {"raw_beams": self.raw_beams, "min_range": self.min_range, "max_range": self.max_range,
                "mode": self.mode, "beams": self.beams}


class ImagePreprocessor:
    """Camera images -> ``float32 (..., 3, height, width)`` network input.

    Accepts ``uint8 (..., H, W, 3)`` (values 0-255) or floating ``(..., 3, H, W)``
    already in ``[0, 1]`` (what LeRobot returns).  Steps: to float in ``[0, 1]``,
    channels first; resize to ``(height, width)`` with bilinear interpolation and
    antialiasing (``torch.nn.functional.interpolate``, ``align_corners=False``)
    unless the size already matches; then, for ``normalization="imagenet"``,
    subtract ``IMAGENET_MEAN`` and divide by ``IMAGENET_STD`` per channel
    (``"unit"``: nothing more).  Other values: ``ValueError``.
    """

    def __init__(self, height: int, width: int, normalization: str = "imagenet") -> None:
        if normalization not in ("imagenet", "unit") or min(height, width) < 1:
            raise ValueError("invalid image configuration")
        self.height, self.width, self.normalization = height, width, normalization

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        x = image.movedim(-1, -3).float() / 255 if image.dtype == torch.uint8 else image.float()
        leading = x.shape[:-3]
        if x.shape[-2:] != (self.height, self.width):
            x = F.interpolate(x.reshape(-1, *x.shape[-3:]), size=(self.height, self.width),
                              mode="bilinear", align_corners=False, antialias=True)
            x = x.reshape(*leading, 3, self.height, self.width)
        if self.normalization == "imagenet":
            x = (x - x.new_tensor(IMAGENET_MEAN).view(3, 1, 1)) / x.new_tensor(IMAGENET_STD).view(3, 1, 1)
        return x

    def to_dict(self) -> dict[str, Any]:
        return {"height": self.height, "width": self.width, "normalization": self.normalization}


def compute_stats(dataset, episodes: Sequence[int]) -> dict[str, dict[str, list[float]]]:
    """Mean / std / min / max of LiDAR, state and action over the given episodes only.

    ``dataset`` is a ``LeRobotDataset``; read the tabular columns
    (``dataset.hf_dataset``, no video decoding) and use only rows whose
    ``episode_index`` is in ``episodes`` (``ValueError`` if that leaves no row).
    Returns ``{key: {"mean": [...], "std": [...], "min": [...], "max": [...]}}``
    for ``key`` in ``STAT_KEYS``, statistics per dimension, population std (ddof=0).
    LeRobot's own ``meta/stats.json`` covers *all* episodes - using it for
    normalisation would leak validation data into training.
    """
    table = dataset.hf_dataset.select_columns(["episode_index", *STAT_KEYS]).with_format("numpy")[:]
    mask = np.isin(np.asarray(table["episode_index"]).reshape(-1), list(episodes))
    if not mask.any():
        raise ValueError("no selected frames")
    result = {}
    for key in STAT_KEYS:
        x = np.asarray(table[key], dtype=np.float64)[mask]
        result[key] = {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
                       "min": x.min(0).tolist(), "max": x.max(0).tolist()}
    return result


class Preprocessor:
    """Everything between dataset values and the network (provided container).

    Use :func:`build_preprocessor` to create one.
    """

    def __init__(self, image: ImagePreprocessor, lidar: LidarPreprocessor,
                 state: BoundsNormalizer | MeanStdNormalizer, action: BoundsNormalizer | MeanStdNormalizer,
                 config: dict[str, Any] | None = None) -> None:
        self.image, self.lidar, self.state, self.action = image, lidar, state, action
        self.config = dict(config or {})

    def to_dict(self) -> dict[str, Any]:
        return {"image": self.image.to_dict(), "lidar": self.lidar.to_dict(), "state": self.state.to_dict(),
                "action": self.action.to_dict(), "config": self.config}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Preprocessor":
        return cls(ImagePreprocessor(**d["image"]), LidarPreprocessor(**d["lidar"]),
                   normalizer_from_dict(d["state"]), normalizer_from_dict(d["action"]), d.get("config"))

    def save(self, path: str | Path) -> None:
        import json

        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        import json

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_preprocessor(cfg: DatasetConfig, env_cfg: EnvConfig,
                       stats: dict[str, dict[str, list[float]]] | None = None) -> Preprocessor:
    """Create the :class:`Preprocessor` described by ``cfg``.

    * image: ``ImagePreprocessor(*cfg.image_size, cfg.image_normalization)``;
    * LiDAR: ``LidarPreprocessor`` with ``env_cfg.lidar`` (``num_beams``,
      ``min_range``, ``max_range``), ``cfg.lidar_normalization`` and ``cfg.lidar_beams``;
    * state and action: ``"bounds"`` -> :class:`BoundsNormalizer` with the robot's
      action limits ``ActionSpec.from_control(env_cfg.control)`` (``low``/``high``)
      for both; ``"mean_std"`` -> :class:`MeanStdNormalizer` from
      ``stats[STATE_KEY]`` / ``stats[ACTION_KEY]`` (``ValueError`` if ``stats`` is ``None``).

    ``Preprocessor.config`` is ``cfg.to_dict()``.
    """
    spec = ActionSpec.from_control(env_cfg.control)
    normalizers = []
    for mode, key in ((cfg.state_normalization, STATE_KEY), (cfg.action_normalization, ACTION_KEY)):
        if mode == "bounds":
            normalizers.append(BoundsNormalizer(spec.low, spec.high))
        elif mode == "mean_std" and stats is not None:
            normalizers.append(MeanStdNormalizer(stats[key]["mean"], stats[key]["std"]))
        else:
            raise ValueError("invalid normalization or missing training statistics")
    return Preprocessor(ImagePreprocessor(*cfg.image_size, cfg.image_normalization),
                        LidarPreprocessor(env_cfg.lidar.num_beams, env_cfg.lidar.min_range,
                                          env_cfg.lidar.max_range, cfg.lidar_normalization, cfg.lidar_beams),
                        *normalizers, config=cfg.to_dict())
