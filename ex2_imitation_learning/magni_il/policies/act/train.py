"""Task 3 - training ACT on your demonstrations.

``scripts/train_act.py`` calls :func:`train_act`, which ties together your
Task 2 data pipeline (splits, preprocessor, ``"act"`` loaders), the model, the
optimiser, offline and closed-loop validation and checkpointing.  The smaller
functions are specified separately so they can be checked on their own.

Offline validation uses the validation episodes of ``splits.json``;
closed-loop validation drives the policy in the **held-out layouts of your own
recordings** (:func:`magni_il.eval.validation_scenarios`).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from ...config import ACTConfig, ACTModelConfig, ACTTrainConfig, DatasetConfig, EnvConfig
from ...data.schema import read_sidecar
from ...dataset.episodes import env_config_for_dataset
from ...dataset.loaders import make_dataloaders
from ...dataset.normalization import Preprocessor
from ...dataset.splits import load_splits
from ...paths import DEFAULT_REPO_ID
from .checkpoint import save_act_checkpoint
from .layers import resolve_device, set_seed
from .model import ACTModel, act_loss


@dataclass
class TrainResult:
    best_checkpoint: Path
    last_checkpoint: Path
    history: list[dict[str, Any]] = field(default_factory=list)


def select_episodes(root: str | Path, splits: dict[str, Sequence[int]], episode_splits: Sequence[str]
                    ) -> dict[str, list[int]]:
    """Restrict ``splits`` (``{"train": [...], "val": [...]}``, episode indices) to
    episodes recorded on one of ``episode_splits`` (the sidecar field ``split``,
    e.g. ``("train",)`` for single-goal episodes only).

    Returns ``{"train": [...], "val": [...]}`` in the original order.  Indices
    without a sidecar record are dropped.  ``ValueError`` if no training episode
    is left.
    """
    # TODO(student): filter by recording split
    raise NotImplementedError("TODO(student): filter by recording split")


def build_model(cfg: ACTModelConfig, preprocessor: Preprocessor, env_cfg: EnvConfig, chunk_size: int) -> ACTModel:
    """An :class:`ACTModel` for the data the preprocessor produces.

    ``image_size`` = the preprocessor's image ``(height, width)``;
    ``lidar_beams`` = ``preprocessor.lidar.num_outputs``; ``lidar_circular`` =
    ``env_cfg.lidar.fov_deg >= 360``.
    """
    # TODO(student): derive the input sizes
    raise NotImplementedError("TODO(student): derive the input sizes")


def make_optimizer(model: ACTModel, cfg: ACTTrainConfig) -> torch.optim.AdamW:
    """``AdamW`` with two parameter groups, in this order:

    1. every trainable parameter **outside** ``model.image_encoder.backbone``, learning rate ``cfg.lr``;
    2. the trainable parameters of ``model.image_encoder.backbone``, learning rate ``cfg.lr_backbone``.

    Both use ``weight_decay=cfg.weight_decay``.  Parameters with
    ``requires_grad=False`` are left out.
    """
    # TODO(student): two parameter groups
    raise NotImplementedError("TODO(student): two parameter groups")


def lr_factor(step: int, cfg: ACTTrainConfig) -> float:
    """Learning-rate multiplier for optimiser step ``step`` (0-based): a linear warm-up
    ``min(1, (step + 1) / cfg.warmup_steps)``, then ``1``; always ``1`` if
    ``cfg.warmup_steps == 0``.  (Use it with ``torch.optim.lr_scheduler.LambdaLR``.)"""
    # TODO(student): linear warm-up
    raise NotImplementedError("TODO(student): linear warm-up")


def train_step(model: ACTModel, batch: dict[str, Any], optimizer: torch.optim.Optimizer, cfg: ACTTrainConfig,
               device: torch.device | str) -> dict[str, float]:
    """One optimisation step on an ``"act"`` batch.

    ``model.train()``; move ``image``, ``lidar``, ``state``, ``actions`` and
    ``action_is_pad`` to ``device``; forward **with** the target actions (CVAE
    posterior); :func:`act_loss` with ``cfg.kl_weight``; ``optimizer.zero_grad()``,
    ``backward()``, clip the gradient norm to ``cfg.grad_clip``
    (``torch.nn.utils.clip_grad_norm_``), ``optimizer.step()``.

    Returns plain floats ``{"loss", "l1", "kl", "grad_norm"}`` (``grad_norm``:
    the total norm before clipping).
    """
    # TODO(student): forward, loss, backward, clip, step
    raise NotImplementedError("TODO(student): forward, loss, backward, clip, step")


@torch.no_grad()
def validate(model: ACTModel, loader, device: torch.device | str, max_batches: int | None = None
             ) -> dict[str, float]:
    """Offline validation as deployed: ``model.eval()``, predict with ``z = 0`` (no
    target actions given) and measure the L1 error to the targets.

    Returns ``{"val_l1": ...}``: the mean absolute error over **all non-padded**
    ``(sample, k)`` positions and both action dimensions of the first
    ``max_batches`` batches (all if ``None``), every position weighted equally
    (not a mean of per-batch means).  The model is left in evaluation mode.
    """
    # TODO(student): weighted mean over valid positions
    raise NotImplementedError("TODO(student): weighted mean over valid positions")


def train_act(root: str | Path, out_dir: str | Path, act_cfg: ACTConfig, ds_cfg: DatasetConfig, *,
              splits: dict[str, Sequence[int]] | None = None, env_cfg: EnvConfig | None = None,
              repo_id: str = DEFAULT_REPO_ID, device: str | None = None,
              log: Callable[[str], None] = print) -> TrainResult:
    """Train ACT on the dataset at ``root`` and write checkpoints to ``out_dir``.

    1. ``set_seed(act_cfg.train.seed)``; ``device = resolve_device(device or act_cfg.train.device)``;
       ``env_cfg`` defaults to ``env_config_for_dataset(root)`` and ``splits`` to
       ``load_splits(root / "splits.json")``; keep only ``act_cfg.train.episode_splits``
       (:func:`select_episodes`).
    2. Your Task 2 loaders: ``make_dataloaders(root, ds_cfg, ..., fmt="act", env_cfg=env_cfg,
       seed=act_cfg.train.seed, repo_id=repo_id)``; the chunk length is ``ds_cfg.chunk_size``.
    3. :func:`build_model` on ``device``, :func:`make_optimizer`, ``LambdaLR`` with :func:`lr_factor`.
    4. ``act_cfg.train.steps`` calls of :func:`train_step` (restart the training loader
       whenever it is exhausted; step the scheduler after every step).  Every
       ``log_every`` steps append ``{"step", "loss", "l1", "kl", "grad_norm", "lr"}``
       (means since the previous entry, ``lr`` of the first group) to the history and
       ``log`` a line.
    5. **Validation** (only if there are validation episodes), every ``val_every``
       steps and after the last step: :func:`validate` (``val_batches``) ->
       history entry ``{"step", "val_l1"}``.  **Closed loop**, if
       ``closed_loop_every > 0``: every ``closed_loop_every`` steps and after the last
       step, run an :class:`~magni_il.policies.act.policy.ACTPolicy` around the
       model (``act_cfg.execution``) with :class:`~magni_il.eval.runner.Evaluator`
       ``(env_cfg)`` on the first ``closed_loop_episodes`` of
       ``validation_scenarios(root, val_episodes, splits=episode_splits, env_cfg=env_cfg)``
       -> history entry ``{"step", "cl_success_rate", "cl_collision_rate"}`` (also
       compute ``val_l1`` at these steps).  Return the model to training mode afterwards.
    6. **Checkpoints** with :func:`~magni_il.policies.act.checkpoint.save_act_checkpoint`
       (``preprocessor``, ``act_cfg.execution``, ``env_cfg``; metadata at least
       ``step``, the latest validation results, ``root``, the training and
       validation episode lists, ``act_cfg.to_dict()``, ``ds_cfg.to_dict()``):
       ``out_dir/last.pt`` every ``checkpoint_every`` steps and after the last step;
       ``out_dir/best.pt`` whenever the selection score improves - with closed-loop
       validation the pair (``cl_success_rate`` higher, then ``val_l1`` lower) after
       each closed-loop run, otherwise ``val_l1`` (lower) after each validation.
       Without validation episodes ``best.pt`` is the final model.
    7. Write the history to ``out_dir/history.jsonl`` (one JSON object per line).

    Returns :class:`TrainResult`.
    """
    # TODO(student): the training loop
    raise NotImplementedError("TODO(student): the training loop")

