"""Task 3 - running a trained ACT on the robot.

:class:`ACTPolicy` implements the :class:`~magni_il.policies.base.Policy`
interface: one :class:`~magni_il.policies.base.PolicyObservation` in, one
``[v, w]`` out.  It applies **the same preprocessing as training** (the
:class:`~magni_il.dataset.normalization.Preprocessor` stored in the
checkpoint), runs the model with ``z = 0``, converts the normalised chunk back
to physical units and executes it with a :class:`~magni_il.policies.act.executor.ChunkExecutor`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ...config import ExecutionConfig
from ...dataset.normalization import Preprocessor
from ..base import PolicyObservation
from .checkpoint import load_act_checkpoint
from .executor import ChunkExecutor
from .model import ACTModel


class ACTPolicy:
    """Deployment wrapper around an :class:`ACTModel`.

    Parameters: the model, the preprocessor it was trained with, the action
    limits ``action_low`` / ``action_high`` (``[v, w]``), the execution settings
    and the torch device. The constructor moves the model to ``device`` and
    puts it in evaluation mode, and creates ``self.executor`` - a
    :class:`ChunkExecutor` with ``model.chunk_size`` and ``execution``'s mode,
    ``n_exec`` and ``m``. ``self.model``, ``self.preprocessor`` and
    ``self.execution`` keep the arguments.
    """

    def __init__(self, model: ACTModel, preprocessor: Preprocessor, action_low: Sequence[float],
                 action_high: Sequence[float], execution: ExecutionConfig | None = None,
                 device: str | torch.device = "cpu") -> None:
        # TODO(student): store, model to device / eval, executor
        raise NotImplementedError("TODO(student): store, model to device / eval, executor")

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, execution: ExecutionConfig | None = None,
                        device: str | torch.device = "cpu") -> "ACTPolicy":
        """Load a checkpoint written by :func:`~magni_il.policies.act.checkpoint.save_act_checkpoint`.

        ``execution=None`` uses the execution settings stored in the checkpoint.
        """
        # TODO(student): load_act_checkpoint -> ACTPolicy
        raise NotImplementedError("TODO(student): load_act_checkpoint -> ACTPolicy")

    def preprocess(self, obs: PolicyObservation) -> dict[str, torch.Tensor]:
        """A batch of one, exactly as the ``"act"`` loader prepares a sample.

        ``image`` ``(1, 3, h, w)`` from the ``uint8 (H, W, 3)`` camera image,
        ``lidar`` ``(1, n)`` from the ranges in metres, ``state`` ``(1, 2)`` the
        normalised measured velocity - all ``float32`` on ``self.device``.
        """
        # TODO(student): the three preprocessing transforms
        raise NotImplementedError("TODO(student): the three preprocessing transforms")

    @torch.no_grad()
    def predict_chunk(self, obs: PolicyObservation) -> np.ndarray:
        """The model's chunk for ``obs`` in physical units: ``(K, 2)`` ``float64``.

        ``z = 0``; normalised actions are converted back with
        ``preprocessor.action.denormalize``, non-finite values become ``0`` (stop)
        and the result is clipped to ``[action_low, action_high]``.
        """
        # TODO(student): preprocess, model, denormalise, sanitise
        raise NotImplementedError("TODO(student): preprocess, model, denormalise, sanitise")

    def reset(self) -> None:
        """New episode: reset the executor."""
        # TODO(student): reset the executor
        raise NotImplementedError("TODO(student): reset the executor")

    def act(self, obs: PolicyObservation) -> np.ndarray:
        """One control step: ``self.executor.step`` with a ``predict`` that calls
        :meth:`predict_chunk` on ``obs`` (so the camera image is only rendered when
        a prediction is needed); returns ``(2,)`` ``float64`` within the action limits."""
        # TODO(student): executor step
        raise NotImplementedError("TODO(student): executor step")
