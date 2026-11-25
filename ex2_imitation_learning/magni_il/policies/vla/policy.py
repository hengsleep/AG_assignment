"""Task 4 - running a fine-tuned SmolVLA on the robot.

:class:`SmolVLAPolicyWrapper` drives the robot with a SmolVLA checkpoint, exactly like ACT: ``reset()``
    at the start of an episode, then ``act(observation)`` 20 times per second. It prepares the
    inputs as in the derived dataset, asks SmolVLA for a chunk of actions when it has none left, and
    returns them one by one.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ...actions import ActionSpec
from ...data.schema import STATE_KEY, TASK_KEY
from ..base import PolicyObservation
from .features import vla_observation
from .settings import VLASettings, find_settings


class SmolVLAPolicyWrapper:
    """A fine-tuned SmolVLA behind the common policy interface.

    Parameters
        policy: The trained LeRobot SmolVLAPolicy.
        preprocessor, postprocessor: The input and output processors associated with the policy, used to prepare observations and convert predicted actions into robot commands.
        settings: Configuration of the training data, represented by VLASettings.
        n_action_steps: Number of predicted actions to execute before requesting a new prediction. If None, use the value specified during training.
        seed: Random seed used to make predictions reproducible across runs.
        device: Device on which the model is executed.

    Implementation guidelines:
        Ensure that generated commands respect the robot's operating limits.
        Provide a reseed mechanism to ensure reproducible predictions across episodes, using the episode number together with the given seed.
        Keep track of the number of predictions made since the last reset through self.queries.
    """

    def __init__(self, policy: Any, preprocessor: Any, postprocessor: Any, settings: VLASettings, *,
                 n_action_steps: int | None = None, seed: int = 0, device: str | torch.device = "cpu") -> None:
        # TODO(student): store, limits, queue
        raise NotImplementedError("TODO(student): store, limits, queue")

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, *, n_action_steps: int | None = None, seed: int = 0,
                        device: str | torch.device = "cpu") -> "SmolVLAPolicyWrapper":
        """Load a checkpoint folder written by ``lerobot-train`` (the ``pretrained_model``
        folder) with its saved processors and its settings (``find_settings``)."""
        # TODO(student): LeRobot loading
        raise NotImplementedError("TODO(student): LeRobot loading")

    def reseed(self, seed: int) -> None:
        """Start a new series of episodes with base seed ``seed`` (episode counter back to 0)."""
        # TODO(student): seed and counter
        raise NotImplementedError("TODO(student): seed and counter")

    def reset(self) -> None:
        """New episode: forget queued actions, reset the model, seed the random noise."""
        # TODO(student): clear, reset, seed
        raise NotImplementedError("TODO(student): clear, reset, seed")

    def batch(self, obs: PolicyObservation) -> dict[str, Any]:
        """The model input for one observation, before the input processor.

        The entries of :func:`~magni_il.policies.vla.features.vla_observation`
        (images as ``float32`` tensors of shape ``(3, H, W)`` with values in ``[0, 1]``,
        the state as a ``float32`` tensor) plus the instruction under ``TASK_KEY``.
        """
        # TODO(student): features -> tensors
        raise NotImplementedError("TODO(student): features -> tensors")

    @torch.no_grad()
    def predict_chunk(self, obs: PolicyObservation) -> np.ndarray:
        """One prediction: ``(K, 2)`` actions in m/s and rad/s (``float64``), invalid
        values replaced by 0 (stop) and kept within the robot's limits."""
        # TODO(student): preprocess, predict, postprocess, sanitise
        raise NotImplementedError("TODO(student): preprocess, predict, postprocess, sanitise")

    def act(self, obs: PolicyObservation) -> np.ndarray:
        """The command for this step: the next queued action; when the queue is empty,
        predict a chunk and queue its first ``n_action_steps`` actions.  Only
        prediction steps look at the camera."""
        # TODO(student): queue
        raise NotImplementedError("TODO(student): queue")
