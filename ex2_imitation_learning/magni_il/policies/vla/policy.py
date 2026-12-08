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
from ...data.schema import IMAGE_KEY, STATE_KEY, TASK_KEY
from ..act.train import resolve_device
from ..base import PolicyObservation
from .features import vla_observation
from .settings import LIDAR_IMAGE_KEY, RENAME_MAP, VLASettings, find_settings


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

        self.policy, self.preprocessor, self.postprocessor, self.settings = policy, preprocessor, postprocessor, settings
        self.device = torch.device(device)
        self.policy.to(self.device).eval()
        self.n_action_steps = int(policy.config.n_action_steps if n_action_steps is None else n_action_steps)
        if not 1 <= self.n_action_steps <= policy.config.chunk_size:
            raise ValueError("n_action_steps must be in [1, chunk_size]")
        self.env_cfg = settings.env_config()
        spec = ActionSpec.from_control(self.env_cfg.control)
        self.action_low, self.action_high = spec.low, spec.high
        self._queue = deque()
        self.queries = 0
        self.reseed(seed)

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, *, n_action_steps: int | None = None, seed: int = 0,
                        device: str | torch.device = "cpu") -> "SmolVLAPolicyWrapper":
        """Load a checkpoint folder written by ``lerobot-train`` (the ``pretrained_model``
        folder) with its saved processors and its settings (``find_settings``)."""

        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.configs.policies import PreTrainedConfig
        config = PreTrainedConfig.from_pretrained(str(checkpoint))
        config.device = str(device)
        policy = SmolVLAPolicy.from_pretrained(str(checkpoint), config=config)
        policy.config.device = str(device)
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": str(device)}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}})
        return cls(policy, pre, post, find_settings(checkpoint), n_action_steps=n_action_steps, seed=seed, device=device)

    def reseed(self, seed: int) -> None:
        """Start a new series of episodes with base seed ``seed`` (episode counter back to 0)."""

        self.seed = int(seed)
        self._episode = 0

    def reset(self) -> None:
        """New episode: forget queued actions, reset the model, seed the random noise."""

        self._queue.clear()
        self.queries = 0
        self.policy.reset()
        torch.manual_seed(self.seed + self._episode)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed + self._episode)
        self._episode += 1

    def batch(self, obs: PolicyObservation) -> dict[str, Any]:
        """The model input for one observation, before the input processor.

        The entries of :func:`~magni_il.policies.vla.features.vla_observation`
        (images as ``float32`` tensors of shape ``(3, H, W)`` with values in ``[0, 1]``,
        the state as a ``float32`` tensor) plus the instruction under ``TASK_KEY``.
        """

        if obs.image is None:
            raise ValueError("SmolVLA requires a camera image")
        features = vla_observation(obs.image, obs.lidar, obs.velocity, self.settings.inputs, self.env_cfg.lidar)
        result = {}
        for key, value in features.items():
            tensor = torch.as_tensor(np.asarray(value).copy())
            result[key] = tensor.float() if key == STATE_KEY else tensor.permute(2,0,1).float()/255.
        result[TASK_KEY] = obs.instruction
        return result

    @torch.no_grad()
    def predict_chunk(self, obs: PolicyObservation) -> np.ndarray:
        """One prediction: ``(K, 2)`` actions in m/s and rad/s (``float64``), invalid
        values replaced by 0 (stop) and kept within the robot's limits."""

        batch = self.preprocessor(self.batch(obs))
        actions = self.postprocessor(self.policy.predict_action_chunk(batch))
        chunk = actions.detach().cpu().numpy() if isinstance(actions, torch.Tensor) else np.asarray(actions)
        if chunk.ndim == 3 and chunk.shape[0] == 1:
            chunk = chunk[0]
        if chunk.ndim != 2 or chunk.shape[1] != 2 or len(chunk) < self.n_action_steps:
            raise ValueError("expected a chunk of [v, w] actions")
        self.queries += 1
        return np.clip(np.nan_to_num(chunk.astype(np.float64), nan=0., posinf=0., neginf=0.), self.action_low, self.action_high)

    def act(self, obs: PolicyObservation) -> np.ndarray:
        """The command for this step: the next queued action; when the queue is empty,
        predict a chunk and queue its first ``n_action_steps`` actions.  Only
        prediction steps look at the camera."""

        if not self._queue:
            self._queue.extend(self.predict_chunk(obs)[:self.n_action_steps].copy())
        return np.asarray(self._queue.popleft(), dtype=np.float64).copy()