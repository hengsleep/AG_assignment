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
        #store, limits, queue
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.settings = settings
        self.device = resolve_device(device)

        self.policy.to(self.device)
        self.policy.eval()

        self.env_cfg = settings.env_config()
        spec = ActionSpec.from_control(self.env_cfg.control)
        self.low = np.asarray(spec.low, dtype=np.float64).reshape(2)
        self.high = np.asarray(spec.high, dtype=np.float64).reshape(2)

        default_steps = int(getattr(getattr(policy, "config", None), "n_action_steps", 1))
        self.n_action_steps = max(1, int(n_action_steps if n_action_steps is not None else default_steps))

        self._seed = int(seed)
        self._episode_index = 0
        self._queue: deque[np.ndarray] = deque()
        self.queries = 0

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, *, n_action_steps: int | None = None, seed: int = 0,
                        device: str | torch.device = "cpu") -> "SmolVLAPolicyWrapper":
        """Load a checkpoint folder written by ``lerobot-train`` (the ``pretrained_model``
        folder) with its saved processors and its settings (``find_settings``)."""
        #LeRobot loading
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        ckpt_path = Path(checkpoint)
        settings = find_settings(ckpt_path)
        torch_device = resolve_device(device)

        policy = SmolVLAPolicy.from_pretrained(str(ckpt_path))
        policy.to(torch_device)
        policy.eval()

        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=str(ckpt_path),
            preprocessor_overrides={"device_processor": {"device": str(torch_device)}},
        )
        return cls(
            policy,
            preprocessor,
            postprocessor,
            settings,
            n_action_steps=n_action_steps,
            seed=seed,
            device=torch_device,
        )
    def reseed(self, seed: int) -> None:
        """Start a new series of episodes with base seed ``seed`` (episode counter back to 0)."""
        #  seed and counter
        self._seed = int(seed)
        self._episode_index = 0
    def reset(self) -> None:
        """New episode: forget queued actions, reset the model, seed the random noise."""
        # clear, reset, seed
        self._queue.clear()
        self.queries = 0
        if hasattr(self.policy, "reset"):
            self.policy.reset()

        ep_seed = self._seed + self._episode_index
        self._episode_index += 1
        torch.manual_seed(ep_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(ep_seed)
        np.random.seed(ep_seed % (2 ** 32))


    def batch(self, obs: PolicyObservation) -> dict[str, Any]:
        """The model input for one observation, before the input processor.

        The entries of :func:`~magni_il.policies.vla.features.vla_observation`
        (images as ``float32`` tensors of shape ``(3, H, W)`` with values in ``[0, 1]``,
        the state as a ``float32`` tensor) plus the instruction under ``TASK_KEY``.
        """
        # features -> tensors
        raw_image = obs.image_fn() if callable(obs.image_fn) else obs.image_fn
        raw_obs = vla_observation(
            np.asarray(raw_image, dtype=np.uint8),
            np.asarray(obs.lidar, dtype=np.float32),
            np.asarray(obs.velocity, dtype=np.float32),
            self.settings.inputs,
            self.env_cfg.lidar,
        )

        out: dict[str, Any] = {}
        for key in (IMAGE_KEY, LIDAR_IMAGE_KEY):
            if key in raw_obs:
                img_t = torch.from_numpy(np.ascontiguousarray(raw_obs[key])).permute(2, 0, 1).float() / 255.0
                out[key] = img_t

        out[STATE_KEY] = torch.from_numpy(np.ascontiguousarray(raw_obs[STATE_KEY])).float()
        out[TASK_KEY] = str(obs.instruction or "")
        return out

    def _prepare_for_preprocessor(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Ensure batch dimension and renamed camera keys match what the saved preprocessor expects."""
        prepared: dict[str, Any] = {}
        input_features = getattr(getattr(self.policy, "config", None), "input_features", {}) or {}
        uses_renamed = any(v in input_features for v in RENAME_MAP.values())

        for k, v in sample.items():
            target_k = RENAME_MAP.get(k, k) if uses_renamed else k
            if isinstance(v, torch.Tensor):
                prepared[target_k] = v.unsqueeze(0).to(self.device)
            elif k == TASK_KEY:
                prepared[target_k] = [v]
            else:
                prepared[target_k] = v
        return prepared

    @torch.no_grad()
    def predict_chunk(self, obs: PolicyObservation) -> np.ndarray:
        """One prediction: ``(K, 2)`` actions in m/s and rad/s (``float64``), invalid
        values replaced by 0 (stop) and kept within the robot's limits."""
        # preprocess, predict, postprocess, sanitise
        sample = self.batch(obs)
        model_in = self._prepare_for_preprocessor(sample)
        if self.preprocessor is not None:
            model_in = self.preprocessor(model_in)

        if hasattr(self.policy, "predict_action_chunk"):
            raw_actions = self.policy.predict_action_chunk(model_in)
        else:
            raw_actions = self.policy.select_action(model_in)

        if self.postprocessor is not None:
            raw_actions = self.postprocessor(raw_actions)

        if isinstance(raw_actions, dict):
            raw_actions = raw_actions.get("action", next(iter(raw_actions.values())))

        if isinstance(raw_actions, torch.Tensor):
            arr = raw_actions.detach().cpu().numpy()
        else:
            arr = np.asarray(raw_actions)

        if arr.ndim == 3:
            arr = arr[0]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)

        arr = np.asarray(arr, dtype=np.float64).reshape(-1, 2)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        arr = np.clip(arr, self.low, self.high)
        return arr

    def act(self, obs: PolicyObservation) -> np.ndarray:
        """The command for this step: the next queued action; when the queue is empty,
        predict a chunk and queue its first ``n_action_steps`` actions.  Only
        prediction steps look at the camera."""
        # queue
        if not self._queue:
            chunk = self.predict_chunk(obs)
            self.queries += 1
            for action in chunk[: self.n_action_steps]:
                self._queue.append(np.asarray(action, dtype=np.float64).reshape(2))

        return self._queue.popleft().copy()
