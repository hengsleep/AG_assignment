"""Task 1 - demonstration recorder: episodes -> LeRobotDataset (v3) + sidecar.

See :mod:`magni_il.data.schema` for the on-disk layout. The recorder knows
nothing about keys or the viewer: the teleoperation session tells it when an
episode starts, hands it one frame per control step, and finally asks it to
save or discard the episode.
"""
from __future__ import annotations

import datetime as _dt
import platform
from pathlib import Path
from typing import Any, Sequence

from .. import __version__
from ..paths import DEFAULT_REPO_ID
from .schema import LEROBOT_DEFAULT_KEYS, OUTCOMES, ROBOT_TYPE, TASK_KEY, append_sidecar, read_sidecar


def library_versions() -> dict[str, str]:
    """Versions stored with every episode (provided)."""
    import lerobot
    import mujoco

    return {"magni_il": __version__, "mujoco": mujoco.__version__, "lerobot": lerobot.__version__,
            "python": platform.python_version(), "platform": platform.platform(terse=True)}


class DatasetMismatchError(ValueError):
    """An existing dataset cannot be extended with the requested features / fps."""


class DemoRecorder:
    """Writes teleoperated episodes into a LeRobotDataset and a metadata sidecar.

    Parameters
    ----------
    root:
        Dataset directory. If ``root/meta/info.json`` exists, the dataset is
        **resumed** (``LeRobotDataset.resume``) and new episodes are appended;
        otherwise a new dataset is created there (``LeRobotDataset.create`` with
        ``robot_type=ROBOT_TYPE``).
    features:
        LeRobot feature specification (``magni_il.data.frames.dataset_features``).
    fps:
        Recording rate in frames per second (the control rate).
    repo_id, use_videos:
        Passed to LeRobot (``use_videos`` only matters when creating).
    session_meta:
        Extra metadata merged into every sidecar record (e.g. operator name).

    When resuming, the existing dataset must have the same ``fps`` and, ignoring
    LeRobot's default columns (``LEROBOT_DEFAULT_KEYS``), exactly the same feature
    keys with the same ``dtype`` and ``shape`` as ``features`` (image and video
    storage count as the same dtype); otherwise :class:`DatasetMismatchError` is
    raised with a message naming the difference - never append incompatible data.

    Episode protocol
    ----------------
    ``start_episode(meta)`` -> ``add_frame(frame, ...)`` x n -> ``save_episode(outcome)``
    or ``discard_episode()``.  ``start_episode`` while recording, and
    ``add_frame`` / ``save_episode`` while not recording, raise ``RuntimeError``.

    ``save_episode`` writes the buffered frames as one LeRobot episode and appends
    one sidecar record with every key of ``SIDECAR_REQUIRED_KEYS``
    (:mod:`magni_il.data.schema`): ``episode_index``, ``length``, ``outcome``,
    ``task`` (the task of the frames), ``sim_time`` and ``pose`` (one entry per
    frame, as passed to :meth:`add_frame`), ``fps``, ``recorded_at`` and
    ``versions`` (:func:`library_versions`) are filled in by the recorder; all
    other keys come from ``meta`` of :meth:`start_episode`, ``session_meta`` and
    ``extra`` (later sources win).  ``synthetic`` defaults to ``False``.
    """

    def __init__(self, root: str | Path, features: dict[str, dict[str, Any]], *, fps: int,
                 repo_id: str = DEFAULT_REPO_ID, use_videos: bool = True,
                 session_meta: dict[str, Any] | None = None) -> None:
        self.root = Path(root)
        self.features = features
        self.fps = int(fps)
        self.repo_id = repo_id
        self.session_meta = dict(session_meta or {})
        self._finalized = False
        # TODO(student): create or resume the LeRobotDataset (check compatibility when resuming)
        raise NotImplementedError("TODO(student): create or resume the LeRobotDataset (check compatibility when resuming)")

    # you may add helper methods here

    # ------------------------------------------------------------ queries
    @property
    def is_recording(self) -> bool:
        # TODO(student): recording state
        raise NotImplementedError("TODO(student): recording state")

    @property
    def num_frames(self) -> int:
        """Frames buffered in the current episode (0 when not recording)."""
        # TODO(student): buffered frame count
        raise NotImplementedError("TODO(student): buffered frame count")

    @property
    def num_episodes(self) -> int:
        """Episodes in the dataset (saved in earlier sessions included)."""
        # TODO(student): episodes in the dataset
        raise NotImplementedError("TODO(student): episodes in the dataset")

    # ----------------------------------------------------------- protocol
    def start_episode(self, meta: dict[str, Any]) -> None:
        # TODO(student): begin buffering an episode
        raise NotImplementedError("TODO(student): begin buffering an episode")

    def add_frame(self, frame: dict[str, Any], *, sim_time: float, pose: Sequence[float]) -> None:
        """Buffer one frame; ``sim_time`` (s) and ``pose`` ``[x, y, yaw]`` go to the sidecar only.

        All frames of an episode must carry the same task (``ValueError`` otherwise).
        ``frame`` itself is not modified (LeRobot's ``add_frame`` changes the dict it
        receives, so hand it a copy).
        """
        # TODO(student): buffer one frame
        raise NotImplementedError("TODO(student): buffer one frame")

    def save_episode(self, outcome: str, extra: dict[str, Any] | None = None) -> int | None:
        """Write the buffered episode; returns its episode index, or ``None`` if it had no frames.

        ``outcome`` must be one of ``OUTCOMES`` (``ValueError`` otherwise; the episode
        then stays buffered and recording).  After a successful call the recorder is idle.
        """
        # TODO(student): save one episode and its sidecar record
        raise NotImplementedError("TODO(student): save one episode and its sidecar record")

    def discard_episode(self) -> int:
        """Drop the buffered frames; returns how many were dropped (0 if not recording)."""
        # TODO(student): drop the buffered episode
        raise NotImplementedError("TODO(student): drop the buffered episode")

    def finalize(self) -> None:
        """Discard an unsaved episode and close the dataset files; safe to call twice."""
        # TODO(student): close the dataset exactly once
        raise NotImplementedError("TODO(student): close the dataset exactly once")

    def sidecar(self) -> list[dict[str, Any]]:
        """All sidecar records of the dataset (provided)."""
        return read_sidecar(self.root)
