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
        from lerobot.datasets import LeRobotDataset

        if (self.root / "meta/info.json").is_file():
            import json

            info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
            existing = {k: v for k, v in info["features"].items() if k not in LEROBOT_DEFAULT_KEYS}
            if info["fps"] != fps:
                raise DatasetMismatchError("fps mismatch")
            if existing.keys() != features.keys():
                raise DatasetMismatchError(f"feature keys differ: {existing.keys() ^ features.keys()}")
            for key, expected in features.items():
                actual = existing[key]
                types = {actual["dtype"], expected["dtype"]}
                if tuple(actual["shape"]) != tuple(expected["shape"]) or (len(types) > 1 and types != {"image", "video"}):
                    raise DatasetMismatchError(f"{key}: incompatible dtype or shape")
            self.dataset = LeRobotDataset.resume(repo_id=repo_id, root=self.root)
        else:
            self.dataset = LeRobotDataset.create(repo_id=repo_id, root=self.root, fps=self.fps,
                                                 robot_type=ROBOT_TYPE, features=features, use_videos=use_videos)
        self._meta = None
        self._times = []
        self._poses = []
        self._task = None
        records = self.sidecar()
        self._sensors = records[0].get("sensors") if records else None

    # you may add helper methods here

    # ------------------------------------------------------------ queries
    @property
    def is_recording(self) -> bool:
        return self._meta is not None

    @property
    def num_frames(self) -> int:
        """Frames buffered in the current episode (0 when not recording)."""
        return len(self._times)

    @property
    def num_episodes(self) -> int:
        """Episodes in the dataset (saved in earlier sessions included)."""
        return self.dataset.meta.total_episodes

    # ----------------------------------------------------------- protocol
    def start_episode(self, meta: dict[str, Any]) -> None:
        if self.is_recording or self._finalized:
            raise RuntimeError("recorder is busy or closed")
        if self._sensors is not None and meta.get("sensors", self._sensors) != self._sensors:
            raise DatasetMismatchError("sensor settings differ")
        self._meta = dict(meta)
        self._task = None

    def add_frame(self, frame: dict[str, Any], *, sim_time: float, pose: Sequence[float]) -> None:
        """Buffer one frame; ``sim_time`` (s) and ``pose`` ``[x, y, yaw]`` go to the sidecar only.

        All frames of an episode must carry the same task (``ValueError`` otherwise).
        ``frame`` itself is not modified (LeRobot's ``add_frame`` changes the dict it
        receives, so hand it a copy).
        """
        if not self.is_recording:
            raise RuntimeError("no active recording")
        task = frame[TASK_KEY]
        if self.num_frames and task != self._task:
            raise ValueError("task changed within episode")
        self.dataset.add_frame(dict(frame))
        self._times.append(float(sim_time))
        self._poses.append(list(pose))
        self._task = task

    def save_episode(self, outcome: str, extra: dict[str, Any] | None = None) -> int | None:
        """Write the buffered episode; returns its episode index, or ``None`` if it had no frames.

        ``outcome`` must be one of ``OUTCOMES`` (``ValueError`` otherwise; the episode
        then stays buffered and recording).  After a successful call the recorder is idle.
        """
        if not self.is_recording:
            raise RuntimeError("no active recording")
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome}")
        if not self.num_frames:
            self.discard_episode()
            return None
        index = self.num_episodes
        record = {**self._meta, **self.session_meta, **(extra or {})}
        record.setdefault("synthetic", False)
        record.update(episode_index=index, length=self.num_frames, task=self._task, outcome=outcome,
                      sim_time=self._times, pose=self._poses, fps=self.fps, versions=library_versions(),
                      recorded_at=_dt.datetime.now(_dt.timezone.utc).isoformat())
        self.dataset.save_episode()
        append_sidecar(self.root, record)
        self._sensors = record.get("sensors")
        self._meta = None
        self._times = []
        self._poses = []
        return index

    def discard_episode(self) -> int:
        """Drop the buffered frames; returns how many were dropped (0 if not recording)."""
        count = self.num_frames
        if count:
            self.dataset.clear_episode_buffer()
        self._times = []
        self._poses = []
        self._meta = None
        return count

    def finalize(self) -> None:
        """Discard an unsaved episode and close the dataset files; safe to call twice."""
        if not self._finalized:
            self.discard_episode()
            self.dataset.finalize()
            self._finalized = True

    def sidecar(self) -> list[dict[str, Any]]:
        """All sidecar records of the dataset (provided)."""
        return read_sidecar(self.root)
