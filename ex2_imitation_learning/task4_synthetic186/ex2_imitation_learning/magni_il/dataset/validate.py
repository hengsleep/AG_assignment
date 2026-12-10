"""Task 2 - inspection and validation of a recorded dataset.

Run it after every recording session (``python scripts/validate_dataset.py``):
broken or inconsistent episodes are much cheaper to find here than as a
mysteriously bad policy later.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..actions import ActionSpec
from ..config import EnvConfig
from ..data.schema import (ACTION_KEY, FEATURE_KEYS, FORBIDDEN_FEATURE_WORDS, IMAGE_KEY, LEROBOT_DEFAULT_KEYS,
                           LIDAR_KEY, OUTCOMES, STATE_KEY)
from ..paths import DEFAULT_REPO_ID
from .episodes import EpisodeTableError, load_episode_table, open_dataset

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    """One finding (provided)."""

    severity: str   # ERROR or WARNING
    check: str      # name of the check, see validate_dataset
    message: str
    episode: int | None = None  # episode index, None for dataset-wide findings


@dataclass
class ValidationReport:
    """All findings of :func:`validate_dataset` (provided)."""

    num_episodes: int = 0
    num_frames: int = 0
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == WARNING]

    @property
    def ok(self) -> bool:
        """True if there is no error (warnings are allowed)."""
        return not self.errors

    def bad_episodes(self) -> list[int]:
        """Sorted indices of episodes with at least one error."""
        return sorted({i.episode for i in self.errors if i.episode is not None})

    def add(self, severity: str, check: str, message: str, episode: int | None = None) -> None:
        self.issues.append(Issue(severity, check, message, episode))

    def summary(self) -> str:
        lines = [f"{self.num_episodes} episodes, {self.num_frames} frames: "
                 f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"]
        for i in self.issues:
            where = f"episode {i.episode}" if i.episode is not None else "dataset"
            lines.append(f"  [{i.severity.upper():7s}] {i.check:<10s} {where}: {i.message}")
        return "\n".join(lines)


class GoalLeakError(ValueError):
    """An observation feature carries (or is named like) goal information."""


def assert_no_goal_information(feature_names: list[str] | tuple[str, ...]) -> None:
    """Raise :class:`GoalLeakError` if any observation feature may carry goal information.

    Every name that starts with ``"observation"`` is checked: if it contains one
    of ``FORBIDDEN_FEATURE_WORDS`` (case-insensitive) it is rejected.  The error
    message lists all offending names.  Other names (``action``, LeRobot's
    bookkeeping columns) are not checked.
    """
    bad = [name for name in feature_names if name.lower().startswith("observation")
           and any(word in name.lower() for word in FORBIDDEN_FEATURE_WORDS)]
    if bad:
        raise GoalLeakError(", ".join(bad))


def validate_dataset(root: str | Path, env_cfg: EnvConfig | None = None, *, repo_id: str = DEFAULT_REPO_ID,
                     check_images: bool = True) -> ValidationReport:
    """Check the dataset at ``root``; never raises for problems in the data, reports them instead.

    env_cfg defaults to the standard environment settings.

    The validator checks the dataset and reports problems as errors (E) or warnings (W):
      * Table (E): the episode list can't be read. The validator stops here, since nothing
        else can be checked reliably.
      * Data layout (E): the recorded fields are not the expected ones, or the camera,
        laser and robot-state data don't have the expected shape and type.
      * No goal information (E): the field names reveal the goal position, distance or
        direction. This is not allowed, because the policy must find the goal from what it sees.
      * Sensor settings (E): episodes were recorded with different sensor settings, or the
        data doesn't match the settings they claim. (W) The settings differ from the current
        configuration.
      * Task setup (W): an episode was recorded with a different task setup from the current one.
      * Split (E): an episode was recorded in a split that doesn't allow recording.
      * Outcome (E): an episode has an unknown outcome label.
      * Timing (E): frames are missing or duplicated, so the timestamps don't line up.
      * Laser readings (E): a reading is missing, invalid or outside the sensor's range.
      * Actions (E): an action is invalid or outside the robot's limits. (W) An episode where
        the robot does nothing for more than half its frames.
      * Length (W): an episode is very short.
      * Camera images (E, when image checks are on): the first or last image of an episode is
        the wrong size or is blank, which usually means rendering failed.

    Each problem for a single episode is reported with that episode's number. The report also
    gives the total number of episodes and frames.
    """
    env_cfg = env_cfg or EnvConfig.from_yaml()
    report = ValidationReport()
    try:
        table = load_episode_table(root, repo_id)
        dataset = open_dataset(root, repo_id)
        columns = dataset.hf_dataset.with_format("numpy")
    except Exception as exc:
        report.add(ERROR, "table", str(exc))
        return report
    report.num_episodes = len(table)
    report.num_frames = len(dataset)
    features = dataset.meta.features
    try:
        assert_no_goal_information(tuple(features))
    except GoalLeakError as exc:
        report.add(ERROR, "goal", str(exc))
    if set(features) - set(LEROBOT_DEFAULT_KEYS) != set(FEATURE_KEYS):
        report.add(ERROR, "schema", "unexpected feature keys")
    all_episode_indices = np.asarray(columns["episode_index"]).reshape(-1)
    reference = table[0].meta["sensors"] if table else None
    for episode in table:
        index, meta = episode.episode_index, episode.meta
        try:
            sensors = meta["sensors"]
            if sensors != reference:
                report.add(ERROR, "sensors", "inconsistent episode sensors", index)
            if sensors != env_cfg.sensor_settings():
                report.add(WARNING, "sensors", "recorded sensors differ from current settings", index)
            if meta["env_task_fingerprint"] != env_cfg.task_fingerprint():
                report.add(WARNING, "task", "task configuration differs", index)
            if episode.split not in env_cfg.recordable_splits:
                report.add(ERROR, "split", "evaluation split recorded", index)
            if episode.outcome not in OUTCOMES:
                report.add(ERROR, "outcome", "unknown outcome", index)
            indices = np.flatnonzero(all_episode_indices == index)
            data = columns.select(indices.tolist())
            n = len(indices)
            fps = float(dataset.fps)
            times = np.asarray(meta["sim_time"])
            if (n != episode.length or len(times) != n or not np.isfinite(times).all()
                    or not np.allclose(np.diff(times), 1 / fps, atol=1e-6)
                    or not np.array_equal(np.asarray(data["frame_index"]).reshape(-1), np.arange(n))
                    or not np.allclose(np.asarray(data["timestamp"]).reshape(-1), np.arange(n) / fps, atol=1e-5)
                    or meta["fps"] != fps or meta["control_hz"] != fps):
                report.add(ERROR, "timing", "inconsistent frames or timestamps", index)
            lidar = sensors["lidar"]
            camera = sensors["camera"]
            expected = {IMAGE_KEY: (camera["height"], camera["width"], 3),
                        LIDAR_KEY: (lidar["num_beams"],), STATE_KEY: (2,), ACTION_KEY: (2,)}
            for key, shape in expected.items():
                feature = features.get(key, {})
                types = ("video", "image") if key == IMAGE_KEY else ("float32",)
                if tuple(feature.get("shape", ())) != shape or feature.get("dtype") not in types:
                    report.add(ERROR, "schema", f"{key}: shape or dtype mismatch", index)
            scan = np.asarray(data[LIDAR_KEY])
            if not np.isfinite(scan).all() or np.any(scan < env_cfg.lidar.min_range - 1e-6) or np.any(scan > lidar["max_range"] + 1e-6):
                report.add(ERROR, "lidar", "invalid or out-of-range readings", index)
            actions = np.asarray(data[ACTION_KEY])
            if not ActionSpec.from_control(env_cfg.control).contains(actions):
                report.add(ERROR, "actions", "invalid or out-of-range actions", index)
            if not np.isfinite(np.asarray(data[STATE_KEY])).all():
                report.add(ERROR, "state", "invalid measured velocity", index)
            if n and np.mean(np.all(np.abs(actions) < 1e-6, axis=-1)) > 0.5:
                report.add(WARNING, "actions", "idle for over half the recording", index)
            if n < 10:
                report.add(WARNING, "length", "fewer than ten frames", index)
            if check_images and n:
                for frame in (indices[0], indices[-1]):
                    image = dataset[int(frame)][IMAGE_KEY].numpy()
                    if image.shape != (3, camera["height"], camera["width"]) or not np.isfinite(image).all() or np.ptp(image) < 1e-6:
                        report.add(ERROR, "images", "invalid or blank camera frame", index)
        except Exception as exc:
            report.add(ERROR, "data", str(exc), index)
    return report
