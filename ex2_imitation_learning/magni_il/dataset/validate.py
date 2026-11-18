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
    # TODO(student): reject observation features named like goal information
    raise NotImplementedError("TODO(student): reject observation features named like goal information")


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
    # TODO(student): run all checks
    raise NotImplementedError("TODO(student): run all checks")
