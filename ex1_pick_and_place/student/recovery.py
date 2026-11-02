"""T7 - Failure detection and recovery policy."""
from __future__ import annotations

from enum import Enum

import numpy as np


class GraspStatus(Enum):
    HELD = "held"               # fingers stopped on something cube-sized
    EMPTY = "empty"             # fingers (almost) closed: nothing between them
    MISALIGNED = "misaligned"   # something else (cube grabbed on a corner / wrong width)


class Action(Enum):
    CONTINUE = "continue"
    RESCAN_RETRY = "rescan_retry"   # open gripper, go back up, scan again, plan again
    GIVE_UP = "give_up"             # skip this colour


def classify_grasp(width: float, cube_size: float, tol: float = 0.012) -> GraspStatus:
    """
    TODO(T7.1): classify the grasp outcome based on the final finger gap relative to the cube
    size, distinguishing between a successful grasp (`HELD`), an empty grasp (`EMPTY`), and a misaligned
    grasp (`MISALIGNED`) using the specified tolerance thresholds.
    """
    width, cube_size, tol = float(width), float(cube_size), float(tol)
    if not all(map(lambda x: x >= 0, (width, cube_size, tol))):
        raise ValueError("width, cube_size, and tol must be non-negative")
    # With no object between the fingers the commanded close reaches nearly zero.
    if width <= min(tol, 0.006):
        return GraspStatus.EMPTY
    # A square cube may be grasped on a face or diagonally; the corresponding
    # jaw gaps range from one edge to sqrt(2) times the edge length.
    if cube_size - tol <= width <= np.sqrt(2.0) * cube_size + tol:
        return GraspStatus.HELD
    return GraspStatus.MISALIGNED


def still_holding(width: float, cube_size: float, tol: float = 0.015) -> bool:
    """
    TODO(T7.2): determine whether the gripper is still holding the cube by checking if the
    current finger gap remains consistent with a successful grasp. Return `True` if the cube appears
    to be held and `False` if a drop is detected.
    """
    width, cube_size, tol = float(width), float(cube_size), float(tol)
    return width > min(tol, 0.006) and cube_size - tol <= width <= np.sqrt(2.0) * cube_size + tol


class RecoveryPolicy:
    """Bounded retries per colour. TODO(T7.3): implement next_action.

    - HELD -> CONTINUE (and reset the failure counter of that colour).
    - otherwise count a failure for `color`; RESCAN_RETRY while failures < max_attempts, else GIVE_UP.
    - after GIVE_UP the colour is in `given_up`.
    """

    def __init__(self, max_attempts: int = 3):
        self.max_attempts = max_attempts
        self.failures: dict[str, int] = {}
        self.given_up: set[str] = set()

    def next_action(self, color: str, status: GraspStatus) -> Action:
        if status is GraspStatus.HELD:
            self.failures[color] = 0
            return Action.CONTINUE
        failures = self.failures.get(color, 0) + 1
        self.failures[color] = failures
        if failures < self.max_attempts:
            return Action.RESCAN_RETRY
        self.given_up.add(color)
        return Action.GIVE_UP
