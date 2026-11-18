"""Task 1 - from key presses to body-velocity commands.

The MuJoCo viewer reports key *presses* only (no key releases, no auto-repeat),
so the robot is driven with **latched set-points**, like ``teleop_twist_keyboard``
in ROS: every drive key press changes a desired body velocity ``[v, w]`` that
stays in effect until it is changed again. The environment turns ``[v, w]``
into wheel speeds (provided differential-drive kinematics, acceleration ramp
and wheel servos), exactly like ``cmd_vel`` on the real robot.
"""
from __future__ import annotations

import numpy as np

from ..actions import ActionSpec
from ..config import TeleopConfig
from .keys import Command


class TeleopController:
    """Latched keyboard set-point ``[v, w]`` (v in m/s forward, w in rad/s, counter-clockwise = left).

    Parameters
    ----------
    spec:
        Hardware limits of the robot (``spec.v_min <= v <= spec.v_max``,
        ``|w| <= spec.w_max``).
    cfg:
        Step sizes ``v_step`` / ``w_step`` (> 0, else ``ValueError``) and the
        optional tighter limits ``v_limit`` / ``w_limit`` (> 0 if given, else
        ``ValueError``; ``None`` = robot limit).

    The controller keeps a target speed and a target turn rate for the robot.

    Limits: the target speed and turn rate can never go beyond the robot's own limits, or
    beyond any tighter limits set for the session.

    Behaviour:
    * At the start, and after a reset, the robot is told to stand still.
    * Each drive key changes the target a little:
    - faster: increases the speed,
    - slower: decreases the speed,
    - turn left: turns more to the left,
    - turn right: turns more to the right,
    - stop: sets both the speed and the turn rate back to zero.
    Pressing a key at a limit has no further effect, but it still counts as a press.
    * Any other key is ignored.
    * The controller hands out a copy of the current target, so changing that copy
    does not change the controller itself.
    """

    def __init__(self, spec: ActionSpec, cfg: TeleopConfig | None = None) -> None:
        cfg = cfg or TeleopConfig()
        self.spec = spec
        self.cfg = cfg
        self.presses = 0
        # TODO(student): validate cfg, compute the limits, initialise the set-point
        raise NotImplementedError("TODO(student): validate cfg, compute the limits, initialise the set-point")

    @property
    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        """``(low, high)``: float64 arrays ``[v_lo, -w_hi]`` and ``[v_hi, w_hi]``."""
        # TODO(student): return the limits
        raise NotImplementedError("TODO(student): return the limits")

    @property
    def setpoint(self) -> np.ndarray:
        """Current set-point ``[v, w]`` (float64 copy)."""
        # TODO(student): return a copy of the set-point
        raise NotImplementedError("TODO(student): return a copy of the set-point")

    def reset(self) -> None:
        """Set-point back to ``[0, 0]`` (the press counter is kept)."""
        # TODO(student): zero the set-point
        raise NotImplementedError("TODO(student): zero the set-point")

    def handle(self, command: Command) -> bool:
        """Apply one key command; ``True`` if it was a drive command."""
        # TODO(student): update the latched set-point
        raise NotImplementedError("TODO(student): update the latched set-point")

    def command(self) -> np.ndarray:
        """The desired body velocity ``[v, w]`` to send to the robot (float32, shape (2,))."""
        # TODO(student): return the set-point as a float32 copy
        raise NotImplementedError("TODO(student): return the set-point as a float32 copy")
