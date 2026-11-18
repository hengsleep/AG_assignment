"""Task 1 - teleoperation session: episode management and the control loop.

The provided viewer shell (:mod:`magni_il.teleop.viewer`) calls the methods of
:class:`TeleopSession` (interface: :mod:`magni_il.teleop.session_api`); the
session decides what every key does, drives the robot, captures synchronised
frames and tells the recorder when to start, save or discard an episode.
Because it never touches the viewer, it can be run and checked headless.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..config import TeleopConfig
from ..data.frames import make_frame
from ..data.instructions import InstructionSampler
from ..data.recorder import DemoRecorder
from ..data.schema import OUTCOME_STOPPED, OUTCOME_SUCCESS
from ..sim.env import MagniNavEnv, PrivilegedState, StepResult
from .controller import TeleopController
from .keys import DRIVE_COMMANDS, Command
from .session_api import EpisodeState, SessionStatus


class TeleopSession:
    """Episode life cycle + control loop of the teleoperation tool.

    Parameters
    ----------
    env, controller, recorder, instructions:
        Environment (with camera), key -> velocity controller, dataset recorder
        and instruction sampler.
    split, start_index, start_variant:
        First scenario: ``env.generator.generate(split, start_index, start_variant)``.
        ``split`` must be a recordable split (``env.cfg.splits[split].recordable``),
        otherwise ``ValueError`` - demonstrations may only come from training layouts.
    operator:
        Name stored with every episode.
    cfg:
        ``save_failures``, ``min_frames`` and ``trim_idle_start`` are used here.

    Starting: every new episode (or restart) begins in a ready state. The robot is placed
    in the scene, its controls are reset to stand still, and a new instruction is chosen
    for the goal.

    Keys:
    * Driving keys always go to the robot, except after the episode has ended (then they
    are ignored and a message explains why).
    * Start recording: starts a recording while ready. Ignored, with a message, if a
    recording is already running or the episode has ended.
    * Stop recording: saves the recording so far as "stopped", and the episode carries on.
    * Discard recording: throws away the current recording.
    * Reset, next scenario, or new start: throws away any running recording, then begins
    the episode again (same scene, the next scene, or a new start position).

    Each step of the simulation:
    * The robot drives according to the controls.
    * While recording, the current view, laser readings, instruction and what the robot
    actually did are saved. Optionally, leading moments when the robot has not moved yet
    are skipped.
    * When the episode ends (goal reached, collision, or timeout), the recording is saved
    with that result.

    Saving: a recording is kept only if it is long enough. Failed attempts (collisions and
    timeouts) are kept only if the settings allow it. Every decision is shown as a message.

    Closing the session throws away any running recording and closes the recorder.
    The messages shown on screen are kept in a running list.
    """

    def __init__(self, env: MagniNavEnv, controller: TeleopController, recorder: DemoRecorder,
                 instructions: InstructionSampler, *, split: str = "train", start_index: int = 0,
                 start_variant: int = 0, operator: str = "", cfg: TeleopConfig | None = None) -> None:
        self.env = env
        self.controller = controller
        self.recorder = recorder
        self.instructions = instructions
        self.cfg = cfg or TeleopConfig()
        self.split = split
        self.index = int(start_index)
        self.variant = int(start_variant)
        self.operator = operator
        self.state = EpisodeState.READY
        self.instruction = ""
        self.messages: list[str] = []
        self.episodes_saved = 0
        # TODO(student): validate the split, initialise the bookkeeping
        raise NotImplementedError("TODO(student): validate the split, initialise the bookkeeping")

    # metadata
    def episode_metadata(self) -> dict[str, Any]:
        """Metadata of the current episode for ``recorder.start_episode`` (provided).

        Contains every sidecar key that the recorder does not fill in itself.
        """
        sc = self.env.scenario
        return {
            "split": sc.split, "scenario_index": sc.index, "variant": sc.variant, "layout_id": sc.layout_id,
            "scenario": sc.to_dict(), "instruction": self.instruction, "operator": self.operator,
            "synthetic": False, "sensors": self.env.cfg.sensor_settings(),
            "env_task_fingerprint": self.env.cfg.task_fingerprint(), "control_hz": self.env.control_hz,
            "recording_started_at": self.env.time, "teleop": self.cfg.to_dict(),
        }

    def log(self, text: str) -> None:
        self.messages.append(text)

    # episodes
    def start(self) -> None:
        # TODO(student): load the first scenario
        raise NotImplementedError("TODO(student): load the first scenario")

    # you may add helper methods here

    def on_command(self, command: Command) -> None:
        # TODO(student): dispatch one command
        raise NotImplementedError("TODO(student): dispatch one command")

    def tick(self) -> StepResult | None:
        # TODO(student): one control step (observe, act, record, detect the end)
        raise NotImplementedError("TODO(student): one control step (observe, act, record, detect the end)")

    def status(self) -> SessionStatus:
        # TODO(student): snapshot for the HUD
        raise NotImplementedError("TODO(student): snapshot for the HUD")

    def close(self) -> None:
        # TODO(student): discard an unsaved recording, finalise the dataset
        raise NotImplementedError("TODO(student): discard an unsaved recording, finalise the dataset")
