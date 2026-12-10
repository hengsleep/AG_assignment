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
        if split not in env.cfg.recordable_splits:
            raise ValueError(f"cannot record on {split}")
        self._executed = np.zeros(2, dtype=np.float32)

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
        self.recorder.discard_episode()
        scenario = self.env.generator.generate(self.split, self.index, self.variant)
        self._raw, self._priv = self.env.reset(scenario)
        self.instruction = self.instructions.sample(scenario)
        self.controller.reset()
        self._executed.fill(0)
        self.state = EpisodeState.READY

    def _finish(self, outcome: str) -> None:
        if self.recorder.num_frames < self.cfg.min_frames:
            self.recorder.discard_episode()
            self.log("Discarded short recording")
        elif outcome not in (OUTCOME_SUCCESS, OUTCOME_STOPPED) and not self.cfg.save_failures:
            self.recorder.discard_episode()
            self.log(f"Discarded {outcome}")
        else:
            index = self.recorder.save_episode(outcome)
            if index is not None:
                self.episodes_saved += 1
                self.log(f"Saved episode {index}: {outcome}")
        self.state = EpisodeState.READY

    def on_command(self, command: Command) -> None:
        if command in DRIVE_COMMANDS:
            if self.state == EpisodeState.ENDED:
                self.log("Episode ended; restart to drive")
            else:
                self.controller.handle(command)
        elif command in (Command.RESET_EPISODE, Command.NEW_START, Command.NEXT_SCENARIO):
            if self.recorder.is_recording:
                self.log("Discarded recording on reset")
            if command == Command.NEW_START:
                self.variant += 1
            elif command == Command.NEXT_SCENARIO:
                self.index += 1
                self.variant = 0
            self.start()
        elif command == Command.RECORD_START:
            if self.state == EpisodeState.READY:
                self.recorder.start_episode(self.episode_metadata())
                self.state = EpisodeState.RECORDING
                self.log("Recording started")
            else:
                self.log(f"Cannot start recording while {self.state.value}")
        elif command in (Command.RECORD_STOP, Command.RECORD_DISCARD):
            if not self.recorder.is_recording:
                self.log("No active recording")
            elif command == Command.RECORD_STOP:
                self._finish(OUTCOME_STOPPED)
            else:
                self.recorder.discard_episode()
                self.state = EpisodeState.READY
                self.log("Discarded recording")

    def tick(self) -> StepResult | None:
        if self.state == EpisodeState.ENDED:
            return None
        result = self.env.step(self.controller.command())
        self._executed = result.info["executed_action"].copy()
        if self.recorder.is_recording:
            if self.recorder.num_frames or not self.cfg.trim_idle_start or np.any(self._executed):
                frame = make_frame(self._raw, self._executed, self.instruction)
                self.recorder.add_frame(frame, sim_time=self._raw.t, pose=self._priv.pose)
            if result.done:
                self._finish(result.outcome.value)
        self._raw, self._priv = result.raw, result.privileged
        if result.done:
            self.state = EpisodeState.ENDED
        return result

    def status(self) -> SessionStatus:
        return SessionStatus(state=self.state, scenario_id=self.env.scenario.scenario_id,
                             instruction=self.instruction, time=self.env.time, time_limit=self.env.scenario.time_limit,
                             setpoint=self.controller.setpoint, executed=self._executed.copy(), frames=self.recorder.num_frames,
                             episodes_saved=self.episodes_saved, messages=list(self.messages), image=self._raw.image,
                             outcome=self.env.outcome.value if self.state == EpisodeState.ENDED else None)

    def close(self) -> None:
        self.recorder.discard_episode()
        self.recorder.finalize()
