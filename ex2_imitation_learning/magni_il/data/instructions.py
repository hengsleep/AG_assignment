"""Task 1 - language instructions of the demonstrations.

Every recorded episode carries one natural-language instruction (the LeRobot
*task*) that names the colour of the target goal, e.g. "go to the red flag".
In layouts with several goals it is the only thing that tells a policy which
goal to drive to. Templates come from ``configs/instructions.yaml``; only the
``seen`` templates may ever be used for recording and training.
"""
from __future__ import annotations

from ..config import InstructionConfig
from ..sim.scenario import Scenario


class InstructionSampler:
    """Chooses the instruction of an episode from the ``seen`` templates."""

    def __init__(self, cfg: InstructionConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or InstructionConfig()
        self.seed = int(seed)

    def phrasings(self, scenario: Scenario) -> list[str]:
        # TODO(student): fill every seen template
        raise NotImplementedError("TODO(student): fill every seen template")

    def canonical(self, scenario: Scenario) -> str:
        # TODO(student): first phrasing
        raise NotImplementedError("TODO(student): first phrasing")

    def sample(self, scenario: Scenario) -> str:
        # TODO(student): deterministic choice per scenario
        raise NotImplementedError("TODO(student): deterministic choice per scenario")
