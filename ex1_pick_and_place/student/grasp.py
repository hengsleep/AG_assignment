"""T6 - Grasp and place pose computation, gripper actions.

Use only top-down grasps with the canonical hand orientation. Adjust the hand's rotation according
to the cube's yaw so that the gripper's closing axis aligns with the cube's face normal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .localization import CubeEstimate
from .transforms import invert_T, make_T, rot_z

R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
TCP_OFFSET = 0.1034  # hand -> TCP along hand z


@dataclass
class GraspPlan:
    T_pregrasp: np.ndarray  # hand poses (base frame)
    T_grasp: np.ndarray
    T_lift: np.ndarray


def hand_pose_for_tcp(p_tcp: np.ndarray, yaw: float) -> np.ndarray:
    """
    TODO(T6.1): compute the hand pose in the base frame for a specified TCP position and yaw,
    using the canonical top-down orientation and accounting for the TCP offset along the hand's
    z-axis.
    """
    raise NotImplementedError("TODO: implement grasp:hand_pose_for_tcp")


def plan_grasp(cube: CubeEstimate, cube_size: float, approach_height: float = 0.12, lift_z: float = 0.40) -> GraspPlan:
    """
    TODO(T6.2): Generate the pre-grasp, grasp, and lift poses for the target cube using a
    consistent top-down orientation aligned with the cube's yaw. Ensure the grasp pose respects the
    cube's height and the lift pose reaches the specified safe height.
    """
    raise NotImplementedError("TODO: implement grasp:plan_grasp")


def plan_place(place_xy: np.ndarray, place_yaw: float, floor_top: float, cube_size: float, drop_clearance: float = 0.025,
               transit_z: float = 0.40) -> tuple[np.ndarray, np.ndarray]:
    """
    TODO(T6.3): generate the hand poses required for placing the cube into the bin, including an
    approach pose and a release pose that positions the cube at the required clearance.
    """
    raise NotImplementedError("TODO: implement grasp:plan_place")


def close_gripper(robot, timeout: float = 1.5) -> float:
    """
    TODO(T6.4): close the gripper with the actuator's force limit and monitor its movement until
    the fingers settle or the timeout is reached. Return the final finger gap in meters.
    """
    raise NotImplementedError("TODO: implement grasp:close_gripper")


def open_gripper(robot, width: float = 0.08, duration: float = 0.4) -> None:
    """TODO(T6.5): command `width` and step for `duration` simulated seconds."""
    raise NotImplementedError("TODO: implement grasp:open_gripper")
