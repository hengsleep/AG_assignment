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
    compute the hand pose in the base frame for a specified TCP position and yaw,
    using the canonical top-down orientation and accounting for the TCP offset along the hand's
    z-axis.
    """
    R = rot_z(yaw) @ R_DOWN
    return make_T(R, np.asarray(p_tcp) - R[:, 2] * TCP_OFFSET)


def plan_grasp(cube: CubeEstimate, cube_size: float, approach_height: float = 0.12, lift_z: float = 0.40) -> GraspPlan:
    """
    Generate the pre-grasp, grasp, and lift poses for the target cube using a
    consistent top-down orientation aligned with the cube's yaw. Ensure the grasp pose respects the
    cube's height and the lift pose reaches the specified safe height.
    """
    p = np.asarray(cube.position).copy()
    p[2] = max(cube_size / 2, p[2])
    pre = p.copy(); pre[2] += approach_height
    lift = p.copy(); lift[2] = max(lift_z, pre[2])
    return GraspPlan(*(hand_pose_for_tcp(x, cube.yaw) for x in (pre, p, lift)))


def plan_place(place_xy: np.ndarray, place_yaw: float, floor_top: float, cube_size: float, drop_clearance: float = 0.025,
               transit_z: float = 0.40) -> tuple[np.ndarray, np.ndarray]:
    """
    generate the hand poses required for placing the cube into the bin, including an
    approach pose and a release pose that positions the cube at the required clearance.
    """
    p = np.r_[place_xy, floor_top + cube_size / 2 + np.clip(drop_clearance, 0.008, 0.040)]
    a = p.copy(); a[2] = max(transit_z, p[2])
    return hand_pose_for_tcp(a, place_yaw), hand_pose_for_tcp(p, place_yaw)


def close_gripper(robot, timeout: float = 1.5) -> float:
    """
    close the gripper with the actuator's force limit and monitor its movement until
    the fingers settle or the timeout is reached. Return the final finger gap in meters.
    """
    robot.set_gripper_width(0.0)
    last = robot.get_joint_state()[2]
    stable = 0.0
    for i in range(int(np.ceil(timeout / robot.control_dt))):
        robot.step()
        width = robot.get_joint_state()[2]
        stable = stable + robot.control_dt if abs(width - last) < 0.00015 else 0.0
        last = width
        if (i + 1) * robot.control_dt >= 0.3 and stable >= 0.15:
            break
    return float(last)


def open_gripper(robot, width: float = 0.08, duration: float = 0.4) -> None:
    """command `width` and step for `duration` simulated seconds."""
    robot.set_gripper_width(width)
    robot.step(max(1, int(np.ceil(duration / robot.control_dt))))
