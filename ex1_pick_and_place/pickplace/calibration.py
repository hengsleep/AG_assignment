"""Camera / gripper calibration constants.

Frames (all right-handed):
  base   : robot base frame. z is up, table plane z = 0.
  hand   : MuJoCo body "hand" of the Franka Emika Panda. z points from the flange towards the
           fingertips, the fingers open/close along hand-y.
  tcp    : tool centre point between the finger pads: hand frame translated by 0.1034 m along z.
"""
from __future__ import annotations

import math

import numpy as np

TCP_OFFSET = 0.1034  # m, hand -> tcp along hand z (from Franka's published TCP)
T_HAND_TCP = np.ones(4) # TODO: Create a proper transformation matrix for hand to TCP

GRIPPER_MAX_WIDTH = 0.08  # m, fully open finger gap (2 x 0.04 m slide travel)

# Camera mounted beside the hand (+x), looking forward and tilted 15 deg towards the finger axis.
CAM_POS_IN_HAND = np.array([0.0, 0.0, 0.0]) # TODO: Find the correct camera position in hand frame (x, y, z) in meters
CAM_TILT = math.radians(15.0) # Given: Angle of tilt of the camera in radians (15 degrees)


T_HAND_CAM = np.ones(4) # TODO: Create a proper transformation matrix for hand to camera


def intrinsics(width: int, height: int, fovy_deg: float) -> np.ndarray:
    """Pinhole K (no distortion). fx = fy, principal point at the image centre."""
    fy = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    return np.array([[fy, 0.0, (width - 1) / 2.0], [0.0, fy, (height - 1) / 2.0], [0.0, 0.0, 1.0]])
