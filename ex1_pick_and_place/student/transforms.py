"""T3 - Coordinate transformations and forward kinematics.

Conventions: T_a_b is the 4x4 homogeneous pose of frame b expressed in frame a, so that p_a = T_a_b @ p_b.
"""
from __future__ import annotations

import numpy as np

D_FLANGE = 0.107          # flange offset along z7 [m]
HAND_YAW = -np.pi / 4     # hand frame is the flange rotated by -45 deg about z


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """TODO(T3.1): 4x4 homogeneous transform from a 3x3 rotation and a 3-vector."""
    raise NotImplementedError("TODO: implement transforms:make_T")


def invert_T(T: np.ndarray) -> np.ndarray:
    """TODO(T3.2): inverse of a rigid transform WITHOUT calling np.linalg.inv (use R^T)."""
    raise NotImplementedError("TODO: implement transforms:invert_T")


def rot_z(angle: float) -> np.ndarray:
    """TODO(T3.3): 3x3 rotation about z by `angle` [rad]."""
    raise NotImplementedError("TODO: implement transforms:rot_z")


def dh_transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    """
    TODO(T3.4): a modified-DH link transformation by composing the specified rotations and
    translations to compute the homogeneous transform for a single robot link.
    """
    raise NotImplementedError("TODO: implement transforms:dh_transform")


def fk_hand(q: np.ndarray) -> np.ndarray:
    """
    TODO(T3.5): T_base_hand for joint angles q (7,). Chain the seven DH links, then the flange
    and the hand rotation about z. Must match MuJoCo body 'hand' to < 1e-6.
    """
    raise NotImplementedError("TODO: implement transforms:fk_hand")


def camera_pose(q: np.ndarray, T_hand_cam: np.ndarray) -> np.ndarray:
    """TODO(T3.6): T_base_cam of the eye-in-hand camera for joint angles q."""
    raise NotImplementedError("TODO: implement transforms:camera_pose")


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """TODO(T3.7): apply T to an (N, 3) array of points, return (N, 3)."""
    raise NotImplementedError("TODO: implement transforms:transform_points")


def backproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    """TODO(T3.8): pixel (u, v) with depth z (along the optical axis) -> 3D point in the camera frame."""
    raise NotImplementedError("TODO: implement transforms:backproject")


def backproject_depth(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    TODO(T3.9): back-project all pixels with depth > 0 (and mask, if given).
    Returns (points_cam (N,3), pixels_uv (N,2)).
    """
    raise NotImplementedError("TODO: implement transforms:backproject_depth")


def project(p_cam: np.ndarray, K: np.ndarray) -> tuple[float, float]:
    """TODO(T3.10): 3D point in camera frame -> pixel (u, v)."""
    raise NotImplementedError("TODO: implement transforms:project")
