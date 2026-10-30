"""T3 - Coordinate transformations and forward kinematics.

Conventions: T_a_b is the 4x4 homogeneous pose of frame b expressed in frame a, so that p_a = T_a_b @ p_b.
"""
from __future__ import annotations

import numpy as np

D_FLANGE = 0.107          # flange offset along z7 [m]
HAND_YAW = -np.pi / 4     # hand frame is the flange rotated by -45 deg about z


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """TODO(T3.1): 4x4 homogeneous transform from a 3x3 rotation and a 3-vector."""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    if R.size != 9 or t.size != 3:
        raise ValueError("R must contain 9 values and t must contain 3 values")
    T = np.eye(4, dtype=float)
    T[:3, :3] = R.reshape(3, 3)
    T[:3, 3] = t.reshape(3)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    """TODO(T3.2): inverse of a rigid transform WITHOUT calling np.linalg.inv (use R^T)."""
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4):
        raise ValueError("T must have shape (4, 4)")
    R = T[:3, :3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def rot_z(angle: float) -> np.ndarray:
    """TODO(T3.3): 3x3 rotation about z by `angle` [rad]."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def dh_transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    """
    Modified DH: RotX(alpha) TransX(a) RotZ(theta) TransZ(d).
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0., a], [ca*st, ca*ct, -sa, -d*sa],
                     [sa*st, sa*ct, ca, d*ca], [0., 0., 0., 1.]])


def fk_hand(q: np.ndarray) -> np.ndarray:
    """
    TODO(T3.5): T_base_hand for joint angles q (7,). Chain the seven DH links, then the flange
    and the hand rotation about z. Must match MuJoCo body 'hand' to < 1e-6.
    """
    # Panda modified-DH parameters (a, d, alpha, joint offset).
    params = [(0., .333, 0., 0.), (0., 0., -np.pi/2, 0.),
              (0., .316, np.pi/2, 0.), (.0825, 0., np.pi/2, 0.),
              (-.0825, .384, -np.pi/2, 0.), (0., 0., np.pi/2, 0.),
              (.088, .107, np.pi/2, 0.)]
    T = np.eye(4)
    for qi, (a,d,alpha,off) in zip(np.asarray(q).reshape(7), params):
        T = T @ dh_transform(a,d,alpha,qi+off)
    T = T @ make_T(np.array([[np.cos(HAND_YAW),-np.sin(HAND_YAW),0.],
                              [np.sin(HAND_YAW),np.cos(HAND_YAW),0.], [0.,0.,1.]]), np.zeros(3))
    return T


def camera_pose(q: np.ndarray, T_hand_cam: np.ndarray) -> np.ndarray:
    """TODO(T3.6): T_base_cam of the eye-in-hand camera for joint angles q."""
    return fk_hand(q) @ np.asarray(T_hand_cam, dtype=float)


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """TODO(T3.7): apply T to an (N, 3) array of points, return (N, 3)."""
    P = np.asarray(P, dtype=float)
    if P.size % 3:
        raise ValueError("P must contain 3D points")
    P = P.reshape(-1, 3)
    return P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def backproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    """TODO(T3.8): pixel (u, v) with depth z (along the optical axis) -> 3D point in the camera frame."""
    K = np.asarray(K, dtype=float)
    return np.array([(u-K[0,2])*z/K[0,0], (v-K[1,2])*z/K[1,1], z])


def backproject_depth(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Back-project valid depth pixels. Returns (points_cam (N,3), pixels_uv (N,2)).
    """
    d = np.asarray(depth, dtype=float)
    if d.ndim != 2:
        raise ValueError("depth must be a 2D array")
    valid = np.isfinite(d) & (d > 0)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != d.shape:
            raise ValueError("mask must have the same shape as depth")
        valid &= mask
    v, u = np.nonzero(valid)
    z = d[v, u]
    K = np.asarray(K, dtype=float)
    P = np.column_stack(((u-K[0,2])*z/K[0,0], (v-K[1,2])*z/K[1,1], z))
    return P, np.column_stack((u, v))


def project(p_cam: np.ndarray, K: np.ndarray) -> tuple[float, float]:
    """TODO(T3.10): 3D point in camera frame -> pixel (u, v)."""
    p = np.asarray(p_cam, dtype=float).reshape(3)
    if p[2] <= 0:
        return (float('nan'), float('nan'))
    K = np.asarray(K, dtype=float)
    return float(K[0,0]*p[0]/p[2]+K[0,2]), float(K[1,1]*p[1]/p[2]+K[1,2])
