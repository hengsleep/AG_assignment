"""T2 - 3D localisation in the base frame: T2.1 a detected cube, T2.2 the bin."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from pickplace.interfaces import BinInfo

from .perception import Detection
from .transforms import backproject_depth, transform_points


@dataclass
class CubeEstimate:
    color: str
    position: np.ndarray   # (3,) cube CENTRE in the base frame [m]
    yaw: float             # rotation about base z, reduced to (-pi/4, pi/4] (cube is 90deg-symmetric)
    n_points: int          # number of depth points used


@dataclass
class BinEstimate:
    position: np.ndarray   # (2,) bin CENTRE (x, y) in the base frame [m]
    yaw: float             # rotation of the bin about base z, reduced to (-pi/4, pi/4] (a square bin is 90deg-symmetric)
    n_points: int          # number of depth points used


def wrap_cube_yaw(yaw: float) -> float:
    """Reduce an angle to the cube's 90-degree symmetry range (-pi/4, pi/4]."""
    y = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(np.pi / 4 if np.isclose(y, -np.pi / 4) else y)


def estimate_cube_pose(det: Detection, depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray,
                       cube_size: float) -> CubeEstimate | None:
    """
    TODO(T2): estimate the cube's 3D centre and yaw from its segmentation mask and depth image by
    transforming valid points into the base frame and analysing the top face. Return the estimated
    pose if sufficient valid depth data is available; otherwise, return None.
    """
    raise NotImplementedError("TODO: implement localization:estimate_cube_pose")


def estimate_bin_pose(rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray,
                      bin_info: BinInfo) -> BinEstimate | None:
    """
    TODO(T2.2): localise the hidden bin from a single observation using depth-based geometric
    analysis and the known bin dimensions and approximate search region. Estimate its centre and yaw
    only when the detected object matches the expected bin size; otherwise, return None to indicate
    that no reliable detection was found.
    """
    raise NotImplementedError("TODO: implement localization:estimate_bin_pose")
