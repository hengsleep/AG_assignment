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
    P, uv = backproject_depth(depth, K, det.mask)
    if len(P) < 8: return None
    B = transform_points(T_base_cam, P)
    # The visible top face is the high, nearly horizontal depth cluster.
    ztop = np.quantile(B[:,2], .75)
    top = B[B[:,2] >= ztop - max(.004, cube_size*.18)]
    if len(top) < 5: top = B
    xy = np.median(top[:,:2], axis=0)
    zc = float(np.median(top[:,2]) - cube_size/2)
    C = top[:,:2] - np.mean(top[:,:2], axis=0)
    cov = C.T @ C / max(len(C),1)
    vals, vecs = np.linalg.eigh(cov)
    yaw = math.atan2(vecs[1, -1], vecs[0, -1])
    return CubeEstimate(det.color, np.array([xy[0], xy[1], zc]), wrap_cube_yaw(yaw), len(top))


def estimate_bin_pose(rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray,
                      bin_info: BinInfo) -> BinEstimate | None:
    """
    TODO(T2.2): localise the hidden bin from a single observation using depth-based geometric
    analysis and the known bin dimensions and approximate search region. Estimate its centre and yaw
    only when the detected object matches the expected bin size; otherwise, return None to indicate
    that no reliable detection was found.
    """
    P, _ = backproject_depth(depth, K)
    if len(P) < 40: return None
    B = transform_points(T_base_cam, P)
    # Candidate tan surfaces: segmentation by base height in the expected bin footprint prior.
    lo, hi = bin_info.search_x
    ylo, yhi = bin_info.search_y_abs
    side = 1.0 if T_base_cam[1, 3] >= 0 else -1.0
    region = (B[:,0] >= lo-.12) & (B[:,0] <= hi+.12) & (side*B[:,1] >= ylo-.10) & (side*B[:,1] <= yhi+.12)
    # Bin floor/walls are near table height; find dense points with warm, low-chroma RGB.
    rgbf = np.asarray(rgb, dtype=float)
    if rgbf.max() > 1.5: rgbf /= 255.
    # Recreate pixel index alignment for all valid depth points.
    _, uv = backproject_depth(depth, K)
    pix = rgbf[uv[:,1], uv[:,0]]
    tan = (pix[:,0] > pix[:,2]*1.12) & (pix[:,0] > .20) & (pix[:,1] > .13) & (pix[:,0] < .85)
    cand = B[region & tan]
    if len(cand) < 50: return None
    # Select the dense coherent tan cluster within the camera's signed-side prior.
    from scipy.spatial import cKDTree
    tree = cKDTree(cand[:,:2]); counts = tree.query_ball_point(cand[:,:2], .055, return_length=True)
    core = cand[counts >= max(8, int(.04*len(cand)))]
    if len(core) < 30: core = cand
    outer = np.asarray(bin_info.outer, dtype=float)
    wall = core[core[:,2] > .025]
    if len(wall) < 30: return None
    xy = wall[:,:2]
    best = None
    for angle in np.linspace(-np.pi/4, np.pi/4, 361):
        c, s = np.cos(angle), np.sin(angle)
        local = xy @ np.array([[c, -s], [s, c]])
        qlo, qhi = np.quantile(local, [.05, .95], axis=0)
        centre_local = (qlo + qhi) / 2
        centered = local-centre_local
        edge = np.minimum(np.abs(np.abs(centered[:,0])-outer[0]/2),
                          np.abs(np.abs(centered[:,1])-outer[1]/2))
        span = qhi-qlo
        score = np.median(np.minimum(edge, .03)) + .25*np.mean(np.abs(span-outer))
        if best is None or score < best[0]: best=(score, angle, centre_local, span)
    score, yaw, centre_local, span = best
    if score > .025 or np.any(span < outer*.55) or np.any(span > outer*1.5): return None
    c, s = np.cos(yaw), np.sin(yaw)
    med = np.array([[c, -s], [s, c]]) @ centre_local
    if not (lo-.12 <= med[0] <= hi+.12 and ylo-.12 <= side*med[1] <= yhi+.12): return None
    return BinEstimate(med, wrap_cube_yaw(yaw), len(wall))
