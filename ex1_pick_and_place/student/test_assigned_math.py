import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from pickplace.calibration import T_HAND_CAM, T_HAND_TCP
from pickplace.config import Q_HOME
from pickplace.scene import build_robot_only
from student.planning import cartesian_path, solve_ik
from student.transforms import (
    backproject, backproject_depth, camera_pose, dh_transform, fk_hand,
    invert_T, make_T, project, rot_z, transform_points,
)
from pickplace.interfaces import Q_MAX, Q_MIN


class AssignedMathTests(unittest.TestCase):
  def test_homogeneous_transform_operations(self):
    R = Rotation.from_euler("xyz", [0.2, -0.3, 0.7]).as_matrix()
    T = make_T(R, [0.4, -0.2, 0.8])
    assert np.allclose(invert_T(T) @ T, np.eye(4), atol=1e-12)
    assert np.allclose(transform_points(T, [[0, 0, 0], [1, 2, 3]])[0], T[:3, 3])
    assert np.allclose(rot_z(np.pi / 2), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    assert np.allclose(dh_transform(0, 0, 0, 0), np.eye(4))


  def test_fk_matches_private_mujoco_model_and_calibration(self):
    model = build_robot_only()
    data = mujoco.MjData(model)
    joint_ids = [model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
    hand_id = model.body("hand").id
    rng = np.random.default_rng(17)
    for q in [np.asarray(Q_HOME), rng.uniform(-0.5, 0.5, 7)]:
        data.qpos[joint_ids] = q
        mujoco.mj_forward(model, data)
        expected = np.eye(4)
        expected[:3, :3] = data.xmat[hand_id].reshape(3, 3)
        expected[:3, 3] = data.xpos[hand_id]
        assert np.allclose(fk_hand(q), expected, atol=1e-6)
        assert np.allclose(camera_pose(q, T_HAND_CAM), expected @ T_HAND_CAM, atol=1e-6)
    assert np.allclose(T_HAND_TCP[:3, 3], [0, 0, 0.1034])


  def test_camera_projection_backprojection_round_trip(self):
    K = np.array([[240., 0, 159.5], [0, 240., 119.5], [0, 0, 1.]])
    p = backproject(212., 82., 0.73, K)
    assert np.allclose(project(p, K), (212., 82.))
    depth = np.array([[1.0, 0.0], [np.nan, 2.0]])
    points, pixels = backproject_depth(depth, K)
    assert np.array_equal(pixels, [[0, 0], [1, 1]])
    assert np.allclose(points[0], backproject(0, 0, 1., K))


  def test_ik_limits_and_cartesian_path_continuity(self):
    model = build_robot_only()
    q0 = np.asarray(Q_HOME, dtype=float)
    target = fk_hand(q0)
    solved = solve_ik(model, target, q0)
    assert solved is not None
    assert np.all(solved >= np.asarray(Q_MIN))
    assert np.all(solved <= np.asarray(Q_MAX))
    path = cartesian_path(model, q0, target)
    assert path is not None and len(path) == 2
    assert np.array_equal(path[0], q0)
    assert np.max(np.abs(np.diff(path, axis=0))) < 1e-8

    shifted = target.copy()
    shifted[:3, 3] += [0.005, 0, 0]
    path = cartesian_path(model, q0, shifted, step=0.002)
    assert path is not None
    assert all(np.max(np.abs(b-a)) <= 0.5 for a, b in zip(path[:-1], path[1:]))


if __name__ == "__main__":
    unittest.main()
