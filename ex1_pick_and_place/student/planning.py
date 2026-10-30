"""T4 - Task planning, inverse kinematics, cartesian and joint-space motion planning."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pickplace.interfaces import Q_MAX, Q_MIN, TaskInfo

from .localization import CubeEstimate, wrap_cube_yaw
from .transforms import fk_hand

BIN_GRID = [(sx * 0.06, sy * 0.06) for sy in (-1, 0, 1) for sx in (-1, 0, 1)]  # candidate cells, bin frame [m]


@dataclass
class PickPlaceGoal:
    cube: CubeEstimate
    place_xy: np.ndarray   # (2,) where the cube centre should end up, BASE frame [m]
    place_yaw: float       # hand/cube yaw to use while placing, in (-pi/4, pi/4]


def plan_task(estimates: list[CubeEstimate], task: TaskInfo, occupied_bin_xy=()) -> list[PickPlaceGoal]:
    """
    implement task planning to select and prioritize cube-placement goals based on
    the requested colours, existing placements, and bin-slot assignments. Assign each eligible cube
    a valid, unoccupied destination while respecting required clearances and colour-specific slots,
    align placements with the bin walls, and return the goals in a sensible execution order.
    """
    if not task.bin.pose_known:
        return []
    occupied = [np.asarray(x) for x in occupied_bin_xy]
    goals = []
    for cube in sorted(estimates, key=lambda c: (np.linalg.norm(c.position[:2]), c.color)):
        if cube.color not in task.pick_colors or task.in_bin_xy(cube.position, margin=-0.01):
            continue
        cells = [task.bin.slots[cube.color]] if cube.color in task.bin.slots else BIN_GRID
        for cell in cells:
            xy = task.bin_to_base(cell)[:2]
            if not task.in_bin_xy(xy, margin=task.cube_size/2+0.01):
                continue
            if any(np.linalg.norm(xy-p) < task.cube_size+0.012 for p in occupied):
                continue
            goals.append(PickPlaceGoal(cube, xy, wrap_cube_yaw(task.bin.yaw)))
            occupied.append(xy)
            break
    return goals


def solve_ik(model: mujoco.MjModel, T_target: np.ndarray, q_init: np.ndarray, max_iter: int = 300,
             pos_tol: float = 1e-4, rot_tol: float = 1e-3) -> np.ndarray | None:
    """
    implement numerical inverse kinematics for the robot's hand using the geometric
    Jacobian to iteratively minimize the 6D pose error while respecting joint limits. Return a valid
    7-joint configuration if the target pose meets the specified position and rotation tolerances;
    otherwise, return `None`. Use a separate MjData instance to avoid modifying the robot model.
    """
    T_target = np.asarray(T_target, dtype=float)
    q_init = np.asarray(q_init, dtype=float)
    if T_target.shape != (4, 4) or q_init.shape != (7,) or not np.all(np.isfinite(T_target)) or not np.all(np.isfinite(q_init)):
        return None
    if max_iter <= 0 or pos_tol <= 0 or rot_tol <= 0:
        return None
    data = mujoco.MjData(model)
    ids = np.array([model.joint("joint"+str(i)).qposadr[0] for i in range(1,8)])
    dofs = np.array([model.joint("joint"+str(i)).dofadr[0] for i in range(1,8)])
    hand = model.body("hand").id
    lower = np.asarray(Q_MIN, dtype=float) + 1e-7
    upper = np.asarray(Q_MAX, dtype=float) - 1e-7
    q = np.clip(q_init.copy(), lower, upper)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(max_iter):
        data.qpos[ids] = q
        mujoco.mj_forward(model, data)
        R = data.xmat[hand].reshape(3,3)
        ep = T_target[:3,3] - data.xpos[hand]
        er = Rotation.from_matrix(T_target[:3,:3] @ R.T).as_rotvec()
        if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
            return q.copy()
        mujoco.mj_jacBody(model, data, jp, jr, hand)
        J = np.vstack((jp[:,dofs], jr[:,dofs]))
        error = np.r_[ep, er]
        try:
            dq = J.T @ np.linalg.solve(J@J.T + 0.0001*np.eye(6), error)
        except np.linalg.LinAlgError:
            return None
        dq *= min(1.0, 0.15/max(np.max(np.abs(dq)), 1e-12))
        q = np.clip(q+dq, Q_MIN+1e-6, Q_MAX-1e-6)
    return None


def cartesian_path(model: mujoco.MjModel, q_start: np.ndarray, T_target: np.ndarray, step: float = 0.01) -> list[np.ndarray] | None:
    """
    implement straight-line Cartesian motion planning for the robot's hand by
    interpolating position and orientation between the start and target poses. Solve IK sequentially
    using the previous solution as the initial estimate, returning the complete joint trajectory if
    all samples are valid and continuous, or `None` if IK fails or a joint discontinuity is detected.
    """
    q_start = np.asarray(q_start, dtype=float)
    T_target = np.asarray(T_target, dtype=float)
    if q_start.shape != (7,) or T_target.shape != (4, 4) or step <= 0 or not np.all(np.isfinite(q_start)) or not np.all(np.isfinite(T_target)):
        return None
    T0 = fk_hand(q_start)
    rotations = Rotation.from_matrix(np.stack([T0[:3,:3], T_target[:3,:3]]))
    slerp = Slerp([0,1], rotations)
    angle = (rotations[1]*rotations[0].inv()).magnitude()
    n = max(1, int(np.ceil(np.linalg.norm(T_target[:3,3]-T0[:3,3])/step)), int(np.ceil(angle/0.08)))
    path = [q_start.copy()]
    for t in np.linspace(0,1,n+1)[1:]:
        T = np.eye(4)
        T[:3,:3] = slerp(t).as_matrix()
        T[:3,3] = (1-t)*T0[:3,3]+t*T_target[:3,3]
        q = solve_ik(model, T, path[-1])
        if q is None or np.max(np.abs(q-path[-1])) > 0.5:
            return None
        path.append(q)
    return path


def plan_path(q_start: np.ndarray, q_goal: np.ndarray, checker, rng: np.random.Generator | None = None,
              max_iter: int = 3000, step: float = 0.3, gripper_width: float = 0.08) -> list[np.ndarray] | None:
    """
    implement collision-free joint-space path planning between the start and goal
    configurations. Prioritize a direct path when possible, otherwise use a sampling-based planner
    to find a valid route, then simplify it while ensuring all waypoints respect joint limits and
    every segment is collision-free. Return the resulting waypoint sequence or `None` if no valid path
    is found within the iteration limit.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    start, goal = np.asarray(q_start), np.asarray(q_goal)
    def free(a, b):
        return checker.segment_free(a, b, gripper_width=gripper_width)
    if np.any(start < Q_MIN) or np.any(start > Q_MAX) or np.any(goal < Q_MIN) or np.any(goal > Q_MAX):
        return None
    if free(start, goal):
        return [start.copy(), goal.copy()]
    if checker.in_collision(start, gripper_width=gripper_width) or checker.in_collision(goal, gripper_width=gripper_width):
        return None
    trees = [([start.copy()], [-1]), ([goal.copy()], [-1])]
    def extend(tree, target):
        nodes, parents = tree
        i = int(np.argmin([np.linalg.norm(x-target) for x in nodes]))
        d = target-nodes[i]
        q = nodes[i] + d*min(1.0, step/max(np.linalg.norm(d),1e-12))
        if not free(nodes[i], q):
            return None
        nodes.append(q); parents.append(i)
        return len(nodes)-1
    def trace(tree, i):
        result = []
        while i >= 0:
            result.append(tree[0][i]); i = tree[1][i]
        return result[::-1]
    for iteration in range(max_iter):
        side = iteration % 2
        a, b = trees[side], trees[1-side]
        target = b[0][0] if rng.random() < 0.15 else rng.uniform(Q_MIN, Q_MAX)
        ia = extend(a, target)
        if ia is None:
            continue
        for _ in range(80):
            ib = extend(b, a[0][ia])
            if ib is None:
                break
            if np.linalg.norm(b[0][ib]-a[0][ia]) < 1e-8:
                left, right = trace(a, ia), trace(b, ib)
                path = left + right[-2::-1] if side == 0 else right + left[-2::-1]
                for _ in range(80):
                    i, j = sorted(rng.integers(0,len(path),2))
                    if j > i+1 and free(path[i],path[j]):
                        path = path[:i+1] + path[j:]
                return path
    return None


