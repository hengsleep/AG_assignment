"""T5 - Trajectory generation and joint-space control."""
from __future__ import annotations

import numpy as np

from pickplace.interfaces import A_MAX, V_MAX


class JointTrajectory:
    """Time-optimal-ish trapezoidal profile along a piecewise-linear joint-space path.

    implement the trajectory class to generate smooth, time-optimal joint-space motion
    through all specified waypoints while respecting joint velocity and acceleration limits. Ensure
    the trajectory starts and ends at rest, maintains position continuity, and achieves a duration
    close to the theoretical minimum, including handling identical start and end configurations.
    """

    def __init__(self, waypoints, v_max=V_MAX, a_max=A_MAX):
        points = np.asarray(waypoints, float)
        if points.ndim != 2 or len(points) == 0 or not np.all(np.isfinite(points)):
            raise ValueError("Expected nonempty finite joint waypoints")
        # Collinear intermediate samples need no stop; true corners do, since
        # a piecewise-linear path cannot turn at nonzero speed with bounded acceleration.
        reduced = [points[0]]
        for point in points[1:]:
            if np.max(np.abs(point-reduced[-1])) < 1e-12:
                continue
            while len(reduced) >= 2:
                a = reduced[-1]-reduced[-2]
                b = point-reduced[-1]
                if np.dot(a,b) > 0 and np.linalg.norm(a/np.linalg.norm(a)-b/np.linalg.norm(b)) < 1e-9:
                    reduced.pop()
                else:
                    break
            reduced.append(point)
        points = np.asarray(reduced)
        self.points = points
        self.segments = []
        self.ends = []
        elapsed = 0.0
        for a, b in zip(points[:-1], points[1:]):
            delta = b - a
            moving = np.abs(delta) > 1e-12
            if not np.any(moving):
                continue
            vmax = float(np.min(np.broadcast_to(v_max, delta.shape)[moving] / np.abs(delta[moving])))
            amax = float(np.min(np.broadcast_to(a_max, delta.shape)[moving] / np.abs(delta[moving])))
            ramp = min(vmax / amax, np.sqrt(1.0 / amax))
            peak = amax * ramp
            cruise = max(0.0, (1.0 - amax * ramp * ramp) / peak)
            duration = 2 * ramp + cruise
            self.segments.append((elapsed, a.copy(), delta, ramp, cruise, amax, peak, duration))
            elapsed += duration
            self.ends.append(elapsed)
        self.duration = elapsed

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (q, dq) at time t seconds (clamped to [0, duration])."""
        if t <= 0 or not self.segments:
            return self.points[0].copy(), np.zeros_like(self.points[0])
        if t >= self.duration:
            return self.points[-1].copy(), np.zeros_like(self.points[-1])
        i = int(np.searchsorted(self.ends, t, side="right"))
        start, q, delta, ramp, cruise, acc, peak, duration = self.segments[i]
        u = t - start
        if u < ramp:
            s, v = 0.5 * acc * u*u, acc*u
        elif u < ramp + cruise:
            s, v = 0.5 * acc*ramp*ramp + peak*(u-ramp), peak
        else:
            remaining = duration - u
            s, v = 1 - 0.5*acc*remaining*remaining, acc*remaining
        return q + s*delta, v*delta


def execute_trajectory(robot, traj: JointTrajectory, monitor=None) -> bool:
    """
    execute the trajectory by updating the robot's joint targets over time and
    advancing the simulation. Monitor execution for any failure condition, stopping immediately if
    one occurs. Return `True` if the trajectory completes successfully; otherwise, return `False`.
    """
    start = robot.time
    while True:
        if monitor is not None and not monitor():
            robot.set_joint_targets(robot.get_joint_state()[0])
            return False
        t = robot.time - start
        q, _ = traj.sample(t)
        robot.set_joint_targets(q)
        if t >= traj.duration:
            return True
        robot.step()


def settle(robot, q_goal, tol: float = 0.003, timeout: float = 2.0, dq_tol: float = 0.02) -> bool:
    """
    hold the robot at the target joint configuration until it settles within the
    specified position and velocity tolerances or the timeout is reached. Return `True` if the robot
    settles successfully; otherwise, return False.
    """
    robot.set_joint_targets(q_goal)
    for _ in range(max(1, int(np.ceil(timeout / robot.control_dt)))):
        q, dq, _ = robot.get_joint_state()
        if np.max(np.abs(q-q_goal)) <= tol and np.max(np.abs(dq)) <= dq_tol:
            return True
        robot.step()
    return False
