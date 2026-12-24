"""How the motion-capture rigid body is turned on the pelvis, measured from a run.

Motive gives a rigid body the world's axes at the moment it is created, so its axes match
the pelvis's only if the robot then stood upright and faced the world's +x exactly. A
rigid body made while the robot hung in its harness is turned by whatever angle the robot
happened to hang at. The pelvis orientation the policy's goal reads is then wrong by that
turn, and so is the direction of every position error it sees.

The pelvis IMU measures the same tilt in the pelvis's own axes. Gravity seen in the two
frames differs by exactly the turn between them, so a run in which the pelvis tilted in
more than one direction fixes all three angles, the heading included: tilting forward shows
up in the rigid body's axes as partly sideways when the body is turned about the vertical.

    g_imu = R_imu^T down,   g_capture = R_capture^T down,   g_capture = correction^T g_imu

and the pelvis orientation is ``R_capture * correction``. ``correction`` goes on the right
of the mount rotation the run was started with (``PelvisSettings.mount_rotation``).
"""

import numpy as np

DOWN = np.array([0.0, 0.0, -1.0])


def _matrices(quat_wxyz):
    w, x, y, z = np.moveaxis(np.asarray(quat_wxyz, np.float64), -1, 0)
    return np.stack((
        np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
        np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
        np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1),
    ), -2)


def _quaternion(matrix):
    """wxyz of a rotation matrix."""
    m = np.asarray(matrix, np.float64)
    k = np.array([
        [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
        [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
        [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
        [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]],
    ]) / 3.0
    values, vectors = np.linalg.eigh(k)
    x, y, z, w = vectors[:, np.argmax(values)]
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


def yaw_pitch_roll_deg(quat_wxyz):
    """ZYX angles of a rotation, in degrees."""
    m = _matrices(quat_wxyz)
    return (
        float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))),
        float(np.degrees(-np.arcsin(np.clip(m[2, 0], -1, 1)))),
        float(np.degrees(np.arctan2(m[2, 1], m[2, 2]))),
    )


def correction_from_gravity(capture_quat_wxyz, imu_quat_wxyz):
    """The rotation that carries the captured pelvis orientation onto the IMU's tilt.

    ``capture_quat_wxyz`` [n, 4]: the pelvis orientation motion capture gave (rigid body
    times the mount rotation in use); ``imu_quat_wxyz`` [n, 4]: the pelvis IMU's, same ticks.
    Returns ``(correction wxyz, report)``; the pelvis orientation is ``capture * correction``.

    ``report['tilt_spread_deg']`` is the spread of the pelvis's tilt along its two horizontal
    axes; the heading part of the correction is only as good as the smaller of the two is
    large (a robot that only stood still fixes the tilt of the mount, not its heading).
    """
    g_capture = np.swapaxes(_matrices(capture_quat_wxyz), -1, -2) @ DOWN
    g_imu = np.swapaxes(_matrices(imu_quat_wxyz), -1, -2) @ DOWN
    # Kabsch: the rotation Q with Q g_imu = g_capture in the least-squares sense.
    u, _, vt = np.linalg.svd(g_capture.T @ g_imu)
    q = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    residual = np.degrees(np.linalg.norm(g_imu @ q.T - g_capture, axis=1))
    centred = g_imu[:, :2] - g_imu[:, :2].mean(axis=0)
    spread = np.degrees(np.sqrt(np.clip(np.linalg.eigvalsh(centred.T @ centred / len(centred)), 0, None)))
    correction = _quaternion(q)  # capture^T = Q true^T, so true = capture Q
    yaw, pitch, roll = yaw_pitch_roll_deg(correction)
    return correction, {
        "ticks": len(g_imu),
        "yaw_deg": round(yaw, 2),
        "pitch_deg": round(pitch, 2),
        "roll_deg": round(roll, 2),
        "residual_deg_median": round(float(np.median(residual)), 2),
        "tilt_spread_deg": [round(float(s), 2) for s in spread[::-1]],
    }


def correction_from_record(record, max_capture_age=0.06):
    """``correction_from_gravity`` over a tick record's ticks with a new tracked pose."""
    fresh = (np.asarray(record["odom_source"]) == 6) & (np.asarray(record["mocap_age_ns"]) < max_capture_age * 1e9)
    if fresh.sum() < 50:
        raise ValueError(f"only {int(fresh.sum())} ticks with a new motion-capture pose")
    return correction_from_gravity(record["mocap_quat_wxyz"][fresh], record["imu_quat_wxyz"][fresh])


G1_FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


class PelvisAboveFeet:
    """Pelvis height above the lowest point of the feet, from joint angles and the pelvis tilt."""

    def __init__(self, joint_names, model_path, foot_bodies=G1_FOOT_BODIES):
        import mujoco

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.qpos_address = [int(self.model.joint(name).qposadr[0]) for name in joint_names]
        feet = {self.model.body(name).id for name in foot_bodies}
        self.foot_meshes = []
        for geom in range(self.model.ngeom):
            if self.model.geom_bodyid[geom] in feet and self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = self.model.geom_dataid[geom]
                first = self.model.mesh_vertadr[mesh]
                self.foot_meshes.append((geom, self.model.mesh_vert[first:first + self.model.mesh_vertnum[mesh]]))

    def height(self, joint_pos, quat_wxyz):
        """With the pelvis at ``quat_wxyz`` (its heading does not matter) and the joints at ``joint_pos``."""
        self.data.qpos[:3] = 0.0
        self.data.qpos[3:7] = quat_wxyz
        self.data.qpos[self.qpos_address] = joint_pos
        self.mujoco.mj_kinematics(self.model, self.data)
        lowest = min(float((vertices @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom])[:, 2].min())
                     for geom, vertices in self.foot_meshes)
        return -lowest
