"""Unit quaternions (w, x, y, z), numpy only.

Copied from our internal deployment code (``deploy/common/rotations.py``, commit 2a192637).
"""

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def rotate(quaternion, vector):
    """``vector`` rotated by the unit quaternion."""
    w, axis = quaternion[0], np.asarray(quaternion[1:])
    vector = np.asarray(vector, dtype=np.float64)
    t = 2.0 * np.cross(axis, vector)
    return vector + w * t + np.cross(axis, t)


def multiply(a, b):
    """The rotation ``b`` then ``a`` (Hamilton product a b)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def normalize(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def from_rotation_vector(v):
    v = np.asarray(v, dtype=np.float64)
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.concatenate(([1.0], 0.5 * v))
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * v / angle))


def yaw(q):
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
