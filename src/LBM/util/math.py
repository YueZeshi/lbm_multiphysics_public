"""Numerical and geometry utilities."""
import numpy as np
from scipy.spatial.transform import Rotation


def vectors_to_euler(v1, v2, seq="zyx", degrees=False):
    """Euler angles rotating `v1` onto `v2`, in the convention of `seq`.

    Collinear v1/v2 (same or opposite) are special-cased; `degrees` selects
    degrees over radians.
    """
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)

    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        return np.zeros(3)

    u1 = v1 / np.linalg.norm(v1)
    u2 = v2 / np.linalg.norm(v2)

    cos_angle = np.clip(np.dot(u1, u2), -1.0, 1.0)

    if cos_angle > 0.9999:
        return np.zeros(3)
    elif cos_angle < -0.9999:
        axis = np.cross(u1, [1, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u1, [0, 1, 0])
        axis = axis / np.linalg.norm(axis)
        rot = Rotation.from_rotvec(np.pi * axis)
    else:
        axis = np.cross(u1, u2)
        axis = axis / np.linalg.norm(axis)
        angle = np.arccos(cos_angle)
        rot = Rotation.from_rotvec(angle * axis)

    return rot.as_euler(seq, degrees=degrees)


def direction_to_euler(x, y, z, seq="zyx", degrees=False):
    """Euler angles rotating forward (0,0,1) to (x, y, z)."""
    return vectors_to_euler((0, 0, 1), (x, y, z), seq, degrees)


def clamp(val, min_val, max_val):
    """Clamp val to [min_val, max_val]."""
    return max(min_val, min(max_val, val))


def safe_div(a, b):
    """Safe division: return 0.0 when b == 0."""
    return a / b if b != 0 else 0.0
