# utils/geom.py

import numpy as np


def se3_from_rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Build a 4x4 SE(3) transform from rotation (3x3) and translation (3,).
    T = [[R, t],
         [0, 0, 0, 1]]

    R: (3,3) rotation matrix
    t: (3,) translation vector
    """
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def se3_inv(T: np.ndarray) -> np.ndarray:
    """
    Inverse of a 4x4 SE(3) transform.

    If T = [R t; 0 1], then T^{-1} = [R^T, -R^T t; 0, 1].
    """
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=float)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def se3_relative(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """
    Compute relative pose ΔT12 = T1^{-1} * T2.

    T1, T2: 4x4 SE(3) transforms in the same world frame.
    Returns ΔT: transform that maps coordinates from frame 1 to frame 2.
    """
    return se3_inv(T1) @ T2


def yaw_from_rotation(R: np.ndarray) -> float:
    """
    Extract yaw (heading) from a rotation matrix R (3x3).

    Here we assume yaw is rotation around the 'up' axis.
    Depending on convention you might use different axes.
    For simplicity we use a common robotics convention:

    yaw = atan2(R[1,0], R[0,0])

    Adjust this if your axes differ.
    """
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return float(yaw)


def se3_to_xyyaw(T: np.ndarray) -> np.ndarray:
    """
    Reduce SE(3) pose to a simple 2D state [x, y, yaw].

    We take:
      x = T[0,3]
      y = T[1,3]
      yaw from rotation matrix.

    This is useful for a 2D EKF model.
    """
    x = T[0, 3]
    y = T[1, 3]  # using X-Y plane, adjust if you want X-Z
    R = T[:3, :3]
    yaw = yaw_from_rotation(R)
    return np.array([x, y, yaw], dtype=float)


def rot_z(theta: float) -> np.ndarray:
    """
    Rotation matrix for rotation around z-axis by angle theta (rad).

    Rz = [[ cosθ, -sinθ, 0],
          [ sinθ,  cosθ, 0],
          [   0,     0, 1]]
    """
    c = np.cos(theta)
    s = np.sin(theta)
    R = np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=float)
    return R
