# tests/test_geom.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils.geom import se3_from_rt, se3_inv, se3_relative, rot_z, se3_to_xyyaw


def test_se3_inverse_identity():
    R = np.eye(3)
    t = np.array([1.0, 2.0, 3.0])
    T = se3_from_rt(R, t)
    T_inv = se3_inv(T)
    I = T_inv @ T
    # Check if close to identity
    assert np.allclose(I, np.eye(4), atol=1e-7), "T_inv * T should be identity"


def test_relative_pose_simple_translation():
    # Pose 1: at origin
    R1 = np.eye(3)
    t1 = np.zeros(3)
    T1 = se3_from_rt(R1, t1)

    # Pose 2: moved 1m in x, 0.5m in y
    R2 = np.eye(3)
    t2 = np.array([1.0, 0.5, 0.0])
    T2 = se3_from_rt(R2, t2)

    dT = se3_relative(T1, T2)
    d = dT[:3, 3]

    assert np.allclose(d, t2, atol=1e-7), "Relative translation from origin should equal t2"


def test_relative_pose_with_rotation():
    # Pose 1: at origin
    R1 = np.eye(3)
    t1 = np.zeros(3)
    T1 = se3_from_rt(R1, t1)

    # Pose 2: rotated by 90deg around z and translated by [1,0,0] in world
    theta = np.deg2rad(90.0)
    R2 = rot_z(theta)
    t2 = np.array([1.0, 0.0, 0.0])
    T2 = se3_from_rt(R2, t2)

    dT = se3_relative(T1, T2)
    # relative pose from origin is just T2
    assert np.allclose(dT, T2, atol=1e-7), "Relative from origin should just be T2"

    # Check xy-yaw reduction
    xyyaw = se3_to_xyyaw(dT)
    x, y, yaw = xyyaw
    assert np.allclose([x, y], [1.0, 0.0], atol=1e-7), "x,y should match translation"
    assert np.isclose(yaw, theta, atol=1e-7), "yaw should match rotation angle"


if __name__ == "__main__":
    test_se3_inverse_identity()
    test_relative_pose_simple_translation()
    test_relative_pose_with_rotation()
    print("All geom tests passed ✅")
