"""Unit tests for the ROS-free deskew core (motion compensation).

The decisive property: if a moving sensor observes a STATIC world point, deskewing
each return with the sensor pose at its own timestamp must map every return back to
that single world location. A naive (single-pose) merge would smear it across the
sweep -- that smear is exactly what deskew removes.

Run with pytest, or directly:  python tests/test_deskew.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gait_visibility.deskew import (
    quat_normalize, quat_to_rotmat, quat_slerp, PoseInterpolator,
    deskew, rays_from_deskewed,
)


def _axis_angle_quat(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(angle / 2.0)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(angle / 2.0)])


def test_quat_to_rotmat_orthonormal_and_known():
    q = _axis_angle_quat([0, 0, 1], np.pi / 2)   # +90 deg about z
    R = quat_to_rotmat(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
    # rotating +x by +90 about z gives +y
    assert np.allclose(R @ np.array([1, 0, 0.0]), np.array([0, 1, 0.0]), atol=1e-9)


def test_slerp_endpoints_and_midpoint():
    q0 = _axis_angle_quat([0, 0, 1], 0.0)
    q1 = _axis_angle_quat([0, 0, 1], np.pi / 2)
    assert np.allclose(quat_slerp(q0, q1, 0.0), quat_normalize(q0), atol=1e-9)
    assert np.allclose(np.abs(quat_slerp(q0, q1, 1.0)), np.abs(quat_normalize(q1)), atol=1e-9)
    mid = quat_slerp(q0, q1, 0.5)
    expected = _axis_angle_quat([0, 0, 1], np.pi / 4)
    assert np.allclose(np.abs(mid), np.abs(expected), atol=1e-9)


def test_interpolator_recovers_samples():
    times = np.array([0.0, 1.0, 2.0])
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.0]])
    quats = np.stack([_axis_angle_quat([0, 0, 1], a) for a in [0.0, 0.5, 1.0]])
    interp = PoseInterpolator(times, pos, quats)
    p, R = interp.at(times)
    assert np.allclose(p, pos, atol=1e-9)
    for i in range(3):
        assert np.allclose(R[i], quat_to_rotmat(quats[i]), atol=1e-9)
    # clamping outside the range
    p_lo, _ = interp.at(np.array([-5.0]))
    p_hi, _ = interp.at(np.array([99.0]))
    assert np.allclose(p_lo[0], pos[0]) and np.allclose(p_hi[0], pos[-1])


def test_deskew_static_point_collapses():
    # a single static world point
    X = np.array([2.0, -0.3, 0.5])

    # sensor sweeps during the scan: translating + rotating about z
    n = 64
    ts = np.linspace(0.0, 0.08, n)                 # 80 ms sweep
    angles = np.deg2rad(10.0) * (ts / ts[-1])      # up to 10 deg yaw across the sweep
    positions = np.stack([0.3 * ts / ts[-1], 0.1 * np.sin(ts * 20), np.zeros(n)], axis=1)
    quats = np.stack([_axis_angle_quat([0, 0, 1], a) for a in angles])
    interp = PoseInterpolator(ts, positions, quats)

    # the raw per-point SENSOR-frame measurement of X at each timestamp
    pos_t, R_t = interp.at(ts)
    pts_sensor = np.einsum("pij,pj->pi", np.transpose(R_t, (0, 2, 1)), (X - pos_t))

    # deskew with the true trajectory -> every point must land back on X
    pts_world, origins = deskew(pts_sensor, ts, interp, ref_time=None)
    assert np.allclose(pts_world, X[None, :], atol=1e-9), \
        f"max dev {np.abs(pts_world - X).max():.2e}"

    # a naive single-pose merge (use the mid-scan pose for ALL points) smears it
    mid = len(ts) // 2
    R_mid = R_t[mid]; p_mid = pos_t[mid]
    pts_naive = np.einsum("ij,pj->pi", R_mid, pts_sensor) + p_mid
    assert pts_naive.std(axis=0).max() > 1e-3, "naive merge should smear the point"


def test_rays_from_deskewed_roundtrip():
    origins = np.array([[0.0, 0, 0], [0, 0, 0.0]])
    pts = np.array([[1.0, 0, 0], [0, 2.0, 0]])
    o, d, r = rays_from_deskewed(pts, origins)
    assert np.allclose(r, [1.0, 2.0])
    assert np.allclose(d[0], [1, 0, 0]) and np.allclose(d[1], [0, 1, 0])
    assert np.allclose(o, origins)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print(f"  PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} deskew tests passed.")


if __name__ == "__main__":
    _run_all()
