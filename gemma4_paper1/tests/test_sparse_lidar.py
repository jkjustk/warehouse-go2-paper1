"""Tests for the sparse multi-line LiDAR model.

Run:  python tests/test_sparse_lidar.py   (or pytest)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gait_visibility.scene import build_default_scene
from gait_visibility.trajectory import static
from gait_visibility.sparse_lidar import (
    uniform_lines, nonrepetitive_lines, scan_lines, _dirs_for_elevations,
)


def test_uniform_lines_count_and_span():
    e = uniform_lines(8, 40.0)
    assert e.shape == (8,)
    assert np.isclose(np.rad2deg(e[0]), -20.0) and np.isclose(np.rad2deg(e[-1]), 20.0)
    assert uniform_lines(1, 40.0).shape == (1,)


def test_dirs_are_unit_and_count():
    e = uniform_lines(4, 40.0)
    d = _dirs_for_elevations(e, h_fov_deg=90.0, h_res_deg=1.0)
    n_h = len(np.arange(-45, 45 + 1e-6, 1.0))
    assert d.shape == (n_h * 4, 3)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)


def test_scan_returns_ranges_within_bounds():
    scene = build_default_scene()
    pose = static()[0]
    e = uniform_lines(16, 40.0)
    o, d, r = scan_lines(pose, scene, e, max_range=3.0)
    assert o.shape == d.shape
    assert r.shape[0] == d.shape[0]
    assert np.all(r > 0) and np.all(r <= 3.0 + 1e-9)


def test_fewer_lines_means_fewer_rays():
    scene = build_default_scene()
    pose = static()[0]
    _, d8, _ = scan_lines(pose, scene, uniform_lines(8, 40.0))
    _, d32, _ = scan_lines(pose, scene, uniform_lines(32, 40.0))
    assert d8.shape[0] < d32.shape[0]


def test_nonrepetitive_jitters_between_scans():
    rng = np.random.default_rng(0)
    a = nonrepetitive_lines(8, 40.0, rng)
    b = nonrepetitive_lines(8, 40.0, rng)
    assert a.shape == b.shape == (8,)
    assert not np.allclose(a, b)   # different pattern each call


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print(f"  PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} sparse-lidar tests passed.")


if __name__ == "__main__":
    _run_all()
