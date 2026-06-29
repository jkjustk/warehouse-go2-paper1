"""Tests for the vertical-slide control trajectory.

The slide control must be a FAIR baseline: identical frame count and lateral pass to
the trot, identical vertical bob, but level orientation (zero pitch/roll). That makes
`trot - vertical_slide` isolate exactly the angular oscillation.

Run:  python tests/test_controls.py   (or pytest)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gait_visibility.trajectory import GaitParams, trot, smoothed
from gait_visibility.slide_control import vertical_slide


def test_slide_matches_trot_frames_and_path():
    p = GaitParams()
    tr, sl = trot(p), vertical_slide(p)
    assert len(tr) == len(sl) == p.n_scans
    # same lateral pass
    assert np.allclose([q.origin[1] for q in tr], [q.origin[1] for q in sl])
    # SAME vertical bob as trot (the whole point: a slide can reproduce the height)
    assert np.allclose([q.origin[2] for q in tr], [q.origin[2] for q in sl])
    assert np.array([q.origin[2] for q in sl]).std() > 1e-3   # it really does bob


def test_slide_is_level_unlike_trot():
    p = GaitParams()
    sl = vertical_slide(p)
    tr = trot(p)
    # slide keeps the sensor level (identity rotation): no angular oscillation
    assert all(np.allclose(q.R, np.eye(3)) for q in sl)
    # trot is NOT level (it pitches/rolls) at most poses
    assert not all(np.allclose(q.R, np.eye(3)) for q in tr)


def test_slide_differs_from_smoothed_only_in_height():
    p = GaitParams()
    sl, sm = vertical_slide(p), smoothed(p)
    # both level
    assert all(np.allclose(q.R, np.eye(3)) for q in sl)
    assert all(np.allclose(q.R, np.eye(3)) for q in sm)
    # smoothed is constant height; slide oscillates
    assert np.allclose([q.origin[2] for q in sm], p.z_nom)
    assert np.array([q.origin[2] for q in sl]).std() > 1e-3


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print(f"  PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} control tests passed.")


if __name__ == "__main__":
    _run_all()
