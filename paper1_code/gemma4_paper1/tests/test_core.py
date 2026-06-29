"""Unit tests for the gait_visibility research core.

Covers the minimum the prompt (s6, Phase 1) asks for, plus the phase estimator:

  * ray-AABB hits/misses a known box at the right distance
  * scene labels are non-empty and correctly nested/disjoint
  * a single static scan observes the front cavity but NOT the hidden back faces
  * motion strictly increases the observed-voxel count vs static
  * the Hilbert phase estimator tracks a known phase ramp (low circular RMSE)
  * VisibilityField marks free-space voxels along a ray and the terminal hit voxel

Run with pytest, or directly:  python tests/test_core.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gait_visibility.geometry import VoxelGrid, ray_aabb, nearest_hit
from gait_visibility.scene import build_default_scene, Scene, Box
from gait_visibility.trajectory import GaitParams, trot, static, smoothed
from gait_visibility.sensor import LidarSpec, scan
from gait_visibility.visibility import VisibilityField
from gait_visibility.gait_phase import estimate_phase, circular_rmse, to_bins


# --------------------------------------------------------------------------- #
def test_ray_aabb_hit_distance():
    # box from x=1..2, ray from origin along +x should enter at t=1
    origins = np.array([[0.0, 0.0, 0.0]])
    dirs = np.array([[1.0, 0.0, 0.0]])
    box_min = np.array([[1.0, -0.5, -0.5]])
    box_max = np.array([[2.0, 0.5, 0.5]])
    t_enter, t_exit, hit = ray_aabb(origins, dirs, box_min, box_max)
    assert bool(hit[0, 0]) is True
    assert abs(t_enter[0, 0] - 1.0) < 1e-9
    assert abs(t_exit[0, 0] - 2.0) < 1e-9

    d = nearest_hit(origins, dirs, box_min, box_max, max_range=10.0)
    assert abs(d[0] - 1.0) < 1e-9

    # a ray pointing away (-x) misses -> clamped to max_range
    d_miss = nearest_hit(origins, np.array([[-1.0, 0.0, 0.0]]),
                         box_min, box_max, max_range=10.0)
    assert abs(d_miss[0] - 10.0) < 1e-9


def test_scene_labels_nonempty_and_nested():
    scene = build_default_scene()
    grid = VoxelGrid(scene.shelf_lo, scene.shelf_hi, 0.03)
    cavity, deep, hidden = scene.label_volume(grid)

    assert cavity.sum() > 0
    assert deep.sum() > 0
    assert hidden.sum() > 0
    # deep is a strict subset of cavity
    assert np.all(deep <= cavity)
    assert not np.all(cavity == deep)  # there is shallow cavity too
    # deep voxels are all beyond the depth threshold
    centers = grid.all_centers()
    assert np.all(centers[deep, 0] >= scene.deep_thresh - 1e-9)
    # cavity excludes solids: no cavity voxel sits inside a solid box
    mins, maxs = scene.solid_arrays()
    c = centers[cavity]
    inside_any = np.zeros(c.shape[0], bool)
    for lo, hi in zip(mins, maxs):
        inside_any |= np.all((c >= lo) & (c <= hi), axis=1)
    assert not inside_any.any()


def _field(poses, scene, spec, grid):
    vf = VisibilityField(grid, n_phase_bins=8)
    for pose in poses:
        o, d, r = scan(pose, scene, spec)
        vf.integrate(o, d, r, phi=pose.phi, max_range=spec.max_range)
    return vf


def test_static_sees_front_cavity_not_hidden():
    scene = build_default_scene()
    spec = LidarSpec()
    grid = VoxelGrid(scene.shelf_lo, scene.shelf_hi, 0.03)
    cavity, deep, hidden = scene.label_volume(grid)

    vf = _field(static(), scene, spec, grid)
    cav_cov = vf.coverage(cavity)
    hid_rec = vf.coverage(hidden)

    assert cav_cov > 0.05, "static must observe at least the shallow front cavity"
    # a single frozen straight-ahead view should recover essentially none of the
    # occluded back-row near-faces (allow a sliver of edge clipping)
    assert hid_rec < 0.20, f"static unexpectedly sees hidden faces: {hid_rec:.3f}"


def test_motion_increases_observed_count_and_recovery():
    scene = build_default_scene()
    spec = LidarSpec()
    grid = VoxelGrid(scene.shelf_lo, scene.shelf_hi, 0.03)
    cavity, deep, hidden = scene.label_volume(grid)

    vf_static = _field(static(), scene, spec, grid)
    vf_trot = _field(trot(), scene, spec, grid)

    # motion strictly increases the number of observed voxels
    assert int(vf_trot.observed_mask().sum()) > int(vf_static.observed_mask().sum())
    # and it recovers more of the cavity and more hidden faces
    assert vf_trot.coverage(cavity) > vf_static.coverage(cavity)
    assert vf_trot.coverage(hidden) >= vf_static.coverage(hidden)


def test_smoothed_control_matches_frame_count_and_path():
    # fairness guard: the control must use the SAME number of frames over the SAME
    # lateral span as the trot (only the oscillation differs).
    p = GaitParams()
    tr = trot(p)
    sm = smoothed(p)
    assert len(tr) == len(sm) == p.n_scans
    ys_tr = np.array([pose.origin[1] for pose in tr])
    ys_sm = np.array([pose.origin[1] for pose in sm])
    assert np.allclose(ys_tr, ys_sm)
    # smoothed has constant height and zero pitch/roll (identity rotation)
    zs_sm = np.array([pose.origin[2] for pose in sm])
    assert np.allclose(zs_sm, p.z_nom)
    assert all(np.allclose(pose.R, np.eye(3)) for pose in sm)
    # trot actually oscillates in height
    zs_tr = np.array([pose.origin[2] for pose in tr])
    assert zs_tr.std() > 1e-3


def test_phase_estimator_tracks_ramp():
    fs = 200.0
    t = np.arange(0, 8.0, 1.0 / fs)
    f = 1.6
    true_phi = np.mod(2 * np.pi * f * t, 2 * np.pi)
    sig = np.sin(true_phi) + 0.02 * np.random.default_rng(1).standard_normal(t.size)
    est = estimate_phase(sig, fs)
    rmse = circular_rmse(est, true_phi)
    assert rmse < 0.30, f"phase RMSE too high: {rmse:.3f} rad"

    # binning sanity: bins are in range and use all k slots on a full ramp
    bins = to_bins(true_phi, 8)
    assert bins.min() >= 0 and bins.max() <= 7
    assert len(np.unique(bins)) == 8


def test_visibility_marks_free_and_hit():
    # a tiny ROI (x in [0,1]); one ray from x=-0.5 along +x terminates at world x=0.575
    grid = VoxelGrid([0.0, -0.1, -0.1], [1.0, 0.1, 0.1], 0.05)
    vf = VisibilityField(grid, n_phase_bins=4)
    origins = np.array([[-0.5, 0.0, 0.0]])
    dirs = np.array([[1.0, 0.0, 0.0]])
    ranges = np.array([1.075])          # hit world-x = -0.5 + 1.075 = 0.575 (inside ROI)
    vf.integrate(origins, dirs, ranges, phi=0.0, max_range=3.0)

    assert vf.observed_mask().sum() > 0
    assert vf.hit_mask().sum() == 1    # exactly one terminal voxel
    # the hit voxel is the one containing world x = 0.575
    hit_idx = np.nonzero(vf.hit_mask())[0]
    centers = grid.all_centers()[hit_idx]
    assert abs(centers[0, 0] - 0.575) < 0.05
    # free voxels precede the hit; nothing observed past the surface
    obs = vf.observed_mask().reshape(tuple(int(d) for d in grid.dims))
    xs_observed = np.where(obs.any(axis=(1, 2)))[0]
    x_world = grid.min_corner[0] + (xs_observed + 0.5) * grid.voxel_size
    assert x_world.max() <= 0.575 + grid.voxel_size


# --------------------------------------------------------------------------- #
def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
        passed += 1
    print(f"\n{passed}/{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
