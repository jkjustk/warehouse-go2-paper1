"""VisibilityField -- the contribution of Paper 1.

The research object is a *probabilistic visibility field over shelf space*, not a
point cloud. For each voxel x of the shelf ROI we accumulate, across a trajectory:

    observed[x] : how many rays ever reached x (free-space traversal OR a hit there)
    free[x]     : how many rays passed THROUGH x without terminating (empty space)
    hit[x]      : how many rays terminated on a surface inside x (a solid face)

From counts we read off the three fields the paper cares about:

    P_observed(x) = observed[x] > 0            (has x ever been seen, free or hit)
    P_hidden(x)   = (x in cavity) & ~observed  (still unseen due to occlusion)
    P_visible(x)  = per-frame observability, exposed via observed_count grids

Crucially we also keep, per gait-phase bin k, the set of voxels first observable
*from poses in that phase bin*. The union of observed voxels over a trot is the
same whether or not you bin by phase -- same rays either way (see prompt s2.3) --
so coverage alone cannot separate "time accumulation" from "gait conditioning".
Phase conditioning earns its keep through ATTRIBUTION: phase_bins[k] lets us show
that distinct gait phases reveal distinct shelf regions (phase-wise marginal gain),
tying the recovered coverage to pose diversity caused by locomotion rather than to
"we simply collected more frames".

Design notes
------------
* The field is defined over a `VoxelGrid` ROI. All per-voxel state is stored as
  flat arrays of length `grid.n_voxels`, indexed by `grid.flat_index`. This ordering
  matches `grid.all_centers()` and therefore the masks returned by
  `Scene.label_volume`, so masks and fields align elementwise.
* `integrate` is vectorised across the whole scan: no Python per-ray loop. For each
  ray we clip the ray to the ROI AABB, clamp the far end to the measured hit range
  (you cannot see past a solid), sample points along that segment at ~voxel/2
  spacing, and scatter-accumulate the resulting voxel indices.
* The core is ROS- and sim-agnostic: it consumes (origins, dirs, ranges, phi)
  exactly as they will arrive from the deskew node on the real Go2.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .geometry import VoxelGrid, ray_aabb

_EPS = 1e-9


class VisibilityField:
    """Accumulates per-voxel observability over a set of LiDAR scans."""

    def __init__(self, grid: VoxelGrid, n_phase_bins: int = 8,
                 sample_frac: float = 0.5, hit_eps: float = 1e-3):
        """
        grid          : the shelf-ROI VoxelGrid (shared across conditions).
        n_phase_bins  : number of gait-phase bins tracked for attribution.
        sample_frac   : free-space sample spacing as a fraction of voxel_size.
        hit_eps       : a ray whose range is within max_range - hit_eps is treated
                        as a real surface return (vs a clamped no-hit ray).
        """
        self.grid = grid
        self.n = grid.n_voxels
        self.n_phase_bins = int(n_phase_bins)
        self.step = max(sample_frac * grid.voxel_size, _EPS)
        self.hit_eps = float(hit_eps)

        self.observed = np.zeros(self.n, dtype=np.int64)
        self.free = np.zeros(self.n, dtype=np.int64)
        self.hit = np.zeros(self.n, dtype=np.int64)
        # phase_bins[k] : bool grid, True where a pose in phase bin k observed the voxel
        self.phase_bins: Dict[int, np.ndarray] = {
            k: np.zeros(self.n, dtype=bool) for k in range(self.n_phase_bins)
        }
        self.n_scans_integrated = 0

    # ------------------------------------------------------------------ #
    # core accumulation
    # ------------------------------------------------------------------ #
    def integrate(self, origins: np.ndarray, dirs: np.ndarray, ranges: np.ndarray,
                  phi: Optional[float] = None, max_range: Optional[float] = None):
        """Fold one LiDAR scan into the field.

        origins : (R,3) ray start points (world == local shelf frame here).
        dirs    : (R,3) ray directions (assumed unit; normalised defensively).
        ranges  : (R,)  distance along each ray to the nearest surface, already
                  clamped to the sensor max_range by the LiDAR model.
        phi     : scalar gait phase in [0, 2pi) for this scan (sim ground truth, or
                  the estimator's output on hardware). If None, no phase bin is set.
        max_range : sensor max range; used to decide which rays are true hits. If
                  None it is inferred as max(ranges).
        """
        origins = np.asarray(origins, dtype=np.float64)
        dirs = np.asarray(dirs, dtype=np.float64)
        ranges = np.asarray(ranges, dtype=np.float64).ravel()
        n_rays = origins.shape[0]
        if n_rays == 0:
            self.n_scans_integrated += 1
            return

        # normalise directions defensively (the LiDAR model already returns unit)
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.where(norms < _EPS, 1.0, norms)

        if max_range is None:
            max_range = float(ranges.max())
        is_hit = ranges < (max_range - self.hit_eps)   # (R,) true surface returns

        # --- clip every ray to the ROI AABB -----------------------------
        bmin = self.grid.min_corner[None, :]
        bmax = self.grid.max_corner[None, :]
        t_enter, t_exit, hits_roi = ray_aabb(origins, dirs, bmin, bmax)
        t_enter = t_enter[:, 0]          # (R,)
        t_exit = t_exit[:, 0]
        hits_roi = hits_roi[:, 0]

        # the visible free segment ends at the surface (can't see past a solid)
        seg_end = np.minimum(t_exit, ranges)
        seg_start = t_enter
        valid = hits_roi & (seg_end > seg_start + _EPS)

        # ---- free-space samples along [seg_start, seg_end] --------------
        self._accumulate_free(origins, dirs, seg_start, seg_end, valid, phi)

        # ---- terminal hit voxel (only for true surface returns) ---------
        self._accumulate_hits(origins, dirs, ranges, is_hit, phi)

        self.n_scans_integrated += 1

    def _accumulate_free(self, origins, dirs, seg_start, seg_end, valid, phi):
        if not np.any(valid):
            return
        vi = np.nonzero(valid)[0]
        s0 = seg_start[vi]
        s1 = seg_end[vi]
        lengths = s1 - s0
        # number of samples per ray at ~voxel/2 spacing (at least 1)
        n_samp = np.maximum(1, np.ceil(lengths / self.step).astype(np.int64))
        S = int(n_samp.max())

        # (M,S) matrix of distances; sample at bin centres, mask the overhang
        j = np.arange(S)[None, :]
        t_mat = s0[:, None] + (j + 0.5) * self.step          # (M,S)
        active = j < n_samp[:, None]                          # (M,S) bool
        # don't sample past the segment end
        active &= (t_mat <= s1[:, None] + _EPS)

        o = origins[vi][:, None, :]                           # (M,1,3)
        d = dirs[vi][:, None, :]
        pts = o + t_mat[:, :, None] * d                       # (M,S,3)

        flat_pts = pts.reshape(-1, 3)
        flat_active = active.reshape(-1)
        flat_pts = flat_pts[flat_active]
        if flat_pts.shape[0] == 0:
            return

        flat_idx = self._points_to_flat(flat_pts)
        if flat_idx.size == 0:
            return
        counts = np.bincount(flat_idx, minlength=self.n)
        self.free += counts
        self.observed += counts
        self._mark_phase(flat_idx, phi)

    def _accumulate_hits(self, origins, dirs, ranges, is_hit, phi):
        if not np.any(is_hit):
            return
        hi = np.nonzero(is_hit)[0]
        hit_pts = origins[hi] + ranges[hi][:, None] * dirs[hi]
        flat_idx = self._points_to_flat(hit_pts)
        if flat_idx.size == 0:
            return
        counts = np.bincount(flat_idx, minlength=self.n)
        self.hit += counts
        self.observed += counts
        self._mark_phase(flat_idx, phi)

    def _points_to_flat(self, pts: np.ndarray) -> np.ndarray:
        """World points -> in-bounds flat voxel indices."""
        idx = self.grid.world_to_index(pts)
        inb = self.grid.in_bounds(idx)
        if not np.any(inb):
            return np.empty(0, dtype=np.int64)
        return self.grid.flat_index(idx[inb])

    def _mark_phase(self, flat_idx: np.ndarray, phi):
        if phi is None or flat_idx.size == 0:
            return
        k = self._phase_bin(phi)
        self.phase_bins[k][flat_idx] = True

    def _phase_bin(self, phi: float) -> int:
        width = 2 * np.pi / self.n_phase_bins
        k = int(np.floor((float(phi) % (2 * np.pi)) / width))
        return min(max(k, 0), self.n_phase_bins - 1)

    # ------------------------------------------------------------------ #
    # accessors / derived fields
    # ------------------------------------------------------------------ #
    def observed_mask(self) -> np.ndarray:
        """Bool grid: voxels ever observed (free traversal or surface hit)."""
        return self.observed > 0

    def hit_mask(self) -> np.ndarray:
        return self.hit > 0

    def coverage(self, region_mask: np.ndarray) -> float:
        """Fraction of voxels in `region_mask` that have been observed."""
        region_mask = np.asarray(region_mask, bool)
        denom = int(region_mask.sum())
        if denom == 0:
            return float("nan")
        return float((self.observed_mask() & region_mask).sum()) / denom

    def hidden_mask(self, cavity_mask: np.ndarray) -> np.ndarray:
        """Cavity voxels still unobserved (occluded, not absent)."""
        return np.asarray(cavity_mask, bool) & ~self.observed_mask()

    def p_observed(self) -> np.ndarray:
        """A simple observability probability proxy in [0,1]: 1 - exp(-observed).

        Monotone in the number of confirming rays; saturates so a heavily-hit
        voxel reads ~1. (A calibrated sensor model would replace this on hardware.)
        """
        return 1.0 - np.exp(-self.observed.astype(np.float64))

    def phase_observed(self, k: int) -> np.ndarray:
        return self.phase_bins[k]

    def phase_union(self, region_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Voxels observed by ANY phase bin (optionally restricted to a region)."""
        u = np.zeros(self.n, dtype=bool)
        for k in range(self.n_phase_bins):
            u |= self.phase_bins[k]
        if region_mask is not None:
            u &= np.asarray(region_mask, bool)
        return u

    def active_phase_bins(self) -> list:
        """Bins that actually observed at least one voxel."""
        return [k for k in range(self.n_phase_bins) if self.phase_bins[k].any()]
