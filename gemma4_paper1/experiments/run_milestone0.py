"""Milestone 0 -- the decisive first experiment of Paper 1.

Question: does gait-induced body motion make more of an occluded shelf observable
than a static or stabilized (smoothed) viewpoint?

Fully offline: a synthetic ray-traced scene stands in for Isaac's RTX LiDAR. Runs
the four conditions, computes the six metrics, validates the gait-phase estimator
against sim ground truth, prints a table, dumps JSON, and saves figures.

    A  static     one frozen sensor pose (single-viewpoint baseline)
    B  trot       Go2 trotting past the shelf; N scans fused (time accumulation)
    C  smoothed   SAME N scans, SAME lateral pass, oscillation removed (the control)
    D  phase      decomposition of B by gait-phase bin (attribution)

Run:  python experiments/run_milestone0.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

# allow `python experiments/run_milestone0.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gait_visibility.geometry import VoxelGrid
from gait_visibility.scene import build_default_scene
from gait_visibility.trajectory import GaitParams, trot, smoothed, static
from gait_visibility.sensor import LidarSpec, scan
from gait_visibility.visibility import VisibilityField
from gait_visibility import metrics
from gait_visibility.gait_phase import estimate_phase, circular_rmse

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(os.path.dirname(OUT_DIR), "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
N_PHASE_BINS = 8
VOXEL_SIZE = 0.03


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def build_field(poses, scene, spec, grid, n_phase_bins=N_PHASE_BINS):
    vf = VisibilityField(grid, n_phase_bins=n_phase_bins)
    for pose in poses:
        origins, dirs, ranges = scan(pose, scene, spec)
        vf.integrate(origins, dirs, ranges, phi=pose.phi, max_range=spec.max_range)
    return vf


def jsonable(obj):
    """Recursively coerce numpy scalars/arrays to plain Python for json.dump."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def validate_phase_estimator(p: GaitParams):
    """Validate the Hilbert phase estimator against sim ground truth.

    On hardware phi is not given; it must be recovered from the base signal. We
    generate a dense, realistically-sampled torso-pitch signal (the same model the
    trot uses), estimate phase, and report circular RMSE vs the known true phase.
    """
    fs = 200.0  # IMU-like rate
    dur = 8.0
    t = np.arange(0, dur, 1.0 / fs)
    true_phi = np.mod(2 * np.pi * p.gait_freq * t, 2 * np.pi)
    rng = np.random.default_rng(0)
    pitch_signal = p.pitch_amp * np.sin(true_phi) + 0.05 * p.pitch_amp * rng.standard_normal(t.size)
    est = estimate_phase(pitch_signal, fs)
    rmse_rad = circular_rmse(est, true_phi)
    return {
        "fs_hz": fs,
        "duration_s": dur,
        "gait_freq_hz": p.gait_freq,
        "phase_rmse_rad": rmse_rad,
        "phase_rmse_deg": float(np.rad2deg(rmse_rad)),
    }


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def slice_grid(mask_flat, grid, z_world):
    """Return an (nx, ny) observed slice at world height z (for imshow)."""
    dims = tuple(int(d) for d in grid.dims)
    vol = np.asarray(mask_flat, bool).reshape(dims)
    kz = int(np.floor((z_world - grid.min_corner[2]) / grid.voxel_size))
    kz = min(max(kz, 0), dims[2] - 1)
    return vol[:, :, kz], kz


def make_figure(results, fields, grid, scene, p):
    cavity, deep, hidden = scene.label_volume(grid)
    fig = plt.figure(figsize=(14, 10))

    # (a) grouped bar: coverage / deep / hidden across A,B,C
    ax = fig.add_subplot(2, 2, 1)
    conds = ["static", "trot", "smoothed"]
    groups = ["coverage", "deep_coverage", "hidden_recall"]
    glabels = ["Cavity\ncoverage", "Deep-region\ncoverage", "Hidden-object\nrecall"]
    x = np.arange(len(groups))
    w = 0.26
    colors = {"static": "#9e9e9e", "trot": "#2e7d32", "smoothed": "#1565c0"}
    for i, c in enumerate(conds):
        vals = [results["metrics"][g][c] for g in groups]
        ax.bar(x + (i - 1) * w, vals, w, label=c.capitalize(), color=colors[c])
    ax.set_xticks(x); ax.set_xticklabels(glabels)
    ax.set_ylabel("fraction of voxels observed")
    ax.set_ylim(0, 1.0)
    ax.set_title("(a) Observability by condition  (A static / B trot / C smoothed)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    # annotate the decisive delta
    d = results["metrics"]["smoothed_control_delta_cavity"]
    ax.text(0.02, 0.95, f"trot - smoothed (cavity) = {d:+.3f}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round", fc="#fff8e1", ec="#f9a825"))

    # (b) phase-wise marginal gain (leave-one-out, cavity)
    ax = fig.add_subplot(2, 2, 2)
    pg = results["metrics"]["phase_wise_marginal_gain_cavity"]
    loo = pg["leave_one_out"]
    bins = sorted(int(k) for k in loo.keys())
    uniq = [loo[str(k) if str(k) in loo else k]["unique_fraction"] for k in bins]
    ax.bar([str(b) for b in bins], uniq, color="#6a1b9a")
    ax.set_xlabel(f"gait-phase bin (of {N_PHASE_BINS})")
    ax.set_ylabel("cavity fraction uniquely revealed")
    ax.set_title("(b) Phase-wise marginal gain (leave-one-out)\n"
                 "non-zero bars => distinct phases reveal distinct regions")
    ax.grid(axis="y", alpha=0.3)

    # (c)/(d) observed cavity slice at sensor height: static vs trot
    zc = p.z_nom
    for j, cond in enumerate(["static", "trot"]):
        ax = fig.add_subplot(2, 2, 3 + j)
        observed = fields[cond].observed_mask() & cavity
        sl, kz = slice_grid(observed, grid, zc)
        cav_sl, _ = slice_grid(cavity, grid, zc)
        # background: cavity extent (light), foreground: observed (dark)
        ax.imshow(cav_sl.T, origin="lower", cmap="Greys", alpha=0.25, aspect="auto",
                  extent=[grid.min_corner[0], grid.max_corner[0],
                          grid.min_corner[1], grid.max_corner[1]])
        ax.imshow(np.ma.masked_where(~sl.T, sl.T), origin="lower", cmap="autumn_r",
                  aspect="auto", vmin=0, vmax=1,
                  extent=[grid.min_corner[0], grid.max_corner[0],
                          grid.min_corner[1], grid.max_corner[1]])
        ax.axvline(scene.deep_thresh, color="k", ls="--", lw=1, alpha=0.6)
        ax.set_xlabel("x  (depth into shelf, m)")
        ax.set_ylabel("y  (lateral, m)")
        cov = results["metrics"]["coverage"][cond]
        ax.set_title(f"({'c' if j == 0 else 'd'}) Observed cavity slice z={zc:.2f}m"
                     f"  -- {cond}  (cavity cov={cov:.2f})")

    fig.suptitle("Milestone 0 -- gait-conditioned visibility of an occluded shelf",
                 fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, "milestone0.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# pretty table
# --------------------------------------------------------------------------- #
def print_table(m):
    def row(name, a, b, c):
        return f"  {name:<26}{a:>10.4f}{b:>10.4f}{c:>10.4f}"
    print("\n" + "=" * 60)
    print("MILESTONE 0 RESULTS")
    print("=" * 60)
    print(f"  {'metric':<26}{'A static':>10}{'B trot':>10}{'C smooth':>10}")
    print("  " + "-" * 56)
    print(row("Cavity coverage", m["coverage"]["static"],
              m["coverage"]["trot"], m["coverage"]["smoothed"]))
    print(row("Deep-region coverage", m["deep_coverage"]["static"],
              m["deep_coverage"]["trot"], m["deep_coverage"]["smoothed"]))
    print(row("Hidden-object recall", m["hidden_recall"]["static"],
              m["hidden_recall"]["trot"], m["hidden_recall"]["smoothed"]))
    print("  " + "-" * 56)
    print(f"  Occlusion recovery gain (trot - static):")
    print(f"      cavity {m['occlusion_recovery_gain_cavity']:+.4f}   "
          f"deep {m['occlusion_recovery_gain_deep']:+.4f}   "
          f"hidden {m['occlusion_recovery_gain_hidden']:+.4f}")
    print(f"  Smoothed-control delta (trot - smoothed)  [the reviewer-trap number]:")
    print(f"      cavity {m['smoothed_control_delta_cavity']:+.4f}   "
          f"deep {m['smoothed_control_delta_deep']:+.4f}   "
          f"hidden {m['smoothed_control_delta_hidden']:+.4f}")
    pg = m["phase_wise_marginal_gain_cavity"]
    print(f"  Phase-wise marginal gain (cavity): {pg['n_active_bins']} active bins, "
          f"union cov {pg['union_fraction']:.4f}")
    total_unique = sum(v["unique_fraction"] for v in pg["leave_one_out"].values())
    print(f"      sum of leave-one-out unique fractions = {total_unique:.4f}")
    print("=" * 60 + "\n")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    p = GaitParams()
    spec = LidarSpec()
    scene = build_default_scene()
    grid = VoxelGrid(scene.shelf_lo, scene.shelf_hi, VOXEL_SIZE)

    cavity, deep, hidden = scene.label_volume(grid)
    assert cavity.sum() > 0 and deep.sum() > 0 and hidden.sum() > 0, "empty labels"

    fields = {
        "static": build_field(static(p), scene, spec, grid),
        "trot": build_field(trot(p), scene, spec, grid),
        "smoothed": build_field(smoothed(p), scene, spec, grid),
    }
    # D (phase decomposition) reuses B's scans -- identical rays, binned by phase
    fields["phase"] = fields["trot"]

    m = metrics.compute_all(fields, cavity, deep, hidden)
    phase_val = validate_phase_estimator(p)

    results = {
        "config": {
            "voxel_size_m": VOXEL_SIZE,
            "grid_dims": [int(d) for d in grid.dims],
            "n_voxels": grid.n_voxels,
            "n_phase_bins": N_PHASE_BINS,
            "n_scans": p.n_scans,
            "gait_freq_hz": p.gait_freq,
            "lidar": {"h_fov": spec.h_fov_deg, "v_fov": spec.v_fov_deg,
                      "h_res": spec.h_res_deg, "v_res": spec.v_res_deg,
                      "max_range": spec.max_range},
            "label_counts": {"cavity": int(cavity.sum()), "deep": int(deep.sum()),
                             "hidden": int(hidden.sum())},
        },
        "metrics": m,
        "phase_estimator_validation": phase_val,
    }

    print_table(m)
    print(f"  Gait-phase estimator RMSE vs sim ground truth: "
          f"{phase_val['phase_rmse_deg']:.2f} deg  "
          f"({phase_val['phase_rmse_rad']:.4f} rad)\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "milestone0_results.json")
    with open(json_path, "w") as f:
        json.dump(jsonable(results), f, indent=2)
    print(f"  Wrote metrics JSON -> {json_path}")

    fig_path = make_figure(results, fields, grid, scene, p)
    print(f"  Wrote figure       -> {fig_path}")

    # honest one-line verdict
    d = m["smoothed_control_delta_cavity"]
    g = m["occlusion_recovery_gain_cavity"]
    verdict = ("trot beats both static and the smoothed control"
               if (g > 0 and d > 0) else
               "trot beats static but NOT the smoothed control"
               if (g > 0 and d <= 0) else
               "no positive motion effect observed")
    print(f"\n  VERDICT: {verdict} "
          f"(recovery gain {g:+.3f}, smoothed delta {d:+.3f}).\n")
    return results


if __name__ == "__main__":
    main()
