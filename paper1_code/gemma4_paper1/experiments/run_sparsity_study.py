"""Beam-sparsity study -- the hardware go/no-go test.

The angular study showed the quadruped-specific (pitch) advantage appears only when the
sensor's vertical FOV is narrow. But real LiDARs have WIDE FOV with FEW beams: at depth
the beams are spaced apart and deep targets fall between them. The realistic question is
therefore not FOV extent but BEAM SPARSITY: does body pitch dither sparse beams to fill
the inter-beam gaps in a way a level vertical slide cannot?

Physics recap (see gait_visibility/sparse_lidar): at depth d, vertical bob shifts every
beam landing point by a constant ~+/-0.04 m (~+/-1.4 deg equiv. at d=1.6 m), while body
pitch re-aims every beam by +/-5 deg. So pitch sweeps the sparse beams across a far
larger vertical band than bob.

Two parts, both at a WIDE 40 deg FOV (so FOV is NOT the limiter -- sparsity is):
  A. sweep the number of vertical lines (64 -> 4) with a fixed (spinning-LiDAR) pattern.
  B. at a sparse 8-line budget, compare a FIXED pattern vs a NON-REPETITIVE (Livox-style)
     pattern that re-jitters every scan -- a sensor that already fills its own gaps over
     time, an honest competitor to gait.

Decisive metric (as before): slide-proof margin = coverage(trot) - coverage(slide),
where trot and vertical_slide share frames, lateral pass, and vertical bob, differing
only in pitch/roll.

Outputs: results/sparsity_study_results.json, results/figures/sparsity_study.png
Run:     python experiments/run_sparsity_study.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gait_visibility.geometry import VoxelGrid
from gait_visibility.scene import Box, Scene
from gait_visibility.trajectory import GaitParams, trot, smoothed, static
from gait_visibility.slide_control import vertical_slide
from gait_visibility.visibility import VisibilityField
from gait_visibility.sparse_lidar import uniform_lines, nonrepetitive_lines, scan_lines

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
VOXEL_SIZE = 0.03
V_FOV = 40.0          # WIDE fixed FOV: the limiter under test is sparsity, not extent
H_FOV = 90.0
H_RES = 1.0
MAX_RANGE = 3.0
LLINE_SEED = 7

_SHELL = [
    Box((1.40, -0.60, 0.18), (1.46, 0.60, 0.57), "back_wall"),
    Box((0.00, -0.60, 0.16), (1.46, 0.60, 0.20), "floor"),
    Box((0.00, -0.60, 0.55), (1.46, 0.60, 0.59), "ceiling"),
    Box((0.00, -0.66, 0.16), (1.46, -0.60, 0.59), "side_left"),
    Box((0.00,  0.60, 0.16), (1.46,  0.66, 0.59), "side_right"),
]


def vertical_structure_scene(gap_half=0.20):
    """Deep targets stacked at three heights, wide front gap (elevation is the
    binding constraint, matching the angular study)."""
    fbl = Box((0.10, -0.45, 0.20), (0.35, -gap_half, 0.50), "front_box_L")
    fbr = Box((0.10,  gap_half, 0.20), (0.35, 0.45, 0.50), "front_box_R")
    lo = Box((0.95, -0.30, 0.20), (1.20, 0.30, 0.28), "deep_low")
    mid = Box((0.95, -0.30, 0.34), (1.20, 0.30, 0.42), "deep_mid")
    hi = Box((0.95, -0.30, 0.47), (1.20, 0.30, 0.54), "deep_high")
    hidden = [lo, mid, hi]
    return Scene(solids=_SHELL + [fbl, fbr] + hidden, hidden_boxes=hidden)


def make_beam_seq(pattern, n_lines, n_scans, seed=LLINE_SEED):
    """A per-scan list of vertical elevations, SHARED across all trajectory conditions
    so the comparison isolates the trajectory, not the sensor realization."""
    if pattern == "uniform":
        e = uniform_lines(n_lines, V_FOV)
        return [e for _ in range(n_scans)]
    rng = np.random.default_rng(seed)
    return [nonrepetitive_lines(n_lines, V_FOV, rng) for _ in range(n_scans)]


def build_field_lines(poses, scene, beam_seq, grid):
    vf = VisibilityField(grid, n_phase_bins=8)
    for i, pose in enumerate(poses):
        e = beam_seq[i % len(beam_seq)]
        o, d, r = scan_lines(pose, scene, e, H_FOV, H_RES, MAX_RANGE)
        vf.integrate(o, d, r, phi=pose.phi, max_range=MAX_RANGE)
    return vf


def evaluate(scene, beam_seq, p):
    grid = VoxelGrid(scene.shelf_lo, scene.shelf_hi, VOXEL_SIZE)
    cavity, deep, hidden = scene.label_volume(grid)
    fields = {
        "static": build_field_lines(static(p), scene, beam_seq, grid),
        "slide": build_field_lines(vertical_slide(p), scene, beam_seq, grid),
        "smoothed": build_field_lines(smoothed(p), scene, beam_seq, grid),
        "trot": build_field_lines(trot(p), scene, beam_seq, grid),
    }
    masks = {"cavity": cavity, "deep": deep, "hidden": hidden}
    cov = {c: {m: fields[c].coverage(masks[m]) for m in masks} for c in fields}
    return {
        "label_counts": {m: int(masks[m].sum()) for m in masks},
        "coverage": cov,
        "slide_margin": {m: cov["trot"][m] - cov["slide"][m] for m in masks},
        "smoothed_delta": {m: cov["trot"][m] - cov["smoothed"][m] for m in masks},
    }


# --------------------------------------------------------------------------- #
def part_a_lines(p):
    n_scans = p.n_scans
    scene = vertical_structure_scene()
    out = []
    for n in [64, 32, 16, 8, 4]:
        beam_seq = make_beam_seq("uniform", n, n_scans)
        e = evaluate(scene, beam_seq, p)
        out.append({"n_lines": n, "pattern": "uniform", **e})
        print(f"  [A lines] n={n:>2}  slide_margin(deep)={e['slide_margin']['deep']:+.3f}"
              f"  hidden={e['slide_margin']['hidden']:+.3f}"
              f"  cov deep slide/trot={e['coverage']['slide']['deep']:.2f}/"
              f"{e['coverage']['trot']['deep']:.2f}")
    return out


def part_b_pattern(p, n_lines=8):
    scene = vertical_structure_scene()
    out = []
    for pattern in ["uniform", "nonrepetitive"]:
        beam_seq = make_beam_seq(pattern, n_lines, p.n_scans)
        e = evaluate(scene, beam_seq, p)
        out.append({"n_lines": n_lines, "pattern": pattern, **e})
        print(f"  [B patt] {pattern:<13} (n={n_lines})  slide_margin(deep)="
              f"{e['slide_margin']['deep']:+.3f}  hidden={e['slide_margin']['hidden']:+.3f}"
              f"  cov deep slide/trot={e['coverage']['slide']['deep']:.2f}/"
              f"{e['coverage']['trot']['deep']:.2f}")
    return out


# --------------------------------------------------------------------------- #
def make_figure(res):
    fig = plt.figure(figsize=(15, 9))

    # (a) slide-proof margin vs number of lines (dense -> sparse)
    ax = fig.add_subplot(2, 2, 1)
    n = [d["n_lines"] for d in res["lines"]]
    ax.plot(n, [d["slide_margin"]["deep"] for d in res["lines"]], "o-", label="deep")
    ax.plot(n, [d["slide_margin"]["hidden"] for d in res["lines"]], "^-", label="hidden")
    ax.plot(n, [d["slide_margin"]["cavity"] for d in res["lines"]], "s-", label="cavity")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log", base=2); ax.invert_xaxis()
    ax.set_xticks(n); ax.set_xticklabels([str(x) for x in n])
    ax.set_xlabel("vertical LiDAR lines (wide 40 deg FOV)  -- sparser ->")
    ax.set_ylabel("slide-proof margin (trot - vertical_slide)")
    ax.set_title("(a) Does pitch fill gaps as beams get sparser?")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (b) deep coverage static/slide/trot vs lines
    ax = fig.add_subplot(2, 2, 2)
    for c, mk in [("static", "o--"), ("slide", "s--"), ("trot", "^-")]:
        ax.plot(n, [d["coverage"][c]["deep"] for d in res["lines"]], mk, label=c)
    ax.set_xscale("log", base=2); ax.invert_xaxis()
    ax.set_xticks(n); ax.set_xticklabels([str(x) for x in n])
    ax.set_xlabel("vertical LiDAR lines  -- sparser ->")
    ax.set_ylabel("deep-region coverage")
    ax.set_title("(b) Deep coverage: slide vs trot across sparsity")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (c) fixed vs non-repetitive at sparse budget
    ax = fig.add_subplot(2, 2, 3)
    pats = [d["pattern"] for d in res["pattern"]]
    xb = np.arange(len(pats))
    ax.bar(xb - 0.2, [d["slide_margin"]["deep"] for d in res["pattern"]], 0.4, label="deep margin")
    ax.bar(xb + 0.2, [d["slide_margin"]["hidden"] for d in res["pattern"]], 0.4, label="hidden margin")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xb); ax.set_xticklabels(pats)
    ax.set_ylabel("slide-proof margin")
    ax.set_title(f"(c) Fixed vs non-repetitive pattern ({res['pattern'][0]['n_lines']} lines)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # (d) verdict
    ax = fig.add_subplot(2, 2, 4); ax.axis("off")
    ax.text(0.0, 0.98, _verdict_text(res), transform=ax.transAxes, va="top",
            fontsize=9, family="monospace")
    ax.set_title("(d) Verdict", loc="left", fontsize=11)

    fig.suptitle("Paper 1 -- beam-sparsity study: does gait pitch fill inter-beam gaps?",
                 fontsize=14, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, "sparsity_study.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    return path


def _verdict_text(res):
    lines_res = res["lines"]
    dense = max(lines_res, key=lambda d: d["n_lines"])
    sparse = min(lines_res, key=lambda d: d["n_lines"])
    md = dense["slide_margin"]["deep"]; ms = sparse["slide_margin"]["deep"]
    pat = {d["pattern"]: d for d in res["pattern"]}
    uni = pat["uniform"]["slide_margin"]["deep"]
    nonr = pat["nonrepetitive"]["slide_margin"]["deep"]
    return "\n".join([
        "Slide-proof margin (deep), wide 40 deg FOV:",
        f"  dense  ({dense['n_lines']} lines): {md:+.3f}",
        f"  sparse ({sparse['n_lines']} lines): {ms:+.3f}",
        f"  -> pitch fills gaps as beams sparsen: "
        f"{'YES' if ms > md + 0.02 else 'no'}",
        "",
        f"Sparse ({pat['uniform']['n_lines']} lines), pattern effect (deep margin):",
        f"  fixed (spinning)   : {uni:+.3f}",
        f"  non-repetitive     : {nonr:+.3f}",
        f"  -> non-repetitive self-fills, shrinking",
        f"     gait's margin: {'YES' if nonr < uni - 0.01 else 'no'}",
        "",
        "Hardware implication:",
        "  the gait advantage is real for a SPARSE,",
        "  FIXED-line LiDAR; it shrinks if the sensor",
        "  already jitters its beams (non-repetitive).",
        "  -> decide on the Go2's actual line count +",
        "     scan pattern.",
    ])


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def main():
    p = GaitParams()
    print("Beam-sparsity study (wide 40 deg FOV; trot & slide share frames/path/bob)\n")
    res = {
        "lines": part_a_lines(p),
        "pattern": part_b_pattern(p, n_lines=8),
        "config": {"voxel_size": VOXEL_SIZE, "v_fov_deg": V_FOV, "h_fov_deg": H_FOV,
                   "h_res_deg": H_RES, "max_range": MAX_RANGE},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jpath = os.path.join(RESULTS_DIR, "sparsity_study_results.json")
    with open(jpath, "w") as f:
        json.dump(jsonable(res), f, indent=2)
    fpath = make_figure(res)
    print(f"\n  Wrote JSON   -> {jpath}")
    print(f"  Wrote figure -> {fpath}")
    print("\n" + _verdict_text(res) + "\n")


if __name__ == "__main__":
    main()
