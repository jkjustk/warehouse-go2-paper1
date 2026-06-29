"""Angular study -- a FAIR test of the quadruped-specific (angular) advantage,
plus the artifact fixes flagged after the first robustness sweep.

Context: the first sweep found that the trot's advantage over a fully-stabilized
control was carried by VERTICAL body motion (which a cheap linear slide reproduces),
with the angular pitch/roll adding ~0 on top. But it also had two methodology issues:

  (1) ARTIFACT: the difficulty ladder moved the hidden TARGET boxes as it raised
      occlusion, so coverage fractions were not comparable across levels. Fix: hold the
      targets FIXED, vary only the occluders (lip height, front-box gap), and also
      report ABSOLUTE observed deep-voxel counts.

  (2) UNFAIR ANGULAR TEST: with a wide 40 deg vertical FOV, a single pose already sees
      every elevation at depth, so body pitch is redundant -- height alone clears the
      lip. Pitch's PHYSICALLY UNIQUE contribution is elevation coverage at depth when
      the sensor's vertical FOV is narrow (you cannot "see around" a near occluder by
      pitching -- that needs height/parallax). Fair test: sweep the vertical FOV with an
      explicit vertical-slide control and a vertically-stacked deep target.

The decisive metric throughout is the SLIDE-PROOF MARGIN:
    slide_margin = coverage(trot) - coverage(vertical_slide)
trot and vertical_slide share frame count, lateral pass, AND vertical bob; they differ
only in torso pitch/roll. So the margin is exactly what the quadruped buys over a slide.

Honest by construction: if the margin stays ~0 even under a fair (narrow-FOV) test, that
is a real negative and is reported as such.

Outputs: results/angular_study_results.json, results/figures/angular_study.png
Run:     python experiments/run_angular_study.py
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
from gait_visibility.sensor import LidarSpec, scan
from gait_visibility.visibility import VisibilityField

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
VOXEL_SIZE = 0.03


# --------------------------------------------------------------------------- #
# scenes
# --------------------------------------------------------------------------- #
_SHELL = [
    Box((1.40, -0.60, 0.18), (1.46, 0.60, 0.57), "back_wall"),
    Box((0.00, -0.60, 0.16), (1.46, 0.60, 0.20), "floor"),
    Box((0.00, -0.60, 0.55), (1.46, 0.60, 0.59), "ceiling"),
    Box((0.00, -0.66, 0.16), (1.46, -0.60, 0.59), "side_left"),
    Box((0.00,  0.60, 0.16), (1.46,  0.66, 0.59), "side_right"),
]


def occluded_scene(lip_top=0.30, gap_half=0.065):
    """Default-style scene with FIXED hidden targets; only occluders vary."""
    lip = Box((0.00, -0.60, 0.20), (0.05, 0.60, lip_top), "front_lip")
    fbl = Box((0.10, -0.45, 0.20), (0.35, -gap_half, 0.50), "front_box_L")
    fbr = Box((0.10,  gap_half, 0.20), (0.35, 0.45, 0.50), "front_box_R")
    hl = Box((0.95, -0.40, 0.20), (1.20, -0.05, 0.48), "hidden_box_L")
    hr = Box((0.95,  0.10, 0.20), (1.20,  0.42, 0.46), "hidden_box_R")
    hidden = [hl, hr]
    return Scene(solids=_SHELL + [lip, fbl, fbr] + hidden, hidden_boxes=hidden)


def vertical_structure_scene(gap_half=0.20):
    """Deep targets STACKED at three heights, wide front gap.

    Lateral access through the gap is easy, so the binding constraint on recovering the
    low/mid/high target faces is the sensor's ELEVATION coverage at depth -- precisely
    what body pitch can extend and a level vertical slide cannot. This is the scene in
    which the angular hypothesis is actually testable.
    """
    fbl = Box((0.10, -0.45, 0.20), (0.35, -gap_half, 0.50), "front_box_L")
    fbr = Box((0.10,  gap_half, 0.20), (0.35, 0.45, 0.50), "front_box_R")
    lo = Box((0.95, -0.30, 0.20), (1.20, 0.30, 0.28), "deep_low")
    mid = Box((0.95, -0.30, 0.34), (1.20, 0.30, 0.42), "deep_mid")
    hi = Box((0.95, -0.30, 0.47), (1.20, 0.30, 0.54), "deep_high")
    hidden = [lo, mid, hi]
    return Scene(solids=_SHELL + [fbl, fbr] + hidden, hidden_boxes=hidden)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def build_field(poses, scene, spec, grid):
    vf = VisibilityField(grid, n_phase_bins=8)
    for pose in poses:
        o, d, r = scan(pose, scene, spec)
        vf.integrate(o, d, r, phi=pose.phi, max_range=spec.max_range)
    return vf


def evaluate(scene, spec, p):
    """Return coverages + counts for static / vertical_slide / smoothed / trot."""
    grid = VoxelGrid(scene.shelf_lo, scene.shelf_hi, VOXEL_SIZE)
    cavity, deep, hidden = scene.label_volume(grid)
    fields = {
        "static": build_field(static(p), scene, spec, grid),
        "slide": build_field(vertical_slide(p), scene, spec, grid),
        "smoothed": build_field(smoothed(p), scene, spec, grid),
        "trot": build_field(trot(p), scene, spec, grid),
    }
    masks = {"cavity": cavity, "deep": deep, "hidden": hidden}
    cov = {c: {m: fields[c].coverage(masks[m]) for m in masks} for c in fields}
    # absolute observed-deep voxel counts (count-comparable across configs)
    obs_deep = {c: int((fields[c].observed_mask() & deep).sum()) for c in fields}
    return {
        "label_counts": {m: int(masks[m].sum()) for m in masks},
        "coverage": cov,
        "observed_deep_count": obs_deep,
        "slide_margin": {m: cov["trot"][m] - cov["slide"][m] for m in masks},
        "smoothed_delta": {m: cov["trot"][m] - cov["smoothed"][m] for m in masks},
        "recovery_gain": {m: cov["trot"][m] - cov["static"][m] for m in masks},
    }


# --------------------------------------------------------------------------- #
# Part A: difficulty with FIXED targets (artifact fix)
# --------------------------------------------------------------------------- #
DIFF_FIXED = {  # vary occluders only; targets identical at every level
    "easy":      dict(lip_top=0.26, gap_half=0.18),
    "default":   dict(lip_top=0.30, gap_half=0.13),
    "hard":      dict(lip_top=0.36, gap_half=0.06),
    "very_hard": dict(lip_top=0.42, gap_half=0.00),
}


def part_a_difficulty(spec, p):
    out = []
    for name, kw in DIFF_FIXED.items():
        scene = occluded_scene(**kw)
        e = evaluate(scene, spec, p)
        out.append({"difficulty": name, **kw, **e})
        print(f"  [A diff] {name:<10} smoothed_delta(deep)={e['smoothed_delta']['deep']:+.3f}"
              f"  slide_margin(deep)={e['slide_margin']['deep']:+.3f}"
              f"  obs_deep trot/slide={e['observed_deep_count']['trot']}/{e['observed_deep_count']['slide']}"
              f"  (deep voxels={e['label_counts']['deep']})")
    return out


# --------------------------------------------------------------------------- #
# Part B: vertical-FOV sweep (the fair angular test)
# --------------------------------------------------------------------------- #
def part_b_fov_sweep(p):
    fovs = [40.0, 24.0, 12.0, 6.0, 3.0]
    scene = vertical_structure_scene(gap_half=0.20)
    out = []
    for v in fovs:
        spec = LidarSpec(v_fov_deg=v, v_res_deg=min(1.0, v / 4.0),
                         h_fov_deg=90.0, h_res_deg=1.0, max_range=3.0)
        e = evaluate(scene, spec, p)
        out.append({"v_fov_deg": v, **e})
        print(f"  [B fov] v_fov={v:>4.1f}  slide_margin(deep)={e['slide_margin']['deep']:+.3f}"
              f"  cov deep static/slide/trot="
              f"{e['coverage']['static']['deep']:.2f}/{e['coverage']['slide']['deep']:.2f}/"
              f"{e['coverage']['trot']['deep']:.2f}")
    return out


# --------------------------------------------------------------------------- #
# Part C: narrow-FOV full comparison on the stacked-target scene
# --------------------------------------------------------------------------- #
def part_c_narrow(p, v_fov=6.0):
    scene = vertical_structure_scene(gap_half=0.20)
    spec = LidarSpec(v_fov_deg=v_fov, v_res_deg=min(1.0, v_fov / 4.0),
                     h_fov_deg=90.0, h_res_deg=1.0, max_range=3.0)
    e = evaluate(scene, spec, p)
    print(f"  [C narrow v_fov={v_fov}] slide_margin deep={e['slide_margin']['deep']:+.3f} "
          f"hidden={e['slide_margin']['hidden']:+.3f}")
    return {"v_fov_deg": v_fov, **e}


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def make_figure(res):
    fig = plt.figure(figsize=(15, 9))

    # (a) FOV sweep: slide-proof margin vs FOV (wide -> narrow)
    ax = fig.add_subplot(2, 2, 1)
    fovs = [d["v_fov_deg"] for d in res["fov_sweep"]]
    ax.plot(fovs, [d["slide_margin"]["deep"] for d in res["fov_sweep"]], "o-", label="deep")
    ax.plot(fovs, [d["slide_margin"]["cavity"] for d in res["fov_sweep"]], "s-", label="cavity")
    ax.plot(fovs, [d["slide_margin"]["hidden"] for d in res["fov_sweep"]], "^-", label="hidden")
    ax.axhline(0, color="k", lw=0.8)
    ax.invert_xaxis()  # narrow FOV to the right
    ax.set_xlabel("sensor vertical FOV (deg)  -- narrower ->")
    ax.set_ylabel("slide-proof margin  (trot - vertical_slide)")
    ax.set_title("(a) Does the angular advantage appear as FOV narrows?")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (b) FOV sweep: deep coverage static vs slide vs trot
    ax = fig.add_subplot(2, 2, 2)
    for c, mk in [("static", "o--"), ("slide", "s--"), ("trot", "^-")]:
        ax.plot(fovs, [d["coverage"][c]["deep"] for d in res["fov_sweep"]], mk, label=c)
    ax.invert_xaxis()
    ax.set_xlabel("sensor vertical FOV (deg)  -- narrower ->")
    ax.set_ylabel("deep-region coverage")
    ax.set_title("(b) Deep coverage: slide vs trot across FOV")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (c) Part A difficulty (fixed targets): deltas + abs deep counts
    ax = fig.add_subplot(2, 2, 3)
    diff = [d["difficulty"] for d in res["difficulty_fixed"]]
    xd = np.arange(len(diff))
    ax.plot(xd, [d["smoothed_delta"]["deep"] for d in res["difficulty_fixed"]], "o-",
            label="trot - smoothed (deep)")
    ax.plot(xd, [d["slide_margin"]["deep"] for d in res["difficulty_fixed"]], "s-",
            label="trot - slide (deep)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xd); ax.set_xticklabels(diff, rotation=15)
    ax.set_ylabel("coverage delta")
    ax.set_title("(c) Difficulty with FIXED targets (artifact-corrected)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.bar(xd, [d["observed_deep_count"]["trot"] for d in res["difficulty_fixed"]],
            width=0.3, alpha=0.2, color="green")
    ax2.set_ylabel("abs. observed deep voxels (trot)", color="green", fontsize=8)

    # (d) text verdict
    ax = fig.add_subplot(2, 2, 4); ax.axis("off")
    ax.text(0.0, 0.98, _verdict_text(res), transform=ax.transAxes, va="top",
            fontsize=9, family="monospace")
    ax.set_title("(d) Verdict", loc="left", fontsize=11)

    fig.suptitle("Paper 1 -- fair test of the angular (quadruped-specific) advantage",
                 fontsize=14, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, "angular_study.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    return path


def _verdict_text(res):
    fs = res["fov_sweep"]
    wide = max(fs, key=lambda d: d["v_fov_deg"])
    narrow = min(fs, key=lambda d: d["v_fov_deg"])
    mw = wide["slide_margin"]["deep"]; mn = narrow["slide_margin"]["deep"]
    c = res["narrow"]
    return "\n".join([
        "Slide-proof margin (trot - vertical_slide), deep:",
        f"  wide FOV ({wide['v_fov_deg']:.0f} deg) : {mw:+.3f}",
        f"  narrow FOV ({narrow['v_fov_deg']:.0f} deg): {mn:+.3f}",
        f"  -> angular advantage emerges as FOV narrows: "
        f"{'YES' if mn > mw + 0.02 else 'no'}",
        "",
        f"Narrow-FOV ({c['v_fov_deg']:.0f} deg) stacked-target scene:",
        f"  deep   cov  slide={c['coverage']['slide']['deep']:.3f}"
        f"  trot={c['coverage']['trot']['deep']:.3f}",
        f"  hidden cov  slide={c['coverage']['slide']['hidden']:.3f}"
        f"  trot={c['coverage']['trot']['hidden']:.3f}",
        f"  slide-proof margin deep={c['slide_margin']['deep']:+.3f}"
        f" hidden={c['slide_margin']['hidden']:+.3f}",
        "",
        "Interpretation:",
        "  pitch's unique value = elevation coverage at",
        "  depth; it matters only when the sensor FOV is",
        "  too narrow to span those angles from one pose.",
    ])


# --------------------------------------------------------------------------- #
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
    print("Angular study: artifact-corrected difficulty + fair FOV sweep\n")
    res = {
        "difficulty_fixed": part_a_difficulty(LidarSpec(), p),
        "fov_sweep": part_b_fov_sweep(p),
        "narrow": part_c_narrow(p, v_fov=6.0),
        "config": {"voxel_size": VOXEL_SIZE,
                   "note": "trot & vertical_slide share frames, path, and bob; "
                           "differ only in pitch/roll"},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jpath = os.path.join(RESULTS_DIR, "angular_study_results.json")
    with open(jpath, "w") as f:
        json.dump(jsonable(res), f, indent=2)
    fpath = make_figure(res)
    print(f"\n  Wrote JSON   -> {jpath}")
    print(f"  Wrote figure -> {fpath}")
    print("\n" + _verdict_text(res) + "\n")


if __name__ == "__main__":
    main()
