"""Robustness sweep -- does the trot-vs-smoothed advantage survive scrutiny?

Milestone 0 showed a positive but MODEST smoothed-control delta (+0.056 cavity). The
results note flagged the decisive follow-up: before investing in the full ROS2/Isaac
pipeline, confirm that this delta (the "$150 linear-slide" rebuttal number) (a) scales
with the angular gait amplitude that is the claimed mechanism, (b) is driven by ANGULAR
oscillation rather than vertical bob, (c) widens as the shelf gets harder to see into,
and (d) that phase attribution is stable across phase-bin resolution.

This script runs four controlled sweeps on top of the verified core. In every config
the trot and smoothed control share the SAME frame count and SAME lateral pass (they
are generated from one GaitParams), so each comparison isolates the high-frequency
oscillation. Honest by construction: if the delta does NOT scale / widen, the curves
will show it.

Outputs:
  results/robustness_results.json
  results/figures/robustness.png
Run:  python experiments/run_robustness_sweep.py
"""
from __future__ import annotations

import dataclasses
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
from gait_visibility.sensor import LidarSpec, scan
from gait_visibility.visibility import VisibilityField
from gait_visibility import metrics

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
VOXEL_SIZE = 0.03

# base oscillation amplitudes (the Milestone-0 / stock-Go2 defaults)
BASE_PITCH = np.deg2rad(5.0)
BASE_ROLL = np.deg2rad(3.0)
BASE_BOB = 0.04


# --------------------------------------------------------------------------- #
# parametrized scene (mirrors build_default_scene; lip / gap / hidden depth vary)
# --------------------------------------------------------------------------- #
def build_param_scene(lip_top=0.30, gap_half=0.065, hidden_shift=0.0) -> Scene:
    shell = [
        Box((1.40, -0.60, 0.18), (1.46, 0.60, 0.57), "back_wall"),
        Box((0.00, -0.60, 0.16), (1.46, 0.60, 0.20), "floor"),
        Box((0.00, -0.60, 0.55), (1.46, 0.60, 0.59), "ceiling"),
        Box((0.00, -0.66, 0.16), (1.46, -0.60, 0.59), "side_left"),
        Box((0.00,  0.60, 0.16), (1.46,  0.66, 0.59), "side_right"),
    ]
    lip = Box((0.00, -0.60, 0.20), (0.05, 0.60, lip_top), "front_lip")
    fbl = Box((0.10, -0.45, 0.20), (0.35, -gap_half, 0.50), "front_box_L")
    fbr = Box((0.10,  gap_half, 0.20), (0.35, 0.45, 0.50), "front_box_R")
    hl = Box((0.95 + hidden_shift, -0.40, 0.20), (1.20 + hidden_shift, -0.05, 0.48),
             "hidden_box_L")
    hr = Box((0.95 + hidden_shift,  0.10, 0.20), (1.20 + hidden_shift,  0.42, 0.46),
             "hidden_box_R")
    hidden = [hl, hr]
    return Scene(solids=shell + [lip, fbl, fbr] + hidden, hidden_boxes=hidden)


# difficulty ladder: higher lip, narrower gap, deeper hidden boxes
DIFFICULTY = {
    "easy":      dict(lip_top=0.26, gap_half=0.12,  hidden_shift=-0.10),
    "default":   dict(lip_top=0.30, gap_half=0.065, hidden_shift=0.00),
    "hard":      dict(lip_top=0.36, gap_half=0.03,  hidden_shift=0.10),
    "very_hard": dict(lip_top=0.42, gap_half=0.00,  hidden_shift=0.15),
}


# --------------------------------------------------------------------------- #
# run one configuration -> metrics dict
# --------------------------------------------------------------------------- #
def build_field(poses, scene, spec, grid, n_phase_bins):
    vf = VisibilityField(grid, n_phase_bins=n_phase_bins)
    for pose in poses:
        o, d, r = scan(pose, scene, spec)
        vf.integrate(o, d, r, phi=pose.phi, max_range=spec.max_range)
    return vf


def run_config(p: GaitParams, scene: Scene, spec: LidarSpec, n_phase_bins=8) -> dict:
    grid = VoxelGrid(scene.shelf_lo, scene.shelf_hi, VOXEL_SIZE)
    cavity, deep, hidden = scene.label_volume(grid)

    A = build_field(static(p), scene, spec, grid, n_phase_bins)
    B = build_field(trot(p), scene, spec, grid, n_phase_bins)
    C = build_field(smoothed(p), scene, spec, grid, n_phase_bins)

    def cov(field, m):
        return field.coverage(m)

    pg_cav = metrics.phase_wise_marginal_gain(B, cavity)
    pg_deep = metrics.phase_wise_marginal_gain(B, deep)
    loo_cav = sum(v["unique_fraction"] for v in pg_cav["leave_one_out"].values())
    loo_deep = sum(v["unique_fraction"] for v in pg_deep["leave_one_out"].values())

    return {
        "labels": {"cavity": int(cavity.sum()), "deep": int(deep.sum()),
                   "hidden": int(hidden.sum())},
        "cov_static": {"cavity": cov(A, cavity), "deep": cov(A, deep), "hidden": cov(A, hidden)},
        "cov_trot": {"cavity": cov(B, cavity), "deep": cov(B, deep), "hidden": cov(B, hidden)},
        "cov_smoothed": {"cavity": cov(C, cavity), "deep": cov(C, deep), "hidden": cov(C, hidden)},
        "recovery_gain": {  # trot - static
            "cavity": cov(B, cavity) - cov(A, cavity),
            "deep": cov(B, deep) - cov(A, deep),
            "hidden": cov(B, hidden) - cov(A, hidden)},
        "smoothed_delta": {  # trot - smoothed  (the decisive number)
            "cavity": cov(B, cavity) - cov(C, cavity),
            "deep": cov(B, deep) - cov(C, deep),
            "hidden": cov(B, hidden) - cov(C, hidden)},
        "phase_loo_sum": {"cavity": loo_cav, "deep": loo_deep,
                          "n_active_bins": pg_cav["n_active_bins"]},
    }


def gp(scale_all=1.0, pitch=None, roll=None, bob=None, **kw) -> GaitParams:
    """GaitParams with oscillation amplitudes set explicitly or scaled together."""
    return GaitParams(
        pitch_amp=BASE_PITCH * scale_all if pitch is None else pitch,
        roll_amp=BASE_ROLL * scale_all if roll is None else roll,
        bob_amp=BASE_BOB * scale_all if bob is None else bob,
        **kw)


# --------------------------------------------------------------------------- #
# the four sweeps
# --------------------------------------------------------------------------- #
def sweep_amplitude(spec):
    scales = [0.0, 0.5, 1.0, 1.5, 2.0]
    scene = build_param_scene(**DIFFICULTY["default"])
    out = []
    for s in scales:
        r = run_config(gp(scale_all=s), scene, spec)
        out.append({"scale": s, **r})
        print(f"  [amplitude] scale={s:.1f}  smoothed_delta(cav)={r['smoothed_delta']['cavity']:+.3f}"
              f"  (deep)={r['smoothed_delta']['deep']:+.3f}")
    return out


def sweep_decomposition(spec):
    """At nominal amplitude, split the oscillation into angular vs vertical."""
    scene = build_param_scene(**DIFFICULTY["default"])
    configs = {
        "none (bob=pitch=roll=0)": gp(pitch=0.0, roll=0.0, bob=0.0),
        "vertical only (bob)":     gp(pitch=0.0, roll=0.0, bob=BASE_BOB),
        "angular only (pitch+roll)": gp(pitch=BASE_PITCH, roll=BASE_ROLL, bob=0.0),
        "full gait":               gp(pitch=BASE_PITCH, roll=BASE_ROLL, bob=BASE_BOB),
    }
    out = []
    for name, p in configs.items():
        r = run_config(p, scene, spec)
        out.append({"mode": name, **r})
        print(f"  [decomp] {name:<26} smoothed_delta(cav)={r['smoothed_delta']['cavity']:+.3f}"
              f"  (deep)={r['smoothed_delta']['deep']:+.3f}")
    return out


def sweep_difficulty(spec):
    out = []
    for name, kw in DIFFICULTY.items():
        scene = build_param_scene(**kw)
        r = run_config(gp(scale_all=1.0), scene, spec)
        out.append({"difficulty": name, **kw, **r})
        print(f"  [difficulty] {name:<10} smoothed_delta(cav)={r['smoothed_delta']['cavity']:+.3f}"
              f"  (deep)={r['smoothed_delta']['deep']:+.3f}  (hidden)={r['smoothed_delta']['hidden']:+.3f}")
    return out


def sweep_standoff(spec):
    standoffs = [0.50, 0.70, 0.90, 1.10]
    scene = build_param_scene(**DIFFICULTY["default"])
    out = []
    for so in standoffs:
        r = run_config(gp(scale_all=1.0, standoff=so), scene, spec)
        out.append({"standoff": so, **r})
        print(f"  [standoff] {so:.2f} m  smoothed_delta(cav)={r['smoothed_delta']['cavity']:+.3f}")
    return out


def sweep_phase_bins(spec):
    bins = [2, 4, 8, 12, 16]
    scene = build_param_scene(**DIFFICULTY["default"])
    out = []
    for k in bins:
        r = run_config(gp(scale_all=1.0), scene, spec, n_phase_bins=k)
        out.append({"n_bins": k, **r})
        print(f"  [phase_bins] k={k:<2} loo_sum(cav)={r['phase_loo_sum']['cavity']:.3f}"
              f"  loo_sum(deep)={r['phase_loo_sum']['deep']:.3f}")
    return out


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def make_figure(res):
    fig = plt.figure(figsize=(16, 9))

    # (a) amplitude scale
    ax = fig.add_subplot(2, 3, 1)
    s = [d["scale"] for d in res["amplitude"]]
    ax.plot(s, [d["smoothed_delta"]["cavity"] for d in res["amplitude"]], "o-", label="delta cavity")
    ax.plot(s, [d["smoothed_delta"]["deep"] for d in res["amplitude"]], "s-", label="delta deep")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("gait oscillation amplitude scale (x stock)")
    ax.set_ylabel("trot - smoothed coverage")
    ax.set_title("(a) Does the delta scale with gait amplitude?")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (b) decomposition angular vs vertical
    ax = fig.add_subplot(2, 3, 2)
    modes = [d["mode"].split(" (")[0] for d in res["decomposition"]]
    xb = np.arange(len(modes))
    ax.bar(xb - 0.2, [d["smoothed_delta"]["cavity"] for d in res["decomposition"]], 0.4, label="cavity")
    ax.bar(xb + 0.2, [d["smoothed_delta"]["deep"] for d in res["decomposition"]], 0.4, label="deep")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xb); ax.set_xticklabels(modes, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("trot - smoothed coverage")
    ax.set_title("(b) Angular vs vertical contribution")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # (c) occlusion difficulty
    ax = fig.add_subplot(2, 3, 3)
    diff = [d["difficulty"] for d in res["difficulty"]]
    xd = np.arange(len(diff))
    for key, mk in [("cavity", "o-"), ("deep", "s-"), ("hidden", "^-")]:
        ax.plot(xd, [d["smoothed_delta"][key] for d in res["difficulty"]], mk, label=key)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xd); ax.set_xticklabels(diff, rotation=15)
    ax.set_ylabel("trot - smoothed coverage")
    ax.set_title("(c) Does the delta widen as the shelf gets harder?")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (d) standoff
    ax = fig.add_subplot(2, 3, 4)
    so = [d["standoff"] for d in res["standoff"]]
    ax.plot(so, [d["smoothed_delta"]["cavity"] for d in res["standoff"]], "o-", label="delta cavity")
    ax.plot(so, [d["smoothed_delta"]["deep"] for d in res["standoff"]], "s-", label="delta deep")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("standoff distance (m)")
    ax.set_ylabel("trot - smoothed coverage")
    ax.set_title("(d) Sensitivity to standoff")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (e) phase-bin attribution stability
    ax = fig.add_subplot(2, 3, 5)
    kb = [d["n_bins"] for d in res["phase_bins"]]
    ax.plot(kb, [d["phase_loo_sum"]["cavity"] for d in res["phase_bins"]], "o-", label="cavity")
    ax.plot(kb, [d["phase_loo_sum"]["deep"] for d in res["phase_bins"]], "s-", label="deep")
    ax.set_xlabel("number of gait-phase bins")
    ax.set_ylabel("sum of leave-one-out unique fraction")
    ax.set_title("(e) Phase attribution vs bin resolution")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (f) text summary
    ax = fig.add_subplot(2, 3, 6); ax.axis("off")
    ax.set_title("(f) Headline checks", fontsize=11, loc="left")
    ax.text(0.0, 0.95, _summary_text(res), transform=ax.transAxes, va="top",
            fontsize=8.5, family="monospace")

    fig.suptitle("Paper 1 -- robustness of the gait (trot vs smoothed) advantage",
                 fontsize=14, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, "robustness.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    return path


def _summary_text(res):
    amp = res["amplitude"]
    d0 = next(d for d in amp if d["scale"] == 0.0)["smoothed_delta"]["cavity"]
    d2 = next(d for d in amp if d["scale"] == 2.0)["smoothed_delta"]["cavity"]
    dec = {d["mode"]: d["smoothed_delta"]["deep"] for d in res["decomposition"]}
    dec_cav = {d["mode"]: d["smoothed_delta"]["cavity"] for d in res["decomposition"]}
    ang = dec.get("angular only (pitch+roll)", float("nan"))
    ver = dec.get("vertical only (bob)", float("nan"))
    full = dec.get("full gait", float("nan"))
    full_cav = dec_cav.get("full gait", float("nan"))
    ver_cav = dec_cav.get("vertical only (bob)", float("nan"))
    # the truly slide-proof margin: what pitch/roll add ON TOP of a vertical slide
    slide_marg_deep = full - ver
    slide_marg_cav = full_cav - ver_cav
    diff = res["difficulty"]
    easy = next(d for d in diff if d["difficulty"] == "easy")["smoothed_delta"]["deep"]
    vh = next(d for d in diff if d["difficulty"] == "very_hard")["smoothed_delta"]["deep"]
    lines = [
        "Mechanism (amplitude):",
        f"  delta@0x = {d0:+.3f}  delta@2x = {d2:+.3f}",
        f"  -> scales up: {'YES' if d2 > d0 + 0.01 else 'no'}",
        f"  -> ~0 with no oscillation: {'YES' if abs(d0) < 0.01 else 'no'}",
        "",
        "Angular vs vertical (deep delta):",
        f"  angular={ang:+.3f}  vertical={ver:+.3f}",
        f"  -> angular dominates: {'YES' if ang > ver else 'no'}",
        "",
        "Slide-proof margin = full - vertical-only:",
        f"  cavity={slide_marg_cav:+.3f}  deep={slide_marg_deep:+.3f}",
        f"  -> pitch/roll beat a vertical slide: {'YES' if slide_marg_deep > 0.02 else 'no'}",
        "",
        "Occlusion difficulty (deep delta):",
        f"  easy={easy:+.3f}  very_hard={vh:+.3f}",
        f"  -> widens when harder: {'YES' if vh > easy else 'no'}",
    ]
    return "\n".join(lines)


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
    spec = LidarSpec()
    print("Running robustness sweeps (trot & smoothed share frames + path in every config)\n")
    res = {
        "amplitude": sweep_amplitude(spec),
        "decomposition": sweep_decomposition(spec),
        "difficulty": sweep_difficulty(spec),
        "standoff": sweep_standoff(spec),
        "phase_bins": sweep_phase_bins(spec),
        "config": {"voxel_size": VOXEL_SIZE, "base_pitch_deg": 5.0,
                   "base_roll_deg": 3.0, "base_bob_m": BASE_BOB},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jpath = os.path.join(RESULTS_DIR, "robustness_results.json")
    with open(jpath, "w") as f:
        json.dump(jsonable(res), f, indent=2)
    fpath = make_figure(res)
    print(f"\n  Wrote JSON   -> {jpath}")
    print(f"  Wrote figure -> {fpath}")
    print("\n" + _summary_text(res) + "\n")


if __name__ == "__main__":
    main()
