# Gait-Conditioned Multi-View LiDAR Reconstruction for Occluded Shelf Inspection — Paper 1

Research code for **Gemma 4.0, Paper 1**. The thesis: a trotting Unitree Go2's
natural body oscillation (vertical bob, torso pitch/roll) is not noise to be filtered
out — it is a *controlled multi-view spatial sampler*. Aggregating LiDAR returns across
the gait cycle lets rays peek over shelf lips and around front-row boxes to recover
geometry that a fixed-height sensor can never see, **with zero added hardware**.

The framing is **visibility recovery**, not point-cloud deblurring. The core research
object is a **probabilistic visibility field over shelf space**, and the strongest
refinement is **gait-phase-conditioned accumulation** (binning scans by gait phase),
not blind time accumulation.

## What this milestone answers (Milestone 0)

> Does gait-induced body motion make more of an occluded shelf observable than a
> static or stabilized viewpoint?

Fully offline — a synthetic ray-traced scene stands in for Isaac Sim's RTX LiDAR, so
the decisive question is answered before any ROS2/Isaac integration. The script runs
four conditions and reports six metrics, plus a gait-phase estimator validation.

| Condition | What it is |
|-----------|------------|
| **A — static** | one frozen sensor pose (single-viewpoint baseline) |
| **B — trot** | Go2 trotting past the shelf; N scans fused (time accumulation) |
| **C — smoothed** | the SAME N scans over the SAME lateral pass, oscillation removed — the "$150 linear-slide" rebuttal control |
| **D — phase** | decomposition of B by gait-phase bin (attribution) |

### The two numbers that matter

- **Smoothed-control delta** = coverage(trot) − coverage(smoothed). The trot and the
  smoothed control have identical frame count and identical lateral parallax; only the
  high-frequency angular oscillation differs. A positive delta is the answer to the
  "why not a linear slide on a wheeled robot?" reviewer trap, because a slide changes
  height but not torso pitch/roll.
- **Phase-wise marginal gain** — the union of observed voxels over a trot is the same
  whether or not you bin by gait phase (same rays either way). So coverage alone cannot
  separate "we collected more frames" from "gait gives pose diversity." Phase
  conditioning earns its keep through *attribution*: showing that distinct gait phases
  reveal distinct shelf regions (non-zero leave-one-out marginal gain per phase bin).

## Layout

```
gait_visibility/            pure-Python research core (sim- & ROS-agnostic, unit-testable)
  geometry.py               VoxelGrid, vectorised ray-AABB, nearest-hit        [provided]
  scene.py                  synthetic shelf + ground-truth labels              [provided]
  trajectory.py             trot / smoothed / static pose generators           [provided]
  sensor.py                 ray-traced LiDAR scan from a pose                  [provided]
  gait_phase.py             Hilbert-transform gait-phase estimator + binning   [built]
  visibility.py             VisibilityField: ray traversal + per-voxel + per-phase  [built — THE CONTRIBUTION]
  metrics.py                the six Milestone-0 metrics                        [built]
  deskew.py                 SLERP/pose interp + per-point motion compensation  [built — Phase 2 core]
experiments/
  run_milestone0.py         conditions A–D, metrics table, JSON, figures       [built]
tests/
  test_core.py              unit tests (geometry, scene labels, visibility, phase)
  test_deskew.py            unit tests (quaternion SLERP, interp, deskew collapse)
results/
  milestone0_results.json   all numbers (written by the run)
  figures/milestone0.png    bar chart + phase panel + observed-cavity slices
  RESULTS_NOTE.md           1-2 page honest write-up of the Milestone-0 result
ros2_ws/src/gait_perception/   Phase 2: ROS2 Humble package (thin adapters)
  gait_perception/          high_state_adapter, deskew_node, gait_phase_node,
                            visibility_field_node, metrics_node, pc2 helpers
  launch/pipeline.launch.py same graph for source:=isaac and source:=bag
  config/params.yaml        shared ROI / topic contract
isaac/                      Phase 2: Isaac scene script + standalone GT publisher
  warehouse_shelf_scene.py  Isaac Sim/Lab aisle scene + RTX-LiDAR + Go2 trot + bridge
  shelf_ground_truth_publisher.py   /shelf_ground_truth from the synthetic scene
```

## Requirements

Dependency-light by design: `numpy`, `scipy`, `matplotlib`. No ROS2, no Isaac, no
Open3D/PCL needed for Milestone 0 (those are optional performance back-ends / Phase 2).

```bash
pip install numpy scipy matplotlib
```

## Run

```bash
# from the repository root
python experiments/run_milestone0.py     # prints the table, writes JSON + figure
python tests/test_core.py                 # or: pytest tests/
```

`run_milestone0.py` prints the A/B/C metric table and an honest one-line verdict,
writes `results/milestone0_results.json`, and saves `results/figures/milestone0.png`.

## The four layers (and how the core maps to the Phase-2 ROS2 nodes)

The codebase keeps the contribution cleanly separated from infrastructure:

1. **Sensor Sync** — time alignment, TF lookup, IMU + joint-state interpolation.
   *Phase 2 node:* `high_state_adapter` (republishes `/high_state` → `/imu/data` +
   `/joint_states` at native rates) feeding the deskew node.
2. **Motion Compensation** — per-point deskew → local-frame cloud; gait-phase estimate.
   *Phase 2 node:* `deskew_node` (+ `gait_phase_node`, which wraps `gait_phase.py`).
   This is **infrastructure**, not the contribution — no sub-millimetre claims.
3. **Observability Layer** — the probabilistic visibility field; observed/free/occluded;
   gait-phase-conditioned accumulation. **← THE CONTRIBUTION.**
   *Phase 2 node:* `visibility_field_node` wraps `visibility.py` unchanged.
4. **Analysis Layer** — coverage / recovery-gain / hidden-recall / phase-wise metrics.
   *Phase 2 node:* `metrics_node` (sim-only; subscribes to `/shelf_ground_truth`).

The research core consumes `(origins, dirs, ranges, phi)` — exactly what the deskew
node will hand it on the real robot. Swapping the synthetic `scene.py`/`sensor.py` for
the Isaac ROS2 bridge (publishing `/utlidar/cloud_points` etc.) is the only change
needed to go sim → real; the algorithm and metrics are untouched. ROS topic names are
never hard-coded in the core — ROS lives only at the edges (Phase 2).

## Scientific guardrails honoured in this code

- Deskewing is treated as infrastructure; the metrics centre on **observability**, not
  deskew accuracy, and no "sub-millimetre" claims are made.
- The smoothed control uses the **same frame count and the same lateral path** as the
  trot (enforced by a unit test); the comparison isolates the angular gait oscillation.
- Coverage *union* is never allowed to stand in for the phase argument — phase
  conditioning is justified only through leave-one-out / greedy **marginal-gain
  attribution**.
- Results are reported honestly, including the sign of the smoothed-control delta. If a
  condition does not show the expected effect, the verdict line says so.

## Phase 2 — ROS2 Humble nodes + Isaac bridge (implemented)

The verified core is now wrapped in a ROS2 Humble (Ubuntu 22.04) ament_python package
`gait_perception`. The core library stays import-only and ROS-free; every node is a
thin adapter around it.

| Node | Layer | Wraps |
|------|-------|-------|
| `high_state_adapter` | Sensor Sync | resolves the topic conflict: `/high_state` → `/imu/data` + `/joint_states` at native rates |
| `deskew_node` | Motion Comp | `gait_visibility.deskew` (SLERP IMU + linear odom, per-point) → `/perception/deskewed` |
| `gait_phase_node` | Motion Comp | `gait_visibility.gait_phase` → `/gait/phase` (+ bin) |
| `visibility_field_node` | **Observability** | `gait_visibility.VisibilityField` → `/visibility/observed` |
| `metrics_node` | Analysis | coverage vs `/shelf_ground_truth` (sim-only) |

Topic contract is the canonical resolution from the build prompt; `config/params.yaml`
holds it in one place (shared ROI/voxel grid across the visibility and metrics nodes).

### Build & run (on a machine with ROS2 Humble)

```bash
# make the ROS-free core importable by the nodes
pip install -e .            # from the repo root, OR add it to PYTHONPATH

cd ros2_ws
colcon build --packages-select gait_perception
source install/setup.bash

# same graph, swappable source:
ros2 launch gait_perception pipeline.launch.py source:=isaac
ros2 launch gait_perception pipeline.launch.py source:=bag bag_path:=/data/go2_aisle.db3
ros2 launch gait_perception pipeline.launch.py enable_metrics:=true   # sim-only metrics

# exercise the whole graph WITHOUT Isaac (synthetic ground truth):
python isaac/shelf_ground_truth_publisher.py          # publishes /shelf_ground_truth
# (feed deskewed clouds from a bag or the Isaac bridge to /perception/deskewed)
```

### Isaac

`isaac/warehouse_shelf_scene.py` scripts the warehouse-aisle scene (shelf built from the
SAME boxes as the offline scene, programmatic box randomisation, RTX-LiDAR, Go2 trot via
`unitree_rl_lab`) and the ROS2 bridge to the canonical topics. Run it with the Isaac Sim
python (`${ISAAC_SIM}/python.sh isaac/warehouse_shelf_scene.py --headless --trot`).

### Verification status (honest)

- **Verified by execution in this build:** the entire ROS-free core — `test_core.py`
  (7/7) and `test_deskew.py` (5/5) pass, and `run_milestone0.py` reproduces. The deskew
  math the ROS node depends on is covered by the static-point-collapse test.
- **Syntax-verified only:** all ROS2 nodes, the launch file, and the Isaac script
  `py_compile` cleanly, but were **not run** here — this sandbox has no ROS2 Humble or
  Isaac Sim install. They need a Humble machine (and Isaac Sim for the scene) to run.
- **Pinned to Humble** in `package.xml`; match the Isaac Sim version to one that
  officially supports Humble. Deploy target Jetson Orin NX (the deskew hot loop can move
  to C++/Open3D there if runtime demands; the algorithm is unchanged).
