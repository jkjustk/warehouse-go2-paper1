# Gemma 4.0 — Paper 1 Software: Full Documentation

**Gait-Conditioned Multi-View LiDAR Reconstruction for Occluded Shelf Inspection**
Unitree Go2 EDU · ROS2 Humble / Isaac Sim · deploy target Jetson Orin NX

This document is the single reference for everything built in this project: what each
file does, how to run it, what it produced, and — importantly — **how to plug in real
data** (recorded bags, an Isaac stream, or the real Go2's LiDAR beam pattern) to take the
project from simulation to the hardware go/no-go decision.

If you only read one other file, read `results/SPARSITY_STUDY_NOTE.md` — it contains the
decision that gates hardware work.

---

## 1. What this project answers, and what we found

The thesis: a trotting quadruped's natural body oscillation (vertical bob, torso
pitch/roll) is not noise — it is a *controlled multi-view spatial sampler* that lets
LiDAR rays peek over shelf lips and around front boxes to recover occluded geometry
**with zero added hardware**. The core research object is a **probabilistic visibility
field over shelf space**; the refinement is **gait-phase-conditioned accumulation**.

The work proceeded as a chain of experiments, each answering the question the previous
one raised. All results are from verified runs (no hand-tuning):

| Study | Question | Headline finding |
|---|---|---|
| **Milestone 0** | Does gait motion beat a static / stabilized view? | Yes — trot recovers +0.45 cavity, +0.57 deep, +0.42 hidden vs static. Trot-vs-smoothed delta positive but **modest** (+0.056 cavity). |
| **Robustness** | Does the trot-vs-smoothed delta scale / hold up? | Caused by gait (0 at zero amplitude) and grows with standoff, but **not "primarily angular"**: vertical bob carries most of it; the slide-proof margin ≈ 0 at wide FOV. |
| **Angular** | Is there *any* angular (pitch) advantage, fairly tested? | Yes — but **only when the sensor's vertical FOV is narrow (≲10°)**. Wide FOV → pitch redundant. |
| **Sparsity** | Real LiDARs are wide-FOV but **sparse** — does pitch fill inter-beam gaps? | **Yes for a sparse FIXED-line LiDAR** (+0.15…+0.24 deep). **Small for a non-repetitive (Livox-style) sensor** (+0.025), which self-fills its gaps. |

**Bottom line / decision:** the quadruped-specific angular advantage is real in the
sparse-fixed-line regime and weak in the dense or non-repetitive regimes. The go/no-go
therefore depends on three measured numbers about the actual Go2 sensor (see §8).

---

## 2. Repository map

```
DOCUMENTATION.md            <- you are here (master reference)
README.md                   project overview + quick start + Phase-2 build/run

gait_visibility/            PURE-PYTHON RESEARCH CORE (sim- & ROS-agnostic, unit-tested)
  geometry.py               [provided] VoxelGrid, vectorised ray-AABB, nearest-hit
  scene.py                  [provided] synthetic shelf Boxes + ground-truth labels
  trajectory.py             [provided] static / trot / smoothed pose generators
  sensor.py                 [provided] dense ray-traced LiDAR (one elevation grid)
  visibility.py             [built]    VisibilityField — THE CONTRIBUTION
  gait_phase.py             [built]    Hilbert-transform gait-phase estimator + binning
  metrics.py                [built]    the six Milestone-0 metrics
  deskew.py                 [built]    SLERP pose interp + per-point motion compensation
  slide_control.py          [built]    vertical_slide() — the "$150 slide" fair baseline
  sparse_lidar.py           [built]    multi-line LiDAR (fixed / non-repetitive beams)

experiments/
  run_milestone0.py         conditions A–D, six metrics, JSON + figure
  run_robustness_sweep.py   amplitude / decomposition / difficulty / standoff / phase-bins
  run_angular_study.py      artifact-fixed difficulty + vertical-FOV sweep (fair angular test)
  run_sparsity_study.py     beam-sparsity sweep + fixed-vs-non-repetitive (HARDWARE GATE)

tests/
  test_core.py              geometry, scene labels, visibility, phase estimator
  test_deskew.py            quaternion SLERP, pose interp, deskew static-point collapse
  test_controls.py          vertical_slide fairness (same frames/path/bob, level)
  test_sparse_lidar.py      sparse beam patterns + scan

ros2_ws/src/gait_perception/   PHASE 2: ROS2 Humble package (thin adapters around the core)
  package.xml, setup.py, setup.cfg, resource/gait_perception
  gait_perception/
    high_state_adapter.py   /high_state -> /imu/data + /joint_states (native rates)
    deskew_node.py          per-point deskew -> /perception/deskewed
    gait_phase_node.py      -> /gait/phase (+ bin)
    visibility_field_node.py wraps VisibilityField -> /visibility/observed
    metrics_node.py         sim-only coverage vs /shelf_ground_truth
    pc2.py                  PointCloud2 <-> numpy helpers
  launch/pipeline.launch.py same graph for source:=isaac and source:=bag
  config/params.yaml        canonical topic + ROI contract

isaac/
  warehouse_shelf_scene.py        Isaac Sim/Lab aisle scene + RTX-LiDAR + Go2 trot + bridge
  shelf_ground_truth_publisher.py /shelf_ground_truth from the synthetic scene (no Isaac needed)

results/
  *_results.json            raw numbers from each study
  figures/*.png             one figure per study
  RESULTS_NOTE.md           Milestone 0 write-up
  ROBUSTNESS_NOTE.md        robustness write-up
  ANGULAR_STUDY_NOTE.md     fair angular test write-up
  SPARSITY_STUDY_NOTE.md    hardware go/no-go write-up  <- the decision
```

`[provided]` = the verified starter scaffold; `[built]` = implemented in this project.

---

## 3. Setup and quick start

The research core depends only on **numpy, scipy, matplotlib** (no ROS2/Isaac needed to
reproduce every result in `results/`).

```bash
pip install numpy scipy matplotlib

# reproduce every study (each writes JSON + a figure into results/):
python experiments/run_milestone0.py
python experiments/run_robustness_sweep.py
python experiments/run_angular_study.py
python experiments/run_sparsity_study.py

# run the test suite (20 tests total):
python tests/test_core.py
python tests/test_deskew.py
python tests/test_controls.py
python tests/test_sparse_lidar.py
# or, with pytest:  pytest tests/
```

Run from the repository root so `import gait_visibility` resolves (the experiment and
test scripts also insert the repo root on `sys.path` defensively).

---

## 4. The core library (`gait_visibility/`)

Coordinate convention everywhere: **x = depth into the shelf** (x=0 at the open face),
**y = lateral / along the aisle**, **z = up**. All metres.

### geometry.py *(provided)*
`VoxelGrid(min_corner, max_corner, voxel_size)` — uniform voxel grid with
`world_to_index`, `in_bounds`, `flat_index`, `index_centers`, `all_centers`.
`ray_aabb(origins, dirs, box_min, box_max)` — vectorised slab test (R rays × B boxes).
`nearest_hit(...)` — distance along each ray to the nearest solid, clamped to max_range.

### scene.py *(provided)*
`Box(lo, hi, label)`, `Scene(solids, hidden_boxes, shelf_lo, shelf_hi, deep_thresh)`.
`build_default_scene()` — front lip + two front occluders + two hidden back-row boxes.
`Scene.label_volume(grid)` → `(cavity, deep, hidden)` boolean masks aligned to the grid's
flat ordering. **This is the synthetic stand-in for the Isaac RTX-LiDAR scene.**

### trajectory.py *(provided)*
`Pose(origin, R, phi, t)`, `GaitParams(...)`. Generators (all share the same lateral
pass and frame count where applicable): `static()`, `trot()` (bob + pitch + roll),
`smoothed()` (oscillation removed — fully stabilized control).

### sensor.py *(provided)*
`LidarSpec(h_fov, v_fov, h_res, v_res, max_range)`, `scan(pose, scene, spec) →
(origins, dirs, ranges)`. Dense regular elevation grid. The only place sim geometry
enters; the visibility core only ever sees `(origins, dirs, ranges)`.

### visibility.py — **the contribution** *(built)*
`VisibilityField(grid, n_phase_bins)`. `integrate(origins, dirs, ranges, phi, max_range)`
clips each ray to the ROI AABB, clamps to the surface hit, samples free space at ~½ voxel
spacing, scatters voxel `observed`/`free`/`hit` counts, and records which gait-phase bin
saw each voxel. Accessors: `observed_mask()`, `coverage(mask)`, `p_observed()`,
`phase_observed(k)`, `active_phase_bins()`. Fully vectorised (no per-ray Python loop).

### gait_phase.py *(built)*
`estimate_phase(signal, fs)` — band-pass around the gait frequency + Hilbert transform →
instantaneous phase in [0,2π). `to_bins(phi, k)`, `circular_rmse(a, b)` (offset-aligned).
On the robot the phase isn't given; this recovers it from the base motion signal. Sim
validation: ~12.9° circular RMSE vs ground truth.

### metrics.py *(built)*
The six Milestone-0 metrics as pure functions over a `VisibilityField` + masks:
`visibility_coverage`, `deep_region_coverage`, `occlusion_recovery_gain`,
`hidden_object_recall`, `smoothed_control_delta`, `phase_wise_marginal_gain`
(leave-one-out + greedy). `compute_all(...)` bundles them.

### deskew.py — motion compensation (infrastructure) *(built)*
`quat_slerp`, `quat_to_rotmat`, `PoseInterpolator(times, positions, quats).at(t)`,
`deskew(points_sensor, point_times, interp)` → `(points_world, origins_world)`,
`rays_from_deskewed(...)` → `(origins, dirs, ranges)`. Places each point using the sensor
pose at *its own* timestamp. Verified: a moving sensor's returns on a static point collapse
to one location after deskew. **No sub-millimetre claims** — deskew is a prerequisite, not
the contribution.

### slide_control.py *(built)*
`vertical_slide(p)` — reproduces the trot's exact vertical bob and lateral pass but holds
the sensor **level** (zero pitch/roll). This is the honest "$150 vertical slide" baseline;
`coverage(trot) − coverage(vertical_slide)` = the **slide-proof margin**, the number the
"why a quadruped" defense rests on.

### sparse_lidar.py *(built)*
Models a multi-line LiDAR (wide FOV, few beams). `uniform_lines(n, v_fov)` (spinning),
`nonrepetitive_lines(n, v_fov, rng)` (Livox-style, re-jittered each scan),
`scan_lines(pose, scene, elevations_rad, h_fov, h_res, max_range)`. **This is the module
you point at the real Go2 beam pattern (see §8).**

---

## 5. The experiments (`experiments/`)

Each script is self-contained, prints a table + honest verdict, and writes a JSON + a
figure into `results/`.

| Script | Run | Writes | Read the note |
|---|---|---|---|
| `run_milestone0.py` | `python experiments/run_milestone0.py` | `results/milestone0_results.json`, `figures/milestone0.png` | `results/RESULTS_NOTE.md` |
| `run_robustness_sweep.py` | `python experiments/run_robustness_sweep.py` | `results/robustness_results.json`, `figures/robustness.png` | `results/ROBUSTNESS_NOTE.md` |
| `run_angular_study.py` | `python experiments/run_angular_study.py` | `results/angular_study_results.json`, `figures/angular_study.png` | `results/ANGULAR_STUDY_NOTE.md` |
| `run_sparsity_study.py` | `python experiments/run_sparsity_study.py` | `results/sparsity_study_results.json`, `figures/sparsity_study.png` | `results/SPARSITY_STUDY_NOTE.md` |

All four share the same `VisibilityField` + metrics core; they differ only in the
trajectories, scenes, and sensor models they feed it. Every trot-vs-control comparison
holds frame count and lateral pass constant, so each delta isolates the oscillation.

---

## 6. Tests (`tests/`)

20 tests, all passing. Run any file directly (`python tests/<name>.py`) or `pytest tests/`.

- `test_core.py` (7) — ray-AABB distance, scene-label nesting, static-sees-front-not-hidden,
  motion-increases-observed, smoothed-control fairness, phase estimator, free/hit traversal.
- `test_deskew.py` (5) — quaternion→rotmat, SLERP endpoints/midpoint, interpolator,
  static-point collapse (the decisive deskew test), ray reconstruction.
- `test_controls.py` (3) — vertical_slide shares trot's frames/path/bob, is level, differs
  from smoothed only in height.
- `test_sparse_lidar.py` (5) — line counts/spans, unit dirs, range bounds, sparsity, jitter.

---

## 7. Phase 2 — ROS2 Humble package + Isaac (`ros2_ws/`, `isaac/`)

The verified core is wrapped in a ROS2 Humble (Ubuntu 22.04) ament_python package. The
core stays import-only and ROS-free; nodes are thin adapters. **The nodes and Isaac
script are syntax-verified only — they were not executed here (this sandbox has no ROS2
or Isaac).** They require a Humble machine (and Isaac Sim for the scene) to run.

### Topic contract (canonical resolution of the docs conflict)
LiDAR `/utlidar/cloud_points` · bundled `/high_state` · derived `/imu/data`,
`/joint_states`, `/odom` · deskewed `/perception/deskewed` · phase `/gait/phase` ·
observability `/visibility/observed` · sim ground truth `/shelf_ground_truth`.
All in `config/params.yaml`; never hard-coded in the core.

### Nodes
`high_state_adapter` (republishes `/high_state` → `/imu/data` + `/joint_states` at native
rates), `deskew_node` (wraps `deskew.py`), `gait_phase_node` (wraps `gait_phase.py`),
`visibility_field_node` (wraps `VisibilityField`), `metrics_node` (sim-only coverage).

### Build & run (on a ROS2 Humble machine)
```bash
pip install -e .                 # make the ROS-free core importable by the nodes
cd ros2_ws && colcon build --packages-select gait_perception
source install/setup.bash
ros2 launch gait_perception pipeline.launch.py source:=isaac
ros2 launch gait_perception pipeline.launch.py source:=bag bag_path:=/data/go2_aisle.db3
ros2 launch gait_perception pipeline.launch.py enable_metrics:=true
```
The perception node graph is identical for sim and bag; only the data source changes.

### Isaac
`isaac/warehouse_shelf_scene.py` builds the aisle scene (same boxes as the offline scene,
randomisable), RTX-LiDAR, Go2 trot via `unitree_rl_lab`, and the ROS2 bridge to the
canonical topics. Run with the Isaac Sim python:
`${ISAAC_SIM}/python.sh isaac/warehouse_shelf_scene.py --headless --trot`.
`isaac/shelf_ground_truth_publisher.py` publishes `/shelf_ground_truth` from the synthetic
scene and needs only rclpy + the core, so you can exercise the whole ROS graph without
Isaac.

---

## 8. How to add REAL data

There are three distinct "real data" paths. The third is the one that resolves the
hardware decision.

### 8a. Replay a recorded real-robot bag through the perception pipeline
1. Record (or obtain) a rosbag2 with `/utlidar/cloud_points`, `/high_state`, `/odom`.
2. On a Humble machine, build the package (§7) and run:
   ```bash
   ros2 launch gait_perception pipeline.launch.py source:=bag bag_path:=/path/to/bag
   ```
3. The deskew → gait_phase → visibility chain runs unchanged; observed voxels publish on
   `/visibility/observed`. Call the `~/dump_json` service on `visibility_field_node` to
   save the per-voxel field for offline metrics.
4. If your LiDAR provides per-point timestamps, set `deskew_node`'s `point_time_field`
   to that field name; otherwise it distributes points across `default_sweep_s`.

### 8b. Generate data from Isaac Sim
Run `warehouse_shelf_scene.py` inside Isaac (it bridges to the same topics), then launch
the pipeline with `source:=isaac`. Use `--randomize` to vary box depths/occlusions for
dataset generation (this is how `LeggedRetail-1K` is produced later).

### 8c. **Plug in the real Go2 LiDAR beam pattern → finish the sparsity decision** ⟵ key
This is the step that turns the conditional finding in `SPARSITY_STUDY_NOTE.md` into a
go/no-go. You need three numbers about the deployed sensor:

1. **Vertical line count / angular resolution at ~1–1.5 m shelf depth.**
2. **Scan pattern:** repetitive (fixed lines) vs non-repetitive (Livox-style).
3. **Per-visibility-update integration window** (how many ms of scans you fuse per field
   update). For a non-repetitive sensor this is the swing variable.

Then model it directly with `gait_visibility.sparse_lidar` (it already accepts arbitrary
per-scan elevation tables):

```python
import numpy as np
from gait_visibility.sparse_lidar import scan_lines          # arbitrary elevations
# Option A — fixed-line spinning LiDAR with the real vertical line table (radians):
real_elevations = np.deg2rad(np.array([...]))                # from the datasheet
beam_seq = [real_elevations] * n_scans

# Option B — non-repetitive (Livox-style): supply the actual per-scan beam table.
#   If you only have the time-accumulated density, set n_scans to the number of scans
#   that fall inside ONE integration window so the per-frame sparsity is faithful.
#   from gait_visibility.sparse_lidar import nonrepetitive_lines  # jitter proxy

# Reuse the harness in experiments/run_sparsity_study.py:
#   - replace make_beam_seq(...) with your real beam_seq
#   - keep the static / vertical_slide / trot / smoothed conditions
#   - read off slide_margin = coverage(trot) - coverage(vertical_slide)
```

Decision rule (from `SPARSITY_STUDY_NOTE.md`):
- **sparse fixed-line** (≤~16 lines, repetitive) → slide-proof margin +0.15…+0.24 → **GO**
  to Isaac/hardware with the angular framing.
- **dense** (≥~32 effective lines) → margin ~0 → reframe; pitch redundant.
- **non-repetitive** that self-densifies over the integration window → margin ~+0.02 →
  reframe Paper 1 as opportunistic vertical+lateral multi-view and move the active-angular
  emphasis to Paper 3 (commanded posture).

### 8d. Use real ground-truth labels
`metrics_node` subscribes to `/shelf_ground_truth` (a PointCloud2 with a float `label`
field: 0=cavity, 1=deep, 2=hidden) on a grid matching `params.yaml`. In sim this comes
from the scene; for real shelves, build the label cloud from a CAD/measured shelf model on
the same `VoxelGrid` and publish it (mirror `shelf_ground_truth_publisher.py`).

---

## 9. Results index

| File | Contents |
|---|---|
| `results/figures/milestone0.png` | A/B/C bars, phase-wise gain panel, static-vs-trot observed-cavity slices |
| `results/figures/robustness.png` | amplitude, angular/vertical decomposition, difficulty, standoff, phase-bins |
| `results/figures/angular_study.png` | FOV sweep slide-proof margin + deep coverage; artifact-fixed difficulty |
| `results/figures/sparsity_study.png` | line-count sweep margin + coverage; fixed-vs-non-repetitive |
| `results/*_results.json` | machine-readable raw numbers for each study |

---

## 10. Honest verification status

- **Executed and passing here:** the entire pure-Python core — all 20 unit tests, and all
  four experiment scripts reproduce (numbers in `results/`).
- **Syntax-verified only:** the ROS2 nodes, launch file, and Isaac script `py_compile`
  cleanly but were not run (no ROS2/Isaac in the build sandbox). The deskew/phase/visibility
  logic they call is unit-tested in the core.
- **No fabricated or hand-tuned numbers.** Where a result is negative or conditional
  (the angular claim, the sparsity dependence) it is reported as such.
- **Open item before hardware:** measure the three Go2 sensor numbers in §8c and re-run
  the sparsity harness with the real beam pattern.

---

## 11. Dependencies

Core / experiments / tests: `numpy`, `scipy`, `matplotlib`, Python 3.10.
Phase 2 (separate machine): ROS2 **Humble** on Ubuntu 22.04 (`rclpy`, `sensor_msgs`,
`sensor_msgs_py`, `nav_msgs`, `geometry_msgs`, `std_srvs`, `tf2_ros`; `unitree_go` msgs
for the real-robot adapter), Isaac Sim / Isaac Lab on a version that officially supports
Humble, `unitreerobotics/unitree_rl_lab`. Deploy target Jetson Orin NX (the deskew hot
loop can move to C++/Open3D there; the algorithm is unchanged).
