# Paper 1 — Session 4 handoff (rotation-rate replicates + variance) — 2026-06-20
Hand this to a fresh Cowork session to continue with zero prior context.

## 0. TL;DR — where we are
- **Rig is WORKING again.** After tonight's marathon, the live `source:=isaac` pipeline reproduces and
  exceeds the paper's coverage. Root causes of the earlier total failure were **environmental**, now fixed.
- **NEW, IMPORTANT FINDING: run-to-run variance is large.** Two *identical* 200 Hz runs gave
  deep = 0.580 and deep = 0.701 (swing ≈ 0.12); hidden moved the opposite way (0.840 → 0.752).
  → **Single-run numbers are not trustworthy. Everything must be replicated (n≥3–5) and reported as mean ± std.**
- **GOAL THIS SESSION:** run **20 Hz ×(3–5)** and **200 Hz ×(3–5)**, fresh graph each time, record the
  converged triplet, compute mean ± std, and decide whether deep(200 Hz) > deep(20 Hz) *beyond the noise*.
- **What's robust regardless of variance:** `deep < cavity` in EVERY run → the paper's finding
  (spinning-sensor phase starvation in the deepest pockets) holds qualitatively.

## 1. HARD environment requirements (do NOT skip — these cost hours tonight)
- **NVIDIA driver MUST be 591.86** (Isaac Sim 5.1-supported range). The latest **610.62 CRASHES** the RTX
  renderer (`Windows fatal exception: access violation` in `rtx.scenedb.plugin.dll`). `nvidia-smi` working
  does NOT mean Vulkan works. If the driver ever updates, roll back (Device Manager → Display adapters →
  RTX 3060 Ti → Driver → Roll Back) or DDU + clean-install 591.86. Confirm with `nvidia-smi`.
- **Tailscale must be OFF** during runs (tray → ^ → right-click → Exit). It auto-starts on boot. In WSL
  mirrored networking it mirrors into the VM (eth0 100.x) and interferes with the localhost DDS discovery
  the Fast-DDS profile relies on. Re-enable when done.
- **Isaac Sim 5.1** is the validated version — do NOT "upgrade Isaac to support the new driver"; no Isaac
  build supports 610.62, and upgrading risks breaking the hard-won RTX-LiDAR config. Fix the driver instead.

## 2. Per-run protocol (CRITICAL — this is how to get clean, comparable numbers)
1. **Clean the environment** (every couple runs, and any time coverage reads a flat 0.000):
   PowerShell → `Get-Process kit,python -EA SilentlyContinue | ? { $_.Path -like 'C:\isaacsim\*' } | Stop-Process -Force; wsl --shutdown`
2. **Start the GRAPH first** (recipe §4). Wait for `deskew_node up` + `visibility_field_node: ROI …` +
   `metrics_node up`. The `high_state_adapter … No module named 'unitree_go' … process has died` block is
   EXPECTED and harmless (Isaac feeds /imu+/odom directly; the adapter is bypassed by design).
3. **Start the PUBLISHER second** (recipe §4) with the desired `--scan-hz`.
4. **FRESH GRAPH FOR EVERY RUN.** The visibility field *accumulates*; if you reuse a graph the next run
   starts from the previous coverage. Ctrl+C the graph and restart it (or full `wsl --shutdown`) between runs.
5. **Read coverage in the GRAPH window** (`metrics_node` `[coverage]` line, ~0.5 Hz), NOT the publisher
   window. Let it **plateau** (hold steady ~30 s) before recording — numbers climb with integration and
   only the plateau counts.
6. Record `cavity / deep / hidden_recall`. Repeat.

## 3. Working data so far (all metrics vs ground truth cavity=18164 deep=7694 hidden=520)
| Condition | cavity | deep | hidden | notes |
|---|---|---|---|---|
| Paper table (offline trot) | 0.710 | 0.713 | 0.496 | offline Milestone-0 baseline |
| Paper table (live, as written) | 0.679 | 0.450 | 0.644 | **likely a pre-convergence snapshot** — see below |
| 20 Hz, 6000 fr (tonight) | 0.745 | 0.537 | 0.790 | converged plateau, single run |
| 200 Hz, 6000 fr — run A | 0.766 | 0.580 | 0.840 | converged |
| 200 Hz, 6000 fr — run B | 0.852 | 0.701 | 0.752 | converged — **deep +0.12 vs run A = variance** |
| 5 Hz / 10 Hz | 0.000 | 0.000 | 0.000 | **pipeline breaks** (see §5) — NOT data |

- During the 20 Hz run, coverage passed through ≈ 0.672 / 0.438 / **0.644** mid-climb (hidden hit the
  paper's 0.644 exactly) before plateauing higher at 6000 frames → the paper's "converged and stable at
  0.450" line was almost certainly read **before** true convergence. Flag for the paper.

## 4. Working recipes (verified 2026-06-20 on driver 591.86, Tailscale off)
### Graph (WSL — start FIRST)
```
wsl.exe -d Ubuntu-22.04 bash -lic 'source /opt/ros/humble/setup.bash; source ~/gait_paper1/ros2_ws/install/setup.bash; export RMW_IMPLEMENTATION=rmw_fastrtps_cpp; export FASTRTPS_DEFAULT_PROFILES_FILE=/mnt/c/isaacsim_dl/fastdds_udp.xml; python3 ~/gait_paper1/isaac/shelf_ground_truth_publisher.py & sleep 3; ros2 launch gait_perception pipeline.launch.py source:=isaac enable_metrics:=true'
```
### Publisher v54 (PowerShell — start SECOND). Change `--scan-hz` per condition (20 or 200).
```
$lib="C:\isaacsim\exts\isaacsim.ros2.bridge\humble\lib"; $env:PATH="$lib;"+$env:PATH; $env:ROS_DISTRO="humble"; $env:RMW_IMPLEMENTATION="rmw_fastrtps_cpp"; $env:FASTRTPS_DEFAULT_PROFILES_FILE="C:\isaacsim_dl\fastdds_udp.xml"; C:\isaacsim\python.bat C:\Users\night\Downloads\gait_paper1\gemma4_paper1\isaac\warehouse_shelf_scene_v54.py --headless --frames 6000 --ros --no-go2 --scan-hz 20
```
Healthy publisher boot: GPU header `Driver Version: 591.86 | Graphics API: Vulkan`, RTX 3060 Ti Active:Yes,
**no access violation**, then `warm-up: stepped 40 frames` → `replaying 6000 poses; ros_publish=on; state_pub=on`.

## 5. Hard-won gotchas (do NOT relearn — each cost real time tonight)
- **`--scan-hz` < 20 → flat 0.000.** Slow rotation makes each sweep span too long; the per-point deskew
  rejects it (motion-comp window exceeded). Confirmed via control: on ONE graph, 5 Hz = 0.000 then
  200 Hz = climbing. So the slow end is unusable here — methods footnote, not a data point. Use ≥ 20 Hz.
- **Flat 0.000 on all metrics = environment wedged**, not the script. Fix = `wsl --shutdown` (+ kill
  kit/python); if that fails, full Windows reboot. (Tonight needed a full reboot once to clear it.)
- **Ground-truth print mismatch is BENIGN:** the standalone publisher prints `18486/8016/520` but
  `metrics_node` uses `18164/7694/520` every run (= the paper's denominators). Not a zombie; ignore it.
- **Big run-to-run variance** in deep & hidden (knife-edge timing sensitivity, not seeded). → replicate.
- `high_state_adapter` `unitree_go` death = by design (we bypass it). NOT the bug.
- `lidar_readout_points=0` in `--ros` mode = expected (the bridge publishes, not the python readout).
- **Do NOT** apply the "sim-time stamp" or "finite-diff IMU dynamics" edits (the v55 changes / "two hidden
  killers"). Both were empirically falsified earlier (→ 0.000). The RTX bridge uses WALL-CLOCK stamps and
  v54 is already aligned. The 0.000s were always wire/GPU/env problems, never the script.
- **Do NOT** edit `C:\isaacsim_dl\fastdds_udp.xml` — it's correct (localhost-unicast UDPv4,
  `useBuiltinTransports=false`, `maxMessageSize=1400`).
- **Do NOT** add `$HOME/gait_paper1` to PYTHONPATH in the WSL graph shell — it clobbers the ROS python path.
- `ros2 topic list` / `node list` need `--no-daemon` in WSL mirrored mode; `ros2 topic hz` does NOT accept it.

## 6. The experiment to run THIS session
Fill this table — **fresh graph every run, `wsl --shutdown` every couple runs, let coverage plateau, record.**
Keep `--frames 6000` fixed; only `--scan-hz` changes.

| Run | scan-hz | cavity | deep | hidden |
|---|---|---|---|---|
| 1 | 20 | | | |
| 2 | 20 | | | |
| 3 | 20 | | | |
| 4 | 20 | | | |
| 5 | 20 | | | |
| 6 | 200 | | | |
| 7 | 200 | | | |
| 8 | 200 | | | |
| 9 | 200 | | | |
| 10 | 200 | | | |

Then compute **mean ± std** for deep (and cavity, hidden) at each scan-hz. Decision:
- If `mean(deep@200) − mean(deep@20) > ~2× the pooled std` → the rotation-rate effect is real → report it
  as evidence of phase starvation (deep recovers as the spinning bottleneck is relieved).
- If the means overlap within noise → report deep as `mean ± std` and DON'T claim a rotation trend.
Either way, also report the **headline live table as mean ± std over the 20 Hz runs** (replaces the
single-run 0.679/0.450/0.644, and fixes the "converged and stable" wording).

## 7. Paper to-do (carried over, independent of the rig)
- Update Table II to **mean ± std** (n≥3) once replicates are in; fix "converged and remained stable at
  0.450" (it was a pre-convergence snapshot; true 20 Hz plateau ≈ 0.537, with wide variance).
- Reconcile **channel count**: live config is 21 ch; theory section references ~16-ch sparse-line. Add a
  sentence distinguishing the analytic sparse config from the validation sensor.
- Confirm **Isaac Sim version = 5.1** in the text (verified in logs: `isaacsim.exp.base-5.1.0`).
- Keep the deep<cavity narrative (phase starvation); it's robust across all runs.
- Add the rotation-rate sweep as a supporting result IF it clears the noise bar (§6).

## 8. File inventory & paths
| File | What |
|---|---|
| `gemma4_paper1/isaac/warehouse_shelf_scene_v54.py` | **Known-good** scene/publisher. LiDAR config in `_dense_fan_attrs()`; `--scan-hz` = rotation rate; `scanType` hardcoded `ROTARY`. |
| `gemma4_paper1/isaac/warehouse_shelf_scene_v55.py` | Rejected (sim-time + IMU dynamics). Do NOT use. |
| `isaac/shelf_ground_truth_publisher.py` (WSL `~/gait_paper1/isaac/`) | Standalone ground-truth node the graph backgrounds. |
| `Paper1_LiveValidation_Methods_Results.docx` | Paper Methods+Results (currently single-run table). |
| `Paper1_Live_Restart_CheatSheet.md` | Driver-fix + restart cheat-sheet from tonight. |
| `RoboDog_Paper1_Session4_Handoff.md` | THIS file. |
Paths: scene scripts in `C:\Users\night\Downloads\gait_paper1\gemma4_paper1\isaac\`. ROS workspace in WSL
`~/gait_paper1/ros2_ws`. DDS profile `C:\isaacsim_dl\fastdds_udp.xml`. Use the LEFT Samsung monitor.

## 9. One-line status for the next session
"Rig works on driver 591.86 + Tailscale off. Live coverage plateaus HIGHER than the paper and has large
run-to-run variance (200 Hz deep = 0.58 and 0.70 on identical runs). Run 20 Hz ×3–5 and 200 Hz ×3–5
(fresh graph each, wsl --shutdown between), report mean ± std, decide if the rotation effect clears the
noise. deep<cavity holds in every run. scan-hz<20 breaks the pipeline; don't touch v55/sim-time/the DDS XML."
