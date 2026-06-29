"""Gemma 4.0 Paper 1 -- Isaac Sim 5.1 warehouse-shelf scene with a SCRIPTED Go2 trot.

Scope-safe scripted-gait implementation. Instead of an RL trot policy (which needs
training-grade hardware), the Go2 base is driven KINEMATICALLY through the exact
`trot()` pose sequence the offline core uses (gait_visibility.trajectory.trot).
That reproduces the precise sensor multi-view motion the visibility field exploits,
keeps the sim consistent with the verified offline Milestone-0 results, and avoids
GPU-PhysX / RL entirely (the part that crashes on this hardware).

This file is incremental and testable in phases via flags:

  Phase 5a-core  (default):  boot Isaac Sim 5.1, build the shelf from
                             build_default_scene(), optionally spawn the Go2 USD,
                             and replay the trot poses kinematically. Proves the
                             scene + 5.1 API + gait motion run.
  Phase 5a-lidar (--lidar):  attach an RTX-LiDAR to the Go2 head (FOV from
                             LidarSpec) and read its point cloud back in Python
                             each frame, printing point counts. Proves ray-tracing.
  Phase 5b-ros   (--ros):    [next phase] wire the OmniGraph ROS2 bridge to publish
                             /utlidar/cloud_points, /odom, /high_state. Stubbed here.

Ported off the old `omni.isaac.core` (Isaac Sim 4.x) API to the `isaacsim.core.api`
namespace used by Isaac Sim 5.x. Exact RTX-LiDAR symbol paths are version-sensitive;
they are wrapped in try/except with clear logging so the first run guides any fixes.

Run (Windows, from the Isaac Sim python):
    C:\\isaacsim\\python.bat <this file> --headless --frames 40
    C:\\isaacsim\\python.bat <this file> --headless --frames 40 --lidar
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Make the ROS-free core importable (this file lives in <repo>/isaac/).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gait_visibility.scene import build_default_scene          # noqa: E402
from gait_visibility.trajectory import trot, GaitParams        # noqa: E402
from gait_visibility.sensor import LidarSpec                   # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int, default=40,
                    help="number of trot poses to replay (one full pass = 40)")
    ap.add_argument("--lidar", action="store_true",
                    help="attach RTX-LiDAR and read its point cloud in Python")
    ap.add_argument("--no-go2", action="store_true",
                    help="skip the Go2 USD; mount the LiDAR on a bare xform")
    ap.add_argument("--ros", action="store_true",
                    help="[Phase 5b] enable the OmniGraph ROS2 bridge (not yet wired)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


ARGS = parse_args()

# ---------------------------------------------------------------------------
# 1) Boot Isaac Sim FIRST -- must precede any omni.* / isaacsim.* app import.
# ---------------------------------------------------------------------------
from isaacsim import SimulationApp  # noqa: E402

sim_app = SimulationApp({"headless": ARGS.headless})

# Imports that require the running app (Isaac Sim 5.x namespaces).
import carb  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import FixedCuboid  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402

try:
    from isaacsim.core.utils.prims import set_prim_attribute_value  # noqa: E402
except Exception:  # pragma: no cover
    set_prim_attribute_value = None

try:
    # Cloud/local asset root resolver (5.x).
    from isaacsim.storage.native import get_assets_root_path  # noqa: E402
except Exception:  # pragma: no cover
    try:
        from isaacsim.core.utils.nucleus import get_assets_root_path  # noqa: E402
    except Exception:
        get_assets_root_path = None


def log(msg: str):
    carb.log_warn(f"[paper1-scene] {msg}")
    print(f"[paper1-scene] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 2) World + shelf geometry (built from the SAME boxes as the offline core).
# ---------------------------------------------------------------------------
def build_world():
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    scene = build_default_scene()
    rng = np.random.default_rng(ARGS.seed)
    n = 0
    for i, box in enumerate(scene.solids):
        lo, hi = box.as_arrays()
        center = 0.5 * (lo + hi)
        scale = (hi - lo)
        FixedCuboid(
            prim_path=f"/World/shelf/box_{i}_{box.label or 'solid'}",
            position=center.tolist(),
            scale=scale.tolist(),
        )
        n += 1
    log(f"shelf built: {n} boxes from build_default_scene()")
    return world, scene


# ---------------------------------------------------------------------------
# 3) Go2 (kinematic) + LiDAR mount. The Go2 USD is visual only; the head xform
#    carries the LiDAR and is what we move along the trot trajectory.
# ---------------------------------------------------------------------------
GO2_BASE = "/World/Go2"
LIDAR_MOUNT = "/World/Go2/base/head"   # where the LiDAR sits when Go2 present
LIDAR_MOUNT_BARE = "/World/lidar_mount"  # when --no-go2


def spawn_go2(world):
    if ARGS.no_go2 or get_assets_root_path is None:
        # bare xform mount (still gives the exact sensor trajectory)
        from pxr import UsdGeom as _U
        stage = world.scene.stage if hasattr(world.scene, "stage") else None
        UsdGeom.Xform.Define(world.stage, LIDAR_MOUNT_BARE)
        log("no Go2 USD -> using bare xform mount")
        return LIDAR_MOUNT_BARE

    assets_root = get_assets_root_path()
    # Go2 USD path has shifted across Isaac Sim releases; try the known candidates.
    candidates = [
        "/Isaac/Robots/Unitree/Go2/go2.usd",
        "/Isaac/Robots/Unitree/Go2/go2.usda",
        "/Isaac/Robots/Unitree/Go2/Go2/go2.usd",
    ]
    for rel in candidates:
        usd = assets_root + rel
        try:
            add_reference_to_stage(usd, GO2_BASE)
            log(f"Go2 USD referenced from: {usd}")
            return GO2_BASE
        except Exception as e:  # pragma: no cover
            log(f"  Go2 candidate failed ({rel}): {e}")
    log("all Go2 USD candidates failed -> falling back to bare xform mount")
    UsdGeom.Xform.Define(world.stage, LIDAR_MOUNT_BARE)
    return LIDAR_MOUNT_BARE


# ---------------------------------------------------------------------------
# 4) RTX-LiDAR (Phase 5a-lidar). FOV matched to LidarSpec (90 H x 40 V).
#    Returns (annotator, render_product) or (None, None) on failure.
# ---------------------------------------------------------------------------
def attach_rtx_lidar(mount_path: str):
    spec = LidarSpec()
    try:
        import omni.kit.commands
        import omni.replicator.core as rep
    except Exception as e:
        log(f"RTX-LiDAR deps unavailable: {e}")
        return None, None

    lidar_path = mount_path + "/rtx_lidar"
    try:
        _, sensor = omni.kit.commands.execute(
            "IsaacSensorCreateRtxLidar",
            path="/rtx_lidar",
            parent=mount_path,
            config="Example_Rotary",
            translation=(0.0, 0.0, 0.0),
            orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0),
        )
        log(f"RTX-LiDAR created at {lidar_path} (config=Example_Rotary, "
            f"target FOV {spec.h_fov_deg}x{spec.v_fov_deg})")
    except Exception as e:
        log(f"IsaacSensorCreateRtxLidar failed: {e}")
        return None, None

    try:
        rp = rep.create.render_product(sensor.GetPath(), [1, 1], name="paper1_lidar_rp")
        annot = rep.AnnotatorRegistry.get_annotator(
            "IsaacCreateRTXLidarScanBuffer")
        annot.attach([rp])
        log("RTX-LiDAR point-cloud annotator attached")
        return annot, rp
    except Exception as e:
        log(f"annotator attach failed: {e}")
        return None, None


# ---------------------------------------------------------------------------
# 5) Kinematic trot replay. Drive the mount xform through the offline trot poses.
# ---------------------------------------------------------------------------
def _R_to_quat(R: np.ndarray):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    return np.array([w, x, y, z])


def set_mount_pose(world, mount_path: str, pose):
    stage = world.stage
    prim = stage.GetPrimAtPath(mount_path)
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    t_op = xform.AddTranslateOp()
    t_op.Set(Gf.Vec3d(*[float(v) for v in pose.origin]))
    q = _R_to_quat(pose.R)
    o_op = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    o_op.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))


# --------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    if ARGS.ros:
        log("--ros requested but Phase 5b (OmniGraph ROS2 bridge) is not wired yet; "
            "continuing without ROS2.")

    enable_extension("isaacsim.core.nodes")
    world, scene = build_world()
    mount = spawn_go2(world)

    annot = rp = None
    if ARGS.lidar:
        annot, rp = attach_rtx_lidar(mount)

    world.reset()

    poses = trot(GaitParams())
    n = min(ARGS.frames, len(poses))
    log(f"replaying {n} trot poses (kinematic gait); lidar={'on' if annot else 'off'}")

    total_pts = 0
    for k in range(n):
        pose = poses[k]
        set_mount_pose(world, mount, pose)
        world.step(render=True)
        if annot is not None:
            try:
                data = annot.get_data()
                pts = data.get("data") if isinstance(data, dict) else None
                npts = 0 if pts is None else int(np.asarray(pts).reshape(-1, 3).shape[0]) \
                    if np.asarray(pts).size else 0
                total_pts += npts
                if k % 5 == 0:
                    log(f"  frame {k:02d}  phi={pose.phi:5.2f}  "
                        f"z={pose.origin[2]:.3f}  lidar_pts={npts}")
            except Exception as e:
                log(f"  frame {k:02d} annotator read failed: {e}")
        else:
            if k % 5 == 0:
                log(f"  frame {k:02d}  phi={pose.phi:5.2f}  z={pose.origin[2]:.3f}")

    log(f"DONE: replayed {n} poses; cumulative lidar points={total_pts}")
    log("PHASE_5A_OK")
    sim_app.close()


if __name__ == "__main__":
    main()



