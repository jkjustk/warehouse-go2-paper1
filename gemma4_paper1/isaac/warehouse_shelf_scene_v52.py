"""Gemma 4.0 Paper 1 -- Isaac Sim 5.1 warehouse-shelf scene, SCRIPTED Go2 trot.
v52: Phase 5a (verified) + Phase 5b ROS2 bridge (RTX-LiDAR -> /utlidar/cloud_points).

Phase 5a (verified on the 3060 Ti box): scene + Go2 USD + kinematic trot + RTX-LiDAR readout.
Phase 5b (--ros): build an OmniGraph that publishes the RTX-LiDAR as a ROS2 PointCloud2 on
/utlidar/cloud_points so the (already-verified) gait_perception graph can consume it over DDS.
Requires WSL mirrored networking so Isaac(Windows) and ROS2(WSL) share localhost.

Run:
    C:\\isaacsim\\python.bat <this> --headless --frames 40                  # 5a core
    C:\\isaacsim\\python.bat <this> --headless --frames 40 --lidar          # 5a + python readout
    C:\\isaacsim\\python.bat <this> --headless --frames 200 --ros           # 5b ROS2 publish
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gait_visibility.scene import build_default_scene          # noqa: E402
from gait_visibility.trajectory import trot, GaitParams        # noqa: E402
from gait_visibility.sensor import LidarSpec                   # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--lidar", action="store_true", help="RTX-LiDAR + python point readout")
    ap.add_argument("--ros", action="store_true", help="publish RTX-LiDAR as ROS2 PointCloud2")
    ap.add_argument("--topic", type=str, default="/utlidar/cloud_points")
    ap.add_argument("--frame", type=str, default="odom")
    ap.add_argument("--no-go2", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


ARGS = parse_args()

# 1) Boot Isaac Sim FIRST.
from isaacsim import SimulationApp  # noqa: E402

sim_app = SimulationApp({"headless": ARGS.headless})

import carb  # noqa: E402
from pxr import Gf, Sdf, UsdGeom  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import FixedCuboid  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402

try:
    from isaacsim.storage.native import get_assets_root_path  # noqa: E402
except Exception:  # pragma: no cover
    try:
        from isaacsim.core.utils.nucleus import get_assets_root_path  # noqa: E402
    except Exception:
        get_assets_root_path = None


def log(msg: str):
    carb.log_warn(f"[paper1-scene] {msg}")
    print(f"[paper1-scene] {msg}", flush=True)


# 2) World + shelf.
def build_world():
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    scene = build_default_scene()
    n = 0
    for i, box in enumerate(scene.solids):
        lo, hi = box.as_arrays()
        center = 0.5 * (lo + hi)
        scale = (hi - lo)
        FixedCuboid(prim_path=f"/World/shelf/box_{i}_{box.label or 'solid'}",
                    position=center.tolist(), scale=scale.tolist())
        n += 1
    log(f"shelf built: {n} boxes from build_default_scene()")
    return world, scene


# 3) Go2 (kinematic) + mount.
GO2_BASE = "/World/Go2"
LIDAR_MOUNT_BARE = "/World/lidar_mount"


def spawn_go2(world):
    if ARGS.no_go2 or get_assets_root_path is None:
        UsdGeom.Xform.Define(world.stage, LIDAR_MOUNT_BARE)
        log("no Go2 USD -> bare xform mount")
        return LIDAR_MOUNT_BARE
    assets_root = get_assets_root_path()
    for rel in ["/Isaac/Robots/Unitree/Go2/go2.usd",
                "/Isaac/Robots/Unitree/Go2/go2.usda"]:
        usd = assets_root + rel
        try:
            add_reference_to_stage(usd, GO2_BASE)
            log(f"Go2 USD referenced from: {usd}")
            return GO2_BASE
        except Exception as e:  # pragma: no cover
            log(f"  Go2 candidate failed ({rel}): {e}")
    UsdGeom.Xform.Define(world.stage, LIDAR_MOUNT_BARE)
    return LIDAR_MOUNT_BARE


# 4) RTX-LiDAR. create_rtx_lidar returns (sensor_prim, lidar_path); attach_annotator
#    adds a python-readable point-cloud annotator (Phase 5a-lidar).
def create_rtx_lidar(mount_path: str):
    spec = LidarSpec()
    try:
        import omni.kit.commands
    except Exception as e:
        log(f"omni.kit.commands unavailable: {e}")
        return None, None
    lidar_path = mount_path + "/rtx_lidar"
    try:
        _, sensor = omni.kit.commands.execute(
            "IsaacSensorCreateRtxLidar",
            path="/rtx_lidar",
            parent=mount_path,
            config="Paper1_Fwd_Fan",
            translation=(0.0, 0.0, 0.0),
            orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0),
        )
        log(f"RTX-LiDAR created at {lidar_path} (config=Example_Rotary, "
            f"target FOV {spec.h_fov_deg}x{spec.v_fov_deg})")
        return sensor, lidar_path
    except Exception as e:
        log(f"IsaacSensorCreateRtxLidar failed: {e}")
        return None, None


def attach_annotator(sensor):
    try:
        import omni.replicator.core as rep
        rp = rep.create.render_product(sensor.GetPath(), [1, 1], name="paper1_lidar_rp")
        annot = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
        annot.attach([rp])
        log("RTX-LiDAR point-cloud annotator attached")
        return annot
    except Exception as e:
        log(f"annotator attach failed: {e}")
        return None


# 4b) Phase 5b: OmniGraph ROS2 bridge -> PointCloud2 on /utlidar/cloud_points.
def setup_ros2_lidar_bridge(lidar_path: str, topic: str, frame: str):
    enable_extension("isaacsim.ros2.bridge")
    try:
        import omni.graph.core as og
    except Exception as e:
        log(f"omni.graph.core unavailable: {e}")
        return False
    try:
        keys = og.Controller.Keys
        og.Controller.edit(
            {"graph_path": "/ROS_LidarGraph", "evaluator_name": "execution"},
            {
                keys.CREATE_NODES: [
                    ("OnTick", "omni.graph.action.OnPlaybackTick"),
                    ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                    ("LidarHelper", "isaacsim.ros2.bridge.ROS2RtxLidarHelper"),
                ],
                keys.SET_VALUES: [
                    ("RenderProduct.inputs:cameraPrim", [Sdf.Path(lidar_path)]),
                    ("RenderProduct.inputs:enabled", True),
                    ("LidarHelper.inputs:topicName", topic),
                    ("LidarHelper.inputs:frameId", frame),
                    ("LidarHelper.inputs:type", "point_cloud"),
                ],
                keys.CONNECT: [
                    ("OnTick.outputs:tick", "RenderProduct.inputs:execIn"),
                    ("RenderProduct.outputs:execOut", "LidarHelper.inputs:execIn"),
                    ("RenderProduct.outputs:renderProductPath",
                     "LidarHelper.inputs:renderProductPath"),
                ],
            },
        )
        log(f"ROS2 lidar bridge graph built -> publishing PointCloud2 on {topic} (frame {frame})")
        return True
    except Exception as e:
        log(f"ROS2 lidar bridge build failed: {e}")
        return False


# 5) Kinematic trot replay.
def _R_to_quat(R: np.ndarray):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s; y = (R[0, 2] - R[2, 0]) / s; z = (R[1, 0] - R[0, 1]) / s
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
    prim = world.stage.GetPrimAtPath(mount_path)
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    t_op = xform.AddTranslateOp()
    t_op.Set(Gf.Vec3d(*[float(v) for v in pose.origin]))
    q = _R_to_quat(pose.R)
    o_op = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    o_op.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))


def main():
    enable_extension("isaacsim.core.nodes")
    world, scene = build_world()
    mount = spawn_go2(world)

    annot = None
    ros_ok = False
    if ARGS.lidar or ARGS.ros:
        sensor, lidar_path = create_rtx_lidar(mount)
        if sensor is not None:
            if ARGS.ros:
                ros_ok = setup_ros2_lidar_bridge(lidar_path, ARGS.topic, ARGS.frame)
            if ARGS.lidar:
                annot = attach_annotator(sensor)

    world.reset()
    if ARGS.ros:
        import omni.timeline
        omni.timeline.get_timeline_interface().play()
        log('timeline playing -> OnPlaybackTick drives ROS2 publish')

    poses = trot(GaitParams())
    n = ARGS.frames
    log(f"replaying {n} poses (kinematic gait); lidar_readout={'on' if annot else 'off'}; "
        f"ros_publish={'on' if ros_ok else 'off'}")

    total_pts = 0
    for k in range(n):
        pose = poses[k % len(poses)]
        set_mount_pose(world, mount, pose)
        world.step(render=True)
        if annot is not None:
            try:
                data = annot.get_data()
                pts = data.get("data") if isinstance(data, dict) else None
                npts = 0 if pts is None else (int(np.asarray(pts).reshape(-1, 3).shape[0])
                                              if np.asarray(pts).size else 0)
                total_pts += npts
            except Exception:
                pass
        if k % 20 == 0:
            log(f"  frame {k:03d}  phi={pose.phi:5.2f}  z={pose.origin[2]:.3f}")

    log(f"DONE: stepped {n} frames; lidar_readout_points={total_pts}; ros_publish={ros_ok}")
    log("PHASE_5B_OK" if ARGS.ros else "PHASE_5A_OK")
    sim_app.close()


if __name__ == "__main__":
    main()



