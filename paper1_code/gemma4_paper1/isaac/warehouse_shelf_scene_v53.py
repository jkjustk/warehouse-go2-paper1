"""Gemma 4.0 Paper 1 -- Isaac Sim 5.1 warehouse-shelf scene, SCRIPTED Go2 trot.
v53: built-in supported config + programmatic attribute overrides (NO custom JSON/registry).
     Adds warm-up + attribute read-back + per-frame logging to debug RTX-LiDAR returns.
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
    ap.add_argument("--base-config", type=str, default="Example_Rotary")
    ap.add_argument("--channels", type=int, default=21)
    ap.add_argument("--az-cols", type=int, default=128)
    ap.add_argument("--vfov", type=float, default=40.0)
    ap.add_argument("--scan-hz", type=float, default=20.0)
    ap.add_argument("--near-m", type=float, default=0.1)
    ap.add_argument("--far-m", type=float, default=40.0)
    ap.add_argument("--warmup", type=int, default=40, help="render frames before readout (RTX warm-up)")
    ap.add_argument("--settle", type=int, default=2, help="render steps per pose before reading")
    ap.add_argument("--lidar-z", type=float, default=0.0, help="lidar mount height offset (m)")
    return ap.parse_args()


ARGS = parse_args()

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


def _dense_fan_attrs():
    n = int(ARGS.channels)
    half = float(ARGS.vfov) / 2.0
    elev = np.linspace(-half, half, n).round(4).tolist()
    report_hz = int(round(ARGS.scan_hz * ARGS.az_cols))
    attrs = {
        "omni:sensor:Core:scanType": "ROTARY",
        "omni:sensor:Core:rotationDirection": "CW",
        "omni:sensor:Core:rayType": "IDEALIZED",
        "omni:sensor:Core:intensityProcessing": "NORMALIZATION",
        "omni:sensor:Core:numberOfEmitters": n,
        "omni:sensor:Core:numberOfChannels": n,
        "omni:sensor:Core:maxReturns": 1,
        "omni:sensor:Core:scanRateBaseHz": float(ARGS.scan_hz),
        "omni:sensor:Core:reportRateBaseHz": report_hz,
        "omni:sensor:Core:nearRangeM": float(ARGS.near_m),
        "omni:sensor:Core:farRangeM": float(ARGS.far_m),
        "omni:sensor:Core:emitterState:s001:azimuthDeg": [0.0] * n,
        "omni:sensor:Core:emitterState:s001:elevationDeg": elev,
        "omni:sensor:Core:emitterState:s001:fireTimeNs": [i * 1000 for i in range(n)],
        "omni:sensor:Core:emitterState:s001:channelId": list(range(1, n + 1)),
        "omni:sensor:Core:emitterState:s001:distanceCorrectionM": [0.0] * n,
        "omni:sensor:Core:emitterState:s001:focalDistM": [0.0] * n,
        "omni:sensor:Core:emitterState:s001:focalSlope": [0.0] * n,
        "omni:sensor:Core:emitterState:s001:horOffsetM": [0.0] * n,
        "omni:sensor:Core:emitterState:s001:vertOffsetM": [0.0] * n,
        "omni:sensor:Core:emitterState:s001:reportRateDiv": [0.0] * n,
    }
    return attrs, n, report_hz


def _stage():
    import omni.usd
    return omni.usd.get_context().get_stage()


def _readback(lidar_path):
    if not lidar_path:
        log("READBACK: no lidar_path"); return
    try:
        p = _stage().GetPrimAtPath(lidar_path)
        if not p or not p.IsValid():
            log(f"READBACK: prim invalid at {lidar_path}"); return

        def g(k):
            a = p.GetAttribute(k)
            return a.Get() if (a and a.IsValid()) else None
        el = g("omni:sensor:Core:emitterState:s001:elevationDeg")
        try:
            ell, emin, emax = len(el), float(min(el)), float(max(el))
        except Exception:
            ell, emin, emax = el, None, None
        log(f"READBACK type={p.GetTypeName()} scanType={g('omni:sensor:Core:scanType')} "
            f"nCh={g('omni:sensor:Core:numberOfChannels')} nEm={g('omni:sensor:Core:numberOfEmitters')} "
            f"reportHz={g('omni:sensor:Core:reportRateBaseHz')} scanHz={g('omni:sensor:Core:scanRateBaseHz')} "
            f"maxRet={g('omni:sensor:Core:maxReturns')} elevN={ell} elevMin={emin} elevMax={emax}")
    except Exception as e:
        log(f"READBACK failed: {e}")


def _apply_attrs_to_prim(stage, lidar_path, attrs):
    prim = stage.GetPrimAtPath(lidar_path)
    if not prim or not prim.IsValid():
        log(f"  fallback: prim not found at {lidar_path}")
        return 0
    applied = 0
    for key, val in attrs.items():
        a = prim.GetAttribute(key)
        if a and a.IsValid():
            try:
                a.Set(val); applied += 1
            except Exception as e:
                log(f"  fallback set failed {key}: {e}")
    return applied


def create_rtx_lidar(mount_path: str):
    spec = LidarSpec()
    try:
        import omni.kit.commands
    except Exception as e:
        log(f"omni.kit.commands unavailable: {e}")
        return None, None
    lidar_path = mount_path + "/rtx_lidar"
    attrs, n, report_hz = _dense_fan_attrs()
    az_res = 360.0 / float(ARGS.az_cols)
    expected = n * int(ARGS.az_cols)
    try:
        _, sensor = omni.kit.commands.execute(
            "IsaacSensorCreateRtxLidar",
            path="/rtx_lidar", parent=mount_path, config=ARGS.base_config,
            translation=(0.0, 0.0, float(ARGS.lidar_z)),
            orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0), **attrs,
        )
        log(f"RTX-LiDAR created at {lidar_path} via '{ARGS.base_config}' + overrides: "
            f"{n} ch x {ARGS.az_cols} cols (~{az_res:.2f} deg az, {ARGS.vfov:.0f} deg vfov, "
            f"maxReturns=1) -> ~{expected} pts/scan; LidarSpec={spec.h_fov_deg}x{spec.v_fov_deg}")
        return sensor, lidar_path
    except Exception as e:
        log(f"override-kwargs create failed ({e}); retrying base config + USD .Set fallback")
    try:
        _, sensor = omni.kit.commands.execute(
            "IsaacSensorCreateRtxLidar",
            path="/rtx_lidar", parent=mount_path, config=ARGS.base_config,
            translation=(0.0, 0.0, float(ARGS.lidar_z)),
            orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0),
        )
    except Exception as e:
        log(f"IsaacSensorCreateRtxLidar('{ARGS.base_config}') failed: {e}")
        return None, None
    applied = _apply_attrs_to_prim(_stage(), lidar_path, attrs)
    log(f"RTX-LiDAR via '{ARGS.base_config}'; applied {applied}/{len(attrs)} overrides -> ~{expected} pts/scan")
    return sensor, lidar_path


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
        log(f"ROS2 lidar bridge graph built -> PointCloud2 on {topic} (frame {frame})")
        return True
    except Exception as e:
        log(f"ROS2 lidar bridge build failed: {e}")
        return False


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


def _read_pts(annot):
    try:
        data = annot.get_data()
        pts = data.get("data") if isinstance(data, dict) else None
        if pts is None:
            return 0
        arr = np.asarray(pts)
        return int(arr.reshape(-1, 3).shape[0]) if arr.size else 0
    except Exception:
        return 0


def main():
    enable_extension("isaacsim.core.nodes")
    world, scene = build_world()
    mount = spawn_go2(world)

    annot = None
    ros_ok = False
    lidar_path = None
    if ARGS.lidar or ARGS.ros:
        sensor, lidar_path = create_rtx_lidar(mount)
        if sensor is not None:
            if ARGS.ros:
                ros_ok = setup_ros2_lidar_bridge(lidar_path, ARGS.topic, ARGS.frame)
            if ARGS.lidar:
                annot = attach_annotator(sensor)

    world.reset()
    import omni.timeline
    omni.timeline.get_timeline_interface().play()
    log("timeline playing")

    poses = trot(GaitParams())

    # Warm-up: RTX-LiDAR is async and needs several rendered frames to build its
    # acceleration structure and start emitting returns. Hold pose 0 while warming.
    if (annot is not None) or ARGS.ros:
        set_mount_pose(world, mount, poses[0])
        for _w in range(ARGS.warmup):
            world.step(render=True)
        log(f"warm-up: stepped {ARGS.warmup} frames")
        _readback(lidar_path)
        if annot is not None:
            log(f"warm-up readout pts={_read_pts(annot)}")

    n = ARGS.frames
    log(f"replaying {n} poses; lidar_readout={'on' if annot else 'off'}; "
        f"ros_publish={'on' if ros_ok else 'off'}")

    total_pts = 0
    for k in range(n):
        pose = poses[k % len(poses)]
        set_mount_pose(world, mount, pose)
        for _s in range(max(1, ARGS.settle)):
            world.step(render=True)
        if annot is not None:
            npts = _read_pts(annot)
            total_pts += npts
            if k % 5 == 0:
                log(f"  frame {k:03d}  phi={pose.phi:5.2f}  z={pose.origin[2]:.3f}  pts={npts}")
        elif k % 10 == 0:
            log(f"  frame {k:03d}  phi={pose.phi:5.2f}  z={pose.origin[2]:.3f}")

    log(f"DONE: stepped {n} frames; lidar_readout_points={total_pts}; ros_publish={ros_ok}")
    log("PHASE_5B_OK" if ARGS.ros else "PHASE_5A_OK")
    sim_app.close()


if __name__ == "__main__":
    main()
