"""Gemma 4.0 Paper 1 -- Isaac Sim 5.1 warehouse-shelf scene, SCRIPTED Go2 trot.
v55 = v54 + deep-recovery fixes: per-tick state publish, sim-time stamps, finite-diff IMU dynamics.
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
    ap.add_argument("--frames", type=int, default=160)
    ap.add_argument("--lidar", action="store_true")
    ap.add_argument("--ros", action="store_true", help="publish RTX-LiDAR + /odom + /imu over ROS2")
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
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--settle", type=int, default=1)
    ap.add_argument("--lidar-z", type=float, default=0.0)
    ap.add_argument("--stamp", type=str, default="sim", choices=["sim", "wall"])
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


def create_rtx_lidar(mount_path: str):
    spec = LidarSpec()
    try:
        import omni.kit.commands
    except Exception as e:
        log(f"omni.kit.commands unavailable: {e}")
        return None, None
    lidar_path = mount_path + "/rtx_lidar"
    attrs, n, report_hz = _dense_fan_attrs()
    expected = n * int(ARGS.az_cols)
    try:
        _, sensor = omni.kit.commands.execute(
            "IsaacSensorCreateRtxLidar",
            path="/rtx_lidar", parent=mount_path, config=ARGS.base_config,
            translation=(0.0, 0.0, float(ARGS.lidar_z)),
            orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0), **attrs,
        )
        log(f"RTX-LiDAR at {lidar_path} via '{ARGS.base_config}' + overrides: "
            f"{n} ch x {ARGS.az_cols} cols -> ~{expected} pts/scan; "
            f"LidarSpec={spec.h_fov_deg}x{spec.v_fov_deg}")
        return sensor, lidar_path
    except Exception as e:
        log(f"override-kwargs create failed ({e}); retrying base config only")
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
        log(f"ROS2 lidar bridge -> PointCloud2 on {topic} (frame {frame})")
        return True
    except Exception as e:
        log(f"ROS2 lidar bridge build failed: {e}")
        return False


def setup_state_publishers():
    try:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu
    except Exception as e:
        log(f"state pubs: import failed ({e}); /odom + /imu NOT published")
        return None
    try:
        if not rclpy.ok():
            rclpy.init()
        node = rclpy.create_node("paper1_state_pub")
        pub_odom = node.create_publisher(Odometry, "/odom", qos_profile_sensor_data)
        pub_imu = node.create_publisher(Imu, "/imu/data", qos_profile_sensor_data)
    except Exception as e:
        log(f"state pubs: setup failed ({e}); /odom + /imu NOT published")
        return None
    log(f"state pubs: /odom + /imu/data per-tick, stamp={ARGS.stamp}, finite-diff dynamics")
    return {"node": node, "odom": pub_odom, "imu": pub_imu,
            "Odometry": Odometry, "Imu": Imu, "prev": None}


def _quat_mul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _ang_vel_from_quat(q0, q1, dt):
    q0c = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
    qr = _quat_mul(q1, q0c)
    if qr[0] < 0.0:
        qr = -qr
    return 2.0 * qr[1:4] / dt


def publish_state(state, pose, sim_time_sec):
    if state is None:
        return
    node = state["node"]
    from rclpy.time import Time
    if ARGS.stamp == "sim":
        sec = int(sim_time_sec)
        nsec = int(round((sim_time_sec - sec) * 1e9))
        if nsec >= 1000000000:
            sec += 1; nsec -= 1000000000
        stamp = Time(seconds=sec, nanoseconds=nsec).to_msg()
    else:
        stamp = node.get_clock().now().to_msg()

    q = _R_to_quat(pose.R)
    pos = np.array([float(pose.origin[0]), float(pose.origin[1]), float(pose.origin[2])])

    ang_vel = np.zeros(3)
    vel = np.zeros(3)
    lin_acc = np.array([0.0, 0.0, 9.81])
    prev = state.get("prev")
    if prev is not None:
        dt = sim_time_sec - prev["t"]
        if dt < 1e-4:
            dt = 1e-4
        ang_vel = _ang_vel_from_quat(prev["q"], q, dt)
        vel = (pos - prev["pos"]) / dt
        lin_acc = (vel - prev["vel"]) / dt + np.array([0.0, 0.0, 9.81])
    state["prev"] = {"t": sim_time_sec, "q": q, "pos": pos, "vel": vel}

    od = state["Odometry"]()
    od.header.stamp = stamp
    od.header.frame_id = "odom"
    od.child_frame_id = "base_link"
    od.pose.pose.position.x = float(pos[0])
    od.pose.pose.position.y = float(pos[1])
    od.pose.pose.position.z = float(pos[2])
    od.pose.pose.orientation.w = float(q[0])
    od.pose.pose.orientation.x = float(q[1])
    od.pose.pose.orientation.y = float(q[2])
    od.pose.pose.orientation.z = float(q[3])
    od.twist.twist.linear.x = float(vel[0])
    od.twist.twist.linear.y = float(vel[1])
    od.twist.twist.linear.z = float(vel[2])
    od.twist.twist.angular.x = float(ang_vel[0])
    od.twist.twist.angular.y = float(ang_vel[1])
    od.twist.twist.angular.z = float(ang_vel[2])
    state["odom"].publish(od)

    im = state["Imu"]()
    im.header.stamp = stamp
    im.header.frame_id = "imu_link"
    im.orientation.w = float(q[0])
    im.orientation.x = float(q[1])
    im.orientation.y = float(q[2])
    im.orientation.z = float(q[3])
    im.angular_velocity.x = float(ang_vel[0])
    im.angular_velocity.y = float(ang_vel[1])
    im.angular_velocity.z = float(ang_vel[2])
    im.linear_acceleration.x = float(lin_acc[0])
    im.linear_acceleration.y = float(lin_acc[1])
    im.linear_acceleration.z = float(lin_acc[2])
    state["imu"].publish(im)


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
    state = None
    if ARGS.lidar or ARGS.ros:
        sensor, lidar_path = create_rtx_lidar(mount)
        if sensor is not None:
            if ARGS.ros:
                ros_ok = setup_ros2_lidar_bridge(lidar_path, ARGS.topic, ARGS.frame)
            if ARGS.lidar:
                annot = attach_annotator(sensor)

    world.reset()
    import omni.timeline
    tl = omni.timeline.get_timeline_interface()
    tl.play()
    log("timeline playing")

    if ARGS.ros:
        state = setup_state_publishers()

    poses = trot(GaitParams())

    if (annot is not None) or ARGS.ros:
        set_mount_pose(world, mount, poses[0])
        for _w in range(ARGS.warmup):
            world.step(render=True)
        log(f"warm-up: stepped {ARGS.warmup} frames")
        if annot is not None:
            log(f"warm-up readout pts={_read_pts(annot)}")

    n = ARGS.frames
    log(f"replaying {n} poses; settle={ARGS.settle}; ros_publish={'on' if ros_ok else 'off'}; "
        f"state_pub={'on' if state else 'off'} (per-tick, stamp={ARGS.stamp})")

    total_pts = 0
    for k in range(n):
        pose = poses[k % len(poses)]
        set_mount_pose(world, mount, pose)
        for _s in range(max(1, ARGS.settle)):
            world.step(render=True)
            if state is not None:
                publish_state(state, pose, tl.get_current_time())
        if annot is not None:
            npts = _read_pts(annot)
            total_pts += npts
            if k % 5 == 0:
                log(f"  frame {k:03d}  phi={pose.phi:5.2f}  z={pose.origin[2]:.3f}  pts={npts}")
        elif k % 25 == 0:
            log(f"  frame {k:04d}  phi={pose.phi:5.2f}  z={pose.origin[2]:.3f}  t={tl.get_current_time():.3f}")

    log(f"DONE: stepped {n} frames; lidar_readout_points={total_pts}; ros_publish={ros_ok}")
    log("PHASE_5B_OK" if ARGS.ros else "PHASE_5A_OK")
    if state is not None:
        try:
            state["node"].destroy_node()
        except Exception:
            pass
    sim_app.close()


if __name__ == "__main__":
    main()
