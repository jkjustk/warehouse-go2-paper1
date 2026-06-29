"""Gemma 4.0 Paper 2 -- Isaac Sim warehouse-AISLES scene, SCRIPTED Go2 patrol.

Built ON TOP of Paper 1's proven v54 plumbing (carried forward verbatim in spirit):
  * RTX-LiDAR via attribute overrides (_dense_fan_attrs)         [v54]
  * ROS2 PointCloud2 bridge graph on /utlidar/cloud_points       [v54]
  * /odom + /imu/data state publishers from the kinematic pose   [v54]
  * timeline-play warm-up + per-frame settle stepping            [v54]

NET-NEW for Paper 2 (§6):
  1. Two+ PARALLEL aisles with IDENTICAL structural framing (the cross-aisle aliasing
     scenario -- identical pillar/crossbeam layout between aisles is the point).
  2. Scripted CHURN with ground-truth labels: relocate/delete a configurable fraction
     of volatile boxes between patrols; drive forklift actors across the path for
     transient obstruction. Every event is logged (session, landmark_id, event, t) ->
     this is the survival ground truth for Gate 0 / AUROC.
  3. Spatial ZONE structure: receiving (high churn) / bulk (medium) / deep (low).
     Per-zone churn rates are the ground truth the volatility field must recover.
  4. RGB CAMERA publisher on the Go2 front mount -> /camera/image_raw (NEW; v54 was
     LiDAR-only, required for YOLO semantic extraction).

Churn fraction and session count are CLI params (the §7 churn sweep and time-horizon
experiments depend on them). Ground truth is written to <out>/gt_landmarks.json and
<out>/churn_events.csv for the standalone ground_truth_landmark_publisher.py.

Consumer-first run recipe (carried from Paper 1): start the WSL graph (GT + perception
+ metrics) FIRST, then this publisher. Do NOT prepend the repo root to PYTHONPATH in
the WSL launch shell.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--ros", action="store_true", help="publish LiDAR + camera + /odom + /imu")
    ap.add_argument("--lidar-topic", type=str, default="/utlidar/cloud_points")
    ap.add_argument("--camera-topic", type=str, default="/camera/image_raw")
    ap.add_argument("--frame", type=str, default="odom")
    ap.add_argument("--no-go2", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    # --- Paper 2 scene knobs ---
    ap.add_argument("--aisles", type=int, default=2, help="parallel aisles (>=2 for aliasing)")
    ap.add_argument("--aisle-spacing", type=float, default=4.0)
    ap.add_argument("--bays", type=int, default=10, help="pillar bays per aisle along x")
    ap.add_argument("--bay-len", type=float, default=2.8)
    ap.add_argument("--sessions", type=int, default=8, help="patrols (§7 time horizon)")
    ap.add_argument("--churn-fraction", type=float, default=0.4, help="§7 churn sweep knob")
    ap.add_argument("--frames-per-session", type=int, default=80)
    ap.add_argument("--out", type=str, default="./gt_out")
    # --- LiDAR (carried from v54) ---
    ap.add_argument("--base-config", type=str, default="Example_Rotary")
    ap.add_argument("--channels", type=int, default=21)
    ap.add_argument("--az-cols", type=int, default=128)
    ap.add_argument("--vfov", type=float, default=40.0)
    ap.add_argument("--scan-hz", type=float, default=20.0)
    ap.add_argument("--near-m", type=float, default=0.1)
    ap.add_argument("--far-m", type=float, default=40.0)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--settle", type=int, default=2)
    ap.add_argument("--lidar-z", type=float, default=0.0)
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

from gait_visibility.trajectory import trot, GaitParams  # noqa: E402  (Paper 1 reuse)
from gait_localization.evaluation import churn_sim as cs  # noqa: E402  (hazards/taxonomy)

try:
    from isaacsim.storage.native import get_assets_root_path  # noqa: E402
except Exception:  # pragma: no cover
    try:
        from isaacsim.core.utils.nucleus import get_assets_root_path  # noqa: E402
    except Exception:
        get_assets_root_path = None


def log(msg: str):
    carb.log_warn(f"[paper2-aisles] {msg}")
    print(f"[paper2-aisles] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Zone structure (§6.3) -- x-extent -> zone name; matches config/params.yaml.
# --------------------------------------------------------------------------- #
ZONE_X = {"receiving": (0.0, 6.0), "bulk": (6.0, 16.0), "deep_storage": (16.0, 28.0)}


def zone_of_x(x: float) -> str:
    for z, (lo, hi) in ZONE_X.items():
        if lo <= x < hi:
            return z
    return "deep_storage"


# --------------------------------------------------------------------------- #
# Aisle builder (§6.1) -- IDENTICAL framing per aisle => cross-aisle aliasing.
# Returns a landmark registry: list of dicts {id, prim, class, class_id, tier,
# zone, position, true_lifetime, alive}.
# --------------------------------------------------------------------------- #
def build_aisles(world, rng):
    reg = []
    nid = 0

    def add(prim_path, pos, scale, cls):
        nonlocal nid
        FixedCuboid(prim_path=prim_path, position=list(pos), scale=list(scale))
        cid, tier = cs.SEMANTIC_CLASSES[cls]
        zone = zone_of_x(pos[0])
        lam = cs.TIER_BASE_HAZARD[tier] * cs.ZONES[zone][1]
        if lam <= 1e-6:
            life = math.inf
        else:
            scl = (1.0 / lam) / math.gamma(1 + 1 / cs.WEIBULL_SHAPE)
            life = float(scl * rng.weibull(cs.WEIBULL_SHAPE))
        reg.append({"id": nid, "prim": prim_path, "class": cls, "class_id": cid,
                    "tier": tier, "zone": zone, "position": list(map(float, pos)),
                    "true_lifetime": life, "alive": True})
        nid += 1
        return reg[-1]

    for a in range(ARGS.aisles):
        y0 = a * ARGS.aisle_spacing
        # --- structural framing: steel uprights + crossbeams, IDENTICAL per aisle ---
        for b in range(ARGS.bays + 1):
            x = b * ARGS.bay_len
            for side, dy in (("L", -1.0), ("R", 1.0)):
                add(f"/World/aisle{a}/upright_{b}_{side}",
                    (x, y0 + dy, 1.25), (0.12, 0.12, 2.5), "steel_upright")
            if b < ARGS.bays:
                add(f"/World/aisle{a}/crossbeam_{b}",
                    (x + ARGS.bay_len / 2, y0 - 1.0, 2.3), (ARGS.bay_len, 0.1, 0.1),
                    "crossbeam")
        # floor seam down the aisle (permanent)
        add(f"/World/aisle{a}/floor_seam",
            (ARGS.bays * ARGS.bay_len / 2, y0, 0.02),
            (ARGS.bays * ARGS.bay_len, 0.05, 0.02), "floor_seam")
        # --- inventory: pallets (semi) + boxes (volatile), zone-density weighted ---
        for b in range(ARGS.bays):
            x = b * ARGS.bay_len + ARGS.bay_len / 2
            zone = zone_of_x(x)
            n_boxes = {"receiving": 4, "bulk": 3, "deep_storage": 2}[zone]
            add(f"/World/aisle{a}/pallet_{b}", (x, y0 + 0.6, 0.1),
                (1.0, 0.8, 0.15), "pallet")
            for c in range(n_boxes):
                add(f"/World/aisle{a}/box_{b}_{c}",
                    (x + rng.uniform(-0.4, 0.4), y0 + 0.6, 0.4 + 0.35 * c),
                    (0.35, 0.35, 0.3), "inventory_box")
    log(f"aisles built: {ARGS.aisles} aisles, {len(reg)} landmarks "
        f"({sum(r['tier']=='volatile' for r in reg)} volatile)")
    return reg


def spawn_forklifts(world, n=2):
    """Transient obstruction actors -- driven across the patrol path each session."""
    forks = []
    for i in range(n):
        p = f"/World/forklift_{i}"
        FixedCuboid(prim_path=p, position=[2.0 + 6 * i, -3.0, 0.5],
                    scale=[1.2, 0.8, 1.0])
        forks.append(p)
    return forks


def move_forklift(world, prim_path, pos):
    set_prim_pose(world, prim_path, np.asarray(pos, float), np.eye(3))


# --------------------------------------------------------------------------- #
# Scripted churn (§6.2) -- between patrols, retire volatile landmarks whose true
# lifetime has elapsed (zone hazard already baked into true_lifetime). Logs events.
# --------------------------------------------------------------------------- #
def apply_churn(world, reg, session, t, rng, events):
    retired = 0
    # zone-weighted extra relocation up to churn_fraction of *currently-alive* volatiles
    alive_vol = [r for r in reg if r["alive"] and r["tier"] == "volatile"]
    forced = int(round(ARGS.churn_fraction * len(alive_vol) / max(ARGS.sessions, 1)))
    weights = np.array([cs.ZONES[r["zone"]][1] for r in alive_vol], float)
    forced_ids = set()
    if alive_vol and forced > 0:
        idx = rng.choice(len(alive_vol), size=min(forced, len(alive_vol)),
                         replace=False, p=weights / weights.sum())
        forced_ids = {alive_vol[i]["id"] for i in idx}

    for r in reg:
        if not r["alive"]:
            continue
        elapsed = r["true_lifetime"] <= t
        if elapsed or r["id"] in forced_ids:
            # remove from view (sink below floor) -- a churn event
            set_prim_pose(world, r["prim"], np.array([r["position"][0],
                          r["position"][1], -10.0]), np.eye(3))
            r["alive"] = False
            event = "removed" if elapsed else "relocated"
            events.append({"session": session, "t": t, "id": r["id"],
                           "event": event, "zone": r["zone"], "class": r["class"]})
            retired += 1
    log(f"  churn @session {session} (t={t:.1f}h): retired {retired} landmarks")


# --------------------------------------------------------------------------- #
# Go2 + sensors (RTX-LiDAR carried from v54; camera is NEW for Paper 2).
# --------------------------------------------------------------------------- #
GO2_BASE = "/World/Go2"
LIDAR_MOUNT_BARE = "/World/lidar_mount"


def spawn_go2(world):
    if ARGS.no_go2 or get_assets_root_path is None:
        UsdGeom.Xform.Define(world.stage, LIDAR_MOUNT_BARE)
        log("no Go2 USD -> bare xform mount")
        return LIDAR_MOUNT_BARE
    assets_root = get_assets_root_path()
    for rel in ["/Isaac/Robots/Unitree/Go2/go2.usd", "/Isaac/Robots/Unitree/Go2/go2.usda"]:
        try:
            add_reference_to_stage(assets_root + rel, GO2_BASE)
            log(f"Go2 USD referenced: {assets_root + rel}")
            return GO2_BASE
        except Exception as e:  # pragma: no cover
            log(f"  Go2 candidate failed ({rel}): {e}")
    UsdGeom.Xform.Define(world.stage, LIDAR_MOUNT_BARE)
    return LIDAR_MOUNT_BARE


def _dense_fan_attrs():  # verbatim from v54
    n = int(ARGS.channels)
    half = float(ARGS.vfov) / 2.0
    elev = np.linspace(-half, half, n).round(4).tolist()
    report_hz = int(round(ARGS.scan_hz * ARGS.az_cols))
    return {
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


def create_rtx_lidar(mount_path):  # adapted from v54
    try:
        import omni.kit.commands
    except Exception as e:
        log(f"omni.kit.commands unavailable: {e}")
        return None, None
    lidar_path = mount_path + "/rtx_lidar"
    try:
        _, sensor = omni.kit.commands.execute(
            "IsaacSensorCreateRtxLidar", path="/rtx_lidar", parent=mount_path,
            config=ARGS.base_config, translation=(0.0, 0.0, float(ARGS.lidar_z)),
            orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0), **_dense_fan_attrs())
        log(f"RTX-LiDAR at {lidar_path}")
        return sensor, lidar_path
    except Exception as e:
        log(f"RTX-LiDAR override create failed ({e})")
        return None, None


def create_front_camera(mount_path):
    """NEW (Paper 2): RGB camera on the Go2 front mount -> /camera/image_raw."""
    cam_path = mount_path + "/front_cam"
    cam = UsdGeom.Camera.Define(_stage(), cam_path)
    cam.AddTranslateOp().Set(Gf.Vec3d(0.25, 0.0, 0.05))
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateHorizontalApertureAttr(24.0)
    log(f"front RGB camera at {cam_path}")
    return cam_path


def _stage():
    import omni.usd
    return omni.usd.get_context().get_stage()


def setup_ros2_lidar_bridge(lidar_path, topic, frame):  # verbatim graph from v54
    enable_extension("isaacsim.ros2.bridge")
    import omni.graph.core as og
    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": "/ROS_LidarGraph", "evaluator_name": "execution"},
        {keys.CREATE_NODES: [
            ("OnTick", "omni.graph.action.OnPlaybackTick"),
            ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("LidarHelper", "isaacsim.ros2.bridge.ROS2RtxLidarHelper")],
         keys.SET_VALUES: [
            ("RenderProduct.inputs:cameraPrim", [Sdf.Path(lidar_path)]),
            ("RenderProduct.inputs:enabled", True),
            ("LidarHelper.inputs:topicName", topic),
            ("LidarHelper.inputs:frameId", frame),
            ("LidarHelper.inputs:type", "point_cloud")],
         keys.CONNECT: [
            ("OnTick.outputs:tick", "RenderProduct.inputs:execIn"),
            ("RenderProduct.outputs:execOut", "LidarHelper.inputs:execIn"),
            ("RenderProduct.outputs:renderProductPath", "LidarHelper.inputs:renderProductPath")]})
    log(f"ROS2 lidar bridge -> PointCloud2 on {topic}")


def setup_ros2_camera_bridge(cam_path, topic, frame):
    """NEW (Paper 2): mirror the lidar bridge for an RGB camera render product."""
    enable_extension("isaacsim.ros2.bridge")
    import omni.graph.core as og
    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": "/ROS_CameraGraph", "evaluator_name": "execution"},
        {keys.CREATE_NODES: [
            ("OnTick", "omni.graph.action.OnPlaybackTick"),
            ("RenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("CamHelper", "isaacsim.ros2.bridge.ROS2CameraHelper")],
         keys.SET_VALUES: [
            ("RenderProduct.inputs:cameraPrim", [Sdf.Path(cam_path)]),
            ("RenderProduct.inputs:enabled", True),
            ("RenderProduct.inputs:width", 1280),
            ("RenderProduct.inputs:height", 720),
            ("CamHelper.inputs:topicName", topic),
            ("CamHelper.inputs:frameId", frame),
            ("CamHelper.inputs:type", "rgb")],
         keys.CONNECT: [
            ("OnTick.outputs:tick", "RenderProduct.inputs:execIn"),
            ("RenderProduct.outputs:execOut", "CamHelper.inputs:execIn"),
            ("RenderProduct.outputs:renderProductPath", "CamHelper.inputs:renderProductPath")]})
    log(f"ROS2 camera bridge -> Image on {topic}")


def setup_state_publishers():  # verbatim from v54
    try:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu
    except Exception as e:
        log(f"state pubs import failed ({e}); /odom + /imu NOT published")
        return None
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("paper2_state_pub")
    return {"node": node,
            "odom": node.create_publisher(Odometry, "/odom", qos_profile_sensor_data),
            "imu": node.create_publisher(Imu, "/imu/data", qos_profile_sensor_data),
            "Odometry": Odometry, "Imu": Imu}


def _R_to_quat(R):  # verbatim from v54
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                         (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                         (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                         0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                     (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def publish_state(state, pose):  # verbatim from v54
    if state is None:
        return
    node = state["node"]
    now = node.get_clock().now().to_msg()
    q = _R_to_quat(pose.R)
    od = state["Odometry"]()
    od.header.stamp = now; od.header.frame_id = "odom"; od.child_frame_id = "base_link"
    od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = map(float, pose.origin)
    od.pose.pose.orientation.w, od.pose.pose.orientation.x, od.pose.pose.orientation.y, od.pose.pose.orientation.z = map(float, q)
    state["odom"].publish(od)
    im = state["Imu"]()
    im.header.stamp = now; im.header.frame_id = "imu_link"
    im.orientation.w, im.orientation.x, im.orientation.y, im.orientation.z = map(float, q)
    state["imu"].publish(im)


def set_prim_pose(world, prim_path, origin, R):  # generalized from v54 set_mount_pose
    prim = world.stage.GetPrimAtPath(prim_path)
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in origin]))
    q = _R_to_quat(R)
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(q[0]), Gf.Vec3d(float(q[1]), float(q[2]), float(q[3]))))


def write_ground_truth(reg, events):
    os.makedirs(ARGS.out, exist_ok=True)
    with open(os.path.join(ARGS.out, "gt_landmarks.json"), "w") as f:
        json.dump([{k: (None if (isinstance(r[k], float) and math.isinf(r[k])) else r[k])
                    for k in ("id", "class", "class_id", "tier", "zone",
                              "position", "true_lifetime")} for r in reg], f, indent=2)
    with open(os.path.join(ARGS.out, "churn_events.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session", "t", "id", "event", "zone", "class"])
        w.writeheader(); w.writerows(events)
    log(f"ground truth written to {ARGS.out}/ (gt_landmarks.json, churn_events.csv)")


def main():
    enable_extension("isaacsim.core.nodes")
    rng = np.random.default_rng(ARGS.seed)
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    reg = build_aisles(world, rng)
    forks = spawn_forklifts(world)
    mount = spawn_go2(world)

    lidar_path = cam_path = None
    if ARGS.ros:
        sensor, lidar_path = create_rtx_lidar(mount)
        if sensor is not None:
            setup_ros2_lidar_bridge(lidar_path, ARGS.lidar_topic, ARGS.frame)
        cam_path = create_front_camera(mount)
        setup_ros2_camera_bridge(cam_path, ARGS.camera_topic, ARGS.frame)

    world.reset()
    import omni.timeline
    omni.timeline.get_timeline_interface().play()
    log("timeline playing")

    state = setup_state_publishers() if ARGS.ros else None
    poses = trot(GaitParams())

    # warm-up (RTX rotary returns 0 until timeline has played warm-up frames -- v54)
    set_prim_pose(world, mount, poses[0].origin, poses[0].R)
    for _ in range(ARGS.warmup):
        world.step(render=True)
    log(f"warm-up: stepped {ARGS.warmup} frames")

    events = []
    for s in range(ARGS.sessions):
        t = float(s)  # hours; one patrol per simulated hour (patrol cadence, §8)
        log(f"=== SESSION {s} (t={t:.1f}h) ===")
        for k in range(ARGS.frames_per_session):
            pose = poses[k % len(poses)]
            set_prim_pose(world, mount, pose.origin, pose.R)
            # drive forklifts across the path for transient occlusion (§6.2)
            for i, fp in enumerate(forks):
                fx = (k / ARGS.frames_per_session) * 24.0
                move_forklift(world, fp, [fx, -1.0 + 2.0 * (i % 2), 0.5])
            for _ in range(max(1, ARGS.settle)):
                world.step(render=True)
            publish_state(state, pose)
        # churn between patrols (not during) so each patrol sees a self-consistent scene
        apply_churn(world, reg, s, t + 1.0, rng, events)

    write_ground_truth(reg, events)
    log("PAPER2_SCENE_OK" if ARGS.ros else "PAPER2_SCENE_DRYRUN_OK")
    if state is not None:
        try:
            state["node"].destroy_node()
        except Exception:
            pass
    sim_app.close()


if __name__ == "__main__":
    main()
