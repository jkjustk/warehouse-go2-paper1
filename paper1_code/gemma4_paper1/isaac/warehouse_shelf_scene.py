"""Isaac Sim / Isaac Lab scene for Paper 1 -- warehouse aisle with an occluded shelf
and a Go2 trotting past it, bridged to the SAME ROS2 topics the Unitree driver uses.

This is how `LeggedRetail-1K` gets generated later. The scene mirrors the synthetic
`gait_visibility.scene.build_default_scene()` geometry so sim and offline results are
comparable, then adds programmatic randomisation (box depths, tight occlusions) for
dataset generation.

VERSION / ENV (prompt s3):
    * Isaac Sim 4.x with Isaac Lab, on a version that officially supports ROS2 Humble.
    * ROS2 Humble (Hawksbill), Ubuntu 22.04.
    * Go2 USD ships with Isaac Sim; the trot policy comes from
      unitreerobotics/unitree_rl_lab (Isaac Lab env wrapper).

ROS2 bridge contract (must match config/params.yaml and the Unitree driver):
    /utlidar/cloud_points   sensor_msgs/PointCloud2   (RTX LiDAR)
    /high_state             unitree_go/msg/LowState   (IMU + joint states bundle)
    /odom                   nav_msgs/Odometry         (base pose)
    /shelf_ground_truth     sensor_msgs/PointCloud2   (sim-only, latched, label field)

NOTE: This script cannot run outside an Isaac Sim install (it imports omni.* /
isaacsim APIs that only exist inside the Isaac python environment). Run it with the
Isaac Sim python, e.g.:

    ${ISAAC_SIM}/python.sh isaac/warehouse_shelf_scene.py --headless --trot

The API calls below target the Isaac Sim 4.x SimulationApp + core.prims layout. Treat
exact symbol paths as version-sensitive; the structure and the bridge wiring are the
contract that matters.
"""
from __future__ import annotations

import argparse
import numpy as np

# --- shared geometry with the offline core (kept identical on purpose) --------
# We import the box definitions so the sim shelf and the offline shelf are the same.
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gait_visibility.scene import build_default_scene  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--trot", action="store_true", help="command the Go2 trot policy")
    ap.add_argument("--randomize", action="store_true",
                    help="randomise hidden-box depths / occlusions for dataset gen")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()

    # 1) Boot the Isaac Sim application FIRST (must precede any omni.* import).
    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": args.headless})

    # Imports that require the running app:
    import omni
    from omni.isaac.core import World
    from omni.isaac.core.objects import FixedCuboid
    from omni.isaac.core.utils.extensions import enable_extension

    # 2) ROS2 bridge extension (publishes to the canonical topics).
    enable_extension("omni.isaac.ros2_bridge")

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # 3) Build the shelf from the SAME boxes as the offline scene -----------
    scene = build_default_scene()
    rng = np.random.default_rng(args.seed)
    for i, box in enumerate(scene.solids):
        lo, hi = box.as_arrays()
        # optional dataset randomisation of the hidden boxes' depth
        if args.randomize and box in scene.hidden_boxes:
            shift = rng.uniform(-0.10, 0.15)
            lo = lo + np.array([shift, 0, 0]); hi = hi + np.array([shift, 0, 0])
        center = 0.5 * (lo + hi)
        scale = (hi - lo)
        FixedCuboid(prim_path=f"/World/shelf/box_{i}_{box.label or 'solid'}",
                    position=center.tolist(), scale=scale.tolist())

    # 4) Go2 robot + RTX LiDAR + IMU -----------------------------------------
    #    The Go2 USD ships with Isaac Sim; unitree_rl_lab provides the trot policy.
    #    Pseudocode-level wiring (version-sensitive symbol paths):
    #
    #    from omni.isaac.core.utils.nucleus import get_assets_root_path
    #    go2_usd = get_assets_root_path() + "/Isaac/Robots/Unitree/Go2/go2.usd"
    #    add_reference_to_stage(go2_usd, "/World/Go2")
    #    robot = world.scene.add(Articulation("/World/Go2"))
    #
    #    RTX LiDAR sensor on the Go2 head, FOV matching gait_visibility.sensor.LidarSpec
    #    (~90 deg H x 40 deg V), publishing PointCloud2 to /utlidar/cloud_points:
    #    from omni.isaac.sensor import LidarRtx
    #    lidar = LidarRtx(prim_path="/World/Go2/head/lidar", ...)
    #    lidar.add_pointcloud_to_frame()
    #    -> OmniGraph ROS2 RTX-LiDAR -> publish /utlidar/cloud_points
    #
    #    IMU + joint states -> bundle into /high_state (unitree_go/msg/LowState) via an
    #    OmniGraph ROS2 node so high_state_adapter republishes them downstream,
    #    EXACTLY as on the real robot. Odometry -> /odom.

    _setup_go2_and_sensors(world, trot=args.trot)

    # 5) Publish the ground-truth volume once (sim-only, latched) ------------
    _publish_ground_truth(scene)

    # 6) Step the simulation --------------------------------------------------
    world.reset()
    while sim_app.is_running():
        world.step(render=not args.headless)

    sim_app.close()


def _setup_go2_and_sensors(world, trot: bool):
    """Spawn the Go2, attach RTX LiDAR + IMU, wire the trot policy and ROS2 bridge.

    Implementation depends on the installed Isaac Sim / unitree_rl_lab versions; see
    the commented wiring in main(). The Go2 is commanded to trot laterally along the
    aisle (constant forward/strafe velocity) so the gait oscillation provides the
    multi-view sampling the visibility field exploits.
    """
    # Left as an integration stub: the OmniGraph action-graph that bridges RTX-LiDAR,
    # IMU/joints (-> /high_state) and odom (-> /odom) is created here. The trot policy
    # from unitree_rl_lab is loaded and given a lateral velocity command when trot=True.
    return


def _publish_ground_truth(scene):
    """Publish /shelf_ground_truth once for metrics_node.

    In a full Isaac run this is emitted from the OmniGraph; for convenience the same
    payload is produced by isaac/shelf_ground_truth_publisher.py, which builds it
    directly from `scene` on the shared VoxelGrid and can run with or without Isaac.
    """
    return


if __name__ == "__main__":
    main()
