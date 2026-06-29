"""shelf_ground_truth_publisher -- emit /shelf_ground_truth from the synthetic scene.

A small standalone ROS2 node that builds the (cavity, deep, hidden) ground-truth
labels on the shared shelf VoxelGrid and publishes them ONCE as a latched
PointCloud2 with a float `label` field (0=cavity, 1=deep, 2=hidden). metrics_node
consumes it.

It depends only on rclpy + the ROS-free `gait_visibility` core, so it lets you exercise
the whole perception graph (deskew -> gait_phase -> visibility -> metrics) against the
synthetic scene WITHOUT Isaac -- handy for CI and for proving the launch graph before
the Isaac/bag sources are wired. In a full Isaac run this payload comes from the
OmniGraph instead.

    ros2 run gait_perception ... (or)   python isaac/shelf_ground_truth_publisher.py
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header

from gait_visibility.geometry import VoxelGrid
from gait_visibility.scene import build_default_scene


class GroundTruthPublisher(Node):
    def __init__(self):
        super().__init__("shelf_ground_truth_publisher")
        self.declare_parameter("topic", "/shelf_ground_truth")
        self.declare_parameter("frame", "odom")
        self.declare_parameter("roi_min", [0.0, -0.6, 0.20])
        self.declare_parameter("roi_max", [1.40, 0.60, 0.55])
        self.declare_parameter("voxel_size", 0.03)

        grid = VoxelGrid(list(self.get_parameter("roi_min").value),
                         list(self.get_parameter("roi_max").value),
                         float(self.get_parameter("voxel_size").value))
        scene = build_default_scene()
        cavity, deep, hidden = scene.label_volume(grid)
        centers = grid.all_centers()

        # one row per labelled voxel; deep rows take precedence over plain cavity
        label = np.full(centers.shape[0], -1.0)
        label[cavity] = 0.0
        label[deep] = 1.0
        label[hidden] = 2.0
        keep = label >= 0
        data = np.hstack([centers[keep].astype(np.float32),
                          label[keep][:, None].astype(np.float32)])

        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.pub = self.create_publisher(
            PointCloud2, self.get_parameter("topic").value, latched)

        h = Header(); h.stamp = self.get_clock().now().to_msg()
        h.frame_id = self.get_parameter("frame").value
        fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate(["x", "y", "z", "label"])]
        self.msg = pc2.create_cloud(h, fields, data)
        self.create_timer(1.0, self._tick)
        self.get_logger().info(
            f"ground truth ready: {int(keep.sum())} voxels "
            f"(cavity={int(cavity.sum())} deep={int(deep.sum())} hidden={int(hidden.sum())})")

    def _tick(self):
        # republish periodically so late subscribers also receive it
        self.pub.publish(self.msg)


def main(args=None):
    rclpy.init(args=args)
    node = GroundTruthPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
