"""metrics_node -- the Analysis Layer (SIM-ONLY).

Subscribes to the sim ground-truth volume (/shelf_ground_truth) and the live observed
voxel cloud, and logs the Milestone-0 coverage metrics over time: cavity coverage,
deep-region coverage, and hidden-object recall. This node exists only in simulation,
where ground truth is available; it is never launched on the robot.

Ground-truth contract: /shelf_ground_truth is a latched PointCloud2 of shelf-ROI
voxel centres with a float `label` field (0=cavity, 1=deep, 2=hidden). The Isaac scene
script publishes it once at startup from the same VoxelGrid the visibility node uses.
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import PointCloud2

from gait_visibility.geometry import VoxelGrid
from gait_perception.pc2 import read_named


class MetricsNode(Node):
    def __init__(self):
        super().__init__("metrics_node")
        self.declare_parameter("ground_truth_topic", "/shelf_ground_truth")
        self.declare_parameter("observed_topic", "/visibility/observed")
        self.declare_parameter("roi_min", [0.0, -0.6, 0.20])
        self.declare_parameter("roi_max", [1.40, 0.60, 0.55])
        self.declare_parameter("voxel_size", 0.03)
        self.declare_parameter("log_period_s", 2.0)

        self.grid = VoxelGrid(list(self.get_parameter("roi_min").value),
                              list(self.get_parameter("roi_max").value),
                              float(self.get_parameter("voxel_size").value))
        self.cavity = None
        self.deep = None
        self.hidden = None
        self.observed = np.zeros(self.grid.n_voxels, bool)

        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.create_subscription(PointCloud2,
                                 self.get_parameter("ground_truth_topic").value,
                                 self.on_gt, latched)
        self.create_subscription(PointCloud2,
                                 self.get_parameter("observed_topic").value,
                                 self.on_observed, 1)
        self.create_timer(float(self.get_parameter("log_period_s").value), self.on_log)
        self.get_logger().info("metrics_node up (sim-only); awaiting /shelf_ground_truth")

    def _flat(self, pts: np.ndarray) -> np.ndarray:
        idx = self.grid.world_to_index(pts)
        inb = self.grid.in_bounds(idx)
        return self.grid.flat_index(idx[inb])

    def on_gt(self, msg: PointCloud2):
        arr = read_named(msg, ["x", "y", "z", "label"])
        if arr.shape[0] == 0:
            return
        flat = self._flat(arr[:, :3])
        labels = arr[:, 3]
        # re-read labels aligned to in-bounds points
        idx = self.grid.world_to_index(arr[:, :3])
        inb = self.grid.in_bounds(idx)
        labels = labels[inb]
        n = self.grid.n_voxels
        cavity = np.zeros(n, bool); deep = np.zeros(n, bool); hidden = np.zeros(n, bool)
        cavity[flat[labels == 0]] = True
        deep[flat[labels == 1]] = True
        hidden[flat[labels == 2]] = True
        # deep voxels are also cavity by definition
        cavity |= deep
        self.cavity, self.deep, self.hidden = cavity, deep, hidden
        self.get_logger().info(
            f"ground truth: cavity={cavity.sum()} deep={deep.sum()} hidden={hidden.sum()}")

    def on_observed(self, msg: PointCloud2):
        arr = read_named(msg, ["x", "y", "z"])
        if arr.shape[0] == 0:
            return
        obs = np.zeros(self.grid.n_voxels, bool)
        obs[self._flat(arr[:, :3])] = True
        self.observed = obs

    @staticmethod
    def _cov(observed, mask):
        denom = int(mask.sum())
        return float((observed & mask).sum()) / denom if denom else float("nan")

    def on_log(self):
        if self.cavity is None:
            return
        cav = self._cov(self.observed, self.cavity)
        deep = self._cov(self.observed, self.deep)
        hid = self._cov(self.observed, self.hidden)
        self.get_logger().info(
            f"[coverage] cavity={cav:.3f}  deep={deep:.3f}  hidden_recall={hid:.3f}")


def main(args=None):
    rclpy.init(args=args)
    node = MetricsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
