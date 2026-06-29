"""visibility_field_node -- the Observability Layer (THE CONTRIBUTION) in ROS2.

Wraps the verified, ROS-free `VisibilityField` unchanged. Subscribes to the deskewed
cloud (x,y,z + per-point ray origins ox,oy,oz) and the current gait phase, folds each
scan into the probabilistic visibility field with gait-phase-conditioned accumulation,
and periodically publishes the observed shelf voxels as a PointCloud2 (intensity =
P_observed). A Trigger service dumps the full per-voxel / per-phase state to JSON for
offline analysis.

The node hard-codes nothing about the data source: the same field runs on Isaac
streams, recorded bags, and the real Go2, because it only ever sees (origins, dirs,
ranges, phi).
"""
from __future__ import annotations

import json

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32, Header
from std_srvs.srv import Trigger

from gait_visibility.geometry import VoxelGrid
from gait_visibility.visibility import VisibilityField
from gait_visibility.deskew import rays_from_deskewed
from gait_perception.pc2 import read_named, make_cloud


class VisibilityFieldNode(Node):
    def __init__(self):
        super().__init__("visibility_field_node")
        self.declare_parameter("deskewed_topic", "/perception/deskewed")
        self.declare_parameter("phase_topic", "/gait/phase")
        self.declare_parameter("observed_topic", "/visibility/observed")
        self.declare_parameter("frame", "odom")
        self.declare_parameter("roi_min", [0.0, -0.6, 0.20])
        self.declare_parameter("roi_max", [1.40, 0.60, 0.55])
        self.declare_parameter("voxel_size", 0.03)
        self.declare_parameter("n_phase_bins", 8)
        self.declare_parameter("publish_period_s", 1.0)
        self.declare_parameter("json_dump_path", "/tmp/visibility_field.json")

        roi_min = list(self.get_parameter("roi_min").value)
        roi_max = list(self.get_parameter("roi_max").value)
        vs = float(self.get_parameter("voxel_size").value)
        self.frame = self.get_parameter("frame").value
        self.grid = VoxelGrid(roi_min, roi_max, vs)
        self.field = VisibilityField(
            self.grid, n_phase_bins=int(self.get_parameter("n_phase_bins").value))
        self.phi = 0.0

        self.create_subscription(Float32, self.get_parameter("phase_topic").value,
                                 self.on_phase, 10)
        self.create_subscription(PointCloud2,
                                 self.get_parameter("deskewed_topic").value,
                                 self.on_cloud, qos_profile_sensor_data)
        self.pub = self.create_publisher(
            PointCloud2, self.get_parameter("observed_topic").value, 1)
        self.create_timer(float(self.get_parameter("publish_period_s").value),
                          self.on_timer)
        self.srv = self.create_service(Trigger, "~/dump_json", self.on_dump)
        self.get_logger().info(
            f"visibility_field_node: ROI {roi_min}..{roi_max} @ {vs} m "
            f"({self.grid.n_voxels} voxels)")

    def on_phase(self, msg: Float32):
        self.phi = float(msg.data)

    def on_cloud(self, msg: PointCloud2):
        arr = read_named(msg, ["x", "y", "z", "ox", "oy", "oz"])
        if arr.shape[0] == 0:
            return
        origins, dirs, ranges = rays_from_deskewed(arr[:, :3], arr[:, 3:6])
        # range==0 (origin==point) carries no ray; integrate handles via hit_eps
        self.field.integrate(origins, dirs, ranges, phi=self.phi,
                             max_range=float(ranges.max()) if ranges.size else 1.0)

    def on_timer(self):
        mask = self.field.observed_mask()
        if not mask.any():
            return
        idx = np.argwhere(mask.reshape(tuple(int(d) for d in self.grid.dims)))
        centers = self.grid.index_centers(idx)
        p_obs = self.field.p_observed()[mask]
        data = np.hstack([centers, p_obs[:, None]])
        h = Header(); h.stamp = self.get_clock().now().to_msg(); h.frame_id = self.frame
        self.pub.publish(make_cloud(h, ["x", "y", "z", "intensity"], data))

    def on_dump(self, request, response):
        path = self.get_parameter("json_dump_path").value
        state = {
            "dims": [int(d) for d in self.grid.dims],
            "voxel_size": self.grid.voxel_size,
            "min_corner": self.grid.min_corner.tolist(),
            "observed": self.field.observed.tolist(),
            "hit": self.field.hit.tolist(),
            "free": self.field.free.tolist(),
            "n_scans": self.field.n_scans_integrated,
            "active_phase_bins": self.field.active_phase_bins(),
        }
        try:
            with open(path, "w") as f:
                json.dump(state, f)
            response.success = True
            response.message = f"wrote {path}"
        except Exception as e:
            response.success = False
            response.message = str(e)
        return response


def main(args=None):
    rclpy.init(args=args)
    node = VisibilityFieldNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
