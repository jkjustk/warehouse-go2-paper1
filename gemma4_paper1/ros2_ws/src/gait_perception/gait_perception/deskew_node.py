"""deskew_node -- Sensor Sync + Motion Compensation layers (INFRASTRUCTURE).

Per-point deskew: each LiDAR return is placed using the sensor pose at its OWN
sub-scan timestamp, via SLERP-interpolated orientation (from /imu/data) and linearly
interpolated base position (from /odom). Publishes a motion-corrected cloud in a
fixed local frame, carrying per-point ray origins so the visibility node can
reconstruct exact rays. Reference: Tim-HW/Livox_cloud_undistortion_ROS2.

All the math lives in the ROS-free core (`gait_visibility.deskew`), which is unit
tested; this node is a thin adapter that fills a PoseInterpolator from the buffered
high-rate streams. No sub-millimetre accuracy is claimed -- deskew is a prerequisite,
not the contribution.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2
from nav_msgs.msg import Odometry

from gait_visibility.deskew import PoseInterpolator, deskew
from gait_perception.pc2 import read_xyz, make_xyz_origin_cloud


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class DeskewNode(Node):
    def __init__(self):
        super().__init__("deskew_node")
        self.declare_parameter("input_cloud_topic", "/utlidar/cloud_points")
        self.declare_parameter("imu_topic", "/imu/data")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("output_topic", "/perception/deskewed")
        self.declare_parameter("fixed_frame", "odom")
        self.declare_parameter("point_time_field", "t")   # per-point time field, if any
        self.declare_parameter("default_sweep_s", 0.1)    # used when no per-point time
        self.declare_parameter("buffer_s", 1.0)

        self.fixed_frame = self.get_parameter("fixed_frame").value
        self.time_field = self.get_parameter("point_time_field").value
        self.sweep_s = float(self.get_parameter("default_sweep_s").value)
        self.buffer_s = float(self.get_parameter("buffer_s").value)

        self.imu_buf = deque()    # (t, quat xyzw)
        self.odom_buf = deque()   # (t, pos xyz)

        self.create_subscription(Imu, self.get_parameter("imu_topic").value,
                                 self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.get_parameter("odom_topic").value,
                                 self.on_odom, qos_profile_sensor_data)
        self.create_subscription(PointCloud2,
                                 self.get_parameter("input_cloud_topic").value,
                                 self.on_cloud, qos_profile_sensor_data)
        self.pub = self.create_publisher(
            PointCloud2, self.get_parameter("output_topic").value, 5)
        self.get_logger().info("deskew_node up: per-point SLERP+linear motion comp")

    # --- buffers ---------------------------------------------------------
    def on_imu(self, msg: Imu):
        t = _stamp_to_sec(msg.header.stamp)
        q = msg.orientation
        self.imu_buf.append((t, np.array([q.x, q.y, q.z, q.w], float)))
        self._trim(self.imu_buf, t)

    def on_odom(self, msg: Odometry):
        t = _stamp_to_sec(msg.header.stamp)
        p = msg.pose.pose.position
        self.odom_buf.append((t, np.array([p.x, p.y, p.z], float)))
        self._trim(self.odom_buf, t)

    def _trim(self, buf: deque, now: float):
        while buf and (now - buf[0][0]) > self.buffer_s:
            buf.popleft()

    # --- main ------------------------------------------------------------
    def on_cloud(self, msg: PointCloud2):
        if len(self.imu_buf) < 2:
            self.get_logger().warn("deskew: insufficient IMU history; skipping scan",
                                    throttle_duration_sec=2.0)
            return

        pts_sensor, ptimes = read_xyz(msg, with_time_field=self.time_field)
        if pts_sensor.shape[0] == 0:
            return

        t_end = _stamp_to_sec(msg.header.stamp)
        if ptimes is None:
            # no per-point stamps: distribute linearly across the sweep window
            ptimes = t_end - self.sweep_s + \
                (np.arange(pts_sensor.shape[0]) / max(pts_sensor.shape[0] - 1, 1)) * self.sweep_s
        elif ptimes.max() <= self.sweep_s * 4:
            # field holds RELATIVE time within the scan -> shift to absolute
            ptimes = t_end - (ptimes.max() - ptimes)

        interp = self._build_interpolator(ptimes.min(), ptimes.max())
        if interp is None:
            return

        pts_world, origins = deskew(pts_sensor, ptimes, interp, ref_time=None)

        out = make_xyz_origin_cloud(self._header(msg.header.stamp), pts_world, origins)
        self.pub.publish(out)

    def _build_interpolator(self, t0: float, t1: float):
        imu = [s for s in self.imu_buf if (t0 - 0.05) <= s[0] <= (t1 + 0.05)] \
            or list(self.imu_buf)
        imu_t = np.array([s[0] for s in imu])
        imu_q = np.stack([s[1] for s in imu])
        order = np.argsort(imu_t)
        imu_t, imu_q = imu_t[order], imu_q[order]

        if self.odom_buf:
            od = sorted(self.odom_buf, key=lambda s: s[0])
            od_t = np.array([s[0] for s in od])
            od_p = np.stack([s[1] for s in od])
            pos = np.stack([np.interp(imu_t, od_t, od_p[:, k]) for k in range(3)], axis=1)
        else:
            pos = np.zeros((len(imu_t), 3))  # rotation-only correction
        try:
            return PoseInterpolator(imu_t, pos, imu_q)
        except ValueError:
            return None

    def _header(self, stamp):
        from std_msgs.msg import Header
        h = Header()
        h.stamp = stamp
        h.frame_id = self.fixed_frame
        return h


def main(args=None):
    rclpy.init(args=args)
    node = DeskewNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
