"""gait_phase_node -- publishes the estimated instantaneous gait phase.

On hardware the gait phase is not given; it is recovered from the base motion signal
(torso pitch from /imu/data orientation, or vertical bob). This node buffers the
signal, runs the ROS-free Hilbert estimator (`gait_visibility.gait_phase`), and
publishes the latest phase and its bin index. The visibility node consumes the phase
to attribute observability to gait phase -- the mechanism behind the contribution.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32, Int32

from gait_visibility.gait_phase import estimate_phase, to_bins


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _pitch_from_quat(x, y, z, w) -> float:
    """Pitch (rotation about y) from an xyzw quaternion."""
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    return math.asin(sinp)


class GaitPhaseNode(Node):
    def __init__(self):
        super().__init__("gait_phase_node")
        self.declare_parameter("imu_topic", "/imu/data")
        self.declare_parameter("phase_topic", "/gait/phase")
        self.declare_parameter("bin_topic", "/gait/phase_bin")
        self.declare_parameter("signal_source", "pitch")     # 'pitch' | 'accel_z'
        self.declare_parameter("buffer_s", 2.0)
        self.declare_parameter("n_bins", 8)
        self.declare_parameter("min_samples", 32)
        self.declare_parameter("publish_rate_hz", 50.0)

        self.source = self.get_parameter("signal_source").value
        self.buffer_s = float(self.get_parameter("buffer_s").value)
        self.n_bins = int(self.get_parameter("n_bins").value)
        self.min_samples = int(self.get_parameter("min_samples").value)

        self.buf = deque()  # (t, value)
        self.create_subscription(Imu, self.get_parameter("imu_topic").value,
                                 self.on_imu, qos_profile_sensor_data)
        self.pub_phase = self.create_publisher(
            Float32, self.get_parameter("phase_topic").value, 10)
        self.pub_bin = self.create_publisher(
            Int32, self.get_parameter("bin_topic").value, 10)
        period = 1.0 / float(self.get_parameter("publish_rate_hz").value)
        self.create_timer(period, self.on_timer)
        self.get_logger().info(f"gait_phase_node: source={self.source}, {self.n_bins} bins")

    def on_imu(self, msg: Imu):
        t = _stamp_to_sec(msg.header.stamp)
        if self.source == "accel_z":
            val = msg.linear_acceleration.z
        else:
            q = msg.orientation
            val = _pitch_from_quat(q.x, q.y, q.z, q.w)
        self.buf.append((t, val))
        while self.buf and (t - self.buf[0][0]) > self.buffer_s:
            self.buf.popleft()

    def on_timer(self):
        if len(self.buf) < self.min_samples:
            return
        ts = np.array([s[0] for s in self.buf])
        sig = np.array([s[1] for s in self.buf])
        dt = np.diff(ts)
        fs = 1.0 / np.median(dt) if dt.size and np.median(dt) > 0 else 100.0
        phi = estimate_phase(sig, fs)
        phi_now = float(phi[-1])
        self.pub_phase.publish(Float32(data=phi_now))
        self.pub_bin.publish(Int32(data=int(to_bins(phi_now, self.n_bins))))


def main(args=None):
    rclpy.init(args=args)
    node = GaitPhaseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
