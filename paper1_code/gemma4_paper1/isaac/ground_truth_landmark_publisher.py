"""ground_truth_landmark_publisher -- emit /ground_truth_landmarks for Paper 2.

Standalone ROS2 node, modeled on Paper 1's shelf_ground_truth_publisher.py: latched
(TRANSIENT_LOCAL) so late subscribers receive it, periodic republish, depends only on
rclpy + the ROS-free project lib -- NO Isaac dependency. This lets the Gate-0 / AUROC
and metrics graph run against the synthetic churn world WITHOUT Isaac (CI + launch-graph
proof); in a full Isaac run the same payload is produced by the scene's churn script.

Per-landmark ground truth (§6.5): {id, position(3), class, alive, true_lifetime}, plus
the churn-event log used as Gate-0 survival labels. Published as a PointCloud2 with
named float fields so it rides the same Fast-DDS path as the other clouds.

    python isaac/ground_truth_landmark_publisher.py            # synthetic source
    python isaac/ground_truth_landmark_publisher.py --session 3  # snapshot at patrol 3
"""
from __future__ import annotations

import argparse

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header

# ROS-free project core -- the synthetic churn world doubles as the GT source until
# the Isaac scene's churn log is wired (then this import is swapped for the bag/topic).
from gait_localization.evaluation import churn_sim as cs


FIELDS = ["x", "y", "z", "class_id", "zone_id", "alive", "true_lifetime"]


class GroundTruthLandmarkPublisher(Node):
    def __init__(self, session: int, seed: int, n_landmarks: int, n_sessions: int):
        super().__init__("ground_truth_landmark_publisher")
        self.declare_parameter("topic", "/ground_truth_landmarks")
        self.declare_parameter("frame", "odom")
        self.declare_parameter("period_s", 1.0)

        cfg = cs.SimConfig(seed=seed, n_landmarks=n_landmarks, n_sessions=n_sessions)
        records = cs.simulate(cfg)
        t = session * cfg.session_dt

        rows = []
        n_alive = 0
        for r in records:
            alive = 1.0 if r.true_lifetime > t else 0.0
            n_alive += int(alive)
            life = 1e9 if not np.isfinite(r.true_lifetime) else r.true_lifetime
            rows.append([*r.position.astype(np.float32),
                         float(r.class_id), float(cs.ZONES[r.zone][0]), alive, life])
        data = np.asarray(rows, np.float32)

        latched = QoSProfile(depth=1)
        latched.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.pub = self.create_publisher(
            PointCloud2, self.get_parameter("topic").value, latched)

        h = Header(); h.stamp = self.get_clock().now().to_msg()
        h.frame_id = self.get_parameter("frame").value
        fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate(FIELDS)]
        self.msg = pc2.create_cloud(h, fields, data)
        self.create_timer(float(self.get_parameter("period_s").value), self._tick)
        self.get_logger().info(
            f"ground-truth landmarks ready: {len(rows)} total, {n_alive} alive at "
            f"session {session} (t={t:.1f}h); fields={FIELDS}")

    def _tick(self):
        self.pub.publish(self.msg)


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-landmarks", type=int, default=1200)
    ap.add_argument("--n-sessions", type=int, default=8)
    a, _ = ap.parse_known_args()
    rclpy.init(args=args)
    node = GroundTruthLandmarkPublisher(a.session, a.seed, a.n_landmarks, a.n_sessions)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
