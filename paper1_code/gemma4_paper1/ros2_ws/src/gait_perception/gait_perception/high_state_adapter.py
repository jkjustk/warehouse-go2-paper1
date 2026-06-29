"""high_state_adapter -- resolve the topic-contract conflict (prompt s3).

The project docs disagree: one stack uses the bundled Unitree `/high_state`
(IMU + joint states in one message), another uses separate `/imu/data` +
`/joint_states`. Resolution: the perception core consumes a CANONICAL internal
contract of separate, natively-timestamped high-rate streams. This node is the thin
shim that republishes the bundled `/high_state` into:

    /imu/data      (sensor_msgs/Imu,        ~200-500 Hz)
    /joint_states  (sensor_msgs/JointState, ~200 Hz)

at their NATIVE rates -- it must NOT downsample to the LiDAR/control rate, because
deskewing needs sub-scan temporal resolution. The identical behaviour is mirrored in
the Isaac bridge, so the downstream nodes never know whether they talk to Isaac or
to the real Go2.

Unitree note: `unitree_go/msg/LowState` carries `imu_state` (quaternion in (w,x,y,z)
order, gyroscope, accelerometer) and `motor_state[]` (q, dq). We convert the
quaternion to ROS (x,y,z,w). The message type is configurable so the same node works
with LowState or SportModeState depending on the firmware/bridge.
"""
from __future__ import annotations

import importlib

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState


def _import_msg(type_str: str):
    """'unitree_go/msg/LowState' or 'unitree_go/LowState' -> the message class."""
    parts = type_str.split("/")
    pkg, name = parts[0], parts[-1]
    mod = importlib.import_module(f"{pkg}.msg")
    return getattr(mod, name)


class HighStateAdapter(Node):
    def __init__(self):
        super().__init__("high_state_adapter")
        self.declare_parameter("high_state_topic", "/high_state")
        self.declare_parameter("high_state_type", "unitree_go/msg/LowState")
        self.declare_parameter("imu_topic", "/imu/data")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("imu_frame", "imu_link")
        self.declare_parameter("n_joints", 12)

        in_topic = self.get_parameter("high_state_topic").value
        type_str = self.get_parameter("high_state_type").value
        self.imu_frame = self.get_parameter("imu_frame").value
        self.n_joints = int(self.get_parameter("n_joints").value)

        self.pub_imu = self.create_publisher(Imu, self.get_parameter("imu_topic").value,
                                             qos_profile_sensor_data)
        self.pub_js = self.create_publisher(
            JointState, self.get_parameter("joint_states_topic").value,
            qos_profile_sensor_data)

        try:
            msg_cls = _import_msg(type_str)
        except Exception as e:  # pragma: no cover - depends on unitree_go being present
            self.get_logger().error(
                f"Could not import high_state type '{type_str}': {e}. "
                "Install unitreerobotics/unitree_ros2 (unitree_go msgs).")
            raise

        self.sub = self.create_subscription(msg_cls, in_topic, self.on_high_state,
                                            qos_profile_sensor_data)
        self.get_logger().info(
            f"high_state_adapter: {in_topic} ({type_str}) -> /imu/data + /joint_states "
            "at native rate")

    def on_high_state(self, msg):
        stamp = self.get_clock().now().to_msg()

        # --- IMU ---------------------------------------------------------
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self.imu_frame
        st = getattr(msg, "imu_state", None)
        if st is not None:
            q = st.quaternion          # Unitree order: (w, x, y, z)
            imu.orientation.w = float(q[0])
            imu.orientation.x = float(q[1])
            imu.orientation.y = float(q[2])
            imu.orientation.z = float(q[3])
            g = st.gyroscope
            imu.angular_velocity.x = float(g[0])
            imu.angular_velocity.y = float(g[1])
            imu.angular_velocity.z = float(g[2])
            a = st.accelerometer
            imu.linear_acceleration.x = float(a[0])
            imu.linear_acceleration.y = float(a[1])
            imu.linear_acceleration.z = float(a[2])
        self.pub_imu.publish(imu)

        # --- joint states ------------------------------------------------
        js = JointState()
        js.header.stamp = stamp
        motors = getattr(msg, "motor_state", [])
        n = min(self.n_joints, len(motors))
        js.name = [f"joint_{i}" for i in range(n)]
        js.position = [float(motors[i].q) for i in range(n)]
        js.velocity = [float(motors[i].dq) for i in range(n)]
        self.pub_js.publish(js)


def main(args=None):
    rclpy.init(args=args)
    node = HighStateAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
