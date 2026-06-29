"""Full Paper-1 perception pipeline launch -- IDENTICAL graph for sim and real.

The same launch brings up the perception nodes against any source that publishes the
canonical topics (`/utlidar/cloud_points`, `/high_state`, `/odom`). Switch the source
without touching the perception nodes:

    # against an Isaac Sim stream already running and bridged to ROS2:
    ros2 launch gait_perception pipeline.launch.py source:=isaac

    # against a recorded real-robot (or sim) bag -- proves sim->real parity:
    ros2 launch gait_perception pipeline.launch.py source:=bag bag_path:=/data/go2_aisle.db3

    # sim-only metrics on/off (needs /shelf_ground_truth):
    ros2 launch gait_perception pipeline.launch.py enable_metrics:=true

The perception node set (adapter -> deskew -> gait_phase -> visibility) is the same in
every case; only the data source and the optional metrics node change.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare("gait_perception")
    default_params = PathJoinSubstitution([pkg, "config", "params.yaml"])

    bag_path = LaunchConfiguration("bag_path")
    params_file = LaunchConfiguration("params_file")
    enable_metrics = LaunchConfiguration("enable_metrics")
    use_sim_time = LaunchConfiguration("use_sim_time")

    args = [
        DeclareLaunchArgument("source", default_value="isaac",
                              description="isaac | bag (data source for the canonical topics)"),
        DeclareLaunchArgument("bag_path", default_value="",
                              description="rosbag2 path when source:=bag"),
        DeclareLaunchArgument("params_file", default_value=default_params),
        DeclareLaunchArgument("enable_metrics", default_value="false",
                              description="launch the sim-only metrics_node"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
    ]

    common = [params_file, {"use_sim_time": use_sim_time}]

    perception = [
        Node(package="gait_perception", executable="high_state_adapter",
             name="high_state_adapter", output="screen", parameters=common),
        Node(package="gait_perception", executable="deskew_node",
             name="deskew_node", output="screen", parameters=common),
        Node(package="gait_perception", executable="gait_phase_node",
             name="gait_phase_node", output="screen", parameters=common),
        Node(package="gait_perception", executable="visibility_field_node",
             name="visibility_field_node", output="screen", parameters=common),
    ]

    metrics = Node(
        package="gait_perception", executable="metrics_node", name="metrics_node",
        output="screen", parameters=common,
        condition=IfCondition(enable_metrics))

    # source:=bag -> replay the recording (loop, use recorded clock)
    bag_play = ExecuteProcess(
        cmd=["ros2", "bag", "play", bag_path, "--clock", "--loop"],
        output="screen",
        condition=LaunchConfigurationEquals("source", "bag"))

    return LaunchDescription(args + perception + [metrics, bag_play])
