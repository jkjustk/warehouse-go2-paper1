# Turnkey ROS 2 Humble image for the Gemma 4.0 Paper-1 perception package.
#
# Build (from the project root, where this file lives):
#     docker build -t gait-paper1 .
# Run an interactive shell with everything pre-sourced:
#     docker run -it --rm gait-paper1
# Run the node-logic smoke test directly:
#     docker run -it --rm gait-paper1 python3 /opt/gait/tests/smoke_ros_nodes.py
# Bring up the perception graph (idles until a data source publishes the topics):
#     docker run -it --rm gait-paper1 ros2 launch gait_perception pipeline.launch.py enable_metrics:=true
#
# For development against your live files instead of the baked-in copy, bind-mount:
#     docker run -it --rm -v /path/to/project:/opt/gait gait-paper1
#   then re-run: cd /opt/gait/ros2_ws && colcon build --packages-select gait_perception
#
FROM ros:humble

SHELL ["/bin/bash", "-c"]

# sensor_msgs_py is needed by the PointCloud2 helpers; python3-pip for scipy.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip \
        ros-humble-sensor-msgs-py \
    && rm -rf /var/lib/apt/lists/*

# IMPORTANT: keep the image's numpy (1.21, matching ROS's compiled ABI).
# scipy 1.15 would drag in numpy 2.x, so pin to a scipy that supports numpy 1.21.
# scipy only powers the gait-phase estimator; the nodes degrade gracefully without it.
RUN pip3 install --no-cache-dir 'scipy<1.11'

# Bake the project in. .dockerignore keeps caches/results out of the image.
WORKDIR /opt/gait
COPY . /opt/gait

# The ROS nodes import the ROS-free core; put the repo root on PYTHONPATH.
ENV PYTHONPATH=/opt/gait:${PYTHONPATH}

# Build the ament_python package.
RUN source /opt/ros/humble/setup.bash \
    && cd /opt/gait/ros2_ws \
    && colcon build --packages-select gait_perception

# Source ROS + the workspace on every shell/command.
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
