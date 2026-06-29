#!/usr/bin/env bash
# Source ROS 2 Humble and the built workspace, then exec whatever command was given.
set -e
source /opt/ros/humble/setup.bash
if [ -f /opt/gait/ros2_ws/install/setup.bash ]; then
    source /opt/gait/ros2_ws/install/setup.bash
fi
export PYTHONPATH=/opt/gait:${PYTHONPATH}
exec "$@"
