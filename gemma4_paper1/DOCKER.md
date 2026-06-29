# Running the Paper-1 ROS 2 package in Docker (Windows / macOS / Linux)

You don't need Ubuntu or a native ROS install — the official `ros:humble` image has
ROS 2 Humble + `rclpy` + the standard message packages. This folder ships a turnkey
`Dockerfile` that bakes the project in, sets `PYTHONPATH`, pins a compatible scipy, and
pre-builds the ament package.

## 1. Prerequisite
Install **Docker Desktop** (Windows/macOS) or Docker Engine (Linux). On Windows it uses
the WSL2 backend automatically.

## 2. Build the image
Open a terminal **in the project root** — the folder that directly contains this
`Dockerfile`, `ros2_ws/`, `gait_visibility/`, `isaac/`. (If you extracted the zip, that
may be `gemma4_paper1\gemma4_paper1`.)

```bash
docker build -t gait-paper1 .
```

## 3. Use it

```bash
# interactive shell, ROS + workspace already sourced:
docker run -it --rm gait-paper1

# fastest proof the build is sound (node logic, no data source needed):
docker run -it --rm gait-paper1 python3 /opt/gait/tests/smoke_ros_nodes.py

# run a single node (prints its banner, then idles waiting for input topics):
docker run -it --rm gait-paper1 ros2 run gait_perception visibility_field_node

# bring up the whole perception graph (idles until a bag/Isaac feeds the topics):
docker run -it --rm gait-paper1 ros2 launch gait_perception pipeline.launch.py enable_metrics:=true
```

Or with compose: `docker compose build` then `docker compose run --rm gait`.

## 4. Feeding real data
The nodes start and then wait for a source publishing `/utlidar/cloud_points`,
`/high_state`, `/odom`. Provide one of:

```bash
# replay a recorded bag (mount it in):
docker run -it --rm -v C:\path\to\bags:/bags gait-paper1 \
  ros2 launch gait_perception pipeline.launch.py source:=bag bag_path:=/bags/go2_aisle

# or generate from Isaac Sim (separate, GPU-required install; see isaac/)
```

## Notes / gotchas
- **Empty `/work`?** If you bind-mounted a folder and the nodes can't be found, the mount
  path didn't point at the project root. Either rebuild with the baked-in `COPY` (no mount),
  or mount the folder that *directly* contains `ros2_ws/`.
- **Don't `pip install` newer numpy.** The image's numpy 1.21 matches ROS's compiled ABI;
  scipy is pinned `<1.11` to respect that. Upgrading numpy can break `rclpy`/message imports.
- **`colcon` error flood mentioning numpy/distutils/Cython** means colcon was run from the
  wrong directory (it scanned site-packages). Always `cd /opt/gait/ros2_ws` first — the
  image already does this at build time.
- **`high_state_adapter`** needs the `unitree_go` messages (from `unitree_ros2`), which are
  not in the base image. It's only needed for a real Go2 `/high_state` stream; skip it for
  bag/Isaac testing (the launch file still brings up the rest).
- **GUI/Isaac** are not covered by this image; Isaac Sim needs its own NVIDIA-GPU install.

## Verification status of this Dockerfile
Written and reviewed but **not executed in the build environment** (no Docker-in-Docker
there). The ROS-free core and all unit/smoke tests are verified on Ubuntu 22.04 + Py 3.10;
the Docker recipe follows the official `ros:humble` usage. If `docker build` errors on your
machine, paste the output and it can be adjusted.
