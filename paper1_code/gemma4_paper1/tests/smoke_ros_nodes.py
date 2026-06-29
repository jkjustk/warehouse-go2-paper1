"""Stub-based LOGIC smoke test for the gait_perception ROS2 nodes.

IMPORTANT — what this does and does NOT do:
  * DOES: fake the ROS layer (rclpy, message types, sensor_msgs_py.point_cloud2) so each
    node can be imported, constructed, and have its callbacks driven with synthetic data,
    flowing through to the REAL gait_visibility core. This exercises node glue that was
    previously only syntax-checked: parameter declarations, message-field access,
    PointCloud2<->numpy conversion logic, and the wiring into the core.
  * DOES NOT: run a real ROS2 runtime. There is no DDS, no real serialization, no
    pub/sub transport, no QoS, no executor. A real ROS2 Humble machine is still required
    to validate those. This is a functional logic test, not a ROS integration test.

Run:  python tests/smoke_ros_nodes.py
"""
from __future__ import annotations

import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "ros2_ws", "src", "gait_perception")
ISAAC = os.path.join(ROOT, "isaac")
for pth in (ROOT, PKG, ISAAC):
    sys.path.insert(0, pth)


# ============================ ROS STUBS ==================================== #
def _mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    return m


# --- rclpy ---------------------------------------------------------------- #
rclpy = _mod("rclpy")
rclpy.init = lambda *a, **k: None
rclpy.shutdown = lambda *a, **k: None
rclpy.spin = lambda *a, **k: None

_LOG = []


class _Logger:
    def info(self, *a, **k): _LOG.append(("info", a[0] if a else ""))
    def warn(self, *a, **k): _LOG.append(("warn", a[0] if a else ""))
    def error(self, *a, **k): _LOG.append(("error", a[0] if a else ""))


class _Time:
    def __init__(self, t=0.0):
        self.sec = int(t); self.nanosec = int((t - int(t)) * 1e9)
    def to_msg(self): return self


class _Clock:
    def __init__(self): self.t = 1000.0
    def now(self): self.t += 0.005; return _Time(self.t)


class _Param:
    def __init__(self, v): self.value = v


class _Pub:
    def __init__(self): self.msgs = []
    def publish(self, m): self.msgs.append(m)


rclpy_node = _mod("rclpy.node")


class Node:
    def __init__(self, name):
        self._name = name
        self._params = {}
        self.pubs = {}
        self.subs = {}
        self.timers = []
        self.services = {}
        self._clock = _Clock()
        self._log = _Logger()
    def declare_parameter(self, name, default): self._params[name] = default; return _Param(default)
    def get_parameter(self, name): return _Param(self._params.get(name))
    def create_publisher(self, mtype, topic, qos): p = _Pub(); self.pubs[topic] = p; return p
    def create_subscription(self, mtype, topic, cb, qos): self.subs[topic] = cb; return cb
    def create_timer(self, period, cb): self.timers.append(cb); return cb
    def create_service(self, stype, name, cb): self.services[name] = cb; return cb
    def get_logger(self): return self._log
    def get_clock(self): return self._clock


rclpy_node.Node = Node

rclpy_qos = _mod("rclpy.qos")
rclpy_qos.qos_profile_sensor_data = 10


class QoSProfile:
    def __init__(self, depth=1): self.depth = depth; self.durability = None


class DurabilityPolicy:
    TRANSIENT_LOCAL = "transient_local"


rclpy_qos.QoSProfile = QoSProfile
rclpy_qos.DurabilityPolicy = DurabilityPolicy


# --- messages ------------------------------------------------------------- #
class _Bag:
    """generic message: attributes settable freely."""
    def __init__(self, **kw): self.__dict__.update(kw)


def _vec(): return _Bag(x=0.0, y=0.0, z=0.0)
def _quat(): return _Bag(x=0.0, y=0.0, z=0.0, w=1.0)


std_msgs = _mod("std_msgs"); std_msgs_msg = _mod("std_msgs.msg")


class Header:
    def __init__(self): self.stamp = _Time(0.0); self.frame_id = ""


class Float32:
    def __init__(self, data=0.0): self.data = float(data)


class Int32:
    def __init__(self, data=0): self.data = int(data)


std_msgs_msg.Header = Header; std_msgs_msg.Float32 = Float32; std_msgs_msg.Int32 = Int32

sensor_msgs = _mod("sensor_msgs"); sensor_msgs_msg = _mod("sensor_msgs.msg")


class Imu:
    def __init__(self):
        self.header = Header(); self.orientation = _quat()
        self.angular_velocity = _vec(); self.linear_acceleration = _vec()


class JointState:
    def __init__(self):
        self.header = Header(); self.name = []; self.position = []; self.velocity = []


class PointField:
    FLOAT32 = 7
    def __init__(self, name="", offset=0, datatype=7, count=1):
        self.name = name; self.offset = offset; self.datatype = datatype; self.count = count


class PointCloud2:
    def __init__(self):
        self.header = Header(); self.fields = []; self._data = np.zeros((0, 0))


sensor_msgs_msg.Imu = Imu; sensor_msgs_msg.JointState = JointState
sensor_msgs_msg.PointCloud2 = PointCloud2; sensor_msgs_msg.PointField = PointField

nav_msgs = _mod("nav_msgs"); nav_msgs_msg = _mod("nav_msgs.msg")


class Odometry:
    def __init__(self):
        self.header = Header(); self.pose = _Bag(pose=_Bag(position=_vec(), orientation=_quat()))


nav_msgs_msg.Odometry = Odometry

std_srvs = _mod("std_srvs"); std_srvs_srv = _mod("std_srvs.srv")


class Trigger:
    class Request: pass
    class Response:
        def __init__(self): self.success = False; self.message = ""


std_srvs_srv.Trigger = Trigger


# --- sensor_msgs_py.point_cloud2 (numpy-backed functional stub) ----------- #
sm_py = _mod("sensor_msgs_py"); sm_py_pc2 = _mod("sensor_msgs_py.point_cloud2")


def _read_points_numpy(msg, field_names, skip_nans=False):
    names = [f.name for f in msg.fields]
    cols = [names.index(n) for n in field_names]
    return np.asarray(msg._data)[:, cols]


def _create_cloud(header, fields, data):
    c = PointCloud2(); c.header = header; c.fields = list(fields)
    c._data = np.asarray(data, dtype=np.float64).reshape(len(data), len(fields))
    return c


sm_py_pc2.read_points_numpy = _read_points_numpy
sm_py_pc2.create_cloud = _create_cloud

# unitree_go msgs (for the high_state adapter)
unitree_go = _mod("unitree_go"); unitree_go_msg = _mod("unitree_go.msg")


class LowState:
    def __init__(self):
        self.imu_state = _Bag(quaternion=[1.0, 0.0, 0.0, 0.0],
                              gyroscope=[0.0, 0.0, 0.0], accelerometer=[0.0, 0.0, 9.81])
        self.motor_state = [_Bag(q=0.1 * i, dq=0.0) for i in range(12)]


unitree_go_msg.LowState = LowState


def _cloud(field_names, data, frame="odom"):
    c = PointCloud2(); c.fields = [PointField(name=n) for n in field_names]
    c._data = np.asarray(data, float).reshape(-1, len(field_names))
    c.header = Header(); c.header.frame_id = frame
    return c


# ============================ DRIVE THE NODES ============================== #
from gait_visibility.geometry import VoxelGrid
from gait_visibility.scene import build_default_scene
from gait_visibility.trajectory import static, trot
from gait_visibility.sensor import LidarSpec, scan

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}  {detail}")


def stamp(t):
    h = Header(); h.stamp = _Time(t); return h


# 1) high_state_adapter -------------------------------------------------------
import gait_perception.high_state_adapter as hsa
node = hsa.HighStateAdapter()
ls = LowState()
ls.imu_state.quaternion = [0.9239, 0.0, 0.3827, 0.0]   # ~45 deg about y (w,x,y,z)
node.on_high_state(ls)
imu_msgs = node.pubs["/imu/data"].msgs
js_msgs = node.pubs["/joint_states"].msgs
check("high_state_adapter publishes Imu", len(imu_msgs) == 1)
check("  IMU quaternion remapped (w,x,y,z)->(x,y,z,w)",
      abs(imu_msgs[0].orientation.w - 0.9239) < 1e-3 and abs(imu_msgs[0].orientation.y - 0.3827) < 1e-3)
check("  JointState has 12 joints", len(js_msgs) == 1 and len(js_msgs[0].position) == 12)

# 2) gait_phase_node ----------------------------------------------------------
import gait_perception.gait_phase_node as gpn
node = gpn.GaitPhaseNode()
fs = 100.0; f = 1.6
for i in range(160):
    t = i / fs
    th = np.deg2rad(5.0) * np.sin(2 * np.pi * f * t)   # pitch sinusoid
    m = Imu(); m.header = stamp(t)
    m.orientation.x = 0.0; m.orientation.y = np.sin(th / 2); m.orientation.z = 0.0; m.orientation.w = np.cos(th / 2)
    node.on_imu(m)
node.on_timer()
ph = node.pubs["/gait/phase"].msgs
bn = node.pubs["/gait/phase_bin"].msgs
check("gait_phase_node publishes phase", len(ph) >= 1 and 0.0 <= ph[-1].data < 2 * np.pi,
      f"phi={ph[-1].data:.2f}" if ph else "")
check("  phase bin in range", len(bn) >= 1 and 0 <= bn[-1].data < 8)

# 3) deskew_node --------------------------------------------------------------
import gait_perception.deskew_node as dsk
node = dsk.DeskewNode()
for i in range(20):                       # fill IMU + odom buffers
    t = 1000.0 + i * 0.01
    im = Imu(); im.header = stamp(t)
    node.on_imu(im)
    od = Odometry(); od.header = stamp(t); od.pose.pose.position.y = 0.01 * i
    node.on_odom(od)
pts = np.array([[1.0, 0.0, 0.0], [0.8, 0.1, 0.05], [1.2, -0.1, -0.02]])
cl = _cloud(["x", "y", "z"], pts); cl.header = stamp(1000.0 + 20 * 0.01)
node.on_cloud(cl)
out = node.pubs["/perception/deskewed"].msgs
check("deskew_node publishes deskewed cloud", len(out) == 1)
check("  cloud carries x,y,z,ox,oy,oz", len(out) == 1 and [f.name for f in out[0].fields] == ["x", "y", "z", "ox", "oy", "oz"])

# 4) visibility_field_node (the contribution) --------------------------------
import gait_perception.visibility_field_node as vfn
node = vfn.VisibilityFieldNode()
# build a realistic deskewed cloud from a core scan of a static pose
scene = build_default_scene(); spec = LidarSpec()
o, d, r = scan(static()[0], scene, spec)
ptsw = o + r[:, None] * d
deskewed = _cloud(["x", "y", "z", "ox", "oy", "oz"], np.hstack([ptsw, o]))
node.on_phase(Float32(0.5))
node.on_cloud(deskewed)
node.on_timer()
obs = node.pubs["/visibility/observed"].msgs
check("visibility_field_node integrates + publishes observed", len(obs) == 1 and obs[0]._data.shape[0] > 0,
      f"{obs[0]._data.shape[0]} voxels" if obs else "")
# exercise the JSON dump service
resp = node.services["~/dump_json"](Trigger.Request(), Trigger.Response())
check("  dump_json service returns success", resp.success, resp.message)

# 5) metrics_node  -- chain ground truth + the observed cloud from node 4 ----
import shelf_ground_truth_publisher as gtp
gt_node = gtp.GroundTruthPublisher()
import gait_perception.metrics_node as mn
node = mn.MetricsNode()
node.on_gt(gt_node.msg)                    # GT from the standalone publisher
node.on_observed(obs[0])                   # observed cloud produced by node 4
_LOG.clear()
node.on_log()
cov_logs = [m for lvl, m in _LOG if "coverage" in m]
check("metrics_node ingests GT + observed and logs coverage", len(cov_logs) >= 1,
      cov_logs[-1] if cov_logs else "no coverage log")

# ---------------------------------------------------------------------------
npass = sum(1 for _, ok, _ in results if ok)
print(f"\n{npass}/{len(results)} node-logic checks passed "
      f"(stub-based: ROS transport NOT exercised).")
sys.exit(0 if npass == len(results) else 1)
