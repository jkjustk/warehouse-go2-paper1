"""PointCloud2 <-> numpy glue for the gait_perception nodes.

This is ROS plumbing, intentionally kept out of the research core. It wraps
`sensor_msgs_py.point_cloud2` so the nodes stay short and the algorithm code in
`gait_visibility` never has to touch message types.
"""
from __future__ import annotations

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header


def read_xyz(msg: PointCloud2, with_time_field: str = "") -> tuple:
    """Read (points (N,3), times (N,) or None) from a PointCloud2.

    If `with_time_field` names an existing per-point time field (e.g. 't' or
    'timestamp' or 'time'), the per-point relative/absolute times are returned too.
    """
    fields = ["x", "y", "z"]
    have_t = with_time_field and any(f.name == with_time_field for f in msg.fields)
    if have_t:
        fields.append(with_time_field)
    arr = pc2.read_points_numpy(msg, field_names=fields, skip_nans=True)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, len(fields))
    pts = arr[:, :3]
    times = arr[:, 3] if have_t else None
    return pts, times


def read_named(msg: PointCloud2, field_names) -> np.ndarray:
    """Read arbitrary float fields -> (N, len(field_names)) array."""
    arr = pc2.read_points_numpy(msg, field_names=list(field_names), skip_nans=True)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, len(field_names))
    return arr


def make_cloud(header: Header, names, data: np.ndarray) -> PointCloud2:
    """Build a float32 PointCloud2 from an (N, len(names)) array."""
    data = np.asarray(data, dtype=np.float32).reshape(len(data), len(names))
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(names)]
    return pc2.create_cloud(header, fields, data)


def make_xyz_origin_cloud(header: Header, points_world: np.ndarray,
                          origins_world: np.ndarray) -> PointCloud2:
    """Deskewed-cloud contract: x,y,z (world) + ox,oy,oz (per-point ray origin).

    Carrying the ray origin per point lets the visibility node reconstruct
    (origins, dirs, ranges) exactly, independent of where the cloud came from.
    """
    data = np.hstack([np.asarray(points_world, np.float32),
                      np.asarray(origins_world, np.float32)])
    return make_cloud(header, ["x", "y", "z", "ox", "oy", "oz"], data)
