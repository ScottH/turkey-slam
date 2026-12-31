#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Builds a coloured 3-D map (mesh + point cloud) from a finished run and its recording.

    tools/build_color_map.py <output_dir> <bag> [--out DIR] [--voxel 0.02] [--max-depth 4.0]

<output_dir> is what the ROS node (output_dir:=...) or run_vio wrote: estimate.tum (odometry pose
of every processed frame), keyframes_map.tum (the final, loop-corrected map keyframe poses) and
node_stats.json (the camera calibration it used). <bag> is the recording: the camera's hardware
depth (registered to the left IR camera) and, for colour, either the left IR image (grey, the
default) or the colour camera (--color, recorded with capture record_color:=true).

Colour from the colour camera: it is a separate sensor (own intrinsics, ~1–2 cm from the left
IR camera, its own exposure time). Each depth pixel is back-projected into 3-D, moved into the
colour camera at the colour frame's own time (its pose interpolated from the trajectory, so a
moving camera does not smear colour by the time offset), projected with the colour camera_info
(distortion included) and given that pixel's colour. Extrinsics from the recorded /tf_static.

Every frame is placed at its *final* pose:  T_map_body(t) = T_map_kf · T_odom_kf⁻¹ · T_odom(t)
with kf the nearest map keyframe in time (its pose after all loop closures, the odometry for the
short way from there). Frames are taken by motion (--every-m / --every-deg), skipped while the
camera turns fast (motion blur), and fused into a TSDF (Open3D's VoxelBlockGrid, Curless &
Levoy 1996, as in KinectFusion): the mesh is its zero crossing (marching cubes), coloured by the
images (IR grey until a colour stream is recorded).

It runs on all cores: a second process reads the recording (one thread) and cleans the depth and
registers the colour (a pool of threads), while this one fuses, each frame on all cores (Open3D).
Two processes because Open3D holds Python's global lock while it fuses. Frames stay in order.

Writes <out>/color_mesh.ply, <out>/color_cloud.ply (open in MeshLab, CloudCompare or the Open3D
viewer) and <out>/color_map_mcap/ (a ROS 2 MCAP bag: open its .mcap in Foxglove, 3D panel, topics
/map/color_cloud and /map/color_mesh, fixed frame map).
"""

import argparse
import bisect
import collections
import concurrent.futures
import json
import multiprocessing
import os
import pathlib
import queue
import resource
import struct
import sys
import threading
import time

import numpy as np


# --- poses ---------------------------------------------------------------------------------------

def quat_to_rot(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_tum(path):
    """TUM file → (times [ns, int], 4x4 world ← body poses). Times are kept as integer ns so
    they match image stamps exactly (a double in seconds loses the last digits)."""
    times, poses = [], []
    for line in pathlib.Path(path).read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        f = line.split()
        sec, _, frac = f[0].partition('.')
        times.append(int(sec) * 1_000_000_000 + int((frac + '000000000')[:9]))
        T = np.eye(4)
        T[:3, :3] = quat_to_rot(*map(float, f[4:8]))
        T[:3, 3] = list(map(float, f[1:4]))
        poses.append(T)
    return times, poses


def final_poses(out_dir):
    """Every processed frame's body pose in the final map frame, by frame time [ns]."""
    t_odom, T_odom = read_tum(out_dir / 'estimate.tum')
    t_kf, T_kf = read_tum(out_dir / 'keyframes_map.tum')
    odom_at = dict(zip(t_odom, T_odom))
    anchors = [(t, T_map, odom_at[t]) for t, T_map in zip(t_kf, T_kf) if t in odom_at]
    if not anchors:
        sys.exit('no map keyframe time found in estimate.tum: is this the same run?')
    a_t = [a[0] for a in anchors]
    out = {}
    for t, T in zip(t_odom, T_odom):
        i = bisect.bisect_left(a_t, t)
        cands = [j for j in (i - 1, i) if 0 <= j < len(anchors)]
        j = min(cands, key=lambda k: abs(a_t[k] - t))
        _, T_map_kf, T_odom_kf = anchors[j]
        out[t] = T_map_kf @ np.linalg.inv(T_odom_kf) @ T
    return out, len(anchors)


def camera_from_stats(out_dir):
    s = json.loads((out_dir / 'node_stats.json').read_text())['camera']
    fx, fy, cx, cy = s['left']['fx_fy_cx_cy'][:4]
    T_imu_left = np.array(s['T_imu_left'], dtype=float).reshape(4, 4)
    return s['width'], s['height'], (fx, fy, cx, cy), T_imu_left


# --- the recording -------------------------------------------------------------------------------

def peek_stamp(data):
    """header.stamp [ns] of a serialized (CDR) message that starts with a std_msgs/Header, without
    decoding the message: 4 bytes of encapsulation (byte 1: little endian?), then sec, nanosec."""
    sec, nanosec = struct.unpack_from('<iI' if data[1] & 1 else '>iI', data, 4)
    return sec * 1_000_000_000 + nanosec


def read_bag(bag, topics, keep=None):
    """Yields (topic, stamp_ns, msg) for the given topics. keep(topic, stamp_ns): only decode the
    messages it accepts (most images are not used; needs messages that start with a header)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=''),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    missing = [t for t in topics if t not in types]
    if missing:
        sys.exit(f'{bag}: no topic {missing} (recorded: {sorted(types)})')
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    classes = {t: get_message(types[t]) for t in topics}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if keep is not None and not keep(topic, peek_stamp(data)):
            continue
        msg = deserialize_message(data, classes[topic])
        yield topic, msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec, msg


def image_array(msg):
    """sensor_msgs/Image → numpy (mono8, 16UC1, rgb8/bgr8)."""
    enc = msg.encoding.lower()
    if enc in ('mono8', '8uc1'):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        return np.repeat(a[:, :, None], 3, axis=2)  # grey as RGB
    if enc in ('16uc1', 'mono16'):
        return np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
    if enc in ('rgb8', 'bgr8'):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        a = a.reshape(msg.height, msg.width, 3)
        return a[:, :, ::-1] if enc == 'bgr8' else a
    raise ValueError(f'image encoding {msg.encoding} not supported')


# --- the colour camera ---------------------------------------------------------------------------

def tf_static(bag):
    """All /tf_static edges: (parent, child) → 4x4 parent ← child."""
    edges = {}
    for _, _, msg in _tf_messages(bag):
        for tr in msg.transforms:
            q, t = tr.transform.rotation, tr.transform.translation
            T = np.eye(4)
            T[:3, :3] = quat_to_rot(q.x, q.y, q.z, q.w)
            T[:3, 3] = [t.x, t.y, t.z]
            edges[(tr.header.frame_id, tr.child_frame_id)] = T
    return edges


def _tf_messages(bag):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=''),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/tf_static']))
    while reader.has_next():
        _, data, _ = reader.read_next()
        yield None, None, deserialize_message(data, TFMessage)


def transform(edges, target, source):
    """4x4 target ← source through the static TF tree (breadth-first over both directions)."""
    graph = {}
    for (a, b), T in edges.items():
        graph.setdefault(a, []).append((b, T))                 # a ← b
        graph.setdefault(b, []).append((a, np.linalg.inv(T)))  # b ← a
    todo, seen = [(target, np.eye(4))], {target}
    while todo:
        frame, T_target_frame = todo.pop(0)
        if frame == source:
            return T_target_frame
        for nxt, T_frame_nxt in graph.get(frame, []):
            if nxt not in seen:
                seen.add(nxt)
                todo.append((nxt, T_target_frame @ T_frame_nxt))
    sys.exit(f'no static TF between {target} and {source} in the recording')


def pose_at(times, poses, t):
    """Pose at time t [ns] interpolated between processed frames (lerp + slerp)."""
    i = bisect.bisect_left(times, t)
    if i <= 0:
        return poses[times[0]]
    if i >= len(times):
        return poses[times[-1]]
    t0, t1 = times[i - 1], times[i]
    a = (t - t0) / max(t1 - t0, 1)
    T0, T1 = poses[t0], poses[t1]
    R = T0[:3, :3].T @ T1[:3, :3]
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-9:
        dR = np.eye(3)
    else:
        k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        th = a * ang
        dR = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    T = np.eye(4)
    T[:3, :3] = T0[:3, :3] @ dR
    T[:3, 3] = (1 - a) * T0[:3, 3] + a * T1[:3, 3]
    return T


def project_radtan(P, K, D):
    """Points in a camera frame (N x 3) → pixels with plumb-bob distortion (k1 k2 p1 p2 [k3])."""
    x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
    k1, k2, p1, p2, k3 = (list(D) + [0.0] * 5)[:5]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]


def register_color(depth_mm, K_depth, color, K_c, D_c, T_c_d, max_depth):
    """The colour camera's image resampled onto the depth image's pixels (black where a depth
    pixel has no depth or falls outside the colour image)."""
    h, w = depth_mm.shape
    v, u = np.mgrid[0:h, 0:w]
    z = depth_mm.astype(np.float64) * 1e-3
    ok = (z > 0.1) & (z < max_depth)
    P = np.stack([(u[ok] - K_depth[0, 2]) / K_depth[0, 0] * z[ok],
                  (v[ok] - K_depth[1, 2]) / K_depth[1, 1] * z[ok], z[ok]], axis=1)
    Pc = P @ T_c_d[:3, :3].T + T_c_d[:3, 3]
    front = Pc[:, 2] > 0.05
    uc, vc = project_radtan(Pc[front], K_c, D_c)
    ui, vi = np.round(uc).astype(int), np.round(vc).astype(int)
    inside = (ui >= 0) & (vi >= 0) & (ui < color.shape[1]) & (vi < color.shape[0])
    out = np.zeros((h, w, 3), np.uint8)
    rows, cols = v[ok][front][inside], u[ok][front][inside]
    out[rows, cols] = color[vi[inside], ui[inside]]
    return out


# --- depth clean-up -----------------------------------------------------------------------------

def drop_flying_pixels(depth_mm, rel_jump=0.04, grow=1):
    """Zero the depth at discontinuities: a pixel whose 3x3 neighbourhood spans more than
    rel_jump x its depth (or has a hole) mixes foreground and background ("flying pixels", the
    streaks behind every edge), then grow the removed area by `grow` pixels."""
    import cv2
    z = depth_mm.astype(np.float32)
    square = np.ones((3, 3), np.uint8)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    lo = cv2.erode(z, square, borderType=cv2.BORDER_REPLICATE)
    hi = cv2.dilate(z, square, borderType=cv2.BORDER_REPLICATE)
    bad = ((hi - lo > rel_jump * z) | (lo <= 0)).astype(np.uint8)
    if grow > 0:
        bad = cv2.dilate(bad, cross, iterations=grow)
    bad = bad.astype(bool)
    out = depth_mm.copy()
    out[bad] = 0
    return out


def in_small_piece(triangles, n_vertices, min_triangles):
    """For each triangle: is its connected piece (sharing vertices) under min_triangles? SciPy's
    connected components: 10x faster than Open3D's cluster_connected_triangles."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = np.concatenate([triangles[:, 0], triangles[:, 1]])
    b = np.concatenate([triangles[:, 1], triangles[:, 2]])
    edges = coo_matrix((np.ones(len(a), np.int32), (a, b)), (n_vertices, n_vertices)).tocsr()
    _, piece = connected_components(edges, directed=False)
    piece = piece[triangles[:, 0]]
    return np.bincount(piece)[piece] < min_triangles


def drop_fragments(mesh, min_triangles):
    """Remove connected pieces of the mesh smaller than min_triangles (spray, ghosts)."""
    if min_triangles <= 0 or len(mesh.triangles) == 0:
        return mesh, 0
    small = in_small_piece(np.asarray(mesh.triangles), len(mesh.vertices), min_triangles)
    mesh.remove_triangles_by_mask(small)
    mesh.remove_unreferenced_vertices()
    return mesh, int(small.sum())


# --- selection by motion -------------------------------------------------------------------------

def select_frames(poses, every_m, every_deg, max_rate_deg_s):
    """Frame times to fuse: a new one once the camera moved every_m or turned every_deg, none
    while it turns faster than max_rate_deg_s (motion blur, rolling exposure)."""
    times = sorted(poses)
    chosen, last = [], None
    for k, t in enumerate(times):
        T = poses[t]
        if k > 0:
            dt = (t - times[k - 1]) * 1e-9
            R = poses[times[k - 1]][:3, :3].T @ T[:3, :3]
            rate = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))) / max(dt, 1e-3)
            if rate > max_rate_deg_s:
                continue
        if last is not None:
            d = np.linalg.norm(T[:3, 3] - last[:3, 3])
            R = last[:3, :3].T @ T[:3, :3]
            ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            if d < every_m and ang < every_deg:
                continue
        chosen.append(t)
        last = T
    return chosen


# --- Foxglove ------------------------------------------------------------------------------------

def simplified(mesh, max_triangles, cell):
    """The mesh with at most max_triangles: vertices merged per cell, the cell grown until it
    fits. A single pass, 15x faster than quadric decimation; good enough for a preview."""
    out = mesh
    while len(out.triangles) > max_triangles:
        out = mesh.simplify_vertex_clustering(cell)
        cell *= max(1.1, 1.03 * (len(out.triangles) / max_triangles) ** 0.5)
    return out


def serialize_marker(marker, points, colors):
    """CDR bytes of a visualization_msgs/Marker with these points (N x 3) and RGB colours, for
    millions of points: rclpy needs a Python object for each. Serializes the marker with one
    point and colour and replaces those by the arrays (both are plain little-endian numbers, and
    the lengths change by multiples of 8 bytes, so the alignment of what follows stays)."""
    from geometry_msgs.msg import Point
    from rclpy.serialization import serialize_message
    from std_msgs.msg import ColorRGBA
    if len(points) == 0:
        marker.points, marker.colors = [], []
        return serialize_message(marker)
    xyz, rgba = (1.2345e101, -5.4321e102, 9.8765e103), (0.123, 0.456, 0.789, 0.321)
    marker.points = [Point(x=xyz[0], y=xyz[1], z=xyz[2])]
    marker.colors = [ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])]
    data = serialize_message(marker)
    p, c = struct.pack('<3d', *xyz), struct.pack('<I4f', 1, *rgba)
    i = data.index(p)
    n = data.rindex(struct.pack('<I', 1), 0, i)  # the point count; 0 or 4 bytes padding after it
    assert i - n in (4, 8) and data[i + len(p):i + len(p) + len(c)] == c
    count = struct.pack('<I', len(points))
    rgba = np.ones((len(colors), 4), '<f4')
    rgba[:, :3] = colors
    return b''.join([data[:n], count, data[n + 4:i], np.asarray(points, '<f8').tobytes(), count,
                     rgba.tobytes(), data[i + len(p) + len(c):]])


def write_mcap(path, mesh, cloud, stamp_ns, cell, frame='map', max_triangles=600_000,
               cloud_voxel=0.03):
    """A ROS 2 MCAP that Foxglove opens directly (3D panel): /map/color_cloud
    (sensor_msgs/PointCloud2, x y z rgb) and /map/color_mesh (visualization_msgs/Marker,
    TRIANGLE_LIST with per-vertex colours). Both thinned (mesh simplified to
    max_triangles from cells of `cell` m, cloud to one point per cloud_voxel) so the file stays small enough for Foxglove to load quickly;
    the full resolution is in the PLY files. Stamped stamp_ns (the run's last frame); the cloud
    is repeated 1 s later so that the recording has a length."""
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import PointCloud2, PointField
    from visualization_msgs.msg import Marker
    path = pathlib.Path(path)
    if path.exists():
        import shutil
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for i, (name, typ) in enumerate((('/map/color_cloud', 'sensor_msgs/msg/PointCloud2'),
                                     ('/map/color_mesh', 'visualization_msgs/msg/Marker'))):
        writer.create_topic(rosbag2_py.TopicMetadata(id=i, name=name, type=typ,
                                                     serialization_format='cdr'))
    # Point cloud: float32 x y z + packed rgb (the PCL / RViz / Foxglove convention).
    cloud = cloud.voxel_down_sample(cloud_voxel)
    pts = np.asarray(cloud.points, dtype=np.float32)
    rgb = (np.asarray(cloud.colors) * 255).astype(np.uint32)
    packed = ((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]).view(np.float32)
    data = np.column_stack([pts, packed]).astype(np.float32)
    pc = PointCloud2()
    pc.header.frame_id = frame
    pc.height, pc.width = 1, len(data)
    pc.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                 for i, n in enumerate(('x', 'y', 'z', 'rgb'))]
    pc.point_step, pc.row_step, pc.is_dense = 16, 16 * len(data), True
    pc.data = data.tobytes()
    for ns in (stamp_ns, stamp_ns + 1_000_000_000):
        pc.header.stamp.sec, pc.header.stamp.nanosec = divmod(ns, 1_000_000_000)
        writer.write('/map/color_cloud', serialize_message(pc), ns)
    # Mesh as one triangle-list marker.
    mesh = simplified(mesh, max_triangles, cell)
    v = np.asarray(mesh.vertices)
    c = np.asarray(mesh.vertex_colors)
    tri = np.asarray(mesh.triangles).reshape(-1)
    m = Marker()
    m.header.frame_id = frame
    m.header.stamp.sec, m.header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
    m.ns, m.id, m.type, m.action = 'color_mesh', 0, Marker.TRIANGLE_LIST, Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x = m.scale.y = m.scale.z = 1.0
    m.color.a = 1.0
    writer.write('/map/color_mesh', serialize_marker(m, v[tri], c[tri]), stamp_ns)
    del writer
    return True


def color_calibration(a):
    """The colour camera's intrinsics, distortion and T_depth_color (from /tf_static)."""
    info_topic = a.color_topic.rsplit('/', 1)[0] + '/camera_info'
    info = next((m for _, _, m in read_bag(a.bag, {info_topic})), None)
    if info is None:
        sys.exit(f'no {info_topic}: record with capture record_color:=true')
    if info.distortion_model not in ('plumb_bob', 'rational_polynomial', ''):
        print(f'  warning: colour distortion model {info.distortion_model}: using its first five '
              'coefficients as plumb-bob')
    K_c = np.array(info.k, dtype=float).reshape(3, 3)
    T_d_c = transform(tf_static(a.bag), a.depth_frame, info.header.frame_id)
    return K_c, list(info.d), T_d_c, info.header.frame_id


def snapper(chosen, tol_ns=5_000_000):
    """Stamp → the chosen frame time within tol_ns, or None. Image stamps and trajectory times
    differ slightly: the depth and IR stamps by ~1 µs, a TUM file's by its double precision."""
    chosen = sorted(chosen)

    def snap(ns):
        i = bisect.bisect_left(chosen, ns)
        best = min((chosen[j] for j in (i - 1, i) if 0 <= j < len(chosen)),
                   key=lambda t: abs(t - ns), default=None)
        return best if best is not None and abs(best - ns) <= tol_ns else None
    return snap


def frame_pairs(a, chosen, max_offset_ns=70_000_000):
    """Yields (frame time, depth, image, image stamp) for the chosen frames in one pass over the
    recording. IR mode: the left IR image of the same frame. Colour mode: the colour frame
    nearest in time (within max_offset_ns); only a few frames are buffered."""
    snap = snapper(chosen)
    if not a.color:
        pending = {}
        for topic, ns, msg in read_bag(a.bag, {a.image_topic, a.depth_topic},
                                       lambda _, ns: snap(ns) is not None):
            t = snap(ns)
            slot = pending.setdefault(t, {})
            slot[topic] = (ns, image_array(msg))
            if len(slot) == 2:
                del pending[t]
                img_ns, img = slot[a.image_topic]
                yield t, slot[a.depth_topic][1], img, img_ns
        return
    colors = []   # recent (stamp, image), oldest first
    waiting = []  # depth frames waiting for a colour frame later than them: (stamp, depth)

    def best(ns):
        cands = [c for c in colors if abs(c[0] - ns) <= max_offset_ns]
        return min(cands, key=lambda c: abs(c[0] - ns)) if cands else None

    for topic, ns, msg in read_bag(a.bag, {a.depth_topic, a.color_topic},
                                   lambda t, ns: t == a.color_topic or snap(ns) is not None):
        if topic == a.depth_topic:
            t = snap(ns)
            if t is not None:
                waiting.append((t, image_array(msg)))
            continue
        colors.append((ns, image_array(msg)))
        del colors[:-6]  # ~0.4 s at 15 Hz
        # A depth frame is decided once a colour frame later than it has arrived: the nearest
        # colour frame is then either that one or one already buffered.
        still = []
        for d_ns, depth in waiting:
            if ns >= d_ns:
                c = best(d_ns)
                if c is not None:
                    yield d_ns, depth, c[1], c[0]
            else:
                still.append((d_ns, depth))
        waiting = still
    for d_ns, depth in waiting:
        c = best(d_ns)
        if c is not None:
            yield d_ns, depth, c[1], c[0]


# --- threads and processes -----------------------------------------------------------------------

def read_ahead(items, size):
    """The same items, produced by a thread of its own, at most `size` waiting. An error in the
    producer is raised here; when the consumer stops early, the producer stops too."""
    q, stop, end = queue.Queue(size), threading.Event(), object()

    def put(x):
        while not stop.is_set():
            try:
                return q.put(x, timeout=0.1)
            except queue.Full:
                pass

    def produce():
        try:
            for x in items:
                put((x, None))
                if stop.is_set():
                    return
            put((end, None))
        except BaseException as error:  # incl. SystemExit (missing topic): raise it in the consumer
            put((end, error))

    threading.Thread(target=produce, daemon=True).start()
    try:
        while True:
            x, error = q.get()
            if error is not None:
                raise error
            if x is end:
                return
            yield x
    finally:
        stop.set()


def prepared(items, fn, workers):
    """fn(item) for every item, computed on `workers` threads (numpy and OpenCV release the GIL),
    in the items' order. At most 2 x workers results are held, so memory does not grow."""
    pending = collections.deque()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for item in read_ahead(items, workers):
            pending.append(pool.submit(fn, item))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _produce(fn, args, q):
    try:
        for x in fn(*args):
            q.put((x, None, False))
        q.put((None, None, True))
    except BaseException as error:  # incl. SystemExit (missing topic): raised in the consumer
        q.put((None, error, True))


def in_process(fn, args, size=8):
    """The items of the generator fn(*args), run in a process of its own (fn: top level, args and
    items picklable), at most `size` waiting. Errors in it are raised here, also if it dies."""
    ctx = multiprocessing.get_context('spawn')  # not fork: this process has threads already
    q = ctx.Queue(size)
    process = ctx.Process(target=_produce, args=(fn, args, q), daemon=True)
    process.start()
    try:
        while True:
            try:
                x, error, last = q.get(timeout=1.0)
            except queue.Empty:
                if process.is_alive() or not q.empty():
                    continue
                raise RuntimeError(f'the reading process died (exit code {process.exitcode}: '
                                   '-9 means out of memory)') from None
            if error is not None:
                raise error
            if last:
                return
            yield x
    finally:
        process.terminate()
        process.join()


def tiles(keys, max_blocks):
    """Boxes [lo, hi) that split the block coordinates (N x 3) into parts of at most max_blocks,
    halving the longest side at the median."""
    todo = [(keys, keys.min(axis=0), keys.max(axis=0) + 1)] if len(keys) else []
    while todo:
        part, lo, hi = todo.pop()
        axis = int(np.argmax(part.max(axis=0) - part.min(axis=0)))
        if len(part) <= max_blocks or part[:, axis].max() == part[:, axis].min():
            yield lo, hi
            continue
        cut = min(int(np.median(part[:, axis])) + 1, int(part[:, axis].max()))  # none is empty
        below = part[:, axis] < cut
        mid_hi, mid_lo = hi.copy(), lo.copy()
        mid_hi[axis] = mid_lo[axis] = cut
        todo += [(part[below], lo, mid_hi), (part[~below], mid_lo, hi)]


class Fusion:
    """TSDF fusion on all cores: Open3D's VoxelBlockGrid (float TSDF, 16-bit weight and colour in
    hashed 16³ blocks: a third of the memory of ScalableTSDFVolume)."""

    def __init__(self, K, voxel, trunc, max_depth):
        import open3d as o3d
        import open3d.core as o3c
        self.o3c, self.image = o3c, o3d.t.geometry.Image
        # Open3D truncates projected pixel coordinates here instead of rounding them; half a
        # pixel more makes it the nearest pixel (without it surfaces are 2-4 mm off at 3 m).
        K = np.array(K, dtype=np.float64)
        K[0, 2] += 0.5
        K[1, 2] += 0.5
        self.K = o3c.Tensor(K)
        self.range = (1000.0, max_depth, trunc / voxel)  # depth scale, max, truncation [voxels]
        self.voxel = voxel
        self._new_grid = lambda blocks: o3d.t.geometry.VoxelBlockGrid(
            ('tsdf', 'weight', 'color'), (o3c.float32, o3c.uint16, o3c.uint16), ((1), (1), (3)),
            voxel, 16, blocks, o3c.Device('CPU:0'))
        self.grid = self._new_grid(4000)

    def integrate(self, depth_mm, rgb, T_map_camera):
        """Fuse one frame; False if it has no depth in range (Open3D looks at every 4th pixel to
        find the blocks a frame touches, and raises an error when there are none)."""
        seen = depth_mm[::4, ::4]
        if not ((seen > 0) & (seen < self.range[0] * self.range[1])).any():
            return False
        T = self.o3c.Tensor(np.linalg.inv(T_map_camera))
        depth, color = self.image(self.o3c.Tensor(depth_mm)), self.image(self.o3c.Tensor(rgb))
        blocks = self.grid.compute_unique_block_coordinates(depth, self.K, T, *self.range)
        self.grid.integrate(blocks, depth, color, self.K, self.K, T, *self.range)
        return True

    def mesh(self, max_blocks=8000):
        """The surface, extracted in tiles of about max_blocks blocks: Open3D's extraction needs a
        table of 64 kB per block and crashes when that passes 2 GB (32 768 blocks, reached by a
        300 m loop at 2 cm). Each tile also sees the blocks around it, keeps the triangles whose
        centre is inside it, and shares its border vertices with its neighbours exactly."""
        import open3d as o3d
        hashmap = self.grid.hashmap()
        index = hashmap.active_buf_indices().to(self.o3c.int64).numpy()
        keys = hashmap.key_tensor().numpy()[index]
        # Copied with numpy (whole blocks; the same memory): Open3D's indexing is 10x slower.
        values = [v.numpy() for v in hashmap.value_tensors()]
        vertices, colors, triangles, border = [], [], [], []
        size, n = 16 * self.voxel, 0
        for lo, hi in tiles(keys, max_blocks):
            inside = np.flatnonzero(((keys >= lo - 1) & (keys < hi + 1)).all(axis=1))
            part = self._new_grid(len(inside))
            part.hashmap().insert(self.o3c.Tensor(keys[inside]),
                                  [self.o3c.Tensor(v[index[inside]]) for v in values])
            # Weight threshold 0: also surfaces seen in one frame only (default 3: dropped).
            mesh = part.extract_triangle_mesh(0.0)
            if 'indices' not in mesh.triangle or len(mesh.triangle.indices) == 0:
                continue
            v, t = mesh.vertex.positions.numpy(), mesh.triangle.indices.numpy()
            centre = v[t].mean(axis=1, dtype=np.float64)
            t = t[((centre >= lo * size) & (centre < hi * size)).all(axis=1)]
            used = np.zeros(len(v), bool)
            used[t] = True
            t = (np.cumsum(used) - 1)[t]
            v = v[used]
            vertices.append(v)
            colors.append(mesh.vertex.colors.numpy()[used])
            triangles.append(t + n)
            border.append((np.minimum(abs(v - lo * size), abs(v - hi * size))
                           < 1.01 * self.voxel).any(axis=1))
            n += len(v)
        out = o3d.geometry.TriangleMesh()
        if n == 0:
            return out
        v, t = np.concatenate(vertices), np.concatenate(triangles)
        # Neighbouring tiles computed their common vertices from the same voxels: same bits.
        near = np.flatnonzero(np.concatenate(border))
        _, first, same = np.unique(v[near], axis=0, return_index=True, return_inverse=True)
        final = np.arange(n)
        final[near] = near[first][same.reshape(-1)]
        kept = final == np.arange(n)
        out.vertices = o3d.utility.Vector3dVector(v[kept].astype(np.float64))
        out.vertex_colors = o3d.utility.Vector3dVector(
            np.concatenate(colors)[kept].astype(np.float64).clip(0, 1))
        out.triangles = o3d.utility.Vector3iVector((np.cumsum(kept) - 1)[final[t]].astype(np.int32))
        return out


def prepared_frames(a, chosen, poses, K_depth, T_imu_left, calibration):
    """(cleaned depth, colour per depth pixel, T_map_camera) of the chosen frames, in order.
    calibration: the colour camera's (K, D, T_depth_color), None for the IR image."""
    times = sorted(poses)
    if a.color:
        K_c, D_c, T_d_c = calibration

    def prepare(frame):
        ns, depth, image, image_ns = frame
        depth = np.ascontiguousarray(depth)
        if a.edge_jump > 0:
            depth = drop_flying_pixels(depth, a.edge_jump)
        T_map_d = poses[ns] @ T_imu_left
        if a.color:
            # The colour camera at the colour frame's own time: no smear from the time offset.
            T_map_c = pose_at(times, poses, image_ns) @ T_imu_left @ T_d_c
            image = register_color(depth, K_depth, image, K_c, D_c,
                                   np.linalg.inv(T_map_c) @ T_map_d, a.max_depth)
        color = np.ascontiguousarray(image)
        if color.shape[:2] != depth.shape[:2]:
            sys.exit(f'{a.image_topic} {color.shape[:2]} and {a.depth_topic} {depth.shape[:2]} '
                     'differ: the colour image must be registered to the depth')
        return depth, color, T_map_d

    return prepared(frame_pairs(a, chosen), prepare, max(1, a.threads))


# --- main ----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('output_dir', type=pathlib.Path)
    ap.add_argument('bag', type=pathlib.Path)
    ap.add_argument('--out', type=pathlib.Path, help='default: <output_dir>/color_map')
    ap.add_argument('--image-topic', default='/camera/left_ir/image_raw',
                    help='grey colour source (IR mode): the left IR image')
    ap.add_argument('--depth-topic', default='/camera/depth/image_raw')
    ap.add_argument('--color', action='store_true',
                    help='colour from the colour camera (--color-topic) instead of the IR image')
    ap.add_argument('--color-topic', default='/camera/color/image_raw')
    ap.add_argument('--depth-frame', default='camera_left_ir_optical_frame',
                    help='TF frame of the depth image (registered to the left IR camera)')
    ap.add_argument('--voxel', type=float, default=0.02, help='TSDF voxel [m]')
    ap.add_argument('--trunc', type=float, default=0.0, help='TSDF truncation [m] (0: 4 voxels)')
    ap.add_argument('--max-depth', type=float, default=4.0,
                    help='ignore depth beyond [m]: stereo depth error grows with z²')
    ap.add_argument('--edge-jump', type=float, default=0.04,
                    help='drop depth at jumps > this fraction of the depth (flying pixels); 0: off')
    ap.add_argument('--min-fragment', type=int, default=2000,
                    help='remove mesh pieces with fewer triangles (spray); 0: keep all')
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 1,
                    help='threads that prepare frames (fusing uses all cores, or OMP_NUM_THREADS)')
    ap.add_argument('--every-m', type=float, default=0.10)
    ap.add_argument('--every-deg', type=float, default=5.0)
    ap.add_argument('--max-rate-deg-s', type=float, default=60.0)
    a = ap.parse_args()
    try:
        import open3d as o3d
    except ImportError:
        sys.exit('needs Open3D: in the dev image run it with /opt/open3d/bin/python')
    out = a.out or a.output_dir / 'color_map'
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    poses, n_anchor = final_poses(a.output_dir)
    width, height, (fx, fy, cx, cy), T_imu_left = camera_from_stats(a.output_dir)
    chosen = select_frames(poses, a.every_m, a.every_deg, a.max_rate_deg_s)
    print(f'{len(poses)} frames with a pose, {n_anchor} map keyframes as anchors; '
          f'{len(chosen)} frames to fuse (by motion)')

    fused = 0
    times = sorted(poses)
    K_depth = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    volume = Fusion(K_depth, a.voxel, a.trunc or 4 * a.voxel, a.max_depth)
    calibration = None
    if a.color:
        *calibration, color_frame_id = color_calibration(a)
        T_d_c = calibration[2]
        print(f'colour from {a.color_topic} ({color_frame_id}), '
              f'{np.linalg.norm(T_d_c[:3, 3]) * 100:.1f} cm from the depth camera')

    for depth, color, T_map_d in in_process(
            prepared_frames, (a, chosen, poses, K_depth, T_imu_left, calibration)):
        if not volume.integrate(depth, color, T_map_d):
            continue
        fused += 1
        if fused % 200 == 0:
            print(f'  {fused}/{len(chosen)} fused ({time.time() - t_start:.0f} s)')
    t_fuse = time.time() - t_start
    mesh = volume.mesh()
    del volume  # its memory is needed for the mesh clean-up and the export
    t_mesh = time.time() - t_start - t_fuse
    mesh, n_dropped = drop_fragments(mesh, a.min_fragment)
    mesh.compute_vertex_normals()
    # The cloud: the cleaned mesh's vertices (the TSDF's own cloud keeps the fragments).
    cloud = o3d.geometry.PointCloud(mesh.vertices)
    cloud.colors = mesh.vertex_colors
    o3d.io.write_triangle_mesh(str(out / 'color_mesh.ply'), mesh)
    o3d.io.write_point_cloud(str(out / 'color_cloud.ply'), cloud)
    has_mcap = write_mcap(out / 'color_map_mcap', mesh, cloud, times[-1], 2 * a.voxel)
    stats = {'frames_with_pose': len(poses), 'frames_fused': fused, 'voxel_m': a.voxel,
             'max_depth_m': a.max_depth, 'edge_jump': a.edge_jump,
             'fragment_triangles_dropped': n_dropped, 'mesh_vertices': len(mesh.vertices),
             'mesh_triangles': len(mesh.triangles), 'cloud_points': len(cloud.points),
             'threads': a.threads, 'fuse_s': round(t_fuse, 1), 'extract_s': round(t_mesh, 1),
             'peak_memory_gb': round(  # this process + the reading one (its peak is earlier)
                 sum(resource.getrusage(who).ru_maxrss for who in
                     (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) * 1024 / 1e9, 1),
             'total_s': round(time.time() - t_start, 1)}
    (out / 'color_map.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(f'{fused} frames fused in {t_fuse:.0f} s, {stats["total_s"]:.0f} s in total, peak memory '
          f'{stats["peak_memory_gb"]} GB; mesh {len(mesh.vertices)} vertices / '
          f'{len(mesh.triangles)} triangles, cloud {len(cloud.points)} points → {out}'
          + (' (+ color_map_mcap/ for Foxglove)' if has_mcap else ''))


if __name__ == '__main__':
    main()
