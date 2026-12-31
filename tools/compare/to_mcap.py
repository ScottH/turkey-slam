#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One sequence of a finished comparison as an MCAP file for Foxglove.

    # inside the dev container (ROS sourced), after tools/compare/run.sh NAME:
    tools/compare/to_mcap.py /data/results/compare/NAME euroc_MH_01_easy [--start 0]

Writes <comparison>/mcap/<sequence>/: per system and trajectory kind the whole path aligned to the
ground truth (SE(3), as scored), the moving pose, and the position error over time. Open it with
tools/foxglove/turkey_compare_layout.json.

    /groundtruth/path, /groundtruth/pose
    /<system>/<odometry|online|final>/path | pose | error      error: std_msgs/Float64 [m]

--maps adds the 3-D maps that tools/compare/reconstruct.py measured (run it first; needs /opt/open3d,
so start this script with /opt/open3d/bin/python). sensor_msgs/PointCloud2 in the scan's frame, with
each point's distance to the laser scan as field `error`. Layout: turkey_compare_maps_layout.json.

    /scan                       the laser scan, ceiling removed (field `height`)
    /<system>/map               the map the system built itself
    /<system>/reconstruction    the same stereo fusion for everyone, along the system's final path
    /groundtruth/reconstruction ... along the true path
"""

import argparse
import json
import pathlib
import shutil
import sys

import numpy as np
import rosbag2_py
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.serialization import serialize_message
from std_msgs.msg import Float64

HERE = pathlib.Path(__file__).resolve().parent
KINDS = ('odometry', 'online', 'final')
PATH_POINTS = 1500
FRAME = 'map'


def read_tum(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    return np.loadtxt(path, ndmin=2)


def nearest(gt, times):
    i = np.clip(np.searchsorted(gt[:, 0], times), 1, len(gt) - 1)
    i -= np.abs(gt[i - 1, 0] - times) < np.abs(gt[i, 0] - times)
    return i, np.abs(gt[i, 0] - times) <= 0.01


def align(est, gt):
    """Positions of `est` in the ground-truth frame (Umeyama without scale) and their errors."""
    i, ok = nearest(gt, est[:, 0])
    a, b = est[ok, 1:4], gt[i[ok], 1:4]
    u, _, vt = np.linalg.svd((b - b.mean(0)).T @ (a - a.mean(0)))
    r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    p = (r @ (est[:, 1:4] - a.mean(0)).T).T + b.mean(0)
    return p, np.where(ok, np.linalg.norm(p - gt[i, 1:4], axis=1), np.nan)


def pose(t, p):
    m = PoseStamped()
    m.header.stamp = Time(sec=int(t), nanosec=int((t % 1) * 1e9))
    m.header.frame_id = FRAME
    m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, p)
    m.pose.orientation.w = 1.0
    return m


def cloud(points, field, values):
    """x y z and one more value per point."""
    from sensor_msgs.msg import PointCloud2, PointField
    m = PointCloud2()
    m.header.frame_id = FRAME
    m.height, m.width, m.is_dense = 1, len(points), True
    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, n in enumerate(('x', 'y', 'z', field))]
    m.point_step, m.row_step = 16, 16 * len(points)
    m.data = np.column_stack([points, values]).astype(np.float32).tobytes()
    return m


def map_clouds(comparison, sequence, start, runs):
    """[(topic, message)] of the laser scan and every map, thinned so that Foxglove stays quick."""
    import os

    import yaml
    from scipy.spatial import cKDTree
    sys.path.insert(0, str(HERE))
    import reconstruct as rc
    registry = yaml.safe_load((HERE.parent / 'benchmarks.yaml').read_text())
    dataset = next(s['dataset'] for s in registry['sequences'] + registry['held_out_sequences']
                   if s['name'] == sequence)
    data = pathlib.Path(os.environ.get('TURKEY_DATA', '/data')) / 'datasets' / dataset
    scan = rc.thin(rc.read_points(data / 'mav0/pointcloud0/data.ply'), 0.02)
    tree = cKDTree(scan)
    maps = []
    for file in sorted((comparison / 'maps' / sequence).glob('*.ply')):
        name, _, s = file.stem.rpartition('_s')
        if file.stem == 'truth' or s == str(start):
            maps.append((f"/{name or 'groundtruth'}/reconstruction",
                         rc.thin(rc.read_points(file), 0.03)))
    systems = yaml.safe_load((HERE / 'systems.yaml').read_text())['systems']
    for run in runs:
        folder = pathlib.Path(run['run'])
        for file in ('voxels.ply', 'map.ply'):
            if (folder / 'raw' / file).exists():
                final = rc.read_tum(folder / 'raw' / systems[run['system']]['outputs']['final'])
                T = rc.align(final, rc.read_tum(folder / 'groundtruth.tum'))
                points = rc.read_points(folder / 'raw' / file) @ T[:3, :3].T + T[:3, 3]
                # Same name as its trajectory: turkey_dense is Turkey with the voxel map on.
                maps.append((f"/{run['system'].replace('turkey_dense', 'turkey')}/map",
                             rc.thin(points, 0.02)))
    out = [(topic, cloud(p, 'error', tree.query(p, workers=-1)[0])) for topic, p in maps]
    # The systems hardly see the ceiling; in the scan it would hide the room from above.
    top = max(np.percentile(p[:, 2], 99.5) for _, p in maps) if maps else np.inf
    scan = rc.thin(scan[scan[:, 2] < top], 0.03)
    return [('/scan', cloud(scan, 'height', scan[:, 2])), *out]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('comparison', type=pathlib.Path)
    parser.add_argument('sequence')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--maps', action='store_true', help='add the 3-D maps (see above)')
    a = parser.parse_args()
    runs = [r for r in json.loads((a.comparison / 'plan.json').read_text())['runs']
            if r['sequence'] == a.sequence and r['start'] == a.start]
    if not runs:
        print(f'no runs of {a.sequence} from start frame {a.start}', file=sys.stderr)
        return 1
    out = a.comparison / 'mcap' / a.sequence
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(out), storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    messages, topics = [], []

    def add(topic, kind, stamped):
        writer.create_topic(rosbag2_py.TopicMetadata(
            id=len(topics), name=topic, type=kind, serialization_format='cdr'))
        topics.append(topic)
        messages.extend((t, topic, m) for t, m in stamped)

    def add_track(prefix, times, points):
        path = Path()
        path.header.frame_id = FRAME
        every = max(1, len(times) // PATH_POINTS)
        path.poses = [pose(t, p) for t, p in zip(times[::every], points[::every])]
        path.header.stamp = pose(first, points[0]).header.stamp
        add(f'{prefix}/path', 'nav_msgs/msg/Path', [(first, path)])
        add(f'{prefix}/pose', 'geometry_msgs/msg/PoseStamped',
            [(t, pose(t, p)) for t, p in zip(times, points)])

    frames = (pathlib.Path(runs[0]['prepared']) / 'frames.txt').read_text().split()
    first, last = int(frames[0]) / 1e9, int(frames[-1]) / 1e9
    gt = read_tum(pathlib.Path(runs[0]['prepared']) / 'groundtruth.tum')
    shown = gt[(gt[:, 0] >= first) & (gt[:, 0] <= last)][::10]
    add_track('/groundtruth', shown[:, 0], shown[:, 1:4])
    for run in runs:
        for kind in KINDS:
            est = read_tum(pathlib.Path(run['run']) / f'{kind}.tum')
            if est is None or len(est) < 3:
                continue
            points, error = align(est, gt)
            prefix = f"/{run['system']}/{kind}"
            add_track(prefix, est[:, 0], points)
            add(f'{prefix}/error', 'std_msgs/msg/Float64',
                [(t, Float64(data=float(e))) for t, e in zip(est[:, 0], error) if np.isfinite(e)])
    if a.maps:
        for topic, m in map_clouds(a.comparison, a.sequence, a.start, runs):
            m.header.stamp = pose(first, np.zeros(3)).header.stamp
            add(topic, 'sensor_msgs/msg/PointCloud2', [(first, m)])
            print(f'{topic}: {m.width} points')
    for t, topic, m in sorted(messages, key=lambda x: x[0]):
        writer.write(topic, serialize_message(m), int(t * 1e9))
    del writer
    print(f'{len(topics)} topics → {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
