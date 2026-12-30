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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('comparison', type=pathlib.Path)
    parser.add_argument('sequence')
    parser.add_argument('--start', type=int, default=0)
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
    for t, topic, m in sorted(messages, key=lambda x: x[0]):
        writer.write(topic, serialize_message(m), int(t * 1e9))
    del writer
    print(f'{len(topics)} topics → {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
