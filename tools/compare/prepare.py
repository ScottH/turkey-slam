#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepares the input every compared system gets: identical frames, whatever its loader does.

prepare(source, dest, start_frame) writes an ASL folder with
  * cam0 / cam1 data.csv listing only stereo pairs present in BOTH cameras (EuRoC MH_04 and V2_03
    have unequal counts), from pair `start_frame` on. `data` links to the original images, so the
    CSV, not the folder listing, defines the sequence;
  * the unchanged IMU data;
  * groundtruth.tum (IMU frame) and frames.txt (the timestamps [ns] to be tracked) for scoring.
"""

import os
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
GROUND_TRUTH = ('state_groundtruth_estimate0', 'mocap0')


def read_rows(path):
    lines = pathlib.Path(path).read_text().splitlines()
    return [x for x in lines if x.startswith('#')], [x for x in lines if x and x[0] != '#']


def stamp(row):
    return int(row.split(',', 1)[0])


def seconds(ns):
    """Exact decimal seconds: a float would lose the last digits of a 19-digit stamp."""
    return f'{ns // 10**9}.{ns % 10**9:09d}'


def link(target, name):
    name.symlink_to(os.path.relpath(target.resolve(), name.parent.resolve()))


def prepare(source, dest, start_frame=0):
    source, dest = pathlib.Path(source) / 'mav0', pathlib.Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    cams = {}
    for cam in ('cam0', 'cam1'):
        header, rows = read_rows(source / cam / 'data.csv')
        cams[cam] = header, {stamp(r): r for r in rows}
    pairs = sorted(set(cams['cam0'][1]) & set(cams['cam1'][1]))[start_frame:]
    for cam, (header, rows) in cams.items():
        out = dest / 'mav0' / cam
        out.mkdir(parents=True)
        (out / 'data.csv').write_text('\n'.join(header + [rows[ns] for ns in pairs]) + '\n')
        link(source / cam / 'data', out / 'data')
        if (source / cam / 'sensor.yaml').exists():
            link(source / cam / 'sensor.yaml', out / 'sensor.yaml')
    link(source / 'imu0', dest / 'mav0' / 'imu0')
    (dest / 'frames.txt').write_text('\n'.join(map(str, pairs)) + '\n')
    for name in GROUND_TRUTH:
        if (source / name / 'data.csv').exists():
            link(source / name, dest / 'mav0' / name)
            with open(dest / 'groundtruth.tum', 'w') as f:
                for row in read_rows(source / name / 'data.csv')[1]:
                    v = [x.strip() for x in row.split(',')]
                    f.write(' '.join([seconds(int(v[0])), *v[1:4], *v[5:8], v[4]]) + '\n')
            break
    return len(pairs)
