#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests of the comparison harness's scoring, on synthetic data (seconds; run in CI).

    docker compose run --rm shell /ws/src/turkey_slam/tools/compare/test_compare.py
"""

import json
import math
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np  # noqa: E402

if os.path.exists('/opt/evo/bin/python') and sys.executable != '/opt/evo/bin/python':
    os.execv('/opt/evo/bin/python', ['/opt/evo/bin/python', *sys.argv])
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import compare_systems as cs  # noqa: E402

T0 = 1403636579763555584  # a real EuRoC stamp: 19 digits, more than a double holds
STEP = 50_000_000
N = 400


def pose(i):
    """A 20 s walk around a 3 m circle, camera turning with it."""
    a = 2 * math.pi * i / N
    return (3 * math.cos(a), 3 * math.sin(a), 0.2 * math.sin(3 * a),
            0.0, 0.0, math.sin(a / 2), math.cos(a / 2))


def tum(indices, offset=(0, 0, 0)):
    lines = []
    for i in indices:
        x, y, z, qx, qy, qz, qw = pose(i)
        yaw = 2 * math.atan2(qz, qw)
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = x + c * offset[0] - s * offset[1], y + s * offset[0] + c * offset[1]
        lines.append(f'{cs.seconds(T0 + i * STEP)} {x} {y} {z + offset[2]} {qx} {qy} {qz} {qw}')
    return '\n'.join(lines) + '\n'


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        mav = self.dir / 'source' / 'mav0'
        for cam, missing in (('cam0', 7), ('cam1', 3)):
            (mav / cam / 'data').mkdir(parents=True)
            rows = [f'{T0 + i * STEP},{cam}_{i}.png' for i in range(N) if i != missing]
            (mav / cam / 'data.csv').write_text('#timestamp,filename\n' + '\r\n'.join(rows) + '\n')
        (mav / 'imu0').mkdir()
        (mav / 'imu0' / 'data.csv').write_text('#t\n')
        (mav / 'mocap0').mkdir()
        rows = [','.join(map(str, [T0 + i * STEP, *p[:3], p[6], *p[3:6]]))
                for i, p in ((i, pose(i)) for i in range(N))]
        (mav / 'mocap0' / 'data.csv').write_text('#t\n' + '\n'.join(rows) + '\n')

    def tearDown(self):
        self.tmp.cleanup()

    def run_with(self, trajectory, exit_code=0, name='final.tum', outputs=None,
                 final_poses='frames'):
        prepared, run = self.dir / 'prepared', self.dir / 'run'
        frames = cs.prepare(self.dir / 'source', prepared)
        (run / 'raw').mkdir(parents=True, exist_ok=True)
        (run / 'raw' / name).write_text(trajectory)
        (run / 'raw' / 'measure.json').write_text(json.dumps(
            {'exit_code': exit_code, 'cpu_s': 40.0, 'wall_s': 20.0, 'rss_peak_mb': 100.0}))
        return cs.score({'system': 'x', 'sequence': 'q', 'group': 'g', 'start': 0,
                         'frames': frames, 'prepared': str(prepared), 'run': str(run)},
                        {'outputs': outputs or {'final': name}, 'final_poses': final_poses})

    def test_prepare_keeps_only_true_pairs(self):
        n = cs.prepare(self.dir / 'source', self.dir / 'p', start_frame=2)
        rows = [(self.dir / 'p' / 'mav0' / c / 'data.csv').read_text().splitlines()[1:]
                for c in ('cam0', 'cam1')]
        self.assertEqual(n, N - 4)  # two missing partners, two skipped frames
        self.assertEqual(len(rows[0]), n)
        for a, b in zip(*rows):
            self.assertEqual(a.split(',')[0], b.split(',')[0])
            self.assertEqual(a.split('_')[1], b.split('_')[1])
        self.assertTrue((self.dir / 'p' / 'mav0' / 'cam0' / 'data').is_dir())  # the link resolves

    def test_stamps_keep_all_digits(self):
        self.assertEqual(cs.seconds(T0), '1403636579.763555584')

    def test_perfect_trajectory(self):
        row = self.run_with(tum(range(N)))
        self.assertEqual(row['final']['status'], 'ok')
        self.assertLess(row['final']['ate_m'], 1e-3)
        self.assertAlmostEqual(row['cpu_per_s'], 40.0 / 19.95, places=3)

    def test_camera_frame_is_noticed(self):
        """Poses of the camera instead of the IMU, 7 cm apart, must cost about that much."""
        row = self.run_with(tum(range(N), offset=(0.07, 0, 0)))
        self.assertGreater(row['final']['ate_m'], 0.05)

    def test_partial_run_is_not_ok(self):
        row = self.run_with(tum(range(N // 2)))
        self.assertEqual(row['final']['status'], 'partial')
        text, median = cs.cell([row], 'final', 'ate_m')
        self.assertIn('partial', text)
        self.assertIn('50%', text)
        self.assertIsNone(median)  # never part of a mean

    def test_drift_ignores_pairs_across_a_ground_truth_gap(self):
        def line(t, x):
            return [t, x, 0, 0, 0, 0, 0, 1]
        gt = np.array([line(0.05 * i, 0.05 * i) for i in range(200)]
                      + [line(100 + 0.05 * i, 10 + 0.05 * i) for i in range(200)])
        est = gt.copy()
        est[200:, 1] += 50  # drifted where nobody measured
        self.assertAlmostEqual(cs.drift(gt, est)[5.0][0], 0.0, places=6)

    def test_lost_before_moving_five_metres(self):
        result = self.run_with(tum(range(8)), outputs={'online': 'final.tum'})['online']
        self.assertEqual(result['status'], 'partial')
        self.assertIsNone(result['drift_5m_percent'])

    def test_keyframes_do_not_hide_a_tracking_gap(self):
        tracked = [i for i in range(N) if not N // 3 < i < N // 2]
        self.run_with(tum(tracked), name='live.tum')
        row = self.run_with(tum(tracked[::10] + [N - 1]), outputs={
            'online': 'live.tum', 'final': 'final.tum'}, final_poses='keyframes')
        self.assertEqual(row['online']['status'], 'partial')
        self.assertEqual(row['final']['status'], 'partial')

    def test_failures_stay_visible(self):
        good = self.run_with(tum(range(N)))
        crashed = self.run_with(tum(range(N)), exit_code=-11)
        self.assertEqual(crashed['final']['status'], 'failed')
        self.assertIn('(1/2)', cs.cell([good, crashed], 'final', 'ate_m')[0])
        self.assertIn('failed', cs.cell([crashed], 'final', 'ate_m')[0])
        systems = {s: {'label': s, 'outputs': {'final': ''}} for s in 'ab'}
        rows = [dict(good, system='a', sequence='q1'), dict(good, system='a', sequence='q2'),
                dict(good, system='b', sequence='q1'), dict(crashed, system='b', sequence='q2')]
        lines, _ = cs.table(rows, systems, ['q1', 'q2'], 'final', 'ate_m')
        self.assertIn('mean of the 1 sequences', lines[-1])

    def test_live_log_scores_one_world_frame(self):
        """Before IMU initialization and in another map the world differs: not scored together."""
        def row(i, map_id, initialized, shift):
            """Halfway, the world turns by 90° about z and moves 4 m, camera and anchor alike."""
            p, anchor = pose(i), (1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 1.0)
            if i > N // 2:
                turn = np.array([0, 0, math.sqrt(0.5), math.sqrt(0.5)])
                p, anchor = (tuple(cs.rotation(turn) @ np.array(x[:3]) + [4, 0, 0])
                             + tuple(cs.multiply(turn, np.array(x[3:]))) for x in (p, anchor))
            return ','.join(map(str, [T0 + i * STEP, map_id, initialized, 2, p[0] + shift, *p[1:],
                                      *anchor]))
        # Map 0 initializes, is reset under the same number, and initializes again.
        log = ['#header'] + [row(i, 0, 1, 7.0) for i in range(8)] + \
              [row(i, 0, 0, 5.0) for i in range(8, 10)] + \
              [row(i, 0, 1, 0.0) for i in range(10, N - 5)] + \
              [row(i, 1, 1, 9.0) for i in range(N - 5, N)]
        result = self.run_with('\n'.join(log) + '\n', name='live.csv',
                               outputs={'online': 'live.csv'})['online']
        self.assertEqual(result['maps'], 3)
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(result['coverage'], 1 - 5 / (N - 10), delta=0.01)  # from the first pose on
        self.assertLess(result['ate_m'], 1e-3)
        self.assertLess(result['ate4_m'], 1e-3)
        self.assertLess(result['drift_5m_percent'], 0.1)  # orientations turned back as well
        self.assertAlmostEqual(result['first_after_s'], 0.5, places=3)


if __name__ == '__main__':
    unittest.main()
