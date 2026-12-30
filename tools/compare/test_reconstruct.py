#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests of tools/compare/reconstruct.py that need no images: python3 tools/compare/test_reconstruct.py"""

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reconstruct as rc  # noqa: E402

STEP = 50_000_000  # ns, 20 Hz


def turn(yaw, x=0.0, y=0.0, z=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


TIMES = [i * STEP for i in range(200)]
TRUTH = [turn(0.02 * i, np.cos(0.05 * i), np.sin(0.05 * i), 0.002 * i) for i in range(200)]


class Reconstruct(unittest.TestCase):
    def test_alignment_recovers_another_world(self):
        W = turn(1.0, 5, -3, 2)
        A = rc.align((TIMES, [W @ T for T in TRUTH]), (TIMES, TRUTH))
        np.testing.assert_allclose(A @ W, np.eye(4), atol=1e-9)

    def test_keyframe_corrections_reach_every_frame(self):
        """Odometry in another world plus keyframes every 10 frames give back the true poses."""
        D = turn(0.3, 1, 2, 0)
        final = (TIMES[::10], TRUTH[::10])
        poses = rc.frame_poses(final, (TIMES, [D @ T for T in TRUTH]), TIMES[:190])
        self.assertEqual(len(poses), 190)
        for t, T in zip(TIMES, TRUTH[:190]):
            np.testing.assert_allclose(poses[t], T, atol=1e-9)

    def test_ground_truth_orientation_offset(self):
        R = turn(np.radians(2.0))
        estimate = [T @ R for T in TRUTH]
        found, disagreement = rc.orientation_offset([[(TIMES, estimate)]] * 2, (TIMES, TRUTH))
        np.testing.assert_allclose(found, R[:3, :3], atol=1e-9)
        self.assertLess(disagreement, 1e-3)

    def test_no_pose_where_tracking_was_lost(self):
        gap = [i for i in range(200) if not 50 < i < 120]
        final = ([TIMES[i] for i in gap[::10]], [TRUTH[i] for i in gap[::10]])
        odometry = ([TIMES[i] for i in gap], [TRUTH[i] for i in gap])
        poses = rc.frame_poses(final, odometry, TIMES)
        self.assertNotIn(TIMES[80], poses)
        self.assertIn(TIMES[40], poses)
        self.assertIsNone(rc.interpolate(np.array(odometry[0]), odometry[1], TIMES[80] + 1))

    def test_measures(self):
        """A 1 m plane, reconstructed 3 cm off and only half: accurate, half complete."""
        g = np.arange(0.005, 1, 0.01)
        scan = np.array([(x, y, 0.0) for x in g for y in g])
        half = scan[scan[:, 0] < 0.5] + [0, 0, 0.03]
        r = rc.measure(half, rc.thin(scan, 0.02), np.ones(2500, bool), 0.02)
        self.assertAlmostEqual(r['median_m'], 0.03, places=3)
        self.assertEqual(r['accuracy_5'], 1.0)
        self.assertAlmostEqual(r['completeness_5'], 0.54, delta=0.03)  # half, plus the 4 cm rim
        self.assertIsNone(rc.measure(np.zeros((0, 3)), scan, np.ones(len(scan), bool), 0.02))

    def test_thinning_ignores_density(self):
        points = np.concatenate([np.full((1000, 3), 0.01), [[1.0, 1.0, 1.0]]])
        self.assertEqual(len(rc.thin(points, 0.05)), 2)


if __name__ == '__main__':
    unittest.main()
