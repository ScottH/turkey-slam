# SPDX-License-Identifier: Apache-2.0
"""Geometry of the coloured map builder (tools/build_color_map.py), without Open3D or a bag:
final poses from keyframe-corrected odometry, pose interpolation, colour registration and frame
selection. Run: python3 -m pytest tools/test_build_color_map.py"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_color_map as b  # noqa: E402


def rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def at(x, y=0.0, z=0.0, yaw=0.0):
    T = rot_z(yaw)
    T[:3, 3] = [x, y, z]
    return T


def write_tum(path, rows):
    lines = []
    for ns, T in rows:
        # rotation about z only in these tests: quaternion (0, 0, sin(a/2), cos(a/2))
        a = np.arctan2(T[1, 0], T[0, 0])
        lines.append(f'{ns // 10**9}.{ns % 10**9:09d} {T[0, 3]} {T[1, 3]} {T[2, 3]} '
                     f'0 0 {np.sin(a / 2)} {np.cos(a / 2)}')
    path.write_text('\n'.join(lines) + '\n')


def test_final_poses_apply_the_loop_correction_of_the_nearest_keyframe(tmp_path):
    # Odometry drifted: it says x = 0 .. 0.9 m. After loop closure the keyframe at frame 5 is
    # known to be 0.1 m further and turned 2°: frames near it move with it.
    t0 = 1_700_000_000_123_456_789
    odom = [(t0 + k * 33_333_333, at(0.1 * k)) for k in range(10)]
    write_tum(tmp_path / 'estimate.tum', odom)
    T_kf_final = at(0.6, yaw=2.0)
    write_tum(tmp_path / 'keyframes_map.tum', [(odom[5][0], T_kf_final)])
    poses, n = b.final_poses(tmp_path)
    assert n == 1 and len(poses) == 10
    assert np.allclose(poses[odom[5][0]], T_kf_final, atol=1e-6), 'the keyframe itself'
    # frame 7 = keyframe · (0.2 m along its own x)
    assert np.allclose(poses[odom[7][0]], T_kf_final @ at(0.2), atol=1e-6)


def test_times_keep_every_nanosecond(tmp_path):
    # A stamp as a double in seconds loses digits; frames must match image stamps exactly.
    path = tmp_path / 'stamp.tum'
    path.write_text('1797533625.595229149 0 0 0 0 0 0 1\n')
    times, _ = b.read_tum(path)
    assert times == [1797533625595229149]


def test_pose_interpolation_is_exact_at_the_ends_and_halfway():
    poses = {0: at(0.0), 1_000_000: at(1.0, yaw=20.0)}
    times = sorted(poses)
    assert np.allclose(b.pose_at(times, poses, 0), poses[0])
    assert np.allclose(b.pose_at(times, poses, 1_000_000), poses[1_000_000])
    assert np.allclose(b.pose_at(times, poses, 500_000), at(0.5, yaw=10.0), atol=1e-9)


def test_colour_registration_reproduces_a_pattern_seen_by_a_shifted_camera():
    # A flat wall 2 m away. The colour camera sits 3 cm to the right with other intrinsics; its
    # image is a horizontal colour ramp in WALL coordinates. Registered onto the depth pixels,
    # each depth pixel must get the colour of the wall point it sees.
    h, w = 48, 64
    K_d = np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]])
    depth = np.full((h, w), 2000, np.uint16)
    K_c = np.array([[60.0, 0, 40], [0, 60.0, 30], [0, 0, 1]])
    T_c_d = np.eye(4)
    T_c_d[0, 3] = -0.03  # point in colour cam = point in depth cam shifted by -3 cm in x
    hc, wc = 60, 80
    vc, uc = np.mgrid[0:hc, 0:wc]
    x_wall = (uc - 40) / 60.0 * 2.0 + 0.03  # wall x (depth frame) seen at colour pixel uc
    ramp = np.clip((x_wall + 2) / 4 * 255, 0, 255).astype(np.uint8)
    color = np.stack([ramp, ramp, ramp], axis=2)
    out = b.register_color(depth, K_d, color, K_c, [0, 0, 0, 0, 0], T_c_d, 4.0)
    v, u = np.mgrid[0:h, 0:w]
    expect = np.clip(((u - 32) / 50.0 * 2.0 + 2) / 4 * 255, 0, 255)
    inside = out[:, :, 0] > 0
    assert inside.mean() > 0.9
    assert np.abs(out[:, :, 0][inside].astype(float) - expect[inside]).max() <= 3.0


def test_frames_are_chosen_by_motion_and_skipped_while_turning_fast():
    dt = 33_333_333
    poses = {}
    for k in range(60):  # 2.1 cm per frame: a frame every 5 → 12 of 60
        poses[k * dt] = at(0.021 * k)
    chosen = b.select_frames(poses, every_m=0.10, every_deg=5.0, max_rate_deg_s=60.0)
    assert len(chosen) == 12
    fast = {k * dt: at(0.0, yaw=4.0 * k) for k in range(10)}  # 120 °/s
    assert b.select_frames(fast, 0.10, 5.0, 60.0) == [0]


def test_image_stamps_snap_to_the_nearest_frame_within_5_ms():
    snap = b.snapper([1_000_000_000, 1_033_333_333])
    assert snap(1_000_000_001) == 1_000_000_000      # depth vs IR: ~1 µs
    assert snap(1_033_333_000) == 1_033_333_333      # TUM double precision
    assert snap(1_016_000_000) is None               # between frames: neither


def test_flying_pixels_at_a_depth_edge_are_dropped_and_flat_depth_kept():
    d = np.full((20, 20), 1000, np.uint16)
    d[:, 10:] = 3000  # a step from 1 m to 3 m between columns 9 and 10
    out = b.drop_flying_pixels(d, rel_jump=0.04, grow=1)
    assert (out[:, :8] == 1000).all() and (out[:, 12:] == 3000).all()
    assert (out[:, 8:12] == 0).all()  # the edge (2 px) grown by 1 px each side
    slope = np.tile(np.arange(1000, 1020, dtype=np.uint16), (20, 1))  # a tilted wall: kept
    assert (b.drop_flying_pixels(slope)[1:-1, 1:-1] > 0).all()
