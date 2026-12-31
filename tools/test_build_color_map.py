# SPDX-License-Identifier: Apache-2.0
"""Geometry of the coloured map builder (tools/build_color_map.py), without Open3D or a bag:
final poses from keyframe-corrected odometry, pose interpolation, colour registration and frame
selection. Run: python3 -m pytest tools/test_build_color_map.py"""

import multiprocessing
import os
import pathlib
import struct
import sys
import threading
import time

import numpy as np
import pytest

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


def drop_flying_pixels_reference(depth_mm, rel_jump, grow):
    """The definition written out in numpy (what the OpenCV version must reproduce exactly)."""
    z = depth_mm.astype(np.float32)
    pad = np.pad(z, 1, mode='edge')
    h, w = z.shape
    shifts = [pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    lo, hi = np.min(shifts, axis=0), np.max(shifts, axis=0)
    bad = (hi - lo > rel_jump * z) | (lo <= 0)
    for _ in range(grow):
        p = np.pad(bad, 1)
        bad = bad | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return np.where(bad, 0, depth_mm)


@pytest.mark.parametrize('grow', [0, 1, 2])
def test_flying_pixel_filter_equals_its_definition(grow):
    rng = np.random.default_rng(1)
    v, u = np.mgrid[0:90, 0:120]
    d = (1500 + 5 * u + 400 * (v > 40) + rng.integers(-25, 25, u.shape)).astype(np.uint16)
    d[rng.random(d.shape) < 0.01] = 0  # holes
    assert np.array_equal(b.drop_flying_pixels(d, 0.04, grow),
                          drop_flying_pixels_reference(d, 0.04, grow))


def test_stamp_is_read_from_the_serialized_header():
    body = (1797474343, 120911121)
    assert b.peek_stamp(b'\x00\x01\x00\x00' + struct.pack('<iI', *body)) == 1797474343120911121
    assert b.peek_stamp(b'\x00\x00\x00\x00' + struct.pack('>iI', *body)) == 1797474343120911121


def test_frames_are_prepared_in_parallel_in_order_and_with_bounded_memory():
    lock, state = threading.Lock(), {'made': 0, 'used': 0, 'running': 0, 'most': 0, 'ahead': 0}

    def items():
        for k in range(60):
            state['made'] += 1
            state['ahead'] = max(state['ahead'], state['made'] - state['used'])
            yield k

    def work(k):
        with lock:
            state['running'] += 1
            state['most'] = max(state['most'], state['running'])
        time.sleep(0.004 if k % 3 else 0.012)  # later items finish first
        with lock:
            state['running'] -= 1
        return k * k

    out = []
    for x in b.prepared(items(), work, workers=4):
        out.append(x)
        state['used'] += 1
        time.sleep(0.004)  # a slow consumer must hold the reader back
    assert out == [k * k for k in range(60)]
    assert 2 <= state['most'] <= 4
    assert state['ahead'] <= 2 * 4 + 4 + 3  # results + read-ahead + one in each hand


def test_errors_while_reading_or_preparing_are_raised():
    def broken():
        yield 1
        sys.exit('no such topic')
    with pytest.raises(SystemExit):
        list(b.prepared(broken(), lambda x: x, 2))
    with pytest.raises(ZeroDivisionError):
        list(b.prepared(range(5), lambda x: 1 // (x - 2), 2))


def test_fused_surface_lies_on_the_measured_wall():
    pytest.importorskip('open3d')
    K = np.array([[205.0, 0, 211.5], [0, 205.0, 119.5], [0, 0, 1]])
    vol = b.Fusion(K, 0.02, 0.08, 4.0)
    # A wall x = 3 m (map z up), seen once, obliquely: camera axis turned 30° from its normal.
    yaw = np.radians(30.0)
    fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([right, [0, 0, -1.0], fwd], axis=1)
    v, u = np.mgrid[0:240, 0:424]
    ray_x = right[0] * (u - 211.5) / 205.0 + fwd[0]
    z = np.where(ray_x > 0.1, 3.0 / np.maximum(ray_x, 0.1), 0)
    depth = np.where(z < 4.0, np.round(z * 1000), 0).astype(np.uint16)
    vol.integrate(depth, np.full((240, 424, 3), (200, 100, 50), np.uint8), T)
    mesh = vol.mesh()
    x = np.asarray(mesh.vertices)[:, 0]
    assert len(x) > 1000  # one observation is enough
    assert abs(np.median(x) - 3.0) < 0.001 and np.percentile(np.abs(x - 3.0), 95) < 0.005
    assert np.allclose(np.asarray(mesh.vertex_colors).mean(0) * 255, (200, 100, 50), atol=1)


def test_small_mesh_pieces_are_found():
    strip = np.array([[k, k + 1, k + 2] for k in range(10)])       # 10 triangles, vertices 0-11
    other = np.array([[20, 21, 22], [21, 22, 23]])                 # 2 triangles; 12-19 unused
    small = b.in_small_piece(np.concatenate([strip, other]), 24, 5)
    assert small.tolist() == [False] * 10 + [True] * 2


@pytest.mark.parametrize('frame', ['map', 'odom', 'a', 'ab'])  # different alignments
@pytest.mark.parametrize('n', [0, 1, 2, 3, 300])
def test_packed_marker_decodes_to_the_same_message(frame, n):
    serialization = pytest.importorskip('rclpy.serialization')
    from geometry_msgs.msg import Point
    from std_msgs.msg import ColorRGBA
    from visualization_msgs.msg import Marker
    rng = np.random.default_rng(n)
    points, colors = rng.normal(size=(n, 3)), rng.random((n, 3))
    m = Marker(ns='color_mesh', type=Marker.TRIANGLE_LIST)
    m.header.frame_id, m.header.stamp.sec, m.id = frame, 1797533902, 1
    m.scale.x = m.scale.y = m.scale.z = m.pose.orientation.w = m.color.a = 1.0
    fast = b.serialize_marker(m, points, colors)
    m.points = [Point(x=p[0], y=p[1], z=p[2]) for p in points.tolist()]
    m.colors = [ColorRGBA(r=c[0], g=c[1], b=c[2], a=1.0) for c in colors.tolist()]
    # Not byte for byte: the ROS serializer leaves the padding between fields uninitialized.
    slow = serialization.serialize_message(m)
    assert len(fast) == len(slow)
    assert (serialization.deserialize_message(fast, Marker)
            == serialization.deserialize_message(slow, Marker))


def squares(n, fail=''):  # top level: it runs in another process
    for k in range(n):
        yield np.full((4, 5), k * k)
    if fail == 'exit':
        sys.exit('no such topic')
    if fail == 'die':
        os._exit(9)


def test_items_from_another_process_arrive_in_order():
    got = [int(x[0, 0]) for x in b.in_process(squares, (30,), size=3)]
    assert got == [k * k for k in range(30)]


def test_errors_and_death_of_the_other_process_are_raised():
    with pytest.raises(SystemExit, match='no such topic'):
        list(b.in_process(squares, (3, 'exit')))
    with pytest.raises(RuntimeError, match='exit code 9'):
        list(b.in_process(squares, (0, 'die')))


def test_stopping_early_ends_the_other_process():
    items = b.in_process(squares, (1000,), size=2)
    next(items)
    items.close()  # must not hang on the full queue
    assert not multiprocessing.active_children()


def test_tiles_cover_every_block_once():
    keys = np.unique(np.random.default_rng(2).integers(-20, 30, (4000, 3)), axis=0)
    boxes = list(b.tiles(keys, 200))
    owners = sum(((keys >= lo) & (keys < hi)).all(axis=1).astype(int) for lo, hi in boxes)
    assert (owners == 1).all() and len(boxes) >= len(keys) / 200
    assert max(((keys >= lo) & (keys < hi)).all(axis=1).sum() for lo, hi in boxes) <= 200


def test_mesh_in_tiles_equals_the_mesh_in_one_piece():
    pytest.importorskip('open3d')
    K = np.array([[205.0, 0, 211.5], [0, 205.0, 119.5], [0, 0, 1]])
    vol = b.Fusion(K, 0.02, 0.08, 4.0)
    v, u = np.mgrid[0:240, 0:424]
    depth = (2000 + 300 * np.sin(u / 30.0) * np.cos(v / 25.0)).astype(np.uint16)  # bumpy
    rgb = np.stack([u % 256, v % 256, (u + v) % 256], axis=2).astype(np.uint8)
    vol.integrate(depth, rgb, at(0.013, 0.027, 0.041, yaw=17.0))

    def triangles(mesh):  # position and colour of the corners, in a canonical order
        t = np.asarray(mesh.triangles)
        p = np.hstack([np.asarray(mesh.vertices), np.asarray(mesh.vertex_colors)])[t]
        return p.reshape(len(t), -1)[np.lexsort(p.reshape(len(t), -1).T)]

    whole, tiled = vol.mesh(max_blocks=10**6), vol.mesh(max_blocks=40)
    assert len(whole.triangles) > 10000
    # Stitched: no more vertices than in one piece (which has a few at identical positions).
    assert len(tiled.vertices) <= len(whole.vertices)
    places = [np.unique(np.asarray(m.vertices)[np.asarray(m.triangles)].reshape(-1, 3), axis=0)
              for m in (whole, tiled)]
    assert np.array_equal(*places)
    a, c = np.sort(triangles(whole).sum(axis=1)), np.sort(triangles(tiled).sum(axis=1))
    assert np.allclose(a, c, atol=1e-5)


def test_frames_without_usable_depth_are_skipped():
    pytest.importorskip('open3d')
    vol = b.Fusion(np.array([[205.0, 0, 211.5], [0, 205.0, 119.5], [0, 0, 1]]), 0.02, 0.08, 4.0)
    rgb = np.zeros((240, 424, 3), np.uint8)
    assert not vol.integrate(np.zeros((240, 424), np.uint16), rgb, np.eye(4))
    assert not vol.integrate(np.full((240, 424), 9000, np.uint16), rgb, np.eye(4))  # too far
    assert len(vol.mesh().triangles) == 0
    assert vol.integrate(np.full((240, 424), 2000, np.uint16), rgb, np.eye(4))
