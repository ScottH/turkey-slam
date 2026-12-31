#!/opt/open3d/bin/python
# SPDX-License-Identifier: Apache-2.0
"""3-D reconstructions of the compared SLAM systems, measured against a laser scan (roadmap M14).

    tools/compare/reconstruct.py <results/compare/NAME> --sequence euroc_V1_02_medium

Works on a finished tools/compare/run.sh; runs no SLAM. EuRoC's V1 / V2 rooms come with a Leica
scan in the ground-truth frame. Two questions, two tables:

  same reconstruction   How much do a system's POSE errors blur the scene? The same images, stereo
                        depth (SGBM) and TSDF fusion for everyone; only the final trajectory
                        differs. "True poses" (ground truth) is about the best this pipeline can
                        do. EuRoC's ground-truth ORIENTATION is off by a constant rotation in some
                        sequences (V1_02: 2.1°, on which Turkey and ORB-SLAM3 agree within 0.3°;
                        10 cm at 3 m). That constant is estimated from all systems and removed, in
                        this row only: the systems are aligned by positions, which are fine.
  own map               How good is the map a system builds itself? Raw outputs, so differences
                        also come from what each one maps: Turkey's voxels, RTAB-Map's dense
                        cloud, ORB-SLAM3's sparse landmarks (accuracy only: it is no dense map).

Every reconstruction is moved into the scan's frame by its TRAJECTORY (SE(3), as for ATE), never by
fitting it to the scan, which would hide pose errors. Then, on points thinned to one grid:
  accuracy      reconstruction → scan: median distance, and the share within 5 / 10 cm
  completeness  scan → reconstruction: share of the scan points IN VIEW that have a reconstructed
                point within 5 / 10 cm. In view: inside a used image, at most --max-depth away
  F-score       harmonic mean of the two at 5 cm (Knapitsch et al., Tanks and Temples, 2017)
Needs /opt/open3d (docker/Dockerfile). Writes <NAME>/maps/<sequence>/: report.md, summary.json and
one PLY per system, already in the scan's frame (open them together in CloudCompare or MeshLab).
"""

import argparse
import json
import multiprocessing
import os
import pathlib
import statistics
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml
from scipy.spatial import cKDTree

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_color_map import (drop_flying_pixels, drop_fragments,  # noqa: E402
                             read_tum)

MIN_FRAMES = 0.7   # a run with a pose for fewer of the frames is a failure, not a comparison
GRID = {'same': 0.02, 'own': 0.05}   # points are thinned to this before measuring [m]
TRUTH = 'True poses (reference)'


# --- poses -----------------------------------------------------------------------------------


def interpolate(times, poses, t):
    """Pose at t [ns] between the two neighbours (linear, rotation projected), or None in a gap."""
    i = int(np.searchsorted(times, t))
    if i < len(times) and times[i] == t:
        return poses[i]
    if i == 0 or i == len(times) or times[i] - times[i - 1] > 100_000_000:
        return None
    w = (t - times[i - 1]) / (times[i] - times[i - 1])
    T = (1 - w) * poses[i - 1] + w * poses[i]
    T[:3, :3] = nearest_rotation(T[:3, :3])
    return T


def frame_poses(final, odometry, wanted, tol=1000):
    """Final pose of every wanted frame. Systems that optimize keyframes only: the nearest
    keyframe's final pose, and live odometry for the short way from there."""
    tf, Tf = np.array(final[0]), final[1]
    out = {}
    if odometry is None:
        for t in wanted:
            i = int(np.argmin(np.abs(tf - t)))
            if abs(tf[i] - t) <= tol:
                out[t] = Tf[i]
        return out
    to, To = np.array(odometry[0]), odometry[1]

    def live(t):
        i = int(np.argmin(np.abs(to - t)))
        return To[i] if abs(to[i] - t) <= tol else None

    for t in wanted:
        i = int(np.argmin(np.abs(tf - t)))
        now, then = live(t), live(tf[i])
        # 1 s without a keyframe: it lost track there.
        if now is not None and then is not None and abs(tf[i] - t) < 1_000_000_000:
            out[t] = Tf[i] @ np.linalg.inv(then) @ now
    return out


def align(final, truth):
    """SE(3) from the system's world to the ground truth's, by the trajectory's positions."""
    tg = np.array(truth[0])
    pairs = [(T[:3, 3], G[:3, 3]) for t, T in zip(*final)
             if (G := interpolate(tg, truth[1], t)) is not None]
    a, b = (np.array(x) for x in zip(*pairs))
    ca, cb = a.mean(0), b.mean(0)
    U, _, V = np.linalg.svd((a - ca).T @ (b - cb))
    T = np.eye(4)
    T[:3, :3] = V.T @ np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))]) @ U.T
    T[:3, 3] = cb - T[:3, :3] @ ca
    return T


def orientation_offset(groups, truth):
    """Constant rotation R with R_true = R_groundtruth · R, the mean over the systems (each counts
    once), and how far the systems disagree about it [deg]."""
    tg = np.array(truth[0])
    means = []
    for runs in groups:
        M = np.zeros((3, 3))
        for times, poses in runs:   # already aligned
            for t, T in zip(times, poses):
                if (G := interpolate(tg, truth[1], t)) is not None:
                    M += G[:3, :3].T @ T[:3, :3]
        means.append(nearest_rotation(M))
    R = nearest_rotation(sum(means))
    return R, max(angle(R, M) for M in means)


def nearest_rotation(M):
    U, _, V = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V


def select(times, poses, every_m, every_deg, max_rate_deg_s=60.0):
    """Frames by the TRUE motion, so every system fuses the same ones; none in fast turns (blur)."""
    chosen, last, before = [], None, None
    for t in times:
        T = poses.get(t)
        if T is None:
            continue
        if before is not None:
            rate = angle(before[1], T) / max(1e-3, (t - before[0]) * 1e-9)
            if rate <= max_rate_deg_s and (last is None or angle(last, T) > every_deg
                                           or np.linalg.norm(T[:3, 3] - last[:3, 3]) > every_m):
                chosen.append(t)
                last = T
        before = (t, T)
    return chosen


def angle(A, B):
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# --- depth and fusion ------------------------------------------------------------------------


class Stereo:
    """Rectified stereo depth from the dataset's calibration (a Turkey config's camera section)."""

    def __init__(self, config):
        import cv2
        c = yaml.safe_load(pathlib.Path(config).read_text())['camera']
        if c['model'] != 'pinhole-radtan':
            raise SystemExit('only pinhole-radtan cameras (EuRoC) have a laser scan')

        def camera(side):
            k = c[side]
            return (np.array([[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1.0]]),
                    np.array(k['distortion'], float))
        self.size = (c['width'], c['height'])
        (Kl, Dl), (Kr, Dr) = camera('left'), camera('right')
        T_bl, T_br = np.array(c['T_imu_left'], float), np.array(c['T_imu_right'], float)
        T_rl = np.linalg.inv(T_br) @ T_bl
        Rl, Rr, Pl, Pr, *_ = cv2.stereoRectify(Kl, Dl, Kr, Dr, self.size, T_rl[:3, :3], T_rl[:3, 3],
                                               flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        # (maps are plain arrays, so this object can be sent to the worker processes)
        self.maps = [cv2.initUndistortRectifyMap(K, D, R, P, self.size, cv2.CV_32FC1)
                     for K, D, R, P in ((Kl, Dl, Rl, Pl), (Kr, Dr, Rr, Pr))]
        self.f, self.cx, self.cy = Pl[0, 0], Pl[0, 2], Pl[1, 2]
        self.fb = -Pr[0, 3]
        self.T_body_cam = T_bl.copy()   # rectified left camera
        self.T_body_cam[:3, :3] = T_bl[:3, :3] @ Rl.T

    def depth(self, left_file, right_file, max_depth):
        import cv2
        left, right = (cv2.remap(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), *m, cv2.INTER_LINEAR)
                       for f, m in zip((left_file, right_file), self.maps))
        sgbm = cv2.StereoSGBM_create(0, 128, 5, P1=8 * 25, P2=32 * 25, disp12MaxDiff=1,
                                     uniquenessRatio=10, speckleWindowSize=100, speckleRange=1,
                                     mode=cv2.STEREO_SGBM_MODE_HH)
        disparity = sgbm.compute(left, right).astype(np.float32) / 16
        z = np.zeros_like(disparity)
        ok = disparity > self.fb / max_depth
        z[ok] = self.fb / disparity[ok]
        return left, drop_flying_pixels((z * 1000).astype(np.uint16))


_shared = {}   # frames, stereo and settings of this process, set by share()


def share(settings):
    _shared.update(settings)


def workers(n, settings):
    # Fresh processes: OpenCV's and Open3D's threads do not survive a fork (it hangs).
    return ProcessPoolExecutor(n, multiprocessing.get_context('spawn'), share, (settings,))


def one_depth(i):
    """Left image and depth of frame i, into the files every fusion reads."""
    s, t = _shared, _shared['frames'][i]
    gray, depth = s['stereo'].depth(s['images'] / f'cam0/data/{t}.png',
                                    s['images'] / f'cam1/data/{t}.png', s['max_depth'])
    np.load(s['tmp'] / 'gray.npy', mmap_mode='r+')[i] = gray
    np.load(s['tmp'] / 'depth.npy', mmap_mode='r+')[i] = depth


def fuse(job):
    """TSDF fusion of the shared depth images at the given body poses → mesh file."""
    import open3d as o3d
    name, poses = job
    s, st = _shared, _shared['stereo']
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=s['voxel'], sdf_trunc=4 * s['voxel'],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    camera = o3d.camera.PinholeCameraIntrinsic(*st.size, st.f, st.f, st.cx, st.cy)
    grays, depths = (np.load(s['tmp'] / f'{x}.npy', mmap_mode='r') for x in ('gray', 'depth'))
    for t, gray, depth in zip(s['frames'], grays, depths):
        image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(np.repeat(gray[..., None], 3, axis=2))),
            o3d.geometry.Image(np.array(depth)), depth_scale=1000.0, depth_trunc=s['max_depth'],
            convert_rgb_to_intensity=False)
        volume.integrate(image, camera, np.linalg.inv(poses[t] @ st.T_body_cam))
    mesh, _ = drop_fragments(volume.extract_triangle_mesh(), 500)
    out = s['out'] / f'{name}.ply'
    o3d.io.write_triangle_mesh(str(out), mesh)
    points = np.asarray(mesh.sample_points_uniformly(1_500_000).points) if len(mesh.triangles) else \
        np.zeros((0, 3))
    return name, measure(points, s['scan'], s['view'], GRID['same'])


# --- measuring -------------------------------------------------------------------------------


def thin(points, grid):
    """One point (the mean) per grid cell, so dense spots do not count more."""
    if len(points) == 0:
        return points
    _, index, count = np.unique(np.floor(points / grid).astype(np.int64), axis=0,
                                return_inverse=True, return_counts=True)
    index = index.ravel()
    return np.stack([np.bincount(index, points[:, k]) for k in range(3)], axis=1) / count[:, None]


def in_view(scan, poses, stereo, max_depth):
    """Scan points inside at least one image and at most max_depth away (occlusion ignored)."""
    seen = np.zeros(len(scan), bool)
    w, h = stereo.size
    for T in poses:
        C = np.linalg.inv(T @ stereo.T_body_cam)
        rest = np.flatnonzero(~seen)
        p = scan[rest] @ C[:3, :3].T + C[:3, 3]
        z = np.maximum(p[:, 2], 1e-6)
        u, v = stereo.f * p[:, 0] / z + stereo.cx, stereo.f * p[:, 1] / z + stereo.cy
        seen[rest] = (p[:, 2] > 0.2) & (p[:, 2] < max_depth) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return seen


def measure(points, scan, view, grid):
    """`scan`: thinned scan points; `view`: which of them completeness counts."""
    points = thin(points, grid)
    if len(points) == 0:
        return None
    to_scan = cKDTree(scan).query(points, workers=2)[0]
    to_map = cKDTree(points).query(scan[view], workers=2)[0]
    r = {'points': len(points), 'median_m': float(np.median(to_scan))}
    for cm in (5, 10):
        r[f'accuracy_{cm}'] = float((to_scan < cm / 100).mean())
        r[f'completeness_{cm}'] = float((to_map < cm / 100).mean())
    a, c = r['accuracy_5'], r['completeness_5']
    r['f_5'] = 2 * a * c / (a + c) if a + c else 0.0
    return r


def read_points(path):
    """x, y, z of a PLY with any header (ASCII or binary)."""
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(str(path)).points)


# --- report ----------------------------------------------------------------------------------


COLUMNS = [('median_m', 'Median distance to scan [m]', '{:.3f}'),
           ('accuracy_5', 'Accuracy, 5 cm', '{:.1%}'), ('accuracy_10', '10 cm', '{:.1%}'),
           ('completeness_5', 'Completeness, 5 cm', '{:.1%}'), ('completeness_10', '10 cm', '{:.1%}'),
           ('f_5', 'F-score, 5 cm', '{:.3f}')]


def table(rows, sparse=()):
    lines = ['| System | Runs | ' + ' | '.join(c[1] for c in COLUMNS) + ' |',
             '|---|---:|' + '---:|' * len(COLUMNS)]
    for label, results in rows.items():
        good = [r for r in results if r]
        cells = []
        for key, _, pattern in COLUMNS:
            v = [r[key] for r in good]
            if not v or (label in sparse and not key.startswith(('median', 'accuracy'))):
                cells.append('–')
                continue
            text = pattern.format(statistics.median(v))
            cells.append(text + (f' [{pattern.format(min(v))}–{pattern.format(max(v))}]'
                                 if len(v) > 1 else ''))
        lines.append(f'| {label} | {len(good)}/{len(results)} | ' + ' | '.join(cells) + ' |')
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('results', type=pathlib.Path)
    ap.add_argument('--sequence', required=True)
    ap.add_argument('--scan', type=pathlib.Path, help='default: mav0/pointcloud0/data.ply')
    ap.add_argument('--systems', nargs='*', help='default: all with a final trajectory')
    ap.add_argument('--voxel', type=float, default=0.02, help='TSDF voxel [m]')
    ap.add_argument('--max-depth', type=float, default=4.0)
    ap.add_argument('--every-m', type=float, default=0.10)
    ap.add_argument('--every-deg', type=float, default=5.0)
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    repo = HERE.parent.parent
    registry = yaml.safe_load((HERE / 'systems.yaml').read_text())['systems']
    benchmarks = yaml.safe_load((HERE.parent / 'benchmarks.yaml').read_text())
    seq = next(s for s in benchmarks['sequences'] + benchmarks['held_out_sequences']
               if s['name'] == args.sequence)
    data = pathlib.Path(os.environ.get('TURKEY_DATA', '/data')) / 'datasets' / seq['dataset'] / 'mav0'
    out = args.results / 'maps' / args.sequence
    out.mkdir(parents=True, exist_ok=True)

    runs = {}   # (system, start) → (final poses per frame loader, alignment, raw folder)
    truth = None
    names = args.systems or [n for n, s in registry.items() if 'final' in s['outputs']]
    for name in names:
        for folder in sorted((args.results / 'runs' / name / args.sequence).glob('s*')):
            raw, o = folder / 'raw', registry[name]['outputs']
            measured = json.loads((raw / 'measure.json').read_text())
            gt = read_tum(folder / 'groundtruth.tum')
            if truth is None or len(gt[0]) > len(truth[0]):
                truth = gt
            if measured['exit_code'] != 0 or not (raw / o['final']).exists():
                runs[name, folder.name] = None
                continue
            final = read_tum(raw / o['final'])
            odometry = read_tum(raw / o['odometry']) if registry[name]['final_poses'] == 'keyframes' \
                else None
            runs[name, folder.name] = (final, odometry, raw)
    if not runs:
        sys.exit(f'no runs of {args.sequence} in {args.results}')

    stereo = Stereo(repo / seq['config'])
    images = [int(p.stem) for p in sorted((data / 'cam0/data').glob('*.png'))
              if (data / 'cam1/data' / p.name).exists()]
    tg = np.array(truth[0])
    true_poses = {t: T for t in images if (T := interpolate(tg, truth[1], t)) is not None}
    chosen = select(images, true_poses, args.every_m, args.every_deg)

    # Only frames every run has a pose for, so nobody gains or loses by tracking a different part.
    # A run that lost track for long counts as failed: it would shrink everybody's scene.
    lost = []
    placed, own, groups = {}, {}, {}
    for key, run in runs.items():
        if run is None:
            continue
        final, odometry, raw = run
        A = align(final, truth)
        # turkey_dense has Turkey's trajectory: it only contributes its voxel map.
        if key[0] != 'turkey_dense':
            poses = {t: A @ T for t, T in frame_poses(final, odometry, chosen).items()}
            if len(poses) < MIN_FRAMES * len(chosen):
                lost.append(f'{registry[key[0]]["label"]} {key[1]} ({len(poses) / len(chosen):.0%})')
                continue
            groups.setdefault(key[0], []).append((final[0], [A @ T for T in final[1]]))
            placed[key] = poses
        for file in ('voxels.ply', 'map.ply'):
            if (raw / file).exists():
                own[key] = (raw / file, A)
    R, disagreement = orientation_offset(groups.values(), truth)
    for T in true_poses.values():
        T[:3, :3] = T[:3, :3] @ R
    offset = (f'Ground-truth orientation offset removed from the reference row: '
              f'{angle(np.eye(3), R):.1f}° (systems agree within {disagreement:.1f}°).')
    print(offset, flush=True)
    frames = [t for t in chosen if all(t in p for p in placed.values())]
    print(f'{len(images)} stereo pairs, {len(chosen)} by motion, {len(frames)} with a pose in every '
          f'run', flush=True)
    if len(frames) < 10:
        sys.exit('too few common frames')

    scan_all = read_points(args.scan or data / 'pointcloud0/data.ply')
    scans = {k: thin(scan_all, g) for k, g in GRID.items()}
    views = {k: in_view(s, [true_poses[t] for t in frames], stereo, args.max_depth)
             for k, s in scans.items()}
    settings = dict(stereo=stereo, images=data, frames=frames, max_depth=args.max_depth,
                    voxel=args.voxel, out=out, scan=scans['same'], view=views['same'])
    jobs = [('truth', {t: true_poses[t] for t in frames})]
    jobs += [(f'{n}_{s}', {t: p[t] for t in frames}) for (n, s), p in placed.items()]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        settings['tmp'] = pathlib.Path(tmp)
        for file, kind in (('gray', np.uint8), ('depth', np.uint16)):
            np.lib.format.open_memmap(settings['tmp'] / f'{file}.npy', 'w+', kind,
                                      (len(frames), stereo.size[1], stereo.size[0]))
        with workers(args.jobs, settings) as pool:
            list(pool.map(one_depth, range(len(frames)), chunksize=4))
            print('depth done', flush=True)
            fused = dict(pool.map(fuse, jobs))

    same = {TRUTH: [fused['truth']]}
    for (name, start), run in runs.items():
        if name != 'turkey_dense':
            same.setdefault(registry[name]['label'], []).append(fused.get(f'{name}_{start}'))
    maps, sparse = {}, set()
    for (name, start), (file, A) in own.items():
        label = registry[name]['label']
        points = read_points(file)
        maps.setdefault(label, []).append(measure(points @ A[:3, :3].T + A[:3, 3], scans['own'],
                                                  views['own'], GRID['own']))
        if registry[name].get('map') == 'sparse':
            sparse.add(label)

    lines = [f'# 3-D reconstruction vs. laser scan — {args.sequence}', '',
             f'{len(frames)} stereo pairs, up to {args.max_depth:g} m; {views["same"].mean():.0%} of '
             'the scan is in view. Median [min–max] over the runs.', '',
             '## Same reconstruction, each system\'s final trajectory', '', *table(same), '', offset, '',
             *([f'Lost track, not reconstructed (share of the frames with a pose): {", ".join(lost)}.', '']
               if lost else []),
             '## Each system\'s own map', '',
             *(table(maps, sparse) if maps else ['No maps in these runs.'])]
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    (out / 'summary.json').write_text(json.dumps({'frames': len(frames), 'same': same, 'own': maps},
                                                 indent=1) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
