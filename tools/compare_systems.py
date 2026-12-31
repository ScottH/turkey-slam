#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Scores Turkey and other SLAM systems on the same data with the same code (roadmap M14).

Normally driven by tools/compare/run.sh, which calls these stages inside the dev container:

    tools/compare_systems.py plan  <out> [--systems ..] [--sequences ..] [--starts 0 2 4 6 8]
                                            # prepares the data, prints one line per run
    tools/compare_systems.py report <out>   # scores every planned run → report.md, summary.json

Three trajectories are scored, in separate tables, because they answer different questions
(docs/theory/11_evaluation.md §3.1): `odometry` (live, no loop closure), `online` (live, loops
included) and `final` (after the last optimization).

A run COMPLETES if it exits cleanly, gives its first pose within 15 s and from then on covers at
least 90 % of the sequence. (Waiting for motion to initialize the IMU is not losing track; the
delay has its own column.)
Tables show the median [min–max] over completed runs, and how many completed if not all did.
`partial`: no run completed, but some tracked a part of the sequence.
"""

import argparse
import datetime
import json
import os
import pathlib
import shutil
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

try:
    import evo  # noqa: F401
except ImportError:
    if (__name__ == '__main__' and os.path.exists('/opt/evo/bin/python')
            and sys.executable != '/opt/evo/bin/python'):
        os.execv('/opt/evo/bin/python', ['/opt/evo/bin/python', *sys.argv])
    raise

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'compare')]
from evaluate import evaluate  # noqa: E402
from metrics import ate_4dof, drift, read_tum  # noqa: E402
from prepare import prepare, seconds  # noqa: E402
from regression_report import machine  # noqa: E402

REPO = HERE.parent
DATA = pathlib.Path(os.environ.get('TURKEY_DATA', '/data'))
KINDS = ('odometry', 'online', 'final')
MIN_COVERAGE = 0.9
MAX_START_S = 15.0
SANITY_FACTOR = 1.5
TRACKED_STATES = (2, 3, 5)  # ORB-SLAM3: OK, RECENTLY_LOST (IMU-propagated), OK_KLT


def registry():
    systems = yaml.safe_load((HERE / 'compare' / 'systems.yaml').read_text())['systems']
    sequences = yaml.safe_load((HERE / 'benchmarks.yaml').read_text())
    held_out = [{**s, 'held_out': True} for s in sequences['held_out_sequences']]
    return systems, sequences['sequences'] + held_out + sequences['ci_sequences']


# --- plan ------------------------------------------------------------------------------------


def config_for(system, group, out):
    """The group's config; with the system's `set` overrides, a copy that has them applied."""
    config = system['config'][group]
    if not system.get('set'):
        return f'/ws/src/turkey_slam/{config}' if config.endswith('.yaml') else config
    cfg = yaml.safe_load((REPO / config).read_text())
    for dotted, value in system['set'].items():
        node = cfg
        *parents, leaf = dotted.split('.')
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    path = out / 'configs' / f'{system["name"]}_{group}.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def plan(args):
    systems, sequences = registry()
    names = args.systems or list(systems)
    wanted = args.sequences or [s['name'] for s in sequences
                                if s['group'] != 'CI' and not s.get('held_out')]
    unknown = (set(names) - set(systems)) | (set(wanted) - {s['name'] for s in sequences})
    if unknown:
        print(f'unknown systems or sequences: {sorted(unknown)}', file=sys.stderr)
        return 2
    runs, skipped = [], []
    for seq in (s for s in sequences if s['name'] in wanted):
        source = DATA / 'datasets' / seq['dataset']
        if not (source / 'mav0').is_dir():
            skipped.append(seq['name'])
            continue
        group = 'TUM-VI' if seq['group'] == 'CI' else seq['group']
        for start in args.starts:
            prepared = args.out / 'prepared' / seq['name'] / f's{start}'
            frames = prepare(source, prepared, start)
            for name in names:
                system = {**systems[name], 'name': name}
                if start not in system.get('starts', args.starts):
                    continue
                run = args.out / 'runs' / name / seq['name'] / f's{start}'
                command = system['command'].format(
                    seq=prepared, config=config_for(system, group, args.out), raw=run / 'raw')
                if args.maps and 'map' in system:
                    command += ' --map'
                runs.append({'system': name, 'sequence': seq['name'], 'group': seq['group'],
                             'start': start, 'frames': frames, 'prepared': str(prepared),
                             'run': str(run), 'service': system['service'], 'command': command})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'plan.json').write_text(json.dumps(
        {'commit': os.environ.get('TURKEY_COMMIT', 'unknown'), 'machine': machine(),
         'starts': args.starts, 'skipped': skipped, 'runs': runs}, indent=1) + '\n')
    for r in runs:
        print(r['service'], r['run'], r['command'], sep='\t')
    if skipped:
        print(f'no data, skipped: {skipped}', file=sys.stderr)
    return 0


# --- score -----------------------------------------------------------------------------------


def rotation(q):
    """Rotation matrices of quaternions (…, 4) in x y z w order."""
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                    axis=-1).reshape(*x.shape, 3, 3)


def multiply(a, b):
    """Hamilton product of quaternions (x y z w)."""
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv),
                           aw * bw - np.sum(av * bv, axis=-1, keepdims=True)], axis=-1)


def live_segment(path):
    """TUM lines of the longest stretch of a live log in ONE world frame, and its number of worlds.

    ORB-SLAM3 redefines its world (a) when the IMU initializes (gravity alignment) and when it
    starts a new map, and (b) in later optimizations, which may move map and camera together by
    metres (seen: up to 4 m, about 15 s after initialization). Neither is an error of the pose in
    the map. A reset throws the map away but keeps its number; it shows as the IMU going back to
    "not initialized". (a) Only the longest stretch in one map with an initialized IMU is scored; the rest
    counts as not covered. (b) Every pose is taken relative to where the map's first keyframe is at
    that moment, as ORB-SLAM3's own save function does, then turned by that keyframe's last
    orientation so that gravity stays known (4-DoF alignment).
    """
    worlds, resets, was_initialized = {}, 0, {}
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith('#'):
            continue
        ns, map_id, initialized, state, *numbers = line.split(',')
        if was_initialized.get(map_id) == '1' and initialized == '0':
            resets += 1
        was_initialized[map_id] = initialized
        if initialized == '1' and int(state) in TRACKED_STATES and len(numbers) == 14:
            worlds.setdefault((map_id, resets), []).append((int(ns), [float(x) for x in numbers]))
    if not worlds:
        return [], 0
    rows = max(worlds.values(), key=len)
    v = np.array([r[1] for r in rows])
    p, q, anchor_p, anchor_q = v[:, :3], v[:, 3:7], v[:, 7:10], v[:, 10:14]
    relative = np.einsum('nji,nj->ni', rotation(anchor_q), p - anchor_p)
    inverse = anchor_q * [-1, -1, -1, 1]
    last = np.broadcast_to(anchor_q[-1], anchor_q.shape)
    p = relative @ rotation(anchor_q[-1]).T
    q = multiply(last, multiply(inverse, q))
    return [' '.join([seconds(ns), *(f'{x:.9f}' for x in (*a, *b))])
            for (ns, _), a, b in zip(rows, p, q)], len(worlds)


def coverage(times, frames, sparse):
    """Fraction of the sequence, from a trajectory's first pose on, that it covers.

    Keyframes are sparse by design: use their span.
    """
    if len(times) == 0:
        return 0.0
    frames = frames[frames >= times[0] - 1e-3]
    if sparse and len(frames) > 1:
        return float(min(1.0, (times[-1] - times[0]) / (frames[-1] - frames[0])))
    return min(1.0, len(times) / len(frames))


def score(run, system):
    """Everything measured on one run. `status` per trajectory: ok | partial | failed."""
    folder, raw = pathlib.Path(run['run']), pathlib.Path(run['run']) / 'raw'
    row = {k: run[k] for k in ('system', 'sequence', 'group', 'start', 'frames')}
    measured = raw / 'measure.json'
    m = json.loads(measured.read_text()) if measured.exists() else {'exit_code': None}
    row['exit_code'] = m['exit_code']
    prepared = pathlib.Path(run['prepared'])
    frames = np.array([int(x) for x in (prepared / 'frames.txt').read_text().split()]) / 1e9
    duration = float(frames[-1] - frames[0])
    if m['exit_code'] == 0:
        row.update(cpu_per_s=m['cpu_s'] / duration, wall_per_s=m['wall_s'] / duration,
                   rss_peak_mb=m['rss_peak_mb'])
    ms = raw / 'frame_ms.txt'
    stats = raw / 'run_stats.json'
    if ms.exists() and ms.stat().st_size:
        values = np.loadtxt(ms, ndmin=1)
        row.update(frame_ms_median=float(np.median(values)),
                   frame_ms_p99=float(np.percentile(values, 99)))
    elif stats.exists():
        s = json.loads(stats.read_text())
        row.update(frame_ms_median=s['frame_ms_median'], frame_ms_p99=s['frame_ms_p99'])

    shutil.copy(prepared / 'groundtruth.tum', folder / 'groundtruth.tum')
    gt = read_tum(folder / 'groundtruth.tum')
    for kind, source in system['outputs'].items():
        result = row[kind] = {'status': 'failed', 'coverage': 0.0}
        target = folder / f'{kind}.tum'
        target.unlink(missing_ok=True)
        if m['exit_code'] != 0 or not (raw / source).exists():
            continue
        if source.endswith('.csv'):
            lines, result['maps'] = live_segment(raw / source)
            target.write_text(''.join(x + '\n' for x in lines))
        else:
            shutil.copy(raw / source, target)
        est = read_tum(target)
        if est is None or len(est) < 3 or not np.isfinite(est).all():
            continue
        sparse = kind == 'final' and system['final_poses'] == 'keyframes'
        result['coverage'] = coverage(est[:, 0], frames, sparse)
        if sparse and row.get('online', {}).get('coverage'):
            # The span of the keyframes hides a gap in the middle; the live poses show it.
            result['coverage'] = min(result['coverage'], row['online']['coverage'])
        result['first_after_s'] = float(est[0, 0] - frames[0])
        # Of the whole sequence, the late start included.
        result['share'] = result['coverage'] * float(frames[-1] - est[0, 0]) / duration
        scored = evaluate(folder, target.name)
        result['ate_m'] = scored['ate_rmse_m']
        result['ate4_m'] = ate_4dof(gt, est)
        if not sparse:
            # None: it lost track before it had moved 5 m.
            result['drift_5m_percent'] = drift(gt, est).get(5.0, (None,))[0]
        complete = (result['coverage'] >= MIN_COVERAGE
                    and result['first_after_s'] <= MAX_START_S)
        result['status'] = 'ok' if complete else 'partial'
    return row


# --- report ----------------------------------------------------------------------------------


def cell(rows, kind, key, pattern='{:.3f}'):
    """Median [min–max] over completed runs; failures are always visible."""
    ok = [r[kind][key] for r in rows
          if r.get(kind, {}).get('status') == 'ok' and r[kind].get(key) is not None]
    if not rows or kind not in rows[0]:
        return '–', None
    if not ok:
        # Lost track for part of the sequence: say how much, and how good the rest is. No median is
        # returned: errors over an easier part must not enter the means.
        partial = [r[kind] for r in rows if r[kind]['status'] == 'partial'
                   and r[kind].get(key) is not None]
        if partial:
            covered = statistics.median(p['share'] for p in partial)
            value = pattern.format(statistics.median(p[key] for p in partial))
            return f'**partial** (0/{len(rows)}): {value} over {covered:.0%}', None
        return f'**failed** (0/{len(rows)})', None
    median = statistics.median(ok)
    text = pattern.format(median)
    if len(ok) > 1:
        text += f' [{pattern.format(min(ok))}–{pattern.format(max(ok))}]'
    if len(ok) < len(rows):
        text += f' **({len(ok)}/{len(rows)})**'
    return text, median


def table(rows, systems, sequences, kind, key, pattern='{:.3f}'):
    # Turkey's trajectory does not depend on its voxel map: list it once.
    shown = [s for s in systems if kind in systems[s]['outputs']
             and not (s == 'turkey_dense' and 'turkey' in systems)]
    lines = ['| Sequence | ' + ' | '.join(systems[s]['label'] for s in shown) + ' |',
             '|---|' + '---:|' * len(shown)]
    medians = {s: {} for s in shown}
    for seq in sequences:
        cells = []
        for s in shown:
            text, value = cell([r for r in rows if r['system'] == s and r['sequence'] == seq],
                               kind, key, pattern)
            cells.append(text)
            medians[s][seq] = value
        lines.append(f'| {seq} | ' + ' | '.join(cells) + ' |')
    # A mean over different sequences would reward failing on the hard ones.
    common = [q for q in sequences if all(medians[s][q] is not None for s in shown)]
    if common:
        lines.append(f'| **mean of the {len(common)} sequences every system completed** | ' + ' | '.join(
            pattern.format(statistics.mean(medians[s][q] for q in common)) for s in shown) + ' |')
    return lines, medians


def average(rows, value, pattern):
    values = [v for v in map(value, rows) if v is not None]
    return pattern.format(statistics.mean(values)) if values else '–'


def report(args):
    systems, _ = registry()
    planned = json.loads((args.out / 'plan.json').read_text())
    names = list(dict.fromkeys(r['system'] for r in planned['runs']))
    systems = {n: systems[n] for n in names}
    sequences = list(dict.fromkeys(r['sequence'] for r in planned['runs']))
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(score, planned['runs'], [systems[r['system']] for r in planned['runs']]))
    m = planned['machine']
    versions = args.out / 'versions.txt'
    out = [f'# SLAM comparison — {datetime.datetime.now():%Y-%m-%d %H:%M}', '',
           f"Turkey commit `{planned['commit']}` · {m['cpu']} ({m['cores']} threads) · start frames "
           f"{planned['starts']} · one run at a time", '']
    if versions.exists() and versions.stat().st_size:
        out += ['```', versions.read_text().strip(), '```', '']
    if planned['skipped']:
        out += [f"No data for: {', '.join(planned['skipped'])}", '']
    out += ['Each cell: median [min–max] over the runs. **(k/N)**: only k of N runs completed (clean '
            f'exit, first pose within {MAX_START_S:.0f} s, ≥ {MIN_COVERAGE:.0%} of the rest covered); '
            '*partial*: none did, error over the part '
            'that was tracked. ATE: RMSE in metres after SE(3) '
            'alignment; 4-DoF: yaw + translation only.', '']
    titles = {'final': 'Final trajectory (after the last optimization)',
              'online': 'Live pose, loop closure included',
              'odometry': 'Live odometry, no loop closure'}
    final_medians = {}
    for kind in ('final', 'online', 'odometry'):
        if not any(kind in s['outputs'] for s in systems.values()):
            continue
        out += [f'## {titles[kind]}', '', '### ATE [m]', '']
        lines, medians = table(rows, systems, sequences, kind, 'ate_m')
        out += lines + ['', '### ATE, 4-DoF alignment [m]', '']
        out += table(rows, systems, sequences, kind, 'ate4_m')[0] + ['']
        if kind == 'final':
            final_medians = medians
        else:
            out += ['### Drift over 5 m [%]', '']
            out += table(rows, systems, sequences, kind, 'drift_5m_percent', '{:.2f}')[0] + ['']

    out += ['## Robustness and cost', '',
            'Means over all runs that exited cleanly. *Covered*: live poses, from the first one on. *CPU* is CPU '
            'time per second of data (1.0 = one core busy); *wall* below 1 is faster than real '
            'time, and paced systems cannot go below it. *Frame p99* is the time of the call that '
            'tracks a frame: for Turkey and RTAB-Map it includes loop closure, which ORB-SLAM3 does '
            'in other threads.', '',
            '| System | Clean exits | Covered | First pose [s] | CPU [s/s] | Wall [s/s] | '
            'Frame median [ms] | Frame p99 [ms] | Peak RAM [MB] |', '|---|' + '---:|' * 8]
    for name in names:
        r = [x for x in rows if x['system'] == name]
        kind = 'online' if 'online' in systems[name]['outputs'] else 'odometry'
        clean = [x for x in r if x['exit_code'] == 0]
        out.append(' | '.join([
            f"| {systems[name]['label']}{' (paced)' if systems[name]['paced'] else ''}",
            f'{len(clean)}/{len(r)}',
            average(clean, lambda x: 100 * x[kind]['coverage'], '{:.1f} %'),
            average(clean, lambda x: x[kind].get('first_after_s'), '{:.1f}'),
            average(clean, lambda x: x.get('cpu_per_s'), '{:.2f}'),
            average(clean, lambda x: x.get('wall_per_s'), '{:.2f}'),
            average(clean, lambda x: x.get('frame_ms_median'), '{:.1f}'),
            average(clean, lambda x: x.get('frame_ms_p99'), '{:.0f}'),
            average(clean, lambda x: x.get('rss_peak_mb'), '{:.0f}')]) + ' |')

    out += ['', '## Sanity gate: our runs vs. the paper', '',
            f'Final ATE, our median vs. published. Above {SANITY_FACTOR}× is "not reproduced". Runs that '
            'started late count here (*late*): the paper scores the same saved trajectory.', '',
            '| System | Sequence | Ours [m] | Paper [m] | Ratio | |', '|---|---|---:|---:|---:|---|']
    for name, system in systems.items():
        for seq, paper in system.get('published', {}).items():
            if seq not in sequences:
                continue
            ours = final_medians.get(name, {}).get(seq)
            late = ours is None
            if late:
                errors = [r['final']['ate_m'] for r in rows if r['system'] == name
                          and r['sequence'] == seq and 'ate_m' in r['final']]
                ours = statistics.median(errors) if errors else None
            ratio = ours / paper if ours is not None else None
            verdict = 'ok' if ratio is not None and ratio <= SANITY_FACTOR else '**not reproduced**'
            verdict += ' (*late*)' if late and ours is not None else ''
            out.append(f"| {system['label']} | {seq} | {'failed' if ours is None else f'{ours:.3f}'} "
                       f"| {paper:.3f} | {'–' if ratio is None else f'{ratio:.2f}'} | {verdict} |")
    (args.out / 'report.md').write_text('\n'.join(out) + '\n')
    (args.out / 'summary.json').write_text(json.dumps({**planned, 'runs': rows}, indent=1) + '\n')
    print('\n'.join(out))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('stage', choices=['plan', 'report'])
    parser.add_argument('out', type=pathlib.Path)
    parser.add_argument('--systems', nargs='*')
    parser.add_argument('--sequences', nargs='*')
    parser.add_argument('--starts', nargs='*', type=int, default=[0, 2, 4, 6, 8])
    parser.add_argument('--maps', action='store_true',
                        help='also write each map, for tools/compare/reconstruct.py')
    args = parser.parse_args()
    return plan(args) if args.stage == 'plan' else report(args)


if __name__ == '__main__':
    sys.exit(main())
