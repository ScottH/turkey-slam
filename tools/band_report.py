#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Height-band report (M12): how much permanent structure the camera sees above the band, and
what the band costs in loops and accuracy.

    # inside the dev container:
    tools/band_report.py --heights 1.83 1.2 0.6 --jobs 12

For each band height (metres above the floor) every registered sequence runs with
`mapping.band_enable: true` (tools/regression_report.py --set), plus once without the band.
Reported per sequence and height:
  floor        the floor estimate in the map frame (from the map's own points / voxels)
  keep         mean share of a keyframe's 3-D points inside the band (p10: the worst 10 %)
  loops        loop closures (only band points may anchor them), and the SLAM ATE.
A camera low on a robot in a low room sees little above 1.83 m (roadmap M12 risk): this table is
the early check, before the D19/D20 recordings.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
RESULTS = pathlib.Path(os.environ.get('KESTREL_RESULTS_ROOT', '/data/results'))


def run(label, sets, jobs):
    env = dict(os.environ, KESTREL_RESULTS=str(RESULTS / f'band_{label}'))
    cmd = [sys.executable, str(REPO / 'tools' / 'regression_report.py'), '--jobs', str(jobs),
           '--no-fail']
    for s in sets:
        cmd += ['--set', s]
    subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    rows = {}
    for d in sorted((RESULTS / f'band_{label}').iterdir()):
        stats = d / 'run_stats.json'
        if not (d.is_dir() and stats.exists()):
            continue
        s = json.loads(stats.read_text())
        rows[d.name] = {'band': s.get('band', {}), 'loops': s.get('loops')}
        m = d / 'metrics_keyframes_map.json'
        if m.exists():
            rows[d.name]['ate'] = json.loads(m.read_text()).get('ate_rmse_m')
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--heights', nargs='*', type=float, default=[1.83, 1.2, 0.6])
    ap.add_argument('--max-height', type=float, default=None, help='band upper limit [m]')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()

    base = run('off', [], a.jobs)
    by_height = {}
    for h in a.heights:
        sets = ['mapping.band_enable=true', f'mapping.band_min_height_m={h}']
        if a.max_height is not None:
            sets.append(f'mapping.band_max_height_m={a.max_height}')
        by_height[h] = run(f'{h:g}', sets, a.jobs)

    head = '| Sequence | floor [m] | loops / ATE (no band) |' + ''.join(
        f' keep ≥{h:g} m (p10) | loops / ATE ≥{h:g} m |' for h in a.heights)
    lines = ['# Height-band report (M12)', '', head, '|' + '---|' * (3 + 2 * len(a.heights))]
    for name in sorted(base):
        b = base[name]
        cells = [name, '–', f"{b.get('loops', '–')} / {b.get('ate', float('nan')):.3f}"]
        for h in a.heights:
            r = by_height[h].get(name, {})
            band = r.get('band', {})
            if band.get('floor_z', -999) > -900:
                cells[1] = f"{band['floor_z']:.2f}"
            keep = band.get('keep_ratio_mean', -1)
            cells.append(f"{100 * keep:.0f} % ({100 * band.get('keep_ratio_p10', 0):.0f} %)"
                         if keep >= 0 else '–')
            cells.append(f"{r.get('loops', '–')} / {r.get('ate', float('nan')):.3f}")
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', 'keep: share of a keyframe\'s 3-D points inside the band (mean; p10 = the worst '
              '10 % of keyframes). Loops: closures anchored on band points only. ATE: SLAM final.']
    text = '\n'.join(lines) + '\n'
    out = RESULTS / 'band_report.md'
    out.write_text(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
