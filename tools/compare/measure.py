#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Runs one SLAM run and records its cost the same way for every system (standard library only: it
runs inside each system's own image).

    measure.py <run_dir> [--timeout S] -- <command> [args...]

Writes <run_dir>/log.txt and <run_dir>/measure.json: exit code, wall time, CPU time (user + system,
all threads and children) and peak resident memory.
"""

import argparse
import json
import pathlib
import resource
import subprocess
import sys
import time


def main() -> int:
    split = sys.argv.index('--')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('run_dir', type=pathlib.Path)
    parser.add_argument('--timeout', type=float, default=3600.0)
    args = parser.parse_args(sys.argv[1:split])
    command = sys.argv[split + 1:]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    timed_out = False
    start = time.monotonic()
    with open(args.run_dir / 'log.txt', 'w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            code = process.wait()
    wall = time.monotonic() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    (args.run_dir / 'measure.json').write_text(json.dumps({
        'command': command, 'exit_code': code, 'timed_out': timed_out, 'wall_s': wall,
        'cpu_s': usage.ru_utime + usage.ru_stime, 'rss_peak_mb': usage.ru_maxrss / 1024.0,
    }, indent=2) + '\n')
    return 0  # a failed run is a result (a row in the report), not a harness error


if __name__ == '__main__':
    sys.exit(main())
