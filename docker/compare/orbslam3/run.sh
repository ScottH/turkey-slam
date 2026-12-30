#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# run.sh euroc|tumvi <sequence> <output_dir> [--no-loops]
# The authors' settings file for the dataset, with loop closing switched off on request.
set -euo pipefail
root=/opt/ORB_SLAM3
case "$1" in
  euroc) settings=$root/Examples/Stereo-Inertial/EuRoC.yaml; clahe=0 ;;
  tumvi) settings=$root/Examples/Stereo-Inertial/TUM-VI.yaml; clahe=1 ;;   # as in their example
  *) echo "unknown dataset $1" >&2; exit 2 ;;
esac
cp "$settings" "$3/settings.yaml"
if [ "${4:-}" = --no-loops ]; then printf '\nloopClosing: 0\n' >> "$3/settings.yaml"; fi
exec /opt/runner/turkey_runner $root/Vocabulary/ORBvoc.txt "$3/settings.yaml" "$2" "$3" "$clahe"
