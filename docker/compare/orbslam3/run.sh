#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# run.sh euroc|tumvi <sequence> <output_dir> [--no-loops] [--map]
# The authors' settings file for the dataset, with loop closing switched off on request.
# --map: also write the landmarks (map.ply).
set -euo pipefail
root=/opt/ORB_SLAM3
case "$1" in
  euroc) settings=$root/Examples/Stereo-Inertial/EuRoC.yaml; clahe=0 ;;
  tumvi) settings=$root/Examples/Stereo-Inertial/TUM-VI.yaml; clahe=1 ;;   # as in their example
  *) echo "unknown dataset $1" >&2; exit 2 ;;
esac
cp "$settings" "$3/settings.yaml"
map=0
for option in "${@:4}"; do
  case "$option" in
    --no-loops) printf '\nloopClosing: 0\n' >> "$3/settings.yaml" ;;
    --map) map=1 ;;
    *) echo "unknown option $option" >&2; exit 2 ;;
  esac
done
exec /opt/runner/turkey_runner $root/Vocabulary/ORBvoc.txt "$3/settings.yaml" "$2" "$3" "$clahe" "$map"
