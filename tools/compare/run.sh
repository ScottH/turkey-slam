#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Compares Turkey with other SLAM systems (roadmap M14, docs/benchmarks.md). Needs only Docker:
#
#   export TURKEY_DATA_DIR=~/code/turkey_slam/data
#   docker compose run --rm build
#   tools/compare/run.sh NAME [--systems turkey rtabmap ...] [--sequences ...] [--starts 0 2 4 6 8] [--maps]
#
# Results: $TURKEY_DATA_DIR/results/compare/NAME/report.md. Runs go one at a time, on purpose: load
# changes the accuracy of real-time systems. Finished runs are kept, so an interrupted comparison
# continues where it stopped; use a new NAME after changing anything.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] || { sed -n '5,14p' "$0"; exit 2; }
name=$1; shift
export TURKEY_DATA_DIR=$(realpath "${TURKEY_DATA_DIR:-data}")
export TURKEY_UID=${TURKEY_UID:-$(id -u)} TURKEY_GID=${TURKEY_GID:-$(id -g)}
commit=${TURKEY_COMMIT:-$(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo +dirty)}
out=/data/results/compare/$name
host_out=$TURKEY_DATA_DIR/results/compare/$name
src=/ws/src/turkey_slam
mkdir -p "$host_out"

# stdin from /dev/null: `docker compose run` would swallow the loop's input.
dev() { docker compose run --rm -T -e TURKEY_COMMIT="$commit" shell "$@" < /dev/null; }
other() { docker compose -f docker/compare/compose.yaml run --rm -T "$@" < /dev/null; }

dev $src/tools/compare_systems.py plan "$out" "$@" > "$host_out/plan.tsv"
services=$(cut -f1 "$host_out/plan.tsv" | sort -u | grep -v '^shell$' || true)
: > "$host_out/versions.txt"
for service in $services; do
  docker compose -f docker/compare/compose.yaml build "$service"
  other "$service" cat /opt/runner/version.txt >> "$host_out/versions.txt"
done

total=$(wc -l < "$host_out/plan.tsv"); i=0
while IFS=$'\t' read -r service run command; do
  i=$((i + 1))
  if [ -f "$TURKEY_DATA_DIR/${run#/data/}/raw/measure.json" ]; then continue; fi
  echo "[$i/$total] $(date +%H:%M:%S) ${run#"$out"/runs/}"
  # shellcheck disable=SC2086  # the command is split into words on purpose
  if [ "$service" = shell ]; then
    dev python3 $src/tools/compare/measure.py "$run/raw" -- $command
  else
    other "$service" python3 $src/tools/compare/measure.py "$run/raw" -- $command
  fi
done < "$host_out/plan.tsv"

dev $src/tools/compare_systems.py report "$out" > /dev/null
echo "report: $host_out/report.md"
