#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Changes to ORB-SLAM3, none of them to its algorithm. Fails if the source is not as expected.
set -eu
expect() { grep -q "$1" "$2" || { echo "apply.sh: '$1' not found in $2" >&2; exit 1; }; }

# 1. C++14: the Pangolin release needs it (the project asks for C++11).
expect 'std=c++11"' CMakeLists.txt
sed -i 's/-std=c++11"/-std=c++14"/' CMakeLists.txt

# 2. Read access for the runner: the live pose must be logged with its map and IMU state.
expect 'int GetTrackingState();' include/System.h
sed -i 's/^\( *\)int GetTrackingState();/\1int GetTrackingState();\n\1Tracking* GetTracker() { return mpTracker; }\n\1Atlas* GetAtlas() { return mpAtlas; }/' include/System.h

# 3. Build our runner with the library's own flags (-march=native changes Eigen's memory layout).
cat >> CMakeLists.txt <<'CMAKE'

add_executable(turkey_runner EXCLUDE_FROM_ALL turkey_runner.cc)
target_link_libraries(turkey_runner ${PROJECT_NAME})
set_target_properties(turkey_runner PROPERTIES RUNTIME_OUTPUT_DIRECTORY /opt/runner)
CMAKE
