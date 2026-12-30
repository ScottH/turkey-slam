# SPDX-License-Identifier: Apache-2.0
# RTAB-Map as ROS 2 users get it: the packaged library, plus our offline runner.
FROM ros:jazzy-ros-base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake libyaml-cpp-dev ros-jazzy-rtabmap && rm -rf /var/lib/apt/lists/*
COPY CMakeLists.txt runner.cpp /opt/runner/src/
RUN . /opt/ros/jazzy/setup.sh \
 && cmake -S /opt/runner/src -B /opt/runner/build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /opt/runner/build -j \
 && cp /opt/runner/build/rtabmap_runner /opt/runner/ \
 && dpkg-query -W ros-jazzy-rtabmap > /opt/runner/version.txt
