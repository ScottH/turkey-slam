# SPDX-License-Identifier: Apache-2.0
# ORB-SLAM3 (GPL-3.0) at a pinned commit, with our offline runner (runner.cc, also GPL-3.0).
# The image is built locally and not distributed.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates python3 \
      libeigen3-dev libopencv-dev libboost-serialization-dev libssl-dev \
      libepoxy-dev libgl1-mesa-dev libglew-dev && rm -rf /var/lib/apt/lists/*

# Pangolin: only linked (the viewer is off).
RUN git clone -q --depth 1 -b v0.8 https://github.com/stevenlovegrove/Pangolin.git /tmp/pangolin \
 && cmake -S /tmp/pangolin -B /tmp/pangolin/build -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_TESTS=OFF \
 && cmake --build /tmp/pangolin/build -j --target install && ldconfig && rm -rf /tmp/pangolin

# One C++ standard for g2o, DBoW2 and ORB-SLAM3: with C++17 (this compiler's default) Eigen allocates
# aligned objects differently than with C++14, and memory allocated by one library and freed by the
# other corrupts the heap ("double free" when the first map is created).
ARG ORB_SLAM3_REF=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
COPY patches /opt/runner/patches
RUN git init -q /opt/ORB_SLAM3 && cd /opt/ORB_SLAM3 \
 && git fetch -q --depth 1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git ${ORB_SLAM3_REF} \
 && git checkout -q FETCH_HEAD && sh /opt/runner/patches/apply.sh \
 && for d in DBoW2 g2o; do cmake -S Thirdparty/$d -B Thirdparty/$d/build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_STANDARD=14 \
      && cmake --build Thirdparty/$d/build -j || exit 1; done \
 && tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary

COPY runner.cc /opt/ORB_SLAM3/turkey_runner.cc
RUN cd /opt/ORB_SLAM3 && cmake -B build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build -j --target turkey_runner \
 && echo "ORB_SLAM3 ${ORB_SLAM3_REF}" > /opt/runner/version.txt
COPY --chmod=755 run.sh /opt/runner/run.sh
