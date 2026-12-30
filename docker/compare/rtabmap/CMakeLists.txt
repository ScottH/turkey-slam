# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(rtabmap_runner C CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(MPI REQUIRED COMPONENTS C)  # VTK (via PCL) links it but does not look for it
find_package(RTABMap REQUIRED COMPONENTS core)
find_package(yaml-cpp REQUIRED)
add_executable(rtabmap_runner runner.cpp)
target_link_libraries(rtabmap_runner rtabmap::core yaml-cpp)
