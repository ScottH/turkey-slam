// SPDX-License-Identifier: GPL-3.0-or-later
//
// Offline stereo-inertial runner for ORB-SLAM3, derived from its
// Examples/Stereo-Inertial/stereo_inertial_{euroc,tum_vi}.cc (Copyright (C) 2017-2021 Carlos
// Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós,
// University of Zaragoza; GPL-3.0). It links ORB-SLAM3, so it is GPL too, unlike the rest of this
// repository; it is a separate program and Turkey neither links nor includes it.
//
//     turkey_runner <vocabulary> <settings.yaml> <sequence> <output_dir> <clahe 0|1>
//
// Differences from the examples: frames come from the CSV files; the live pose of every frame is
// logged (live.csv) besides the trajectory saved after the last optimization (final.tum).

#include <System.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<std::vector<std::string>> readCsv(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<std::vector<std::string>> rows;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> row;
    std::stringstream s(line);
    for (std::string cell; std::getline(s, cell, ',');) {
      row.push_back(cell.substr(0, cell.find_last_not_of(" \r") + 1));
    }
    rows.push_back(row);
  }
  return rows;
}

double toSeconds(const std::string& ns) { return static_cast<double>(std::stoll(ns)) / 1e9; }

int run(char** argv) {
  using Clock = std::chrono::steady_clock;
  const std::string seq = argv[3], out = argv[4];
  const bool use_clahe = std::string(argv[5]) == "1";
  const std::string cam0 = seq + "/mav0/cam0", cam1 = seq + "/mav0/cam1";
  const auto left = readCsv(cam0 + "/data.csv"), right = readCsv(cam1 + "/data.csv");
  const auto imu = readCsv(seq + "/mav0/imu0/data.csv");
  if (left.empty() || left.size() != right.size()) throw std::runtime_error("bad stereo pairs");

  ORB_SLAM3::System slam(argv[1], argv[2], ORB_SLAM3::System::IMU_STEREO, false);
  const auto clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
  std::ofstream live(out + "/live.csv"), times(out + "/frame_ms.txt");
  live << "#timestamp [ns],map,imu_initialized,state,x,y,z,qx,qy,qz,qw\n";

  // The last IMU sample not after the first frame starts the first integration, as in the examples.
  std::size_t k = 0;
  while (k + 1 < imu.size() && toSeconds(imu[k + 1][0]) <= toSeconds(left[0][0])) ++k;
  auto due = Clock::now();
  for (std::size_t i = 0; i < left.size(); ++i) {
    const double t = toSeconds(left[i][0]);
    cv::Mat im_left = cv::imread(cam0 + "/data/" + left[i][1], cv::IMREAD_GRAYSCALE);
    cv::Mat im_right = cv::imread(cam1 + "/data/" + right[i][1], cv::IMREAD_GRAYSCALE);
    if (im_left.empty() || im_right.empty()) throw std::runtime_error("cannot read image");
    if (use_clahe) {
      clahe->apply(im_left, im_left);
      clahe->apply(im_right, im_right);
    }
    std::vector<ORB_SLAM3::IMU::Point> samples;
    for (; i > 0 && k < imu.size() && toSeconds(imu[k][0]) <= t; ++k) {
      const auto v = [&](int c) { return std::stof(imu[k][c]); };
      samples.emplace_back(v(4), v(5), v(6), v(1), v(2), v(3), toSeconds(imu[k][0]));
    }

    // Real time: a frame is due one period after the previous one, or as soon as tracking is ready.
    std::this_thread::sleep_until(due);
    const auto t0 = Clock::now();
    const Sophus::SE3f T_cam_world = slam.TrackStereo(im_left, im_right, t, samples);
    times << std::chrono::duration<double, std::milli>(Clock::now() - t0).count() << '\n';
    if (i + 1 < left.size()) {
      due = t0 + std::chrono::duration_cast<Clock::duration>(
                     std::chrono::duration<double>(toSeconds(left[i + 1][0]) - t));
    }

    // Body pose as in System::SaveTrajectoryEuRoC; T_bc is the one of the rectified camera.
    const auto& frame = slam.GetTracker()->mCurrentFrame;
    const Sophus::SE3f T_world_body = (frame.mImuCalib.mTbc * T_cam_world).inverse();
    const auto p = T_world_body.translation();
    const auto q = T_world_body.unit_quaternion();
    auto* map = slam.GetAtlas()->GetCurrentMap();
    char line[320];
    std::snprintf(line, sizeof line, "%s,%lu,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
                  left[i][0].c_str(), static_cast<unsigned long>(map->GetId()),
                  map->isImuInitialized() ? 1 : 0, slam.GetTrackingState(), p.x(), p.y(), p.z(),
                  q.x(), q.y(), q.z(), q.w());
    live << line;
  }
  live.close();
  times.close();
  slam.Shutdown();

  slam.SaveTrajectoryEuRoC(out + "/final_ns.txt");
  std::ifstream in(out + "/final_ns.txt");
  std::ofstream tum(out + "/final.tum");
  double ns;
  for (std::string rest; in >> ns && std::getline(in, rest);) {
    char t[64];
    std::snprintf(t, sizeof t, "%.9f", ns / 1e9);
    tum << t << rest << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: turkey_runner <vocabulary> <settings> <sequence> <output_dir> <clahe>\n";
    return 2;
  }
  try {
    return run(argv);
  } catch (const std::exception& e) {
    std::cerr << "turkey_runner: " << e.what() << '\n';
    return 1;
  }
}
