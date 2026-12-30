// SPDX-License-Identifier: Apache-2.0
//
// Offline runner for RTAB-Map on an ASL dataset:
//     rtabmap_runner <sequence> <turkey config.yaml> <output_dir> [--map]
//
// Same processing as RTAB-Map's own tools/EurocDataset (IMU orientation filter → stereo odometry →
// graph SLAM, one thread, every frame), with the parameters its usage text gives for EuRoC. What
// that tool lacks and a fair comparison needs:
//   * the live poses, not only the final graph: odometry.tum, online.tum, final.tum;
//   * calibration from Turkey's config, so both use the same numbers, and fisheye lenses (TUM-VI);
//   * frames taken from the CSV files, so left and right images always belong together.
//   * --map: its dense cloud, map.ply, in the frame of final.tum (tools/compare/reconstruct.py).
// All poses are written in the IMU frame. RTAB-Map uses the IMU only for its gravity direction.

#include <rtabmap/core/IMUFilter.h>
#include <rtabmap/core/Memory.h>
#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryEvent.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/core/StereoCameraModel.h>
#include <rtabmap/core/util3d.h>
#include <rtabmap/core/util3d_filtering.h>
#include <rtabmap/core/util3d_transforms.h>
#include <rtabmap/utilite/UFile.h>
#include <rtabmap/utilite/ULogger.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <string>
#include <vector>

using namespace rtabmap;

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
      const auto end = cell.find_last_not_of(" \r");
      row.push_back(cell.substr(0, end + 1));
    }
    rows.push_back(row);
  }
  return rows;
}

double toSeconds(const std::string& ns) {
  const long long v = std::stoll(ns);
  return static_cast<double>(v / 1000000000LL) + static_cast<double>(v % 1000000000LL) * 1e-9;
}

Transform readTransform(const YAML::Node& n) {
  const auto v = [&](int r, int c) { return n[r][c].as<float>(); };
  return Transform(v(0, 0), v(0, 1), v(0, 2), v(0, 3), v(1, 0), v(1, 1), v(1, 2), v(1, 3), v(2, 0),
                   v(2, 1), v(2, 2), v(2, 3));
}

CameraModel readCamera(const YAML::Node& camera, const std::string& side, bool fisheye,
                       const Transform& T_base_cam) {
  const YAML::Node c = camera[side];
  cv::Mat K = cv::Mat::eye(3, 3, CV_64FC1);
  K.at<double>(0, 0) = c["fx"].as<double>();
  K.at<double>(1, 1) = c["fy"].as<double>();
  K.at<double>(0, 2) = c["cx"].as<double>();
  K.at<double>(1, 2) = c["cy"].as<double>();
  const auto d = c["distortion"].as<std::vector<double>>();
  // RTAB-Map marks a fisheye (equidistant) lens by six coefficients: k1 k2 0 0 k3 k4.
  const cv::Mat D = fisheye ? (cv::Mat_<double>(1, 6) << d[0], d[1], 0, 0, d[2], d[3])
                            : (cv::Mat_<double>(1, 4) << d[0], d[1], d[2], d[3]);
  cv::Mat P = cv::Mat::zeros(3, 4, CV_64FC1);
  K.copyTo(P(cv::Rect(0, 0, 3, 3)));
  return CameraModel(side, cv::Size(camera["width"].as<int>(), camera["height"].as<int>()), K, D,
                     cv::Mat::eye(3, 3, CV_64FC1), P, T_base_cam);
}

void writeTum(std::ofstream& out, double t, const Transform& T) {
  const Eigen::Quaternionf q = T.getQuaternionf();
  char line[256];
  std::snprintf(line, sizeof line, "%.9f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n", t, T.x(), T.y(),
                T.z(), q.x(), q.y(), q.z(), q.w());
  out << line;
}

double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The cloud RTAB-Map's own rtabmap-export makes, with its defaults: every map node's stereo depth,
// each 4th pixel, up to 4 m, at the optimized poses, thinned to 1 cm.
void writeMap(const std::string& file, const Rtabmap& slam) {
  std::map<int, Transform> poses;
  std::multimap<int, Link> links;
  std::map<int, Signature> nodes;
  slam.getGraph(poses, links, true, true, &nodes, true);
  pcl::PointCloud<pcl::PointXYZRGB>::Ptr all(new pcl::PointCloud<pcl::PointXYZRGB>);
  for (const auto& [id, pose] : poses) {
    const auto node = nodes.find(id);
    if (node == nodes.end()) continue;
    SensorData data = node->second.sensorData();
    data.uncompressData();
    std::vector<int> valid;
    const auto cloud = util3d::cloudRGBFromSensorData(data, 4, 4.0f, 0.0f, &valid);
    if (cloud->empty()) continue;
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr finite(new pcl::PointCloud<pcl::PointXYZRGB>);
    for (const int i : valid) finite->push_back(cloud->at(static_cast<std::size_t>(i)));
    if (!finite->empty()) *all += *util3d::transformPointCloud(finite, pose);
  }
  if (!all->empty()) all = util3d::voxelize(all, 0.01f);
  std::ofstream ply(file);
  ply << "ply\nformat ascii 1.0\nelement vertex " << all->size()
      << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
  for (const auto& p : *all) ply << p.x << ' ' << p.y << ' ' << p.z << '\n';
}

int run(const std::string& seq, const std::string& config_file, const std::string& out,
        bool with_map) {
  ULogger::setType(ULogger::kTypeConsole);
  // RUNNER_DEBUG=1: RTAB-Map's warnings, and the first rectified pair as images.
  const bool debug = std::getenv("RUNNER_DEBUG") != nullptr;
  ULogger::setLevel(debug ? ULogger::kWarning : ULogger::kError);
  const YAML::Node camera = YAML::LoadFile(config_file)["camera"];
  const bool fisheye = camera["model"].as<std::string>() == "pinhole-equidistant";
  const Transform T_imu_left = readTransform(camera["T_imu_left"]);
  const Transform T_imu_right = readTransform(camera["T_imu_right"]);

  // RTAB-Map wants a base frame with x forward and z up, at the IMU. Its EuRoC tool hard-codes that
  // rotation; here it is the multiple of 90° closest to the camera's, which gives the same matrix
  // for EuRoC and the right one for other rigs.
  const Transform R = CameraModel::opticalRotation() * T_imu_left.rotation().inverse();
  const auto r = [&](int i, int j) { return std::round(R(i, j)); };
  const Transform T_base_imu(r(0, 0), r(0, 1), r(0, 2), 0, r(1, 0), r(1, 1), r(1, 2), 0, r(2, 0),
                             r(2, 1), r(2, 2), 0);
  std::cout << "T_base_imu " << T_base_imu.prettyPrint() << std::endl;

  StereoCameraModel model("stereo", readCamera(camera, "left", fisheye, T_base_imu * T_imu_left),
                          readCamera(camera, "right", fisheye, T_base_imu * T_imu_right),
                          T_imu_right.inverse() * T_imu_left);
  if (fisheye) {
    // RTAB-Map 0.23's own fisheye rectification fails for TUM-VI's very wide lens: it puts the
    // principal point thousands of pixels outside the image, so every frame comes out black. Same
    // intent, computed here: rows aligned, the original focal length, the centre in the middle.
    const CameraModel l = model.left(), r2 = model.right();
    const Transform T_right_left = T_imu_right.inverse() * T_imu_left;
    cv::Mat R_rl, t_rl, R1, R2, P1, P2, Q;
    T_right_left.rotationMatrix().convertTo(R_rl, CV_64FC1);
    T_right_left.translationMatrix().convertTo(t_rl, CV_64FC1);
    cv::stereoRectify(l.K_raw(), cv::Mat(), r2.K_raw(), cv::Mat(), l.imageSize(), R_rl, t_rl, R1,
                      R2, P1, P2, Q, cv::CALIB_ZERO_DISPARITY, -1, l.imageSize());
    const double f = l.K_raw().at<double>(0, 0), baseline = cv::norm(t_rl);
    P1 = (cv::Mat_<double>(3, 4) << f, 0, l.imageWidth() / 2.0 - 0.5, 0, 0, f,
          l.imageHeight() / 2.0 - 0.5, 0, 0, 0, 1, 0);
    P2 = P1.clone();
    P2.at<double>(0, 3) = -f * baseline;
    model = StereoCameraModel("stereo", l.imageSize(), l.K_raw(), l.D_raw(), R1, P1, r2.imageSize(),
                              r2.K_raw(), r2.D_raw(), R2, P2, R_rl, t_rl, cv::Mat(), cv::Mat(),
                              l.localTransform());
  }
  // Rectification turns the left camera, so its pose in the base frame must turn with it. RTAB-Map's
  // own tool skips this (its poses are then off by that small rotation); we correct it, in
  // RTAB-Map's favour, because the output must be in the true IMU frame.
  const cv::Mat R1 = model.left().R();
  const Transform T_rect(
      R1.at<double>(0, 0), R1.at<double>(0, 1), R1.at<double>(0, 2), 0, R1.at<double>(1, 0),
      R1.at<double>(1, 1), R1.at<double>(1, 2), 0, R1.at<double>(2, 0), R1.at<double>(2, 1),
      R1.at<double>(2, 2), 0);
  model.setLocalTransform(T_base_imu * T_imu_left * T_rect.inverse());
  model.initRectificationMap();
  if (!model.isRectificationMapInitialized()) throw std::runtime_error("rectification failed");
  std::cout << "rectified fx " << model.left().fx() << "  baseline " << model.baseline()
            << "\nP left " << model.left().P() << "\nP right " << model.right().P() << std::endl;

  const std::string cam0 = seq + "/mav0/cam0", cam1 = seq + "/mav0/cam1";
  const auto left = readCsv(cam0 + "/data.csv"), right = readCsv(cam1 + "/data.csv");
  const auto imu = readCsv(seq + "/mav0/imu0/data.csv");
  if (left.empty() || left.size() != right.size()) throw std::runtime_error("bad stereo pairs");

  // The EuRoC parameters of the tool's usage text; everything else is RTAB-Map's default. No
  // occupancy grid (default off).
  ParametersMap parameters;
  parameters[Parameters::kRtabmapDetectionRate()] = "2";
  parameters[Parameters::kRGBDLinearUpdate()] = "0";
  parameters[Parameters::kRGBDAngularUpdate()] = "0";
  parameters[Parameters::kMemSTMSize()] = "30";
  parameters[Parameters::kRtabmapWorkingDirectory()] = out;
  const int map_every = std::max(1, camera["rate_hz"].as<int>() / 2);

  std::unique_ptr<Odometry> odometry(Odometry::create(parameters));
  std::unique_ptr<IMUFilter> filter(IMUFilter::create(IMUFilter::kComplementaryFilter, parameters));
  Rtabmap slam;
  const std::string database = out + "/rtabmap.db";
  UFile::erase(database);
  slam.init(parameters, database);

  // World axes are the base's at start; the constant rotation goes back to IMU axes.
  const auto toImu = [&](const Transform& T_world_base) { return T_world_base * T_base_imu; };
  std::ofstream odometry_out(out + "/odometry.tum"), online_out(out + "/online.tum"),
      final_out(out + "/final.tum"), times(out + "/frame_ms.txt");
  const double start = toSeconds(left[0][0]);
  std::size_t k = 0;
  int loops = 0;
  cv::Mat covariance;
  for (std::size_t i = 0; i < left.size(); ++i) {
    const double t = toSeconds(left[i][0]);
    // Decoding is not SLAM: load before the clock starts.
    const cv::Mat raw_left = cv::imread(cam0 + "/data/" + left[i][1], cv::IMREAD_GRAYSCALE);
    const cv::Mat raw_right = cv::imread(cam1 + "/data/" + right[i][1], cv::IMREAD_GRAYSCALE);
    if (raw_left.empty() || raw_right.empty()) throw std::runtime_error("cannot read image");
    const auto t0 = std::chrono::steady_clock::now();

    // IMU up to the first sample after the frame, so odometry can interpolate the orientation.
    for (bool past = false; k < imu.size() && !past; ++k) {
      const auto& row = imu[k];
      const double ti = toSeconds(row[0]);
      past = ti > t;
      if (ti <= start - 1.0) continue;
      const cv::Vec3d gyro(std::stod(row[1]), std::stod(row[2]), std::stod(row[3]));
      const cv::Vec3d acc(std::stod(row[4]), std::stod(row[5]), std::stod(row[6]));
      filter->update(gyro[0], gyro[1], gyro[2], acc[0], acc[1], acc[2], ti);
      double qx, qy, qz, qw;
      filter->getOrientation(qx, qy, qz, qw);
      SensorData data(IMU(cv::Vec4d(qx, qy, qz, qw), cv::Mat::eye(3, 3, CV_64FC1), gyro,
                          cv::Mat::eye(3, 3, CV_64FC1), acc, cv::Mat::eye(3, 3, CV_64FC1),
                          T_base_imu),
                      0, ti);
      odometry->process(data);
    }

    SensorData data(model.left().rectifyImage(raw_left), model.right().rectifyImage(raw_right),
                    model, static_cast<int>(i) + 1, t);
    if (debug && i == 0) {
      cv::imwrite(out + "/rectified_left.png", data.imageRaw());
      cv::imwrite(out + "/rectified_right.png", data.rightRaw());
    }
    OdometryInfo info;
    const Transform pose = odometry->process(data, &info);
    if (covariance.empty() ||
        info.reg.covariance.at<double>(0, 0) > covariance.at<double>(0, 0)) {
      covariance = info.reg.covariance;
    }
    if (i % static_cast<std::size_t>(map_every) == 0) {
      OdometryEvent event(SensorData(), Transform(), info);
      slam.process(data, pose, covariance, event.velocity());
      covariance = cv::Mat();
      loops += slam.getLoopClosureId() > 0;
    }
    times << msSince(t0) << '\n';
    if (!pose.isNull()) {
      writeTum(odometry_out, t, toImu(pose));
      writeTum(online_out, t, toImu(slam.getMapCorrection() * pose));
    }
  }

  std::map<int, Transform> poses;
  std::multimap<int, Link> links;
  std::map<int, Signature> nodes;
  slam.getGraph(poses, links, true, true, &nodes);
  for (const auto& [id, pose] : poses) {
    const auto node = nodes.find(id);
    if (node != nodes.end()) writeTum(final_out, node->second.getStamp(), toImu(pose));
  }
  std::ofstream(out + "/stats.json") << "{\"loops\": " << loops << ", \"nodes\": " << poses.size()
                                     << "}\n";
  if (with_map) writeMap(out + "/map.ply", slam);
  slam.close(false);
  UFile::erase(database);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const bool with_map = argc == 5 && std::string(argv[4]) == "--map";
  if (argc != 4 && !with_map) {
    std::cerr << "usage: rtabmap_runner <sequence> <turkey config.yaml> <output_dir> [--map]\n";
    return 2;
  }
  try {
    return run(argv[1], argv[2], argv[3], with_map);
  } catch (const std::exception& e) {
    std::cerr << "rtabmap_runner: " << e.what() << '\n';
    return 1;
  }
}
