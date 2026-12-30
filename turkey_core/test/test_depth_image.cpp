// SPDX-License-Identifier: Apache-2.0
//
// Hardware depth as a replacement for stereo matching (turkey/sensors/depth_image.hpp): the
// conversion to disparity is exact, the voxel map's point cloud from it lies at the measured
// depth, and the registration check accepts the camera's own calibration and rejects others.

#include <gtest/gtest.h>

#include <opencv2/core.hpp>

#include "turkey/config.hpp"
#include "turkey/mapping/voxel_map.hpp"
#include "turkey/sensors/depth_image.hpp"
#include "turkey/sensors/stereo_rig.hpp"

namespace turkey {
namespace {

// The Gemini 335Lg's factory calibration at 848x480 (from its camera_info): images already
// rectified, depth registered to the left IR camera, 95.5 mm baseline.
CameraConfig geminiFactory() {
  CameraConfig c;
  c.width = 848;
  c.height = 480;
  c.left = {410.82, 410.82, 423.01, 239.01, {0.0, 0.0, 0.0, 0.0}};
  c.right = c.left;
  c.T_imu_left = Eigen::Matrix4d::Identity();
  c.T_imu_right = Eigen::Matrix4d::Identity();
  c.T_imu_right(0, 3) = 0.0955;
  return c;
}

cv::Mat depthK(double cx_shift = 0.0) {
  return (cv::Mat_<double>(3, 3) << 410.82, 0, 423.01 + cx_shift, 0, 410.82, 239.01, 0, 0, 1);
}

TEST(DepthImage, DisparityIsFocalTimesBaselineOverDepth) {
  cv::Mat depth(2, 3, CV_16UC1, cv::Scalar(0));
  depth.at<uint16_t>(0, 0) = 1000;   // 1 m
  depth.at<uint16_t>(0, 1) = 3335;   // the office median
  depth.at<uint16_t>(1, 0) = 50;     // 5 cm: closer than the camera can see → no depth
  depth.at<uint16_t>(1, 1) = 60000;  // 60 m: beyond the range → no depth
  const cv::Mat d = disparityFromDepth(depth, 410.82, 0.0955);
  ASSERT_EQ(d.type(), CV_32FC1);
  EXPECT_NEAR(d.at<float>(0, 0), 410.82 * 0.0955 / 1.0, 1e-4);
  EXPECT_NEAR(d.at<float>(0, 1), 410.82 * 0.0955 / 3.335, 1e-4);
  EXPECT_EQ(d.at<float>(0, 2), 0.0f) << "0 = no depth stays no depth";
  EXPECT_EQ(d.at<float>(1, 0), 0.0f);
  EXPECT_EQ(d.at<float>(1, 1), 0.0f);
  // Metres as float work the same.
  cv::Mat dm;
  depth.convertTo(dm, CV_32F, 1e-3);
  EXPECT_NEAR(disparityFromDepth(dm, 410.82, 0.0955).at<float>(0, 1), d.at<float>(0, 1), 1e-4);
}

TEST(DepthImage, VoxelCloudFromHardwareDepthLiesAtTheMeasuredDepth) {
  const StereoRig rig(geminiFactory());
  // A tilted plane in front of the camera: z = 2 m + 1 m · (u / width).
  cv::Mat depth(480, 848, CV_16UC1);
  for (int v = 0; v < depth.rows; ++v)
    for (int u = 0; u < depth.cols; ++u)
      depth.at<uint16_t>(v, u) = static_cast<uint16_t>(2000 + 1000 * u / depth.cols);
  const cv::Mat disparity = disparityFromDepth(depth, rig.focalLength(), rig.baseline());
  const auto cloud = VoxelMap::cloudFromDisparity(disparity, rig, 4);
  ASSERT_GT(cloud.size(), 10000u);
  double worst = 0.0;
  for (const auto& p : cloud) {
    // Back to the pixel it came from: its depth must be the image's depth there.
    const double u = rig.focalLength() * p.x / p.z + rig.calibration()->px();
    const double v = rig.focalLength() * p.y / p.z + rig.calibration()->py();
    const int ui = std::clamp(static_cast<int>(std::lround(u)), 0, 847);
    const int vi = std::clamp(static_cast<int>(std::lround(v)), 0, 479);
    worst = std::max(worst, std::abs(p.z - depth.at<uint16_t>(vi, ui) * 1e-3));
  }
  std::printf("[depth] %zu points, worst depth error %.4f m\n", cloud.size(), worst);
  EXPECT_LT(worst, 0.005) << "within 5 mm (one pixel of the 1 m/848 px slope, plus rounding)";
}

TEST(DepthImage, RegistrationCheckAcceptsTheCameraCalibrationOnly) {
  const StereoRig rig(geminiFactory());
  std::string why;
  EXPECT_TRUE(depthMatchesRectifiedLeft(rig, depthK(), {848, 480}, 0.5, &why)) << why;
  EXPECT_FALSE(depthMatchesRectifiedLeft(rig, depthK(3.0), {848, 480}, 0.5, &why));
  EXPECT_NE(why.find("px off"), std::string::npos);
  // The nominal placeholder calibration in gemini_335lg.yaml (fx 430, cx 424) is not the camera's.
  CameraConfig nominal = geminiFactory();
  nominal.left = nominal.right = {430.0, 430.0, 424.0, 240.0, {0.0, 0.0, 0.0, 0.0}};
  EXPECT_FALSE(depthMatchesRectifiedLeft(StereoRig(nominal), depthK(), {848, 480}));
  // A rig whose right camera is rotated: rectification rotates the left image too.
  CameraConfig rotated = geminiFactory();
  rotated.T_imu_right.block<3, 3>(0, 0) =
      Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitY()).toRotationMatrix();
  EXPECT_FALSE(depthMatchesRectifiedLeft(StereoRig(rotated), depthK(), {848, 480}));
}

}  // namespace
}  // namespace turkey
