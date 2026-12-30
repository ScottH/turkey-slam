// SPDX-License-Identifier: Apache-2.0
//
// Hardware depth → disparity for the mapping back end. See turkey/sensors/depth_image.hpp.

#include "turkey/sensors/depth_image.hpp"

#include <cmath>
#include <sstream>
#include <vector>

#include "turkey/sensors/stereo_rig.hpp"

namespace turkey {

cv::Mat disparityFromDepth(const cv::Mat& depth, double focal_px, double baseline_m,
                           double min_depth_m, double max_depth_m) {
  if (depth.empty()) return cv::Mat();
  CV_Assert(depth.type() == CV_16UC1 || depth.type() == CV_32FC1);
  const double scale = depth.type() == CV_16UC1 ? 1e-3 : 1.0;  // to metres
  const float fb = static_cast<float>(focal_px * baseline_m);
  cv::Mat out(depth.size(), CV_32FC1, cv::Scalar(0));
  for (int y = 0; y < depth.rows; ++y) {
    float* o = out.ptr<float>(y);
    for (int x = 0; x < depth.cols; ++x) {
      const double z =
          scale * (depth.type() == CV_16UC1 ? depth.ptr<uint16_t>(y)[x] : depth.ptr<float>(y)[x]);
      if (!(z >= min_depth_m && z <= max_depth_m)) continue;  // also rejects 0 and NaN
      o[x] = fb / static_cast<float>(z);
    }
  }
  return out;
}

bool depthMatchesRectifiedLeft(const StereoRig& rig, const cv::Mat& K_depth, const cv::Size& size,
                               double tol_px, std::string* why) {
  // A depth pixel (u, v) is the ray K_depth⁻¹ (u, v, 1). It lies on the same rectified pixel iff
  // the rig maps the corresponding raw left pixel there. Compare at the corners and the centre:
  // a different focal length, principal point or rectification rotation shows up at once.
  cv::Mat K;
  K_depth.convertTo(K, CV_64F);
  const cv::Mat& Kraw = rig.rawK(true);
  std::vector<cv::Point2f> depth_px, raw_px;
  const float w = static_cast<float>(size.width - 1), h = static_cast<float>(size.height - 1);
  for (const auto& p : {cv::Point2f(0, 0), cv::Point2f(w, 0), cv::Point2f(0, h), cv::Point2f(w, h),
                        cv::Point2f(0.5f * w, 0.5f * h)}) {
    depth_px.push_back(p);
    // Same ray, expressed in the raw left camera (assumed: depth registered to the left camera).
    const double xn = (p.x - K.at<double>(0, 2)) / K.at<double>(0, 0);
    const double yn = (p.y - K.at<double>(1, 2)) / K.at<double>(1, 1);
    raw_px.emplace_back(static_cast<float>(Kraw.at<double>(0, 0) * xn + Kraw.at<double>(0, 2)),
                        static_cast<float>(Kraw.at<double>(1, 1) * yn + Kraw.at<double>(1, 2)));
  }
  const auto rect = rig.rectifyLeft(raw_px);
  double worst = 0.0;
  for (std::size_t i = 0; i < rect.size(); ++i) {
    worst = std::max(worst, static_cast<double>(cv::norm(rect[i] - depth_px[i])));
  }
  if (worst <= tol_px) return true;
  if (why) {
    std::ostringstream s;
    s << "depth pixels are up to " << worst << " px off the rectified left image (tolerance "
      << tol_px << " px): calibrate from camera_info to use hardware depth";
    *why = s.str();
  }
  return false;
}

}  // namespace turkey
