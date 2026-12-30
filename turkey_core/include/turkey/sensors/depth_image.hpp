// SPDX-License-Identifier: Apache-2.0
//
// Hardware depth from the camera (the Gemini 335Lg computes stereo depth on the device) as a
// replacement for Turkey's own dense stereo matching (SGBM) in the mapping back end: persistence
// observations (theory ch. 09) and voxel integration (ch. 10) both consume a disparity image in
// rectified left pixels. A depth image registered to the left camera gives the same thing for
// free:  d = f·b / z   (rectified focal length f [px], baseline b [m], depth z [m]).
//
// That is only valid if the depth image's pixels ARE Turkey's rectified left pixels: true when
// the calibration comes from the camera itself (camera_info: images already rectified, the depth
// registered to the left IR camera), not after a Kalibr calibration with its own rectification.
// depthMatchesRectifiedLeft() checks it; callers fall back to SGBM otherwise.

#pragma once

#include <opencv2/core.hpp>
#include <string>

namespace turkey {

class StereoRig;

/// Depth [mm] (CV_16UC1, 0 = no depth; or CV_32FC1 in metres) → disparity [px] (CV_32FC1, 0 where
/// there is no depth or the depth lies outside [min_depth_m, max_depth_m]).
cv::Mat disparityFromDepth(const cv::Mat& depth, double focal_px, double baseline_m,
                           double min_depth_m = 0.1, double max_depth_m = 40.0);

/// True if a depth image with intrinsics K_depth (3x3, CV_64F) and `size` lies pixel for pixel on
/// the rig's rectified left image (within tol_px at the corners and the centre). `why` explains a
/// mismatch.
bool depthMatchesRectifiedLeft(const StereoRig& rig, const cv::Mat& K_depth, const cv::Size& size,
                               double tol_px = 0.5, std::string* why = nullptr);

}  // namespace turkey
