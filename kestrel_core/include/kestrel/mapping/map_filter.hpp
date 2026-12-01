// SPDX-License-Identifier: Apache-2.0
//
// kestrel/mapping/map_filter.hpp — which map points may be used for localization (M12).
//
// TUTORIAL NOTE
// -------------
// Theory: docs/theory/09_lifelong_mapping.md §8. A robot that localizes for weeks in a
// warehouse sees two kinds of structure: what stays (walls, columns, racking, ceilings, high
// signs) and what does not (people, carts, forklifts, pallet stacks). The persistence filter (M7)
// learns that a pallet is gone only AFTER it has been seen missing; until then its points can
// produce confident wrong matches. M12 removes such points BEFORE they can do harm, with two
// site-configurable rules:
//
//   * a HEIGHT BAND above the floor: keep points with
//       floor + band_min_height_m ≤ z ≤ floor + band_max_height_m
//     (default 1.83 m = 6 ft, no upper limit). People, carts and pallet stacks live below it; an
//     upper limit can drop, e.g., skylights or hanging banners that change with the weather.
//     The map frame is gravity-aligned (the VIO knows gravity; the pose graph's attitude factors
//     keep it so), so "height" is simply z − floor.
//   * EXCLUSION ZONES: named 2-D polygons in the map frame (optionally with a height range) where
//     nothing is trusted, e.g. a pallet staging area. Changes inside a zone are "expected".
//
// The FLOOR is a height in the map frame: given (robot mount height), or estimated from the
// map's own points as the top of the densest low layer (the same rule the voxel grid uses).
// The filter decides which 3-D points may ANCHOR a loop closure or a relocalization (PnP), and
// which are written to the stored map.

#pragma once

#include <gtsam/geometry/Point3.h>

#include <Eigen/Core>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "kestrel/config.hpp"

namespace kestrel {

struct Zone {
  std::string name;
  std::vector<Eigen::Vector2d> polygon;  ///< map frame, any order of vertices (simple polygon)
  double z_min = -std::numeric_limits<double>::infinity();  ///< optional height range [m, map]
  double z_max = std::numeric_limits<double>::infinity();
};

/// True if (x, y) lies inside the simple polygon (even-odd rule; concave polygons are fine).
bool insidePolygon(const std::vector<Eigen::Vector2d>& polygon, double x, double y);

/// Zone files (YAML): `zones: [{name: dock, polygon: [[x, y], ...], z_min: 0, z_max: 3}, ...]`.
std::vector<Zone> loadZones(const std::string& path);  ///< throws on a malformed file
void saveZones(const std::vector<Zone>& zones, const std::string& path);

/// Floor height from height samples (map frame z of points or voxels): the busiest layer in the
/// lower part of the height range, widened to the "slab" stereo noise smears it into, and the
/// median of the samples in that slab. NaN with too few samples.
double floorFromHeights(std::vector<double> heights, double layer = 0.05);

class MapFilter {
 public:
  enum class Verdict { kKeep, kBelowBand, kAboveBand, kInZone, kNoDepth };

  explicit MapFilter(const MappingConfig& config);

  /// Is anything filtered at all (band enabled with a known floor, or zones present)?
  bool active() const;
  bool bandEnabled() const { return config_.band_enable; }

  void setFloor(double z) { floor_ = z; }
  std::optional<double> floor() const { return floor_; }
  void setZones(std::vector<Zone> zones) { zones_ = std::move(zones); }
  const std::vector<Zone>& zones() const { return zones_; }

  /// The verdict for a point in the map frame. Without a floor estimate yet, the band is not
  /// applied (nothing to measure height from); zones always are.
  Verdict classify(const gtsam::Point3& p_map) const;
  bool keep(const gtsam::Point3& p_map) const { return classify(p_map) == Verdict::kKeep; }
  /// Index of the zone containing the point (−1: none).
  int zoneAt(const gtsam::Point3& p_map) const;

 private:
  MappingConfig config_;
  std::optional<double> floor_;
  std::vector<Zone> zones_;
};

/// Change events of several sessions → proposed exclusion zones. The map's floor area is split
/// into `cell` × `cell` cells; a cell's change rate is its events per session (appeared and
/// disappeared voxels, or pruned points); cells above `min_rate` that are 8-connected form one
/// zone (the convex hull of its cells), if it covers at least `min_area_m2`.
struct ZoneProposalParams {
  double cell = 0.5;          ///< [m]
  double min_rate = 2.0;      ///< changes per cell per session
  double min_area_m2 = 0.5;
  int min_sessions = 2;       ///< a cell must change in at least this many sessions
};
std::vector<Zone> proposeZones(const std::vector<std::vector<gtsam::Point3>>& changes_per_session,
                               const ZoneProposalParams& params = {});

}  // namespace kestrel
