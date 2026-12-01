// SPDX-License-Identifier: Apache-2.0
#include "kestrel/mapping/map_filter.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <opencv2/imgproc.hpp>
#include <set>
#include <stdexcept>

namespace kestrel {

bool insidePolygon(const std::vector<Eigen::Vector2d>& poly, double x, double y) {
  bool inside = false;
  const std::size_t n = poly.size();
  for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
    const auto& a = poly[i];
    const auto& b = poly[j];
    if ((a.y() > y) != (b.y() > y) &&
        x < (b.x() - a.x()) * (y - a.y()) / (b.y() - a.y()) + a.x()) {
      inside = !inside;
    }
  }
  return inside;
}

std::vector<Zone> loadZones(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  std::vector<Zone> zones;
  for (const auto& z : root["zones"]) {
    Zone zone;
    zone.name = z["name"] ? z["name"].as<std::string>() : "zone";
    for (const auto& v : z["polygon"]) {
      zone.polygon.emplace_back(v[0].as<double>(), v[1].as<double>());
    }
    if (zone.polygon.size() < 3) {
      throw std::runtime_error("zone '" + zone.name + "' in " + path + ": fewer than 3 vertices");
    }
    if (z["z_min"]) zone.z_min = z["z_min"].as<double>();
    if (z["z_max"]) zone.z_max = z["z_max"].as<double>();
    zones.push_back(std::move(zone));
  }
  return zones;
}

void saveZones(const std::vector<Zone>& zones, const std::string& path) {
  YAML::Emitter out;
  out << YAML::BeginMap << YAML::Key << "zones" << YAML::Value << YAML::BeginSeq;
  for (const auto& z : zones) {
    out << YAML::BeginMap << YAML::Key << "name" << YAML::Value << z.name;
    out << YAML::Key << "polygon" << YAML::Value << YAML::BeginSeq;
    for (const auto& v : z.polygon) {
      out << YAML::Flow << YAML::BeginSeq << v.x() << v.y() << YAML::EndSeq;
    }
    out << YAML::EndSeq;
    if (std::isfinite(z.z_min)) out << YAML::Key << "z_min" << YAML::Value << z.z_min;
    if (std::isfinite(z.z_max)) out << YAML::Key << "z_max" << YAML::Value << z.z_max;
    out << YAML::EndMap;
  }
  out << YAML::EndSeq << YAML::EndMap;
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write zones '" + path + "'");
  f << out.c_str() << '\n';
}

double floorFromHeights(std::vector<double> zs, double layer) {
  if (zs.size() < 50) return std::numeric_limits<double>::quiet_NaN();
  std::map<long, int> layers;
  for (const double z : zs) ++layers[std::lround(std::floor(z / layer))];
  std::sort(zs.begin(), zs.end());
  const double lo = zs[zs.size() / 50], hi = zs[zs.size() * 49 / 50];
  // The floor is the busiest layer in the lower part of the range (walls spread over many
  // layers; a large ceiling would sit high) ...
  const long top_candidate = std::lround(std::floor((lo + 0.4 * (hi - lo)) / layer));
  long peak = layers.begin()->first;
  for (const auto& [z, n] : layers) {
    if (z <= top_candidate && n > layers[peak]) peak = z;
  }
  // ... smeared by stereo noise into a slab: the consecutive layers around the peak that still
  // hold a quarter of it. The floor is the MEDIAN of the samples in the slab (unbiased for
  // symmetric noise; the voxel grid instead starts at the slab's TOP, so that floor noise is not
  // an obstacle — theory ch. 10 §7).
  long top = peak, bottom = peak;
  while (layers.count(top + 1) && layers.at(top + 1) * 4 >= layers.at(peak)) ++top;
  while (layers.count(bottom - 1) && layers.at(bottom - 1) * 4 >= layers.at(peak)) --bottom;
  std::vector<double> slab;
  for (const double z : zs) {
    if (z >= bottom * layer && z < (top + 1) * layer) slab.push_back(z);
  }
  std::nth_element(slab.begin(), slab.begin() + slab.size() / 2, slab.end());
  return slab[slab.size() / 2];
}

MapFilter::MapFilter(const MappingConfig& config) : config_(config) {
  if (std::isfinite(config.floor_z)) floor_ = config.floor_z;
}

bool MapFilter::active() const { return (config_.band_enable && floor_) || !zones_.empty(); }

int MapFilter::zoneAt(const gtsam::Point3& p) const {
  for (std::size_t i = 0; i < zones_.size(); ++i) {
    const Zone& z = zones_[i];
    if (p.z() < z.z_min || p.z() > z.z_max) continue;
    if (insidePolygon(z.polygon, p.x(), p.y())) return static_cast<int>(i);
  }
  return -1;
}

MapFilter::Verdict MapFilter::classify(const gtsam::Point3& p) const {
  if (!std::isfinite(p.x()) || !std::isfinite(p.z())) return Verdict::kNoDepth;
  if (zoneAt(p) >= 0) return Verdict::kInZone;
  if (config_.band_enable && floor_) {
    const double h = p.z() - *floor_;
    if (h < config_.band_min_height_m) return Verdict::kBelowBand;
    if (h > config_.band_max_height_m) return Verdict::kAboveBand;
  }
  return Verdict::kKeep;
}

std::vector<Zone> proposeZones(const std::vector<std::vector<gtsam::Point3>>& sessions,
                               const ZoneProposalParams& prm) {
  if (sessions.empty()) return {};
  // Changes per cell, and in how many sessions each cell changed.
  std::map<std::pair<int, int>, int> count;
  std::map<std::pair<int, int>, std::set<std::size_t>> seen_in;
  for (std::size_t s = 0; s < sessions.size(); ++s) {
    for (const auto& p : sessions[s]) {
      const std::pair<int, int> c{static_cast<int>(std::floor(p.x() / prm.cell)),
                                  static_cast<int>(std::floor(p.y() / prm.cell))};
      ++count[c];
      seen_in[c].insert(s);
    }
  }
  std::set<std::pair<int, int>> hot;
  for (const auto& [c, n] : count) {
    if (static_cast<double>(n) / sessions.size() >= prm.min_rate &&
        static_cast<int>(seen_in[c].size()) >= prm.min_sessions) {
      hot.insert(c);
    }
  }
  // 8-connected components of hot cells → convex hulls of their corners.
  std::vector<Zone> zones;
  std::set<std::pair<int, int>> done;
  for (const auto& start : hot) {
    if (done.count(start)) continue;
    std::vector<std::pair<int, int>> stack{start}, component;
    done.insert(start);
    while (!stack.empty()) {
      const auto c = stack.back();
      stack.pop_back();
      component.push_back(c);
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          const std::pair<int, int> n{c.first + dx, c.second + dy};
          if (hot.count(n) && !done.count(n)) {
            done.insert(n);
            stack.push_back(n);
          }
        }
      }
    }
    const double area = static_cast<double>(component.size()) * prm.cell * prm.cell;
    if (area < prm.min_area_m2) continue;
    std::vector<cv::Point2f> corners;
    for (const auto& [cx, cy] : component) {
      for (int k = 0; k < 4; ++k) {
        corners.emplace_back(static_cast<float>((cx + (k & 1)) * prm.cell),
                             static_cast<float>((cy + (k >> 1)) * prm.cell));
      }
    }
    std::vector<cv::Point2f> hull;
    cv::convexHull(corners, hull);
    Zone z;
    z.name = "proposed_" + std::to_string(zones.size() + 1);
    for (const auto& h : hull) z.polygon.emplace_back(h.x, h.y);
    zones.push_back(std::move(z));
  }
  return zones;
}

}  // namespace kestrel
