// SPDX-License-Identifier: Apache-2.0
//
// M12: height band, floor estimate, exclusion zones and zone proposals
// (kestrel/mapping/map_filter.hpp; theory ch. 09 §8).

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>

#include "kestrel/mapping/map_filter.hpp"

namespace kestrel {
namespace {

TEST(MapFilter, PolygonTestHandlesConcaveShapes) {
  // An L-shape: the notch (1.5, 1.5) is outside, both arms inside.
  const std::vector<Eigen::Vector2d> L{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
  EXPECT_TRUE(insidePolygon(L, 0.5, 0.5));
  EXPECT_TRUE(insidePolygon(L, 1.5, 0.5));
  EXPECT_TRUE(insidePolygon(L, 0.5, 1.5));
  EXPECT_FALSE(insidePolygon(L, 1.5, 1.5));
  EXPECT_FALSE(insidePolygon(L, -0.1, 0.5));
  EXPECT_FALSE(insidePolygon(L, 2.5, 0.5));
}

TEST(MapFilter, BandAndZonesSplitPointsExactly) {
  MappingConfig cfg;
  cfg.band_enable = true;
  cfg.band_min_height_m = 1.83;
  cfg.band_max_height_m = 6.0;  // the parameterized upper limit
  MapFilter f(cfg);
  // No floor yet: the band cannot be measured, nothing is dropped by it.
  EXPECT_EQ(f.classify(gtsam::Point3(0, 0, -5)), MapFilter::Verdict::kKeep);
  EXPECT_FALSE(f.active());
  f.setFloor(-1.2);
  EXPECT_TRUE(f.active());
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> xy(-10, 10), z(-1.2, 8.0);
  int below = 0, above = 0, kept = 0;
  for (int i = 0; i < 10000; ++i) {
    const gtsam::Point3 p(xy(rng), xy(rng), z(rng));
    const double h = p.z() + 1.2;
    const auto v = f.classify(p);
    if (h < 1.83) {
      EXPECT_EQ(v, MapFilter::Verdict::kBelowBand) << "h=" << h;
      ++below;
    } else if (h > 6.0) {
      EXPECT_EQ(v, MapFilter::Verdict::kAboveBand) << "h=" << h;
      ++above;
    } else {
      EXPECT_EQ(v, MapFilter::Verdict::kKeep) << "h=" << h;
      ++kept;
    }
  }
  EXPECT_GT(below, 0);
  EXPECT_GT(above, 0);
  EXPECT_GT(kept, 0);

  // A zone with a height range: only the points inside both.
  Zone dock;
  dock.name = "dock";
  dock.polygon = {{0, 0}, {4, 0}, {4, 3}, {0, 3}};
  dock.z_max = 2.0;
  f.setZones({dock});
  EXPECT_EQ(f.classify(gtsam::Point3(2, 1, 1.5)), MapFilter::Verdict::kInZone);
  EXPECT_EQ(f.classify(gtsam::Point3(2, 1, 3.0)), MapFilter::Verdict::kKeep);  // above the zone
  EXPECT_EQ(f.classify(gtsam::Point3(5, 1, 1.5)), MapFilter::Verdict::kKeep);  // beside it
  EXPECT_EQ(f.zoneAt(gtsam::Point3(2, 1, 1.5)), 0);
  EXPECT_EQ(f.classify(gtsam::Point3(NAN, 0, 0)), MapFilter::Verdict::kNoDepth);
}

TEST(MapFilter, FloorFromStereoPointsWithClutter) {
  // Floor at z = −1.10 seen by stereo (σ 2 cm), walls, a ceiling, and 30 % clutter (boxes,
  // people) between 0 and 1.8 m above the floor. The estimate must be the floor SURFACE.
  std::mt19937 rng(5);
  std::normal_distribution<double> noise(0.0, 0.02);
  std::uniform_real_distribution<double> u(0, 1);
  const double floor = -1.10;
  std::vector<double> zs;
  for (int i = 0; i < 6000; ++i) zs.push_back(floor + noise(rng));                 // floor
  for (int i = 0; i < 5000; ++i) zs.push_back(floor + 4.0 * u(rng));               // walls
  for (int i = 0; i < 1500; ++i) zs.push_back(floor + 4.0 + noise(rng));           // ceiling
  for (int i = 0; i < 5400; ++i) zs.push_back(floor + 0.1 + 1.7 * u(rng));         // clutter
  const double est = floorFromHeights(zs);
  std::printf("[floor] estimate %.3f m, truth %.3f m\n", est, floor);
  EXPECT_NEAR(est, floor, 0.02);  // roadmap: < 2 cm with 30 % clutter
  EXPECT_TRUE(std::isnan(floorFromHeights({1.0, 2.0})));
}

TEST(MapFilter, ZonesRoundTripThroughYaml) {
  Zone a;
  a.name = "staging";
  a.polygon = {{1, 1}, {3, 1}, {3, 2.5}, {1, 2.5}};
  a.z_min = 0.0;
  a.z_max = 2.5;
  Zone b;
  b.name = "dock";
  b.polygon = {{-2, -2}, {0, -2}, {-1, 0}};
  const auto path = (std::filesystem::temp_directory_path() / "kestrel_zones_test.yaml").string();
  saveZones({a, b}, path);
  const auto z = loadZones(path);
  ASSERT_EQ(z.size(), 2u);
  EXPECT_EQ(z[0].name, "staging");
  EXPECT_EQ(z[0].polygon.size(), 4u);
  EXPECT_DOUBLE_EQ(z[0].z_max, 2.5);
  EXPECT_TRUE(std::isinf(z[1].z_max));
  EXPECT_DOUBLE_EQ(z[1].polygon[2].y(), 0.0);
}

TEST(MapFilter, ShuffledBoxesAreProposedAsAZoneStaticAreasNever) {
  // Five sessions of change events: a 3 m × 2 m area where pallets are shuffled every session
  // (many events, every session), and sparse noise elsewhere (single false changes).
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> bx(6.0, 9.0), by(1.0, 3.0), any(-10.0, 10.0);
  std::vector<std::vector<gtsam::Point3>> sessions;
  int found_after = -1;
  for (int s = 0; s < 5; ++s) {
    std::vector<gtsam::Point3> ev;
    for (int i = 0; i < 300; ++i) ev.emplace_back(bx(rng), by(rng), 0.5);
    for (int i = 0; i < 8; ++i) ev.emplace_back(any(rng), any(rng), 0.5);
    sessions.push_back(ev);
    const auto zones = proposeZones(sessions);
    if (found_after < 0 && zones.size() == 1) found_after = s + 1;
  }
  const auto zones = proposeZones(sessions);
  std::printf("[zones] proposed after %d sessions; %zu zone(s)\n", found_after, zones.size());
  ASSERT_EQ(zones.size(), 1u) << "only the shuffled area";
  EXPECT_LE(found_after, 3);
  // The zone covers the shuffled area and not much more.
  int inside = 0, total = 0;
  for (double x = 6.25; x < 9.0; x += 0.5) {
    for (double y = 1.25; y < 3.0; y += 0.5, ++total) inside += insidePolygon(zones[0].polygon, x, y);
  }
  EXPECT_GT(inside, total * 8 / 10);
  EXPECT_FALSE(insidePolygon(zones[0].polygon, 0.0, 0.0));
  EXPECT_FALSE(insidePolygon(zones[0].polygon, 6.0, -2.0));
}

}  // namespace
}  // namespace kestrel
