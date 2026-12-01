// SPDX-License-Identifier: Apache-2.0
//
// kestrel_zones — exclusion zones for long-term operation (M12, theory ch. 09 §8).
//
//   kestrel_zones propose <zones.yaml> <changes.txt> [<changes.txt> ...] [options]
//       One changes.txt per session (written by run_vio with a loaded map, or by the ROS node).
//       Areas that change in several sessions are proposed as zones; review and edit the YAML
//       (names, vertices) before using it: a person approves zones, the tool only suggests.
//         --cell M          grid cell size [m] (0.5)
//         --min-rate N      changes per cell per session to count as "busy" (2)
//         --min-sessions N  sessions a cell must change in (2)
//         --min-area M2     smallest zone [m²] (0.5)
//   kestrel_zones show <zones.yaml>
//
// Use the zones: put the file next to the map as <map>.zones.yaml (loaded automatically), or
// set mapping.zones_path.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "kestrel/mapping/map_filter.hpp"

namespace {

int usage() {
  std::fprintf(stderr,
               "usage: kestrel_zones propose <zones.yaml> <changes.txt>... [--cell M] "
               "[--min-rate N] [--min-sessions N] [--min-area M2]\n"
               "       kestrel_zones show <zones.yaml>\n");
  return 2;
}

/// Change events of one session: "t x y z appeared [expected]" per line, '#' comments.
std::vector<gtsam::Point3> readChanges(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<gtsam::Point3> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream s(line);
    double t, x, y, z;
    if (s >> t >> x >> y >> z) out.emplace_back(x, y, z);
  }
  return out;
}

double area(const kestrel::Zone& z) {
  double a = 0;
  for (std::size_t i = 0, j = z.polygon.size() - 1; i < z.polygon.size(); j = i++) {
    a += z.polygon[j].x() * z.polygon[i].y() - z.polygon[i].x() * z.polygon[j].y();
  }
  return std::abs(a) / 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return usage();
  const std::string cmd = argv[1];
  try {
    if (cmd == "show") {
      const auto zones = kestrel::loadZones(argv[2]);
      std::printf("%zu zone(s) in %s\n", zones.size(), argv[2]);
      for (const auto& z : zones) {
        std::printf("  %-20s %zu vertices, %.1f m², height %s\n", z.name.c_str(), z.polygon.size(),
                    area(z),
                    std::isfinite(z.z_min) || std::isfinite(z.z_max) ? "limited" : "all");
      }
      return 0;
    }
    if (cmd != "propose" || argc < 4) return usage();
    kestrel::ZoneProposalParams p;
    std::vector<std::vector<gtsam::Point3>> sessions;
    for (int i = 3; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--cell" && i + 1 < argc) {
        p.cell = std::stod(argv[++i]);
      } else if (a == "--min-rate" && i + 1 < argc) {
        p.min_rate = std::stod(argv[++i]);
      } else if (a == "--min-sessions" && i + 1 < argc) {
        p.min_sessions = std::stoi(argv[++i]);
      } else if (a == "--min-area" && i + 1 < argc) {
        p.min_area_m2 = std::stod(argv[++i]);
      } else {
        sessions.push_back(readChanges(a));
      }
    }
    const auto zones = kestrel::proposeZones(sessions, p);
    kestrel::saveZones(zones, argv[2]);
    std::printf("%zu session(s), %zu zone(s) proposed → %s (review before use)\n",
                sessions.size(), zones.size(), argv[2]);
    for (const auto& z : zones) std::printf("  %s: %.1f m²\n", z.name.c_str(), area(z));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "kestrel_zones: %s\n", e.what());
    return 1;
  }
}
