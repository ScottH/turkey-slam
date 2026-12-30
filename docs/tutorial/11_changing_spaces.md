# 11. Changing spaces: height band and exclusion zones

**Goal.** In a warehouse, people, carts and pallet stacks live low and move from day to day,
while walls, racking and ceilings are permanent. Localization against a stored map should rest
only on the permanent part, and should ignore areas known to change.
Theory: [ch. 09 §6a](../theory/09_lifelong_mapping.md).

## Code tour

| Piece | Where |
|-------|-------|
| `MapFilter`: verdict per map-frame point: keep / below band / above band / in zone / no depth | `kestrel/mapping/map_filter.hpp` |
| Floor detection: z histogram of map points or occupied voxels; the lowest dense slab; its **median** (stereo smears the floor over ~15 cm) | `floorFromHeights()`, `LoopCloser::updateFloor()` (every 5 s) |
| Band `[floor + min, floor + max]`: `mapping.band_min_height_m` (default 1.83 m), `mapping.band_max_height_m` (default ∞, e.g. 6 m to drop a ceiling with moving cranes or lights) | `MapFilter::classify()` |
| Where it acts: PnP anchors of loops and relocalizations, and the points written to the stored map | `LoopCloser::verify()`, `exportMap()` |
| Zones: named polygons in the map frame with an optional z range, `<map>.zones.yaml`; changes inside are reported as *expected* | `loadZones()`, `SlamSystem`, `changes.txt` |
| Zone proposals from change events over sessions | `proposeZones()`, `apps/kestrel_zones.cpp` |

The VIO is deliberately untouched: short-term tracking needs low features, and a camera at robot
height would starve without them.

## Run it

```bash
R=/ws/install/kestrel_core/lib/kestrel_core/run_vio
C=/ws/src/kestrel_slam/kestrel_core/config/tumvi_512.yaml
$R /data/datasets/tumvi/room1_512_16 $C /data/results/band \
  --set mapping.band_enable=true --set mapping.band_min_height_m=1.2 --foxglove --rate 1
grep -A6 '"band"' /data/results/band/run_stats.json      # floor, keep ratio per keyframe
/ws/src/kestrel_slam/tools/band_report.py --heights 1.83 1.2 0.6 --jobs 8

# zones: propose from several sessions' change logs, review, then use with the map
K=/ws/install/kestrel_core/lib/kestrel_core/kestrel_zones
$K propose /data/maps/site.zones.yaml /data/results/s1/changes.txt /data/results/s2/changes.txt
$K show /data/maps/site.zones.yaml
```

In Foxglove, `/map/band` draws the floor and band planes and the zone outlines;
`/map/filtered_points` shows the points the filter drops, coloured by reason.

## What you should see

TUM-VI rooms (hand-held at ~1.5 m, floor detected at −1.1 to −1.2 m):

| Band from | Points kept | Loops | SLAM ATE |
|---|---:|---:|---:|
| off | 100 % | ~125 | 1.7 cm |
| 0.6 m | ~88 % | ~120 | 1.7 cm |
| 1.2 m | ~58 % | ~95 | 2.0 cm |
| 1.83 m | ~26 % | ~27 | 3.6 cm |

The full table, with EuRoC, is in `docs/benchmarks.md` (M12). The 1.83 m default leaves about a
quarter of the points in these low rooms and costs three quarters of the loops. That is the
risk the roadmap names: **measure your site before choosing the band.** A camera tilted up, or a
high warehouse, keeps far more.

## Experiments

1. Look at the `keep p10` column: the worst 10 % of keyframes. Those are the ones where
   relocalization fails first. Where in the room are they (look down, near a wall)?
2. Set `mapping.floor_z` to a wrong value (0.3 m too high). How does the keep ratio change, and
   would you notice without the `/map/band` plane?
3. Add a zone over half of room1 and run two sessions. Count the change events marked
   `expected` in `changes.txt`.
4. Run `test_map_filter --gtest_filter=*Shuffled*`: why does a single session with many changes
   never produce a zone (`min_sessions`)?

## Lessons

* **A filter can empty the input.** With the band at 1.83 m, some EuRoC keyframes kept no
  anchors at all, and OpenCV's matcher asserted on an empty descriptor set. Every consumer of a
  filtered set must handle "nothing left" (a test with a zone over everything covers it).
* **The floor is a slab, again.** The first floor estimate took the slab's lower edge and sat
  5 cm off; the median of the slab is exact to 1 mm in the test. (The same lesson as the
  occupancy grid band, [08_voxels.md](08_voxels.md).)
* **Suggest, don't decide.** Zone proposals are written to a file for a person to review and
  name. A mistaken zone silently removes good structure from localization.
