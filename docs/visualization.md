# Visualizing Turkey in Foxglove

Turkey streams its internals through the [Foxglove SDK](https://github.com/foxglove/foxglove-sdk)
(MIT), so you can **watch a run live** or **record it to an MCAP file** and scrub through it
later. No ROS is needed: the messages use Foxglove's built-in types.

## From the ROS node

With the ROS node (`docker compose run --rm slam foxglove:=true`, or `--bag`), the node's ROS
topics reach Foxglove through `foxglove_bridge`: map, voxels, changes, path, pose graph,
landmarks and `~/status`. Import `tools/foxglove/turkey_ros_layout.json` for them; see
[ros.md](ros.md) §5. The rest of this page describes `run_vio`'s own, more detailed stream:
features in the image, the window factor graph, and ground-truth error.

## A saved map

`turkey_map_view` shows a saved map (`save_map` / `mapping.save_path`) without a camera, a bag or
ROS. Use it to look at a map after a session, or to compare two maps (e.g. before and after a
session extended it).

```bash
export TURKEY_DATA_DIR=~/code/turkey_slam/data
docker compose run --rm shell \
  /ws/install/turkey_core/lib/turkey_core/turkey_map_view /data/maps/bigoffice.yml.gz \
  --config /ws/src/turkey_slam/turkey_ros/config/gemini_335lg.yaml
```

This writes `/data/maps/bigoffice.yml.gz.mcap` (change it with `--mcap FILE`). Open the file in
Foxglove (**Open local file**) and import **`tools/foxglove/turkey_map_layout.json`**. Add
`--serve [--port 8765]` to also serve the map on `ws://<machine>:8765` until Ctrl-C; it is sent
again every 2 s, so a client can connect at any time. Pass the same `--config` the map was made
with: the camera extrinsics place the map points, and `mapping` gives the voxel size and the
persistence lifetime. The voxel map is read from `<map>.voxels.ot` when it exists. Expect a few
seconds and a few MB for a 300 m office map (1413 keyframes, 133 k voxels: 8 s, 2.3 MB).

| Panel | Shows |
|---|---|
| **3D: Map** | the voxel map `/map/voxels` (coloured by height), the 2-D occupancy grid `/map/grid`, and `/map/sessions`: each recording session's keyframe path in **its own colour**, labelled with its name and keyframe count, plus every **loop closure** (magenta), including the ones that joined a later session to the map |
| **3D: Persistence** (top-down) | the map points `/map/points` coloured by persistence at the map's newest time (green = surely still there → red = probably gone), with the session paths |
| **Map stats** | `/map/stats`: sessions, keyframes, odometry and loop edges, map points, occupied voxels |
| **Log** | a one-line summary |

Everything is logged once at the time of the map's newest keyframe. Stale keyframes, whose view
changed, keep their pose but show no points.

## A coloured 3-D map (mesh / point cloud)

`tools/build_color_map.py` turns a finished run and its recording into a dense, coloured mesh and
point cloud to walk through: every depth image placed at its final, loop-corrected pose and fused
into a TSDF (Open3D). It runs after the session, offline (office2, 2 min walk: 77 s on the
laptop, 21 s of it fusing 415 frames).

```bash
export TURKEY_DATA_DIR=~/code/turkey_slam/data
# 1. the run (any mode; deterministic shown): the node writes estimate.tum, keyframes_map.tum
docker compose run --rm slam --bag /data/bags/office2_loop_20261217_022539 \
  config_file:=/ws/src/turkey_slam/turkey_ros/config/gemini_335lg.yaml \
  calibration:=camera_info deterministic:=true output_dir:=/data/results/office2
# 2. the map (Open3D lives in its own venv in the dev image)
docker compose run --rm shell bash -c "source /opt/ros/jazzy/setup.bash && \
  /opt/open3d/bin/python /ws/src/turkey_slam/tools/build_color_map.py \
  /data/results/office2 /data/bags/office2_loop_20261217_022539"
```

It writes to `<output_dir>/color_map/`:

| File | Open with |
|---|---|
| `color_mesh.ply` | MeshLab, CloudCompare, Blender, the Open3D viewer: the full-resolution mesh (2 cm voxels) |
| `color_cloud.ply` | the same, as a coloured point cloud (the mesh's vertices) |
| `color_map_mcap/*.mcap` | Foxglove (**Open local file**, import **`tools/foxglove/turkey_color_map_layout.json`**): `/map/color_mesh` (triangle-list marker, decimated to 600 k triangles) and `/map/color_cloud` (PointCloud2, 3 cm) in frame `map` |
| `color_map.json` | frame and mesh counts, timing |

Colour comes from the left IR image (grey) by default, which every recording has. With a colour
stream (capture `record_color:=true`, [capture guide](hardware/capture_guide.md)) add `--color`:
each depth pixel takes the colour camera's pixel that sees it, with the colour camera's own
calibration and its pose at the colour frame's time.

![office2, IR-grey coloured point cloud](images/office2_color_map.jpg)

What makes it clean: frames are taken by motion (every 10 cm / 5°) and none while turning faster
than 60 °/s (blur); depth beyond 4 m is ignored (stereo depth error grows with z²); depth pixels
at a jump of more than 4 % of their depth are dropped (`--edge-jump`: the "flying pixels" that
mix foreground and background and draw streaks behind every edge); mesh pieces under 2000
triangles are removed (`--min-fragment`). Glass, black and shiny surfaces still leave holes or
spray: the camera's depth has nothing there.

## Live

```bash
export TURKEY_DATA_DIR=~/code/turkey_slam/data
docker compose run --rm build
docker compose run --rm shell \
  /ws/install/turkey_core/lib/turkey_core/run_vio \
  /data/datasets/tumvi/room1_512_16 \
  /ws/src/turkey_slam/turkey_core/config/tumvi_512.yaml \
  /data/results/live --foxglove --rate 1.0
```

In Foxglove: **Open connection → Foxglove WebSocket → `ws://<machine>:8765`**. The containers
use host networking, so other machines on your network can connect too (port 8765). `--rate 1.0`
paces processing to real time; leave it out to run as fast as possible.

## Recorded (MCAP)

Add `--mcap /data/results/room1.mcap` (it can be combined with `--foxglove`). Then open the file in
Foxglove (**Open local file**) on any machine. Images are stored as JPEG; a 2-minute TUM-VI run is
a few hundred MB.

## Layout

Import **`tools/foxglove/turkey_layout.json`** (Layouts → Import from file). It sets up:

| Panel | Shows |
|---|---|
| **3D** (follows `body`) | keyframe trajectory `/vio/path`, aligned ground truth `/groundtruth/path`, landmarks in the window `/vio/landmarks`, camera frustum `/vio/camera`, the **factor graph** of the estimation window `/vio/factors` (orange keyframe nodes, green IMU factors, cyan rays = visual factors of the newest keyframe), the **pose graph** `/slam/graph` (grey odometry edges, **magenta loop closures**), the loop-corrected path `/slam/path`; TF `map → world → body → camera_left` and `body_gt` |
| **Map** (3D, top-down, frame `map`) | the dense **voxel map** `/map/voxels` (occupied voxels, coloured by height above the floor: blue → red over 2.5 m), the **2-D occupancy grid** `/map/grid` (free = light, occupied = dark, unknown = transparent; what Nav2 gets), **change events** `/map/changes` (**green** = appeared, **red** = disappeared; each stays 2 min), the loop-corrected path. Optional: `/map/points`, the sparse map points coloured by **persistence** (green = surely still there → red = probably gone, theory ch. 09) |
| **Image** | `/camera/left/image` with `/camera/left/features`: dots coloured by track age (red = new → green = ≥ 20 frames), lines = motion since the last frame, cyan rings = stereo match |
| **Plot: Front end** | features, stereo matches, new detections, losses by cause (forward–backward, RANSAC, KLT) |
| **Plot: Estimator / factor graph** | visual and IMU factors in the window, landmarks, new landmarks, outliers rejected, loop closures so far |
| **Plot: Timing** | total / front-end / solve time per frame |
| **Plot: Error** | position error vs. (first-pose aligned) ground truth, speed |
| **Plot: IMU bias** | gyro (and accelerometer) bias estimates |
| **Plot: Map** | occupied voxels, appeared / disappeared changes, pruned map points, voxel integration time, map rebuilds after loop corrections |
| **Log** | `/log`: initialization, resets, warnings |

The layout file was written by hand. If a panel opens empty in your Foxglove version, open its
settings and pick the topic from the table above. Every message path for plots is
`/vio/stats.<field>`.

## Reading the views (what to look for)

* **Red dots everywhere, few green**: tracks are short-lived. Look at the loss plot to see which
  check is responsible.
* **Error rising steadily while the 3D view looks smooth**: odometry drift. Watch for magenta
  loop edges in `/slam/graph`: each one pulls the map back, and the error plot drops.
* **Few cyan rays from the newest keyframe**: few visual factors, so the IMU carries the
  estimate; expect drift until texture returns.
* **Walls doubled in `/map/voxels`**: loop closures moved keyframes after they were integrated;
  the map is rebuilt at the corrected poses (watch `rebuilds` in the Map plot).
* **Green or red cubes in `/map/changes`**: confirmed changes (theory ch. 10 §6). In a scene you
  know did not change they are false changes. Look for them along grazing views of the floor, at
  depth edges, and where people walked.
* **Red points in `/map/points`** (enable it): map points the persistence filter thinks have gone
  (ch. 09). On a static scene there should be very few.
* **Spikes in `solve_ms`**: keyframes with many new landmarks; compare with `new_landmarks`.
* **Bias estimates still moving after the first ~10 s**: weak excitation or a noise model that
  doesn't match the IMU.

## Comparing systems

After a comparison with other SLAM systems (`tools/compare/run.sh`, [benchmarks.md](benchmarks.md)),
export one sequence and open the MCAP file with **`tools/foxglove/turkey_compare_layout.json`**:

```bash
docker compose run --rm shell /ws/src/turkey_slam/tools/compare/to_mcap.py \
  /data/results/compare/<name> euroc_MH_01_easy
```

| Panel | Shows |
|---|---|
| **3D: final** | ground truth (grey) and every system's final trajectory, aligned as it is scored: Turkey blue, RTAB-Map orange, ORB-SLAM3 green |
| **3D: online** (top-down) | the live poses with loop closure; jumps are loop corrections |
| **Plot: online / odometry error** | position error over time per system: where on the path each one loses accuracy |

Topics: `/<system>/<odometry|online|final>/path` (`nav_msgs/Path`), `/pose`
(`geometry_msgs/PoseStamped`), `/error` (`std_msgs/Float64`, metres), and `/groundtruth/path`.

**3-D maps against a laser scan** (EuRoC V1 / V2, after `tools/compare/reconstruct.py`): the same
export with `--maps`, layout **`tools/foxglove/turkey_compare_maps_layout.json`**:

```bash
docker compose run --rm shell /opt/open3d/bin/python \
  /ws/src/turkey_slam/tools/compare/to_mcap.py /data/results/compare/<name> euroc_V1_02_medium --maps
```

| Tab | Shows |
|---|---|
| **Own maps** | the scan, and the map each system builds itself; colour = distance to the scan, blue 0 to red 20 cm |
| **Same method** | one stereo fusion for everyone, along the true path and each system's: only pose errors differ |
| **Trajectories** | final paths and the live position error, as above |

Topics: `/scan`, `/<system>/map`, `/<system>/reconstruction`, `/groundtruth/reconstruction`
(`sensor_msgs/PointCloud2`; field `error` in metres, `/scan`: `height`).

## Topics

| Topic | Type | Notes |
|---|---|---|
| `/tf` | `foxglove.FrameTransform` | `world → body`, `body → camera_left`, `world → body_gt` |
| `/camera/left/image` | `foxglove.CompressedImage` | JPEG |
| `/camera/left/features` | `foxglove.ImageAnnotations` | tracks |
| `/vio/pose` | `foxglove.PoseInFrame` | every frame |
| `/vio/path` | `foxglove.PosesInFrame` | keyframes |
| `/groundtruth/path` | `foxglove.PosesInFrame` | aligned to the first estimated pose |
| `/vio/landmarks` | `foxglove.PointCloud` | x, y, z, id; at keyframes |
| `/vio/camera` | `foxglove.SceneUpdate` | frustum, frame-locked to `camera_left` |
| `/vio/stats` | JSON (`turkey.FrameStats`) | numbers for plots (incl. `loops`) |
| `/vio/factors` | `foxglove.SceneUpdate` | window factor graph, at keyframes |
| `/vio/factor_stats` | JSON (`turkey.FactorStats`) | factor counts by type |
| `/slam/graph` | `foxglove.SceneUpdate` | pose graph: nodes, odometry edges, loop closures (frame `map`) |
| `/slam/path` | `foxglove.PosesInFrame` | loop-corrected keyframe path (frame `map`) |
| `/map/voxels` | `foxglove.PointCloud` | occupied voxel centres, x y z + red green blue alpha (frame `map`), every ~2 s |
| `/map/grid` | `foxglove.Grid` | 2-D occupancy, float `occupancy` 0 / 1 / NaN (frame `map`, at floor height) |
| `/map/changes` | `foxglove.SceneUpdate` | one cube per confirmed change, lifetime 2 min |
| `/map/points` | `foxglove.PointCloud` | sparse map points, x y z + `persistence` (0–1) |
| `/map/stats` | JSON (`turkey.MapStats`) | voxels, scans, integration ms, changes, rebuilds, map points |
| `/map/sessions` | `foxglove.SceneUpdate` | `turkey_map_view` only: one path per session (own colour, name label) and the loop edges (frame `map`) |
| `/log` | `foxglove.Log` | estimator messages |
