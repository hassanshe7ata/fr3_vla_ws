# Camera SDK configuration: current state and proposed configuration

Stack in the image and on the dev host: **librealsense 2.59.1** (`ros-jazzy-librealsense2`) +
**realsense-ros 4.59.1** (`ros-jazzy-realsense2-camera`), driven through `rs_launch.py`. The `pyrealsense2` pip package
that the old Dockerfile also installed (a second, possibly different librealsense) is removed: the ROS driver is the
only camera path.

## 1. What was configured (before this change)

| Setting | D435 (overhead) | D405 (wrist) | Problem |
|---|---|---|---|
| Where | inline launch arguments, duplicated in two scripts | same | settings not versioned or recorded with the data |
| Device selection | `device_type:=d435` | `device_type:=d405` | picks the first matching device; `d435` also matches a D435i/D435f |
| Colour profile | `rgb_camera.color_profile:=640x480x30` | `rgb_camera.color_profile:=640x480x30` | **D405: ignored.** Its colour stream belongs to the depth module (`depth_module.color_profile`), so it ran at the device default. D435: 4:3 mode = a crop (~55° instead of 69° wide) |
| Exposure / gain | auto (launch default) | auto (launch default) | brightness changes with the scene, the arm and the operator: a training/deployment distribution shift |
| White balance | auto | auto | colours drift between sessions |
| Exposure priority | device default | – | auto exposure may lower the frame rate in dim light |
| Depth / IR | off | off | fine |
| Reset / reconnect | defaults (`initial_reset: false`) | same | a camera left in a bad state by a crashed driver needs a replug |
| Time stamps | `global_time_enabled` default (true) | same | fine; now explicit |
| Diagnostics | off | off | no measurement of the real frame rate |
| Intrinsics | not recorded | not recorded | a changed or re-calibrated camera is invisible in the data |
| Isaac Sim | 640x480, **D455** model, ~90° wide, 1.55 m in front of the robot, 34° down | 640x480, D455 colour intrinsics on the hand | field of view and pose differ from the real cameras |

## 2. Proposed configuration (implemented)

Versioned files, loaded with `config_file:=` by `scripts/launch/start_realsense.sh` (used by both launchers):
`config/realsense/d435_overhead.yaml` and `config/realsense/d405_wrist.yaml`.

| Setting | D435 overhead | D405 wrist | Why |
|---|---|---|---|
| Profile | `rgb_camera.color_profile: 848x480x30` | `depth_module.color_profile: 848x480x30` | 16:9 keeps each sensor's full width (wide view of the workspace; whole gripper in the wrist view) |
| Stored by the recorder | 424x240 (16:9, no black bars) | 424x240 | SmolVLA pads to a square internally; small images keep RAM/disk manageable |
| Streams | colour only | colour only | the policy uses RGB; less USB bandwidth |
| Exposure | manual, 10 ms (`exposure: 100`, 0.1 ms units) | manual, 10 ms (`exposure: 10000`, µs) | identical images in every session; multiples of 10 ms do not flicker on 50 Hz mains LED/fluorescent light |
| Gain | 64 | 32 | tune once with the lab light, then freeze; prefer more light over longer exposure (motion blur; the D435 RGB sensor is rolling shutter) |
| Exposure priority | `auto_exposure_priority: false` | – | never trade frame rate for exposure |
| White balance | manual 4600 K | manual if the option exists (see file) | stable colours |
| Device selection | `FR3_D435_SERIAL` | `FR3_D405_SERIAL` | the right camera in the right role, always (serials: `rs-enumerate-devices -s`) |
| Robustness | `initial_reset: true`, `wait_for_device_timeout: -1`, `reconnect_timeout: 6` | same | recovers bad device states; an unplugged camera is waited for, not fatal |
| Stamps | `global_time_enabled: true` | same | host-clock stamps, which the pipeline uses for delay compensation |
| Monitoring | `diagnostics_period: 1.0` | same | real FPS on `/diagnostics` |
| Recorded per episode | `camera_info` (K, D, size) + sha256 of both YAML files | same | detects camera swaps, re-calibration and config changes |

Also changed to match: the record size (`DEFAULT_RECORD_HW = 240x424`), the fake cameras (848x480), and the Isaac
scene `fr3_moveit_scene2.usda` render products (848x480).

The exposure, gain and white-balance numbers are **starting points**. Tune them once at the lab (section 3), then keep
them in the YAML for the whole data collection and for deployment.

## 2b. In-camera processing and SDK filters: what to use

Rule for training data: **every automatic or "enhancing" step is either off or pinned to a fixed value.** A policy
learns from raw pixel statistics; anything the camera changes on its own (per scene, per session, per firmware) is a
shift between training and deployment. Visual robustness is added on purpose at training time instead (below).

| Feature | Setting | Reason |
|---|---|---|
| Auto exposure, auto white balance | off, fixed values | the main sources of drift |
| Brightness / contrast / gamma / hue / **saturation** | pinned at device defaults (0 / 50 / 300 / 0 / 64) | not automatic (there is no auto-saturation); pinned so a firmware update or a realsense-viewer session cannot change them silently |
| Sharpness | pinned at default (50) | higher adds halos and amplified sensor noise: features that do not generalize |
| Backlight compensation | 0 | only acts with auto exposure |
| Power-line frequency | 50 Hz | anti-flicker; only relevant with auto exposure, kept for safety |
| HDR (`depth_module.hdr_enabled`) | **off (forced)** | on the D405 the colour image comes from the depth module: HDR alternates exposure every frame, so colour frames would flicker between two brightnesses |
| Auto-exposure ROI | unused | only matters if auto exposure is used |
| Depth post-processing (decimation, spatial, temporal, hole-filling, disparity filters) | off | they act on depth only, and depth is disabled |
| `align_depth`, point cloud, colorizer | off | no depth in the policy input |
| Image compression (`image_transport` jpeg/png) | not used | lossy and CPU-heavy; topics stay raw on localhost |

The D405 colour ISP exposes its own controls on some firmware: list them at the lab
(`ros2 param list /camera/d405 | grep depth_module`) and pin them at their defaults like the D435's.

Where to add robustness instead: LeRobot's training-time image augmentation (random brightness, contrast, saturation,
hue, sharpness, small crops) on the recorded dataset. Enable it in the fine-tuning config (`dataset.image_transforms`).
This varies appearance in a controlled way, while the camera keeps delivering the same appearance at deployment.

When depth would be worth enabling: if a later policy uses depth (e.g. the D405's close-range depth for insertion).
Then enable `depth_module.depth_profile` with `align_depth.enable`, plus the spatial and temporal filters, and record it
as a separate feature. SmolVLA itself takes RGB only.

## 3. To do once at the lab (cannot be checked without the devices)

```bash
rs-enumerate-devices -s                                     # serials, firmware, USB type (must say 3.x)
rs-enumerate-devices | grep -A40 "Stereo Module" | grep -i "848x480.*RGB8.*30"   # D405 colour profile exists
export FR3_D435_SERIAL=<serial> FR3_D405_SERIAL=<serial>
bash scripts/launch/launch_realsense_cameras.sh --check     # both cameras stream
ros2 param dump /camera/d435 | grep -E "rgb_camera\.(color_profile|exposure|gain|white_balance|enable_auto|saturation|sharpness|contrast|gamma|brightness|hue)"
ros2 param dump /camera/d405 | grep -E "depth_module\.(color_profile|exposure|gain|enable_auto|hdr_enabled)"
ros2 param list /camera/d405 | grep -i white                # D405 white-balance option names, if any
ros2 topic hz /camera/d435/color/image_raw                  # ~30 Hz; same for /camera/d405/color/image_rect_raw
ros2 topic echo --once /camera/d435/color/camera_info       # HFOV = 2*atan(width / (2*K[0]))
```
### Locking the best values: `vla cam-tune`
With the final lab lighting on, the robot at home, and a grey card (or plain grey/white sheet) in view:
```bash
bash scripts/launch/start_realsense.sh d435 &                  # driver up with the current YAML
vla cam-tune d435 --roi 380,200,90,80 --exposure-roi 120,60,600,380          # dry run: prints the sweep
vla cam-tune d435 --roi 380,200,90,80 --exposure-roi 120,60,600,380 --write  # locks the result into the YAML
# same for the wrist camera with the card in front of the gripper: vla cam-tune d405 --roi ... --write
git add config/realsense && git commit -m "Lock camera settings for <lab, date>"
```
`--roi` is the grey card, `--exposure-roi` the task area (peg, hole, gripper path) whose brightness matters; ROIs are
pixels of the 848x480 image (the PNG snapshot draws both). What the tool does
(`scripts/tools/tune_cameras.py`, rules in `fr3_vla_core/camera_tuning.py`, tested against a camera model):
1. auto exposure and auto white balance off;
2. **white balance first**: sweep 2800–6500 K, keep the value that makes the grey card neutral (R = G = B). It changes
   the channel gains, so it must be fixed before clipping is judged;
3. **exposure and gain**: 10 ms, then 20 ms only if needed (both flicker-safe at 50 Hz); gain from low to high.
   It keeps the shortest exposure and the **lowest gain** that bring the task area to the target brightness
   (`--target-mean`, default 110/255) with < 0.2 % clipped pixels. If no setting reaches it, it keeps the brightest
   non-clipping one and says "add light". More light is the real fix: gain amplifies noise along with the signal;
4. writes a JSON report and a PNG snapshot to `data/camera_tuning/`, and with `--write` updates only the value fields
   in the YAML (comments are kept).
Re-run it whenever the lighting, a camera or its mount changes, and record new data only with the committed values.
Sharpness, contrast, gamma, saturation and hue are not tuned: they stay pinned at the defaults (section 2b).

Hardware: each camera on its own USB 3 port (ideally separate controllers), no passive hubs; for the D405 on the arm,
a certified USB-C 3.x cable with strain relief and slack at every joint.

## 4. Simulation to real alignment (Isaac Sim)
Mixing sim and real data, or testing a policy in sim, needs the same field of view and pose:
- Overhead: the **D455** asset is kept (it ships with Isaac), but its lens is overridden with the D435's
  (`focalLength 2.80`, `horizontalAperture 3.896` -> 69.6° wide at 848x480). Before that it was 90.5° wide: objects
  looked ~1.45x smaller than in the real camera, a critical gap for training on Isaac images. At the lab, set
  `focalLength = 3.896 * K[0] / 848` from the real `camera_info`, and move the camera to the real mount pose
  (see `LAB_RECORDING.md`); (1.55, 0, 1.15) m pitched 34° is a placeholder.
- Wrist camera: set its intrinsics from the real D405 `camera_info` (~87° wide) and its mount offset from the gripper CAD.
- Isaac publishes the wrist image on `/camera/d405/color/image_raw`, the real D405 on `image_rect_raw`; the pipeline
  subscribes to both.
