#!/usr/bin/env bash
# Standalone launcher & verifier for Intel RealSense D405 (Wrist) and D435 (Overhead)
# Run inside the container (e.g., started via ~/start-vla.sh)
#
# Usage:
#   bash scripts/launch/launch_realsense_cameras.sh           # Launch both cameras and keep streaming
#   bash scripts/launch/launch_realsense_cameras.sh --check   # Enumerate devices, launch, verify frames, and exit

set -e

if [ -f /opt/ros/jazzy/setup.bash ]; then
    source /opt/ros/jazzy/setup.bash
elif [ -f /opt/ros/humble/setup.bash ]; then
    source /opt/ros/humble/setup.bash
fi

echo "=== 0. Cleaning up any leftover RealSense nodes & disabling USB autosuspend ==="
pkill -9 -f realsense2_camera_node 2>/dev/null || true
pkill -9 -f "rs_launch.py" 2>/dev/null || true
pkill -9 -f "supervisor_node.py --view-only" 2>/dev/null || true
pkill -9 -f rosbridge_websocket 2>/dev/null || true
sleep 1

# Prevent Linux USB autosuspend on Intel RealSense devices (Vendor 8086)
for dev in /sys/bus/usb/devices/*; do
    if [ -f "$dev/idVendor" ] && [ "$(cat "$dev/idVendor" 2>/dev/null)" = "8086" ]; then
        if [ -f "$dev/power/control" ]; then
            echo on > "$dev/power/control" 2>/dev/null || true
        fi
    fi
done

echo "=== 1. Checking connected USB RealSense devices ==="
rs-enumerate-devices -s

cleanup() {
    echo ""
    echo "[Shutdown] Stopping RealSense camera nodes & camera view..."
    pkill -INT -f realsense2_camera_node 2>/dev/null || true
    pkill -INT -f "rs_launch.py" 2>/dev/null || true
    pkill -INT -f "supervisor_node.py --view-only" 2>/dev/null || true
    pkill -INT -f rosbridge_websocket 2>/dev/null || true
    sleep 1
    pkill -9 -f realsense2_camera_node 2>/dev/null || true
    pkill -9 -f "rs_launch.py" 2>/dev/null || true
    pkill -9 -f "supervisor_node.py --view-only" 2>/dev/null || true
    pkill -9 -f rosbridge_websocket 2>/dev/null || true
}
trap cleanup EXIT INT TERM

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "=== 2. RealSense D405 (wrist) with config/realsense/d405_wrist.yaml -> /camera/d405/color/image_rect_raw ==="
bash "$HERE/start_realsense.sh" d405 &
sleep 2
echo "=== 3. RealSense D435 (overhead) with config/realsense/d435_overhead.yaml -> /camera/d435/color/image_raw ==="
bash "$HERE/start_realsense.sh" d435 &

if [ "$1" == "--check" ]; then
    sleep 4
    echo "=== 4. Verifying ROS 2 RGB frames from both cameras ==="
    python3 -c '
import sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

rclpy.init()
node = Node("realsense_verifier")
got = {}
counts = {"D405": 0, "D435": 0}
def cb405(m):
    got["D405"] = (m.width, m.height, m.encoding)
    counts["D405"] += 1
def cb435(m):
    got["D435"] = (m.width, m.height, m.encoding)
    counts["D435"] += 1

node.create_subscription(Image, "/camera/d405/color/image_rect_raw", cb405, qos_profile_sensor_data)
node.create_subscription(Image, "/camera/d405/color/image_raw", cb405, qos_profile_sensor_data)
node.create_subscription(Image, "/camera/d435/color/image_raw", cb435, qos_profile_sensor_data)

t0 = time.time()
while time.time() - t0 < 5.0 and (counts["D405"] < 15 or counts["D435"] < 15):
    rclpy.spin_once(node, timeout_sec=0.05)

for cam in ("D405", "D435"):
    if cam in got:
        w, h, enc = got[cam]
        print(f"  [OK] {cam} streaming: {w}x{h} ({enc}) — received {counts[cam]} frames")
    else:
        print(f"  [ERROR] {cam} did not publish frames within timeout!")
rclpy.shutdown()
sys.exit(0 if len(got) == 2 else 1)
'
    exit 0
fi

echo "=== 4. Starting rosbridge_websocket (ws://localhost:9090) & camera view (http://localhost:8081, view-only supervisor) ==="
sleep 3
ros2 launch rosbridge_server rosbridge_websocket_launch.xml >/dev/null 2>&1 &
python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/scripts/nodes/supervisor_node.py" --view-only --port 8081 &

echo "=================================================================="
echo " Both RealSense cameras are running!"
echo " -> Camera view (view-only supervisor): http://localhost:8081"
echo " -> Rosbridge WebSocket active: ws://localhost:9090"
echo " Press Ctrl+C to stop."
echo "=================================================================="
wait
