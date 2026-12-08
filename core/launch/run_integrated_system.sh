#!/usr/bin/env bash
# Unified Launcher for Moaz (Local SmolVLA) + CRISP FR3 Stack (gp_control/ASU-FR3)
# Run inside the fr3_vla:jazzy container (started via ~/start-vla.sh)
#
# Usage:
#   bash core/launch/run_integrated_system.sh --crisp     # Run Local SmolVLA + CRISP Bridge (connects to live CRISP stack / Isaac Sim / Real FR3)
#   bash core/launch/run_integrated_system.sh --realsense # Launch physical RealSense D405 + D435 cameras + Local SmolVLA + CRISP Bridge
#   bash core/launch/run_integrated_system.sh --test      # Run standalone test with simulated D405/D435 & dummy /joint_states
#
# Since 2026-12-08:
#   * VLA_MODEL must name the checkpoint (pretrained_model_merged); there is no silent fallback to the untrained smolvla_base.
#   * The dashboard (core/nodes/camera_web_dashboard.py, http://localhost:8080) owns /supervisor/mode and starts PAUSED: the policy
#     commands nothing until you press "Activate VLA" (or publish VLA_ACTIVE). Not started with --test (the tester sets the mode).
#   * --realsense never falls back to simulated images: no cameras = abort (fake pictures must never drive a real arm).
#   Example (lab):  VLA_MODEL=/root/fr3_vla_ws/data/outputs/RUN/checkpoints/last/pretrained_model_merged vla rb realsense

set -e

source /opt/ros/jazzy/setup.bash
export PATH=/opt/vla_venv/bin:$PATH

MODE="${1:---crisp}"
if [ -z "${VLA_MODEL:-}" ]; then
    echo "VLA_MODEL is not set: export VLA_MODEL=/root/fr3_vla_ws/data/outputs/<run>/checkpoints/last/pretrained_model_merged"; exit 2
fi
BRIDGE_MODE="${2:-cartesian}"
VLA_BLEND_STEPS="${VLA_BLEND_STEPS:-8}"
VLA_RTC="${VLA_RTC:-0}"
PIDS=()

cleanup() {
    echo ""
    echo "[Shutdown] Stopping all VLA + Bridge nodes..."
    pkill -INT -f realsense2_camera_node 2>/dev/null || true
    pkill -INT -f camera_web_dashboard.py 2>/dev/null || true
    pkill -INT -f rosbridge_websocket 2>/dev/null || true
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    sleep 1
    pkill -9 -f realsense2_camera_node 2>/dev/null || true
    pkill -9 -f camera_web_dashboard.py 2>/dev/null || true
    pkill -9 -f rosbridge_websocket 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [ "$MODE" == "--test" ]; then
    echo "=================================================================="
    echo " Starting Mode: STANDALONE TEST (Simulated D405/D435 + Joint States)"
    echo "=================================================================="
    python3 /root/fr3_vla_ws/core/tools/test_vla_pipeline.py &
    PIDS+=($!)
    sleep 1
elif [ "$MODE" == "--realsense" ]; then
    echo "=================================================================="
    echo " Starting 2 USB RealSense Cameras (D405 + D435) + Local SmolVLA + CRISP Bridge"
    echo "=================================================================="
    pkill -9 -f realsense2_camera_node 2>/dev/null || true
    sleep 1
    for dev in /sys/bus/usb/devices/*; do
        if [ -f "$dev/idVendor" ] && [ "$(cat "$dev/idVendor" 2>/dev/null)" = "8086" ]; then
            echo on > "$dev/power/control" 2>/dev/null || true
        fi
    done

    if lsusb 2>/dev/null | grep -qiE "8086:(0b5b|0b07)"; then
        ros2 launch realsense2_camera rs_launch.py \
            camera_namespace:=camera camera_name:=d405 device_type:=d405 \
            enable_color:=true enable_depth:=false enable_infra1:=false enable_infra2:=false &
        PIDS+=($!)
        sleep 2

        ros2 launch realsense2_camera rs_launch.py \
            camera_namespace:=camera camera_name:=d435 device_type:=d435 \
            enable_color:=true enable_depth:=false enable_infra1:=false enable_infra2:=false \
            rgb_camera.color_profile:=640x480x30 &
        PIDS+=($!)
        sleep 3
        echo "=== Checking camera resolutions against training (wrist 848x480, overhead 640x480) ==="
        if ! python3 /root/fr3_vla_ws/core/tools/check_cameras.py --timeout 15; then
            if [ "${VLA_CAM_CHECK:-on}" = "off" ]; then
                echo "  [WARN] camera check failed; continuing because VLA_CAM_CHECK=off"
            else
                echo "  [ABORT] cameras do not match training (fix above, or VLA_CAM_CHECK=off to start anyway)."
                exit 4
            fi
        fi
    else
        echo "  [ABORT] RealSense D405/D435 not detected (lsusb 8086:0b5b / 0b07). Plug them in and start again."
        echo "          (There is deliberately no fallback to simulated images when a real arm may be connected.)"
        exit 3
    fi
else
    echo "=================================================================="
    echo " Starting Mode: VLA + CRISP BRIDGE (Connected to CRISP / Isaac Sim / Real FR3)"
    echo "=================================================================="
fi

echo "=== Starting rosbridge (ws://localhost:9090) ==="
ros2 launch rosbridge_server rosbridge_websocket_launch.xml >/dev/null 2>&1 &
PIDS+=($!)
if [ "$MODE" == "--test" ]; then
    python3 /root/fr3_vla_ws/core/nodes/camera_web_dashboard.py --port 8080 --display-only &
    PIDS+=($!)
else
    echo "=== Starting the dashboard / supervisor (http://localhost:8080): mode PAUSED until you activate ==="
    python3 /root/fr3_vla_ws/core/nodes/camera_web_dashboard.py --port 8080 &
    PIDS+=($!)
fi

echo "=== Starting VLA <-> CRISP Bridge Node (--mode $BRIDGE_MODE, --blend-steps $VLA_BLEND_STEPS) ==="
python3 /root/fr3_vla_ws/core/nodes/vla_bridge_node.py --mode "$BRIDGE_MODE" --blend-steps "$VLA_BLEND_STEPS" &
PIDS+=($!)

if [ "$VLA_RTC" = "1" ]; then
    echo "=== Starting Local SmolVLA Node (5 Hz GPU Inference + Native LeRobot RTC) ==="
    python3 /root/fr3_vla_ws/core/nodes/local_vla_node.py --model-id "$VLA_MODEL" --max-image-age "${VLA_MAX_IMAGE_AGE:-0.2}" --rtc
else
    echo "=== Starting Local SmolVLA Node (5 Hz GPU Inference) ==="
    python3 /root/fr3_vla_ws/core/nodes/local_vla_node.py --model-id "$VLA_MODEL" --max-image-age "${VLA_MAX_IMAGE_AGE:-0.2}"
fi
