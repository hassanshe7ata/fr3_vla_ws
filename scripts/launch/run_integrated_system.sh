#!/usr/bin/env bash
# Integrated launcher: VLA policy + bridge (+ cameras / simulated robot), inside the fr3_vla container (or any ROS 2 Jazzy shell).
#
# The supervisor chooses each piece of hardware explicitly:
#   --robot   crisp | fake                    crisp: the CRISP stack (Isaac Sim or the real FR3) is already running
#                                             fake : scripts/sim/fake_fr3.py (CRISP-gate-like FR3, no hardware)
#   --cameras realsense | fake | external     realsense: start the D435/D405 drivers here
#                                             fake     : scripts/sim/fake_cameras.py
#                                             external : someone else publishes them (Isaac Sim, another launcher)
#   --policy  smolvla | mock                  smolvla needs VLA_MODEL_ID; mock needs no GPU
#   --bridge  trajectory | stream
# Presets (first argument, optional; later options override them):
#   --crisp     = --robot crisp --cameras external --policy smolvla      (default)
#   --realsense = --robot crisp --cameras realsense --policy smolvla
#   --sim       = --robot fake  --cameras fake     --policy mock
# A trailing "trajectory" or "stream" is accepted as the bridge mode (old syntax).
#
# Missing hardware is reported, never fatal: the stack starts anyway, the policy waits ("missing ... camera: no publisher
# on <topic>") and the recorder drops frames until the device appears. Fake pieces are not started when a real publisher
# already exists on their topics. The arm moves only after `vla mode on` (+ `vla instruct "..."`); `vla mode off` stops it.
#
# Environment: VLA_MODEL_ID, VLA_RTC=1, VLA_BLEND_STEPS (default 8), VLA_POLICY_ARGS (extra policy flags).

set -eo pipefail
[ -f /opt/ros/jazzy/setup.bash ] && source /opt/ros/jazzy/setup.bash
[ -d /opt/vla_venv/bin ] && export PATH=/opt/vla_venv/bin:$PATH
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ROBOT=crisp; CAMERAS=external; POLICY=smolvla; BRIDGE_MODE=trajectory
while [ $# -gt 0 ]; do
    case "$1" in
        --crisp)      ROBOT=crisp; CAMERAS=external; POLICY=smolvla ;;
        --realsense)  ROBOT=crisp; CAMERAS=realsense; POLICY=smolvla ;;
        --sim)        ROBOT=fake;  CAMERAS=fake;      POLICY=mock ;;
        --robot)      ROBOT="$2"; shift ;;
        --cameras)    CAMERAS="$2"; shift ;;
        --policy)     POLICY="$2"; shift ;;
        --bridge)     BRIDGE_MODE="$2"; shift ;;
        trajectory|stream) BRIDGE_MODE="$1" ;;
        -h|--help)    sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "[error] unknown option '$1' (see --help)" >&2; exit 2 ;;
    esac
    shift
done
case "$ROBOT" in crisp|fake) ;; *) echo "[error] --robot crisp|fake" >&2; exit 2 ;; esac
case "$CAMERAS" in realsense|fake|external) ;; *) echo "[error] --cameras realsense|fake|external" >&2; exit 2 ;; esac
case "$POLICY" in smolvla|mock) ;; *) echo "[error] --policy smolvla|mock" >&2; exit 2 ;; esac

VLA_BLEND_STEPS="${VLA_BLEND_STEPS:-8}"
VLA_RTC="${VLA_RTC:-0}"
PIDS=()
WARNINGS=()
cleanup() {
    echo -e "\n[shutdown] stopping VLA stack"
    for pid in "${PIDS[@]}"; do kill -INT "$pid" 2>/dev/null || true; done
    sleep 2
    for pid in "${PIDS[@]}"; do kill -9 "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM
start() { "$@" & PIDS+=($!); }
warn() { echo "[warning] $*" >&2; WARNINGS+=("$*"); }

# number of publishers already on a topic (0 if none / ros2 CLI unavailable)
publishers() { timeout 10 python3 "$REPO/scripts/tools/topic_publishers.py" "$1" 2>/dev/null || echo 0; }

echo "=== hardware: robot=$ROBOT cameras=$CAMERAS policy=$POLICY bridge=$BRIDGE_MODE ==="

# ROS domains (same numbers as ASU-FR3): 100 = its MuJoCo / Isaac stack, 101 = the real arm, 102 = our standalone fake sim
DOMAIN="${ROS_DOMAIN_ID:-0}"
echo "=== ROS_DOMAIN_ID=$DOMAIN  RMW=${RMW_IMPLEMENTATION:-default} ==="
if [ "$ROBOT" = fake ] && { [ "$DOMAIN" = 100 ] || [ "$DOMAIN" = 101 ]; }; then
    warn "fake robot on domain $DOMAIN, which belongs to ASU-FR3 (100 sim, 101 real): use ./start-vla.sh standalone (domain 102) for the fake sim"
fi
if [ "$ROBOT" = crisp ] && [ "$DOMAIN" != 100 ] && [ "$DOMAIN" != 101 ]; then
    warn "robot=crisp but ROS_DOMAIN_ID=$DOMAIN: ASU-FR3 runs on 100 (mujoco/isaac) or 101 (real); start the container with ./start-vla.sh mujoco|real"
fi

# ------------------------------------------------------------------ robot
if [ "$ROBOT" = fake ]; then
    n=$(publishers /joint_states); n=${n:-0}
    if [ "$n" -gt 0 ]; then
        warn "/joint_states already has $n publisher(s) (a real or simulated robot is running): the fake robot is NOT started"
    else
        start python3 "$REPO/scripts/sim/fake_fr3.py"
    fi
fi

# ------------------------------------------------------------------ cameras
case "$CAMERAS" in
  realsense)
    for dev in /sys/bus/usb/devices/*; do  # no USB autosuspend on Intel RealSense
        [ "$(cat "$dev/idVendor" 2>/dev/null)" = "8086" ] && echo on > "$dev/power/control" 2>/dev/null || true
    done
    usb="$(lsusb 2>/dev/null || true)"
    for cam in "d405:0b5b:wrist" "d435:0b07:overhead"; do
        IFS=: read -r name pid role <<< "$cam"
        if grep -qi "8086:$pid" <<< "$usb"; then
            echo "=== RealSense ${name^^} ($role), config/realsense/*.yaml, 848x480 @ 30 Hz -> /camera/$name/color/... ==="
            start bash "$REPO/scripts/launch/start_realsense.sh" "$name"
            sleep 2
        else
            warn "RealSense ${name^^} ($role, USB 8086:$pid) not detected: /camera/$name/color/image_raw will have no publisher. The policy waits and the recorder drops frames until it is there (plug it in and run scripts/launch/launch_realsense_cameras.sh, or choose --cameras fake for a test)"
        fi
    done
    ;;
  fake)
    n=$(publishers /camera/d435/color/image_raw); n=${n:-0}
    if [ "$n" -gt 0 ]; then
        warn "camera topics already have publishers (real cameras or Isaac Sim): the fake cameras are NOT started"
    else
        start python3 "$REPO/scripts/sim/fake_cameras.py"
    fi
    ;;
  external) echo "=== cameras: expecting /camera/d435 and /camera/d405 from Isaac Sim or another launcher ===" ;;
esac
if [ "$ROBOT" = crisp ] && [ "$CAMERAS" = fake ]; then
    warn "REAL robot with FAKE cameras: the policy would act on synthetic images. Use this only with the mock policy or for interface tests; the arm moves only after 'vla mode on'"
fi

# ------------------------------------------------------------------ policy arguments
if [ "$POLICY" = mock ]; then
    POLICY_ARGS=(--policy mock)
else
    POLICY_ARGS=(--policy smolvla --model-id "${VLA_MODEL_ID:-}")
fi
[ "$VLA_RTC" = "1" ] && POLICY_ARGS+=(--rtc) && VLA_BLEND_STEPS=0
# shellcheck disable=SC2206
POLICY_ARGS+=(${VLA_POLICY_ARGS:-})

echo "=== rosbridge ws://localhost:9090, supervisor http://localhost:8080 (vla sup) ==="
start ros2 launch rosbridge_server rosbridge_websocket_launch.xml >/dev/null 2>&1
start python3 "$REPO/scripts/nodes/supervisor_node.py" --port "${VLA_SUPERVISOR_PORT:-8080}"
echo "=== bridge (--mode $BRIDGE_MODE, --blend-steps $VLA_BLEND_STEPS) ==="
start python3 "$REPO/scripts/nodes/vla_bridge_node.py" --mode "$BRIDGE_MODE" --blend-steps "$VLA_BLEND_STEPS"

if [ "${#WARNINGS[@]}" -gt 0 ]; then
    echo "------------------------------------------------------------------" >&2
    echo " Started with ${#WARNINGS[@]} warning(s):" >&2
    for w in "${WARNINGS[@]}"; do echo "  - $w" >&2; done
    echo "------------------------------------------------------------------" >&2
fi

if [ "$POLICY" = smolvla ] && [ -z "${VLA_MODEL_ID:-}" ]; then
    echo "[warning] no policy started: set VLA_MODEL_ID to an FR3 SmolVLA checkpoint (or choose --policy mock)." >&2
    echo "          Cameras, bridge and supervisor keep running; Ctrl+C to stop." >&2
    wait
else
    echo "=== policy: ${POLICY_ARGS[*]} ==="
    python3 "$REPO/scripts/nodes/local_vla_node.py" "${POLICY_ARGS[@]}"
fi
