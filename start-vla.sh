#!/usr/bin/env bash
set -euo pipefail

# Usage: ./start-vla.sh [mujoco|isaac|real|standalone]     (default: standalone)
#   The target picks the ROS domain, using ASU-FR3's numbers so both stacks see each other:
#     mujoco, isaac -> 100 (ASU-FR3 sim)    real -> 101 (ASU-FR3 real arm)    standalone -> 102 (our fake sim only)
#   ROS_DOMAIN_ID=<n> overrides the number. RMW: fastdds (default) or RMW=cyclone; both stacks must use the same (run ASU-FR3 with RMW=fastdds).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-${FR3_TARGET:-standalone}}"
case "$TARGET" in
  mujoco|isaac) DOMAIN=100 ;;
  real)         DOMAIN=101 ;;
  standalone)   DOMAIN=102 ;;
  *) echo "start-vla.sh: target must be mujoco, isaac, real or standalone (got '$TARGET')" >&2; exit 2 ;;
esac
DOMAIN="${ROS_DOMAIN_ID:-$DOMAIN}"
case "${RMW:-fastdds}" in
  cyclone) RMW_ARGS=(-e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e CYCLONEDDS_URI=file:///root/cyclone_vla.xml
                     -e ROS_NETWORK_INTERFACE="${ROS_NETWORK_INTERFACE:-lo}") ;;
  fastdds) RMW_ARGS=(-e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -e FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp.xml) ;;
  *) echo "start-vla.sh: RMW must be cyclone or fastdds" >&2; exit 2 ;;
esac
echo "[start-vla] target=$TARGET  ROS_DOMAIN_ID=$DOMAIN  RMW=${RMW:-fastdds}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/docker/vla/hf_cache}"
mkdir -p "$HF_CACHE_DIR"

if command -v xhost >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
  xhost +local: >/dev/null 2>&1 || true
fi

docker run -it --rm --name fr3_vla \
  --gpus all \
  --privileged \
  --network=host --ipc=host \
  -e DISPLAY="${DISPLAY:-}" \
  -e QT_X11_NO_MITSHM=1 \
  -e ROS_DOMAIN_ID="$DOMAIN" \
  -e FR3_TARGET="$TARGET" \
  "${RMW_ARGS[@]}" \
  -e HF_HOME=/root/.cache/huggingface \
  -e VLA_MODEL_ID="${VLA_MODEL_ID:-}" \
  -e FR3_SETUP="${FR3_SETUP:-}" \
  -e FR3_OPERATOR="${FR3_OPERATOR:-}" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /dev:/dev \
  -v "$SCRIPT_DIR/config/fastdds_udp.xml":/root/fastdds_udp.xml:ro \
  -v "$SCRIPT_DIR/config/cyclone_vla.xml":/root/cyclone_vla.xml:ro \
  -v "$SCRIPT_DIR":/root/fr3_vla_ws \
  -v "$SCRIPT_DIR/vla_lib/vla":/usr/local/bin/vla:ro \
  -v "$HF_CACHE_DIR":/root/.cache/huggingface \
  -w /root/fr3_vla_ws \
  --device /dev/dri \
  fr3_vla:jazzy
