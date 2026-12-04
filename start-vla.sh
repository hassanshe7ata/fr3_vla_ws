#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" \
  -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/root/fastdds_udp.xml \
  -e HF_HOME=/root/.cache/huggingface \
  -e VLA_MODEL_ID="${VLA_MODEL_ID:-}" \
  -e FR3_SETUP="${FR3_SETUP:-}" \
  -e FR3_OPERATOR="${FR3_OPERATOR:-}" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /dev:/dev \
  -v "$SCRIPT_DIR/config/fastdds_udp.xml":/root/fastdds_udp.xml:ro \
  -v "$SCRIPT_DIR":/root/fr3_vla_ws \
  -v "$SCRIPT_DIR/vla_lib/vla":/usr/local/bin/vla:ro \
  -v "$HF_CACHE_DIR":/root/.cache/huggingface \
  -w /root/fr3_vla_ws \
  --device /dev/dri \
  fr3_vla:jazzy
