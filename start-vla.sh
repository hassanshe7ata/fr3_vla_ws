#!/usr/bin/env bash
# Launch the fr3_vla container on the digital twin's ROS network: domain 89, CycloneDDS, loopback (the twin's own settings).
# The twin project (mujoco-isaac-integeration) is the single source of its DDS config and of the Python client (twin_client).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TWIN_DIR="${TWIN_DIR:-$HOME/Desktop/mujoco-isaac-integeration}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/docker/vla/hf_cache}"
mkdir -p "$HF_CACHE_DIR"

for f in "$TWIN_DIR/config/cyclone_lo.xml" "$TWIN_DIR/twin/twin_client.py"; do
  [ -f "$f" ] || { echo "twin project not found: $f (set TWIN_DIR to the mujoco-isaac-integeration folder)"; exit 1; }
done

if command -v xhost >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
  xhost +local: >/dev/null 2>&1 || true
fi

# PYTHONPATH below: .pylib is a transformers 5.5.x overlay (lerobot 0.6.1 needs <5.6; see the Dockerfile note)
TTY=-i; [ -t 0 ] && [ -t 1 ] && TTY=-it    # a command can be passed: ./start-vla.sh bash -c "..."
docker run $TTY --rm --name "${VLA_NAME:-fr3_vla}" \
  --gpus all \
  --privileged \
  --network=host --ipc=host \
  -e DISPLAY="${DISPLAY:-}" \
  -e QT_X11_NO_MITSHM=1 \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-89}" \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e ROS_NETWORK_INTERFACE=lo \
  -e CYCLONEDDS_URI=file:///root/twin_config/cyclone_lo.xml \
  -e PYTHONPATH=/root/fr3_vla_ws/.pylib:/root/twin:/root/fr3_vla_ws/core \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e VLA_IMAGE_QOS=reliable \
  -e VLA_COMPILE=reduce-overhead \
  -e VLA_SPEED_LIMIT_FRAC="${VLA_SPEED_LIMIT_FRAC:-0.6}" \
  -e TORCHINDUCTOR_CACHE_DIR=/root/fr3_vla_ws/.cache/inductor \
  -e TRITON_CACHE_DIR=/root/fr3_vla_ws/.cache/triton \
  -e HF_HOME=/root/.cache/huggingface \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /dev:/dev \
  -v "$TWIN_DIR/config":/root/twin_config:ro \
  -v "$TWIN_DIR/twin":/root/twin:ro \
  -v "$SCRIPT_DIR":/root/fr3_vla_ws \
  -v "$SCRIPT_DIR/vla_lib/vla":/usr/local/bin/vla:ro \
  -v "$HF_CACHE_DIR":/root/.cache/huggingface \
  -w /root/fr3_vla_ws \
  --device /dev/dri \
  fr3_vla:jazzy "$@"
