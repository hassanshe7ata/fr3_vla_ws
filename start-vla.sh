#!/usr/bin/env bash
# Launch the fr3_vla container.
#   default (VLA_NET=twin): the digital twin's ROS network: domain 89, CycloneDDS on loopback (the twin's own settings). The twin project
#     (mujoco-isaac-integeration) is the single source of its DDS config and of the Python client (twin_client).
#   VLA_NET=lab: the real ASU-FR3 stack's network (./fr3 up real): domain 101, CycloneDDS multicast on ROS_NETWORK_INTERFACE (default: the
#     card of the default route), config/cyclone_lab.xml. The twin folder is optional. Example:
#       VLA_NET=lab VLA_MODEL=/root/fr3_vla_ws/data/outputs/RUN/checkpoints/last/pretrained_model_merged ./start-vla.sh
#     Override with ROS_DOMAIN_ID / ROS_NETWORK_INTERFACE if the lab stack was started differently.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TWIN_DIR="${TWIN_DIR:-$HOME/Desktop/mujoco-isaac-integeration}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/docker/vla/hf_cache}"
mkdir -p "$HF_CACHE_DIR"

VLA_NET="${VLA_NET:-twin}"
if [ "$VLA_NET" = "lab" ]; then
  DOMAIN="${ROS_DOMAIN_ID:-101}"
  IFACE="${ROS_NETWORK_INTERFACE:-$(ip route show default 2>/dev/null | awk '{print $5; exit}')}"
  [ -n "$IFACE" ] || { echo "VLA_NET=lab: no network card found; set ROS_NETWORK_INTERFACE"; exit 1; }
  DDS_DIR="$SCRIPT_DIR/config"; DDS_FILE=cyclone_lab.xml
  TWIN_SRC="$TWIN_DIR/twin"; [ -d "$TWIN_SRC" ] || TWIN_SRC="$SCRIPT_DIR/config"   # no twin in the lab: mount something harmless
  echo "start-vla: LAB network: ROS_DOMAIN_ID=$DOMAIN, CycloneDDS on $IFACE (config/cyclone_lab.xml), model ${VLA_MODEL:-<unset>}"
else
  for f in "$TWIN_DIR/config/cyclone_lo.xml" "$TWIN_DIR/twin/twin_client.py"; do
    [ -f "$f" ] || { echo "twin project not found: $f (set TWIN_DIR to the mujoco-isaac-integeration folder, or VLA_NET=lab)"; exit 1; }
  done
  DOMAIN="${ROS_DOMAIN_ID:-89}"; IFACE=lo; DDS_DIR="$TWIN_DIR/config"; DDS_FILE=cyclone_lo.xml; TWIN_SRC="$TWIN_DIR/twin"
fi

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
  -e ROS_DOMAIN_ID="$DOMAIN" \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e ROS_NETWORK_INTERFACE="$IFACE" \
  -e CYCLONEDDS_URI="file:///root/twin_config/$DDS_FILE" \
  -e VLA_NET="$VLA_NET" \
  -e VLA_MODEL="${VLA_MODEL:-}" \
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
  -v "$DDS_DIR":/root/twin_config:ro \
  -v "$TWIN_SRC":/root/twin:ro \
  -v "$SCRIPT_DIR":/root/fr3_vla_ws \
  -v "$SCRIPT_DIR/vla_lib/vla":/usr/local/bin/vla:ro \
  -v "$HF_CACHE_DIR":/root/.cache/huggingface \
  -w /root/fr3_vla_ws \
  --device /dev/dri \
  fr3_vla:jazzy "$@"
