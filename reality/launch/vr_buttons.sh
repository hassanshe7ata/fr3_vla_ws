#!/usr/bin/env bash
# Start the left-controller relay (reality/tools/vr_buttons_relay.py) INSIDE the running ASU-FR3 container (it has quest2ros; the
# fr3_vla image does not). Nothing is installed or changed in that container: the script is piped in. Ctrl-C stops it.
#   reality/launch/vr_buttons.sh                 # finds the first running container whose name contains "asu-fr3"
#   VR_CONTAINER=<name> reality/launch/vr_buttons.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="${VR_CONTAINER:-$(docker ps --format '{{.Names}}' | grep -m1 'asu-fr3' || true)}"
[ -n "$C" ] || { echo "no running ASU-FR3 container (start the lab stack first: ./fr3 up real), or set VR_CONTAINER"; exit 1; }
echo "relay in container $C"
exec docker exec -i "$C" bash -c 'source /opt/ros/jazzy/setup.bash; source /home/ros/ros2_ws/install/setup.bash 2>/dev/null; exec python3 -u -' \
  < "$HERE/reality/tools/vr_buttons_relay.py"
