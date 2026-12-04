#!/usr/bin/env bash
# start_realsense.sh d435|d405 -- start ONE RealSense driver with the repository's versioned config file.
#   d435 -> role overhead, config/realsense/d435_overhead.yaml, /camera/d435/color/image_raw
#   d405 -> role wrist,    config/realsense/d405_wrist.yaml,    /camera/d405/color/image_rect_raw
# Device selection: FR3_D435_SERIAL / FR3_D405_SERIAL (serial numbers from `rs-enumerate-devices -s`) when set,
# otherwise by device type (the first connected device whose name matches; also matches e.g. a D435i).
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
name="${1:?usage: start_realsense.sh d435|d405}"
case "$name" in
  d435) cfg="$REPO/config/realsense/d435_overhead.yaml"; serial="${FR3_D435_SERIAL:-}" ;;
  d405) cfg="$REPO/config/realsense/d405_wrist.yaml";    serial="${FR3_D405_SERIAL:-}" ;;
  *) echo "usage: start_realsense.sh d435|d405" >&2; exit 2 ;;
esac
if [ -n "$serial" ]; then
    select_dev=(serial_no:="_${serial}")   # leading "_" keeps serials with leading zeros a string
else
    select_dev=(device_type:="$name")
fi
exec ros2 launch realsense2_camera rs_launch.py camera_namespace:=camera camera_name:="$name" \
    "${select_dev[@]}" config_file:="$cfg"
