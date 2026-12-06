"""QoS for the camera subscriptions, switchable per environment.

Default: sensor-data (best effort), as for real RealSense cameras. On the digital twin the images travel over CycloneDDS UDP on
loopback, where a 1 MB best-effort image loses fragments (kernel socket buffer 208 KB): start-vla.sh sets VLA_IMAGE_QOS=reliable.
"""
import os

from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data


def image_qos():
    if os.environ.get("VLA_IMAGE_QOS", "").lower() == "reliable":
        return QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
    return qos_profile_sensor_data
