#!/usr/bin/env python3
"""Quest 2 LEFT controller -> supervisor commands (the right controller stays the ASU-FR3 tele-op's: grip = clutch, trigger = gripper,
B = home). Runs where quest2ros is installed, i.e. inside the ASU-FR3 container: start it with reality/launch/vr_buttons.sh.

  X (button_lower)          -> record_toggle   (start an episode / stop and save it)
  Y (button_upper)          -> record_discard  (throw the current episode away)
  left grip (press_middle)  -> pause           (the VLA policy stops; tele-op is unaffected)
Each acts once per press (rising edge). Publishes std_msgs/String on /supervisor/command.
"""
import rclpy
from quest2ros.msg import OVR2ROSInputs
from rclpy.node import Node
from rclpy.qos import qos_profile_system_default
from std_msgs.msg import String


class Relay(Node):
    def __init__(self):
        super().__init__("supervisor_vr_buttons")
        self.pub = self.create_publisher(String, "/supervisor/command", 10)
        self.prev = {"x": False, "y": False, "grip": False}
        self.create_subscription(OVR2ROSInputs, "q2r_left_hand_inputs", self.on_inputs, qos_profile_system_default)
        self.get_logger().info("left controller: X = record start/stop+save, Y = discard, grip = pause VLA")

    def edge(self, key, now, cmd):
        if now and not self.prev[key]:
            self.pub.publish(String(data=cmd))
            self.get_logger().info(f"-> {cmd}")
        self.prev[key] = now

    def on_inputs(self, m):
        self.edge("x", bool(m.button_lower), "record_toggle")
        self.edge("y", bool(m.button_upper), "record_discard")
        self.edge("grip", m.press_middle > 0.8, "pause")


def main():
    rclpy.init()
    node = Relay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
