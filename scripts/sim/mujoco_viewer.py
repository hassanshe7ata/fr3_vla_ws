#!/usr/bin/env python3
"""Headed MuJoCo view of whatever publishes /joint_states (fake FR3, ASU-FR3's MuJoCo stack, the real arm, a bag replay).

A MIRROR, not a simulator: physics never steps. Each frame copies the latest joint positions into ASU-FR3's model
(same joint names: fr3_joint1..7, fr3_finger_joint1/2) and runs forward kinematics. The bridge's next target
(/vla/target_preview) is drawn as a second, translucent arm, so you see where the VLA is sending the arm.

Needs the `mujoco` Python package (3.2.6, like ASU-FR3) and ASU-FR3's models folder:
  python3 -m venv --system-site-packages .venv-mujoco && .venv-mujoco/bin/pip install mujoco==3.2.6
  source /opt/ros/jazzy/setup.bash && .venv-mujoco/bin/python scripts/sim/mujoco_viewer.py
"""
import argparse
import os
import sys
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from fr3_vla_core.config import TOPIC_TARGET_PREVIEW  # noqa: E402
from fr3_vla_core.ros_io import spin_in_background  # noqa: E402

DEFAULT_SCENE = os.path.expanduser("~/Desktop/GP/codes/ASU-FR3/models/scene_fric_gravcomp_v8f.xml")


class JointMirror(Node):
    def __init__(self, topics):
        super().__init__("mujoco_viewer")
        self.lock = threading.Lock()
        self.latest = {}          # topic -> {joint name: position}
        self.stamp = {}           # topic -> receive time
        for t in topics:
            # best effort: accepts reliable and best-effort publishers alike
            self.create_subscription(JointState, t, lambda m, t=t: self._on(t, m), qos_profile_sensor_data)

    def _on(self, topic, msg):
        with self.lock:
            d = self.latest.setdefault(topic, {})
            d.update(zip(msg.name, msg.position))
            self.stamp[topic] = time.monotonic()

    def get(self, topic):
        with self.lock:
            return dict(self.latest.get(topic, {})), self.stamp.get(topic)


def qpos_index(m):
    return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): m.jnt_qposadr[j]
            for j in range(m.njnt) if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)}


def apply(m, d, idx, joints):
    for name, q in joints.items():
        if name in idx and np.isfinite(q):
            d.qpos[idx[name]] = q
    mujoco.mj_kinematics(m, d)


def draw_ghost(viewer, m, d_ghost):
    """The target arm as translucent copies of the robot's geoms, added to the user scene each frame."""
    scn = viewer.user_scn
    scn.ngeom = 0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or scn.ngeom >= scn.maxgeom:
            continue      # world geoms (floor, table) are not part of the arm
        if m.geom_contype[g] and m.geom_group[g] >= 3:
            continue      # collision-only geoms: skip, the visual ones are enough
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], m.geom_type[g], m.geom_size[g], d_ghost.geom_xpos[g],
                            d_ghost.geom_xmat[g], np.array([0.2, 0.8, 1.0, 0.25], np.float32))
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            scn.geoms[scn.ngeom].dataid = m.geom_dataid[g]
        scn.ngeom += 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default=os.environ.get("FR3_MJCF", DEFAULT_SCENE), help="MuJoCo scene XML (ASU-FR3 models/)")
    p.add_argument("--topic", default="/joint_states")
    p.add_argument("--no-ghost", action="store_true", help="do not draw the bridge target (/vla/target_preview)")
    p.add_argument("--fps", type=float, default=60.0)
    args = p.parse_args()

    m = mujoco.MjModel.from_xml_path(args.scene)
    d, d_ghost = mujoco.MjData(m), mujoco.MjData(m)
    idx = qpos_index(m)
    rclpy.init()
    node = JointMirror([args.topic] + ([] if args.no_ghost else [TOPIC_TARGET_PREVIEW]))
    spin_in_background(node)
    print(f"[mujoco_viewer] {os.path.basename(args.scene)}  mirroring {args.topic}"
          + ("" if args.no_ghost else f"  ghost = {TOPIC_TARGET_PREVIEW}"), flush=True)

    warned, joints_seen = False, False
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = (0.35, 0.0, 0.35)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.9, 135.0, -25.0
        while viewer.is_running() and rclpy.ok():
            t0 = time.monotonic()
            joints, stamp = node.get(args.topic)
            if stamp is None or t0 - stamp > 1.0:
                if not warned:
                    print(f"[mujoco_viewer] waiting for {args.topic} (nothing received in the last second)", flush=True)
                    warned = True
            elif warned or not joints_seen:
                print(f"[mujoco_viewer] receiving {args.topic}: {len(joints)} joints", flush=True)
                warned, joints_seen = False, True
            with viewer.lock():
                apply(m, d, idx, joints)
                if not args.no_ghost:
                    target, ts = node.get(TOPIC_TARGET_PREVIEW)
                    if target and ts is not None and t0 - ts < 1.0:
                        d_ghost.qpos[:] = d.qpos
                        apply(m, d_ghost, idx, target)
                        draw_ghost(viewer, m, d_ghost)
                    else:
                        viewer.user_scn.ngeom = 0
            viewer.sync()
            time.sleep(max(0.0, 1.0 / args.fps - (time.monotonic() - t0)))
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
