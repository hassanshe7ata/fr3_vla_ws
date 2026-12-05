"""Single source of truth for robot constants, limits, topics and data conventions.

Every node, tool and test imports these values instead of re-declaring them, so the
recorder, the converter, the policy node and the bridge cannot drift apart.
"""

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- robot
ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
FINGER_JOINT_NAMES = ["fr3_finger_joint1", "fr3_finger_joint2"]
GRIPPER_NAME = "gripper_opening"  # normalized: 0.0 = fully closed, 1.0 = fully open
ACTION_NAMES = ARM_JOINT_NAMES + [GRIPPER_NAME]  # the 8-D state / action layout used everywhere
STATE_DIM = ACTION_DIM = len(ACTION_NAMES)

# FR3 specification values (identical to ASU-FR3 config/lab_config.py HEAT_GUARD).
JOINT_LOWER = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
JOINT_UPPER = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
JOINT_VMAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])  # rad/s
# Ready pose: the initial pose of every run and episode (team value, 2026-12-05). Checked with ASU-FR3's MuJoCo model
# (scene_fric_gravcomp_v8f) and the fin-ray TCP offset 0.12012 m: TCP at (0.461, 0.000, 0.230) m in the base frame,
# hand pointing straight down (x, y, z, w = 1, 0, 0, 0), gripper open at 0.06 m.
READY_Q = np.array([0.0, -0.1521, 0.0, -2.4724, 0.0, 2.3288, 0.7853])
READY_TCP_POS = np.array([0.460, 0.000, 0.230])           # m, base frame
READY_TCP_QUAT_XYZW = np.array([1.0, 0.0, 0.0, 0.0])      # pointing straight down
READY_GRIPPER_WIDTH = 0.06                                 # m between the fingers (0.03 m per finger joint)


@dataclass(frozen=True)
class GripperCalibration:
    """Maps the measured per-finger joint position [m] to the normalized opening [0, 1]."""

    closed: float
    open: float

    def normalize(self, finger_pos: float) -> float:
        return float(np.clip((finger_pos - self.closed) / (self.open - self.closed), 0.0, 1.0))

    def denormalize(self, opening: float) -> float:
        return float(self.closed + np.clip(opening, 0.0, 1.0) * (self.open - self.closed))


GRIPPER_CALIBRATIONS = {
    # Isaac Sim custom fin-ray gripper USD (vla_lib/commands/control_gripper.py): 0 mm .. 80 mm gap
    "isaac_finray": GripperCalibration(closed=-0.0215, open=0.0185),
    # Real Franka Hand (fin-ray fingertips mounted on it): franka_gripper reports 0 .. 0.04 m per finger
    "franka_hand": GripperCalibration(closed=0.0, open=0.04),
}


# ---------------------------------------------------------------- bridge safety (defence in depth; the CRISP gate is the last word)
@dataclass
class SafetyLimits:
    """Rough, deliberately conservative numbers for VLA execution.

    They sit well inside the CRISP safety_gate (joint_margin 0.10 rad, speed trip at 0.70 x vmax,
    max_joint_lead 0.25 rad) so that a VLA trajectory is limited by the bridge and never *refused*
    or *tripped* by the gate, which would stop the arm.
    """

    joint_margin: float = 0.15  # rad kept inside the hard range (gate: 0.10)
    speed_fraction: float = 0.25  # of JOINT_VMAX (gate trips at 0.70); j1-4 -> 0.65 rad/s
    max_start_deviation: float = 0.25  # rad: reject a chunk whose first executed point is this far from the measured joints
    max_state_age: float = 0.10  # s: refuse to command on older joint states
    lower: np.ndarray = field(default_factory=lambda: JOINT_LOWER.copy())
    upper: np.ndarray = field(default_factory=lambda: JOINT_UPPER.copy())
    vmax: np.ndarray = field(default_factory=lambda: JOINT_VMAX.copy())

    def q_min(self) -> np.ndarray:
        return self.lower + self.joint_margin

    def q_max(self) -> np.ndarray:
        return self.upper - self.joint_margin

    def max_step(self, f_exec_hz: float) -> np.ndarray:
        return self.speed_fraction * self.vmax / float(f_exec_hz)


# ---------------------------------------------------------------- timing / chunks
F_EXEC_HZ = 30.0  # execution / recording rate of the action chunk (dataset fps)

# ---------------------------------------------------------------- cameras (role -> topics); roles are the dataset feature suffixes
CAMERA_TOPICS = {
    "overhead": ["/camera/d435/color/image_raw", "/camera/d435/color/image_rect_raw"],
    "wrist": ["/camera/d405/color/image_raw", "/camera/d405/color/image_rect_raw"],  # real D405: image_rect_raw; Isaac: image_raw
}
CAMERA_INFO_TOPICS = {"overhead": "/camera/d435/color/camera_info", "wrist": "/camera/d405/color/camera_info"}
CAMERA_ROLES = list(CAMERA_TOPICS)
IMAGE_FEATURE_PREFIX = "observation.images."
DEFAULT_RECORD_HW = (240, 424)  # (H, W): 16:9, same aspect as the 848x480 camera profiles (config/realsense/*.yaml)

# ---------------------------------------------------------------- topics
TOPIC_ACTION_CHUNK = "/vla/action_chunk"  # trajectory_msgs/JointTrajectory, header.stamp = observation time
TOPIC_ACTION_CHUNK_DEBUG = "/vla/action_chunk_debug"  # chunks the bridge must never execute (dimension mismatch)
TOPIC_METRICS = "/vla/metrics"
TOPIC_INSTRUCTION = "/vla/instruction"  # std_msgs/String, transient local
TOPIC_SUPERVISOR = "/supervisor/mode"  # std_msgs/String, transient local
TOPIC_TARGET_PREVIEW = "/vla/target_preview"  # JointState for RViz only (never a controller input)
TOPIC_BRIDGE_STATUS = "/vla/bridge_status"
TOPIC_JOINT_STATES = ["/joint_states", "/isaac_joint_states"]
TOPIC_GATE_TRAJ_ACTION = "/safety_gate/follow_joint_trajectory"
TOPIC_TARGET_JOINT = "/target_joint"
TOPIC_CRISP_GRIPPER = "/gripper/gripper_position_controller/commands"  # Float64MultiArray, > 0.5 opens
TOPIC_RECORDER_CONTROL = "/recorder/control"
TOPIC_RECORDER_STATUS = "/recorder/status"
TOPIC_TARGET_POSE_SAFE = "/target_pose_safe"

ACTIVE_MODES = ("VLA_ACTIVE",)  # the only supervisor value that lets the policy command the arm
RAW_FORMAT_VERSION = "fr3_vla_raw_v2"
