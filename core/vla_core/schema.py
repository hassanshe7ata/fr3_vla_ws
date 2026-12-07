"""Single source of truth for everything a policy trained in sim and run in the lab must agree on.

Used by the live nodes, both recorders (sim two-stage, reality live), the dataset writer/converter and the tests.
Change a value here and every consumer changes with it; never copy these into another file.
"""

# Robot state / action vector: 7 arm joints + ONE finger joint (the two fingers are always equal), in this order.
JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)] + ["fr3_finger_joint1"]
ARM_JOINT_NAMES = JOINT_NAMES[:7]
STATE_DIM = len(JOINT_NAMES)               # 8
ACTION_DIM = STATE_DIM                      # action[t] = state[t+1] (the last row repeats itself)

# Cameras: topics every stack (sim replay, live renderer, RealSense) must publish, rgb8
TOPIC_WRIST = "/camera/d405/color/image_raw"        # real D405 may publish .../image_rect_raw: the observation latch accepts both
TOPIC_OVERHEAD = "/camera/d435/color/image_raw"
IMAGE_SIZE = (256, 256)                     # (height, width) every camera image is stretched to (bilinear, no aspect keep)

# LeRobot dataset
FPS = 30
VIDEO_KEYS = {"overhead": "observation.images.overhead",   # D435
              "wrist": "observation.images.wrist"}         # D405
DEFAULT_TASK = "pick up the red peg and insert it into the blue hole"
REPO_ID = "hassan/fr3_peg_in_hole"

# SmolVLA fine-tuning: our two cameras go into the base model's first two camera slots, the third slot is an empty camera
SMOLVLA_BASE = "lerobot/smolvla_base"
SMOLVLA_CAMERA_MAP = {VIDEO_KEYS["overhead"]: "observation.images.camera1", VIDEO_KEYS["wrist"]: "observation.images.camera2"}

# Starting checkpoints for fine-tuning (only these; the owner chose Arangol18 as the default, never full fine-tuning, VLM always frozen)
FRANKA_BASE = "Arangol18/franka-lift-bottle-smolvla-base-60k"      # Franka, state 8, action 8 (absolute joint angles + gripper), cams frontview/wrist_camera
BASES = {
    FRANKA_BASE: {"camera_map": {VIDEO_KEYS["overhead"]: "observation.images.frontview", VIDEO_KEYS["wrist"]: "observation.images.wrist_camera"}, "empty_cameras": 0},
    SMOLVLA_BASE: {"camera_map": SMOLVLA_CAMERA_MAP, "empty_cameras": 1},
    "lerobot/smolvla_libero": {"camera_map": SMOLVLA_CAMERA_MAP, "empty_cameras": 0},
}
