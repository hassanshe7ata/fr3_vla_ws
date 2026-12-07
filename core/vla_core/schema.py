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
IMAGE_SIZE = (512, 512)                     # (height, width) every camera image is letterboxed to (aspect kept, pad top/left = SmolVLA's
                                            # resize_imgs_with_padding). Was (256, 256) stretched until 2026-12-07 (datasets *_256).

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

# Gripper decision for the bridge (per-finger position in metres: 0 closed, 0.04 = 80 mm gap, fully open).
# The scripted demonstrator opens to 60 mm (0.030 per finger); parts up to 40 mm wide stop the fingers at 0.020. The switch point must
# sit between those two, with a dead zone so a noisy policy output cannot make the hand open and close repeatedly.
GRIP_OPEN_DEMO_M = 0.030          # 60 mm gap: the demonstrator's open width and the initial pose of every episode
GRIP_MAX_PART_HOLD_M = 0.020      # a 40 mm part held between the fingers
GRIP_CLOSE_BELOW_M = 0.023        # below this: close (20 N, stops on the part)
GRIP_OPEN_ABOVE_M = 0.027         # above this: open; in between: keep the previous command
# Note (not fixed on purpose): the bridge's open command goes to the full 80 mm; openings between 60 and 80 mm are not required.
