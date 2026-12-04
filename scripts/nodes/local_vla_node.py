#!/usr/bin/env python3
"""Local VLA policy node.

  ObservationLatch (background executor threads) -> snapshot -> policy backend -> /vla/action_chunk

* The latch is spun by a MultiThreadedExecutor in the background, so image / joint ages are real
  ages, not "time since the main loop last drained the queue".
* The policy commands nothing unless /supervisor/mode is VLA_ACTIVE (latched topic, default IDLE).
* Chunks are trajectory_msgs/JointTrajectory stamped with the observation time (see fr3_vla_core/ros_io.py).
* --policy mock runs the whole pipeline on a CPU (emulated latency, optional fault injection).
* A checkpoint whose state/action is not the FR3 8-D layout is refused, or with --allow-dim-mismatch
  published to /vla/action_chunk_debug only (the bridge never executes it).
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import Float32MultiArray  # noqa: E402
from trajectory_msgs.msg import JointTrajectory  # noqa: E402

from fr3_vla_core.config import F_EXEC_HZ, TOPIC_ACTION_CHUNK, TOPIC_ACTION_CHUNK_DEBUG, TOPIC_METRICS  # noqa: E402
from fr3_vla_core.policy import MockPolicy, SmolVLABackend, parse_camera_map  # noqa: E402
from fr3_vla_core.ros_io import ObservationLatch, chunk_to_msg, spin_in_background, wall_now  # noqa: E402


def build_policy(args, log):
    if args.policy == "mock":
        return MockPolicy(f_exec_hz=args.f_exec_hz, latency_s=args.mock_latency, fault=args.mock_fault)
    return SmolVLABackend(
        model_id=args.model_id, device=args.device, dtype=args.dtype, num_steps=args.num_steps,
        camera_map=parse_camera_map(args.camera_map), fill_missing_cameras=args.fill_missing_cameras,
        allow_dim_mismatch=args.allow_dim_mismatch, rtc=args.rtc, rtc_guidance_weight=args.rtc_guidance_weight,
        rtc_exec_horizon=args.rtc_exec_horizon, f_exec_hz=args.f_exec_hz, log=log,
    )


def main():
    p = argparse.ArgumentParser(description="FR3 local VLA policy node")
    p.add_argument("--policy", choices=["smolvla", "mock"], default="smolvla")
    p.add_argument("--model-id", default=os.environ.get("VLA_MODEL_ID", ""), help="FR3 fine-tuned checkpoint (HF id or local path)")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto", help="auto: bf16 on Ampere and newer (RTX 4070, A10G, L4), fp32 otherwise")
    p.add_argument("--num-steps", type=int, default=None, help="flow-matching steps (default: checkpoint's, usually 10)")
    p.add_argument("--camera-map", default=None, help="e.g. overhead=observation.images.camera1,wrist=observation.images.camera2")
    p.add_argument("--fill-missing-cameras", action="store_true")
    p.add_argument("--allow-dim-mismatch", action="store_true")
    p.add_argument("--rate-hz", type=float, default=5.0, help="max inference rate")
    p.add_argument("--max-image-age", type=float, default=0.2)
    p.add_argument("--max-state-age", type=float, default=0.1)
    p.add_argument("--gripper-calibration", default=None, help="force a calibration (isaac_finray|franka_hand)")
    p.add_argument("--f-exec-hz", type=float, default=F_EXEC_HZ)
    p.add_argument("--rtc", action="store_true")
    p.add_argument("--rtc-guidance-weight", type=float, default=10.0)
    p.add_argument("--rtc-exec-horizon", type=int, default=10)
    p.add_argument("--mock-latency", type=float, default=0.15)
    p.add_argument("--mock-fault", choices=["none", "jump", "nan", "limits"], default="none")
    args, ros_args = p.parse_known_args()
    if args.policy == "smolvla" and not args.model_id:
        p.error("--model-id (or VLA_MODEL_ID) is required: pass an FR3 fine-tuned checkpoint, or use --policy mock")

    rclpy.init(args=ros_args)
    latch = ObservationLatch(max_image_age=args.max_image_age, max_state_age=args.max_state_age,
                             gripper_calibration=args.gripper_calibration)
    pub_node = Node("vla_policy")
    log = pub_node.get_logger()
    policy = build_policy(args, log.info)
    topic = TOPIC_ACTION_CHUNK if policy.safe_to_execute else TOPIC_ACTION_CHUNK_DEBUG
    chunk_pub = pub_node.create_publisher(JointTrajectory, topic, 10)
    metrics_pub = pub_node.create_publisher(Float32MultiArray, TOPIC_METRICS, 10)
    executor = spin_in_background(latch, pub_node)
    log.info(f"Policy {policy.description} -> {topic} at <= {args.rate_hz:.1f} Hz")
    if not policy.safe_to_execute:
        log.warn("Dimension mismatch: publishing to the DEBUG topic only. The arm will not move.")

    period = 1.0 / args.rate_hz
    chunk_id = 0
    last_warn = 0.0
    try:
        while rclpy.ok():
            t_loop = time.monotonic()
            ok, reason, obs, info = latch.snapshot()
            if not ok:
                if t_loop - last_warn > 2.0:
                    log.warn(f"waiting: {reason}")
                    last_warn = t_loop
                time.sleep(0.02)
                continue
            t0 = wall_now()
            chunk = policy.infer(obs)
            t_inf = wall_now() - t0
            if not latch.is_active():  # supervisor switched off during inference: drop the result
                continue
            chunk_id += 1
            chunk_pub.publish(chunk_to_msg(chunk, obs.t_obs, args.f_exec_hz, chunk_id))
            t_total = wall_now() - obs.t_obs
            m = Float32MultiArray()
            # [chunk_id, image_age_at_snapshot_ms, t_inference_ms, obs_to_publish_ms, chunk_len]
            m.data = [float(chunk_id), float(info["obs_age"] * 1e3), float(t_inf * 1e3), float(t_total * 1e3), float(len(chunk))]
            metrics_pub.publish(m)
            log.info(f"chunk #{chunk_id} {chunk.shape} | obs age {info['obs_age'] * 1e3:.0f} ms | "
                     f"inference {t_inf * 1e3:.0f} ms | obs->publish {t_total * 1e3:.0f} ms")
            rest = period - (time.monotonic() - t_loop)
            if rest > 0:
                time.sleep(rest)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        latch.destroy_node()
        pub_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
