#!/usr/bin/env python3
"""Find the best FIXED camera settings under the current lab light and lock them into config/realsense/*.yaml.

  vla cam-tune d435 [--roi X,Y,W,H] [--write]      # environment camera
  vla cam-tune d405 [--roi X,Y,W,H] [--write]      # wrist camera
Run with the camera driver up (scripts/launch/start_realsense.sh d435), the final lab lighting on, the robot in its
home pose, and a grey card (or a plain white/grey sheet) inside --roi for white balance (default: the image centre).

Steps (selection rules in fr3_vla_core/camera_tuning.py):
  1. auto exposure / auto white balance OFF
  2. white balance sweep -> the value that makes the grey ROI neutral (skipped if the camera has no such option);
     done first, because it changes the per-channel gains and therefore which settings clip
  3. exposure: 10 ms then 20 ms (flicker-safe on 50 Hz mains); gain ascending -> the shortest exposure and LOWEST gain
     that reach the target brightness without clipping
  4. report (JSON + PNG snapshot in data/camera_tuning/), and with --write the values go into the camera's YAML file
Everything is set through the driver's own ROS parameters, live; nothing is flashed to the camera.
"""

import argparse
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue  # noqa: E402
from rcl_interfaces.srv import GetParameters, SetParameters  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

from fr3_vla_core.camera_tuning import choose_exposure_gain, grey_error, image_metrics, write_yaml_values  # noqa: E402
from fr3_vla_core.imaging import imgmsg_to_rgb  # noqa: E402

PROFILES = {
    # exposures: flicker-safe values in the driver's units; gains: the sweep (ascending)
    "d435": dict(node="/camera/d435", topics=["/camera/d435/color/image_raw"], prefix="rgb_camera",
                 exposures=[100, 200], exposure_unit_ms=0.1, gains=list(range(0, 129, 8)),
                 wb=list(range(2800, 6501, 100)), yaml="config/realsense/d435_overhead.yaml"),
    "d405": dict(node="/camera/d405", topics=["/camera/d405/color/image_rect_raw", "/camera/d405/color/image_raw"],
                 prefix="depth_module", exposures=[10000, 20000], exposure_unit_ms=0.001, gains=list(range(16, 249, 16)),
                 wb=list(range(2800, 6501, 100)), yaml="config/realsense/d405_wrist.yaml"),
}


def crop(frames, roi):
    if roi is None:
        return frames
    x, y, w, h = roi
    return [f[y : y + h, x : x + w] for f in frames]


class Tuner(Node):
    def __init__(self, node_name, topics):
        super().__init__("camera_tuner")
        self.target = node_name.rstrip("/")
        self.frames = []
        self.t_last = 0.0
        for t in topics:
            self.create_subscription(Image, t, self.on_image, qos_profile_sensor_data)
        self.get_cli = self.create_client(GetParameters, f"{self.target}/get_parameters")
        self.set_cli = self.create_client(SetParameters, f"{self.target}/set_parameters")

    def on_image(self, m):
        try:
            self.frames.append(imgmsg_to_rgb(m.height, m.width, m.encoding, m.data, m.step))
            self.t_last = time.monotonic()
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=2.0)

    def call(self, cli, req, timeout=5.0):
        if not cli.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"{cli.srv_name} not available: is the camera driver running?")
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        if fut.result() is None:
            raise RuntimeError(f"{cli.srv_name} timed out")
        return fut.result()

    def get_types(self, names):
        res = self.call(self.get_cli, GetParameters.Request(names=list(names)))
        return {n: v.type for n, v in zip(names, res.values)}

    def set(self, name, value, ptype):
        pv = ParameterValue(type=ptype)
        if ptype == ParameterType.PARAMETER_BOOL:
            pv.bool_value = bool(value)
        elif ptype == ParameterType.PARAMETER_INTEGER:
            pv.integer_value = int(value)
        elif ptype == ParameterType.PARAMETER_DOUBLE:
            pv.double_value = float(value)
        else:
            raise RuntimeError(f"parameter {name} has unsupported type {ptype}")
        res = self.call(self.set_cli, SetParameters.Request(parameters=[Parameter(name=name, value=pv)]))
        r = res.results[0]
        if not r.successful:
            raise RuntimeError(f"setting {name}={value} refused: {r.reason}")

    def grab(self, n, settle):
        """Discard frames for `settle` s (the sensor applies new settings with a delay), then collect n frames."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < settle:
            rclpy.spin_once(self, timeout_sec=0.02)
        self.frames = []
        t0 = time.monotonic()
        while len(self.frames) < n:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.monotonic() - t0 > 5.0:
                raise RuntimeError("no images arriving: check the camera topic")
        return list(self.frames[:n])


def main():
    p = argparse.ArgumentParser(description="Tune and lock RealSense exposure / gain / white balance")
    p.add_argument("camera", choices=list(PROFILES))
    p.add_argument("--node", default=None, help="driver node (default /camera/<camera>)")
    p.add_argument("--topic", default=None)
    p.add_argument("--roi", default=None, help="grey card region x,y,w,h in pixels (default: central 20%%)")
    p.add_argument("--exposure-roi", default=None, help="x,y,w,h judged for brightness/clipping (default: whole image); use the task area")
    p.add_argument("--target-mean", type=float, default=110.0, help="target mean brightness 0..255")
    p.add_argument("--max-clipped", type=float, default=0.002, help="allowed fraction of clipped pixels")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--settle", type=float, default=0.5)
    p.add_argument("--gain-step", type=int, default=1, help="use every n-th gain of the sweep (faster)")
    p.add_argument("--wb-step", type=int, default=1, help="use every n-th white balance of the sweep")
    p.add_argument("--no-wb", action="store_true")
    p.add_argument("--write", action="store_true", help="write the result into the camera's YAML file")
    p.add_argument("--yaml", default=None, help="YAML file to write (default: the camera's file in config/realsense)")
    p.add_argument("--out-dir", default=os.path.join(REPO, "data", "camera_tuning"))
    args, ros_args = p.parse_known_args()
    prof = PROFILES[args.camera]
    pre = prof["prefix"]
    k_ae, k_exp, k_gain = f"{pre}.enable_auto_exposure", f"{pre}.exposure", f"{pre}.gain"
    k_awb, k_wb = f"{pre}.enable_auto_white_balance", f"{pre}.white_balance"

    rclpy.init(args=ros_args)
    t = Tuner(args.node or prof["node"], [args.topic] if args.topic else prof["topics"])
    try:
        types = t.get_types([k_ae, k_exp, k_gain, k_awb, k_wb])
        missing = [k for k in (k_ae, k_exp, k_gain) if types[k] == ParameterType.PARAMETER_NOT_SET]
        if missing:
            sys.exit(f"the driver has no {missing}: wrong --node or camera type?")
        has_wb = types[k_wb] != ParameterType.PARAMETER_NOT_SET and not args.no_wb
        t.set(k_ae, False, types[k_ae])
        if types[k_awb] != ParameterType.PARAMETER_NOT_SET:
            t.set(k_awb, False, types[k_awb])

        # ---- 1. white balance FIRST: it changes the per-channel gains, so it must be in place before clipping is judged
        #         (found by tests/test_camera_tuning.py: tuned in the other order, a warm scene clipped the red channel)
        t.set(k_exp, prof["exposures"][0], types[k_exp])
        frame = t.grab(1, args.settle)[0]
        h, w = frame.shape[:2]
        roi = tuple(int(x) for x in args.roi.split(",")) if args.roi else (int(w * 0.4), int(h * 0.4), int(w * 0.2), int(h * 0.2))
        wb_choice, wb_table = None, []
        if has_wb:
            for v in prof["wb"][:: args.wb_step]:
                t.set(k_wb, float(v), types[k_wb])
                err, rgb = grey_error(t.grab(args.frames, args.settle), roi)
                wb_table.append((v, err, rgb))
            wb_choice, err, rgb = min(wb_table, key=lambda r: r[1])
            t.set(k_wb, float(wb_choice), types[k_wb])
            print(f"-> white balance {wb_choice} K (grey ROI R/G/B = {rgb[0]:.0f}/{rgb[1]:.0f}/{rgb[2]:.0f}, error {err:.3f})")
            if err > 0.1:
                print("   WARNING: the ROI is not neutral at any setting: is a grey card inside --roi?")
        else:
            print("-> white balance: not available on this camera/driver (or --no-wb); left unchanged")

        # ---- 2. exposure + gain, with the final white balance
        exp_roi = tuple(int(x) for x in args.exposure_roi.split(",")) if args.exposure_roi else None
        trials = []
        gains = prof["gains"][:: args.gain_step]
        print(f"{'exposure':>9} {'gain':>5} {'mean':>6} {'p99.5':>6} {'clipped%':>9} {'sharp':>7}")
        for e in prof["exposures"]:
            t.set(k_exp, e, types[k_exp])
            for g in gains:
                t.set(k_gain, g, types[k_gain])
                m = image_metrics(crop(t.grab(args.frames, args.settle), exp_roi))
                trials.append((e, g, m))
                print(f"{e * prof['exposure_unit_ms']:7.1f}ms {g:5d} {m.mean:6.1f} {m.p995:6.1f} {100 * m.clipped:8.2f}% {m.sharpness:7.1f}")
                if m.clipped > args.max_clipped:
                    break  # more gain only clips more
            if any(m.mean >= args.target_mean and m.clipped <= args.max_clipped for ee, _, m in trials if ee == e):
                break  # the shortest exposure reached the target: longer exposures only add blur
        choice = choose_exposure_gain(trials, args.target_mean, args.max_clipped)
        t.set(k_exp, choice.exposure, types[k_exp])
        t.set(k_gain, choice.gain, types[k_gain])
        print(f"-> exposure {choice.exposure * prof['exposure_unit_ms']:.1f} ms ({k_exp}={choice.exposure}), gain {choice.gain}"
              + (f"   WARNING: {choice.note}" if choice.note else ""))

        # ---- 3. report + lock
        final = t.grab(args.frames, args.settle)
        fm = image_metrics(crop(final, exp_roi))
        os.makedirs(args.out_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(args.out_dir, f"{args.camera}_{stamp}")
        import cv2

        snap = final[-1].copy()
        x, y, rw, rh = roi
        cv2.rectangle(snap, (x, y), (x + rw, y + rh), (255, 0, 255), 2)
        if exp_roi:
            ex, ey, ew, eh = exp_roi
            cv2.rectangle(snap, (ex, ey), (ex + ew, ey + eh), (0, 255, 255), 2)
        cv2.imwrite(base + ".png", cv2.cvtColor(snap, cv2.COLOR_RGB2BGR))
        values = {k_ae: False, k_exp: int(choice.exposure), k_gain: int(choice.gain)}
        if wb_choice is not None:
            values.update({k_awb: False, k_wb: float(wb_choice)})
        report = dict(camera=args.camera, node=t.target, time=stamp, values=values, final_metrics=fm.as_dict(), exposure_roi=exp_roi,
                      reached_target=choice.reached_target, note=choice.note, roi=roi, target_mean=args.target_mean,
                      trials=[dict(exposure=e, gain=g, **m.as_dict()) for e, g, m in trials],
                      white_balance=[dict(value=v, error=round(er, 4), rgb=[round(c, 1) for c in c3]) for v, er, c3 in wb_table])
        json.dump(report, open(base + ".json", "w"), indent=2)
        print(f"report: {base}.json   snapshot (grey ROI magenta, exposure ROI cyan): {base}.png")
        if args.write:
            path = args.yaml or os.path.join(REPO, prof["yaml"])
            changed = write_yaml_values(path, values)
            print(f"locked in {os.path.relpath(path, REPO)}: {', '.join(changed)}  (commit this file)")
        else:
            print("dry run: pass --write to lock these values into the YAML file")
    except RuntimeError as e:
        sys.exit(f"cam-tune: {e}")
    finally:
        t.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
