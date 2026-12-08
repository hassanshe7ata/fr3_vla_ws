#!/usr/bin/env python3
"""vla_core.fastimage.parse_image must equal rclpy's deserializer + imgmsg_to_rgb_numpy for every encoding, frame_id length and padding."""
import sys, time
from pathlib import Path
import numpy as np
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_core.fastimage import parse_image              # noqa: E402
from vla_core.preprocess import imgmsg_to_rgb_numpy     # noqa: E402

rng, ok = np.random.default_rng(0), True
for enc, ch in (("rgb8", 3), ("bgr8", 3), ("rgba8", 4), ("bgra8", 4)):
    for frame_id in ("", "a", "d405_optical_frame", "abc"):
        for h, w, pad in ((480, 848, 0), (480, 640, 0), (7, 5, 3)):
            px = rng.integers(0, 255, (h, w * ch + pad), dtype=np.uint8)
            m = Image(); m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id = 1796690000, 123456789, frame_id
            m.height, m.width, m.encoding, m.step, m.data = h, w, enc, w * ch + pad, px.tobytes()
            f = parse_image(serialize_message(m))
            ref = imgmsg_to_rgb_numpy(m) if pad == 0 else None
            good = f.stamp == (1796690000, 123456789) and (f.height, f.width, f.encoding) == (h, w, enc) and f.rgb.shape == (h, w, 3)
            if ref is not None:
                good &= np.array_equal(f.rgb, ref)
            else:
                exp = px[:, : w * ch].reshape(h, w, ch)
                exp = {"rgb8": exp, "bgr8": exp[:, :, ::-1], "rgba8": exp[:, :, :3], "bgra8": exp[:, :, 2::-1]}[enc]
                good &= np.array_equal(f.rgb, exp)
            ok &= bool(good)
            if not good:
                print("MISMATCH", enc, repr(frame_id), h, w, pad)
raw = serialize_message(m)
m.height, m.width, m.encoding, m.step = 480, 848, "rgb8", 848 * 3; m.data = rng.integers(0, 255, 480 * 848 * 3, dtype=np.uint8).tobytes()
raw = serialize_message(m); t = time.perf_counter()
for _ in range(100): parse_image(raw)
print(f"parse 848x480: {(time.perf_counter() - t) * 10:.2f} ms per image")
print("FASTIMAGE_TEST", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
