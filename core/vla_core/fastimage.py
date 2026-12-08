"""Fast sensor_msgs/Image reception for Python nodes: subscribe with raw=True and parse the CDR bytes with NumPy.

rclpy turns the `data` field of every Image into a Python sequence; at two 1 MB cameras x 30 Hz that alone limits a Python subscriber to
~24 Hz and a node doing real work per frame to ~9 Hz (measured 8 Dec 2026). Parsing the serialized message directly costs one memcpy.

    sub = node.create_subscription(Image, topic, lambda raw: cb(parse_image(raw)), qos, raw=True)
    img = parse_image(raw)   # FastImage(stamp=(sec, nanosec), height, width, encoding, rgb (H, W, 3) uint8 RGB)
Only rgb8 / bgr8 / rgba8 / bgra8 / mono8 (what our cameras publish) are supported; anything else raises ValueError.
Checked against rclpy's own deserializer: core/tools/test_fastimage.py.
"""
from collections import namedtuple

import numpy as np

FastImage = namedtuple("FastImage", "stamp height width encoding rgb")


def _align(off, n, base=4):
    """CDR alignment is relative to the start of the payload (after the 4-byte encapsulation header)."""
    rel = off - base
    return off + ((-rel) % n)


def parse_image(raw: bytes) -> FastImage:
    b = memoryview(raw)
    little = b[1] == 1                                    # encapsulation: 0x0001 = CDR little endian
    if not little:
        raise ValueError("big-endian CDR not supported")
    u32 = lambda o: int.from_bytes(b[o:o + 4], "little")  # noqa: E731
    off = 4
    sec = int.from_bytes(b[off:off + 4], "little", signed=True)
    nanosec = u32(off + 4)
    off += 8
    n = u32(off)                                          # frame_id (length includes the trailing NUL)
    off += 4 + n
    off = _align(off, 4)
    height, width = u32(off), u32(off + 4)
    off += 8
    n = u32(off)
    encoding = bytes(b[off + 4:off + 4 + n - 1]).decode()
    off += 4 + n
    off += 1                                              # is_bigendian (uint8)
    off = _align(off, 4)
    step = u32(off)
    off += 4
    n = u32(off)                                          # data length
    off += 4
    data = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off)
    ch = {"rgb8": 3, "bgr8": 3, "8UC3": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if ch is None:
        raise ValueError(f"encoding {encoding} not supported")
    arr = data.reshape(height, step)[:, : width * ch].reshape(height, width, ch)
    if encoding in ("bgr8", "8UC3"):
        arr = arr[:, :, ::-1]
    elif encoding == "rgba8":
        arr = arr[:, :, :3]
    elif encoding == "bgra8":
        arr = arr[:, :, 2::-1]
    elif encoding == "mono8":
        arr = np.repeat(arr, 3, axis=2)
    return FastImage((sec, nanosec), height, width, encoding, np.ascontiguousarray(arr))
