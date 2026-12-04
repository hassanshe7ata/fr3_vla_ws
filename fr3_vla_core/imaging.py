"""Image conversion shared by the recorder and the policy node.

Training images and inference images MUST go through the same function, otherwise the policy sees
a different distribution at run time (aspect ratio, interpolation, colour order).
"""

import cv2
import numpy as np


def imgmsg_to_rgb(height: int, width: int, encoding: str, data: bytes | memoryview, step: int = 0) -> np.ndarray:
    """sensor_msgs/Image fields -> (H, W, 3) uint8 RGB. Raises ValueError on unsupported encodings."""
    buf = np.frombuffer(data, dtype=np.uint8)
    if encoding in ("rgb8", "bgr8", "8UC3"):
        ch = 3
    elif encoding in ("rgba8", "bgra8", "8UC4"):
        ch = 4
    else:
        raise ValueError(f"unsupported image encoding '{encoding}'")
    row = step if step else width * ch
    arr = buf[: height * row].reshape(height, row)[:, : width * ch].reshape(height, width, ch)
    if encoding in ("bgr8", "8UC3"):
        arr = arr[:, :, ::-1]
    elif encoding in ("bgra8", "8UC4"):
        arr = arr[:, :, 2::-1]
    else:
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr)


def letterbox(rgb: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Aspect-preserving resize into (H, W) with black padding (no stretching).

    INTER_AREA is used for downscaling (anti-aliased), INTER_LINEAR for upscaling.
    """
    h, w = rgb.shape[:2]
    oh, ow = int(out_hw[0]), int(out_hw[1])
    if (h, w) == (oh, ow):
        return rgb
    s = min(oh / h, ow / w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    if (nh, nw) == (oh, ow):
        return resized
    out = np.zeros((oh, ow, 3), dtype=np.uint8)
    y0, x0 = (oh - nh) // 2, (ow - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out
