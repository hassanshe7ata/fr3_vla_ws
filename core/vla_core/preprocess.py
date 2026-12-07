"""Image preprocessing shared by sim and reality (one function, so a policy sees identical inputs in both)."""
import numpy as np

from .schema import IMAGE_SIZE


def imgmsg_to_rgb_numpy(msg) -> np.ndarray:
    """sensor_msgs/Image -> (H, W, 3) uint8 RGB, via NumPy only (NumPy 2.x safe)."""
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    if msg.encoding in ("bgr8", "8UC3"):
        arr = arr[:, :, ::-1]
    elif msg.encoding == "rgba8":
        arr = arr[:, :, :3]
    elif msg.encoding == "bgra8":
        arr = arr[:, :, :3][:, :, ::-1]
    return arr.copy()


def resize_rgb(rgb: np.ndarray, size=IMAGE_SIZE) -> np.ndarray:
    """(H, W, 3) uint8 -> (size[0], size[1], 3) uint8 LETTERBOXED: aspect kept, torch bilinear (align_corners=False) to fit,
    black padding on the TOP and LEFT. That is exactly SmolVLA's own resize_with_pad (lerobot policies/common/vla_utils.py), so a
    512x512 image passes the model's resize unchanged and a native camera image would look the same to the model.
    Recorders AND live nodes must call this (never their own resize), or training and inference see different pictures."""
    h, w = rgb.shape[:2]
    if (h, w) == tuple(size):
        return rgb
    import torch
    import torch.nn.functional as F

    ratio = max(w / size[1], h / size[0])
    nh, nw = int(h / ratio), int(w / ratio)
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
    t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)
    t = F.pad(t, (size[1] - nw, 0, size[0] - nh, 0), value=0.0)
    return t.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
