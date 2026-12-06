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
    """(H, W, 3) uint8 -> (size[0], size[1], 3) uint8, torch bilinear (align_corners=False), as the recorder always did."""
    if rgb.shape[0] == size[0] and rgb.shape[1] == size[1]:
        return rgb
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
    t = F.interpolate(t, size=tuple(size), mode="bilinear", align_corners=False)
    return t.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()
