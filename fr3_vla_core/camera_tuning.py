"""ROS-free logic of the camera tuner: image metrics, the selection rules, and the YAML writer.

Selection rules (what "best" means for training data):
  exposure  the shortest flicker-safe value (multiple of 10 ms on 50 Hz mains) that can reach the target brightness:
            shorter = less motion blur (and less rolling-shutter skew on the D435)
  gain      the LOWEST gain that reaches the target mean brightness with (almost) no clipped pixels: gain scales signal
            and noise alike, so extra gain only adds noise
  white     the value that makes a grey reference neutral (R = G = B)
"""

from dataclasses import dataclass
import re

import numpy as np


@dataclass
class Metrics:
    mean: float  # mean luma 0..255
    p995: float  # 99.5th percentile luma
    clipped: float  # fraction of pixels with any channel >= 250
    dark: float  # fraction of pixels with luma <= 5
    sharpness: float  # variance of the Laplacian (focus / blur indicator)

    def as_dict(self):
        return {k: round(float(v), 4) for k, v in self.__dict__.items()}


def luma(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def image_metrics(frames: list[np.ndarray]) -> Metrics:
    imgs = np.stack(frames)
    y = luma(imgs)
    lap = y[:, 1:-1, 1:-1] * 4 - y[:, :-2, 1:-1] - y[:, 2:, 1:-1] - y[:, 1:-1, :-2] - y[:, 1:-1, 2:]
    return Metrics(mean=float(y.mean()), p995=float(np.percentile(y, 99.5)),
                   clipped=float(np.mean(np.any(imgs >= 250, axis=-1))), dark=float(np.mean(y <= 5)),
                   sharpness=float(lap.var()))


def grey_error(frames: list[np.ndarray], roi: tuple[int, int, int, int]) -> tuple[float, list[float]]:
    """|R/G - 1| + |B/G - 1| inside the grey-card ROI (x, y, w, h). 0 = neutral."""
    x, y, w, h = roi
    patch = np.stack(frames)[:, y : y + h, x : x + w, :].astype(np.float64)
    r, g, b = (float(patch[..., c].mean()) for c in range(3))
    g = max(g, 1e-6)
    return abs(r / g - 1.0) + abs(b / g - 1.0), [r, g, b]


@dataclass
class ExposureChoice:
    exposure: int
    gain: int
    metrics: Metrics
    reached_target: bool
    note: str = ""


def choose_exposure_gain(trials: list[tuple[int, int, Metrics]], target_mean: float = 110.0, max_clipped: float = 0.002) -> ExposureChoice:
    """trials: (exposure, gain, metrics), in the order measured (exposures ascending, gains ascending within each).

    First trial (shortest exposure, lowest gain) that reaches target_mean without clipping wins. If none does,
    the brightest non-clipping trial is returned with a warning (add light). If everything clips, the darkest trial.
    """
    for e, g, m in trials:
        if m.mean >= target_mean and m.clipped <= max_clipped:
            return ExposureChoice(e, g, m, True)
    ok = [(e, g, m) for e, g, m in trials if m.clipped <= max_clipped]
    if ok:
        e, g, m = max(ok, key=lambda t: t[2].mean)
        return ExposureChoice(e, g, m, False, f"target mean {target_mean:.0f} not reached (best {m.mean:.0f}): add light")
    e, g, m = min(trials, key=lambda t: t[2].mean)
    return ExposureChoice(e, g, m, False, "clipping at every setting: reduce light or exposure")


def write_yaml_values(path: str, values: dict) -> list[str]:
    """Set `key: value` lines in a YAML file IN PLACE, keeping comments and layout.
    A commented-out key (`# key: ...`) is uncommented; a missing key is appended. Returns the changed keys."""
    text = open(path).read()
    changed = []
    for key, val in values.items():
        v = f"{val:.1f}" if isinstance(val, float) else str(val).lower() if isinstance(val, bool) else str(val)
        pat = re.compile(rf"^(#\s*)?({re.escape(key)}:\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
        m = pat.search(text)
        if m:
            text = text[: m.start()] + f"{m.group(2)}{v}{m.group(4) or ''}" + text[m.end():]
        else:
            text = text.rstrip("\n") + f"\n{key}: {v}  # set by tune_cameras.py\n"
        changed.append(key)
    open(path, "w").write(text)
    return changed
