"""Policy backends behind one interface, so the whole pipeline runs without a GPU.

  MockPolicy     numpy only: smooth, state-consistent joint trajectories + gripper toggles, configurable
                 latency (e.g. 0.9 s for an overloaded GPU) and fault injection to test the bridge.
  SmolVLABackend LeRobot SmolVLA (torch imported lazily). Cameras are mapped to policy features BY NAME,
                 state/action dimensions are checked, dtype is chosen per GPU (bf16 on Ampere and newer).
"""

from dataclasses import dataclass
import time
import zlib

import numpy as np

from .config import ACTION_DIM, CAMERA_ROLES, IMAGE_FEATURE_PREFIX, READY_Q, STATE_DIM
from .imaging import letterbox


@dataclass
class Observation:
    images: dict  # role -> (H, W, 3) uint8 RGB
    state: np.ndarray  # (8,) q_arm[7] + normalized gripper opening
    task: str
    t_obs: float  # wall-clock observation time [s]


class PolicyBackend:
    chunk_size: int = 50
    safe_to_execute: bool = True  # False -> the node publishes to the debug topic only
    description: str = ""

    def infer(self, obs: Observation) -> np.ndarray:  # (chunk_size, 8)
        raise NotImplementedError


class MockPolicy(PolicyBackend):
    """Joint trajectory  q(t) = center + A * sin(w t + phase(task))  sampled at the chunk times.

    The chunk starts at the CURRENT state and converges onto the reference within ~10 steps, like a
    learned policy would; consecutive chunks agree, so seams are smooth unless faults are injected.
    """

    def __init__(self, chunk_size=50, f_exec_hz=30.0, latency_s=0.15, amplitude=0.25, period_s=8.0,
                 fault: str = "none", fault_every: int = 7, seed: int = 0):
        self.chunk_size = chunk_size
        self.f = f_exec_hz
        self.latency_s = latency_s
        self.amp = np.array([1.0, 0.6, 0.4, 0.8, 0.4, 0.6, 0.8]) * amplitude
        self.w = 2 * np.pi / period_s
        self.fault = fault
        self.fault_every = fault_every
        self.n = 0
        self.rng = np.random.default_rng(seed)
        self.description = f"mock(latency={latency_s}s, fault={fault})"

    def infer(self, obs: Observation) -> np.ndarray:
        time.sleep(self.latency_s)
        self.n += 1
        phase = (zlib.crc32(obs.task.encode()) % 628) / 100.0
        t = obs.t_obs + np.arange(self.chunk_size) / self.f
        ref = READY_Q[None, :] + self.amp[None, :] * np.sin(self.w * t[:, None] + phase)
        conv = 1.0 - np.exp(-np.arange(self.chunk_size) / 4.0)[:, None]  # converge from the measured state
        arm = obs.state[None, :7] * (1.0 - conv) + ref * conv
        grip = (np.sin(self.w * 0.5 * t + phase) > 0).astype(np.float64)
        chunk = np.concatenate([arm, grip[:, None]], axis=1)
        chunk[:, :7] += self.rng.normal(0.0, 0.002, size=(self.chunk_size, 7))  # chunk-to-chunk disagreement
        if self.fault != "none" and self.n % self.fault_every == 0:
            if self.fault == "jump":
                chunk[:, :7] += 0.6
            elif self.fault == "nan":
                chunk[5, 2] = np.nan
            elif self.fault == "limits":
                # drifts from the current state past joint 4's upper limit (-0.1518): plausible, not a lunge
                chunk[:, 3] = np.linspace(obs.state[3], 0.3, self.chunk_size)
        return chunk.astype(np.float32)


def parse_camera_map(spec: str | None) -> dict:
    """'overhead=observation.images.camera1,wrist=observation.images.camera2' -> {role: feature_key}."""
    out = {}
    if spec:
        for item in spec.split(","):
            role, key = item.split("=")
            out[role.strip()] = key.strip()
    return out


def resolve_camera_map(feature_keys: list[str], explicit: dict) -> tuple[dict, list[str]]:
    """Map camera roles to policy image features by name. Returns (role -> key, unmapped keys).

    Default: a feature named observation.images.<role> (what vla convert writes). Anything else needs
    an explicit --camera-map; guessing by order silently swaps cameras.
    """
    mapping = {}
    for role in CAMERA_ROLES:
        if role in explicit:
            if explicit[role] not in feature_keys:
                raise ValueError(f"--camera-map {role}={explicit[role]} is not a policy input; inputs: {feature_keys}")
            mapping[role] = explicit[role]
        elif IMAGE_FEATURE_PREFIX + role in feature_keys:
            mapping[role] = IMAGE_FEATURE_PREFIX + role
        else:
            raise ValueError(
                f"no policy input for camera role '{role}'. Policy image inputs: {feature_keys}. "
                f"Pass e.g. --camera-map overhead={feature_keys[0]},wrist=..."
            )
    unmapped = [k for k in feature_keys if k not in mapping.values()]
    return mapping, unmapped


class SmolVLABackend(PolicyBackend):
    def __init__(self, model_id: str, device: str = "auto", dtype: str = "auto", num_steps: int | None = None,
                 camera_map: dict | None = None, fill_missing_cameras: bool = False, allow_dim_mismatch: bool = False,
                 rtc: bool = False, rtc_guidance_weight: float = 10.0, rtc_exec_horizon: int = 10,
                 f_exec_hz: float = 30.0, log=print):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.torch = torch
        self.log = log
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.dtype = self._pick_dtype(dtype)
        log(f"Loading SmolVLA '{model_id}' on {self.device} ({self.dtype})")
        self.policy = SmolVLAPolicy.from_pretrained(model_id).to(self.device)
        self.policy.eval()
        cfg = self.policy.config
        if num_steps is not None and hasattr(cfg, "num_steps"):
            cfg.num_steps = int(num_steps)  # flow-matching denoising steps: latency ~ linear in this
        self.rtc = rtc
        self.f = f_exec_hz
        if rtc:
            from lerobot.policies.rtc.configuration_rtc import RTCConfig

            cfg.rtc_config = RTCConfig(enabled=True, max_guidance_weight=float(rtc_guidance_weight), execution_horizon=int(rtc_exec_horizon))
            self.policy.init_rtc_processor()
            self.rtc_exec_horizon = int(rtc_exec_horizon)
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=model_id)

        img_keys = [k for k in cfg.input_features if k.startswith(IMAGE_FEATURE_PREFIX)]
        self.cam_map, self.unmapped = resolve_camera_map(img_keys, camera_map or {})
        if self.unmapped and not fill_missing_cameras:
            raise ValueError(f"policy also expects {self.unmapped}; pass --fill-missing-cameras to feed black images")
        self.img_shape = {k: tuple(cfg.input_features[k].shape) for k in img_keys}  # (C, H, W)
        self.state_dim = int(cfg.input_features["observation.state"].shape[0])
        self.action_dim = int(cfg.output_features["action"].shape[0])
        self.chunk_size = int(cfg.chunk_size)
        mismatch = self.state_dim != STATE_DIM or self.action_dim != ACTION_DIM
        if mismatch and not allow_dim_mismatch:
            raise ValueError(
                f"policy state/action dims ({self.state_dim}/{self.action_dim}) != FR3 ({STATE_DIM}/{ACTION_DIM}). "
                "This is not an FR3 checkpoint (e.g. smolvla_base is SO-100, 6-D). Its outputs are not FR3 joint "
                "angles. Use --allow-dim-mismatch only for latency tests; chunks then go to the debug topic."
            )
        self.safe_to_execute = not mismatch
        self.description = f"smolvla({model_id}, {self.device}, {self.dtype}, steps={getattr(cfg, 'num_steps', '?')})"
        self._prev_raw = None
        self._prev_t_obs = None
        self._last_inf_s = 0.2
        log(f"Camera map: {self.cam_map}; zero-filled: {self.unmapped}")

    def _pick_dtype(self, dtype: str) -> str:
        torch = self.torch
        if dtype != "auto":
            return dtype
        if self.device.startswith("cuda"):
            major, _ = torch.cuda.get_device_capability()
            # bf16 runs natively from Ampere (8.x): RTX 4070 (8.9), A10G (8.6), L4 (8.9), A100/H100.
            return "bf16" if major >= 8 else "fp32"
        return "fp32"

    def _autocast(self):
        torch = self.torch
        if self.dtype == "fp32":
            import contextlib

            return contextlib.nullcontext()
        dt = torch.bfloat16 if self.dtype == "bf16" else torch.float16
        return torch.autocast(device_type="cuda" if self.device.startswith("cuda") else "cpu", dtype=dt)

    def _to_tensor(self, rgb, chw):
        torch = self.torch
        img = letterbox(rgb, chw[1:])
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    def infer(self, obs: Observation) -> np.ndarray:
        torch = self.torch
        raw = {}
        for role, key in self.cam_map.items():
            raw[key] = self._to_tensor(obs.images[role], self.img_shape[key])
        for key in self.unmapped:
            raw[key] = torch.zeros((1,) + self.img_shape[key])
        st = np.zeros(self.state_dim, dtype=np.float32)
        n = min(self.state_dim, STATE_DIM)
        st[:n] = obs.state[:n]
        raw["observation.state"] = torch.from_numpy(st).unsqueeze(0)
        raw["task"] = obs.task
        batch = self.pre(raw)

        kwargs = {}
        if self.rtc and self._prev_raw is not None:
            # chunk rows are indexed from their observation time: steps elapsed between the two observations
            elapsed = int(round((obs.t_obs - self._prev_t_obs) * self.f))
            if 0 <= elapsed < self._prev_raw.shape[1]:
                kwargs = dict(prev_chunk_left_over=self._prev_raw[:, elapsed:, :],
                              inference_delay=max(1, int(round(self._last_inf_s * self.f))),
                              execution_horizon=self.rtc_exec_horizon)
        t0 = time.perf_counter()
        grad = torch.no_grad() if self.rtc else torch.inference_mode()  # RTC guidance needs autograd internally
        with grad, self._autocast():
            raw_chunk = self.policy.predict_action_chunk(batch, **kwargs)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self._last_inf_s = time.perf_counter() - t0
        if self.rtc:
            self._prev_raw, self._prev_t_obs = raw_chunk.detach(), obs.t_obs
        chunk = self.post(raw_chunk).squeeze(0).float().cpu().numpy()
        out = np.zeros((chunk.shape[0], ACTION_DIM), dtype=np.float32)
        n = min(chunk.shape[1], ACTION_DIM)
        out[:, :n] = chunk[:, :n]
        return out
