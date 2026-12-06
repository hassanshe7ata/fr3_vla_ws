"""Human-checkable proof that one recorded episode is sane, with no window needed.

verify_episode(...) writes, next to the dataset (data/verify/<episode>/):
  contact_sheet.jpg   8 moments across the episode, wrist (top) and overhead (bottom): open ONE image to judge it
  preview.mp4         side-by-side wrist | overhead, H.264, scrubbable in any player or browser
  report.json         the checks below, PASS / FAIL / WARN each, plus the twin's success verdict and gate-trip flag
Checks: row count, timestamps (monotonic, no gap above 100 ms), state jumps, images not black/frozen, action[t] == state[t+1],
twin verdict and trip flag, and (if the dataset is given) that the stored mp4 frames match what was recorded.
Also usable later on any dataset episode:  vla verify [--episode N]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from vla_core.schema import FPS, IMAGE_SIZE   # noqa: E402


def _label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 16), (0, 0, 0), -1)
    cv2.putText(out, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def contact_sheet(overhead, wrist, t, n=8):
    idx = np.linspace(0, len(wrist) - 1, n).astype(int)
    top = np.hstack([_label(wrist[i], f"wrist  row {i}  t={t[i] - t[0]:5.1f}s") for i in idx])
    bottom = np.hstack([_label(overhead[i], f"overhead  row {i}") for i in idx])
    return cv2.cvtColor(np.vstack([top, bottom]), cv2.COLOR_RGB2BGR)


def write_mp4(path, overhead, wrist, fps=FPS):
    import av

    h, w = IMAGE_SIZE
    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width, stream.height, stream.pix_fmt = 2 * w, h, "yuv420p"
    stream.options = {"crf": "26", "preset": "fast"}
    for i in range(len(wrist)):
        frame = av.VideoFrame.from_ndarray(np.hstack([wrist[i], overhead[i]]), format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def checks(states, actions, overhead, wrist, t, info):
    rows = []

    def add(level, name, detail=""):
        rows.append({"level": level, "check": name, "detail": detail})

    n = len(states)
    add("PASS" if n >= 30 else "FAIL", "enough rows", f"{n} rows = {n / FPS:.1f} s at {FPS} Hz")
    if info.get("rows") is not None:
        add("PASS" if info["rows"] == n else "FAIL", "all announced rows recorded", f"{n} of {info['rows']}")
    dt = np.diff(t)
    add("PASS" if (dt > 0).all() else "FAIL", "timestamps strictly increasing")
    add("PASS" if dt.max() <= 0.1 else "WARN", "no stamp gap above 100 ms", f"largest {dt.max() * 1000:.0f} ms, median {np.median(dt) * 1000:.1f} ms")
    jump = np.abs(np.diff(states[:, :7], axis=0)).max()
    add("PASS" if jump < 0.2 else "FAIL", "no joint jump between rows", f"largest step {jump:.3f} rad")
    add("PASS" if np.allclose(actions[:-1], states[1:]) and np.allclose(actions[-1], states[-1]) else "FAIL", "action[t] == state[t+1]")
    for name, cam in (("wrist", wrist), ("overhead", overhead)):
        means, stds = cam.reshape(len(cam), -1).mean(1), cam.reshape(len(cam), -1).std(1)
        black = int(((means < 5) | (stds < 3)).sum())
        add("PASS" if black == 0 else "FAIL", f"{name} images not black/flat", f"{black} bad of {n}")
        moving = float(np.abs(np.diff(cam[:: max(n // 20, 1)].astype(np.int16), axis=0)).mean())
        add("PASS" if moving > 0.3 else "WARN", f"{name} images change over time", f"mean change {moving:.2f}")
    if info.get("tripped") is not None:
        add("PASS" if not info["tripped"] else "FAIL", "safety gate did not trip", "tripped" if info["tripped"] else "no trip")
    res = info.get("result")
    if res and "success" in res:
        add("PASS" if res["success"] else "WARN", "twin success verdict (peg in the hole)",
            f"depth {res.get('depth_mm')} mm, tilt {res.get('tilt_deg')} deg, radial {res.get('radial_mm')} mm")
    return rows


def verify_episode(out_dir, states, actions, overhead, wrist, t, info=None, dataset_root=None, repo_id=None, episode_index=None):
    info = info or {}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = checks(states, actions, overhead, wrist, np.asarray(t, float), info)
    if dataset_root is not None:                                 # the stored (compressed) video must match what was recorded
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            ds = LeRobotDataset(repo_id, root=dataset_root)
            base = int(ds.meta.episodes[episode_index]["dataset_from_index"])
            worst = 0.0
            for i in (0, len(states) // 2, len(states) - 1):
                got = (ds[base + i]["observation.images.wrist"].numpy().transpose(1, 2, 0) * 255).round().astype(np.int16)
                worst = max(worst, float(np.abs(got - wrist[i].astype(np.int16)).mean()))
            rows.append({"level": "PASS" if worst < 8 else "FAIL", "check": "stored mp4 matches the recorded frames",
                         "detail": f"mean abs difference {worst:.1f} grey levels (compression)"})
        except Exception as exc:  # noqa: BLE001
            rows.append({"level": "WARN", "check": "stored mp4 comparison", "detail": f"{type(exc).__name__}: {exc}"})
    cv2.imwrite(str(out / "contact_sheet.jpg"), contact_sheet(overhead, wrist, np.asarray(t, float)), [cv2.IMWRITE_JPEG_QUALITY, 88])
    write_mp4(out / "preview.mp4", overhead, wrist)
    counts = {k: sum(r["level"] == k for r in rows) for k in ("PASS", "WARN", "FAIL")}
    verdict = "FAIL" if counts["FAIL"] else ("WARN" if counts["WARN"] else "PASS")
    report = {"verdict": verdict, "counts": counts, "episode": info.get("episode"), "seed": info.get("seed"), "task": info.get("task"),
              "twin_result": info.get("result"), "tripped": info.get("tripped"), "rows": len(states), "checks": rows}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report
