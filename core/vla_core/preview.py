"""Low-priority camera previews for the dashboard, off the control path.

The dashboard never subscribes to the raw cameras (two 1 MB streams at 30 Hz would be extra copies on the machine that runs the policy
and the recorder). Instead the policy node and the recorder hand over the 512x512 letterboxed frames they already have; a background
thread JPEG-encodes them at most `max_hz` times a second and publishes sensor_msgs/CompressedImage on
/vla/preview/wrist and /vla/preview/overhead (header.stamp = the pictures' stamp, frame_id = the source: "policy" or "recorder").
offer() only stores references (the arrays are never modified afterwards) and returns at once.

    preview = PreviewPublisher(node, source="policy", max_hz=2.0)
    preview.offer(wrist_512, overhead_512, (sec, nanosec))
"""
import threading
import time

TOPICS = {"wrist": "/vla/preview/wrist", "overhead": "/vla/preview/overhead"}


class PreviewPublisher:
    def __init__(self, node, source, max_hz=2.0, quality=70):
        from sensor_msgs.msg import CompressedImage

        self.CompressedImage, self.source, self.period, self.quality = CompressedImage, source, 1.0 / max_hz, quality
        self.pubs = {k: node.create_publisher(CompressedImage, t, 1) for k, t in TOPICS.items()}
        self._slot, self._last = None, 0.0
        self._event = threading.Event()
        threading.Thread(target=self._run, daemon=True, name=f"preview-{source}").start()

    def offer(self, wrist, overhead, stamp, letterbox=False):
        """letterbox=True: raw camera frames; the background thread letterboxes them to 512x512 (vla_core.preprocess.resize_rgb)."""
        now = time.monotonic()
        if now - self._last < self.period:
            return
        self._last = now
        self._slot = (wrist, overhead, stamp, letterbox)
        self._event.set()

    def _run(self):
        import cv2

        while True:
            self._event.wait()
            self._event.clear()
            slot, self._slot = self._slot, None
            if slot is None:
                continue
            wrist, overhead, (sec, nsec), letterbox = slot
            for key, rgb in (("wrist", wrist), ("overhead", overhead)):
                try:
                    if letterbox:
                        from .preprocess import resize_rgb
                        rgb = resize_rgb(rgb)
                    ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                    if not ok:
                        continue
                    m = self.CompressedImage()
                    m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id = int(sec), int(nsec), self.source
                    m.format, m.data = "jpeg", buf.tobytes()
                    self.pubs[key].publish(m)
                except Exception:  # noqa: BLE001  (a preview must never disturb its node)
                    pass
