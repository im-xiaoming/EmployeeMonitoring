"""One camera in the background: a grabber thread keeps only the newest frame (so a slow CPU never builds a backlog
of stale frames), and a worker thread analyses that frame `process_fps` times per second with its own Monitor."""
import os
import threading
import time
from pathlib import Path

import cv2

from ..vision import draw_frame
from ..vision import Monitor

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")  # RTSP over TCP: no smeared frames
RECONNECT_SEC = 5      # wait before reopening a camera that failed
GONE_SEC = 10          # a person not seen for this long leaves the "people" list (totals are kept)
VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov"}


def public(p):
    """Person dict for the API (rounded, JSON-friendly, no keypoints)."""
    r = lambda v: None if v is None else round(float(v), 2)
    return dict(id=p["id"], state=p["state"], box=p["box"], at_desk=p["at_desk"], hip=r(p["hip"]),
                ratio=r(p["ratio"]), speed=r(p["speed"]))


class Camera:
    """Reads one source and analyses it in the background. A video file is played at its own fps and looped,
    which stands in for a live camera until the real CCTV is connected."""

    def __init__(self, cam_id, source, cfg):
        self.id, self.source, self.cfg = str(cam_id), str(source), cfg
        self.is_file = Path(self.source).suffix.lower() in VIDEO_EXT
        self.status = "starting"   # starting | online | offline | error
        self.error = None
        self.frame, self.frame_t = None, 0.0   # newest frame from the grabber and its wall-clock time
        self.jpeg, self.people, self.totals = None, [], {}
        self.analysed_t = 0.0
        self.lock = threading.RLock()  # re-entrant: snapshot() holds it while calling info()
        self.stop = threading.Event()

    def start(self):
        threading.Thread(target=self._grab, daemon=True, name=f"grab-{self.id}").start()
        threading.Thread(target=self._work, daemon=True, name=f"work-{self.id}").start()

    def info(self):
        with self.lock:
            return dict(id=self.id, status=self.status, error=self.error,
                        source_type="file" if self.is_file else "stream",
                        last_frame_age=round(time.time() - self.frame_t, 1) if self.frame_t else None,
                        people=len(self.people))

    def snapshot(self):
        """info() + people in view now + seconds per state for every tracker ID so far."""
        with self.lock:
            return {**self.info(), "people_now": self.people, "totals_sec": self.totals}

    def _grab(self):
        while not self.stop.is_set():
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                self.status = "offline"
                self.stop.wait(RECONNECT_SEC)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break  # stream dropped (or file ended): reopen
                with self.lock:
                    self.frame, self.frame_t = frame, time.time()
                if self.is_file:
                    time.sleep(1 / fps)  # play the file in real time
            cap.release()
            if not self.is_file:
                self.status = "offline"
                self.stop.wait(RECONNECT_SEC)

    def _work(self):
        try:
            mon = Monitor(self.cfg)
        except Exception as e:  # missing model files etc.: report it on the API instead of dying silently
            self.status, self.error = "error", str(e)
            return
        period = 1 / self.cfg.process_fps if self.cfg.process_fps else 0
        t0, last_seen = time.time(), {}
        while not self.stop.is_set():
            start = time.time()
            with self.lock:
                frame, frame_t = self.frame, self.frame_t
            if frame is None or frame_t <= self.analysed_t:
                self.stop.wait(0.02)
                continue
            try:
                people = mon.process(frame, frame_t - t0)
                img = draw_frame(frame, people, mon.equipment, self.cfg.kp_conf, self.cfg.draw_pose)
            except Exception as e:  # keep the camera alive; the error shows on GET /cameras
                self.status, self.error, self.analysed_t = "error", f"{type(e).__name__}: {e}", frame_t
                self.stop.wait(1)
                continue
            self._publish(mon, people, img, frame_t, last_seen)
            self.stop.wait(max(0.0, period - (time.time() - start)))

    def _publish(self, mon, people, img, frame_t, last_seen):
        """Store the results of one analysed frame for the API."""
        now = time.time()
        for p in people:
            last_seen[p["id"]] = (now, p)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.lock:
            self.status, self.error, self.analysed_t = "online", None, frame_t
            self.jpeg = jpg.tobytes() if ok else self.jpeg
            self.people = [public(p) for seen, p in last_seen.values() if now - seen < GONE_SEC]
            self.totals = {tid: {k: round(v, 1) for k, v in tr.secs.items()} for tid, tr in mon.tracks.items()}
