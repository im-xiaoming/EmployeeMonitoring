"""One camera in the background: a grabber thread keeps only the newest frame (so a slow CPU never builds a backlog
of stale frames), and a worker thread analyses that frame `process_fps` times per second with its own Monitor."""
import os
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2

from ..config import PRESETS
from ..vision import draw_frame
from ..vision import Monitor

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")  # RTSP over TCP: no smeared frames
RECONNECT_SEC = 5      # wait before reopening a camera that failed
TIMEOUT_MS = 5000      # give up opening / reading a stream after this long (a dead camera otherwise blocks forever)
STALE_SEC = 5          # a stream with no new frame for this long is reported offline, whatever the grabber is doing
GONE_SEC = 10          # a person not seen for this long leaves the "people" list (totals are kept)
VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov"}


def public(p):
    """Person dict for the API (rounded, JSON-friendly, no keypoints)."""
    r = lambda v: None if v is None else round(float(v), 2)
    return dict(id=p["id"], state=p["state"], box=p["box"], at_desk=p["at_desk"], hip=r(p["hip"]),
                ratio=r(p["ratio"]), speed=r(p["speed"]), activity=p.get("activity"), conf=r(p.get("conf")))


class Camera:
    """Reads one source and analyses it in the background. A video file is played at its own fps and looped,
    which stands in for a live camera until the real CCTV is connected."""

    def __init__(self, cam_id, source, cfg, kind="cctv", mode=None, name=None, orig_cfg=None):
        """cfg: the camera's own settings; mode: a PRESETS name applied on top (default: what cfg already is);
        orig_cfg: settings it started with (cameras.yaml / defaults), kept across restarts for 'Reset'."""
        self.id, self.source, self.base_cfg = str(cam_id), str(source), cfg
        self.orig_cfg = orig_cfg or cfg
        self.mode = mode or ("worksight" if cfg.activity else "baseline" if cfg.posture else "topdown")
        self.cfg = replace(cfg, **PRESETS[self.mode][1])
        self.kind, self.name = kind, name or self.id   # kind: cctv | upload | webcam
        self.is_file = Path(self.source).suffix.lower() in VIDEO_EXT
        self.status = "starting"   # starting | online | offline | error
        self.error = None
        self.frame, self.frame_t = None, 0.0   # newest frame from the grabber and its wall-clock time
        self.jpeg, self.people, self.totals = None, [], {}
        self.analysed_t = 0.0
        self.overlay = None            # (people, equipment) of the latest analysed frame, drawn on every live frame
        self.live_jpg, self.live_t = None, 0.0   # newest live frame, encoded once and shared by all viewers
        self.lock = threading.RLock()  # re-entrant: snapshot() holds it while calling info()
        self.render_lock = threading.Lock()  # one viewer encodes a live frame, the others reuse it
        self.stop = threading.Event()

    def start(self):
        self.threads = [threading.Thread(target=self._grab, daemon=True, name=f"grab-{self.id}"),
                        threading.Thread(target=self._work, daemon=True, name=f"work-{self.id}")]
        for th in self.threads:
            th.start()

    def close(self):
        """Stop and wait until the source is released (a webcam can only be opened by one reader at a time)."""
        self.stop.set()
        self.threads[0].join(TIMEOUT_MS / 1000 + 1)

    def info(self):
        with self.lock:
            age = time.time() - self.frame_t if self.frame_t else None
            status, error = self.status, self.error
            if not self.is_file and status == "online" and age is not None and age > STALE_SEC:
                status, error = "offline", f"no frame from the camera for {age:.0f} s"
            return dict(id=self.id, name=self.name, status=status, error=error, kind=self.kind, mode=self.mode,
                        source_type="file" if self.is_file else "stream",
                        last_frame_age=round(age, 1) if age is not None else None,
                        people=len(self.people))

    def snapshot(self):
        """info() + people in view now + seconds per state for every tracker ID so far."""
        with self.lock:
            return {**self.info(), "people_now": self.people, "totals_sec": self.totals}

    def live_jpeg(self):
        """Newest camera frame at the camera's own fps, with the latest analysis (process_fps) drawn on it.
        Encoded only while someone watches, once per frame. Returns (jpeg bytes or None, frame time)."""
        with self.render_lock:
            with self.lock:
                frame, frame_t, overlay = self.frame, self.frame_t, self.overlay
            if frame is not None and frame_t != self.live_t:
                img = frame if overlay is None else draw_frame(frame, *overlay, self.cfg.kp_conf, self.cfg.draw_pose)
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    self.live_jpg, self.live_t = jpg.tobytes(), frame_t
            return self.live_jpg, self.live_t

    def _grab(self):
        while not self.stop.is_set():
            if self.is_file:
                cap = cv2.VideoCapture(self.source)
            elif self.source.isdigit():  # local webcam index (DirectShow opens fast on Windows)
                cap = cv2.VideoCapture(int(self.source), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            else:  # bounded open and read: a camera that loses power or hangs makes read() fail instead of block
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS])
            if not cap.isOpened():
                self._offline("cannot open the webcam (not connected or used by another app)" if self.source.isdigit()
                              else "cannot open the stream (camera off, wrong address or password)")
                cap.release()
                self.stop.wait(RECONNECT_SEC)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break  # stream dropped, timed out (or file ended): reopen
                with self.lock:
                    self.frame, self.frame_t = frame, time.time()
                if self.is_file:
                    time.sleep(1 / fps)  # play the file in real time
            cap.release()
            if not self.is_file:
                self._offline("the stream stopped sending frames; reconnecting")
                self.stop.wait(RECONNECT_SEC)

    def _offline(self, reason):
        with self.lock:
            self.status, self.error, self.overlay = "offline", reason, None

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
                self.overlay = None  # do not keep drawing boxes from before the error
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
            self.overlay = (people, mon.equipment.copy())
            self.people = [public(p) for seen, p in last_seen.values() if now - seen < GONE_SEC]
            self.totals = {tid: {k: round(v, 1) for k, v in tr.secs.items()} for tid, tr in mon.tracks.items()}
