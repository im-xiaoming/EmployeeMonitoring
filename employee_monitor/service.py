"""Real-time service: one worker thread per camera (cameras.yaml) + a FastAPI API.

Run:  venv\\Scripts\\uvicorn employee_monitor.service:app --host 127.0.0.1 --port 8000
Env:  MONITOR_CAMERAS  path of the camera list (default cameras.yaml)
      MONITOR_API_KEY  if set, every request needs header X-API-Key (or ?key= for <img>/browser streams)

Each camera: a grabber thread keeps only the newest frame (so a slow CPU never builds a backlog of stale frames),
and a worker thread analyses the newest frame `process_fps` times per second with its own Monitor."""
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import fields
from pathlib import Path

import cv2
import yaml
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from .config import Config
from .pipeline import Monitor

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")  # RTSP over TCP: no smeared frames
RECONNECT_SEC = 5      # wait before reopening a camera that failed
GONE_SEC = 10          # a person not seen for this long leaves the "people" list (totals are kept)
VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov"}


class Camera:
    """Reads one source and analyses it in the background. A video file is played at its own fps and looped,
    which stands in for a live camera until the real CCTV is connected."""

    def __init__(self, cam_id, source, cfg):
        self.id, self.source, self.cfg = cam_id, str(source), cfg
        self.is_file = Path(self.source).suffix.lower() in VIDEO_EXT
        self.status = "starting"   # starting | online | offline | error
        self.error = None
        self.frame, self.frame_t = None, 0.0   # newest frame from the grabber and its wall-clock time
        self.jpeg, self.people, self.totals = None, [], {}
        self.analysed_t = 0.0
        self.lock = threading.RLock()  # re-entrant: camera() holds it while calling info()
        self.stop = threading.Event()

    def start(self):
        threading.Thread(target=self._grab, daemon=True, name=f"grab-{self.id}").start()
        threading.Thread(target=self._work, daemon=True, name=f"work-{self.id}").start()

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
                img, people = mon.process(frame, frame_t - t0)
            except Exception as e:  # keep the camera alive; the error shows on GET /cameras
                self.status, self.error, self.analysed_t = "error", f"{type(e).__name__}: {e}", frame_t
                self.stop.wait(1)
                continue
            now = time.time()
            for p in people:
                last_seen[p["id"]] = (now, p)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self.lock:
                self.status, self.error, self.analysed_t = "online", None, frame_t
                self.jpeg = jpg.tobytes() if ok else self.jpeg
                self.people = [public(p) for seen, p in last_seen.values() if now - seen < GONE_SEC]
                self.totals = {tid: {k: round(v, 1) for k, v in tr.secs.items()} for tid, tr in mon.tracks.items()}
            self.stop.wait(max(0.0, period - (time.time() - start)))

    def info(self):
        with self.lock:
            return dict(id=self.id, status=self.status, error=self.error, source_type="file" if self.is_file else "stream",
                        last_frame_age=round(time.time() - self.frame_t, 1) if self.frame_t else None,
                        people=len(self.people))


def public(p):
    """Person dict for the API (rounded, JSON-friendly)."""
    r = lambda v: None if v is None else round(float(v), 2)
    return dict(id=p["id"], state=p["state"], box=p["box"], at_desk=p["at_desk"], hip=r(p["hip"]),
                ratio=r(p["ratio"]), speed=r(p["speed"]))


def load_cameras(path):
    """cameras.yaml -> {id: Camera}. Each camera may override any Config field (e.g. posture: false)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Khong thay {path}. Copy cameras.example.yaml thanh cameras.yaml roi sua")
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    names = {f.name for f in fields(Config)}
    cams = {}
    for c in spec.get("cameras", []):
        extra = set(c) - names - {"id", "source"}
        if extra:
            raise ValueError(f"Camera {c.get('id')}: khong hieu tham so {sorted(extra)}")
        cams[str(c["id"])] = Camera(c["id"], c["source"], Config(**{k: v for k, v in c.items() if k in names}))
    return cams


def require_key(request: Request):
    key = os.environ.get("MONITOR_API_KEY")
    if not key:
        return
    given = request.headers.get("x-api-key") or request.query_params.get("key") or ""
    if not secrets.compare_digest(given, key):
        raise HTTPException(401, "Sai hoac thieu API key")


CAMERAS = {}


@asynccontextmanager
async def lifespan(app):
    CAMERAS.update(load_cameras(os.environ.get("MONITOR_CAMERAS", "cameras.yaml")))
    for cam in CAMERAS.values():
        cam.start()
    yield
    for cam in CAMERAS.values():
        cam.stop.set()


app = FastAPI(title="Employee Monitor", lifespan=lifespan, dependencies=[Depends(require_key)])


def get_cam(cam_id):
    if cam_id not in CAMERAS:
        raise HTTPException(404, f"Khong co camera {cam_id}")
    return CAMERAS[cam_id]


@app.get("/health")
def health():
    return {"ok": True, "cameras": len(CAMERAS)}


@app.get("/cameras")
def cameras():
    """All cameras with status. Source URLs are never returned (they may contain passwords)."""
    return [cam.info() for cam in CAMERAS.values()]


@app.get("/cameras/{cam_id}")
def camera(cam_id: str):
    """People currently in view with their state, plus seconds per state for every tracker ID so far."""
    cam = get_cam(cam_id)
    with cam.lock:
        return {**cam.info(), "people_now": cam.people, "totals_sec": cam.totals}


@app.get("/cameras/{cam_id}/snapshot.jpg")
def snapshot(cam_id: str):
    cam = get_cam(cam_id)
    with cam.lock:
        jpg = cam.jpeg
    if jpg is None:
        raise HTTPException(503, f"Camera {cam_id} chua co khung hinh ({cam.status})")
    return Response(jpg, media_type="image/jpeg")


@app.get("/cameras/{cam_id}/stream.mjpg")
def stream(cam_id: str):
    """Annotated live view (MJPEG): open in a browser or <img src=...>."""
    cam = get_cam(cam_id)

    def frames():
        last = None
        while not cam.stop.is_set():
            with cam.lock:
                jpg = cam.jpeg
            if jpg is not None and jpg is not last:
                last = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.05)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")
