"""FastAPI app: cameras start with the app and stop with it."""
import os
import secrets
import threading
import math
import time
from contextlib import asynccontextmanager
from dataclasses import fields, replace
from pathlib import Path

import cv2
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..config import ACTIVITY_LABELS, METHOD_FIELDS, PRESETS, Config, field_help
from .auth import require_key
from .camera import VIDEO_EXT, Camera
from .cameras import load_cameras

CAMERAS = {}
CAMERAS_LOCK = threading.Lock()   # sources are added / replaced / removed from request threads
UPLOAD_DIR = Path(os.environ.get("MONITOR_UPLOADS", "uploads"))
MAX_UPLOAD = 2 * 1024 ** 3        # bytes
MAX_EXTRA = 4                     # uploads + webcams at once: each one runs its own models on the CPU


@asynccontextmanager
async def lifespan(app):
    CAMERAS.update(load_cameras(os.environ.get("MONITOR_CAMERAS", "cameras.yaml")))
    for cam in CAMERAS.values():
        cam.start()
    yield
    for cam in list(CAMERAS.values()):
        cam.stop.set()


app = FastAPI(title="Employee Monitor", lifespan=lifespan, dependencies=[Depends(require_key)])


def get_cam(cam_id):
    if cam_id not in CAMERAS:
        raise HTTPException(404, f"No camera {cam_id}")
    return CAMERAS[cam_id]


@app.get("/health")
def health():
    return {"ok": True, "cameras": len(CAMERAS)}


@app.get("/cameras")
def cameras():
    """All sources with status. Source URLs are never returned (they may contain passwords)."""
    return [cam.info() for cam in list(CAMERAS.values())]


@app.get("/presets")
def presets():
    return [{"id": k, "label": label} for k, (label, _) in PRESETS.items()]


def check_mode(mode):
    if not isinstance(mode, str) or mode not in PRESETS:
        raise HTTPException(400, f"Unknown mode {mode}")


def add_source(cam):
    with CAMERAS_LOCK:
        if cam.id not in CAMERAS and sum(c.kind != "cctv" for c in CAMERAS.values()) >= MAX_EXTRA:
            raise HTTPException(429, f"At most {MAX_EXTRA} videos/webcams at once; remove one first")
        old = CAMERAS.get(cam.id)
        if old:
            old.close()  # release the webcam / file before the new reader opens it
        CAMERAS[cam.id] = cam
    cam.start()
    return cam.info()


@app.post("/cameras/{cam_id}/mode")
def set_mode(cam_id: str, mode: str):
    """Restart a source with another analysis preset (per-person totals start again)."""
    check_mode(mode)
    cam = get_cam(cam_id)
    return add_source(Camera(cam.id, cam.source, cam.base_cfg, cam.kind, mode, cam.name, cam.orig_cfg))


# Settings page: numbers, switches and the WorkSight label list. Model paths and device stay in cameras.yaml: loading a
# model file chosen over HTTP (.pt = pickle) would let a key holder run code. posture / activity = the method ("mode").
EDITABLE = [f for f in fields(Config)
            if (f.type in (bool, int, float) or f.name == "activity_working") and f.name not in ("posture", "activity")]
FIELD_METHOD = {name: method for method, names in METHOD_FIELDS.items() for name in names}
LIMITS = {"kp_conf": (0, 1), "desk_conf": (0.01, 1), "desk_margin": (0, 2), "hip_angle": (0, 180),
          "process_fps": (0, 60), "imgsz": (320, 1920), "activity_threshold": (0, 1), "overlap": (0, 1)}


@app.get("/cameras/{cam_id}/config")
def get_config(cam_id: str):
    cam, helps = get_cam(cam_id), field_help()
    return {"id": cam.id, "name": cam.name, "mode": cam.mode, "fields": [
        dict(name=f.name, type="labels" if f.type is str else f.type.__name__, value=getattr(cam.base_cfg, f.name),
             default=f.default, original=getattr(cam.orig_cfg, f.name), min=LIMITS.get(f.name, (0, 3600))[0],
             max=LIMITS.get(f.name, (0, 3600))[1], help=helps.get(f.name, ""), method=FIELD_METHOD.get(f.name, "common"),
             choices=list(ACTIVITY_LABELS) if f.type is str else None) for f in EDITABLE]}


def check_value(f, v):
    if f.type is str:  # activity_working: comma-separated WorkSight labels
        labels = [s.strip() for s in v.split(",") if s.strip()] if isinstance(v, str) else []
        if not labels or not set(labels) <= set(ACTIVITY_LABELS):
            raise HTTPException(400, f"{f.name} must list one or more of {list(ACTIVITY_LABELS)}")
        return ",".join(labels)
    if f.type is bool:
        if not isinstance(v, bool):
            raise HTTPException(400, f"{f.name} must be true or false")
        return v
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise HTTPException(400, f"{f.name} must be a number")
    lo, hi = LIMITS.get(f.name, (0, 3600))
    if not lo <= v <= hi:
        raise HTTPException(400, f"{f.name} must be between {lo} and {hi}")
    if f.type is int:
        if v != int(v) or (f.name == "imgsz" and v % 32):
            raise HTTPException(400, f"{f.name} must be a whole number" + (" divisible by 32" if f.name == "imgsz" else ""))
        return int(v)
    return float(v)


@app.post("/cameras/{cam_id}/config")
def set_config(cam_id: str, changes: dict = Body(...)):
    """Apply new settings (and optionally "mode": the method) to a source and restart it (per-person totals start
    again). Kept until the service restarts; put them in cameras.yaml to keep them for good."""
    cam, by_name = get_cam(cam_id), {f.name: f for f in EDITABLE}
    changes = dict(changes)
    mode = changes.pop("mode", cam.mode)
    check_mode(mode)
    unknown = sorted(set(changes) - set(by_name))
    if unknown:
        raise HTTPException(400, f"Cannot change {unknown} here")
    new = replace(cam.base_cfg, **{k: check_value(by_name[k], v) for k, v in changes.items()})
    return add_source(Camera(cam.id, cam.source, new, cam.kind, mode, cam.name, cam.orig_cfg))


@app.post("/sources/webcam")
def add_webcam(index: int = 0, mode: str = "baseline"):
    """A webcam on the machine that runs this service."""
    check_mode(mode)
    if not 0 <= index <= 9:
        raise HTTPException(400, "Webcam index must be 0-9")
    return add_source(Camera(f"webcam-{index}", str(index), Config(), "webcam", mode, f"Webcam {index}"))


@app.post("/sources/upload")
async def upload(request: Request, filename: str, mode: str = "baseline"):
    """Raw video bytes in the request body (no multipart dependency). Played in real time and looped like a camera."""
    check_mode(mode)
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"Only video files {sorted(VIDEO_EXT)}")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(4)
    path, size = UPLOAD_DIR / f"{token}{ext}", 0
    try:
        with open(path, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Video over 2 GB")
                f.write(chunk)
        cap = cv2.VideoCapture(str(path))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok:
            raise HTTPException(400, "Cannot read this video")
        return add_source(Camera(f"upload-{token}", str(path), Config(), "upload", mode, Path(filename).name[:80]))
    except BaseException:
        path.unlink(missing_ok=True)  # never leave a partial or rejected upload of employee footage behind
        raise


@app.delete("/cameras/{cam_id}")
def remove(cam_id: str):
    """Remove an uploaded video or a webcam (CCTV cameras come from cameras.yaml). Deletes the uploaded file."""
    cam = get_cam(cam_id)
    if cam.kind == "cctv":
        raise HTTPException(400, "CCTV cameras are configured in cameras.yaml")
    with CAMERAS_LOCK:
        CAMERAS.pop(cam_id, None)
    cam.close()
    if cam.kind == "upload":
        try:
            Path(cam.source).unlink(missing_ok=True)
        except OSError:  # still open by a reader on Windows: left for the next cleanup
            pass
    return {"ok": True}


@app.get("/cameras/{cam_id}")
def camera(cam_id: str):
    """People currently in view with their state, plus seconds per state for every tracker ID so far."""
    return get_cam(cam_id).snapshot()


@app.get("/cameras/{cam_id}/snapshot.jpg")
def snapshot(cam_id: str):
    cam = get_cam(cam_id)
    with cam.lock:
        jpg = cam.jpeg
    if jpg is None:
        raise HTTPException(503, f"Camera {cam_id} has no frame yet ({cam.status})")
    return Response(jpg, media_type="image/jpeg")


@app.get("/cameras/{cam_id}/stream.mjpg")
def stream(cam_id: str):
    """Live view (MJPEG) at the camera's own frame rate, with the latest analysis drawn on every frame.
    Open in a browser or <img src=...>."""
    cam = get_cam(cam_id)

    def frames():
        last_t = None
        while not cam.stop.is_set():
            jpg, t = cam.live_jpeg()
            if jpg is not None and t != last_t:
                last_t = t
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.01)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


class DashboardFiles(StaticFiles):
    """Static files that the browser revalidates on every load (a cheap 304 when unchanged), so an edited page
    never shows stale HTML/CSS/JS."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# Keep the dashboard on the same origin as the API so it can use the existing
# browser key query parameter without extra CORS configuration.
app.mount("/", DashboardFiles(directory=Path(__file__).resolve().parent / "static", html=True), name="dashboard")
