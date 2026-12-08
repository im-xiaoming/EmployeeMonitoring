"""FastAPI app: cameras start with the app and stop with it."""
import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse

from .auth import require_key
from .cameras import load_cameras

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
    return get_cam(cam_id).snapshot()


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
