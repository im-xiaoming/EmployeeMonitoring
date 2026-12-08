"""FastAPI app: cameras start with the app and stop with it."""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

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
