"""Working / not working from CCTV footage. No face recognition; works when people face away from the camera.

working     = seated (at any desk), or standing STILL next to a monitor/laptop/keyboard
not working = standing / walking away from workstation equipment

Modules:
  config/   Config: all parameters, one file per settings group
  vision/   image-processing logic: Monitor (one frame -> people with state), posture, desk, state, draw
  video     run(): whole video file -> annotated video + CSV
  service/  FastAPI live service: one Monitor per camera from cameras.yaml

Usage:
  from employee_monitor import Config, run
  secs = run("videos/worktime.mp4", "outputs/pipeline/out.mp4", "outputs/pipeline/metrics.csv", Config())
"""
from .config import Config
from .vision import Monitor
from .video import run

__all__ = ["Config", "Monitor", "run"]
