"""Working / not working from CCTV footage. No face recognition; works when people face away from the camera.

working     = seated (at any desk), or standing STILL next to a monitor/laptop/keyboard
not working = standing / walking away from workstation equipment

Modules:
  config    Config: all parameters
  posture   RTMPose keypoints -> sitting/standing (hip angle, else box height / torso length), skeleton drawing
  desk      auto-detects monitors/laptops/keyboards and whether a person is next to one
  state     fuses the signals and keeps a per-person state over time (Track)
  pipeline  Monitor: one camera, frame by frame; run(): whole video file -> annotated video + CSV
  service   FastAPI live service: one Monitor per camera from cameras.yaml

Usage:
  from employee_monitor import Config, run
  secs = run("videos/worktime.mp4", "outputs/pipeline/out.mp4", "outputs/pipeline/metrics.csv", Config())
"""
from .config import Config
from .pipeline import run

__all__ = ["Config", "run"]
