"""Image-processing logic: one frame in, people with working / not working out.

  monitor   Monitor: YOLO detector + tracker -> RTMPose -> posture, desk proximity -> state per person
  posture   RTMPose keypoints -> sitting/standing (hip angle, else box height / torso length)
  desk      auto-detects monitors/laptops/keyboards and whether a person is next to one
  state     fuses the signals and keeps a per-person state over time (Track)
  activity  optional WorkSight MViT clip classifier (working / phone / idle / sleeping / eating / walking)
  draw      boxes, states, skeletons on a frame
"""
from .draw import draw_frame
from .monitor import Monitor

__all__ = ["Monitor", "draw_frame"]
