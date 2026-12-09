"""Workstation equipment (monitor / laptop / keyboard / mouse) near a person (baseline method)."""
from dataclasses import dataclass


@dataclass
class Workstation:
    desk: bool = True                      # standing STILL next to workstation equipment still counts as working
    desk_model: str = "yolo11s.pt"
    desk_every: float = 60                 # seconds between equipment detections (equipment barely moves)
    desk_conf: float = 0.5                 # min confidence of an equipment box; 0.25 let ceiling lights / vents pass
    desk_margin: float = 0.3               # widen the person box horizontally by this fraction when matching equipment
    desk_max_speed: float = 0.2            # box heights per second; faster = walking (also used when posture=False)
