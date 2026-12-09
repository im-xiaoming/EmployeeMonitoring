"""Pipeline parameters, one file per settings group. Thresholds were tuned on videos/worktime.mp4 with tools/tune.py.

  detection    detector, duplicate boxes, tracker, device, analysed frames per second
  posture      RTMPose keypoints -> sitting / standing (baseline)
  smoothing    how long a new state must hold
  workstation  equipment near a person (baseline)
  activity     WorkSight activity model (WorkSight)
  methods      the dashboard's methods (PRESETS) and the settings of each (METHOD_FIELDS)

Config is all groups in one object, so every field is still Config().name, a CLI flag and a cameras.yaml key.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from .activity import ACTIVITY_LABELS, Activity
from .detection import Detection
from .methods import METHOD_FIELDS, PRESETS
from .posture import Posture
from .smoothing import Smoothing
from .workstation import Workstation


@dataclass
class Config(Activity, Workstation, Smoothing, Posture, Detection):  # fields are ordered from the last base first
    pass


def field_help():
    """Field name -> its comment in the group files (shown on the dashboard's settings page, so it never goes stale)."""
    out = {}
    for path in sorted(Path(__file__).parent.glob("*.py")):
        last = None
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"    (\w+): \w+ = [^#]*(?:#\s?(.*))?$", line)
            if m:
                last, out[m[1]] = m[1], (m[2] or "").strip()
                continue
            m = re.match(r"\s{20,}#\s?(.*)$", line)  # continuation of the comment above
            if m and last:
                out[last] += " " + m[1].strip()
            else:
                last = None
    return out


__all__ = ["Config", "PRESETS", "METHOD_FIELDS", "ACTIVITY_LABELS", "field_help"]
